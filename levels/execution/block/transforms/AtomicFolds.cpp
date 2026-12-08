#include "IndexedCarries.h"
#include "OwnerPredication.h"
#include "StripProjection.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/ir/AtomicFolds.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block {
namespace {
struct AtomicUpdate {
  memref::StoreOp store;
  memref::LoadOp load;
  Operation *combine;
  Value delta;
};

struct FormAtomicUpdates : OpRewritePattern<scf::ForOp> {
  FormAtomicUpdates(MLIRContext *ctx, func::FuncOp fn, const CallFacts &facts,
                    bool early)
      : OpRewritePattern(ctx), fn(fn), entry(&fn.front()), facts(facts),
        early(early) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    if (loop->getParentOp() != &entry->front() ||
        loop.getNumResults() || !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()) ||
        !orderedStaticLoopExtent(loop, fn, &facts) ||
        (early && !loop->hasAttr("block.scatter_fold") &&
         !loop->hasAttr("kir.reassociate")))
      return failure();
    SmallVector<memref::StoreOp> stores;
    SmallVector<memref::LoadOp> loads;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (auto branch = dyn_cast<scf::IfOp>(op);
          branch && !branch.getNumResults() && branch.getElseRegion().empty()) {
        for (Operation &nested : branch.thenBlock()->without_terminator())
          if (!collect(nested, stores, loads, false))
            return failure();
      } else if (!collect(op, stores, loads, true))
        return failure();
    }
    if (stores.empty())
      return failure();

    SmallVector<AtomicUpdate> updates;
    for (auto store : stores) {
      auto view = dyn_cast<BlockArgument>(store.getMemRef());
      auto *combine = store.getValue().getDefiningOp();
      Type elem = store.getValue().getType();
      if (!view || view.getOwner() != entry || store.getIndices().empty() ||
          (!elem.isInteger(32) && !elem.isF32()) || !store.getValue().hasOneUse() ||
          !isReorderableSum(combine, loop) || combine->getBlock() != store->getBlock() ||
          llvm::any_of(updates, [&](AtomicUpdate u) {
            return !orderedViewsDisjoint(fn, &facts, view, u.store.getMemRef());
          }))
        return failure();
      if (!early && llvm::all_of(store.getIndices(), [&](Value index) {
            return index == loop.getInductionVar() || loop.isDefinedOutsideOfLoop(index);
          }))
        return failure();
      auto paired = [&](Value v) -> memref::LoadOp {
        auto load = v.getDefiningOp<memref::LoadOp>();
        if (load && load->getBlock() == store->getBlock() && v.hasOneUse() &&
            load.getMemRef() == view && load.getIndices() == store.getIndices())
          return load;
        return {};
      };
      auto load = paired(combine->getOperand(0));
      if (!load)
        load = paired(combine->getOperand(1));
      if (!load)
        return failure();
      Value delta = combine->getOperand(combine->getOperand(0) == load.getResult() ? 1 : 0);
      updates.push_back({store, load, combine, delta});
    }
    for (auto load : loads) {
      if (llvm::any_of(updates, [&](AtomicUpdate u) { return u.load == load; }))
        continue;
      if (load->getBlock() != loop.getBody() ||
          llvm::any_of(updates, [&](AtomicUpdate u) {
            return !orderedViewsDisjoint(fn, &facts, u.store.getMemRef(), load.getMemRef());
          }))
        return failure();
    }
    for (auto [store, load, combine, delta] : updates) {
      rw.setInsertionPoint(store);
      auto kind = delta.getType().isF32() ? arith::AtomicRMWKind::addf
                                         : arith::AtomicRMWKind::addi;
      rw.create<memref::AtomicRMWOp>(store.getLoc(), delta.getType(), kind, delta,
                                    store.getMemRef(), store.getIndices());
      rw.eraseOp(store);
      rw.eraseOp(combine);
      rw.eraseOp(load);
    }
    for (auto branch : loop.getBody()->getOps<scf::IfOp>())
      for (Operation &op : llvm::make_early_inc_range(
               branch.thenBlock()->without_terminator()))
        if (!isa<memref::AtomicRMWOp>(op))
          rw.moveOpBefore(&op, branch);
    return success();
  }

  static bool collect(Operation &op, SmallVectorImpl<memref::StoreOp> &stores,
                      SmallVectorImpl<memref::LoadOp> &loads, bool unconditional) {
    if (auto store = dyn_cast<memref::StoreOp>(op)) {
      stores.push_back(store);
      return true;
    }
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      loads.push_back(load);
      return true;
    }
    return op.getNumRegions() == 0 && op.getNumResults() == 1 &&
           op.getResult(0).getType().isIntOrIndexOrFloat() &&
           (isa<arith::ConstantOp>(op) || op.hasTrait<OpTrait::Elementwise>()) &&
           isMemoryEffectFree(&op) &&
           (unconditional || isSpeculatable(&op));
  }

  func::FuncOp fn;
  Block *entry;
  const CallFacts &facts;
  bool early;
};

struct ProjectAtomicUpdate : OpRewritePattern<memref::AtomicRMWOp> {
  ProjectAtomicUpdate(MLIRContext *ctx, StripProjection &strip)
      : OpRewritePattern(ctx), s(strip) {}
  LogicalResult matchAndRewrite(memref::AtomicRMWOp op,
                                PatternRewriter &rw) const override {
    if (!s.handles(op) ||
        guardedOwnerEffect(dyn_cast<scf::IfOp>(op->getParentOp())) == op)
      return failure();
    OpBuilder::InsertionGuard guard(s.t.b);
    s.setInsertionPoint(op);
    if (failed(projectStripAtomic(s, op, {})))
      return failure();
    rw.eraseOp(op);
    return success();
  }
  StripProjection &s;
};
} // namespace

LogicalResult projectStripAtomic(StripProjection &s, memref::AtomicRMWOp op,
                                 Value condition) {
  if (!op->use_empty() ||
      (op.getKind() != arith::AtomicRMWKind::addi &&
       op.getKind() != arith::AtomicRMWKind::addf))
    return failure();
  auto &t = s.t;
  Axis domain = Axis::Both;
  bool flat = false;
  Value address = s.address(op.getMemref(), op.getIndices(), domain, flat);
  Value active = condition ? s.mask(domain, condition) : s.mask(domain);
  Value val = s.expand(s.get(op.getValue()), domain);
  if (flat) {
    val = t.reshapeTile(val, {t.rows * s.width});
    active = t.reshapeTile(active, {t.rows * s.width});
  } else {
    address = t.broadcast(address, s.type(domain, t.b.getI64Type()), 1);
  }
  auto atomic = t.b.create<iblock::TileAtomicAdd>(
      op.getLoc(), op.getMemref(), address, val, active,
      t.b.getStringAttr("relaxed"));
  if (op.getKind() == arith::AtomicRMWKind::addf)
    atomic->setAttr("fastmath", arith::FastMathFlagsAttr::get(
        t.b.getContext(), arith::FastMathFlags::reassoc));
  return success();
}

LogicalResult formAtomicFolds(func::FuncOp fn,
                              const compilerinfra::TargetProfile &profile,
                              bool early) {
  auto *machine = profile.services.get<OwnerMachine>();
  auto *facts = profile.services.get<CallFacts>();
  if (!kir::orderedOwners(fn) || !machine || !facts ||
      !(early ? machine->atomicOwnerFolds : machine->blockAtomicMemoryBins))
    return success();
  Operation &space = fn.front().front();
  RewritePatternSet patterns(fn.getContext());
  patterns.add<FormAtomicUpdates>(fn.getContext(), fn, *facts, early);
  walkAndApplyPatterns(&space, FrozenRewritePatternSet(std::move(patterns)));
  if (!early)
    return success();
  auto loops = space.getRegion(0).front().getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops))
    return success();
  auto loop = *loops.begin();
  if (llvm::any_of(space.getRegion(0).front().without_terminator(), [&](Operation &op) {
        return &op != loop && !isa<memref::DimOp>(op) && !isMemoryEffectFree(&op);
      }) ||
      !loop->walk([](memref::AtomicRMWOp) { return WalkResult::interrupt(); }).wasInterrupted())
    return success();
  auto extent = orderedStaticLoopExtent(loop, fn, facts);
  if (extent)
    space.setAttr("block.atomic_fold_extent", Builder(fn).getI64IntegerAttr(*extent));
  return success();
}

void populateStripAtomics(RewritePatternSet &patterns, StripProjection &strip) {
  auto *ctx = patterns.getContext();
  patterns.add<ProjectAtomicUpdate>(ctx, strip);
}
} // namespace intentdsl::block
