#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
// A computed matrix column can be packed before traversing independent
// output rows. Keep the conversion in the pack and the original multiply,
// accumulator type and evaluation order in the consumer.
void packInvariantColumn(func::FuncOp fn, const CallFacts &facts,
                         const RowMachine &machine) {
  if (!kir::orderedOwners(fn))
    return;
  auto &space = fn.front().front();
  auto &body = space.getRegion(0).front();
  if (body.getNumArguments() != 2)
    return;
  auto stores = body.getOps<memref::StoreOp>();
  auto folds = body.getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(stores) || !llvm::hasSingleElement(folds))
    return;
  auto write = *stores.begin();
  auto fold = *folds.begin();
  Value m = body.getArgument(0), k = fold.getInductionVar();
  if (!llvm::equal(write.getIndices(), body.getArguments()) ||
      !matchPattern(fold.getLowerBound(), m_Zero()) ||
      !matchPattern(fold.getStep(), m_One()) || fold.getNumResults() != 1)
    return;
  auto shape = facts.shapeOf(write.getMemref());
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!axes || !llvm::equal(axes.asArrayRef(), ArrayRef<int64_t>{0, 1}) ||
      space.getOperand(0) != write.getMemref() || space.getOperand(1) != write.getMemref())
    return;
  APInt depth;
  if (!shape || shape->size() != 2 ||
      (*shape)[1].getAsInteger().value_or(0) < facts.participants ||
      (*shape)[0].getAsInteger().value_or(0) < 2 ||
      !matchPattern(fold.getUpperBound(), m_ConstantInt(&depth)) ||
      !depth.isStrictlyPositive())
    return;
  auto group = [&](Value v) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &fn.front() || arg.getArgNumber() >= facts.arguments.size())
      return {};
    auto *desc = facts.arguments[arg.getArgNumber()].getAsObject();
    return desc ? desc->getInteger("alias_group") : std::nullopt;
  };
  auto dst = group(write.getMemref());
  if (!dst || *dst < 0 ||
      body.walk([&](Operation *op) {
        if (auto read = dyn_cast<memref::LoadOp>(op)) {
          auto g = group(read.getMemref());
          return g && *g >= 0 && g != dst ? WalkResult::advance() : WalkResult::interrupt();
        }
        return op == write || op == fold || op->hasTrait<OpTrait::IsTerminator>() ||
                       (!op->getNumRegions() && isMemoryEffectFree(op))
                   ? WalkResult::advance() : WalkResult::interrupt();
      }).wasInterrupted())
    return;
  auto sum = fold.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
  if (!sum || !llvm::is_contained(sum.getOperands(), fold.getRegionIterArgs()[0]))
    return;
  auto product = sum.getOperand(sum.getLhs() == fold.getRegionIterArgs()[0] ? 1 : 0)
                     .getDefiningOp<arith::MulFOp>();
  if (!product)
    return;
  for (unsigned side : {0u, 1u}) {
    Value activation = product.getOperand(side);
    if (auto cv = activation.getDefiningOp<arith::ExtFOp>())
      activation = cv.getIn();
    auto lhs = activation.getDefiningOp<memref::LoadOp>();
    if (!lhs || !llvm::equal(lhs.getIndices(), SmallVector<Value>{m, k}))
      continue;
    Value rhs = product.getOperand(1 - side);
    auto widen = rhs.getDefiningOp<arith::ExtFOp>();
    if (widen && widen->getBlock() == fold.getBody())
      rhs = widen.getIn();
    else
      widen = nullptr;
    DenseSet<Operation *> slice;
    unsigned loads = 0;
    auto collect = [&](auto &&self, Value v) -> bool {
      if (v == m || v == fold.getRegionIterArgs()[0]) return false;
      auto *def = v.getDefiningOp();
      if (!def || !slice.insert(def).second) return true;
      loads += isa<memref::LoadOp>(def);
      return !def->getNumRegions() && llvm::all_of(def->getOperands(),
            [&](Value input) { return self(self, input); });
    };
    if (!collect(collect, rhs) || loads < 2)
      continue;
    auto width = rhs.getType().getIntOrFloatBitWidth() / 8;
    int64_t budget = machine.l1CacheBytes;
    if (machine.ownerStackBytes)
      budget = std::min(budget, machine.ownerStackBytes);
    if (!width || budget <= 0 || depth.getZExtValue() > uint64_t(budget / width))
      return;
    Location loc = fold.getLoc();
    SmallVector<Operation *> original;
    for (auto &op : body.without_terminator()) original.push_back(&op);
    OpBuilder b(body.getTerminator());
    auto buffer = b.create<memref::AllocaOp>(loc, MemRefType::get(
        {depth.getSExtValue()}, rhs.getType()));
    buffer->setAttr("cpu.packed_column", b.getUnitAttr());
    auto zero = b.create<arith::ConstantIndexOp>(loc, 0);
    auto one = b.create<arith::ConstantIndexOp>(loc, 1);
    auto end = b.create<arith::ConstantIndexOp>(loc, depth.getSExtValue());
    auto pack = b.create<scf::ForOp>(loc, zero, end, one);
    IRMapping map;
    map.map(k, pack.getInductionVar());
    for (auto *op : original)
      if (slice.contains(op)) op->moveBefore(pack);
    b.setInsertionPoint(pack.getBody()->getTerminator());
    for (auto &op : fold.getBody()->without_terminator())
      if (slice.contains(&op)) b.clone(op, map);
    OperationState store(loc, "cpu.buffer_store");
    store.addOperands({map.lookupOrDefault(rhs), buffer, pack.getInductionVar()});
    b.create(store);
    b.setInsertionPointAfter(pack);
    auto rows = b.create<arith::ConstantIndexOp>(loc, *(*shape)[0].getAsInteger());
    auto consume = b.create<scf::ForOp>(loc, zero, rows, one);
    for (auto *op : original)
      if (!slice.contains(op)) op->moveBefore(consume.getBody()->getTerminator());
    Operation *consumer = widen ? widen.getOperation() : product.getOperation();
    b.setInsertionPoint(consumer);
    OperationState read(loc, "cpu.buffer_load");
    read.addOperands({buffer, k});
    read.addTypes(rhs.getType());
    consumer->setOperand(widen ? 0 : 1-side, b.create(read)->getResult(0));
    SmallVector<Operation *> packedOps;
    for (auto &op : fold.getBody()->without_terminator())
      if (slice.contains(&op)) packedOps.push_back(&op);
    for (auto *op : llvm::reverse(packedOps))
      if (op->use_empty()) op->erase();
    m.replaceAllUsesWith(consume.getInductionVar());
    body.eraseArgument(0);
    space.eraseOperand(0);
    space.setAttr("axes", b.getDenseI64ArrayAttr(axes.asArrayRef().drop_front()));
    return;
  }
}
// Scalar owner formation can rematerialize a whole reduction for each
// element in its epilogue. Distribute rows to workers and run only the
// dependent scalar epilogue in the member loop. No reduction is reordered.
void shareReductions(func::FuncOp fn, const CallFacts &facts) {
  if (!kir::orderedOwners(fn))
    return;
  auto &space = fn.front().front();
  auto &body = space.getRegion(0).front();
  if (body.getNumArguments() < 2)
    return;
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  unsigned last = body.getNumArguments() - 1;
  auto *shape = facts.shapeOf(space.getOperand(last));
  if (!axes || !shape || axes[last] < 0 || size_t(axes[last]) >= shape->size())
    return;
  int64_t members = (*shape)[axes[last]].getAsInteger().value_or(0);
  if (members < 2 ||
      kir::ownerCount(&space, facts) / members < facts.participants)
    return;

  llvm::DenseSet<int64_t> reads, writes;
  auto record = [&](Value view, llvm::DenseSet<int64_t> &groups) {
    auto arg = dyn_cast<BlockArgument>(view);
    if (!arg || arg.getOwner() != &fn.front() ||
        arg.getArgNumber() >= facts.arguments.size())
      return false;
    auto *desc = facts.arguments[arg.getArgNumber()].getAsObject();
    auto group = desc ? desc->getInteger("alias_group") : std::nullopt;
    if (!group || *group < 0)
      return false;
    groups.insert(*group);
    return true;
  };
  DenseSet<Value> varying{body.getArgument(last)};
  SmallVector<Operation *> epilogue;
  bool reduction = false;
  for (auto &op : body.without_terminator()) {
    bool varies = false;
    if (op.walk([&](Operation *inner) {
            varies |= llvm::any_of(inner->getOperands(), [&](Value v) {
              return varying.contains(v);
            });
            bool safe;
            if (auto read = dyn_cast<memref::LoadOp>(inner))
              safe = record(read.getMemref(), reads);
            else if (auto store = dyn_cast<memref::StoreOp>(inner))
              safe = inner == &op && record(store.getMemref(), writes) &&
                     llvm::is_contained(store.getIndices(),
                                        body.getArgument(last));
            else
              safe = isa<scf::ForOp, scf::YieldOp>(inner) ||
                     (!inner->getNumRegions() && isMemoryEffectFree(inner));
            return safe ? WalkResult::advance() : WalkResult::interrupt();
          }).wasInterrupted())
      return;
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (varies)
        return;
      reduction |= loop.getNumRegionIterArgs() != 0;
    }
    if (varies) {
      varying.insert(op.getResults().begin(), op.getResults().end());
      epilogue.push_back(&op);
    }
  }
  if (!reduction || writes.empty() ||
      llvm::any_of(reads, [&](int64_t g) { return writes.contains(g); }))
    return;

  OpBuilder b(body.getTerminator());
  auto loc = space.getLoc();
  auto constant = [&](int64_t i) {
    return b.create<arith::ConstantIndexOp>(loc, i);
  };
  Value zero = constant(0), upper = constant(members), one = constant(1);
  auto loop = b.create<scf::ForOp>(loc, zero, upper, one);
  body.getArgument(last).replaceAllUsesWith(loop.getInductionVar());
  for (auto *op : epilogue)
    op->moveBefore(loop.getBody()->getTerminator());
  body.eraseArgument(last);
  space.eraseOperand(last);
  space.setAttr("axes", b.getDenseI64ArrayAttr(axes.asArrayRef().drop_back()));
}

struct InvariantRowsPass
    : PassWrapper<InvariantRowsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InvariantRowsPass)
  const CallFacts *facts;
  const RowMachine *machine;
  InvariantRowsPass(const CallFacts *facts, const RowMachine *machine) : facts(facts), machine(machine) {}
  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      shareReductions(fn, *facts);
      if (machine) packInvariantColumn(fn, *facts, *machine);
    }
  }
};
} // namespace

void addInvariantRowsPass(OpPassManager &pm, const CallFacts *facts, const RowMachine *machine) {
  pm.addPass(std::make_unique<InvariantRowsPass>(facts, machine));
}
} // namespace intentdsl::cpu
