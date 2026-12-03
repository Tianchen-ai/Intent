#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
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
  explicit InvariantRowsPass(const CallFacts *facts) : facts(facts) {}
  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>())
      shareReductions(fn, *facts);
  }
};
} // namespace

void addInvariantRowsPass(OpPassManager &pm, const CallFacts *facts) {
  pm.addPass(std::make_unique<InvariantRowsPass>(facts));
}
} // namespace intentdsl::cpu
