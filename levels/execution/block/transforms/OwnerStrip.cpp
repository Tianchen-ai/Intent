#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace intentdsl::block {
mlir::Value momentSample(mlir::Block &body) {
  for (auto delta : body.getOps<mlir::arith::SubFOp>())
    if (delta->hasAttr("block.moment_sample"))
      return delta.getLhs();
  return {};
}

llvm::SmallVector<mlir::Operation *> momentTerms(mlir::scf::ForOp loop) {
  auto &body = *loop.getBody();
  auto sample = momentSample(body);
  if (!loop->hasAttr("block.moments") || !sample || loop.getNumResults() != 3)
    return {};

  llvm::SmallPtrSet<mlir::Operation *, 8> terms;
  auto visit = [&](auto &self, mlir::Value value) -> void {
    auto *def = value.getDefiningOp();
    if (!def || def->getBlock() != &body || !terms.insert(def).second)
      return;
    for (auto operand : def->getOperands())
      self(self, operand);
  };
  visit(visit, sample);
  llvm::SmallVector<mlir::Operation *> ordered;
  for (auto &op : body.without_terminator())
    if (terms.contains(&op))
      ordered.push_back(&op);
  return ordered;
}
} // namespace intentdsl::block
