#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"

namespace intentdsl::block {
using namespace mlir;

void hoistOwnerScalars(scf::ForOp loop,
                       llvm::function_ref<bool(Operation *)> isPlaced) {
  LoopLikeOpInterface region = cast<LoopLikeOpInterface>(loop.getOperation());
  moveLoopInvariantCode(
      region.getLoopRegions(),
      [&](Value v, Region *) { return region.isDefinedOutsideOfLoop(v); },
      [&](Operation *op, Region *) {
        return op->getNumResults() == 1 &&
               op->getResult(0).getType().isIntOrIndexOrFloat() &&
               !isPlaced(op) && isPure(op);
      },
      [&](Operation *op, Region *) { region.moveOutOfLoop(op); });
}

OwnerStrip stripMineOwner(RewriterBase &rw, scf::ForOp loop, int64_t width) {
  OpBuilder::InsertionGuard guard(rw);
  rw.setInsertionPoint(loop);
  Location loc = loop.getLoc();
  Value span = rw.create<arith::ConstantOp>(
      loc, rw.getIntegerAttr(loop.getInductionVar().getType(), width));
  auto tiles =
      rw.create<scf::ForOp>(loc, loop.getLowerBound(), loop.getUpperBound(),
                            span, loop.getInitArgs());
  for (NamedAttribute attr : loop->getDiscardableAttrs())
    tiles->setAttr(attr.getName(), attr.getValue());
  rw.setInsertionPointToStart(tiles.getBody());
  Value base = tiles.getInductionVar();
  // Clamp the increment before adding to avoid overflowing at the upper bound.
  Value remaining = rw.create<arith::SubIOp>(loc, loop.getUpperBound(), base);
  Value step = rw.create<arith::MinUIOp>(loc, remaining, span);
  Value end = rw.create<arith::AddIOp>(loc, base, step);
  auto points = rw.create<scf::ForOp>(loc, base, end, loop.getStep(),
                                      tiles.getRegionIterArgs());
  rw.eraseBlock(points.getBody());
  rw.inlineRegionBefore(loop.getRegion(), points.getRegion(),
                        points.getRegion().end());
  if (tiles.getNumResults()) {
    rw.setInsertionPointToEnd(tiles.getBody());
    rw.create<scf::YieldOp>(loc, points.getResults());
  }
  rw.replaceOp(loop, tiles.getResults());
  return {tiles, points};
}
} // namespace intentdsl::block
