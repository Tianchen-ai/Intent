#include "StripProjection.h"
#include "StripContraction.h"
#include "StripPrefix.h"
#include "llvm/Support/SaveAndRestore.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

namespace intentdsl::block {
namespace {
// Normalize the projected range before the strip consumes it. The strip
// converts each panel ordinal back into the physical coordinate of lane 0.
struct CountPanels : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    auto span = loop->getAttrOfType<IntegerAttr>("block.counted_panels");
    if (!span)
      return failure();
    auto loc = loop.getLoc();
    auto count = [&](Value bound, int64_t bias) -> Value {
      int64_t width = span.getInt();
      if (auto constant = getConstantIntValue(bound)) {
        int64_t value = *constant + bias;
        int64_t q = value / width - (value % width < 0);
        return rw.create<arith::ConstantIntOp>(loc, q, 32);
      }
      if (bias)
        bound = rw.create<arith::AddIOp>(
            loc, bound, rw.create<arith::ConstantIntOp>(loc, bias, 64));
      Value widthValue = rw.create<arith::ConstantIntOp>(loc, width, 64);
      auto quotient = rw.create<arith::FloorDivSIOp>(loc, bound, widthValue);
      return rw.create<arith::TruncIOp>(loc, rw.getI32Type(), quotient);
    };
    Value begin = count(loop.getLowerBound(), 0);
    Value end = count(loop.getUpperBound(), span.getInt() - 1);
    auto replacement = rw.create<scf::ForOp>(
        loc, begin, end, rw.create<arith::ConstantIntOp>(loc, 1, 32),
        loop.getInitArgs());
    rw.replaceOp(loop, replacement.getResults());
    return success();
  }
};
} // namespace

OwnerStrip StripProjection::createRange(scf::ForOp source, Value lower,
                                         Value upper, bool counted) {
  auto &b = t.b;
  Location loc = source.getLoc();
  SmallVector<Value> init;
  for (Value seed : memoryPrefix ? ValueRange() : ValueRange(source.getInitArgs())) {
    Value tile = t.broadcast(t.at(seed, captures), t.lifted(seed));
    if (memberPayload)
      tile = t.reshapeTile(tile, {memberPayload});
    init.push_back(tile);
  }
  auto range = b.create<scf::ForOp>(loc, lower, upper, t.integer(1), init);
  PatternRewriter rw(b.getContext());
  if (counted) {
    range->setAttr("block.counted_panels", b.getI64IntegerAttr(width));
    auto next = std::next(range->getIterator());
    rw.setInsertionPoint(range);
    if (failed(CountPanels(b.getContext()).matchAndRewrite(range, rw)))
      llvm_unreachable("counted panel range requires a span");
    range = cast<scf::ForOp>(&*std::prev(next));
  }
  auto strip = stripMineOwner(rw, range, width, counted ? upper : Value());
  strip.tiles->setAttr(t.symbol("runtime_range"), b.getUnitAttr());
  b.setInsertionPoint(strip.points);
  return strip;
}

bool isOwnerStrip(Operation &op) {
  return isa<scf::ForOp>(op) &&
         (op.hasAttr("block.member_strip") ||
          op.hasAttr("block.selection_capacity") ||
          op.hasAttr("block.contribution_width"));
}

LogicalResult OwnerTiles::projectStrip(scf::ForOp source, Values &env, Value mask) {
  llvm::SaveAndRestore<bool> fragments(blockFragments, true);
  if (source->hasAttr("block.selection_capacity")) {
    if (auto width = selectionStripWidth(source, rows))
      return projectSelection(source, env, mask, width);
    auto serial = serialLoop(source, env, mask);
    for (auto [original, value] :
         llvm::zip_equal(source.getResults(), serial))
      env[original] = value;
    return success();
  }
  auto members = source->getAttrOfType<IntegerAttr>("block.member_strip");
  if (members && source.getNumResults() == 0 &&
      uniformRowPublication(source, env, mask))
    return success();

  auto guard = members ? OwnerGuardRange{} : guardedOwnerRange(source);
  // Keep the logical graph intact for later uses, row reuse and nested replay.
  // Only the clone's point region is consumed by per-op tile patterns.
  OpBuilder staging(source);
  auto points = cast<scf::ForOp>(staging.clone(*source));
  auto width = members ? members
      : source->getAttrOfType<IntegerAttr>("block.contribution_width");
  StripProjection projection{*this, env, width.getInt(), mask, {},
                             source.getNumResults() != 0};
  auto values = members ? projectMemberPoints(projection, points, stableExtreme(points))
                        : projectPanelPoints(projection, points, guard);
  points.erase();
  if (failed(values))
    return failure();
  if (isMemoryPrefix(source))
    return success();
  for (auto [result, tile] : llvm::zip_equal(source.getResults(), *values)) {
    if (projection.memberPayload)
      tile = reshapeTile(tile, {1, projection.memberPayload});
    env[result] = tile;
  }
  return success();
}
} // namespace intentdsl::block
