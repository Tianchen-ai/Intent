#include "StripProjection.h"
#include "OwnerConversion.h"
#include "StripContraction.h"
#include "StripPrefix.h"

namespace intentdsl::block {
// Split common and fringe contributions in increasing member order.
void partitionOwnerFolds(Operation *space, unsigned axis, int64_t rows,
                         int64_t span) {
  auto &body = space->getRegion(0).front();
  auto owner = body.getArgument(axis);
  for (auto loop : llvm::make_early_inc_range(body.getOps<scf::ForOp>())) {
    if (!loop->hasAttr("kir.reassociate") || !analyzeFold(loop, /*paired=*/true))
      continue;
    Value hi = loop.getUpperBound(), cap = hi;
    bool suffix = loop.getLowerBound() == owner &&
                  sharedCoordinate(hi, owner, loop, rows);
    if (!suffix) {
      if (causalPrefixOwner(loop) != owner)
        continue;
      auto branch = hi.getDefiningOp<scf::IfOp>();
      cap = branch.getCondition().getDefiningOp<arith::CmpIOp>().getRhs();
      if (!sharedCoordinate(cap, owner, loop, rows))
        continue;
    }
    auto loc = loop.getLoc();
    OpBuilder b(loop);
    Value width = b.create<arith::ConstantIndexOp>(loc, std::max(rows, span));
    Value base = b.create<arith::MulIOp>(
        loc, b.create<arith::FloorDivSIOp>(loc, owner, width), width);
    if (suffix)
      base = b.create<arith::AddIOp>(loc, base, width);
    Value cut = b.create<arith::MinSIOp>(loc, cap, base);
    IRMapping map;
    auto first = cast<scf::ForOp>(b.clone(*loop, map));
    first.setUpperBound(cut);
    loop.setLowerBound(cut);
    loop.getInitArgsMutable().assign(first.getResults());
  }
}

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
    Value tile = capture(seed);
    // A payload carry has already been laid out by its defining operation.
    // Its original seed may be an argument of a block unlinked by conversion.
    if (!isa<RankedTensorType>(seed.getType()))
      tile = t.broadcast(tile, t.lifted(seed));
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


namespace {
struct ConvertStrip : OpConversionPattern<scf::ForOp> {
  ConvertStrip(MLIRContext *ctx, OwnerConversion &c)
      : OpConversionPattern(ctx, /*benefit=*/2), c(c) {}

  LogicalResult matchAndRewrite(scf::ForOp source, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto members = source->getAttrOfType<IntegerAttr>("block.member_strip");
    auto panel = source->getAttrOfType<IntegerAttr>("block.contribution_width");
    if (!members && !panel)
      return failure();
    auto &t = c.tiles;
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(source);
    auto capture = [&](Value value) {
      for (auto [original, converted] :
           llvm::zip_equal(source->getOperands(), adaptor.getOperands()))
        if (original == value)
          return converted;
      return rw.getRemappedValue(value);
    };
    auto guard = c.panelRanges.lookup(source);
    OpBuilder staging(source);
    IRMapping mapping;
    auto points = cast<scf::ForOp>(staging.clone(*source, mapping));
    StripProjection projection{t, capture, (members ? members : panel).getInt(),
                               t.active, {}, source.getNumResults() != 0};
    DenseMap<Value, int64_t> payloads;
    DenseSet<Value> shared;
    if (panel)
      source.walk([&](Operation *op) {
        for (Value value : op->getResults()) {
          Value cloned = mapping.lookup(value);
          if (auto extent = c.memberExtents.lookup(value))
            payloads[cloned] = llvm::PowerOf2Ceil(extent);
          if (c.sharedCoordinates.contains(value))
            shared.insert(cloned);
        }
      });
    projection.payloads = &payloads;
    projection.shared = &shared;
    bool rectangularFold = panel && t.space.hasAttr("block.row_projection") &&
                           !guard.lower.value && !guard.upper.value &&
                           getConstantIntValue(source.getLowerBound()) == 0 &&
                           getConstantIntValue(source.getUpperBound()).has_value() &&
                           llvm::all_of(source.getResultTypes(), [](Type type) {
                             return isa<FloatType>(type);
                           });
    auto results = members || rectangularFold
                       ? t.projectMemberPoints(projection, points, c.extremes.lookup(source))
                       : t.projectPanelPoints(projection, points, guard,
                                              c.panelFolds.find(source)->second,
                                              mapping);
    points.erase();
    if (failed(results))
      return failure();
    if (isMemoryPrefix(source)) {
      auto read = source.getInitArgs().front().getDefiningOp();
      auto *write = *source.getResult(0).getUsers().begin();
      rw.eraseOp(write);
      rw.eraseOp(source);
      rw.eraseOp(read);
      return success();
    }
    if (projection.memberPayload)
      for (Value &result : *results)
        result = t.reshapeTile(result, {1, projection.memberPayload});
    rw.replaceOp(source, *results);
    return success();
  }
  OwnerConversion &c;
};
} // namespace

void populateOwnerStripConversions(RewritePatternSet &patterns,
                                   OwnerConversion &conversion) {
  patterns.add<ConvertStrip>(patterns.getContext(), conversion);
}
} // namespace intentdsl::block
