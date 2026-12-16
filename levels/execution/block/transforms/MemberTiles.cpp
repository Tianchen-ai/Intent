#include "StripProjection.h"
#include "IndexedCarries.h"
#include "StripPrefix.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/AtomicFolds.h"
#include "intentdsl/levels/structured/shared/ir/Moments.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block {
namespace {
// Reduce positions first. Recovering the winning bits preserves signed zero
// and NaN payloads even on targets without a native gather primitive.
static SmallVector<Value> reduceWinners(StripProjection &s, Fragment candidate,
                                        Value positions, scf::ForOp strip,
                                        ExtremeCarry carry) {
  auto &t = s.t;
  Axis domain = candidate.axis == Axis::Owner || candidate.axis == Axis::Both
                    ? Axis::Both
                    : Axis::Member;
  unsigned axis = domain == Axis::Both ? 1 : 0;
  Value x = s.expand(candidate, domain),
        live = s.expand({s.inside, Axis::Member}, domain);
  Value index = s.expand({positions, Axis::Member}, domain);
  auto cmp = [&](arith::CmpFPredicate pred, Value a, Value b) -> Value {
    return t.b.create<arith::CmpFOp>(t.loc, pred, a, b);
  };
  auto broadcastResult = [&](Value v) { return t.broadcast(v, x.getType()); };
  auto element = cast<FloatType>(t.elem(x.getType()));
  Value nan = cmp(arith::CmpFPredicate::UNO, x, x);
  Value invalid = t.b.create<arith::AndIOp>(t.loc, nan, live);
  Value neutral = t.b.create<arith::ConstantOp>(
      t.loc,
      t.b.getFloatAttr(element, APFloat::getInf(element.getFloatSemantics(),
                                                carry.maximum)));
  Value clean = t.select(live, t.select(nan, t.like(neutral, x.getType()), x),
                         t.like(neutral, x.getType()));
  Value peak = t.reduce(clean, carry.maximum ? "max" : "min", axis);
  Value equal = t.b.create<arith::AndIOp>(
      t.loc, live, cmp(arith::CmpFPredicate::OEQ, x, broadcastResult(peak)));
  Value anyNan = t.reduce(invalid, "max", axis);
  Value eligible =
      t.select(t.broadcast(anyNan, live.getType()), invalid, equal);
  Value position = t.reduce(
      t.select(eligible, index, t.like(t.integer(INT64_MAX), index.getType())),
      "min", axis);
  Value hit = t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::eq, index,
                                        t.broadcast(position, index.getType()));
  hit = t.b.create<arith::AndIOp>(t.loc, hit, live);
  Type bitsType = s.type(domain, t.b.getIntegerType(element.getWidth()));
  Value bits = t.b.create<arith::BitcastOp>(t.loc, bitsType, x);
  Value zero = t.b.create<arith::ConstantIntOp>(t.loc, 0, element.getWidth());
  Value selected = t.select(hit, bits, t.like(zero, bitsType));
  if (element.getWidth() < 32)
    selected = t.b.create<arith::ExtUIOp>(
        t.loc, s.type(domain, t.b.getI32Type()), selected);
  Value one = t.reduce(selected, "sum", axis);
  if (element.getWidth() < 32)
    one = t.b.create<arith::TruncIOp>(
        t.loc,
        domain == Axis::Both
            ? s.type(Axis::Owner, t.b.getIntegerType(element.getWidth()))
            : Type(t.b.getIntegerType(element.getWidth())),
        one);
  Value winner = t.b.create<arith::BitcastOp>(
      t.loc,
      domain == Axis::Both ? s.type(Axis::Owner, element) : Type(element), one);
  SmallVector<Value> next(strip.getRegionIterArgs());
  Value prev = next[carry.value], pi = next[carry.index];
  position = t.like(position, pi.getType());
  winner = t.like(winner, prev.getType());
  Value leftNan = cmp(arith::CmpFPredicate::UNO, prev, prev),
        rightNan = cmp(arith::CmpFPredicate::UNO, winner, winner);
  Value earlier =
      t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::sle, pi, position);
  Value better =
      cmp(carry.maximum ? arith::CmpFPredicate::OGT : arith::CmpFPredicate::OLT,
          prev, winner);
  Value tie = t.b.create<arith::AndIOp>(
      t.loc, earlier, cmp(arith::CmpFPredicate::OEQ, prev, winner));
  Value prefer =
      t.select(leftNan,
               t.select(rightNan, earlier,
                        t.like(t.b.create<arith::ConstantIntOp>(t.loc, 1, 1),
                               earlier.getType())),
               t.b.create<arith::OrIOp>(t.loc, better, tie));
  next[carry.value] = t.select(prefer, prev, winner);
  next[carry.index] = t.select(prefer, pi, position);
  return next;
}
} // namespace

FailureOr<SmallVector<Value>> OwnerTiles::projectMemberPoints(
    StripProjection &s, scf::ForOp source, std::optional<ExtremeCarry> extreme) {
  int64_t width = s.width;
  bool indexedMap = bool(indexedMemberUpdate(source));
  if (indexedMap)
    s.reduction = false;
  s.memberPayload = indexedCarryExtent(source);
  auto prefix = matchPrefixCarry(source);
  if (isMemoryPrefix(source)) {
    s.memoryPrefix = source.getInitArgs().front().getDefiningOp();
    auto kind = source->getAttrOfType<StringAttr>("block.indexed_prefix");
    s.indexedPrefix = kind && kind.getValue() == "sorted_memory"
                          ? IndexedPrefix::SortedMemory
                          : IndexedPrefix::Memory;
  } else if (auto strategy = source->getAttrOfType<StringAttr>("block.indexed_prefix")) {
    s.indexedPrefix = strategy.getValue() == "pairwise" ? IndexedPrefix::Pairwise
                                                       : IndexedPrefix::Sorted;
  }
  if (prefix) {
    Value carriedView =
        s.memoryPrefix ? cast<kir::OwnerSlice>(s.memoryPrefix).getOwnerView()
                       : Value();
    bool hoistExtraReads = s.indexedPrefix != IndexedPrefix::SortedMemory &&
                           !(s.indexedPrefix == IndexedPrefix::Sorted &&
                             !access.nativeTileGather);
    stagePrefixPoints(source, *prefix, carriedView, hoistExtraReads);
    program->setAttr("block.prefix_pipeline", b.getUnitAttr());
  }
  if (s.memberPayload || prefix)
    s.singleOwner = true;
  Value limit = widen(s.capture(source.getUpperBound()));
  if (isa<RankedTensorType>(limit.getType()))
    limit = reduce(limit, "max", 0);
  Value begin = widen(s.capture(source.getLowerBound()));
  auto split = space.getAttrOfType<IntegerAttr>("block.fold_split");
  bool tiledMap = space.hasAttr("block.map_strip");
  Value panelOffset;
  if (tiledMap) {
    panelOffset = split ? b.create<arith::MulIOp>(loc, pid(1), integer(width))
                        : begin;
  } else if (split) {
    int64_t extent = atomicFoldExtent(&space);
    int64_t span = llvm::divideCeil(extent, split.getInt() * width) * width;
    begin = b.create<arith::MulIOp>(loc, pid(1), integer(span));
    Value end = b.create<arith::AddIOp>(loc, begin, integer(span));
    limit = b.create<arith::MinSIOp>(loc, limit, end);
  }
  auto [strip, domain] =
      tiledMap ? s.createRange(source, integer(0), integer(width))
               : s.createRange(source, begin, limit);
  for (StringRef attr : {"kir.reassociate", "block.online_normalization"})
    if (auto value = source->getAttr(attr); value &&
        space.hasAttr("block.row_projection"))
      strip->setAttr(attr, value);
  memberStrips.push_back(strip);
  s.memberAnchor = strip;
  Value stripBase = tiledMap ? Value(b.create<arith::AddIOp>(
                                   loc, panelOffset, domain.getLowerBound()))
                             : domain.getLowerBound();
  Value indices = stepped(stripBase, width);
  auto lo = getConstantIntValue(source.getLowerBound());
  auto hi = getConstantIntValue(source.getUpperBound());
  bool full = (s.reduction || indexedMap || tiledMap ||
               space.hasAttr("block.row_projection")) &&
              lo && hi && *lo >= 0 && *hi >= *lo &&
              (!tiledMap || *lo == 0) &&
              (*hi - *lo) % width == 0;
  Value inside;
  if (!full || extreme)
    inside = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, indices,
                                     like(limit, indices.getType()));
  if (!full && s.reduction)
    indices = select(inside, indices,
                     like(b.create<arith::SubIOp>(loc, limit, integer(1)),
                          indices.getType()));
  s.inside = inside;
  if (indexedMap)
    s.full = !inside && exactOwners && s.active == active;
  domain.getRegion().takeBody(source.getRegion());
  Block &points = *domain.getBody();
  s.placements[points.getArgument(0)] = {indices, Axis::Member};
  auto yield = cast<scf::YieldOp>(points.getTerminator());
  struct Reduction {
    StringRef algebra;
    TypedAttr neutral;
    arith::FastMathFlagsAttr fastmath;
  };
  SmallVector<Reduction> reductions;
  bool moments = source->hasAttr("block.moments");
  // Reassociate only the single-use combiners proved by matchReduction.
  if (indexedMap) {
    Value old = strip.getRegionIterArgs().front();
    PatternRewriter rw(fn.getContext());
    auto put = yield.getOperand(0).getDefiningOp<tensor::InsertOp>();
    yield->setOperands(put.getScalar());
    rw.eraseOp(put);
    for (auto read : llvm::make_early_inc_range(points.getOps<tensor::ExtractOp>())) {
      assert(read.getTensor() == points.getArgument(1));
      s.replace(read, old, Axis::Both, rw);
    }
  } else if (moments) {
    auto sample = momentSample(points);
    if (!sample)
      return source.emitError("moments carry has no sample"), failure();
    yield->setOperands(sample);
    for (auto *op = yield->getPrevNode(); op;) {
      auto *previous = op->getPrevNode();
      if (isOpTriviallyDead(op))
        op->erase();
      op = previous;
    }
  } else if (extreme) {
    Value candidate = yield.getOperand(extreme->value)
                          .getDefiningOp<arith::SelectOp>()
                          .getFalseValue();
    yield->setOperands(candidate);
    for (auto *op = yield->getPrevNode(); op;) {
      auto *prev = op->getPrevNode();
      if (isOpTriviallyDead(op))
        op->erase();
      op = prev;
    }
  } else if (!prefix)
    for (auto [i, state] : llvm::enumerate(strip.getRegionIterArgs())) {
      Operation *comb = yield.getOperand(i).getDefiningOp();
      StringRef algebra = isa<arith::MinSIOp>(comb) ? "min"
                          : isa<arith::MaxSIOp, arith::MaxNumFOp>(comb) ? "max"
                                                                      : "sum";
      auto element = elem(state.getType());
      TypedAttr neutral;
      if (isa<arith::MaxNumFOp>(comb))
        neutral = b.getFloatAttr(element, -INFINITY);
      else if (isa<arith::AddFOp>(comb))
        neutral = b.getFloatAttr(element, 0);
      else if (s.memberPayload) {
        neutral = *arith::getNeutralElement(comb);
        if (auto splat = dyn_cast<SplatElementsAttr>(neutral))
          neutral = splat.getSplatValue<TypedAttr>();
      } else {
        neutral = b.getIntegerAttr(element, algebra == "min" ? INT32_MAX
                                          : algebra == "max" ? INT32_MIN : 0);
      }
      reductions.push_back({algebra, neutral,
                            comb->getAttrOfType<arith::FastMathFlagsAttr>("fastmath")});
      Value arg = points.getArgument(i + 1);
      yield->setOperand(i, comb->getOperand(comb->getOperand(0) == arg ? 1 : 0));
      comb->erase();
    }
  RewritePatternSet patterns(fn.getContext());
  populateStripProjection(patterns, s);
  if (prefix)
    populateStripPrefixes(patterns, s, points.getArgument(1),
                          s.memoryPrefix ? Value() : strip.getRegionIterArgs().front(),
                          *prefix);
  walkAndApplyPatterns(domain, FrozenRewritePatternSet(std::move(patterns)));
  b.setInsertionPoint(yield);
  SmallVector<Value> next;
  if (indexedMap) {
    Value old = strip.getRegionIterArgs().front();
    Value value = s.expand(s.get(yield.getOperand(0)), Axis::Both);
    next.push_back(inside ? select(s.expand({inside, Axis::Member}, Axis::Both),
                                   value, old)
                          : value);
  } else if (moments) {
    Value sample = s.expand(s.get(yield.getOperand(0)), Axis::Both);
    Value mask = s.mask(Axis::Both);
    if (!mask)
      mask = like(b.create<arith::ConstantIntOp>(loc, 1, 1),
                  s.type(Axis::Both, b.getI1Type()));
    auto count = shaped({rows}, b.getI32Type());
    auto floatRow = shaped({rows}, b.getF32Type());
    auto type = TupleType::get(b.getContext(), {count, floatRow, floatRow});
    auto summary = b.create<iblock::Dialect_summary_reduceOp>(loc, type, sample, mask);
    Value bn = b.create<iblock::Dialect_summary_fieldOp>(loc, count, summary, 0);
    Value bm = b.create<iblock::Dialect_summary_fieldOp>(loc, floatRow, summary, 1);
    Value bv = b.create<iblock::Dialect_summary_fieldOp>(loc, floatRow, summary, 2);
    auto state = strip.getRegionIterArgs();
    auto merged = shared::mergeMoments(
        b, loc, {state[0], state[1], state[2]}, {bn, bm, bv},
        [&](Value x, Type type) { return like(x, type); },
        [&](Value cond, Value x, Value y) { return select(cond, x, y); });
    next.assign(merged.begin(), merged.end());
  } else if (extreme)
    next = reduceWinners(s, s.get(yield.getOperand(0)), indices, strip,
                         *extreme);
  else if (s.memoryPrefix)
    writeMemoryPrefix(s);
  else if (prefix)
    next.push_back(yield.getOperand(0));
  else
    for (auto [term, acc, reduction] : llvm::zip_equal(
             yield.getOperands(), strip.getRegionIterArgs(), reductions)) {
      auto [algebra, identity, fastmath] = reduction;
      auto fragment = s.get(term);
      Axis axis = s.join(fragment.axis, Axis::Member);
      Value v = s.expand(fragment, axis, s.memberPayload);
      if (inside) {
        Value neutral = b.create<arith::ConstantOp>(loc, identity);
        Value live = s.expand({inside, Axis::Member}, axis, s.memberPayload);
        v = select(live, v, like(neutral, v.getType()));
      }
      auto sum = reduce(v, algebra, s.memberPayload || axis == Axis::Both ? 1 : 0);
      Value total = s.memberPayload ? broadcast(sum, acc.getType(), 1)
                                    : like(sum, acc.getType());
      if (isa<FloatType>(elem(acc.getType()))) {
        auto flags = fastmath ? fastmath.getValue() : arith::FastMathFlags::none;
        next.push_back(algebra == "max"
                           ? Value(b.create<arith::MaxNumFOp>(loc, acc, total, flags))
                           : Value(b.create<arith::AddFOp>(loc, acc, total, flags)));
      } else if (algebra == "min")
        next.push_back(b.create<arith::MinSIOp>(loc, acc, total));
      else if (algebra == "max")
        next.push_back(b.create<arith::MaxSIOp>(loc, acc, total));
      else
        next.push_back(b.create<arith::AddIOp>(loc, acc, total));
    }
  IRRewriter rw(b);
  rw.eraseOp(yield);
  // Projected values dominate their uses independently of the scalar IV.
  rw.inlineBlockBefore(&points, domain,
                       SmallVector<Value>(points.getNumArguments()));
  rw.eraseOp(strip.getBody()->getTerminator());
  rw.eraseOp(domain);
  b.setInsertionPointToEnd(strip.getBody());
  b.create<scf::YieldOp>(loc, next);
  b.setInsertionPointAfter(strip);
  if (s.memberPayload && access.nativeTileHistogram &&
      (!prefix || s.indexedPrefix == IndexedPrefix::Pairwise))
    useNativeHistograms(strip);
  return SmallVector<Value>(strip.getResults());
}
} // namespace intentdsl::block
