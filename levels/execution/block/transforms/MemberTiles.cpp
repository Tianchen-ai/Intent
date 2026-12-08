#include "StripProjection.h"
#include "IndexedCarries.h"
#include "StripPrefix.h"
#include "intentdsl/levels/execution/block/ir/AtomicFolds.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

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
  s.memberPayload = indexedCarryExtent(source);
  auto prefix = matchPrefixCarry(source);
  if (isMemoryPrefix(source)) {
    s.memoryPrefix = source.getInitArgs().front().getDefiningOp();
    s.indexedPrefix = IndexedPrefix::Memory;
  } else if (auto strategy = source->getAttrOfType<StringAttr>("block.indexed_prefix")) {
    s.indexedPrefix = strategy.getValue() == "pairwise" ? IndexedPrefix::Pairwise
                                                       : IndexedPrefix::Sorted;
  }
  if (prefix) {
    stagePrefixPoints(source, *prefix);
    program->setAttr("block.prefix_pipeline", b.getUnitAttr());
  }
  if (s.memberPayload || prefix)
    s.singleOwner = true;
  Value limit = widen(at(source.getUpperBound(), s.captures));
  if (isa<RankedTensorType>(limit.getType()))
    limit = reduce(limit, "max", 0);
  Value begin = widen(at(source.getLowerBound(), s.captures));
  auto split = space.getAttrOfType<IntegerAttr>("block.fold_split");
  if (split) {
    int64_t extent = atomicFoldExtent(&space);
    int64_t span = llvm::divideCeil(extent, split.getInt() * width) * width;
    begin = b.create<arith::MulIOp>(loc, pid(1), integer(span));
    Value end = b.create<arith::AddIOp>(loc, begin, integer(span));
    limit = b.create<arith::MinSIOp>(loc, limit, end);
  }
  auto [strip, domain] = s.createRange(source, begin, limit);
  memberStrips.push_back(strip);
  s.memberAnchor = strip;
  Value indices = stepped(domain.getLowerBound(), width);
  auto lo = getConstantIntValue(source.getLowerBound());
  auto hi = getConstantIntValue(source.getUpperBound());
  bool full = s.reduction && lo && hi && *lo >= 0 && *hi >= *lo &&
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
  domain.getRegion().takeBody(source.getRegion());
  Block &points = *domain.getBody();
  s.placements[points.getArgument(0)] = {indices, Axis::Member};
  auto yield = cast<scf::YieldOp>(points.getTerminator());
  TypedAttr identity;
  arith::FastMathFlagsAttr fastmath;
  // Reassociate only the single-use combiners proved by matchReduction.
  if (extreme) {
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
      Value arg = points.getArgument(i + 1);
      yield->setOperand(i, comb->getOperand(comb->getOperand(0) == arg ? 1 : 0));
      if (s.memberPayload) {
        identity = *arith::getNeutralElement(comb);
        if (auto splat = dyn_cast<SplatElementsAttr>(identity))
          identity = splat.getSplatValue<TypedAttr>();
        if (auto add = dyn_cast<arith::AddFOp>(comb))
          fastmath = add.getFastmathAttr();
      }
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
  if (extreme)
    next = reduceWinners(s, s.get(yield.getOperand(0)), indices, strip,
                         *extreme);
  else if (s.memoryPrefix)
    writeMemoryPrefix(s);
  else if (prefix)
    next.push_back(yield.getOperand(0));
  else
    for (auto [term, acc] :
         llvm::zip_equal(yield.getOperands(), strip.getRegionIterArgs())) {
      auto fragment = s.get(term);
      Axis axis = s.join(fragment.axis, Axis::Member);
      Value v = s.expand(fragment, axis, s.memberPayload);
      if (inside) {
        Value zero = s.memberPayload
                         ? Value(b.create<arith::ConstantOp>(
                               loc, identity))
                         : Value(b.create<arith::ConstantIntOp>(loc, 0, 32));
        Value live = s.expand({inside, Axis::Member}, axis, s.memberPayload);
        v = select(live, v, like(zero, v.getType()));
      }
      auto sum = reduce(v, "sum", s.memberPayload || axis == Axis::Both ? 1 : 0);
      Value total = s.memberPayload ? broadcast(sum, acc.getType(), 1)
                                    : like(sum, acc.getType());
      next.push_back(fastmath
                         ? Value(b.create<arith::AddFOp>(loc, acc, total,
                                                        fastmath.getValue()))
                         : Value(b.create<arith::AddIOp>(loc, acc, total)));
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
