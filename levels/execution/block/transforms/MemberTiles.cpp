#include "StripProjection.h"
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

SmallVector<Value> OwnerTiles::tileMembers(scf::ForOp source, const Values &env,
                                           Value mask, MemberStrip plan) {
  int64_t width = plan.width;
  SmallVector<Value> init;
  for (Value v : source.getInitArgs())
    init.push_back(broadcast(at(v, env), lifted(v)));
  Value limit = widen(at(source.getUpperBound(), env));
  if (isa<RankedTensorType>(limit.getType()))
    limit = reduce(limit, "max", 0);
  auto strip = b.create<scf::ForOp>(loc, widen(at(source.getLowerBound(), env)),
                                    limit, integer(width), init);
  strip->setAttr(symbol("runtime_range"), b.getUnitAttr());
  memberStrips.push_back(strip);
  b.setInsertionPointToStart(strip.getBody());
  Value indices = stepped(strip.getInductionVar(), width);
  auto lo = getConstantIntValue(source.getLowerBound());
  auto hi = getConstantIntValue(source.getUpperBound());
  bool full = plan.reduction && lo && hi && *lo >= 0 && *hi >= *lo &&
              (*hi - *lo) % width == 0;
  Value inside;
  if (!full || plan.extreme)
    inside = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, indices,
                                     like(limit, indices.getType()));
  if (!full && plan.reduction)
    indices = select(inside, indices,
                     like(b.create<arith::SubIOp>(loc, limit, integer(1)),
                          indices.getType()));
  StripProjection s{*this, env, width, mask, inside, plan.reduction};
  auto scope = b.create<scf::ExecuteRegionOp>(loc, TypeRange{});
  scope.getRegion().takeBody(source.getRegion());
  Block &points = scope.getRegion().front();
  s.placements[points.getArgument(0)] = {indices, Axis::Member};
  auto yield = cast<scf::YieldOp>(points.getTerminator());
  // Reassociate only the single-use combiners proved by matchReduction.
  if (plan.extreme) {
    Value candidate = yield.getOperand(plan.extreme->value)
                          .getDefiningOp<arith::SelectOp>()
                          .getFalseValue();
    yield->setOperands(candidate);
    for (auto *op = yield->getPrevNode(); op;) {
      auto *prev = op->getPrevNode();
      if (isOpTriviallyDead(op))
        op->erase();
      op = prev;
    }
  } else
    for (auto [i, state] : llvm::enumerate(strip.getRegionIterArgs())) {
      auto comb = cast<arith::AddIOp>(yield.getOperand(i).getDefiningOp());
      Value arg = points.getArgument(i + 1);
      yield->setOperand(i,
                        comb.getLhs() == arg ? comb.getRhs() : comb.getLhs());
      comb.erase();
    }
  RewritePatternSet patterns(fn.getContext());
  populateStripProjection(patterns, s);
  walkAndApplyPatterns(scope, FrozenRewritePatternSet(std::move(patterns)));
  SmallVector<Value> next;
  if (plan.extreme)
    next = reduceWinners(s, s.get(yield.getOperand(0)), indices, strip,
                         *plan.extreme);
  else
    for (auto [term, acc] :
         llvm::zip_equal(yield.getOperands(), strip.getRegionIterArgs())) {
      auto fragment = s.get(term);
      Axis axis = s.join(fragment.axis, Axis::Member);
      Value v = s.expand(fragment, axis);
      if (inside) {
        Value zero = like(b.create<arith::ConstantIntOp>(loc, 0, 32), v.getType());
        v = select(s.expand({inside, Axis::Member}, axis), v, zero);
      }
      auto sum = reduce(v, "sum", axis == Axis::Both ? 1 : 0);
      next.push_back(b.create<arith::AddIOp>(loc, acc, like(sum, acc.getType())));
    }
  IRRewriter rw(b);
  rw.eraseOp(yield);
  // Uses of all bound block arguments have been converted at their uses.
  rw.inlineBlockBefore(&points, scope,
                       SmallVector<Value>(points.getNumArguments()));
  rw.eraseOp(scope);
  if (!init.empty())
    b.create<scf::YieldOp>(loc, next);
  b.setInsertionPointAfter(strip);
  return SmallVector<Value>(strip.getResults());
}
} // namespace intentdsl::block
