#include "intentdsl/levels/structured/shared/ir/GuardedRange.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include <cmath>

namespace intentdsl::shared {
using namespace mlir;
namespace {
void collectGuardBounds(Value predicate, scf::ForOp loop, OwnerGuardRange &range) {
  if (auto conjunction = predicate.getDefiningOp<arith::AndIOp>()) {
    collectGuardBounds(conjunction.getLhs(), loop, range);
    collectGuardBounds(conjunction.getRhs(), loop, range);
    return;
  }
  auto cmp = predicate.getDefiningOp<arith::CmpIOp>();
  if (!cmp)
    return;
  Value iv = loop.getInductionVar();
  bool ivOnLeft = cmp.getLhs() == iv;
  if (!ivOnLeft && cmp.getRhs() != iv)
    return;
  Value bound = ivOnLeft ? cmp.getRhs() : cmp.getLhs();
  if (!loop.isDefinedOutsideOfLoop(bound))
    return;
  using P = arith::CmpIPredicate;
  auto pred = cmp.getPredicate();
  bool less = pred == P::sle || pred == P::slt;
  if (!less && pred != P::sge && pred != P::sgt)
    return;
  if (less == ivOnLeft)
    range.upper = {bound, pred == P::sle || pred == P::sge};
  else if (getConstantIntValue(loop.getStep()) == 1)
    range.lower = {bound, pred == P::sle || pred == P::sge};
}

bool hasNeutralValue(Value v, Operation *combine) {
  if (auto splat = v.getDefiningOp<kir::OwnerLaneSplat>())
    v = splat.getSplatValue();
  auto constant = v.getDefiningOp<arith::ConstantOp>();
  auto element = constant ? dyn_cast<FloatAttr>(constant.getValue()) : FloatAttr();
  if (!element)
    return false;
  const APFloat value = element.getValue();
  if (isa<arith::MaxNumFOp, arith::MaximumFOp>(combine))
    return value.isInfinity() && value.isNegative();
  return isa<arith::AddFOp>(combine) && value.isZero() && !value.isNegative();
}

Value contributionGuard(Value term, Operation *combine) {
  if (isa<arith::AddFOp>(combine))
    while (auto *cast = term.getDefiningOp()) {
      if (!isa<arith::TruncFOp, arith::ExtFOp>(cast))
        break;
      term = cast->getOperand(0);
    }
  if (auto select = term.getDefiningOp<arith::SelectOp>();
      select && hasNeutralValue(select.getFalseValue(), combine))
    return select.getCondition();
  if (auto branch = term.getDefiningOp<scf::IfOp>();
      branch && branch.getNumResults() == 1 && !branch.getElseRegion().empty() &&
      hasNeutralValue(branch.elseYield().getOperand(0), combine))
    return branch.getCondition();
  return {};
}

bool maySkip(Operation *op) {
  if (isMemoryEffectFree(op) ||
      op->hasTrait<OpTrait::HasRecursiveMemoryEffects>())
    return true;
  auto memory = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memory)
    return false;
  SmallVector<MemoryEffects::EffectInstance> effects;
  memory.getEffects(effects);
  return llvm::all_of(effects, [](auto &e) {
    return isa<MemoryEffects::Read>(e.getEffect());
  });
}

// A branch may carry the original accumulator on its false edge, or the
// combiner may see its identity there. Every carried result must be covered.
} // namespace

SmallVector<Value> iterationGuards(scf::ForOp loop, GuardedTerm project) {
  if (loop.getNumRegionIterArgs() == 0) {
    scf::IfOp onlyEffect;
    for (Operation &op : loop.getBody()->without_terminator()) {
      auto branch = dyn_cast<scf::IfOp>(op);
      if (branch && branch.getElseRegion().empty() && !onlyEffect) {
        onlyEffect = branch;
      } else if (branch || op.walk([](Operation *nested) {
                   return maySkip(nested) ? WalkResult::advance()
                                          : WalkResult::interrupt();
                 }).wasInterrupted()) {
        return {};
      }
    }
    if (!onlyEffect)
      return {};
    return {onlyEffect.getCondition()};
  }
  if (loop.getBody()->walk([&](Operation *op) {
        return maySkip(op) ? WalkResult::advance() : WalkResult::interrupt();
      }).wasInterrupted())
    return {};
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  SmallVector<Value> conditions;
  for (auto [i, old] : llvm::enumerate(loop.getRegionIterArgs())) {
    Value next = yield.getOperand(i);
    if (next == old)
      continue;
    Value condition;
    if (auto select = next.getDefiningOp<arith::SelectOp>();
        select && select.getFalseValue() == old)
      condition = select.getCondition();
    else if (auto branch = next.getDefiningOp<scf::IfOp>();
             branch && !branch.getElseRegion().empty() &&
             branch.elseYield().getOperand(cast<OpResult>(next).getResultNumber()) == old)
      condition = branch.getCondition();
    else {
      SmallVector<Operation *> combiners;
      Value term = matchReduction(loop.getRegionIterArgs(), i, combiners);
      if (!term || combiners.size() != 1 ||
          !(loop->hasAttr("kir.reassociate") ||
            kir::hasFastMath(combiners[0], arith::FastMathFlags::reassoc)))
        return {};
      auto *combine = combiners[0];
      if (project)
        term = project(term, combine, loop);
      condition = contributionGuard(term, combine);
    }
    if (!condition)
      return {};
    conditions.push_back(condition);
  }
  return conditions;
}

namespace {
OwnerGuardRange guardedBounds(scf::ForOp loop, GuardedTerm project) {
  OwnerGuardRange range;
  for (auto [i, condition] : llvm::enumerate(iterationGuards(loop, project))) {
    OwnerGuardRange carry = guardedPredicateRange(condition, loop);
    if (!i) {
      range = carry;
    } else {
      if (!(range.lower == carry.lower))
        range.lower = {};
      if (!(range.upper == carry.upper))
        range.upper = {};
    }
  }
  return range;
}

scf::ForOp adjacentOnline(scf::ForOp loop, bool next, LoopPredicate online) {
  Operation *peer = next ? loop->getNextNode() : loop->getPrevNode();
  while (peer && !isa<scf::ForOp>(peer) && isPure(peer) &&
         !peer->getNumRegions() && !peer->hasTrait<OpTrait::IsTerminator>())
    peer = next ? peer->getNextNode() : peer->getPrevNode();
  auto other = dyn_cast_or_null<scf::ForOp>(peer);
  return other && online(other) ? other
                                                              : scf::ForOp();
}

struct ClampGuardedRange : OpRewritePattern<scf::ForOp> {
  ClampGuardedRange(MLIRContext *ctx, GuardedTerm project,
                    LoopPredicate online, LoopPredicate deferred)
      : OpRewritePattern(ctx), project(project), online(online), deferred(deferred) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    // Panels tighten the traversal after projecting the bounds across owners.
    if (deferred && deferred(loop))
      return failure();
    auto range = guardedOwnerRange(loop, project, online);
    if (!range.lower.value && !range.upper.value)
      return failure();
    auto [lo, hi] = clampOwnerRange(rw, loop.getLoc(), loop.getLowerBound(),
                                    loop.getUpperBound(), range);
    rw.modifyOpInPlace(loop, [&] {
      loop.setLowerBound(lo);
      loop.setUpperBound(hi);
    });
    return success();
  }

  GuardedTerm project;
  LoopPredicate online, deferred;
};
} // namespace

OwnerGuardRange guardedPredicateRange(Value predicate, scf::ForOp loop) {
  OwnerGuardRange range;
  collectGuardBounds(predicate, loop, range);
  return range;
}

OwnerGuardRange guardedOwnerRange(scf::ForOp loop, GuardedTerm project,
                                  LoopPredicate online) {
  auto range = guardedBounds(loop, project);
  if (!online || !online(loop))
    return range;
  // Online fusion needs both strips to cover the same panels.
  for (bool next : {true, false})
    if (auto peer = adjacentOnline(loop, next, online);
        peer && guardedBounds(peer, project) == range)
      return range;
  return {};
}

std::pair<Value, Value> clampOwnerRange(OpBuilder &b, Location loc, Value lo,
                                       Value hi, OwnerGuardRange range) {
  auto exclusive = [&](Value bound) -> Value {
    // Select the original end if adding one would exceed it.
    Value belowEnd = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                            bound, hi);
    Value one = b.create<arith::ConstantOp>(
        loc, b.getIntegerAttr(bound.getType(), 1));
    Value next = b.create<arith::AddIOp>(loc, bound, one);
    return b.create<arith::SelectOp>(loc, belowEnd, next, hi);
  };
  if (range.lower.value) {
    Value begin = range.lower.inclusive ? range.lower.value
                                        : exclusive(range.lower.value);
    lo = b.create<arith::MaxSIOp>(loc, lo, begin);
  }
  if (range.upper.value)
    hi = range.upper.inclusive ? exclusive(range.upper.value)
                               : Value(b.create<arith::MinSIOp>(
                                     loc, hi, range.upper.value));
  return {lo, hi};
}

void clampGuardedOwnerRanges(Operation &scope, GuardedTerm project,
                             LoopPredicate online, LoopPredicate deferred) {
  RewritePatternSet patterns(scope.getContext());
  patterns.add<ClampGuardedRange>(scope.getContext(), project, online, deferred);
  walkAndApplyPatterns(&scope, FrozenRewritePatternSet(std::move(patterns)));
}

double normalizedValueLimit(FloatType weight, FloatType accumulator,
                            FloatType output, int64_t count) {
  const auto &acc = accumulator.getFloatSemantics();
  const auto &w = weight.getFloatSemantics();
  const double maxAcc = APFloat::getLargest(acc).convertToDouble();
  const double maxOut =
      APFloat::getLargest(output.getFloatSemantics()).convertToDouble();
  // Higham, Accuracy and Stability of Numerical Algorithms, chs. 3-4:
  // a chain of n rounded operations has gamma_n = n*u/(1-n*u).
  // Reserve eight accumulator roundoffs per key for summing/rescaling
  // numerator and mass and forming the quotient. Narrowing a weight
  // costs at most u_w*w + minSubnormal_w/2; the unrounded mass is >= 1.
  // IEEE 754-2019 7.4: stay below the largest finite result even before
  // final rounding. Half the accumulator range leaves room for partials.
  double u = std::ldexp(1., -int(APFloat::semanticsPrecision(acc)));
  double uw = std::ldexp(1., -int(APFloat::semanticsPrecision(w)));
  double margin = 8. * count * u + 2. * uw +
                  count * APFloat::getSmallest(w).convertToDouble();
  if (count < 1 || margin >= 0.5)
    return -1.; // No useful error bound for this extent.
  return std::min(0.5 * maxAcc / count, maxOut * (1. - margin));
}

FloatType narrowestPublication(Operation &owners, FloatType value) {
  auto max = [](FloatType type) {
    return APFloat::getLargest(type.getFloatSemantics()).convertToDouble();
  };
  owners.walk([&](kir::OwnerSlice write) {
    if (auto published = write.getStoredMember())
      if (auto type =
              dyn_cast<FloatType>(getElementTypeOrSelf(published.getType()));
          type && max(type) < max(value))
        value = type;
  });
  return value;
}

int64_t normalizedMagnitudeBits(FloatType value, int64_t count,
                                FloatType output) {
  auto acc = Float32Type::get(value.getContext());
  double limit =
      normalizedValueLimit(value, acc, output ? output : value, count);
  if (limit < 0)
    return -1;
  APFloat bound(limit);
  bool loses;
  bound.convert(value.getFloatSemantics(), APFloat::rmTowardZero, &loses);
  return bound.bitcastToAPInt().getZExtValue();
}

Value nonfiniteIncrement(OpBuilder &b, Location loc, Value operand,
                         Type countType) {
  auto operandType = cast<ShapedType>(operand.getType());
  auto elem = cast<FloatType>(operandType.getElementType());
  auto splat = [&](ShapedType shape, TypedAttr value) -> Value {
    if (auto vec = dyn_cast<VectorType>(shape)) {
      Value scalar = b.create<arith::ConstantOp>(loc, value);
      return b.create<vector::BroadcastOp>(loc, vec, scalar);
    }
    return b.create<arith::ConstantOp>(loc, DenseElementsAttr::get(shape, value));
  };
  auto limit = [&](bool negative) -> Value {
    return splat(operandType, b.getFloatAttr(
        elem, APFloat::getInf(elem.getFloatSemantics(), negative)));
  };
  Value above = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT,
                                        operand, limit(true));
  Value below = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT,
                                        operand, limit(false));
  Value finite = b.create<arith::AndIOp>(loc, above, below);
  auto counts = cast<ShapedType>(countType);
  Type countElem = counts.getElementType();
  Value zero = splat(counts, b.getIntegerAttr(countElem, 0));
  Value one = splat(counts, b.getIntegerAttr(countElem, 1));
  return b.create<arith::SelectOp>(loc, finite, zero, one);
}

Value nonfiniteOutside(OpBuilder &b, Location loc, Value before, Value through,
                       Value total) {
  Value inside = b.create<arith::SubIOp>(loc, through, before);
  return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, total, inside);
}

} // namespace intentdsl::shared
