#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/FoldIssue.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "GroupReads.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

namespace intentdsl::block {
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
SmallVector<Value> iterationGuards(scf::ForOp loop) {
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
      if (combine->hasAttr("block.masked_dot_update"))
        if (auto dot = tileAccumulate(term, loop))
          term = dot->weights;
      condition = contributionGuard(term, combine);
    }
    if (!condition)
      return {};
    conditions.push_back(condition);
  }
  return conditions;
}

OwnerGuardRange guardedBounds(scf::ForOp loop) {
  OwnerGuardRange range;
  for (auto [i, condition] : llvm::enumerate(iterationGuards(loop))) {
    OwnerGuardRange carry;
    collectGuardBounds(condition, loop, carry);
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

scf::ForOp adjacentOnline(scf::ForOp loop, bool next) {
  Operation *peer = next ? loop->getNextNode() : loop->getPrevNode();
  while (peer && !isa<scf::ForOp>(peer) && isPure(peer) &&
         !peer->getNumRegions() && !peer->hasTrait<OpTrait::IsTerminator>())
    peer = next ? peer->getNextNode() : peer->getPrevNode();
  auto other = dyn_cast_or_null<scf::ForOp>(peer);
  return other && other->hasAttr("block.online_normalization") ? other
                                                              : scf::ForOp();
}

struct ClampGuardedRange : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    // Panels tighten the traversal after projecting the bounds across owners.
    if (loop->hasAttr("block.contribution_width"))
      return failure();
    auto range = guardedOwnerRange(loop);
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
};

// Evaluate the guard's independent slice cooperatively, then retain the
// original loop region for the ordered updates between the two endpoints.
struct ClampDataGuard : OpRewritePattern<scf::ForOp> {
  ClampDataGuard(MLIRContext *ctx, int64_t width)
      : OpRewritePattern(ctx), width(width) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    auto extent = getConstantIntValue(loop.getUpperBound());
    if (!extent || *extent < width || *extent > INT64_MAX - width ||
        !loop.getInductionVar().getType().isIndex() ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1 ||
        loop->hasAttr("block.member_strip") ||
        loop->hasAttr("block.contribution_width"))
      return failure();
    auto guards = iterationGuards(loop);
    if (guards.empty() ||
        !llvm::all_of(guards, [&](Value v) { return v == guards.front(); }))
      return failure();
    Value condition = guards.front();
    llvm::SetVector<Operation *> slice;
    bool data = false;
    auto inspect = [&](auto &self, Value v) -> bool {
      if (loop.isDefinedOutsideOfLoop(v) || v == loop.getInductionVar())
        return true;
      Operation *op = v.getDefiningOp();
      if (!op || op->getBlock() != loop.getBody() || op->getNumRegions() ||
          op->getNumResults() != 1)
        return false;
      if (slice.contains(op))
        return true;
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        // Speculate only direct in-bounds reads of stable data.
        auto fn = loop->getParentOfType<func::FuncOp>();
        if (load.getIndices() != ValueRange{loop.getInductionVar()} ||
            orderedArgDim(fn, nullptr, load.getMemRef(), 0).value_or(0) < *extent ||
            !readOnlyInLoop(load.getMemRef(), loop))
          return false;
        data = true;
      } else if (!isPure(op) ||
                 !llvm::all_of(op->getOperands(),
                               [&](Value x) { return self(self, x); })) {
        return false;
      }
      slice.insert(op);
      return true;
    };
    if (!inspect(inspect, condition) || !data)
      return failure();

    auto [panels, points] = stripMineOwner(rw, loop, width);
    Value base = panels.getInductionVar(), end = points.getUpperBound();
    // Both bounds are nonnegative and every panel starts below the limit.
    // The remaining distance fits a signed index at this exit.
    auto increment = end.getDefiningOp<arith::AddIOp>().getRhs()
                         .getDefiningOp<arith::MinUIOp>();
    rw.setInsertionPoint(increment);
    rw.replaceOpWithNewOp<arith::MinSIOp>(
        increment, increment.getLhs(), increment.getRhs());
    auto loc = points.getLoc();
    rw.setInsertionPoint(points);
    auto index = [&](int64_t value) {
      return rw.create<arith::ConstantIndexOp>(loc, value).getResult();
    };
    Value zero = index(0), one = index(1), span = index(width);
    auto offset = [&](int32_t value) {
      return rw.create<arith::ConstantIntOp>(loc, value, 32).getResult();
    };
    // No match leaves [width, 0) after converting the end back to exclusive.
    Value noFirst = offset(width), noLast = offset(-1);
    auto scan = rw.create<scf::ForOp>(
        loc, zero, span, one, ValueRange{noFirst, noLast},
        [&](OpBuilder &b, Location loc, Value lane, ValueRange carry) {
          Value candidate = b.create<arith::AddIOp>(loc, base, lane);
          Value live = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                               candidate, end);
          Value clamped = b.create<arith::MinSIOp>(
              loc, candidate, b.create<arith::SubIOp>(loc, end, one));
          IRMapping mapping;
          mapping.map(points.getInductionVar(), clamped);
          for (Operation *op : slice)
            b.clone(*op, mapping);
          Value hit = b.create<arith::AndIOp>(
              loc, live, mapping.lookupOrDefault(condition));
          Value pos = b.create<arith::IndexCastOp>(loc, b.getI32Type(), lane);
          Value first = b.create<arith::MinSIOp>(
              loc, carry[0], b.create<arith::SelectOp>(loc, hit, pos, noFirst));
          Value last = b.create<arith::MaxSIOp>(
              loc, carry[1], b.create<arith::SelectOp>(loc, hit, pos, noLast));
          b.create<scf::YieldOp>(loc, ValueRange{first, last});
        });
    scan->setAttr("block.member_strip", rw.getI64IntegerAttr(width));
    auto bound = [&](Value pos) {
      return rw.create<arith::AddIOp>(
          loc, base, rw.create<arith::IndexCastOp>(loc, rw.getIndexType(), pos));
    };
    points.setLowerBound(bound(scan.getResult(0)));
    points.setUpperBound(rw.create<arith::AddIOp>(loc, bound(scan.getResult(1)), one));
    return success();
  }
  int64_t width;
};
} // namespace

OwnerGuardRange guardedOwnerRange(scf::ForOp loop) {
  auto range = guardedBounds(loop);
  if (!loop->hasAttr("block.online_normalization"))
    return range;
  // Online fusion needs both strips to cover the same panels.
  for (bool next : {true, false})
    if (auto peer = adjacentOnline(loop, next);
        peer && guardedBounds(peer) == range)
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

void clampGuardedOwnerRanges(Operation &scope) {
  RewritePatternSet patterns(scope.getContext());
  patterns.add<ClampGuardedRange>(scope.getContext());
  walkAndApplyPatterns(&scope, FrozenRewritePatternSet(std::move(patterns)));
}

void clampDataGuardedOwnerRanges(Operation &scope, int64_t width) {
  if (width <= 1 || width > INT32_MAX || !llvm::isPowerOf2_64(width))
    return;
  // The rewrite transfers the region to a new loop. Visit original points
  // once, from the inside out.
  ClampDataGuard clamp(scope.getContext(), width);
  PatternRewriter rw(scope.getContext());
  scope.walk([&](scf::ForOp loop) {
    rw.setInsertionPoint(loop);
    (void)clamp.matchAndRewrite(loop, rw);
  });
}
} // namespace intentdsl::block
