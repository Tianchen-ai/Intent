#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

namespace intentdsl::block {
using namespace mlir;
namespace {
struct Limit {
  Value value;
  bool inclusive;
};

std::optional<Limit> limitFor(Value predicate, scf::ForOp loop) {
  auto cmp = predicate.getDefiningOp<arith::CmpIOp>();
  if (!cmp)
    return {};
  Value iv = loop.getInductionVar();
  Value bound = cmp.getRhs();
  auto pred = cmp.getPredicate();
  using P = arith::CmpIPredicate;
  if (cmp.getLhs() != iv) {
    if (cmp.getRhs() != iv || (pred != P::sge && pred != P::sgt))
      return {};
    bound = cmp.getLhs();
    pred = pred == P::sge ? P::sle : P::slt;
  }
  if (!loop.isDefinedOutsideOfLoop(bound) || (pred != P::sle && pred != P::slt))
    return {};
  return Limit{bound, pred == P::sle};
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
std::optional<Limit> guardedLimit(scf::ForOp loop) {
  Value guard;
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
    return limitFor(onlyEffect.getCondition(), loop);
  }
  if (loop.getBody()->walk([&](Operation *op) {
        return maySkip(op) ? WalkResult::advance() : WalkResult::interrupt();
      }).wasInterrupted())
    return {};
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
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
      condition = contributionGuard(term, combiners[0]);
    }
    if (!condition || (guard && condition != guard))
      return {};
    guard = condition;
  }
  return guard ? limitFor(guard, loop) : std::nullopt;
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
    auto limit = guardedLimit(loop);
    if (!limit)
      return failure();
    if (loop->hasAttr("block.online_normalization")) {
      // A shared panel range is required by online fusion. Preserve the
      // common traversal unless both reductions mask the same suffix.
      auto other = adjacentOnline(loop, true);
      auto previous = adjacentOnline(loop, false);
      auto agrees = [&](scf::ForOp peer) {
        auto bound = guardedLimit(peer);
        return bound && bound->value == limit->value &&
               bound->inclusive == limit->inclusive;
      };
      if ((!other || !agrees(other)) && (!previous || !agrees(previous)))
        return rw.notifyMatchFailure(loop, "online pair needs the same guard bound");
    }
    Location loc = loop.getLoc();
    Value upper = loop.getUpperBound();
    Value clamped;
    if (limit->inclusive) {
      auto type = upper.getType();
      Value one = rw.create<arith::ConstantOp>(loc, rw.getIntegerAttr(type, 1));
      Value admitsExtra = rw.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::slt, limit->value, upper);
      Value inclusiveEnd = rw.create<arith::AddIOp>(loc, limit->value, one);
      clamped = rw.create<arith::SelectOp>(loc, admitsExtra, inclusiveEnd, upper);
    } else {
      clamped = rw.create<arith::MinSIOp>(loc, upper, limit->value);
    }
    clamped = rw.create<arith::MaxSIOp>(loc, loop.getLowerBound(), clamped);
    rw.modifyOpInPlace(loop, [&] { loop.getUpperBoundMutable().assign(clamped); });
    return success();
  }
};
} // namespace

void clampGuardedOwnerRanges(Operation &scope) {
  RewritePatternSet patterns(scope.getContext());
  patterns.add<ClampGuardedRange>(scope.getContext());
  walkAndApplyPatterns(&scope, FrozenRewritePatternSet(std::move(patterns)));
}
} // namespace intentdsl::block
