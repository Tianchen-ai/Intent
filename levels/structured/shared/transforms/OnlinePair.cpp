#include "intentdsl/levels/structured/shared/ir/OnlinePair.h"
#include "intentdsl/levels/structured/shared/ir/GuardedRange.h"
#include "intentdsl/levels/structured/shared/ir/OwnerStrip.h"
#include "intentdsl/levels/algorithm/kir/ir/OnlineNormalization.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"
#include "mlir/Transforms/CSE.h"

namespace intentdsl::shared {
using namespace mlir;
namespace {
bool sameValue(Value a, Value b) {
  if (a == b)
    return true;
  if (!a || !b)
    return false;
  auto *x = a.getDefiningOp();
  auto *y = b.getDefiningOp();
  if (!x || !y || !isPure(x) || !isPure(y) || x->getNumRegions() ||
      y->getNumRegions() || cast<OpResult>(a).getResultNumber() !=
                               cast<OpResult>(b).getResultNumber())
    return false;
  return OperationEquivalence::isEquivalentTo(
      x, y, [](Value lhs, Value rhs) { return success(sameValue(lhs, rhs)); },
      nullptr, OperationEquivalence::IgnoreLocations);
}

OnlineLanes::Kind laneKind(const OnlineLanes &lanes, Operation *op) {
  return op && lanes.kind ? lanes.kind(op) : OnlineLanes::Other;
}

Value unbroadcast(Value v, const OnlineLanes &lanes) {
  while (v && laneKind(lanes, v.getDefiningOp()) == OnlineLanes::Broadcast)
    v = v.getDefiningOp()->getOperand(0);
  return v;
}

bool isFloatConstant(Value v, const OnlineLanes &lanes, llvm::function_ref<bool(const APFloat &)> pred) {
  auto c = unbroadcast(v, lanes).getDefiningOp<arith::ConstantOp>();
  if (!c)
    return false;
  if (auto attr = dyn_cast<FloatAttr>(c.getValue()))
    return pred(attr.getValue());
  if (auto attr = dyn_cast<DenseFPElementsAttr>(c.getValue());
      attr && attr.isSplat())
    return pred(attr.getSplatValue<APFloat>());
  return false;
}

bool isZero(Value v, const OnlineLanes &lanes) {
  if (lanes.allowRescaledResult)
    if (auto trunc = unbroadcast(v, lanes).getDefiningOp<arith::TruncFOp>())
      return isZero(trunc.getIn(), lanes);
  return isFloatConstant(v, lanes, [](const APFloat &f) { return f.isZero(); });
}
bool isNegInf(Value v, const OnlineLanes &lanes) {
  return isFloatConstant(v, lanes, [](const APFloat &f) {
    return f.isInfinity() && f.isNegative();
  });
}

Value reductionTerm(scf::ForOp loop, unsigned i,
                    SmallVectorImpl<Operation *> &combiners) {
  Value term = matchReduction(loop.getRegionIterArgs(), i, combiners);
  return combiners.size() == 1 ? term : Value();
}

bool reorderable(scf::ForOp loop, Operation *combine) {
  return loop->hasAttr("kir.reassociate") ||
         kir::hasFastMath(combine, arith::FastMathFlags::reassoc);
}

bool replayable(scf::ForOp loop) {
  return !loop.walk([](Operation *op) {
    if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>() ||
        isMemoryEffectFree(op))
      return WalkResult::advance();
    auto memory = dyn_cast<MemoryEffectOpInterface>(op);
    if (!memory)
      return WalkResult::interrupt();
    SmallVector<MemoryEffects::EffectInstance> effects;
    memory.getEffects(effects);
    return llvm::all_of(effects, [](auto &effect) {
      return isa<MemoryEffects::Read>(effect.getEffect());
    }) ? WalkResult::advance() : WalkResult::interrupt();
  }).wasInterrupted();
}

// With read-only bodies and no interfering operation between the loops,
// equivalent reads at corresponding iterations observe the same input.
bool sameIterationValue(Value a, Value b, scf::ForOp first, scf::ForOp second,
                        StringRef placementPrefix = {}) {
  IRMapping known;
  known.map(first.getInductionVar(), second.getInductionVar());
  auto compare = [&](auto &self, Value x, Value y) -> LogicalResult {
    if (x == y || known.lookupOrNull(x) == y)
      return success();
    auto *lhs = x.getDefiningOp();
    auto *rhs = y.getDefiningOp();
    if (!lhs || !rhs || cast<OpResult>(x).getResultNumber() !=
                            cast<OpResult>(y).getResultNumber())
      return failure();
    if (!placementPrefix.empty()) {
      auto semantic = [&](Operation *op) {
        return llvm::to_vector(llvm::make_filter_range(
            op->getDiscardableAttrs(), [&](NamedAttribute attr) {
              return !attr.getName().strref().starts_with(placementPrefix);
            }));
      };
      if (lhs->getName() != rhs->getName() || lhs->getNumRegions() ||
          rhs->getNumRegions() || lhs->getNumOperands() != rhs->getNumOperands() ||
          lhs->getResultTypes() != rhs->getResultTypes() ||
          lhs->getPropertiesAsAttribute() != rhs->getPropertiesAsAttribute() ||
          semantic(lhs) != semantic(rhs))
        return failure();
      for (auto [u, v] : llvm::zip_equal(lhs->getOperands(), rhs->getOperands()))
        if (failed(self(self, u, v)))
          return failure();
      known.map(x, y);
      return success();
    }
    return success(OperationEquivalence::isEquivalentTo(
        lhs, rhs, [&](Value u, Value v) { return self(self, u, v); },
        [&](Value u, Value v) { known.map(u, v); },
        OperationEquivalence::IgnoreLocations));
  };
  return succeeded(compare(compare, a, b));
}

struct Exponent {
  Operation *op;
  Value scale;
  arith::FastMathFlags subFlags;
  arith::FastMathFlags mulFlags;
};

struct MassProof {
  scf::ForOp loop;
  const OnlineLanes &lanes;
  DenseSet<Value> exponentials;
  SmallVector<Value> scores;
  SmallVector<Operation *> centerViews;
  std::optional<Exponent> exponent;
  DenseSet<Value> centerValues;
  scf::ForOp sibling;

  MassProof(scf::ForOp loop, const OnlineLanes &lanes) : loop(loop), lanes(lanes) {}

  bool findExponentials(Value v, bool shifted = false, Value scale = {},
                        arith::FastMathFlags subFlags = {},
                        arith::FastMathFlags mulFlags = {}) {
    bool found = false;
    for (OpOperand &use : v.getUses()) {
      Operation *op = use.getOwner();
      if (!loop->isProperAncestor(op)) {
        if (sibling && sibling->isProperAncestor(op))
          continue;
        auto *ancestor = loop->getBlock()->findAncestorOpInBlock(*op);
        if (ancestor && loop->isBeforeInBlock(ancestor))
          continue;
        if (shifted || !ancestor || !(lanes.centerView && lanes.centerView(op)))
          return false;
        centerViews.push_back(op);
      }
      if (!shifted) {
        if ((lanes.centerView && lanes.centerView(op))) {
          centerValues.insert(op->getResult(0));
          if (!findExponentials(op->getResult(0)))
            return false;
        } else if (auto sub = dyn_cast<arith::SubFOp>(op);
                   sub && sub.getRhs() == v && sub.getLhs() != v) {
          scores.push_back(sub.getLhs());
          if (!findExponentials(sub, true, {}, sub.getFastmath()))
            return false;
        } else {
          return false;
        }
      } else if (auto mul = dyn_cast<arith::MulFOp>(op); mul && !scale) {
        Value other = unbroadcast(use.getOperandNumber() == 0 ? mul.getRhs()
                                                             : mul.getLhs(), lanes);
        if (!loop.isDefinedOutsideOfLoop(other) || centerValues.contains(other) ||
            !findExponentials(mul, true, other, subFlags, mul.getFastmath()))
          return false;
      } else if (isa<math::ExpOp, math::Exp2Op>(op)) {
        if (exponent && (op->getName() != exponent->op->getName() ||
                         !sameValue(scale, exponent->scale) ||
                         subFlags != exponent->subFlags ||
                         mulFlags != exponent->mulFlags ||
                         kir::getFastMathFlags(op) !=
                             kir::getFastMathFlags(exponent->op)))
          return false;
        exponent = Exponent{op, scale, subFlags, mulFlags};
        exponentials.insert(op->getResult(0));
      } else {
        return false;
      }
      found = true;
    }
    return found;
  }

  bool independent(Value v) const {
    if (exponentials.contains(v) || centerValues.contains(v))
      return false;
    auto *op = v.getDefiningOp();
    if (!op || !loop->isProperAncestor(op))
      return true;
    return op->getNumRegions() == 0 &&
           llvm::all_of(op->getOperands(),
                        [&](Value operand) { return independent(operand); });
  }

  // Return the unique dependent input of a linear operation.
  Value input(Value v) const {
    auto *op = v.getDefiningOp();
    if (!op || !loop->isProperAncestor(op))
      return {};
    // CPU scalar PV must round weights at the final center. Rescaling the
    // already rounded contribution changes that result even in exact
    // arithmetic. Preserve the existing block contraction policy here.
    if (laneKind(lanes, op) == OnlineLanes::Broadcast ||
        isa<arith::ExtFOp>(op) ||
        (!lanes.scalarWeights && isa<arith::TruncFOp>(op)))
      return op->getOperand(0);
    if (laneKind(lanes, op) == OnlineLanes::Sum)
      return op->getOperand(0);
    if (auto sel = dyn_cast<arith::SelectOp>(op); sel &&
        independent(sel.getCondition())) {
      if (isZero(sel.getFalseValue(), lanes))
        return sel.getTrueValue();
      if (isZero(sel.getTrueValue(), lanes))
        return sel.getFalseValue();
    }
    if (isa<arith::MulFOp>(op) ||
        laneKind(lanes, op) == OnlineLanes::Dot) {
      if (independent(op->getOperand(0)))
        return op->getOperand(1);
      if (independent(op->getOperand(1)))
        return op->getOperand(0);
    }
    return {};
  }

  bool linear(Value v) const {
    if (exponentials.contains(v))
      return true;
    if (auto nested = v.getDefiningOp<scf::ForOp>()) {
      unsigned i = cast<OpResult>(v).getResultNumber();
      SmallVector<Operation *> combine;
      Value term = reductionTerm(nested, i, combine);
      return term && isZero(nested.getInitArgs()[i], lanes) &&
             isa<arith::AddFOp>(combine[0]) && exponentials.contains(term);
    }
    Value next = input(v);
    return next && linear(next);
  }
};

Type withElement(Type type, Type element) {
  if (auto shaped = dyn_cast<RankedTensorType>(type))
    return shaped.clone(element);
  return element;
}

Value broadcast(const OnlineLanes &lanes, OpBuilder &b, Location loc,
                Value v, Type to, int axis = 0, Value shape = {}) {
  return v.getType() == to ? v : lanes.broadcast(b, loc, v, to, axis, shape);
}

scf::ForOp followingFor(scf::ForOp peak) {
  Operation *next = peak->getNextNode();
  while (next && !isa<scf::ForOp>(next) && !next->getNumRegions() &&
         !next->hasTrait<OpTrait::IsTerminator>() && isPure(next))
    next = next->getNextNode();
  return dyn_cast_or_null<scf::ForOp>(next);
}

// Propagate presence along the same path that carries the exponential. This
// distinguishes an empty mask from a valid row of all negative infinities.
Value emitPresence(OpBuilder &b, Location loc, Value term,
                   const MassProof &proof, const IRMapping &mapping) {
  Type ty = withElement(term.getType(), b.getI1Type());
  auto predicate = [&](bool value) -> Value {
    return b.create<arith::ConstantOp>(
        loc, value ? b.getOneAttr(ty) : b.getZeroAttr(ty));
  };
  if (proof.exponentials.contains(term))
    return predicate(true);
  if (auto nested = term.getDefiningOp<scf::ForOp>())
    return b.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::slt,
        mapping.lookupOrDefault(nested.getLowerBound()),
        mapping.lookupOrDefault(nested.getUpperBound()));
  Value input = proof.input(term);
  Value active = emitPresence(b, loc, input, proof, mapping);
  if (auto sel = term.getDefiningOp<arith::SelectOp>()) {
    Value cond = mapping.lookupOrDefault(sel.getCondition());
    return input == sel.getTrueValue()
               ? b.create<arith::SelectOp>(loc, cond, active, predicate(false))
               : b.create<arith::SelectOp>(loc, cond, predicate(false), active);
  }
  auto projection = proof.lanes.project
                        ? proof.lanes.project(term, input)
                        : PresenceProjection{term};
  if (projection.reduceAxis >= 0) {
    Value any = proof.lanes.reduceAny(b, loc, active, projection.reduceAxis);
    return laneKind(proof.lanes, term.getDefiningOp()) == OnlineLanes::Dot
               ? broadcast(proof.lanes, b, loc, any, ty, projection.broadcastAxis)
               : any;
  }
  if (laneKind(proof.lanes, term.getDefiningOp()) == OnlineLanes::Broadcast)
    return broadcast(proof.lanes, b, loc, active, ty, projection.broadcastAxis);
  return active;
}

PresenceProjection projectPresence(Value term, const MassProof &proof) {
  if (proof.lanes.scalarWeights) {
    // Peel only shape expansion and linear operators. Stop at the scalar
    // predicate of the weight, which witnesses presence for all value lanes.
    while (isa<ShapedType>(term.getType()) ||
           isa_and_nonnull<arith::ExtFOp, arith::TruncFOp>(term.getDefiningOp()))
      term = proof.input(term);
    return {term};
  }
  auto stripCasts = [](Value v) {
    while (isa_and_nonnull<arith::ExtFOp, arith::TruncFOp>(v.getDefiningOp()))
      v = v.getDefiningOp()->getOperand(0);
    return v;
  };
  term = stripCasts(term);
  auto projection = proof.lanes.project
                        ? proof.lanes.project(term, proof.input(term))
                        : PresenceProjection{term};
  projection.source = stripCasts(projection.source);
  return projection;
}

Value staticPresenceFor(OpBuilder &b, Location loc, PresenceProjection projection,
                        const MassProof &proof, scf::ForOp loop) {
  auto select = projection.source.getDefiningOp<arith::SelectOp>();
  if (!proof.lanes.prefix || projection.reduceAxis < 0 || !select ||
      !isZero(select.getFalseValue(), proof.lanes) ||
      !proof.exponentials.contains(select.getTrueValue()))
    return {};
  return proof.lanes.prefix(b, loc, projection, loop);
}

bool sameRange(scf::ForOp first, scf::ForOp second) {
  return sameValue(first.getLowerBound(), second.getLowerBound()) &&
         sameValue(first.getUpperBound(), second.getUpperBound()) &&
         sameValue(first.getStep(), second.getStep());
}

void cloneGuardedScore(PatternRewriter &rw, scf::ForOp peak,
                       arith::SelectOp mask, IRMapping &mapping,
                       StringRef guardMarker) {
  BackwardSliceOptions options;
  options.filter = [&](Operation *op) { return op->getBlock() == peak.getBody(); };
  options.inclusive = true;
  options.omitBlockArguments = true;
  options.omitUsesFromAbove = false;
  auto cloneSlice = [&](Value root, IRMapping &map) {
    llvm::SetVector<Operation *> slice;
    getBackwardSlice(root, &slice, options);
    for (Operation *op : slice)
      if (llvm::none_of(op->getResults(), [&](Value v) { return map.contains(v); }))
        rw.clone(*op, map);
    return map.lookupOrDefault(root);
  };
  Value condition = cloneSlice(mask.getCondition(), mapping);
  auto loc = mask.getLoc();
  auto guard = rw.create<scf::IfOp>(loc, TypeRange{mask.getType()}, condition, true);
  if (!guardMarker.empty())
    guard->setAttr(guardMarker, rw.getUnitAttr());
  {
    OpBuilder::InsertionGuard insertion(rw);
    rw.setInsertionPointToStart(guard.thenBlock());
    IRMapping scoreMap(mapping);
    Value score = cloneSlice(mask.getTrueValue(), scoreMap);
    rw.create<scf::YieldOp>(loc, score);
    rw.setInsertionPointToStart(guard.elseBlock());
    rw.create<scf::YieldOp>(loc, mapping.lookupOrDefault(mask.getFalseValue()));
  }
  mapping.map(mask.getTrueValue(), guard.getResult(0));
  mapping.map(mask.getResult(), guard.getResult(0));
}

// Some source programs reduce the mass and weighted values in separately
// written loops. Join read-only siblings before applying the same recurrence.
// Their epilogues can still observe the two results independently.
struct JoinMassLoops : OpRewritePattern<scf::ForOp> {
  JoinMassLoops(MLIRContext *ctx, const OnlineLanes &lanes)
      : OpRewritePattern(ctx), lanes(lanes) {}

  LogicalResult matchAndRewrite(scf::ForOp peak,
                                PatternRewriter &rw) const override {
    if (peak.getNumResults() != 1 || !isNegInf(peak.getInitArgs()[0], lanes))
      return failure();
    auto first = followingFor(peak);
    if (!first || !first.getNumResults() || !sameRange(peak, first))
      return failure();
    Operation *next = first->getNextNode();
    for (; next && !isa<scf::ForOp>(next); next = next->getNextNode())
      if (next->hasTrait<OpTrait::IsTerminator>() || !isMemoryEffectFree(next))
        return failure();
    auto second = dyn_cast_or_null<scf::ForOp>(next);
    if (!second || !second.getNumResults() || !sameRange(first, second) ||
        !replayable(first) || !replayable(second))
      return failure();

    auto reduction = [&](scf::ForOp loop) {
      MassProof proof(loop, lanes);
      proof.sibling = loop == first ? second : first;
      Value center = peak.getResult(0);
      proof.centerValues.insert(center);
      if (!proof.findExponentials(center) || !proof.exponent)
        return false;
      for (auto [i, init] : llvm::enumerate(loop.getInitArgs())) {
        SmallVector<Operation *> combine;
        Value term = reductionTerm(loop, i, combine);
        if (!term || !isZero(init, lanes) || !isa<arith::AddFOp>(combine[0]) ||
            !reorderable(loop, combine[0]) || !proof.linear(term))
          return false;
      }
      return true;
    };
    if (!reduction(first) || !reduction(second))
      return failure();
    llvm::SetVector<Value> captured;
    getUsedValuesDefinedAbove(second.getRegion(), captured);
    captured.insert(second->operand_begin(), second->operand_end());
    llvm::SetVector<Operation *> toHoist;
    auto planHoist = [&](auto &self, Value value) -> bool {
      auto *def = value.getDefiningOp();
      if (!def || def->getBlock() != first->getBlock() || def->isBeforeInBlock(first))
        return true;
      if (def == first.getOperation() || def->getNumRegions() || !isPure(def))
        return false;
      if (toHoist.contains(def))
        return true;
      if (!llvm::all_of(def->getOperands(), [&](Value v) { return self(self, v); }))
        return false;
      toHoist.insert(def);
      return true;
    };
    if (!llvm::all_of(captured, [&](Value v) { return planHoist(planHoist, v); }))
      return failure();
    for (Operation *def : toHoist)
      rw.moveOpBefore(def, first);
    rw.moveOpAfter(second, first);
    auto permit = first->getAttr("kir.reassociate");
    if (!second->hasAttr("kir.reassociate"))
      permit = {};
    auto fused = fuseIndependentSiblingForLoops(first, second, rw);
    if (permit)
      rw.modifyOpInPlace(fused, [&] { fused->setAttr("kir.reassociate", permit); });
    return success();
  }

  const OnlineLanes &lanes;
};

struct FuseOnlinePair : OpRewritePattern<scf::ForOp> {
  FuseOnlinePair(MLIRContext *ctx, const OnlineLanes &lanes, StringRef marker)
      : OpRewritePattern(ctx), lanes(lanes), marker(marker) {}

  const OnlineLanes &lanes;
  StringRef marker;
  mutable llvm::SmallPtrSet<Operation *, 4> versionedPeaks;

  LogicalResult matchAndRewrite(scf::ForOp peak,
                                PatternRewriter &rw) const override {
    if (versionedPeaks.contains(peak))
      return failure();
    if (!marker.empty() && !peak->hasAttr(marker))
      return failure();
    if (peak.getNumResults() != 1 || !isNegInf(peak.getInitArgs()[0], lanes))
      return rw.notifyMatchFailure(peak, "peak must have one negative infinity seed");
    auto mass = followingFor(peak);
    if (!mass || (!marker.empty() && !mass->hasAttr(marker)) ||
        mass.getNumResults() == 0 || !sameRange(peak, mass))
      return rw.notifyMatchFailure(peak, "mass must have the same panel range");

    SmallVector<Operation *> combine;
    Value peakTerm = reductionTerm(peak, 0, combine);
    if (!peakTerm ||
        !isa<arith::MaximumFOp, arith::MaxNumFOp>(combine[0]) ||
        !reorderable(peak, combine[0]))
      return rw.notifyMatchFailure(peak, "peak is not a reorderable maximum");
    if (lanes.preferIndependent && (*lanes.preferIndependent)(peak))
      return rw.notifyMatchFailure(peak, "target prefers independent SIMD reductions");
    if (!replayable(peak) || !replayable(mass))
      return rw.notifyMatchFailure(peak, "panel bodies have competing effects");
    Value peakResult = peak.getResult(0);
    MassProof proof{mass, lanes};
    proof.centerValues.insert(peakResult);
    if (!proof.findExponentials(peakResult) || !proof.exponent)
      return rw.notifyMatchFailure(peak, "mass uses the peak outside exp(x - m)");
    llvm::sort(proof.centerViews, [](Operation *a, Operation *b) {
      return a->isBeforeInBlock(b);
    });

    SmallVector<Value> terms;
    SmallVector<arith::FastMathFlags> addFlags;
    for (auto [i, init] : llvm::enumerate(mass.getInitArgs())) {
      combine.clear();
      Value term = reductionTerm(mass, i, combine);
      auto add = term ? dyn_cast<arith::AddFOp>(combine[0]) : arith::AddFOp();
      if (!add || !isZero(init, lanes) || !reorderable(mass, add) ||
          !proof.linear(term))
        return rw.notifyMatchFailure(mass, "carry must add a linear function of exp");
      terms.push_back(term);
      addFlags.push_back(add.getFastmath());
    }
    for (Value init : mass.getInitArgs())
      if (!proof.independent(init))
        return rw.notifyMatchFailure(mass, "mass seed uses its center");

    if (lanes.allowRescaledResult && proof.exponent->scale)
      return failure();

    Value peakScore = peakTerm;
    OwnerGuardRange range;
    Value checkScale;
    arith::SelectOp peakMask;
    if (lanes.scalarWeights) {
      if (!peakTerm.getType().isF32())
        return failure();
      peakMask = peakTerm.getDefiningOp<arith::SelectOp>();
      if (peakMask && isNegInf(peakMask.getFalseValue(), lanes))
        peakScore = peakMask.getTrueValue();
      else
        peakMask = {};
      for (Value term : terms) {
        // A scalar center cannot rescale a per-lane mask with a different
        // definition of presence. The same point predicate must guard both.
        Value point = projectPresence(term, proof).source;
        if (auto mask = point.getDefiningOp<arith::SelectOp>()) {
          if (!peakMask || !isZero(mask.getFalseValue(), lanes) ||
              !sameIterationValue(peakMask.getCondition(), mask.getCondition(),
                                  peak, mass))
            return failure();
        } else if (peakMask) {
          return failure();
        }
      }
      for (Value score : proof.scores)
        if (!sameIterationValue(peakScore, score, peak, mass))
          return rw.notifyMatchFailure(mass, "score differs from the peak term");
      auto guarded = guardedOwnerRange(peak);
      if (guarded == guardedOwnerRange(mass))
        range = guarded;
    }
      // The running maximum is a stable origin only for positive scales.
      // Keep the authored evaluation for other values of a runtime scale.
      if (Value scale = proof.exponent->scale) {
        if (auto cst = scale.getDefiningOp<arith::ConstantOp>()) {
          auto number = dyn_cast<FloatAttr>(cst.getValue());
          if (!number || !number.getValue().isFinite() ||
              number.getValue().isNegative() || number.getValue().isZero())
            return failure();
        } else if (lanes.versionRuntimeScale &&
                   isa<FloatType>(scale.getType())) {
          checkScale = scale;
        } else {
          return rw.notifyMatchFailure(mass, "retained score panel avoids runtime scale versioning");
        }
      }

    Location loc = mass.getLoc();
    rw.setInsertionPoint(mass);
    scf::IfOp version;
    if (checkScale) {
      auto type = cast<FloatType>(checkScale.getType());
      Value zero = rw.create<arith::ConstantOp>(loc, rw.getZeroAttr(type));
      Value infinity = rw.create<arith::ConstantOp>(
          loc, rw.getFloatAttr(type, APFloat::getInf(type.getFloatSemantics())));
      Value positive = rw.create<arith::CmpFOp>(
          loc, arith::CmpFPredicate::OGT, checkScale, zero);
      Value finite = rw.create<arith::CmpFOp>(
          loc, arith::CmpFPredicate::OLT, checkScale, infinity);
      Value condition = rw.create<arith::AndIOp>(loc, positive, finite);
      SmallVector<Type> resultTypes(peak.getResultTypes());
      llvm::append_range(resultTypes, mass.getResultTypes());
      version = rw.create<scf::IfOp>(loc, resultTypes, condition, true);
      rw.setInsertionPointToStart(version.thenBlock());
    }
    SmallVector<Value> seeds(peak.getInitArgs());
    llvm::append_range(seeds, mass.getInitArgs());
    SmallVector<PresenceProjection> projections;
    SmallVector<unsigned> presenceSlots;
    DenseMap<std::pair<Value, int64_t>, unsigned> presenceKeys;
    // Sum and dot can use the same active lanes. Carry their shared predicate
    // along the retained axis, and broadcast it for repair after the loop.
    for (Value term : terms) {
      auto projection = projectPresence(term, proof);
      auto [it, inserted] = presenceKeys.try_emplace(
          std::make_pair(projection.source, projection.reduceAxis),
          projections.size());
      presenceSlots.push_back(it->second);
      if (inserted)
        projections.push_back(projection);
    }
    SmallVector<Value> staticPresence;
    SmallVector<unsigned> dynamicSlots(projections.size());
    for (auto [i, projection] : llvm::enumerate(projections)) {
      Value present = staticPresenceFor(rw, loc, projection, proof, mass);
      staticPresence.push_back(present);
      if (present)
        continue;
      Type type = withElement(projection.source.getType(), rw.getI1Type());
      if (projection.reduceAxis >= 0) {
        SmallVector<int64_t> shape(cast<RankedTensorType>(type).getShape());
        shape.erase(shape.begin() + projection.reduceAxis);
        type = shape.empty() ? Type(rw.getI1Type())
                             : RankedTensorType::get(shape, rw.getI1Type());
      }
      dynamicSlots[i] = seeds.size();
      seeds.push_back(rw.create<arith::ConstantOp>(loc, rw.getZeroAttr(type)));
    }
    Value lo = peak.getLowerBound(), hi = peak.getUpperBound();
    if (range.lower.value || range.upper.value)
      std::tie(lo, hi) = clampOwnerRange(rw, loc, lo, hi, range);
    auto loop = rw.create<scf::ForOp>(loc, lo, hi, peak.getStep(), seeds);
    for (NamedAttribute attr : peak->getDiscardableAttrs())
      loop->setAttr(attr.getName(), attr.getValue());
    if (!marker.empty())
      loop->removeAttr(marker);
    // The fused recurrence depends on the previous center and mass together.
    loop->removeAttr("kir.reassociate");
    rw.setInsertionPointToStart(loop.getBody());
    auto iter = loop.getRegionIterArgs();
    IRMapping map;
    map.map(peak.getInductionVar(), loop.getInductionVar());
    map.map(peak.getRegionIterArgs()[0], iter[0]);
    // The weight mask was proved equivalent to the peak mask. Guard just
    // the score producers where a masked value product must still evaluate
    // zero times its original operand (including non-finite values).
    if (peakMask && !range.lower.value && !range.upper.value &&
        peakScore.getDefiningOp() &&
        peakScore.getDefiningOp()->getBlock() == peak.getBody() &&
        peak.isDefinedOutsideOfLoop(peakMask.getFalseValue())) {
      cloneGuardedScore(rw, peak, peakMask, map, lanes.scalarScoreGuardMarker);
      rw.clone(*peak.getBody()->getTerminator()->getOperand(0).getDefiningOp(), map);
    } else {
      for (Operation &op : peak.getBody()->without_terminator())
        rw.clone(op, map);
    }
    Value newPeak = map.lookup(peak.getBody()->getTerminator()->getOperand(0));
    Value negInf = seeds[0];
    auto empty = [&](Value v) -> Value {
      return rw.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, v, negInf);
    };
    Value zero = rw.create<arith::ConstantOp>(loc, rw.getZeroAttr(newPeak.getType()));
    Value origin = rw.create<arith::SelectOp>(loc, empty(newPeak), zero, newPeak);
    const auto &exp = *proof.exponent;
    auto expFlags = kir::getFastMathFlags(exp.op);
    auto select = [&](Value cond, Value a, Value b) -> Value {
      return rw.create<arith::SelectOp>(loc, cond, a, b);
    };
    Value alpha = kir::normalizationAlpha(
        Value(iter[0]), origin, zero, empty, select,
        [&](Value old, Value current) -> Value {
          Value delta = rw.create<arith::SubFOp>(loc, old, current, exp.subFlags);
          if (exp.scale)
            delta = rw.create<arith::MulFOp>(
                loc, delta, broadcast(lanes, rw, loc, exp.scale, delta.getType()),
                exp.mulFlags);
          Value weight = isa<math::Exp2Op>(exp.op)
                             ? rw.create<math::Exp2Op>(loc, delta, expFlags).getResult()
                             : rw.create<math::ExpOp>(loc, delta, expFlags).getResult();
          if (lanes.scalarWeights)
            if (auto mode = exp.op->getAttr("denormal-fp-math"))
              weight.getDefiningOp()->setAttr("denormal-fp-math", mode);
          return weight;
        });

    map.map(peakResult, origin);
    for (Operation *view : proof.centerViews)
      rw.clone(*view, map);
    map.map(mass.getInductionVar(), loop.getInductionVar());
    map.map(mass.getRegionIterArgs(), iter.slice(1, terms.size()));
    if (lanes.scalarWeights)
      for (Value score : proof.scores)
        map.map(score, map.lookupOrDefault(peakScore));
    for (Operation &op : mass.getBody()->without_terminator())
      if (!llvm::is_contained(mass.getBody()->getTerminator()->getOperands(),
                              op.getNumResults() == 1 ? op.getResult(0) : Value()) &&
          !(lanes.scalarWeights && op.getNumResults() == 1 &&
            llvm::is_contained(proof.scores, op.getResult(0))))
        rw.clone(op, map);

    SmallVector<Value> nextValues{newPeak};
    for (auto [i, term] : llvm::enumerate(terms)) {
      Value carry = iter[i + 1];
      Value scale = broadcast(lanes, rw, loc, alpha, carry.getType(), 0, mass.getInitArgs()[i]);
      nextValues.push_back(kir::mergeNormalizationCarry(
          carry, scale, map.lookupOrDefault(term),
          [&](Value a, Value s) -> Value {
            return rw.create<arith::MulFOp>(
                loc, a, s, addFlags[i] & (exp.subFlags | expFlags));
          },
          [&](Value a, Value b) -> Value {
            return rw.create<arith::AddFOp>(loc, a, b, addFlags[i]);
          }));
    }
    for (auto [i, projection] : llvm::enumerate(projections)) {
      if (staticPresence[i])
        continue;
      Value seen = emitPresence(rw, loc, projection.source, proof, map);
      if (projection.reduceAxis >= 0)
        seen = lanes.reduceAny(rw, loc, seen, projection.reduceAxis);
      Value oldSeen = iter[dynamicSlots[i]];
      nextValues.push_back(rw.create<arith::OrIOp>(loc, oldSeen, seen));
    }
    rw.create<scf::YieldOp>(loc, nextValues);
    if (lanes.scalarStrip)
      lanes.scalarStrip(loop, alpha);

    if (lanes.maskedScalarRange && peakMask &&
        !range.lower.value && !range.upper.value) {
      SmallVector<ScalarMaskedProduct> products;
      bool covered = llvm::all_of(llvm::enumerate(terms), [&](auto entry) {
        unsigned i = entry.index();
        Value term = entry.value();
        auto mask = projectPresence(term, proof).source.getDefiningOp<arith::SelectOp>();
        if (!mask)
          return false;
        auto mul = term.getDefiningOp<arith::MulFOp>();
        Value weight = mul ? proof.input(term) : term;
        for (Value v = weight; v; v = proof.input(v)) {
          if (v == mask.getResult()) {
            if (mul)
              products.push_back({i + 1, mul.getLhs() == weight ? 0u : 1u});
            return true;
          }
          Operation *op = v.getDefiningOp();
          if (!op || !(isa<arith::ExtFOp, arith::TruncFOp>(op) ||
                       laneKind(lanes, op) == OnlineLanes::Broadcast))
            return false;
        }
        return false;
      });
      if (covered)
        (*lanes.maskedScalarRange)(loop, products);
    }

    rw.setInsertionPointAfter(loop);
    Value allNegInf = empty(loop.getResult(0));
    SmallVector<Value> outputs;
    for (auto [i, init] : llvm::enumerate(mass.getInitArgs())) {
      unsigned slot = presenceSlots[i];
      Value seen = staticPresence[slot] ? staticPresence[slot]
                                       : loop.getResult(dynamicSlots[slot]);
      auto presence = projectPresence(terms[i], proof);
      if (!lanes.scalarWeights)
        seen = broadcast(lanes, rw, loc, seen, withElement(init.getType(), rw.getI1Type()),
                         presence.broadcastAxis);
      Value repair = rw.create<arith::AndIOp>(
          loc, seen, broadcast(lanes, rw, loc, allNegInf, seen.getType()));
      auto element = cast<FloatType>(getElementTypeOrSelf(init.getType()));
      Value nan = rw.create<arith::ConstantOp>(
          loc, rw.getFloatAttr(element, APFloat::getNaN(element.getFloatSemantics())));
      outputs.push_back(rw.create<arith::SelectOp>(
          loc, repair, broadcast(lanes, rw, loc, nan, init.getType(), 0, init), loop.getResult(i + 1)));
    }
    Operation *insertion =
        version ? version.getOperation() : loop.getOperation();
    for (Operation *view : proof.centerViews) {
      rw.moveOpAfter(view, insertion);
      insertion = view;
    }
    if (version) {
      versionedPeaks.insert(peak);
      SmallVector<Value> result{loop.getResult(0)};
      llvm::append_range(result, outputs);
      rw.create<scf::YieldOp>(loc, result);
      rw.moveOpBefore(peak, version.elseBlock(), version.elseBlock()->end());
      rw.moveOpBefore(mass, version.elseBlock(), version.elseBlock()->end());
      IRMapping literalViews;
      rw.setInsertionPoint(mass);
      for (Operation *view : proof.centerViews) {
        rw.clone(*view, literalViews);
        for (Value old : view->getResults())
          rw.replaceUsesWithIf(old, literalViews.lookup(old),
                               [&](OpOperand &use) {
                                 return mass->isProperAncestor(use.getOwner());
                               });
      }
      auto inElse = [&](OpOperand &use) {
        return version.getElseRegion().isAncestor(use.getOwner()->getParentRegion());
      };
      rw.replaceUsesWithIf(peak.getResult(0), version.getResult(0),
                           [&](OpOperand &use) { return !inElse(use); });
      for (auto [old, replacement] :
           llvm::zip(mass.getResults(), version.getResults().drop_front()))
        rw.replaceUsesWithIf(old, replacement,
                             [&](OpOperand &use) { return !inElse(use); });
      rw.setInsertionPointToEnd(version.elseBlock());
      result.assign(peak.getResults().begin(), peak.getResults().end());
      llvm::append_range(result, mass.getResults());
      rw.create<scf::YieldOp>(loc, result);
      return success();
    }
    if (lanes.allowRescaledResult) {
      auto checked = rw.create<scf::IfOp>(loc, mass.getResultTypes(),
                                          lanes.allowRescaledResult(rw, peak), true);
      rw.setInsertionPointToStart(checked.thenBlock());
      rw.create<scf::YieldOp>(loc, outputs);
      rw.setInsertionPointToStart(checked.elseBlock());
      IRMapping literal;
      literal.map(peakResult, loop.getResult(0));
      for (Operation *view : proof.centerViews)
        rw.clone(*view, literal);
      auto replay = cast<scf::ForOp>(rw.clone(*mass, literal));
      replay->removeAttr(marker);
      rw.create<scf::YieldOp>(loc, replay.getResults());
      outputs.assign(checked.getResults().begin(), checked.getResults().end());
    }
    rw.replaceOp(mass, outputs);
    rw.replaceOp(peak, loop.getResult(0));
    return success();
  }
};

// Expose independently reducible point loops as panel partials on targets
// that place the source points in local buffers instead of register tiles.
struct PrepareOnlinePanels : OpRewritePattern<scf::ForOp> {
  PrepareOnlinePanels(MLIRContext *ctx, int64_t width,
                      llvm::function_ref<bool(scf::ForOp)> canPlace,
                      const OnlineLanes &lanes, StringRef panelWidth, StringRef marker)
      : OpRewritePattern(ctx), width(width), canPlace(canPlace), lanes(lanes),
        panelWidth(panelWidth), marker(marker) {}

  LogicalResult matchAndRewrite(scf::ForOp peak,
                                PatternRewriter &rw) const override {
    auto fn = peak->getParentOfType<func::FuncOp>();
    if (fn->getAttrOfType<StringAttr>("kir.normalization") != "online-eligible" ||
        peak->hasAttr(panelWidth) || peak.getNumResults() != 1 ||
        !isNegInf(peak.getInitArgs()[0], lanes) || !canPlace(peak))
      return failure();
    auto mass = followingFor(peak);
    auto limit = getConstantIntValue(peak.getUpperBound());
    if (!mass || mass.getNumResults() != 1 || !limit || *limit <= width ||
        *limit % 64 || !isZero(mass.getInitArgs()[0], lanes) || !canPlace(mass) ||
        !sameValue(peak.getUpperBound(), mass.getUpperBound()))
      return failure();
    SmallVector<Operation *> peakCombine, massCombine;
    Value max = reductionTerm(peak, 0, peakCombine);
    Value sum = reductionTerm(mass, 0, massCombine);
    if (!max || !sum || !isa<arith::MaxNumFOp, arith::MaximumFOp>(peakCombine[0]) ||
        !isa<arith::AddFOp>(massCombine[0]) ||
        !reorderable(peak, peakCombine[0]) || !reorderable(mass, massCombine[0]))
      return failure();
    MassProof proof(mass, lanes);
    proof.centerValues.insert(peak.getResult(0));
    if (!proof.findExponentials(peak.getResult(0)) ||
        !proof.exponentials.contains(sum))
      return failure();
    auto split = [&](scf::ForOp loop, Operation *combine) {
      Value init = loop.getInitArgs()[0];
      auto [panels, points] = stripMineOwner(rw, loop, width);
      auto loc = panels.getLoc();
      points.getInitArgsMutable()[0].set(init);
      if (auto permitted = panels->getAttr("kir.reassociate"))
        points->setAttr("kir.reassociate", permitted);
      panels->setAttr(panelWidth, rw.getI64IntegerAttr(width));
      panels->setAttr(marker, rw.getUnitAttr());
      rw.setInsertionPoint(panels.getBody()->getTerminator());
      IRMapping operands;
      operands.map(combine->getOperands(),
                   ValueRange{panels.getRegionIterArgs()[0], points.getResult(0)});
      auto *update = rw.clone(*combine, operands);
      panels.getBody()->getTerminator()->setOperand(0, update->getResult(0));
    };
    split(peak, peakCombine[0]);
    split(mass, massCombine[0]);
    return success();
  }

  int64_t width;
  llvm::function_ref<bool(scf::ForOp)> canPlace;
  const OnlineLanes &lanes;
  StringRef panelWidth, marker;
};

LogicalResult applyOnlinePatterns(Operation &scope, RewritePatternSet patterns,
                                  bool *changed = nullptr) {
  SmallVector<Operation *> loops;
  scope.walk([&](scf::ForOp loop) { loops.push_back(loop); });
  GreedyRewriteConfig config;
  config.strictMode = GreedyRewriteStrictness::ExistingOps;
  config.fold = false;
  config.cseConstants = false;
  config.enableRegionSimplification = GreedySimplifyRegionLevel::Disabled;
  return applyOpPatternsGreedily(loops, std::move(patterns), config, changed);
}
} // namespace

std::optional<OnlineScalarMass>
matchOnlineScalarMass(scf::ForOp peak, StringRef placementPrefix) {
  auto fn = peak->getParentOfType<func::FuncOp>();
  const OnlineLanes lanes;
  if (fn->getAttrOfType<StringAttr>("kir.normalization") != "online-eligible" ||
      peak.getNumResults() != 1 || !peak.getResult(0).getType().isF32() ||
      !isNegInf(peak.getInitArgs()[0], lanes))
    return {};
  auto mass = followingFor(peak);
  if (!mass || !sameRange(peak, mass) || !replayable(peak) || !replayable(mass))
    return {};

  SmallVector<Operation *> combine;
  Value score = reductionTerm(peak, 0, combine);
  if (!score || !isa<arith::MaxNumFOp>(combine.front()) ||
      !reorderable(peak, combine.front()))
    return {};
  for (auto [i, seed] : llvm::enumerate(mass.getInitArgs())) {
    combine.clear();
    Value term = reductionTerm(mass, i, combine);
    auto *exp = term ? term.getDefiningOp() : nullptr;
    if (!isa_and_nonnull<math::ExpOp, math::Exp2Op>(exp) ||
        !isZero(seed, lanes) || !isa<arith::AddFOp>(combine.front()) ||
        !reorderable(mass, combine.front()) ||
        !mass.getRegionIterArgs()[i].hasOneUse() ||
        !combine.front()->hasOneUse())
      continue;
    auto sub = exp->getOperand(0).getDefiningOp<arith::SubFOp>();
    if (sub && sub.getRhs() == peak.getResult(0) &&
        sameIterationValue(score, sub.getLhs(), peak, mass, placementPrefix))
      return OnlineScalarMass{mass, unsigned(i), exp, sub, combine.front()};
  }
  return {};
}

LogicalResult fuseOnlineOwnerStrips(Operation &scope, const OnlineLanes &lanes,
                                   StringRef marker, bool *didFuse) {
  bool joined = false;
  if (lanes.scalarWeights) {
    RewritePatternSet joins(scope.getContext());
    joins.add<JoinMassLoops>(scope.getContext(), lanes);
    if (failed(applyOnlinePatterns(scope, std::move(joins), &joined)))
      return failure();
  }
  RewritePatternSet patterns(scope.getContext());
  patterns.add<FuseOnlinePair>(scope.getContext(), lanes, marker);
  bool changed = false;
  if (failed(applyOnlinePatterns(scope, std::move(patterns), &changed)))
    return failure();
  if (didFuse)
    *didFuse = changed || joined;
  if (changed || joined) {
    // The cloned panels can use equivalent constants and addresses defined
    // above the fused loop. Include their definitions in the CSE traversal.
    IRRewriter rewriter(scope.getContext());
    DominanceInfo dominance(&scope);
    eliminateCommonSubExpressions(rewriter, dominance, &scope);
  }
  return success();
}

LogicalResult
prepareOnlineOwnerStrips(Operation &scope, int64_t width,
                         llvm::function_ref<bool(scf::ForOp)> canPlace,
                         const OnlineLanes &lanes, StringRef panelWidth,
                         StringRef marker) {
  RewritePatternSet patterns(scope.getContext());
  patterns.add<PrepareOnlinePanels>(scope.getContext(), width, canPlace, lanes, panelWidth,
                                     marker);
  return applyOnlinePatterns(scope, std::move(patterns));
}
} // namespace intentdsl::shared
