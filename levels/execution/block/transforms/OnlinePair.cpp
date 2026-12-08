#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/FoldPanel.h"
#include "intentdsl/levels/execution/block/ir/RegisterTiles.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OnlineNormalization.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/CSE.h"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block {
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

Value unbroadcast(Value v) {
  while (auto op = v.getDefiningOp<iblock::TileBroadcast>())
    v = op.getValue();
  return v;
}

bool isFloatConstant(Value v, llvm::function_ref<bool(const APFloat &)> pred) {
  auto c = unbroadcast(v).getDefiningOp<arith::ConstantOp>();
  if (!c)
    return false;
  if (auto attr = dyn_cast<FloatAttr>(c.getValue()))
    return pred(attr.getValue());
  if (auto attr = dyn_cast<DenseFPElementsAttr>(c.getValue());
      attr && attr.isSplat())
    return pred(attr.getSplatValue<APFloat>());
  return false;
}

bool isZero(Value v) {
  return isFloatConstant(v, [](const APFloat &f) { return f.isZero(); });
}
bool isNegInf(Value v) {
  return isFloatConstant(v, [](const APFloat &f) {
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

struct Exponent {
  Operation *op;
  Value scale;
  arith::FastMathFlags subFlags;
  arith::FastMathFlags mulFlags;
};

// These shapes only expose the existing center along independent lanes.
bool isCenterView(Operation *op) {
  if (isa<iblock::TileBroadcast>(op))
    return true;
  if (auto r = dyn_cast<iblock::TileReduce>(op)) {
    auto ty = cast<RankedTensorType>(r.getFragment().getType());
    return ty.getDimSize(r.getAxis()) == 1;
  }
  return false;
}

struct MassProof {
  scf::ForOp loop;
  DenseSet<Value> exponentials;
  SmallVector<Operation *> centerViews;
  std::optional<Exponent> exponent;
  DenseSet<Value> centerValues;

  explicit MassProof(scf::ForOp loop) : loop(loop) {}

  bool findExponentials(Value v, bool shifted = false, Value scale = {},
                        arith::FastMathFlags subFlags = {},
                        arith::FastMathFlags mulFlags = {}) {
    bool found = false;
    for (OpOperand &use : v.getUses()) {
      Operation *op = use.getOwner();
      if (!loop->isProperAncestor(op)) {
        auto *ancestor = loop->getBlock()->findAncestorOpInBlock(*op);
        if (ancestor && loop->isBeforeInBlock(ancestor))
          continue;
        if (shifted || !ancestor || !isCenterView(op))
          return false;
        centerViews.push_back(op);
      }
      if (!shifted) {
        if (isCenterView(op)) {
          centerValues.insert(op->getResult(0));
          if (!findExponentials(op->getResult(0)))
            return false;
        } else if (auto sub = dyn_cast<arith::SubFOp>(op);
                   sub && sub.getRhs() == v && sub.getLhs() != v) {
          if (!findExponentials(sub, true, {}, sub.getFastmath()))
            return false;
        } else {
          return false;
        }
      } else if (auto mul = dyn_cast<arith::MulFOp>(op); mul && !scale) {
        Value other = unbroadcast(use.getOperandNumber() == 0 ? mul.getRhs()
                                                             : mul.getLhs());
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
    if (isa<iblock::TileBroadcast, arith::ExtFOp, arith::TruncFOp>(op))
      return op->getOperand(0);
    if (auto reduce = dyn_cast<iblock::TileReduce>(op);
        reduce && reduce.getAlgebra() == "sum")
      return reduce.getFragment();
    if (auto sel = dyn_cast<arith::SelectOp>(op); sel &&
        independent(sel.getCondition())) {
      if (isZero(sel.getFalseValue()))
        return sel.getTrueValue();
      if (isZero(sel.getTrueValue()))
        return sel.getFalseValue();
    }
    if (isa<arith::MulFOp>(op) ||
        (isa<iblock::TileDot>(op) && !cast<iblock::TileDot>(op).getAcc())) {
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
      return term && isZero(nested.getInitArgs()[i]) &&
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

Value broadcast(OpBuilder &b, Location loc, Value v, Type to, int axis = 0) {
  return v.getType() == to ? v
                           : fragment::broadcast(
                                 b, loc, to, v,
                                 isa<RankedTensorType>(v.getType()) ? axis : -1);
}

Value reduceAny(OpBuilder &b, Location loc, Value v, unsigned axis) {
  auto ty = cast<RankedTensorType>(v.getType());
  SmallVector<int64_t> shape(ty.getShape());
  shape.erase(shape.begin() + axis);
  Type type = shape.empty() ? Type(b.getI1Type())
                            : RankedTensorType::get(shape, b.getI1Type());
  return fragment::reduce(b, loc, type, v, "max", axis);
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
  if (auto reduce = term.getDefiningOp<iblock::TileReduce>())
    return reduceAny(b, loc, active, reduce.getAxis());
  if (auto dot = term.getDefiningOp<iblock::TileDot>()) {
    bool lhs = input == dot.getA();
    unsigned inner = lhs || dot.getTransposeRhs() ? 1 : 0;
    return broadcast(b, loc, reduceAny(b, loc, active, inner), ty, lhs ? 0 : 1);
  }
  if (auto expand = term.getDefiningOp<iblock::TileBroadcast>())
    return broadcast(b, loc, active, ty, expand.getAxis());
  return active;
}

struct PresenceProjection {
  Value source;
  int64_t reduceAxis = -1;
  unsigned broadcastAxis = 0;
};

PresenceProjection projectPresence(Value term, const MassProof &proof) {
  auto stripCasts = [](Value v) {
    while (isa_and_nonnull<arith::ExtFOp, arith::TruncFOp>(v.getDefiningOp()))
      v = v.getDefiningOp()->getOperand(0);
    return v;
  };
  term = stripCasts(term);
  if (auto reduce = term.getDefiningOp<iblock::TileReduce>())
    return {stripCasts(reduce.getFragment()), int64_t(reduce.getAxis())};
  if (auto dot = term.getDefiningOp<iblock::TileDot>()) {
    Value input = proof.input(term);
    bool lhs = input == dot.getA();
    return {stripCasts(input), lhs || dot.getTransposeRhs() ? 1 : 0,
            lhs ? 0u : 1u};
  }
  return {term};
}

// For a prefix guard on consecutive members, the first member witnesses
// presence whenever any member does. Counted i32 panels widened before
// scaling give an increasing signed i64 coordinate, including the lane offset.
Value prefixPresence(OpBuilder &b, Location loc, PresenceProjection projection,
                     const MassProof &proof, scf::ForOp loop) {
  auto select = projection.source.getDefiningOp<arith::SelectOp>();
  if (projection.reduceAxis < 0 || !select ||
      !isZero(select.getFalseValue()) ||
      !proof.exponentials.contains(select.getTrueValue()) ||
      !loop.getInductionVar().getType().isInteger(32) ||
      getConstantIntValue(loop.getStep()).value_or(0) <= 0)
    return {};
  auto cmp = select.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!cmp)
    return {};
  using P = arith::CmpIPredicate;
  auto pred = cmp.getPredicate();
  Value index = cmp.getLhs(), bound = cmp.getRhs();
  if (pred == P::sge || pred == P::sgt) {
    std::swap(index, bound);
    pred = pred == P::sge ? P::sle : P::slt;
  }
  if (pred != P::sle && pred != P::slt)
    return {};
  auto indices = index.getDefiningOp<iblock::TileBroadcast>();
  auto limits = bound.getDefiningOp<iblock::TileBroadcast>();
  if (!indices || !limits || indices.getAxis() != projection.reduceAxis ||
      limits.getAxis() != 1 - projection.reduceAxis ||
      !loop.isDefinedOutsideOfLoop(limits.getValue()))
    return {};
  auto offset = indices.getValue().getDefiningOp<arith::AddIOp>();
  if (!offset)
    return {};
  auto lane = offset.getRhs().getDefiningOp<iblock::TileAxis>();
  auto base = offset.getLhs().getDefiningOp<iblock::TileBroadcast>();
  if (!lane || !base)
    return {};
  auto product = base.getValue().getDefiningOp<arith::MulIOp>();
  if (!product || !product.getType().isInteger(64))
    return {};
  auto widened = product.getLhs().getDefiningOp<arith::ExtSIOp>();
  auto width = getConstantIntValue(product.getRhs());
  auto laneType = cast<RankedTensorType>(lane.getType());
  if (!widened || widened.getIn() != loop.getInductionVar() || !width ||
      *width != laneType.getNumElements() ||
      *width <= 0 || *width > INT64_MAX / (int64_t{1} << 31))
    return {};
  Value first = b.create<arith::ExtSIOp>(loc, b.getI64Type(), loop.getLowerBound());
  first = b.create<arith::MulIOp>(
      loc, first, b.create<arith::ConstantIntOp>(loc, *width, 64));
  Value upper = limits.getValue();
  Value inside = b.create<arith::CmpIOp>(
      loc, pred, broadcast(b, loc, first, upper.getType()), upper);
  Value nonempty = b.create<arith::CmpIOp>(
      loc, P::slt, loop.getLowerBound(), loop.getUpperBound());
  return b.create<arith::AndIOp>(
      loc, inside, broadcast(b, loc, nonempty, inside.getType()));
}

struct FuseOnlinePair : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp peak,
                                PatternRewriter &rw) const override {
    if (!peak->hasAttr("block.online_normalization"))
      return failure();
    if (peak.getNumResults() != 1 || !isNegInf(peak.getInitArgs()[0]))
      return rw.notifyMatchFailure(peak, "peak must have one negative infinity seed");
    auto mass = followingFor(peak);
    if (!mass || !mass->hasAttr("block.online_normalization") ||
        mass.getNumResults() == 0 ||
        !sameValue(peak.getLowerBound(), mass.getLowerBound()) ||
        !sameValue(peak.getUpperBound(), mass.getUpperBound()) ||
        !sameValue(peak.getStep(), mass.getStep()))
      return rw.notifyMatchFailure(peak, "mass must have the same panel range");

    SmallVector<Operation *> combine;
    if (!reductionTerm(peak, 0, combine) ||
        !isa<arith::MaximumFOp, arith::MaxNumFOp>(combine[0]) ||
        !reorderable(peak, combine[0]))
      return rw.notifyMatchFailure(peak, "peak is not a reorderable maximum");
    if (!replayable(peak) || !replayable(mass))
      return rw.notifyMatchFailure(peak, "panel bodies have competing effects");
    Value peakResult = peak.getResult(0);
    MassProof proof{mass};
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
      if (!add || !isZero(init) || !reorderable(mass, add) ||
          !proof.linear(term))
        return rw.notifyMatchFailure(mass, "carry must add a linear function of exp");
      terms.push_back(term);
      addFlags.push_back(add.getFastmath());
    }
    for (Value init : mass.getInitArgs())
      if (!proof.independent(init))
        return rw.notifyMatchFailure(mass, "mass seed uses its center");

    Location loc = mass.getLoc();
    rw.setInsertionPoint(mass);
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
      Value present = prefixPresence(rw, loc, projection, proof, mass);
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
    auto loop = rw.create<scf::ForOp>(
        loc, peak.getLowerBound(), peak.getUpperBound(), peak.getStep(), seeds);
    for (NamedAttribute attr : peak->getDiscardableAttrs())
      loop->setAttr(attr.getName(), attr.getValue());
    loop->removeAttr("block.online_normalization");
    // The fused recurrence depends on the previous center and mass together.
    loop->removeAttr("kir.reassociate");
    rw.setInsertionPointToStart(loop.getBody());
    auto iter = loop.getRegionIterArgs();
    IRMapping map;
    map.map(peak.getInductionVar(), loop.getInductionVar());
    map.map(peak.getRegionIterArgs()[0], iter[0]);
    for (Operation &op : peak.getBody()->without_terminator())
      rw.clone(op, map);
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
                loc, delta, broadcast(rw, loc, exp.scale, delta.getType()),
                exp.mulFlags);
          if (isa<math::Exp2Op>(exp.op))
            return rw.create<math::Exp2Op>(loc, delta, expFlags);
          return rw.create<math::ExpOp>(loc, delta, expFlags);
        });

    map.map(peakResult, origin);
    for (Operation *view : proof.centerViews)
      rw.clone(*view, map);
    map.map(mass.getInductionVar(), loop.getInductionVar());
    map.map(mass.getRegionIterArgs(), iter.slice(1, terms.size()));
    for (Operation &op : mass.getBody()->without_terminator())
      if (!llvm::is_contained(mass.getBody()->getTerminator()->getOperands(),
                              op.getNumResults() == 1 ? op.getResult(0) : Value()))
        rw.clone(op, map);

    SmallVector<Value> nextValues{newPeak};
    for (auto [i, term] : llvm::enumerate(terms)) {
      Value carry = iter[i + 1];
      Value scale = broadcast(rw, loc, alpha, carry.getType());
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
        seen = reduceAny(rw, loc, seen, projection.reduceAxis);
      Value oldSeen = iter[dynamicSlots[i]];
      nextValues.push_back(rw.create<arith::OrIOp>(loc, oldSeen, seen));
    }
    rw.create<scf::YieldOp>(loc, nextValues);

    rw.setInsertionPointAfter(loop);
    Value allNegInf = empty(loop.getResult(0));
    SmallVector<Value> outputs;
    for (auto [i, init] : llvm::enumerate(mass.getInitArgs())) {
      unsigned slot = presenceSlots[i];
      Value seen = staticPresence[slot] ? staticPresence[slot]
                                       : loop.getResult(dynamicSlots[slot]);
      auto presence = projectPresence(terms[i], proof);
      seen = broadcast(rw, loc, seen, withElement(init.getType(), rw.getI1Type()),
                       presence.broadcastAxis);
      Value repair = rw.create<arith::AndIOp>(
          loc, seen, broadcast(rw, loc, allNegInf, seen.getType()));
      auto element = cast<FloatType>(getElementTypeOrSelf(init.getType()));
      Value nan = rw.create<arith::ConstantOp>(
          loc, rw.getFloatAttr(element, APFloat::getNaN(element.getFloatSemantics())));
      outputs.push_back(rw.create<arith::SelectOp>(
          loc, repair, broadcast(rw, loc, nan, init.getType()), loop.getResult(i + 1)));
    }
    Operation *insertion = loop;
    for (Operation *view : proof.centerViews) {
      rw.moveOpAfter(view, insertion);
      insertion = view;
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
                      llvm::function_ref<bool(scf::ForOp)> canPlace)
      : OpRewritePattern(ctx), width(width), canPlace(canPlace) {}

  LogicalResult matchAndRewrite(scf::ForOp peak,
                                PatternRewriter &rw) const override {
    auto fn = peak->getParentOfType<func::FuncOp>();
    if (fn->getAttrOfType<StringAttr>("kir.normalization") != "online-eligible" ||
        peak->hasAttr("block.stream_panel_width") || peak.getNumResults() != 1 ||
        !isNegInf(peak.getInitArgs()[0]) || !canPlace(peak))
      return failure();
    auto mass = followingFor(peak);
    auto limit = getConstantIntValue(peak.getUpperBound());
    if (!mass || mass.getNumResults() != 1 || !limit || *limit <= width ||
        *limit % 64 || !isZero(mass.getInitArgs()[0]) || !canPlace(mass) ||
        !sameValue(peak.getUpperBound(), mass.getUpperBound()))
      return failure();
    SmallVector<Operation *> peakCombine, massCombine;
    Value max = reductionTerm(peak, 0, peakCombine);
    Value sum = reductionTerm(mass, 0, massCombine);
    if (!max || !sum || !isa<arith::MaxNumFOp, arith::MaximumFOp>(peakCombine[0]) ||
        !isa<arith::AddFOp>(massCombine[0]) ||
        !reorderable(peak, peakCombine[0]) || !reorderable(mass, massCombine[0]))
      return failure();
    MassProof proof(mass);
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
      panels->setAttr("block.stream_panel_width", rw.getI64IntegerAttr(width));
      panels->setAttr("block.online_normalization", rw.getUnitAttr());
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

LogicalResult fuseOnlineOwnerStrips(Operation &scope) {
  RewritePatternSet patterns(scope.getContext());
  patterns.add<FuseOnlinePair>(scope.getContext());
  bool changed = false;
  if (failed(applyOnlinePatterns(scope, std::move(patterns), &changed)))
    return failure();
  if (changed) {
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
                         llvm::function_ref<bool(scf::ForOp)> canPlace) {
  RewritePatternSet patterns(scope.getContext());
  patterns.add<PrepareOnlinePanels>(scope.getContext(), width, canPlace);
  return applyOnlinePatterns(scope, std::move(patterns));
}
} // namespace intentdsl::block
