#include "intentdsl/levels/structured/shared/analysis/SelectionOrder.h"
#include "intentdsl/levels/algorithm/kir/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/algorithm/kir/Ops.h.inc"

namespace intentdsl::shared {
using namespace mlir;

namespace {
struct Choice {
  Value condition, take, keep;
};

Choice choice(Value value) {
  if (auto select = value.getDefiningOp<arith::SelectOp>())
    return {select.getCondition(), select.getTrueValue(), select.getFalseValue()};
  if (auto branch = value.getDefiningOp<scf::IfOp>();
      branch && !branch.getElseRegion().empty()) {
    unsigned result = cast<OpResult>(value).getResultNumber();
    return {branch.getCondition(), branch.thenYield().getOperand(result),
            branch.elseYield().getOperand(result)};
  }
  return {};
}

Value withoutWidening(Value value) {
  if (auto ext = value.getDefiningOp<arith::ExtFOp>())
    return ext.getIn();
  return value;
}

bool indexComparison(Value condition, arith::CmpIPredicate predicate,
                     Value lhs, Value rhs, StringRef mapOpcode) {
  if (auto cmp = condition.getDefiningOp<arith::CmpIOp>())
    return cmp.getPredicate() == predicate && cmp.getLhs() == lhs &&
           (rhs ? cmp.getRhs() == rhs : getConstantIntValue(cmp.getRhs()) == 0);
  auto map = condition.getDefiningOp<kir::Map>();
  return map && map.getOpcode() == mapOpcode && map->getNumOperands() == 2 &&
         map->getOperand(0) == lhs &&
         (rhs ? map->getOperand(1) == rhs
              : getConstantIntValue(map->getOperand(1)) == 0);
}

bool comparesValues(arith::CmpFOp cmp, Value lhs, Value rhs) {
  return cmp && withoutWidening(cmp.getLhs()) == lhs &&
         withoutWidening(cmp.getRhs()) == rhs;
}

bool emptyIndex(Value value) {
  if (auto constant = getConstantIntValue(value))
    return *constant == -1;
  if (auto map = value.getDefiningOp<kir::Map>();
      map && map.getOpcode() == "negate" && map->getNumOperands() == 1)
    return getConstantIntValue(map->getOperand(0)) == 1;
  auto sub = value.getDefiningOp<arith::SubIOp>();
  return sub && getConstantIntValue(sub.getLhs()) == 0 &&
         getConstantIntValue(sub.getRhs()) == 1;
}

// The outgoing candidate must be the item that did not win this slot.
bool displaced(Value next, Value condition, Value old, Value candidate) {
  auto c = choice(next);
  return c.condition == condition && c.take == old && c.keep == candidate;
}
} // namespace

std::optional<SelectionOrder> analyzeSelectionOrder(scf::ForOp loop) {
  auto n = getConstantIntValue(loop.getUpperBound());
  unsigned k = loop.getNumRegionIterArgs() / 2;
  if (!n || *n < 1 || *n > INT32_MAX || !k || k > 16 ||
      loop.getNumRegionIterArgs() != 2 * k ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1)
    return {};
  auto args = loop.getRegionIterArgs();
  auto yielded = loop.getBody()->getTerminator()->getOperands();
  Value candidate = choice(yielded.front()).take;
  Value index = choice(yielded[k]).take;
  if (!candidate || !index || !index.getType().isInteger(32) ||
      !(candidate.getType().isF32() || candidate.getType().isF16() ||
        candidate.getType().isBF16()))
    return {};
  if (auto cast = index.getDefiningOp<arith::IndexCastOp>()) {
    if (cast.getIn() != loop.getInductionVar())
      return {};
  } else {
    auto map = index.getDefiningOp<kir::Map>();
    if (!map || map.getOpcode() != "cast" || map->getNumOperands() != 1 ||
        map->getOperand(0) != loop.getInductionVar())
      return {};
  }

  using IP = arith::CmpIPredicate;
  using FP = arith::CmpFPredicate;
  SelectionOrder result{k, candidate, {}, false, false};
  for (unsigned slot = 0; slot < k; ++slot) {
    auto value = choice(yielded[slot]), position = choice(yielded[k + slot]);
    Value old = args[slot], oldIndex = args[k + slot];
    if (!value.condition || value.condition != position.condition ||
        value.take != candidate || position.take != index ||
        value.keep != old || position.keep != oldIndex ||
        old.getType() != result.candidate.getType() ||
        !oldIndex.getType().isInteger(32) || !emptyIndex(loop.getInitArgs()[k + slot]))
      return {};

    // Live candidate wins an empty slot or wins the lexicographic comparison.
    auto live = value.condition.getDefiningOp<arith::AndIOp>();
    auto win = live ? live.getRhs().getDefiningOp<arith::OrIOp>() : arith::OrIOp();
    auto greaterOrEmpty =
        win ? win.getLhs().getDefiningOp<arith::OrIOp>() : arith::OrIOp();
    auto tie = win ? win.getRhs().getDefiningOp<arith::AndIOp>() : arith::AndIOp();
    if (!greaterOrEmpty || !tie ||
        !indexComparison(live.getLhs(), IP::sge, index, {}, "ge") ||
        !indexComparison(greaterOrEmpty.getLhs(), IP::slt, oldIndex, {}, "lt") ||
        !indexComparison(tie.getRhs(), IP::slt, index, oldIndex, "lt"))
      return {};
    auto strict = greaterOrEmpty.getRhs().getDefiningOp<arith::CmpFOp>();
    auto equal = tie.getLhs().getDefiningOp<arith::CmpFOp>();
    if (!comparesValues(strict, candidate, old) ||
        !comparesValues(equal, candidate, old) || equal.getPredicate() != FP::OEQ ||
        (strict.getPredicate() != FP::OGT && strict.getPredicate() != FP::OLT))
      return {};
    bool descending = strict.getPredicate() == FP::OGT;
    if (slot && result.descending != descending)
      return {};
    result.descending = descending;
    auto nnan = arith::FastMathFlags::nnan;
    result.replayUnordered |= !bitEnumContainsAll(strict.getFastmath(), nnan) ||
                              !bitEnumContainsAll(equal.getFastmath(), nnan);
    if (slot + 1 < k) {
      Value next = choice(yielded[slot + 1]).take;
      Value nextIndex = choice(yielded[k + slot + 1]).take;
      if (!next || !nextIndex ||
          !displaced(next, value.condition, old, candidate) ||
          !displaced(nextIndex, value.condition, oldIndex, index))
        return {};
      candidate = next;
      index = nextIndex;
    }
  }

  auto effects = getEffectsRecursively(loop);
  if (!effects || !llvm::all_of(*effects, [](const auto &effect) {
        return isa<MemoryEffects::Read>(effect.getEffect());
      }))
    return {};

  // Project only the candidate's backward slice. The network and independent
  // computations have no effect on the packed key.
  BackwardSliceOptions options;
  options.inclusive = true;
  options.omitBlockArguments = true;
  options.filter = [&](Operation *op) { return op->getBlock() == loop.getBody(); };
  if (!loop.isDefinedOutsideOfLoop(result.candidate) &&
      result.candidate.getParentBlock() != loop.getBody())
    return {};
  if (llvm::is_contained(args, result.candidate))
    return {};
  SetVector<Operation *> slice;
  if (!loop.isDefinedOutsideOfLoop(result.candidate))
    getBackwardSlice(result.candidate, &slice, options);
  for (Operation *op : slice) {
    // These are the scalar values projected by StripProjection.
    if (!isa<memref::LoadOp, arith::ConstantOp>(op) &&
        !(op->hasTrait<OpTrait::Elementwise>() && isMemoryEffectFree(op) &&
          !op->getNumRegions() && op->getNumOperands() && op->getNumResults() == 1))
      return {};
    if (auto load = dyn_cast<memref::LoadOp>(op);
        load && !loop.isDefinedOutsideOfLoop(load.getMemRef()))
      return {};
    if (llvm::any_of(op->getOperands(), [&](Value value) {
          return llvm::is_contained(args, value);
        }))
      return {};
  }
  llvm::append_range(result.producers, slice);
  return result;
}
} // namespace intentdsl::shared
