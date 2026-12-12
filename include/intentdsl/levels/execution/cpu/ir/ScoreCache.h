#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/execution/cpu/ir/RepeatedScore.h"
#include "llvm/ADT/SmallPtrSet.h"
namespace intentdsl::cpu {
struct ScoreCachePlan {
  int64_t keys = 0;
  int64_t depth = 0;
  double readBytes = 0.0;
  mlir::Operation *record = nullptr;
  mlir::Operation *replay = nullptr;
};
namespace detail {
inline std::optional<int64_t> staticIndexValue(mlir::Value v,
                                               const CallFacts &facts) {
  using namespace mlir;
  if (auto cst = v.getDefiningOp<arith::ConstantIndexOp>())
    return cst.value();
  if (auto dim = v.getDefiningOp<memref::DimOp>()) {
    auto idx = dim.getConstantIndex();
    auto *arr = idx ? facts.shapeOf(dim.getSource()) : nullptr;
    if (arr && *idx < arr->size())
      return (*arr)[*idx].getAsInteger();
    return {};
  }
  auto *op = v.getDefiningOp();
  if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op))
    return {};
  SmallVector<Attribute> operands;
  for (Value operand : op->getOperands()) {
    auto value = staticIndexValue(operand, facts);
    if (!value)
      return {};
    operands.push_back(IntegerAttr::get(operand.getType(), *value));
  }
  SmallVector<OpFoldResult> results;
  if (failed(op->fold(operands, results)) || results.size() != 1)
    return {};
  return getConstantIntValue(results.front());
}

inline int64_t tensorSliceExtent(mlir::Value value, const CallFacts &facts) {
  if (auto axis = kir::memberAxis(value))
    if (auto *shape = facts.shapeOf(axis->first); shape && axis->second < shape->size())
      return (*shape)[axis->second].getAsInteger().value_or(0);
  return 0;
}
inline bool dependsOnValue(mlir::Value v, mlir::Value target) {
  if (v == target)
    return true;
  auto *op = v.getDefiningOp();
  if (!op || op->getNumRegions() != 0)
    return false;
  return llvm::any_of(op->getOperands(),
                      [&](mlir::Value x) { return dependsOnValue(x, target); });
}
} // namespace detail
inline std::optional<ScoreCachePlan>
reusableScores(mlir::Operation *o, const compilerinfra::TargetProfile &p,
               int64_t slotLimit = 1024) {
  using namespace mlir;
  auto facts = p.services.get<CallFacts>();
  if (!facts)
    return {};
  auto rep = repeatedScore(*o);
  if (!rep || !matchPattern(rep->first.getLowerBound(), m_Zero()))
    return {};
  auto keys = detail::staticIndexValue(rep->first.getUpperBound(), *facts);
  // Each owner retains one fp32 score per key on the task's stack.
  if (!keys || *keys <= 0 || *keys > slotLimit)
    return {};

  llvm::SmallPtrSet<Operation *, 16> sliceOps;
  SmallVector<Operation *, 16> stack{rep->record};
  Block *foldBody = rep->first.getBody();
  Value iv = rep->first.getInductionVar();
  int64_t depth = 0;
  double readBytes = 0.0;
  while (!stack.empty()) {
    Operation *cur = stack.pop_back_val();
    if (!sliceOps.insert(cur).second)
      continue;
    auto kind = cur->getName().stripDialect();
    if (kind == "lane_sum" && cur->getNumOperands() == 1 &&
        isa<RankedTensorType>(cur->getOperand(0).getType()))
      depth += detail::tensorSliceExtent(cur->getOperand(0), *facts);
    if (auto fold = dyn_cast<scf::ForOp>(cur)) {
      auto begin = detail::staticIndexValue(fold.getLowerBound(), *facts);
      auto end = detail::staticIndexValue(fold.getUpperBound(), *facts);
      if (begin && end && *begin >= 0 && *end > *begin &&
          matchPattern(fold.getStep(), m_One())) {
        auto reads = fold.getBody()->getOps<memref::LoadOp>();
        if (!reads.empty()) {
          depth += *end - *begin;
          for (auto read : reads)
            if (llvm::any_of(read.getIndices(), [&](Value index) {
                  return detail::dependsOnValue(index, iv);
                }))
              readBytes += (*end - *begin) *
                           (read.getType().getIntOrFloatBitWidth() / 8.);
        }
      }
    }
    if (kind == "slice_read" &&
        llvm::any_of(cur->getOperands().drop_front(),
                     [&](Value c) { return detail::dependsOnValue(c, iv); })) {
      int64_t ext = detail::tensorSliceExtent(cur->getResult(0), *facts);
      unsigned bits =
          cast<ShapedType>(cur->getResult(0).getType()).getElementTypeBitWidth();
      readBytes += double(ext) * double(bits) / 8.0;
    }
    for (Value in : cur->getOperands())
      if (auto *def = in.getDefiningOp(); def && def->getBlock() == foldBody)
        stack.push_back(def);
  }
  if (depth <= 0)
    return {};
  return ScoreCachePlan{*keys, depth, readBytes, rep->record, rep->replay};
}
} // namespace intentdsl::cpu
