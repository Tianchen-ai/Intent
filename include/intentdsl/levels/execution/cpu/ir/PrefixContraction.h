#pragma once
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"

namespace intentdsl::cpu {
inline bool inclusivePrefixMask(mlir::Value masked, mlir::Value owner,
                                mlir::Value token, bool maximum) {
  using namespace mlir;
  Value pred, inactive;
  if (auto branch = masked.getDefiningOp<scf::IfOp>();
      branch && branch->getNumResults() == 1 && !branch.getElseRegion().empty()) {
    pred = branch.getCondition();
    inactive = branch.elseYield().getOperand(0);
  } else if (auto sel = masked.getDefiningOp<arith::SelectOp>()) {
    pred = sel.getCondition();
    inactive = sel.getFalseValue();
  }
  auto cmp = pred ? pred.getDefiningOp<arith::CmpIOp>() : arith::CmpIOp{};
  auto cst = inactive ? inactive.getDefiningOp<arith::ConstantOp>() : arith::ConstantOp{};
  auto neutral = cst ? dyn_cast<FloatAttr>(cst.getValue()) : FloatAttr{};
  if (!cmp || !neutral ||
      !(maximum ? neutral.getValue().isNegInfinity() : neutral.getValue().isPosZero()))
    return false;
  return (cmp.getLhs() == owner && cmp.getRhs() == token &&
          cmp.getPredicate() == arith::CmpIPredicate::sge) ||
         (cmp.getLhs() == token && cmp.getRhs() == owner &&
          cmp.getPredicate() == arith::CmpIPredicate::sle);
}

inline bool causalMaximum(mlir::scf::ForOp loop, mlir::Value owner) {
  using namespace mlir;
  if (!loop || loop.getNumRegionIterArgs() != 1)
    return false;
  auto maximum = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::MaxNumFOp>();
  if (!maximum)
    return false;
  Value carry = loop.getRegionIterArgs().front();
  Value masked = maximum.getLhs() == carry ? maximum.getRhs() :
                 maximum.getRhs() == carry ? maximum.getLhs() : Value{};
  return masked && inclusivePrefixMask(masked, owner, loop.getInductionVar(), true);
}

inline bool acceptsPrefixContraction(mlir::Operation &space, const CallFacts &facts,
                                     const RowMachine &machine, unsigned axis, int64_t batch,
                                     const OrderedValuePanel &value) {
  using namespace mlir;
  if (!machine.dynamicPrefixContraction || batch < machine.packedOwners ||
      batch > machine.orderedMatrixOwners ||
      batch < 2 || batch % 2 || value.tokens <= batch || value.tokens % batch ||
      axis >= space.getRegion(0).front().getNumArguments())
    return false;
  auto loops = repeatedScore(space);
  if (!loops)
    return false;
  for (auto loop : {loops->first, loops->second})
    if (!matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()) ||
        detail::staticIndexValue(loop.getUpperBound(), facts) != value.tokens)
      return false;
  auto owner = space.getRegion(0).front().getArgument(axis);
  if (!causalMaximum(loops->first, owner) ||
      !inclusivePrefixMask(value.weight, owner, loops->second.getInductionVar(), false))
    return false;
  auto mass = loops->second.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
  Value carry = loops->second.getRegionIterArgs()[0];
  return mass && ((mass.getLhs() == carry && mass.getRhs() == value.weight) ||
                  (mass.getRhs() == carry && mass.getLhs() == value.weight));
}
} // namespace intentdsl::cpu
