#pragma once
#include "compilerinfra/Assembly.h"
#include "compilerinfra/Proofs.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {

bool canNarrowLinearAddress(mlir::Operation &op,
                            const compilerinfra::IntegerRangeContext *ranges = nullptr);
mlir::LogicalResult verifyMaterializedAddresses(mlir::Operation *scope,
                                                llvm::StringRef addressOp);
void narrowMaterializedAddresses(mlir::ModuleOp module, bool final = true);
void addNarrowAddressPass(mlir::OpPassManager &pm);

} // namespace intentdsl::cpu

namespace intentdsl::cpu::address {
using namespace mlir;

template <typename ConcreteOp>
struct AllRegionsBranchModel
    : public RegionBranchOpInterface::ExternalModel<
          AllRegionsBranchModel<ConcreteOp>, ConcreteOp> {
  OperandRange getEntrySuccessorOperands(Operation *op,
                                         RegionBranchPoint) const {
    return OperandRange(op->operand_end(), op->operand_end());
  }
  void getEntrySuccessorRegions(
      Operation *op, ArrayRef<Attribute>,
      SmallVectorImpl<RegionSuccessor> &regions) const {
    getSuccessorRegions(op, RegionBranchPoint::parent(), regions);
  }
  void getSuccessorRegions(Operation *op, RegionBranchPoint point,
                           SmallVectorImpl<RegionSuccessor> &regions) const {
    if (point.isParent()) {
      for (Region &r : op->getRegions())
        if (!r.empty())
          regions.emplace_back(&r);
    }
    regions.emplace_back();
  }
};

template <typename... Ops>
void attachRegionBranches(MLIRContext &ctx) {
  (Ops::template attachInterface<AllRegionsBranchModel<Ops>>(ctx), ...);
}

// Both exits use the same single-IV, half-open loop convention. The first
// three operands are the lower bound, exclusive upper bound and step.
template <typename Model, typename Op>
struct SteppedLoop : LoopLikeOpInterface::ExternalModel<Model, Op> {
  SmallVector<Region *> getLoopRegions(Operation *op) const {
    return {&op->getRegion(0)};
  }
  std::optional<SmallVector<Value>> getLoopInductionVars(Operation *op) const {
    if (op->getRegion(0).empty() || op->getRegion(0).front().getNumArguments() < 1)
      return std::nullopt;
    return SmallVector<Value>{op->getRegion(0).front().getArgument(0)};
  }
  std::optional<SmallVector<OpFoldResult>>
  getLoopLowerBounds(Operation *op) const {
    return SmallVector<OpFoldResult>{OpFoldResult(op->getOperand(0))};
  }
  std::optional<SmallVector<OpFoldResult>>
  getLoopUpperBounds(Operation *op) const {
    return SmallVector<OpFoldResult>{OpFoldResult(op->getOperand(1))};
  }
  std::optional<SmallVector<OpFoldResult>> getLoopSteps(Operation *op) const {
    return SmallVector<OpFoldResult>{OpFoldResult(op->getOperand(2))};
  }
};

template <typename ConcreteOp>
struct SteppedRange
    : public InferIntRangeInterface::ExternalModel<
          SteppedRange<ConcreteOp>, ConcreteOp> {
  void inferResultRanges(Operation *op, ArrayRef<ConstantIntRanges> argRanges,
                         SetIntRangeFn setResultRanges) const {
    intrange::detail::defaultInferResultRangesFromOptional(
        cast<InferIntRangeInterface>(op), argRanges, setResultRanges);
  }
  void inferResultRangesFromOptional(Operation *op,
                                     ArrayRef<IntegerValueRange> argRanges,
                                     SetIntLatticeFn setResultRanges) const {
    if (op->getNumRegions() == 0 || op->getRegion(0).empty() ||
        op->getRegion(0).front().getNumArguments() < 1)
      return;
    Value iv = op->getRegion(0).front().getArgument(0);
    unsigned bw = ConstantIntRanges::getStorageBitwidth(iv.getType());
    if (bw == 0)
      return;
    if (argRanges.size() < 3 || argRanges[0].isUninitialized() ||
        argRanges[1].isUninitialized() || argRanges[2].isUninitialized()) {
      setResultRanges(iv, ConstantIntRanges::maxRange(bw));
      return;
    }
    const auto &lbR = argRanges[0].getValue();
    const auto &ubR = argRanges[1].getValue();
    const auto &stR = argRanges[2].getValue();
    APInt lbLo = lbR.smin().sextOrTrunc(bw);
    APInt lbHi = lbR.smax().sextOrTrunc(bw);
    APInt ubHi = ubR.smax().sextOrTrunc(bw);
    APInt stLo = stR.smin().sextOrTrunc(bw);
    APInt stHi = stR.smax().sextOrTrunc(bw);
    if (lbLo.isNegative() || !stLo.isStrictlyPositive()) {
      setResultRanges(iv, ConstantIntRanges::maxRange(bw));
      return;
    }
    if (ubHi.sle(lbLo)) {
      setResultRanges(iv, ConstantIntRanges(lbLo, lbLo, lbLo, lbLo));
      return;
    }
    APInt one(bw, 1, /*isSigned=*/true);
    APInt hi = ubHi - one;
    if (lbLo == lbHi && stLo == stHi) {
      APInt trips = (ubHi - one - lbLo).sdiv(stLo);
      hi = lbLo + trips * stLo;
    }
    setResultRanges(iv, ConstantIntRanges(lbLo, hi, lbLo, hi));
  }
};

} // namespace intentdsl::cpu::address
