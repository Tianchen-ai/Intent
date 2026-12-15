#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#pragma once
#include "compilerinfra/Assembly.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/Support/MathExtras.h"
namespace intentdsl::dsa {
struct LocalSupply {
  int64_t capacity, budget, alignment, consumers, reductionScratchPerColumn;
  bool asynchronous;
  int64_t featurePanelMembers;
  int64_t indexScratchPerMember;
  int64_t randomScratchBytes = 0;
  std::string libraryTransposeImpl;
  std::string librarySoftmaxImpl;
  std::string libraryLayerNormImpl;
  std::string libraryEstimator;
  std::string libraryGatherImpl;
  // Scratch bytes per lane for an authorized alternative to certified math.
  std::optional<int64_t> (*approxScratch)(
      mlir::Operation *, const compilerinfra::TargetProfile &) = nullptr;
  bool supportsTicketBatches = false;
  bool (*streamComparison)(mlir::arith::CmpFPredicate) = nullptr;
  int64_t iterationsPerDispatch = 0;
  int64_t divisionGroupRows = 1;
  std::string ownerLibraryEstimator;
};
inline int64_t f32ScratchTilesFor(mlir::Operation &op, const LocalSupply &caps,
                                  const compilerinfra::TargetProfile &profile) {
  if (mlir::isa<mlir::math::ExpOp, mlir::math::Exp2Op, mlir::math::LogOp,
                mlir::arith::MinimumFOp>(op))
    return 1;
  if (mlir::isa<mlir::math::SqrtOp, mlir::arith::DivFOp>(op)) {
    if (caps.approxScratch)
      if (auto bytes = caps.approxScratch(&op, profile))
        return llvm::divideCeil(*bytes, int64_t(sizeof(float)));
    return 6;
  }
  return 0;
}
mlir::LogicalResult verifyProgram(mlir::ModuleOp,
                                  const compilerinfra::TargetProfile &,
                                  bool supplied);
} // namespace intentdsl::dsa
