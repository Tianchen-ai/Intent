#pragma once
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
namespace intentdsl::dsa {
struct StencilTapSpec {
  int64_t k = 0;
  int64_t dh = 0, dw = 0;
  int64_t ohLo = 0, ohHi = 0, owLo = 0, owHi = 0;
};
struct PlaneStencilPlan {
  int64_t H = 0, W = 0, padH = 1;
  mlir::Value xView, outView, biasVal, weightVal;
  mlir::memref::LoadOp input;
  mlir::memref::StoreOp output;
  mlir::OpOperand *weight = nullptr, *bias = nullptr;
  llvm::SmallVector<mlir::Value, 4> xOuterCoords, outOuterCoords;
  mlir::scf::ForOp loop;
  llvm::SmallVector<mlir::Operation *> weightSlice;
  llvm::SmallVector<std::pair<mlir::Value, int64_t>> parameters;
  llvm::SmallVector<StencilTapSpec, 16> taps;
};

mlir::LogicalResult scheduleOwners(mlir::func::FuncOp,
                                   const compilerinfra::TargetProfile &,
                                   bool install);
mlir::FailureOr<PlaneStencilPlan> readStencil(mlir::Operation &space);
} // namespace intentdsl::dsa
