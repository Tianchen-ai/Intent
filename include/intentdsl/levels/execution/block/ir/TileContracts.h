#pragma once
#include "compilerinfra/Contract.h"
#include "mlir/IR/BuiltinTypes.h"
namespace intentdsl::block {
struct MatrixOperands {
  int64_t minDotExtent;
  bool transposedRightScale, mixedMX;
  mlir::LogicalResult verify(mlir::Operation *) const;
};
compilerinfra::TypedContract matrixTileContract(bool scaled);
bool validMomentTuple(mlir::Type, llvm::ArrayRef<int64_t> expectedRow = {});
bool validReducedShape(mlir::RankedTensorType, int64_t axis, mlir::Type result);
bool validCollectiveElement(mlir::Type);
} // namespace intentdsl::block
