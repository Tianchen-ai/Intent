#pragma once

#include "intentdsl/levels/execution/block/ir/TileBuilder.h"

namespace intentdsl::block {
struct MatrixTarget;
void registerMatrixTransferPatterns(compilerinfra::Unit &);
mlir::Value placeScaledProduct(Tiles &, MatrixAccess &, const MatrixTarget &);
bool matrixDescriptorLayout(mlir::Value, mlir::func::FuncOp,
                            llvm::SmallVectorImpl<int64_t> &shape,
                            llvm::SmallVectorImpl<int64_t> &strides);
bool matrixDescriptorCompatible(llvm::ArrayRef<int64_t> shape,
                                llvm::ArrayRef<int64_t> strides,
                                llvm::ArrayRef<int64_t> tile, int64_t bytes);
mlir::Value readMatrixDescriptor(Tiles &, mlir::Value, mlir::ValueRange,
                                 llvm::ArrayRef<int64_t> shape,
                                 llvm::ArrayRef<int64_t> strides,
                                 llvm::ArrayRef<int64_t> tile);
mlir::Value readMatrixRectangle(Tiles &, mlir::Value, mlir::ValueRange,
                                llvm::ArrayRef<int64_t> tile, bool allowTma);
mlir::Value reshapeMatrixTile(Tiles &, mlir::Value, llvm::ArrayRef<int64_t>);
mlir::Value expandMatrixTile(Tiles &, mlir::Value, llvm::ArrayRef<int64_t>,
                             int64_t axis);

mlir::Value readMatrixPanel(Tiles &, MatrixAccess &, const MatrixTarget &,
                            bool left, mlir::Value group, mlir::Value panel);
bool writeMatrixTile(Tiles &, MatrixAccess &, const MatrixTarget &,
                     mlir::Value view, mlir::Value tile,
                     llvm::ArrayRef<mlir::Value> batch);
} // namespace intentdsl::block
