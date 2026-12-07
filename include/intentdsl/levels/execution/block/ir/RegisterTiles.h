#pragma once
#include "mlir/IR/Builders.h"

namespace intentdsl::block::fragment {
mlir::Value axis(mlir::OpBuilder &, mlir::Location, mlir::Type);
mlir::Value broadcast(mlir::OpBuilder &, mlir::Location, mlir::Type,
                      mlir::Value, int64_t);
mlir::Value address(mlir::OpBuilder &, mlir::Location, mlir::Type, mlir::Value,
                    mlir::ValueRange, llvm::ArrayRef<int64_t>,
                    mlir::DenseI64ArrayAttr);
mlir::Value read(mlir::OpBuilder &, mlir::Location, mlir::Type, mlir::Value,
                 mlir::Value, mlir::Value);
void write(mlir::OpBuilder &, mlir::Location, mlir::Value, mlir::Value,
           mlir::Value, mlir::Value);
mlir::Value dot(mlir::OpBuilder &, mlir::Location, mlir::Type, mlir::Value,
                mlir::Value, mlir::Value, bool);
mlir::Value reduce(mlir::OpBuilder &, mlir::Location, mlir::Type, mlir::Value,
                   llvm::StringRef, int64_t);
} // namespace intentdsl::block::fragment
