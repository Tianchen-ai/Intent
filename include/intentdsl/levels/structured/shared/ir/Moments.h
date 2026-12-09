#pragma once

#include "mlir/IR/Builders.h"

#include <array>

namespace intentdsl::shared {
// A summary is (count, mean, M2). Shaped values use one summary per lane.
using Moments = std::array<mlir::Value, 3>;
Moments mergeMoments(
    mlir::OpBuilder &b, mlir::Location loc, Moments left, Moments right,
    llvm::function_ref<mlir::Value(mlir::Value, mlir::Type)> like,
    llvm::function_ref<mlir::Value(mlir::Value, mlir::Value, mlir::Value)> select);
} // namespace intentdsl::shared
