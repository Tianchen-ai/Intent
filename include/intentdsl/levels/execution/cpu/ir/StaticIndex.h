#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <optional>

namespace intentdsl::cpu {

int64_t dimOfCpuView(mlir::func::FuncOp fn, mlir::Value view,
                     llvm::StringRef attrName, int64_t dimIdx);
std::optional<int64_t> staticCpuIndexVal(mlir::func::FuncOp fn, mlir::Value v,
                                         unsigned depth = 8);
std::optional<int64_t> maxStaticCpuIndexVal(mlir::func::FuncOp fn,
                                            mlir::Value v, unsigned depth = 8);
bool isStaticCpuMultipleOf(mlir::func::FuncOp fn, mlir::Value v, int64_t mod,
                           unsigned depth = 8);

} // namespace intentdsl::cpu
