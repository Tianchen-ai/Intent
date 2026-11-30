#pragma once
#include "compilerinfra/Assembly.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/Support/JSON.h"
#include <optional>

namespace CI_UNIT_NAMESPACE {
std::optional<llvm::json::Object>
describeSiblingFold(mlir::Operation &space, mlir::func::FuncOp fn,
                    const compilerinfra::TargetProfile &profile);
} // namespace CI_UNIT_NAMESPACE
