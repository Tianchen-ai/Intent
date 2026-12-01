#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/Support/JSON.h"
#include <optional>

namespace intentdsl::kir {
void describeSiblingMember(mlir::func::FuncOp fn, const compilerinfra::TargetProfile &target);
std::optional<llvm::json::Object>
describeRowColumnFold(mlir::Operation &space, mlir::func::FuncOp fn,
                    const compilerinfra::TargetProfile &profile);
} // namespace intentdsl::kir
