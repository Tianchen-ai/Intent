#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"

namespace intentdsl::cpu {
void materializeHostPreparations(mlir::func::FuncOp, bool standaloneTeam);
bool hasPanelLoop(llvm::StringRef kind);

mlir::LogicalResult inlinePanelLoop(mlir::OpBuilder &, mlir::Operation &prep,
                                    mlir::ValueRange sources, mlir::Value dest,
                                    mlir::ValueRange indices, unsigned region = 0);
} // namespace intentdsl::cpu
