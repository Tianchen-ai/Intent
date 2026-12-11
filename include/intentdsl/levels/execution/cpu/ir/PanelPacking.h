#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"

namespace intentdsl::cpu {
void materializeWindowPreparations(mlir::func::FuncOp, bool standaloneTeam);
void materializeRoutedScatter(mlir::func::FuncOp);
void bindRoutedScatter(mlir::OpBuilder &, mlir::Operation *task,
                       mlir::ValueRange arguments);
bool hasPanelLoop(llvm::StringRef kind);
void buildPanelLoop(mlir::Operation *prep, int64_t m, int64_t n, int64_t k,
                    int64_t panelColumns, int64_t columnPanels);

mlir::LogicalResult inlinePanelLoop(mlir::OpBuilder &, mlir::Operation &prep,
                                    mlir::ValueRange sources, mlir::Value dest,
                                    mlir::ValueRange indices, unsigned region = 0);
} // namespace intentdsl::cpu
