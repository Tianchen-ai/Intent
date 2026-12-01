#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassManager.h"
#include "compilerinfra/Terminal.h"

namespace intentdsl::kir {
// Derive a rectangular owner domain from the publication of pure tensor values.
mlir::LogicalResult formElementwiseOwners(mlir::func::FuncOp fn,
                                          llvm::StringRef dialect);
enum class MathTarget { Triton, CuTile, Weft, Mojo, BangC };
void legalizeElementwise(mlir::OpPassManager &, MathTarget);
void registerElementwisePrinter(compilerinfra::TerminalPrinter &, MathTarget);
llvm::StringRef weftMathKind(llvm::StringRef standardOp);
} // namespace intentdsl::kir
