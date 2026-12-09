#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <string>

namespace compilerinfra {
struct TerminalPrinter;
}
namespace intentdsl::block {
void stepDescriptorLoops(mlir::func::FuncOp, llvm::StringRef readOp);
void stampCarryIds(mlir::func::FuncOp, llvm::StringRef dialect);
mlir::LogicalResult verifyCarryIds(mlir::func::FuncOp, llvm::StringRef dialect);
void registerPythonTileControl(compilerinfra::TerminalPrinter &,
                               std::string carryAttr);
} // namespace intentdsl::block
