#pragma once
#include "mlir/IR/Builders.h"
namespace intentdsl::kir {
// Expand a binary32 operation absent from the target's scalar library.
mlir::Value expandBinary32(mlir::Operation *map, llvm::StringRef opcode);
} // namespace intentdsl::kir
