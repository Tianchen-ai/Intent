#pragma once

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"

namespace intentdsl::shared {
bool isReorderableSum(mlir::Operation *combiner, mlir::scf::ForOp loop);

// The integer kind represents modular arithmetic. Rebuilding a combiner
// with that kind must drop any source nsw/nuw flags.
std::optional<mlir::vector::CombiningKind>
reorderableReduction(mlir::Operation *combiner, mlir::scf::ForOp loop);
} // namespace intentdsl::shared
