#pragma once
#include "intentdsl/levels/algorithm/kir/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"

namespace intentdsl::cpu {
inline bool fitsColumnFold(const kir::ColumnFold &fold, int64_t parts,
                           const RowMachine &machine) {
  // The owner task carries one full SIMD row in private storage. The
  // contiguous slice lowering accepts power-of-two vector widths.
  return machine.packedOwners && parts >= 2 && parts <= machine.workers &&
         parts <= std::min(fold.columns, fold.rows) &&
         llvm::isPowerOf2_64(fold.columns) &&
         fold.columns <= machine.l1CacheBytes / int64_t(sizeof(float));
}
std::optional<kir::ColumnFold> privateColumnFold(mlir::Operation &space,
                                                 const CallFacts &);
void lowerColumnPartition(mlir::func::FuncOp);
mlir::LogicalResult verifyColumnReduction(mlir::func::FuncOp,
                                          llvm::StringRef ompLoop);
} // namespace intentdsl::cpu
