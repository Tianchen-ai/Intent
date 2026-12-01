#pragma once
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/algorithm/kir/ir/FoldProducts.h"

namespace intentdsl::cpu {
// Seed each remaining row loop by operand position. Two carries can have
// distinct partial sums even when the source shares their zero initializer.
struct FoldRemainder {
  mlir::Value lower, upper;
  llvm::SmallVector<mlir::Value> initial;
};

bool fitsProductPanel(const kir::FoldProducts &p, int64_t rows, int64_t keys,
                      int64_t extent, const RowMachine &m);
} // namespace intentdsl::cpu
