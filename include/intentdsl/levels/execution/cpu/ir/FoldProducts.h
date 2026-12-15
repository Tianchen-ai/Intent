#pragma once
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/algorithm/kir/ir/FoldProducts.h"

namespace intentdsl::cpu {
struct CpuFoldProducts : kir::FoldProducts {
  bool maskedTiles = false;
  llvm::SmallVector<mlir::Operation *, 6> finiteReads;
  llvm::SmallVector<mlir::Value, 2> finiteScalars;
};

std::optional<CpuFoldProducts> foldProducts(mlir::Operation &space,
                                            mlir::func::FuncOp fn,
                                            const CallFacts &facts);

bool fitsProductPanel(const kir::FoldProducts &p, int64_t rows, int64_t keys,
                      int64_t extent, const RowMachine &m);
} // namespace intentdsl::cpu
