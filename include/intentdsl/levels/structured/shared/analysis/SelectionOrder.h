#pragma once

#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::shared {
struct SelectionOrder {
  unsigned k;
  mlir::Value candidate;
  llvm::SmallVector<mlir::Operation *> producers;
  bool descending;
  bool replayUnordered;
};

std::optional<SelectionOrder> analyzeSelectionOrder(mlir::scf::ForOp loop);
} // namespace intentdsl::shared
