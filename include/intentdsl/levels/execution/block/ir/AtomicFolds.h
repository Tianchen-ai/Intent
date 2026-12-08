#pragma once

#include "intentdsl/levels/execution/block/ir/Owners.h"

namespace intentdsl::block {
inline int64_t atomicFoldExtent(mlir::Operation *space) {
  auto extent = space->getAttrOfType<mlir::IntegerAttr>("block.atomic_fold_extent");
  return extent ? extent.getInt() : 0;
}

inline bool canSplitAtomicFold(mlir::Operation *space, int64_t split) {
  int64_t extent = atomicFoldExtent(space);
  return extent > 0 && split >= 2 && llvm::isPowerOf2_64(split) &&
         llvm::divideCeil(extent, split) >= 4;
}
} // namespace intentdsl::block
