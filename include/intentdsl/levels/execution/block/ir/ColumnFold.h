#pragma once
#include "intentdsl/levels/algorithm/kir/ir/ColumnFold.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
namespace intentdsl::block {
using kir::columnFold;
using kir::ColumnFold;
inline bool fitsColumnFold(const ColumnFold &p, const OwnerMachine &m,
                           int64_t w, int64_t h) {
  if (w <= 0 || h <= 0 || !llvm::isPowerOf2_64(w) || !llvm::isPowerOf2_64(h) ||
      w > 128 || h > 512 || p.columns % w || p.rows % h || p.rows / h < 2 ||
      p.rows / h > 65535 || p.columns / w > INT32_MAX ||
      !llvm::isPowerOf2_64(p.rows / h))
    return false;
  return w * std::max(h, p.rows / h) <= m.residentRegisters / 2;
}
void expandColumnFold(mlir::func::FuncOp, mlir::Operation &,
                      llvm::StringRef unit);
} // namespace intentdsl::block
