#pragma once
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
namespace intentdsl::block {
struct ColumnFold {
  int64_t rows, columns, matrixBytes = 0, rowBytes = 0, columnBytes = 0;
  int64_t matrixReads = 0, narrowestMatrixElement = INT64_MAX;
};
std::optional<ColumnFold> columnFold(mlir::Operation &, const CallFacts &);
bool fitsColumnFold(const ColumnFold &, const OwnerMachine &, int64_t width,
                    int64_t height);
void expandColumnFold(mlir::func::FuncOp, mlir::Operation &,
                      llvm::StringRef unit);
} // namespace intentdsl::block
