#pragma once
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
namespace intentdsl::cpu {
struct RowSchedule {
  llvm::SmallVector<llvm::SmallVector<mlir::Operation *, 4>, 4> stages;
  llvm::SmallVector<mlir::Value, 4> cached;
  struct Publication {
    llvm::SmallVector<mlir::Operation *, 4> writes;
    size_t afterSweep = 0;
    bool owners = false;
  };
  llvm::SmallVector<Publication> publications;
  llvm::SmallVector<mlir::Operation *> writes, ownerWrites;
  int64_t columns = -1, cacheColumns = 0;
};
bool isRowReduction(mlir::Operation *op);
mlir::FailureOr<RowSchedule> readRowSchedule(mlir::Operation &task);
void scheduleRows(mlir::func::FuncOp fn, const CallFacts &facts,
                  const RowMachine &machine);
} // namespace intentdsl::cpu
