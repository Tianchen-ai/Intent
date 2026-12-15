#pragma once
#include "compilerinfra/Assembly.h"
#include "llvm/ADT/DenseSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/PassManager.h"
#include <optional>

namespace intentdsl {
struct CallFacts;
namespace cpu {
struct RowMachine;

struct OwnerPrefix {
  mlir::Value cmpResult, boundVal;
  bool inclusive, canClamp;
};
std::optional<OwnerPrefix> readOwnerPrefix(mlir::scf::ForOp);
void scheduleOwnerPrefixes(mlir::func::FuncOp, mlir::Operation &space);
bool planWideOwnerTile(mlir::func::FuncOp, mlir::Operation &space,
                       int64_t batch);
void fuseReadOnlyIntegerPointLoops(mlir::Operation &space,
                                   const RowMachine &caps);
void unrollPeriodicStripLoops(mlir::func::FuncOp fn, mlir::Operation &space);
llvm::DenseSet<mlir::Value> immutableOwnerViews(mlir::func::FuncOp,
    mlir::Operation &task, mlir::Operation &space, const CallFacts &);
void addOwnerLoopSchedule(mlir::OpPassManager &,
                          const compilerinfra::TargetProfile &);
void addOwnerGroupSchedule(mlir::OpPassManager &, int64_t vectorBits);
void addOwnerGroupProjection(mlir::OpPassManager &,
                             const compilerinfra::TargetProfile &);

} // namespace cpu
} // namespace intentdsl
