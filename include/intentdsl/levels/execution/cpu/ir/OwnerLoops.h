#pragma once
#include "compilerinfra/Assembly.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/PassManager.h"
#include <optional>

namespace intentdsl::cpu {

struct OwnerPrefix {
  mlir::Value cmpResult, boundVal;
  bool inclusive, canClamp;
};
std::optional<OwnerPrefix> readOwnerPrefix(mlir::scf::ForOp);
void scheduleOwnerPrefixes(mlir::func::FuncOp, mlir::Operation &space);
bool planWideOwnerTile(mlir::func::FuncOp, mlir::Operation &space,
                       int64_t batch);
void addOwnerLoopSchedule(mlir::OpPassManager &,
                          const compilerinfra::TargetProfile &);
void addOwnerGroupSchedule(mlir::OpPassManager &, int64_t vectorBits);
void addOwnerGroupProjection(mlir::OpPassManager &,
                             const compilerinfra::TargetProfile &);

} // namespace intentdsl::cpu
