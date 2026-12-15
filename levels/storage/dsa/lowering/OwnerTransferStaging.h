#pragma once

#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace intentdsl::dsa {

mlir::LogicalResult optimizeScheduledOwnerTransfers(
    mlir::func::FuncOp fn, mlir::Operation *scheduleOp, mlir::Value vectorPool,
    const LocalSupply &caps);

} // namespace intentdsl::dsa
