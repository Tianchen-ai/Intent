#pragma once
#include "compilerinfra/Assembly.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {

bool canNarrowLinearAddress(mlir::Operation &op);
void narrowMaterializedAddresses(mlir::ModuleOp module);
void addNarrowAddressPass(mlir::OpPassManager &pm);

} // namespace intentdsl::cpu
