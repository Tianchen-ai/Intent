#pragma once
#include "compilerinfra/Assembly.h"
#include "compilerinfra/Proofs.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {

bool canNarrowLinearAddress(mlir::Operation &op,
                            const compilerinfra::IntegerRangeContext *ranges = nullptr);
void narrowMaterializedAddresses(mlir::ModuleOp module);
void addNarrowAddressPass(mlir::OpPassManager &pm);

} // namespace intentdsl::cpu
