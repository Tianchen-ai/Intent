#pragma once
#include "compilerinfra/Assembly.h"
#include "compilerinfra/Proofs.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {

bool canNarrowLinearAddress(mlir::Operation &op,
                            const compilerinfra::IntegerRangeContext *ranges = nullptr);
mlir::LogicalResult verifyMaterializedAddresses(mlir::Operation *scope,
                                                llvm::StringRef addressOp);
void narrowMaterializedAddresses(mlir::ModuleOp module, bool final = true);
void addNarrowAddressPass(mlir::OpPassManager &pm);

} // namespace intentdsl::cpu
