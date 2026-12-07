#pragma once

#include "compilerinfra/Assembly.h"
#include "compilerinfra/Proofs.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace CI_UNIT_NAMESPACE {
void rowContracts(compilerinfra::Unit &);
void addressOptimization(compilerinfra::Unit &);
void localApplyPatterns(compilerinfra::Unit &, compilerinfra::DialectGate &);
void emitLocalApply(mlir::OpBuilder &, mlir::Operation &scalar,
                    mlir::Value output, mlir::Value lanes, bool full,
                    mlir::ValueRange inputs, llvm::ArrayRef<int64_t> indexed = {});
mlir::Value emitSignedFloorDiv(mlir::OpBuilder &, mlir::Location,
                               mlir::Value lhs, mlir::Value rhs);
void legalizeAddressing(mlir::OpPassManager &);
bool canNarrowAddress(mlir::Operation &, mlir::func::FuncOp,
                      const compilerinfra::IntegerRangeContext *ranges = nullptr);
void stampScfCarryIds(mlir::ModuleOp);
mlir::LogicalResult verifyScfCarryIds(mlir::ModuleOp);
mlir::LogicalResult lowerRowsToCallable(mlir::ModuleOp,
                                        const compilerinfra::TargetProfile &);
mlir::LogicalResult verifyCallableRows(mlir::ModuleOp,
                                       const compilerinfra::TargetProfile &);
mlir::LogicalResult lowerMatrixToCallable(mlir::ModuleOp,
                                          const compilerinfra::TargetProfile &);
mlir::LogicalResult verifyCallableMatrix(mlir::ModuleOp,
                                         const compilerinfra::TargetProfile &);
mlir::LogicalResult lowerOrderedToCallable(mlir::ModuleOp,
                                           const compilerinfra::TargetProfile &);
mlir::LogicalResult verifyCallableOrdered(mlir::ModuleOp,
                                          const compilerinfra::TargetProfile &);
llvm::Error describeRowArtifact(mlir::func::FuncOp, llvm::raw_pwrite_stream &);
compilerinfra::TerminalPrinter rowPrinter();
} // namespace CI_UNIT_NAMESPACE
