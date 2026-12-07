#pragma once

#include "compilerinfra/Assembly.h"
#include "compilerinfra/Proofs.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace CI_UNIT_NAMESPACE {
void rowContracts(compilerinfra::Unit &);
void addressOptimization(compilerinfra::Unit &);
void localApplyPatterns(compilerinfra::Unit &, compilerinfra::DialectGate &);
void panelContractPatterns(compilerinfra::Unit &, compilerinfra::DialectGate &);
void panelReducePatterns(compilerinfra::Unit &, compilerinfra::DialectGate &);
void bindPatternRuntimeSource(mlir::RewriterBase &, mlir::Operation &,
                              const compilerinfra::TargetProfile &, llvm::StringRef);
void emitPanelReduction(mlir::OpBuilder &, mlir::Operation &combiner,
                        mlir::Value output, mlir::Value scratch, mlir::Value input,
                        mlir::Value rows, mlir::Value pitch, mlir::Value live,
                        mlir::Value initial = {}, unsigned carryOperand = 0);
void emitPanelMemberFold(mlir::OpBuilder &, mlir::Location, mlir::Value output,
                         mlir::Value rows, mlir::Value pitch, mlir::Value columns,
                         mlir::Value depth, bool readInitial,
                         llvm::function_ref<mlir::Value(mlir::Value, mlir::Value,
                                                       mlir::Value, mlir::Value)> term);
void emitPanelContract(mlir::OpBuilder &, mlir::Location, mlir::Value output,
                       mlir::Value lhs, mlir::Value rhs, mlir::Value filter,
                       int64_t rows, int64_t columns, int64_t depth,
                       bool accumulate, bool guarded);
void emitLocalApply(mlir::OpBuilder &, mlir::Operation &scalar,
                    mlir::Value output, mlir::Value lanes, bool full,
                    mlir::ValueRange inputs, llvm::ArrayRef<int64_t> indexed = {},
                    mlir::Value scratch = {}, mlir::Value live = {},
                    llvm::ArrayRef<int64_t> inputDivisors = {});
mlir::Value emitSignedFloorDiv(mlir::OpBuilder &, mlir::Location,
                               mlir::Value lhs, mlir::Value rhs);
void legalizeAddressing(mlir::OpPassManager &);
bool canNarrowAddress(mlir::Operation &, mlir::func::FuncOp,
                      const compilerinfra::IntegerRangeContext *ranges = nullptr);
void stampScfCarryIds(mlir::ModuleOp);
int64_t nextScfCarryId(mlir::Operation &);
void stampScfCarryId(mlir::Operation &, int64_t);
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
