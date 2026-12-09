#pragma once

#include "compilerinfra/Assembly.h"
#include "compilerinfra/Proofs.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace CI_UNIT_NAMESPACE {
using intentdsl::dsa::emitLocalApply;
using intentdsl::dsa::emitPanelContract;
using intentdsl::dsa::emitPanelMemberFold;
using intentdsl::dsa::emitPanelReduction;
void rowContracts(compilerinfra::Unit &);
void addressOptimization(compilerinfra::Unit &);
void localApplyPatterns(compilerinfra::Unit &, compilerinfra::DialectGate &);
void panelContractPatterns(compilerinfra::Unit &, compilerinfra::DialectGate &);
void ownerSchedulePatterns(compilerinfra::Unit &, compilerinfra::DialectGate &);
void scalarOwnerPatterns(compilerinfra::Unit &, compilerinfra::DialectGate &);
mlir::FailureOr<mlir::StringAttr>
orderedPackage(mlir::func::FuncOp, int64_t owners, int64_t tile,
               int64_t participants, int64_t ownerBytes);
void panelReducePatterns(compilerinfra::Unit &, compilerinfra::DialectGate &);
void bindPatternRuntimeSource(mlir::RewriterBase &, mlir::Operation &,
                              const compilerinfra::TargetProfile &, llvm::StringRef);
mlir::Value emitSignedFloorDiv(mlir::OpBuilder &, mlir::Location,
                               mlir::Value lhs, mlir::Value rhs);
void legalizeAddressing(mlir::OpPassManager &);
bool canNarrowAddress(mlir::Operation &, mlir::func::FuncOp,
                      const compilerinfra::IntegerRangeContext *ranges = nullptr);
void stampScfCarryIds(mlir::ModuleOp);
int64_t nextScfCarryId(mlir::Operation &);
void stampScfCarryId(mlir::Operation &, int64_t);
mlir::LogicalResult verifyScfCarryIds(mlir::ModuleOp);
mlir::LogicalResult lowerLibraryToCallable(mlir::ModuleOp);
mlir::LogicalResult verifyCallableRows(mlir::ModuleOp,
                                       const compilerinfra::TargetProfile &);
mlir::LogicalResult lowerMatrixToCallable(mlir::ModuleOp,
                                          const compilerinfra::TargetProfile &);
mlir::LogicalResult verifyCallableMatrix(mlir::ModuleOp,
                                         const compilerinfra::TargetProfile &);
mlir::LogicalResult lowerProductTileToCallable(mlir::ModuleOp,
                                               const compilerinfra::TargetProfile &);
mlir::LogicalResult verifyCallableOrdered(mlir::ModuleOp,
                                          const compilerinfra::TargetProfile &);
llvm::Error describeRowArtifact(mlir::func::FuncOp, llvm::raw_pwrite_stream &);
compilerinfra::TerminalPrinter rowPrinter();
} // namespace CI_UNIT_NAMESPACE
