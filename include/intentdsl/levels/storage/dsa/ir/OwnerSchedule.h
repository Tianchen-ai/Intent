#pragma once
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/storage/dsa/Enums.h.inc"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace intentdsl::dsa {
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
                       bool accumulate, bool guarded, bool preserveSubnormals = false);
void emitLocalApply(mlir::OpBuilder &, mlir::Operation &scalar,
                    mlir::Value output, mlir::Value lanes, bool full,
                    mlir::ValueRange inputs, llvm::ArrayRef<int64_t> indexed = {},
                    mlir::Value scratch = {}, mlir::Value live = {},
                    llvm::ArrayRef<int64_t> inputDivisors = {});
mlir::LogicalResult materializeOwnerPanelSchedule(
    mlir::func::FuncOp, const compilerinfra::TargetProfile &, mlir::RewriterBase &);
mlir::LogicalResult verifyOwnerSchedule(mlir::func::FuncOp,
                                        const compilerinfra::TargetProfile &);
bool hasOwnerSchedule(mlir::func::FuncOp);
} // namespace intentdsl::dsa
