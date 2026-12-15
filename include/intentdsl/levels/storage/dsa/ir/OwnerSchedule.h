#pragma once
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/storage/dsa/Enums.h.inc"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#define GET_ATTRDEF_CLASSES
#include "intentdsl/levels/storage/dsa/Attrs.h.inc"

namespace intentdsl::dsa {
mlir::MemRefType panelPlacement(mlir::Value);
mlir::DictionaryAttr panelBoundsCost(mlir::func::FuncOp,
                                     const compilerinfra::TargetProfile &,
                                     int64_t owners, int64_t packet);
void emitPanelReduction(mlir::OpBuilder &, mlir::Operation &combiner,
                        mlir::Value output, mlir::Value scratch, mlir::Value input,
                        mlir::Value rows, mlir::Value pitch, mlir::Value live,
                        mlir::Value initial = {}, unsigned carryOperand = 0);
void emitPanelMemberFold(mlir::OpBuilder &, mlir::Location, mlir::Value output,
                         mlir::Value rows, mlir::Value pitch, mlir::Value columns,
                         mlir::Value depth, bool readInitial,
                         llvm::function_ref<mlir::Value(mlir::Value, mlir::Value,
                                                       mlir::Value, mlir::Value)> term);
void emitPanelContract(mlir::OpBuilder &, mlir::Operation &product, mlir::Value output,
                       mlir::Value lhs, mlir::Value rhs, mlir::Value filter,
                       int64_t rows, int64_t columns, int64_t depth,
                       bool accumulate, bool guarded, bool preserveSubnormals = false);
void emitLocalYield(mlir::OpBuilder &, mlir::Location, mlir::Value);
void emitLocalMap(mlir::OpBuilder &, mlir::Operation &scalar,
                    mlir::Value output, mlir::Value lanes, bool full,
                    mlir::ValueRange inputs, llvm::ArrayRef<int64_t> indexed = {},
                    mlir::Value scratch = {}, mlir::Value live = {},
                    llvm::ArrayRef<int64_t> inputDivisors = {});
void emitLocalExpression(mlir::OpBuilder &, llvm::ArrayRef<mlir::Operation *>,
                        mlir::ValueRange captures, mlir::ValueRange inputs,
                        mlir::Value output, mlir::Value lanes,
                        llvm::ArrayRef<int64_t> indexed, bool full,
                        mlir::Value live = {});
mlir::LogicalResult materializeOwnerPanelSchedule(
    mlir::func::FuncOp, const compilerinfra::TargetProfile &, mlir::RewriterBase &);
mlir::LogicalResult materializePointwiseOwnerSchedule(
    mlir::func::FuncOp, const compilerinfra::TargetProfile &, mlir::RewriterBase &);
mlir::LogicalResult materializeScalarOwnerSchedule(
    mlir::func::FuncOp, const compilerinfra::TargetProfile &, mlir::RewriterBase &);
mlir::LogicalResult materializeColumnOwnerSchedule(
    mlir::func::FuncOp, const compilerinfra::TargetProfile &, mlir::RewriterBase &);
mlir::LogicalResult materializeProductOwnerSchedule(
    mlir::func::FuncOp, const compilerinfra::TargetProfile &, mlir::RewriterBase &);
mlir::LogicalResult materializeFragmentOwnerSchedule(
    mlir::func::FuncOp, const compilerinfra::TargetProfile &, mlir::RewriterBase &);
mlir::LogicalResult stripMineOwnerLoops(mlir::Operation &space);
mlir::LogicalResult promotePanelAccesses(mlir::Operation &space,
                                         mlir::Value storage);
void copyPanel(mlir::OpBuilder &, mlir::Location, mlir::Value destination,
               mlir::Value source, mlir::Value rows, int64_t columns,
               int64_t destinationPitch, int64_t sourcePitch);
void transposePanel(mlir::OpBuilder &, mlir::Location, mlir::Value destination,
                    mlir::Value source, int64_t rows, int64_t columns);
mlir::LogicalResult lowerPanelCopies(mlir::Operation &schedule);
mlir::LogicalResult verifyOwnerSchedule(mlir::func::FuncOp,
                                        const compilerinfra::TargetProfile &);
bool hasOwnerSchedule(mlir::func::FuncOp);
} // namespace intentdsl::dsa
