#pragma once
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace CI_UNIT_NAMESPACE {
bool supportsNativeSimdPanel(const compilerinfra::TargetProfile &, int64_t rows,
                             int64_t columns, int64_t depth);
int64_t packedScoreDepth(const compilerinfra::TargetProfile &, int64_t rows,
                         int64_t columns, int64_t depth, int64_t registerDepth);
mlir::LogicalResult bindWeftMemberStores(mlir::Operation &task, bool rvv,
                                         bool assign);
void registerOwnerTaskPatterns(compilerinfra::Unit &, compilerinfra::DialectGate &);
mlir::LogicalResult convertWeftControlTypes(mlir::Operation &);
mlir::LogicalResult fuseWeftPackedContractions(
    mlir::Operation &, const compilerinfra::TargetProfile &);
mlir::LogicalResult realizeOrderedContractions(
    mlir::Operation &, const compilerinfra::TargetProfile &);
void scanInvocationValues(mlir::Operation &owners, mlir::Operation &call,
                          mlir::Value source, mlir::FloatType element,
                          int64_t elements);
void lowerInvocationPanels(
    mlir::func::FuncOp fn, mlir::Operation &program, mlir::Operation &kernel,
    mlir::Operation &team, mlir::DenseI64ArrayAttr slots,
    const llvm::DenseMap<mlir::Value, llvm::SmallVector<int64_t>> &axes);
bool hasWeftOwnerProgram(mlir::ModuleOp m);
llvm::Error describeWeftOrderedPackage(mlir::func::FuncOp fn,
                                       mlir::Operation &prog,
                                       llvm::raw_ostream &os);
mlir::LogicalResult verifyWeftOrdered(mlir::ModuleOp m,
                                      const compilerinfra::TargetProfile &p,
                                      bool callable);
} // namespace CI_UNIT_NAMESPACE
