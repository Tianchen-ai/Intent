#pragma once

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"

namespace intentdsl::dsa {
struct OwnerBatch;
struct StreamBuffers {
  mlir::Value pool, rawCache, f32Cache, philoxCache;
  int64_t scratchOffset, scalarOffset;
  const llvm::DenseMap<mlir::Value, mlir::Value> &batchRows;
};

mlir::LogicalResult materializeStreamStrip(mlir::scf::ForOp loop,
                                           const StreamBuffers &buffers,
                                           mlir::RewriterBase &rewriter);
void emitStreamBatches(
    mlir::OpBuilder &, mlir::Location, const OwnerBatch &,
    mlir::Value participant, mlir::Value end, mlir::Value stride,
    const llvm::DenseMap<mlir::Value, mlir::Value> &storage,
    llvm::function_ref<void(mlir::OpBuilder &, mlir::Value,
                            const llvm::DenseMap<mlir::Value, mlir::Value> &)>);
} // namespace intentdsl::dsa
