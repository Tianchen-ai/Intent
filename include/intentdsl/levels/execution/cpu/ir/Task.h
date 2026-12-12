#pragma once
#include "compilerinfra/Assembly.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
namespace intentdsl::cpu {
// Owner exits execute their launch and implicit barrier in a synchronous host
// program. A join on the completed launch has no remaining work to schedule.
struct JoinSynchronousTask : mlir::RewritePattern {
  explicit JoinSynchronousTask(mlir::MLIRContext *context)
      : RewritePattern("cpu.join", 1, context) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op, mlir::PatternRewriter &rw) const override {
    auto *completion = op->getOperand(0).getDefiningOp();
    if (!completion || !completion->hasAttr("cpu.synchronous_completion"))
      return rw.notifyMatchFailure(op, "task's synchronous launch is not materialized");
    rw.eraseOp(op);
    return mlir::success();
  }
};

inline bool isTaskPrivateBuffer(mlir::Value value) {
  auto *def = value.getDefiningOp();
  return def && def->hasAttr("cpu.task_private");
}

inline mlir::Operation *taskSetupEnd(mlir::Block &body) {
  mlir::Operation *end = &body.front();
  for (auto &op : body)
    if (op.hasAttr("cpu.task_setup"))
      end = op.getNextNode();
  return end;
}

inline mlir::Operation *taskInterval(mlir::Block &body) {
  auto &first = body.front();
  return first.getName().getStringRef() == "cpu.task_interval" ? &first
                                                            : nullptr;
}

struct RowMachine {
  // Expose supported scalar instructions before analyzing loop vectorization.
  void (*legalizeScalars)(mlir::OpPassManager &) = nullptr;
  int64_t vectorBits, workers;
  unsigned packedOwners = 0;
  unsigned repeatedScoreOwners = 0;
  unsigned orderedMatrixOwners = 0;
  bool separateValueProjection = false;
  // Static cyclic worksharing can repeatedly assign the longest rows of a
  // triangular fold to the same worker on each independent plane.
  bool powerOfTwoFoldAccumulator = false;
  bool staticCyclicFoldTasks = false;
  unsigned orderedValueMinColumns = 1, orderedValueColumnMultiple = 1;
  // Width of a downstream score contraction. Zero covers the complete key
  // panel.
  unsigned orderedDotTokens = 0;
  // Score and value panels accept partial member vectors and odd dot pairs.
  bool handlesPanelTails = false;
  int64_t ownerStackBytes = 0, ownerRegisters = 0;
  int64_t l1CacheBytes = 0, l2CacheBytes = 0;
  unsigned maxVectorElements = 0;
  static constexpr unsigned streamedDotTokens = 16;
  // Flat owner-vector primitives advertised by the target.
  unsigned ownerVectorLanes = 0, narrowOwnerVectorLanes = 0;
  int64_t ownerStreamGrainLimit = 0;
  bool rankOneOwnerSlices = false, unsignedOwnerCompare = false;
  bool unorderedOwnerNE = false, ieeeOwnerExtrema = false;
  bool sharedOwnerSlices = false;
  bool clampOwnerPrefixes = false;
  unsigned windowUnrollBudget = 0;
  bool panelRowSweeps = false; // Runtime panels with bounded private scratch.
  bool materializeMatrixScores = false;
  bool vectorPrivateTransfers = false;
  bool maskedContiguousLoads = false;
  bool scalarizesMaskedReads = false;
  int64_t sharedFoldRowBytes = 0;
  bool boundWidening = false;
  bool integerNarrowCarry = false;
  int64_t wideningPanel =
      0; // Fixed-width panels supported for mixed-width live values.
};
mlir::LogicalResult verifyTask(mlir::ModuleOp,
                               const compilerinfra::TargetProfile &,
                               llvm::StringRef storage);
llvm::Error realizeLocalValues(mlir::Operation *, mlir::Attribute,
                               const compilerinfra::TargetProfile &,
                               mlir::RewriterBase &,
                               llvm::StringRef realization = "private-values");
} // namespace intentdsl::cpu
