#pragma once
#include "compilerinfra/Assembly.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
namespace intentdsl::cpu {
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

struct RowConfig {
  int64_t grain, columns;
};
struct RowMachine {
  // Expose supported scalar instructions before analyzing loop vectorization.
  void (*legalizeScalars)(mlir::OpPassManager &) = nullptr;
  int64_t vectorBits, workers;
  unsigned packedOwners = 0;
  unsigned repeatedScoreOwners = 0;
  unsigned orderedMatrixOwners = 0;
  bool dynamicPrefixContraction = false;
  bool separateValueProjection = false;
  // Static cyclic worksharing can repeatedly assign the longest rows of a
  // triangular fold to the same worker on each independent plane.
  bool staticCyclicFoldTasks = false;
  bool powerOfTwoFoldAccumulator = false;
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
  llvm::SmallVector<RowConfig> rows;
  llvm::SmallVector<int64_t, 2> unrollFactors = {1};
  llvm::SmallVector<int64_t, 2> segmentWidths = {8};
  std::string estimate;
  bool structuredRows = false;
  // Flat owner-vector primitives advertised by the target.
  unsigned ownerVectorLanes = 0, narrowOwnerVectorLanes = 0;
  bool rankOneOwnerSlices = false, unsignedOwnerCompare = false;
  bool unorderedOwnerNE = false, ieeeOwnerExtrema = false;
  bool columnWorksharing = false;
  bool sharedOwnerSlices = false;
  bool clampOwnerPrefixes = false;
  unsigned windowUnrollBudget = 0;
  bool panelRowSweeps = false; // Runtime panels with bounded private scratch.
  bool maskedContiguousLoads = false;
  bool boundWidening = false;
  bool integerNarrowCarry = false;
  int64_t wideningPanel =
      0; // Fixed-width panels supported for mixed-width live values.
  mlir::ArrayAttr wideningConfigurations(mlir::MLIRContext *ctx) const;
  mlir::ArrayAttr memberConfigurations(mlir::MLIRContext *ctx,
                                       bool widenOnly = false) const;
  mlir::ArrayAttr configurations(mlir::MLIRContext *, bool whole) const;
  bool accepts(mlir::ArrayAttr) const;
  bool acceptsUnroll(int64_t factor) const {
    return llvm::is_contained(unrollFactors, factor);
  }
  bool acceptsSegmentWidth(int64_t width) const {
    return llvm::is_contained(segmentWidths, width);
  }
};
mlir::LogicalResult verifyTask(mlir::ModuleOp,
                               const compilerinfra::TargetProfile &,
                               llvm::StringRef storage,
                               llvm::StringRef taskOp = "cpu.task",
                               bool logicalBody = true);
llvm::Error realizeLocalValues(mlir::Operation *, mlir::Attribute,
                               const compilerinfra::TargetProfile &,
                               mlir::RewriterBase &,
                               llvm::StringRef realization = "private-values");
} // namespace intentdsl::cpu
