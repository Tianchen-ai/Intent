#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"

namespace intentdsl::block {
struct OwnerMachine {
  int parallelMembers;
  int residentElements;
  int64_t panelBytes = 0;
  int64_t contributionLimit = 0;
  int64_t exchangeWidth = 0;
  int64_t residentRegisters = 0;
  int64_t operandGroupRows = 0;
  int maxWarpgroups = 1;
  int maxGroupReads = 16;
  bool nativeTileGather = false;
  int64_t warpSize = 32;
  int64_t scatterPanelWidth = 0;
  int64_t histogramPanelWidth = 0;
  int64_t minHistogramPanelWidth = 0;
  int64_t sortPanelWidth = 0;
  int64_t minimumMatrixRows = 0;
  bool mappedPanelProducts = false;
  bool scalarizeMaskedCAS = false;
  bool atomicOwnerFolds = false;
  bool blockAtomicMemoryBins = false;
  bool nativeTileHistogram = false;
  // Same-view reads and writes within one owner are ordered across strips.
  bool orderedTileMemory = false;
  unsigned groupedPanelReads = 0;
  bool nativeUniformColumnExtract = false;
  // Preserve the previous owner unroll limits as target code-size budgets.
  unsigned fullUnrollTrips = 16;
  unsigned fullUnrollBodyOps = 48;
};
bool canForwardOwners(mlir::Operation *, const compilerinfra::TargetProfile &,
                      double *accessReduction = nullptr);
mlir::LogicalResult forwardOwners(mlir::func::FuncOp);
bool canGroupReads(mlir::Operation *, const compilerinfra::TargetProfile &,
                   unsigned);
mlir::LogicalResult groupReads(mlir::func::FuncOp, unsigned,
                               const CallFacts &);
int64_t ownerCount(mlir::Operation *, const CallFacts &);
mlir::LogicalResult verifyOwnerMap(mlir::func::FuncOp,
                                   const compilerinfra::TargetProfile &,
                                   llvm::StringRef, llvm::StringRef);
llvm::Error emitOwnerArtifact(mlir::func::FuncOp, llvm::StringRef,
                              llvm::ArrayRef<llvm::json::Object>, unsigned,
                              llvm::raw_pwrite_stream &);
llvm::Error emitOwnerArtifact(mlir::func::FuncOp, llvm::StringRef,
                              llvm::json::Object, unsigned,
                              llvm::raw_pwrite_stream &);
} // namespace intentdsl::block
