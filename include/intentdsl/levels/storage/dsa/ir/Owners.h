#pragma once
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/DenseMap.h"

namespace intentdsl::dsa {
mlir::LogicalResult bindProductTile(mlir::func::FuncOp fn,
                                    const compilerinfra::TargetProfile &profile,
                                    bool install);
mlir::LogicalResult verifyOwners(mlir::func::FuncOp,
                                 const compilerinfra::TargetProfile &,
                                 bool supplied);

mlir::LogicalResult ownerVectors(mlir::func::FuncOp, bool assign,
                                 int64_t budget);
mlir::LogicalResult scheduleStreams(mlir::func::FuncOp,
                                    const compilerinfra::TargetProfile &,
                                    int64_t privateBytes, bool install);
struct OwnerBatch {
  struct View {
    mlir::Value value;
    int64_t width;
    bool invariant, output;
  };
  llvm::SmallVector<View> views;
  int64_t owners = 0, vectorWork = 0, scalarWork = 0, workspace = 0;
  int64_t batch = 1, depth = 1;
  bool shared = false;
  int64_t stagedBytes() const;
};
std::optional<OwnerBatch>
ownerBatchFacts(mlir::func::FuncOp, const compilerinfra::TargetProfile &);
mlir::LogicalResult bindOwnerBatch(mlir::func::FuncOp,
                                   const compilerinfra::TargetProfile &,
                                   mlir::DictionaryAttr, bool install);
std::optional<OwnerBatch> readOwnerBatch(mlir::Operation &space);
bool ownerValueDependsOn(mlir::Value v, mlir::Value target);

struct PrivateRows {
  llvm::SmallVector<mlir::Value> views;
  llvm::DenseSet<mlir::Value> writes;
  llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Value>> prefixes;
  struct WindowFold {
    mlir::scf::ForOp loop;
    mlir::Value samples, weights;
    int64_t taps;
  };
  std::optional<WindowFold> windowFold;
  mlir::Operation *pointwise = nullptr;
  llvm::SmallVector<mlir::Value> inputs, temporaries;
  int64_t workArrays = 0;
  int64_t lanes = 1;
  int64_t bytes = 0, scanWidth = 0, selectionWidth = 0, k = 0;
};
std::optional<PrivateRows> privateRows(mlir::func::FuncOp,
                                       const compilerinfra::TargetProfile &);
struct IndexedRowAdd {
  mlir::Value keys, source, destination;
  int64_t rows, width, batch;
};
mlir::Block &createKeyFilter(mlir::OpBuilder &b, mlir::Location loc);
llvm::SmallVector<mlir::Operation *, 1> keyFilters(mlir::Block &block);
std::optional<IndexedRowAdd>
indexedRowAdd(mlir::func::FuncOp, const compilerinfra::TargetProfile &);
mlir::LogicalResult bindKeyedIterations(mlir::func::FuncOp,
                                        const compilerinfra::TargetProfile &,
                                        int64_t &launchTile, bool install);

struct SegmentedRowGather {
  mlir::Value source, indices, offsets, destination;
  mlir::scf::ForOp fold;
  mlir::Operation *loLoad = nullptr, *hiLoad = nullptr;
  mlir::Operation *writeOp = nullptr, *zeroSplat = nullptr;
  mlir::Operation *scaleSplat = nullptr, *scaleMul = nullptr;
  mlir::Value rowScale;
  int64_t rows = 0, width = 0, pitch = 0, totalIndices = 0;
  int64_t offChunk = 256, idxCap = 8192, gatherBatch = 64, outBatch = 64;
};
std::optional<SegmentedRowGather>
segmentedRowGather(mlir::func::FuncOp, const compilerinfra::TargetProfile &);
struct StreamTransfer {
  mlir::Operation *access;
  int64_t offset, axis, steps, width, pack;
};

struct OwnerStreams {
  llvm::SmallVector<StreamTransfer, 8> transfers;
  int64_t bytes = 0;
  int64_t pack = 1;
};

mlir::LogicalResult scheduleStrip(mlir::func::FuncOp, mlir::scf::ForOp,
                                  unsigned ownerAxis, bool install);
inline mlir::Value panelSource(mlir::Value v) {
  while (auto *op = v.getDefiningOp()) {
    if (op->hasAttr("dsa.member_offsets"))
      break;
    auto name = op->getName().getStringRef();
    if (name != "arith.extf" && op->getName().stripDialect() != "lane_splat")
      break;
    v = op->getOperand(0);
  }
  return v;
}
struct PanelFoldSupply {
  mlir::Type element;
  unsigned rowAxis = 0;
  int64_t rows = 0;
  int64_t span = 0;
  int64_t wramBytes = 0;
  int64_t localBytes = 0;
  int64_t ownerTransferSites = 0;
  int64_t ownerTransferBytes = 0;
  int64_t stripTransferSites = 0;
  int64_t stripTransferBytes = 0;
  llvm::SmallVector<int64_t, 3> scratchOffsets;
  llvm::DenseMap<mlir::Operation *, int64_t> memberWidths;
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<mlir::Type, 2>> residentTypes;
  llvm::DenseSet<mlir::Operation *> ownerUniform;
  llvm::DenseSet<mlir::Operation *> prefixRestricted;
  llvm::DenseSet<mlir::Operation *> pagedReads;
  bool needsStripIndices = false;
  int64_t divisionGroupRows = 1;
  llvm::SmallVector<int64_t> paddedWidths; // logical width, local row pitch
};

OwnerStreams ownerStreams(mlir::func::FuncOp,
                          const compilerinfra::TargetProfile &);

std::optional<PanelFoldSupply> panelFoldSupply(
    mlir::func::FuncOp, const compilerinfra::TargetProfile &,
    llvm::DenseMap<mlir::Operation *, llvm::SmallVector<int64_t>> *opOffsets =
        nullptr);
// Bind the SSA sites as well as the chosen extents: replay never enumerates
// candidate batch sizes or repeats capacity-dependent private-row selection.
mlir::LogicalResult bindOwnerAccesses(mlir::func::FuncOp,
                                      const std::optional<PrivateRows> &,
                                      const std::optional<SegmentedRowGather> &,
                                      const std::optional<IndexedRowAdd> &,
                                      bool install);
std::optional<PrivateRows> readPrivateRows(mlir::func::FuncOp);
std::optional<IndexedRowAdd> readIndexedRows(mlir::func::FuncOp);
std::optional<SegmentedRowGather> readGather(mlir::func::FuncOp);
struct OwnerTicketBatch {
  mlir::Value keys, counters, member;
  mlir::Operation *read, *fetch;
  int64_t rows, width, bins, bytes;
};
std::optional<OwnerTicketBatch> ownerTicketBatch(
    mlir::func::FuncOp, const compilerinfra::TargetProfile &);
} // namespace intentdsl::dsa
