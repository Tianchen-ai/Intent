#pragma once
#include "intentdsl/levels/structured/shared/ir/GuardedRange.h"
#include "intentdsl/levels/structured/shared/ir/OwnerStrip.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "intentdsl/levels/execution/block/ir/OwnerChoice.h"

namespace compilerinfra { struct TargetProfile; }
namespace intentdsl { struct CallFacts; }
namespace intentdsl::block {
inline iblock::MemberStripAttr memberStrip(mlir::scf::ForOp loop) {
  return loop->getAttrOfType<iblock::MemberStripAttr>("block.member_strip");
}
inline void setMemberStrip(mlir::scf::ForOp loop, int64_t width) {
  loop->setAttr("block.member_strip",
                iblock::MemberStripAttr::get(loop.getContext(), width));
}
struct OwnerMachine;
void planSelectionStrips(mlir::Operation &, const OwnerMachine &);
int64_t selectionStripWidth(mlir::scf::ForOp, int64_t owners);
struct ExtremeCarry {
  unsigned value, index;
  bool maximum;
};
std::optional<ExtremeCarry> stableExtreme(mlir::scf::ForOp);
enum class IndexedPrefix { OneHot, Pairwise, Memory, Sorted, SortedMemory };
mlir::Value momentSample(mlir::Block &);
llvm::SmallVector<mlir::Operation *> momentTerms(mlir::scf::ForOp);
struct MemberStrip {
  int64_t width;
  bool reduction;
  std::optional<ExtremeCarry> extreme = std::nullopt;
  IndexedPrefix indexedPrefix = IndexedPrefix::OneHot;
};
std::optional<MemberStrip>
classifyMemberStrip(mlir::func::FuncOp, mlir::Operation &space, int64_t rows,
                    mlir::scf::ForOp, const compilerinfra::TargetProfile &,
                    const CallFacts *facts = nullptr);
int64_t memberStripWidth(mlir::scf::ForOp, mlir::Operation &space,
                         int64_t extent, int64_t ownerTile,
                         const compilerinfra::TargetProfile &);
bool coversPrefixWithOneStrip(mlir::scf::ForOp, mlir::Operation &space,
                             const compilerinfra::TargetProfile &);
bool preferMemberCountStrip(mlir::scf::ForOp, const OwnerMachine &);
struct TransposedMapInfo {
  int64_t extent;
  double bytesPerPoint;
  double minElemBytes;
};
std::optional<TransposedMapInfo>
transposedMapInfo(mlir::Operation &space,
                  const compilerinfra::TargetProfile &p);
bool validTiledMapChoice(mlir::Operation &space,
                         const compilerinfra::TargetProfile &p, int64_t rows,
                         int64_t stripWidth);
// Absent for domains without a projected row fold or bounded moments.
std::optional<int64_t> projectedRowFoldExtent(mlir::Operation &space);
// Zero means the target
// has no legal member width for the requested owner group. Pass zero owners
// to query the widest strip across the target's groups.
std::optional<int64_t>
projectedRowStripWidth(mlir::Operation &space, int64_t ownerTile,
                       const compilerinfra::TargetProfile &);
mlir::LogicalResult fuseOnlineOwnerStrips(mlir::Operation &);
void planCheckedOnlinePair(mlir::scf::ForOp, mlir::Operation &space);
using shared::OwnerGuardRange;
using shared::clampOwnerRange;
OwnerGuardRange guardedOwnerRange(mlir::scf::ForOp);
void clampGuardedOwnerRanges(mlir::Operation &);
void clampDataGuardedOwnerRanges(mlir::Operation &, int64_t width);
mlir::LogicalResult
prepareOnlineOwnerStrips(mlir::Operation &, int64_t width,
                         llvm::function_ref<bool(mlir::scf::ForOp)>);
void planOwnerStrips(mlir::func::FuncOp, const compilerinfra::TargetProfile &);
mlir::LogicalResult verifyOwnerStrips(mlir::func::FuncOp,
                                      const compilerinfra::TargetProfile &);
using shared::hoistOwnerScalars;
using shared::OwnerStrip;
using shared::stripMineOwner;
} // namespace intentdsl::block
