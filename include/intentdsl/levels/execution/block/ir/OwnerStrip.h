#pragma once
#include "intentdsl/levels/structured/shared/ir/OwnerStrip.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace compilerinfra { struct TargetProfile; }
namespace intentdsl::block {
struct OwnerMachine;
void planSelectionStrips(mlir::Operation &, const OwnerMachine &);
int64_t selectionStripWidth(mlir::scf::ForOp, int64_t owners);
struct ExtremeCarry {
  unsigned value, index;
  bool maximum;
};
std::optional<ExtremeCarry> stableExtreme(mlir::scf::ForOp);
enum class IndexedPrefix { OneHot, Pairwise, Memory, Sorted };
mlir::Value momentSample(mlir::Block &);
llvm::SmallVector<mlir::Operation *> momentTerms(mlir::scf::ForOp);
struct MemberStrip {
  int64_t width;
  bool reduction;
  std::optional<ExtremeCarry> extreme = std::nullopt;
  IndexedPrefix indexedPrefix = IndexedPrefix::OneHot;
};
int64_t memberStripWidth(mlir::scf::ForOp, mlir::Operation &space,
                         int64_t extent, int64_t ownerTile,
                         const compilerinfra::TargetProfile &);
// Absent for domains without a projected row fold. Zero means the target
// has no legal member width for the requested owner group. Pass zero owners
// to query the widest strip across the target's groups.
std::optional<int64_t>
projectedRowStripWidth(mlir::Operation &space, int64_t ownerTile,
                       const compilerinfra::TargetProfile &);
mlir::LogicalResult fuseOnlineOwnerStrips(mlir::Operation &);
struct OwnerGuardBound {
  mlir::Value value;
  bool inclusive = false;
  bool operator==(const OwnerGuardBound &other) const {
    return value == other.value && inclusive == other.inclusive;
  }
};
struct OwnerGuardRange {
  OwnerGuardBound lower, upper;
  bool operator==(const OwnerGuardRange &other) const {
    return lower == other.lower && upper == other.upper;
  }
};
OwnerGuardRange guardedOwnerRange(mlir::scf::ForOp);
std::pair<mlir::Value, mlir::Value>
clampOwnerRange(mlir::OpBuilder &, mlir::Location, mlir::Value lower,
                mlir::Value upper, OwnerGuardRange);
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
