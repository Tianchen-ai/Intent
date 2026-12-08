#pragma once
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace compilerinfra { struct TargetProfile; }
namespace intentdsl::block {
struct ExtremeCarry {
  unsigned value, index;
  bool maximum;
};
std::optional<ExtremeCarry> stableExtreme(mlir::scf::ForOp);
struct MemberStrip {
  int64_t width;
  bool reduction;
  std::optional<ExtremeCarry> extreme = std::nullopt;
};
int64_t memberStripWidth(mlir::scf::ForOp, mlir::Operation &space,
                         int64_t extent, int64_t ownerTile,
                         const compilerinfra::TargetProfile &);
mlir::LogicalResult fuseOnlineOwnerStrips(mlir::Operation &);
void clampGuardedOwnerRanges(mlir::Operation &);
mlir::LogicalResult
prepareOnlineOwnerStrips(mlir::Operation &, int64_t width,
                         llvm::function_ref<bool(mlir::scf::ForOp)>);
void planOwnerStrips(mlir::func::FuncOp, const compilerinfra::TargetProfile &);
mlir::LogicalResult verifyOwnerStrips(mlir::func::FuncOp,
                                      const compilerinfra::TargetProfile &);
struct OwnerStrip {
  mlir::scf::ForOp tiles, points;
};

// Strip-mine a unit-step counted loop, transferring its source region. The
// outer iteration carries the point loop's yields, including zero-trip seeds.
OwnerStrip stripMineOwner(mlir::RewriterBase &, mlir::scf::ForOp,
                          int64_t width, mlir::Value pointUpper = {});
void hoistOwnerScalars(mlir::scf::ForOp,
                       llvm::function_ref<bool(mlir::Operation *)> isPlaced);
} // namespace intentdsl::block
