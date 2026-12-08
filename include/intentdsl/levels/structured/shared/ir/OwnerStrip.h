#pragma once

#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::shared {
struct OwnerStrip {
  mlir::scf::ForOp tiles, points;
};

// Strip-mine a unit-step loop and transfer its region, including iter_args.
// A separate point bound denotes a loop already counted in number of tiles.
OwnerStrip stripMineOwner(mlir::RewriterBase &, mlir::scf::ForOp, int64_t width,
                          mlir::Value pointUpper = {});
void hoistOwnerScalars(mlir::scf::ForOp,
                       llvm::function_ref<bool(mlir::Operation *)> isPlaced);
} // namespace intentdsl::shared
