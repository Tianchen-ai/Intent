#pragma once
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::block {
struct OwnerStrip {
  mlir::scf::ForOp tiles, points;
};

// Strip-mine a unit-step counted loop, transferring its source region. The
// outer iteration carries the point loop's yields, including zero-trip seeds.
OwnerStrip stripMineOwner(mlir::RewriterBase &, mlir::scf::ForOp, int64_t width);
void hoistOwnerScalars(mlir::scf::ForOp,
                       llvm::function_ref<bool(mlir::Operation *)> isPlaced);
} // namespace intentdsl::block
