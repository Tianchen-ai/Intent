#pragma once
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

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
std::optional<MemberStrip> classifyMemberStrip(mlir::func::FuncOp,
                                               mlir::Operation &, int64_t rows,
                                               mlir::scf::ForOp);
void alignOnlineReductions(mlir::Operation &);
void planOwnerStrips(mlir::func::FuncOp);
mlir::LogicalResult verifyOwnerStrips(mlir::func::FuncOp);
struct OwnerStrip {
  mlir::scf::ForOp tiles, points;
};

// Strip-mine a unit-step counted loop, transferring its source region. The
// outer iteration carries the point loop's yields, including zero-trip seeds.
OwnerStrip stripMineOwner(mlir::RewriterBase &, mlir::scf::ForOp,
                          int64_t width);
void hoistOwnerScalars(mlir::scf::ForOp,
                       llvm::function_ref<bool(mlir::Operation *)> isPlaced);
} // namespace intentdsl::block
