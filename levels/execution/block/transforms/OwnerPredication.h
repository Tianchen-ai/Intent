#pragma once

#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::block {

inline constexpr llvm::StringLiteral ownerEffectGuard = "block.owner_effect_guard";

mlir::LogicalResult normalizeOwnerControl(mlir::Operation &space,
                                          UniformBranchCost cost = {});
mlir::Operation *guardedOwnerEffect(mlir::scf::IfOp branch);
mlir::Value intersectOwnerMasks(mlir::OpBuilder &builder, mlir::Location loc,
                                mlir::Value lhs, mlir::Value rhs);

} // namespace intentdsl::block
