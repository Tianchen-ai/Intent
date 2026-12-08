#pragma once

#include "mlir/IR/Operation.h"

namespace intentdsl::block {

inline constexpr llvm::StringLiteral ownerEffectGuard = "block.owner_effect_guard";

mlir::LogicalResult normalizeOwnerControl(mlir::Operation &space);

} // namespace intentdsl::block
