#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"

namespace intentdsl::dsa {
// The offset of a unit-stride projection, with an empty Value for identity.
inline std::optional<mlir::Value> panelCoordinateOffset(mlir::Value coordinate,
                                                        mlir::Value point) {
  if (coordinate == point)
    return mlir::Value{};
  if (auto add = coordinate.getDefiningOp<mlir::arith::AddIOp>()) {
    if (add.getLhs() == point)
      return add.getRhs();
    if (add.getRhs() == point)
      return add.getLhs();
  }
  return std::nullopt;
}
} // namespace intentdsl::dsa
