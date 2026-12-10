#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::dsa {
// A unit-step member loop visits consecutive counters from a uniform base.
inline std::optional<mlir::Value> linearPhiloxBase(mlir::Value position,
                                                  mlir::scf::ForOp loop) {
  using namespace mlir;
  auto cast = position.getDefiningOp<arith::IndexCastOp>();
  if (!cast || !cast.getIn().getType().isIndex())
    return {};
  Value lane = loop.getInductionVar();
  if (cast.getIn() == lane)
    return Value{};
  auto add = cast.getIn().getDefiningOp<arith::AddIOp>();
  if (!add)
    return {};
  Value base;
  if (add.getLhs() == lane)
    base = add.getRhs();
  if (add.getRhs() == lane)
    base = add.getLhs();
  return base && loop.isDefinedOutsideOfLoop(base) ? std::optional(base)
                                                   : std::nullopt;
}
} // namespace intentdsl::dsa
