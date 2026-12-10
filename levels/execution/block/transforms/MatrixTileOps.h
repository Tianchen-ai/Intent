#pragma once

#include "intentdsl/levels/algorithm/kir/ir/StorageLayout.h"
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"

namespace intentdsl::block {
template <class Cast>
Value tileCast(Tiles &t, Value value, Type element) {
  auto tensor = dyn_cast<RankedTensorType>(value.getType());
  Type type = tensor ? Type(tensor.clone(element)) : element;
  return t.b.create<Cast>(t.loc, type, value);
}

inline Value tileInt(Tiles &t, int64_t n, Type type) {
  auto c = t.b.create<arith::ConstantOp>(
      t.loc, t.b.getIntegerAttr(t.elem(type), n));
  return t.like(c, type);
}

template <class Op>
Value rounded(Tiles &t, Value lhs, Value rhs) {
  auto result = t.b.create<Op>(t.loc, lhs, rhs);
  result->setAttr("block.round_nearest", t.b.getUnitAttr());
  return result;
}

// Codecs consume register fragments. The caller supplies packed data, zeros
// and scales with its chosen transfer, layout, and position inside the K loop.
Value packedLaneShift(Tiles &, Value lane, const kir::QuantFormatSpec &);
Value decodeQuantCode(Tiles &, Value code, const kir::QuantFormatSpec &);
Value decodeGroupedWeights(Tiles &, Value code, Value zero, Value scale,
                           Type destination, const kir::QuantFormatSpec &,
                           int broadcastAxis, bool exactHalf);
} // namespace intentdsl::block
