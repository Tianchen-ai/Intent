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

inline Value compareTile(Tiles &t, arith::CmpIPredicate pred, Value a, Value b) {
  return t.b.create<arith::CmpIOp>(t.loc, pred, a, t.like(b, a.getType()));
}

inline Value matrixMask(Tiles &t, Value rows, Value cols) {
  auto nr = cast<RankedTensorType>(rows.getType()).getDimSize(0);
  auto nc = cast<RankedTensorType>(cols.getType()).getDimSize(0);
  auto type = t.shaped({nr, nc}, t.b.getI1Type());
  return t.b.create<arith::AndIOp>(t.loc, t.like(rows, type, 0),
                                  t.like(cols, type, 1));
}

inline Value zeroTile(Tiles &t, ArrayRef<int64_t> shape) {
  return t.like(t.scalar(0), t.shaped(shape, t.b.getF32Type()));
}

Value foldMatrixTiles(Tiles &, int64_t count, Value init,
                      llvm::function_ref<Value(Value, Value)> step);
Value guardMatrixTile(Tiles &, Value condition, Type result,
                      llvm::function_ref<Value()> fast,
                      llvm::function_ref<Value()> fallback);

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
