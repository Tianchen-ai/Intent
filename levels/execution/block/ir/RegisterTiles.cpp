#include "intentdsl/levels/execution/block/ir/RegisterTiles.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block::fragment {
using namespace mlir;
Value axis(OpBuilder &b, Location l, Type t) {
  return b.create<iblock::TileAxis>(l, t);
}
Value broadcast(OpBuilder &b, Location l, Type t, Value v, int64_t axis) {
  return b.create<iblock::TileBroadcast>(l, t, v, axis);
}
Value address(OpBuilder &b, Location l, Type t, Value base, ValueRange coords,
              ArrayRef<int64_t> axes, DenseI64ArrayAttr strides) {
  return b.create<iblock::TileAddr>(l, t, base, coords,
                                    b.getDenseI64ArrayAttr(axes), strides,
                                    b.getI32IntegerAttr(64));
}
Value read(OpBuilder &b, Location l, Type t, Value base, Value offset,
           Value mask) {
  return b.create<iblock::TileRead>(l, t, base, offset, mask);
}
void write(OpBuilder &b, Location l, Value base, Value offset, Value v,
           Value mask) {
  b.create<iblock::TileWrite>(l, base, offset, v, mask);
}
Value dot(OpBuilder &b, Location l, Type t, Value a, Value c, Value acc,
          bool trans) {
  return b.create<iblock::TileDot>(l, t, a, c, acc, trans);
}
Value reduce(OpBuilder &b, Location l, Type t, Value v, StringRef op,
             int64_t axis) {
  return b.create<iblock::TileReduce>(l, t, v, op, axis);
}
} // namespace intentdsl::block::fragment
