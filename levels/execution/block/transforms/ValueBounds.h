#pragma once
#include "OwnerTiles.h"

namespace intentdsl::block {
struct ValueBounds {
  unsigned slot;
  SmallVector<int64_t> shape;
  SmallVector<Value> prefix;
  int64_t groups, blocks, keysPerBlock;
  float limit;
};

std::optional<ValueBounds> valueBounds(func::FuncOp fn, Operation &space);
bool needsValueBounds(Operation &space);
void materializeValueBounds(func::FuncOp fn, StringRef unit,
                            const ValueBounds &bounds, bool flattenRows = false);
void prepareIndirectValueBounds(func::FuncOp fn, Operation &space, StringRef unit);
Value readValueBounds(OwnerTiles &tiles, const ValueBounds &bounds,
                      ValueRange ownerCoordinates);
} // namespace intentdsl::block
