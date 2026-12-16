#pragma once
#include "OwnerTiles.h"

namespace intentdsl::block {
enum class BoundsPlacement { Dense, Prologue, Shared };
struct ValueBounds {
  unsigned slot;
  SmallVector<int64_t> shape;
  SmallVector<Value> prefix;
  int64_t groups, blocks, keysPerBlock;
  float limit;
  BoundsPlacement placement = BoundsPlacement::Shared;
  // If the only omitted products are beyond a causal upper bound, the
  // checked suffix starts at this owner coordinate. Rescaling requires V
  // in the active panels too and therefore leaves this unset.
  std::optional<unsigned> suffixOwner;
  int traversal = 0;
  bool commonDispatch = false;
  SmallVector<unsigned, 4> slots;
  SmallVector<unsigned, 2> keySlots;
  SmallVector<unsigned, 2> scalarSlots;
};
int ownerPanelTraversal(Operation &space);

Value unwrapMaskedWeight(Value weight, scf::ForOp loop,
                         SmallVectorImpl<Operation *> *reads = nullptr,
                         SmallVectorImpl<Value> *scalars = nullptr,
                         bool *usedBoundedMul = nullptr);
std::optional<ValueBounds> valueBounds(func::FuncOp fn, Operation &space);
bool needsValueBounds(Operation &space);
void chooseValueBounds(Operation &space, ValueBounds &bounds,
                       const compilerinfra::TargetProfile &profile);
void materializeValueBounds(func::FuncOp fn, StringRef unit,
                            const ValueBounds &bounds, bool flattenRows = false);
void prepareIndirectValueBounds(func::FuncOp fn, Operation &space, StringRef unit);
Value readValueBounds(OwnerTiles &tiles, const ValueBounds &bounds,
                      ValueRange ownerCoordinates);
} // namespace intentdsl::block
