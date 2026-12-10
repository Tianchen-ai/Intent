#pragma once
#include "intentdsl/levels/execution/block/ir/TileContracts.h"

namespace intentdsl::itsrc {
inline constexpr block::MatrixOperands matrixOperands{16, true, true};
struct TritonTarget {
  bool permitTma = false;
  bool scaledMma = false;
  unsigned expandedReductionOps = 0;
};
} // namespace intentdsl::itsrc
