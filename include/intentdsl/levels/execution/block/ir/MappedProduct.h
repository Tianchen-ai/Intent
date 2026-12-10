#pragma once

#include "intentdsl/levels/algorithm/kir/ir/Performance.h"

namespace intentdsl::block {
struct MappedProductShape {
  int64_t m, n, k;
  std::pair<int64_t, int64_t> tile(int64_t owners) const;
};

void planMappedProduct(mlir::Operation &, const CallFacts *);
std::optional<MappedProductShape> mappedProductShape(mlir::Operation &,
                                                     const CallFacts *);
} // namespace intentdsl::block
