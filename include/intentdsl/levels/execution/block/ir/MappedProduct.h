#pragma once

#include "intentdsl/levels/algorithm/kir/ir/Performance.h"

namespace intentdsl::block {
struct MappedProductShape {
  int64_t m, n, k;
  std::pair<int64_t, int64_t> tile(int64_t owners) const;
};

struct SplitMappedProductInfo {
  MappedProductShape shape;
  double packedRhsBytes = 0.0;
  double lhsElemBytes = 2.0;
  double outElemBytes = 2.0;
  bool sameLhsOutType = false;
};

void planMappedProduct(mlir::Operation &, const CallFacts *);
std::optional<MappedProductShape> mappedProductShape(mlir::Operation &,
                                                     const CallFacts *);
std::optional<SplitMappedProductInfo>
splitMappedProductInfo(mlir::Operation &,
                       const compilerinfra::TargetProfile &);
bool validSplitMappedTile(mlir::Operation &,
                          const compilerinfra::TargetProfile &, int64_t tm,
                          int64_t tn, int64_t tk, int64_t splitKind);
} // namespace intentdsl::block
