#pragma once
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/algorithm/kir/ir/FoldProducts.h"

namespace intentdsl::cpu {
bool fitsProductPanel(const kir::FoldProducts &p, int64_t rows, int64_t keys,
                      int64_t extent, const RowMachine &m);
} // namespace intentdsl::cpu
