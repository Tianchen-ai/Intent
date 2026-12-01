#include "intentdsl/levels/execution/cpu/ir/FoldProducts.h"

namespace intentdsl::cpu {
bool fitsProductPanel(const kir::FoldProducts &p, int64_t rows, int64_t keys,
                      int64_t extent, const RowMachine &m) {
  if (rows < 8 || rows > 128 || keys < 16 || keys > 256 ||
      !llvm::isPowerOf2_64(rows) || !llvm::isPowerOf2_64(keys) ||
      extent < rows || extent % rows || p.steps % keys || p.steps < 2 * keys ||
      !llvm::isPowerOf2_64(p.depth))
    return false;
  double workingBytes =
      4. * rows *
          (keys * p.products.size() + p.depth * p.loop->getNumResults()) +
      2. * keys * (p.depth + rows * p.loop->getNumResults());
  return workingBytes <= m.l2CacheBytes / 2.;
}
} // namespace intentdsl::cpu
