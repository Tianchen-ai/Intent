#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
namespace intentdsl::dsa {
bool MatrixStorage::isCooperative(int64_t m, int64_t n) const {
  return m == cooperative.rows && n == cooperative.columns;
}
llvm::StringRef MatrixStorage::placement(int64_t m, int64_t n,
                                         int64_t workers) const {
  if (!isCooperative(m, n))
    return "private";
  if (clusters != cooperative.clusters ||
      coresPerCluster != cooperative.coresPerCluster ||
      workers != clusters * coresPerCluster ||
      sramBytes < cooperative.minimumSharedBytes)
    return {};
  return "shared-tile";
}
// Conservative footprint used while the block tile still has no realized
// operands. The supply verifier charges the actual typed allocations.
int64_t MatrixStorage::privateBytes(int64_t rows, int64_t columns,
                                    int64_t depth,
                                    llvm::StringRef computation) const {
  if (isCooperative(rows, columns)) {
    // 2x2 cluster-cooperative tile: each of the 4 IPU cores owns a 256x256
    // quadrant (4 x [256, 64] accumulators + Split-M 2 x [128, depth] NRAM
    // staging + per-mode conversion/guard/LUT scratch).
    int64_t coreAcc =
        (rows / coreGrid.rows) * (columns / coreGrid.columns) * sizeof(float);
    int64_t coreLhs = (rows / coreGrid.rows) * depth * 2;
    int64_t extra =
        (computation == "quant_contract" || computation == "scaled_contract")
            ? 131072
            : 81920;
    return coreAcc + coreLhs + extra;
  }
  // Upper bound shared by the supported convolution and block-scaled-dot
  // microkernels, including conversion and LUT scratch.
  int64_t bound =
      256 + 4 * (rows * depth + 2 * depth * columns + 2 * rows * columns) +
      2 * 292 +
      (computation == "window_contract" ? 4 * depth * (columns + 3) : 0) +
      (computation == "quant_contract" ? 98304 : 0) +
      (computation == "q4k_dot" ? 32768 : 0);
  return bound;
}
void MatrixStorage::restrictTiles(block::MatrixTarget &target,
                                  int64_t budget) const {
  llvm::erase_if(target.tiles, [&](const block::MatrixTile &t) {
    int64_t filterCols = isCooperative(t.m, t.n) ? t.n / coreGrid.columns : t.n;
    return 2 * t.k * filterCols > wramBytes ||
           placement(t.m, t.n, clusters * coresPerCluster).empty() ||
           privateBytes(t.m, t.n, t.k, t.operation) > budget;
  });
}
} // namespace intentdsl::dsa
