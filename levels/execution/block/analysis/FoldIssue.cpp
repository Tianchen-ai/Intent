#include "intentdsl/levels/execution/block/ir/FoldIssue.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"

namespace intentdsl::block {
bool foldIssueFits(const OwnerMachine &machine, int64_t span,
                   FoldGeometry geometry) {
  if (machine.parallelMembers < 16 || span < 16 || span > 4096 ||
      !llvm::isPowerOf2_64(span))
    return false;
  return span <= 512 ||
         (geometry.lanes == 1 &&
          (!geometry.extent ||
           span <= int64_t(llvm::PowerOf2Ceil(geometry.extent))));
}

bool pairedFoldIssueFits(const OwnerMachine &machine, int64_t rows,
                         int64_t span, FoldIssueUsage usage) {
  // Operands, scores and weights share the block-local staging budget.
  int64_t physical = std::max<int64_t>(16, rows);
  int64_t transferBytes = 2 * (physical + span) * usage.depth +
                          8 * physical * span + 2 * span * usage.depth;
  if (!machine.panelBytes || transferBytes > machine.panelBytes)
    return false;
  int64_t liveWords =
      ((physical + span) * usage.depth * usage.operandBits + 31) / 32 +
      std::max<int64_t>(2, usage.shapedCarries) * physical * span +
      usage.shapedCarries * physical * usage.depth;
  int64_t limit = machine.contributionLimit;
  if (limit && physical >= 128 && machine.maxWarpgroups >= 2)
    limit = limit * 7 / 4;
  return !limit || liveWords <= limit;
}
} // namespace intentdsl::block
