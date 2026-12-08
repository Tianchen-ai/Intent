#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "OwnerTiles.h"
#include "StripContraction.h"
#include "intentdsl/levels/execution/block/ir/ColumnFold.h"
namespace intentdsl::block {
LogicalResult expandOwnerProgram(func::FuncOp fn, StringRef unit, OwnerAccess access) {
  fn.getContext()
      ->loadDialect<iblock::IblockDialect, arith::ArithDialect, scf::SCFDialect, math::MathDialect>();
  auto &root = fn.front().front();
  if (intentdsl::kir::orderedOwners(fn)) {
    if (root.hasAttr("block.column_fold")) {
      expandColumnFold(fn, root, unit);
      root.erase();
    } else {
      clampGuardedOwnerRanges(root);
      OwnerTiles tiles(fn, root, unit, access);
      // Instruction selection consumes the candidate on the source space.
      tiles.program->removeAttr("block.mapped_panel");
      if (failed(tiles.build())) return failure();
      root.erase();
      if (failed(fuseOnlineOwnerStrips(*tiles.program)))
        return failure();
      orientSmallStripDots(tiles);
    }
  }
  return success();
}
} // namespace intentdsl::block
