#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "OwnerTiles.h"
#include "GroupReads.h"
#include "StripContraction.h"
#include "intentdsl/levels/execution/block/ir/ColumnFold.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
namespace intentdsl::block {
namespace {
LogicalResult expandOwnerProgram(func::FuncOp fn, StringRef unit,
                                 OwnerAccess access, const OwnerMachine &machine) {
  auto &root = fn.front().front();
  if (intentdsl::kir::orderedOwners(fn)) {
    if (root.hasAttr("block.column_fold")) {
      expandColumnFold(fn, root, unit);
      root.erase();
    } else {
      clampGuardedOwnerRanges(root);
      auto group = access.groupedPanel ? machine.groupedPanelReads : 0;
      // The matrix exit consumes its selected product directly from this
      // region. Only loops entering owner map projection need these rewrites.
      if (!root.hasAttr("block.product_tile")) {
        clampDataGuardedOwnerRanges(root, access.scatterPanelWidth);
        prepareOwnerLoops(root, machine, group);
      }
      OwnerTiles tiles(fn, root, unit, access);
      tiles.groupedPanelReads = group;
      // Instruction selection consumes the candidate on the source space.
      tiles.program->removeAttr("block.mapped_panel");
      if (failed(tiles.build())) return failure();
      root.erase();
      if (failed(fuseOnlineOwnerStrips(*tiles.program)))
        return failure();
      optimizeStripContractions(tiles);
    }
  }
  return success();
}

struct ExpandOwnerPrograms
    : PassWrapper<ExpandOwnerPrograms, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExpandOwnerPrograms)
  ExpandOwnerPrograms(StringRef unit, OwnerAccess access, const OwnerMachine *machine)
      : unit(unit), access(access), machine(machine ? *machine : OwnerMachine{1, 0}) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<iblock::IblockDialect, arith::ArithDialect, scf::SCFDialect,
                    math::MathDialect, memref::MemRefDialect>();
  }

  void runOnOperation() override {
    for (auto fn : getOperation().getOps<func::FuncOp>())
      if (failed(expandOwnerProgram(fn, unit, access, machine)))
        return signalPassFailure();
  }

  StringRef unit;
  OwnerAccess access;
  OwnerMachine machine;
};
} // namespace

void expandOwnerPrograms(OpPassManager &pm, StringRef unit, OwnerAccess access,
                         const OwnerMachine *machine) {
  pm.addPass(std::make_unique<ExpandOwnerPrograms>(unit, access, machine));
}

LogicalResult verifyOwnerFragments(ModuleOp m, const compilerinfra::TargetProfile &) {
  for (auto fn : m.getOps<func::FuncOp>())
    if (kir::orderedOwners(fn))
      return fn.emitOpError("ordered owner space was not expanded");
  return success();
}
} // namespace intentdsl::block
