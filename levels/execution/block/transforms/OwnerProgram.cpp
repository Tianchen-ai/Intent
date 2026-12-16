#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#include "OwnerTiles.h"
#include "OwnerPredication.h"
#include "GroupReads.h"
#include "StripContraction.h"
#include "ValueBounds.h"
#include "intentdsl/levels/execution/block/ir/ColumnFold.h"
#include "compilerinfra/Assembly.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
namespace intentdsl::block {
namespace {
LogicalResult simplifyProjectedOwner(Operation *program) {
  auto *ctx = program->getContext();
  // Keep constants within the callable's tile_program. The ordinary greedy
  // folder hoists them to the function because tile_program captures views.
  program->walk([&](Operation *op) {
    if (op->getName().getDialectNamespace() != "arith" ||
        op->getNumResults() != 1 || op->getNumOperands() == 0)
      return;
    OpBuilder b(op);
    SmallVector<Value> values;
    if (succeeded(b.tryFold(op, values)) && values.size() == 1 &&
        values.front() != op->getResult(0)) {
      op->replaceAllUsesWith(values);
      op->erase();
    }
  });
  RewritePatternSet patterns(ctx);
  scf::ForOp::getCanonicalizationPatterns(patterns, ctx);
  GreedyRewriteConfig config;
  config.fold = false;
  config.cseConstants = false;
  if (failed(applyPatternsGreedily(program, std::move(patterns), config)))
    return failure();
  IRRewriter rewriter(ctx);
  DominanceInfo dominance(program);
  eliminateCommonSubExpressions(rewriter, dominance, program);
  return success();
}

LogicalResult expandOwnerVersion(func::FuncOp fn, StringRef unit,
                                 OwnerAccess access,
                                 const compilerinfra::TargetProfile &profile,
                                 const ValueBounds *bounds, bool literal) {
  auto &root = fn.front().front();
  if (intentdsl::kir::orderedOwners(fn)) {
    if (root.hasAttr("block.column_fold")) {
      expandColumnFold(fn, root, unit);
      root.erase();
    } else {
      if (literal)
        root.walk([](Operation *op) {
          if (op->hasAttr("block.masked_dot_update"))
            op->setAttr("block.literal_product",
                        UnitAttr::get(op->getContext()));
          op->removeAttr("block.online_normalization");
        });
      clampGuardedOwnerRanges(root);
      const OwnerMachine fallback{1, 0};
      const auto *target = profile.services.get<OwnerMachine>();
      const auto &machine = target ? *target : fallback;
      auto group = access.groupedPanel ? machine.groupedPanelReads : 0;
      if (root.hasAttr("block.product_tile"))
        return root.emitError("selected matrix product was not materialized at block@normalized");
      {
        if (failed(normalizeOwnerControl(root)))
          return failure();
        planOwnerStrips(fn, profile);
        // Range narrowing only applies to loops that the strip planner did
        // not already place. Normalize any newly formed point loops too.
        clampDataGuardedOwnerRanges(root, access.scatterPanelWidth);
        if (failed(normalizeOwnerControl(root, access.uniformBranch)))
          return failure();
        prepareOwnerLoops(root, machine, group);
      }
      OwnerTiles tiles(fn, root, unit, access);
      bool retainDenseScores = root.hasAttr("block.retain_dense_scores");
      for (auto name :
           {"block.value_bounds_placement", "block.value_bounds_cost",
            "block.guard_panel_rows", "block.retain_dense_scores"})
        tiles.program->removeAttr(name);
      tiles.groupedPanelReads = group;
      // Instruction selection consumes the candidate on the source space.
      tiles.program->removeAttr("block.mapped_panel");
      auto projected = bounds ? valueBounds(fn, root) : std::nullopt;
      if (bounds && !projected)
        return root.emitError(
            "lost bounded contraction before tile projection");
      if (projected) {
        projected->placement = bounds->placement;
        projected->suffixOwner = bounds->suffixOwner;
        projected->traversal = bounds->traversal;
        projected->commonDispatch = bounds->commonDispatch;
        projected->keysPerBlock = bounds->keysPerBlock;
      }
      if (failed(tiles.build(projected ? &*projected : nullptr, literal)))
        return failure();
      bool projectedRows = root.hasAttr("block.row_projection");
      root.erase();
      if (projectedRows) {
        tiles.program->removeAttr("block.row_projection");
        if (failed(simplifyProjectedOwner(tiles.program)))
          return failure();
      }
      if (failed(fuseOnlineOwnerStrips(*tiles.program)))
        return failure();
      optimizeStripContractions(tiles);
      if (retainDenseScores) {
        SmallVector<scf::ForOp> panels;
        tiles.program->walk([&](scf::ForOp loop) {
          if (loop->hasAttr("block.contribution_width"))
            panels.push_back(loop);
        });
        for (auto loop : panels) {
          auto lo = getConstantIntValue(loop.getLowerBound());
          auto hi = getConstantIntValue(loop.getUpperBound());
          auto step = getConstantIntValue(loop.getStep());
          if (lo && hi && step && *step > 0 && *hi > *lo) {
            auto count = llvm::divideCeil(*hi - *lo, *step);
            if (count <= machine.fullUnrollTrips &&
                failed(loopUnrollByFactor(loop, count)))
              return failure();
          }
        }
        if (failed(simplifyProjectedOwner(tiles.program)))
          return failure();
      }
    }
  }
  return success();
}

LogicalResult expandOwnerProgram(func::FuncOp fn, StringRef unit,
                                 OwnerAccess access,
                                 const compilerinfra::TargetProfile &profile) {
  if (!kir::orderedOwners(fn))
    return success();
  auto &space = fn.front().front();
  if (!needsValueBounds(space)) {
    prepareIndirectValueBounds(fn, space, unit);
    return expandOwnerVersion(fn, unit, access, profile, nullptr, false);
  }
  auto plan = valueBounds(fn, space);
  if (!plan || plan->limit < 0 ||
      !readOnlyInRegion(fn.getArgument(plan->slot), space.getRegion(0)) ||
      !llvm::all_of(plan->slots,
                    [&](unsigned s) {
                      return readOnlyInRegion(fn.getArgument(s),
                                              space.getRegion(0));
                    }) ||
      !llvm::all_of(plan->keySlots, [&](unsigned s) {
        return readOnlyInRegion(fn.getArgument(s), space.getRegion(0));
      }))
    return expandOwnerVersion(fn, unit, access, profile, nullptr, true);
  auto placement =
      space.getAttrOfType<StringAttr>("block.value_bounds_placement");
  if (placement == "dense")
    return expandOwnerVersion(fn, unit, access, profile, nullptr, true);
  if (placement == "prologue") {
    plan->placement = BoundsPlacement::Prologue;
    plan->keysPerBlock =
        space.getAttrOfType<IntegerAttr>("block.guard_panel_rows").getInt();
  }
  if (plan->placement == BoundsPlacement::Shared)
    materializeValueBounds(fn, unit, *plan);
  // Assign the same owners to both arms before specializing their loops.
  // Cheap uniform branches can load a shared summary at each use, keeping
  // its predicate out of the matrix loop's live range. A CTA-local summary
  // or a target with costly uniform branches uses a single dispatch.
  plan->commonDispatch = plan->placement == BoundsPlacement::Prologue ||
                         access.uniformBranch.control != 0;
  if (plan->commonDispatch)
    plan->traversal = ownerPanelTraversal(space);
  auto literal = fn.clone();
  literal.setName((fn.getName() + "_literal").str());
  OpBuilder(fn).insert(literal);
  if (failed(
          expandOwnerVersion(literal, unit, access, profile, &*plan, true)) ||
      failed(expandOwnerVersion(fn, unit, access, profile, &*plan, false)))
    return failure();
  auto &body = fn.front().front().getRegion(0).front();
  auto &fallback = literal.front().front().getRegion(0).front();
  IRMapping args;
  args.map(literal.getArguments(), fn.getArguments());
  OpBuilder b(body.getTerminator());
  if (plan->commonDispatch) {
    auto branches = body.getOps<scf::IfOp>();
    auto version = llvm::find_if(branches, [](scf::IfOp op) {
      return op->hasAttr("block.value_guard");
    });
    if (version == branches.end())
      return fn.emitError("missing guarded owner dispatch");
    scf::IfOp branch = *version;
    branch->removeAttr("block.value_guard");
    b.setInsertionPoint(branch.elseYield());
  }
  for (auto &op : fallback.without_terminator())
    b.clone(op, args);
  literal.erase();
  return success();
}

struct ExpandOwnerPrograms
    : PassWrapper<ExpandOwnerPrograms, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExpandOwnerPrograms)
  ExpandOwnerPrograms(StringRef unit, OwnerAccess access,
                      const compilerinfra::TargetProfile &profile)
      : unit(unit), access(access), profile(profile) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<iblock::IblockDialect, arith::ArithDialect, scf::SCFDialect,
                    math::MathDialect, memref::MemRefDialect>();
  }

  void runOnOperation() override {
    for (auto fn : getOperation().getOps<func::FuncOp>())
      if (failed(expandOwnerProgram(fn, unit, access, profile)))
        return signalPassFailure();
  }

  StringRef unit;
  OwnerAccess access;
  compilerinfra::TargetProfile profile;
};
} // namespace

void expandOwnerPrograms(OpPassManager &pm, StringRef unit, OwnerAccess access,
                         const compilerinfra::TargetProfile &profile) {
  pm.addPass(std::make_unique<ExpandOwnerPrograms>(unit, access, profile));
}

LogicalResult verifyOwnerFragments(ModuleOp m, const compilerinfra::TargetProfile &) {
  for (auto fn : m.getOps<func::FuncOp>())
    if (kir::orderedOwners(fn))
      return fn.emitOpError("ordered owner space was not expanded");
  return success();
}
} // namespace intentdsl::block
