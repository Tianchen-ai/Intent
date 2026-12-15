#include "PanelTiling.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

namespace intentdsl::dsa::panel {
LogicalResult PanelTiling::run() {
  auto launch = space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch");
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto span = space.getAttrOfType<IntegerAttr>("dsa.dispatch_span");
  auto &body = space.getRegion(0).front();
  unsigned rowAxis =
      space.getAttrOfType<IntegerAttr>("dsa.panel_axis").getInt();
  rowArg = body.getArgument(rowAxis);
  M = space.getAttrOfType<IntegerAttr>("dsa.panel_rows").getInt();
  S = space.getAttrOfType<IntegerAttr>("dsa.panel_span").getInt();
  halfTy = space.getAttrOfType<TypeAttr>("dsa.panel_element").getValue();
  bankColumns = profile.services.get<MatrixStorage>()->coreGrid.filterColumns;
  if (failed(stripMineOwnerLoops(space)))
    return failure();
  b.setInsertionPoint(&space);
  schedule = b.create<OwnerScheduleOp>(
      loc, launch[0], launch[1], profile.services.get<LocalSupply>()->consumers,
      space.getAttrOfType<IntegerAttr>("dsa.owner_bytes").getInt(),
      span ? span.getInt() : 0);
  b.createBlock(&schedule.getBody());
  participant =
      b.create<ParticipantRangeOp>(loc, b.getI64Type(), b.getI64Type(),
                                   b.getI64Type(), span && span.getInt() > 0);
  constantAnchor = participant;
  auto costs = space.getAttrOfType<DictionaryAttr>("dsa.value_bounds_cost");
  if (costs) {
    schedule->setAttr("dsa.value_bounds_cost", costs);
    denseBounds = costs.getAs<StringAttr>("selected") == "dense";
  }
  storage = allocate("members");
  filter = allocate("filter");
  auto scratch = space.getAttrOfType<DenseI64ArrayAttr>("dsa.panel_scratch");
  magScratch = nramPtr(storage, cI64(scratch[0]), b.getBF16Type());
  flagScratch = nramPtr(storage, cI64(scratch[1]), b.getBF16Type());
  convTmp = nramPtr(
      storage, cI64(layout().getAs<IntegerAttr>("conversion_offset").getInt()),
      b.getF32Type());
  reduceScratch = nramPtr(
      storage, cI64(layout().getAs<IntegerAttr>("reduction_offset").getInt()),
      b.getF32Type());
  panelWork = allocate("panel_work");
  panelRedOut = allocate("panel_reduction");
  padding = allocate("panel_padding");
  prepareOnlineMass();
  if ((iota = allocate("panel_iota"))) {
    forLoop(cI64(0), cI64(S), cI64(1), [&](Value j) {
      storeAt(iota, j, b.create<arith::SIToFPOp>(loc, b.getF32Type(), j));
    });
    fence(FenceScope::All);
    for (Attribute run : layout().getAs<ArrayAttr>("broadcast_runs")) {
      auto pair = cast<DenseI64ArrayAttr>(run);
      transfer(offset(iota, cI64(pair[0] * S)), iota, cI64(pair[1] * S));
      fence(FenceScope::Transfer);
    }
  }
  space.walk([&](OrderedSliceRead read) {
    if (!read->hasAttr("dsa.weight_partner"))
      return;
    auto strip =
        read->getParentOfType<scf::ForOp>()->getParentOfType<scf::ForOp>();
    Footprint foot{read.getView(),
                   SmallVector<Value>(read.getIndices().drop_back())};
    if (!boundCaches.count(foot.source)) {
      auto slot =
          std::to_string(cast<BlockArgument>(foot.source).getArgNumber());
      auto flags = allocate("value_bounds_" + slot);
      if (flags) {
        auto tag = allocate("value_plane_" + slot);
        storeAt(tag, cI64(0), cI64(-1));
        boundCaches.try_emplace(foot.source, BoundCache{flags, tag});
      }
    }
    weightPartners[strip].push_back(foot);
    if (read->hasAttr("dsa.prefix_requires_finite"))
      finiteSuffix[strip].push_back(foot);
  });
  // A single cached table cannot describe two distinct planes of the same
  // view within one strip. Stream those footprints at their point of use.
  for (const auto &entry : weightPartners) {
    DenseMap<Value, SmallVector<Value>> seen;
    for (const auto &foot : entry.second) {
      auto [it, inserted] = seen.try_emplace(foot.source, foot.prefix);
      if (!inserted && it->second != foot.prefix)
        boundCaches.erase(foot.source);
    }
  }
  if (failed(promotePanelAccesses(space, storage)))
    return failure();
  SmallVector<Value> args(body.getNumArguments());
  Operation *anchor = nullptr;
  forLoop(participant.getId(), participant.getLimit(), participant.getStride(),
          [&](Value job) {
            if (costs && costs.getAs<StringAttr>("selected") == "plane") {
              int64_t lanes =
                  costs.getAs<IntegerAttr>("interleaved_planes").getInt();
              int64_t packets =
                  costs.getAs<IntegerAttr>("packets_per_plane").getInt();
              if (lanes > 1 && packets > 1) {
                auto rank = b.create<arith::DivSIOp>(loc, job, cI64(lanes));
                Value tile = b.create<arith::RemSIOp>(loc, rank, cI64(packets));
                if (auto alternate =
                        costs.getAs<IntegerAttr>("alternate_row_packets")) {
                  Value rows = cI64(alternate.getInt());
                  Value head = b.create<arith::DivSIOp>(loc, tile, rows);
                  Value odd = b.create<arith::AndIOp>(loc, head, cI64(1));
                  Value row = b.create<arith::RemSIOp>(loc, tile, rows);
                  Value reverse = sub(sub(rows, cI64(1)), row);
                  Value index = b.create<arith::SelectOp>(loc, lt(cI64(0), odd),
                                                          reverse, row);
                  tile = add(mul(head, rows), index);
                }
                auto lane = b.create<arith::RemSIOp>(loc, job, cI64(lanes));
                auto group = b.create<arith::DivSIOp>(loc, rank, cI64(packets));
                job =
                    add(mul(add(mul(group, cI64(lanes)), lane), cI64(packets)),
                        tile);
              }
            }
            forLoop(cI64(0), cI64(launch[1]), cI64(M), [&](Value part) {
              auto first = add(mul(job, cI64(launch[1])), part);
              auto valid = ifThen(lt(first, cI64(launch[0])), [&] {
                int64_t pitch = 1;
                SmallVector<unsigned> order{rowAxis};
                for (unsigned i = axes.size(); i-- > 0;)
                  if (i != rowAxis)
                    order.push_back(i);
                for (unsigned axis : order) {
                  int64_t extent = dimAttr(space.getOperand(axis),
                                           "block.shape", axes[axis]);
                  if (axis == rowAxis)
                    extent = llvm::divideCeil(extent, launch[1]) * launch[1];
                  Value index = b.create<arith::RemSIOp>(
                      loc, b.create<arith::DivSIOp>(loc, first, cI64(pitch)),
                      cI64(extent));
                  args[axis] = toIdx(index);
                  coordinates[body.getArgument(axis)] = args[axis];
                  if (axis == rowAxis)
                    rowBase = index;
                  pitch *= extent;
                }
              });
              anchor = valid.thenYield();
            });
          });
  space.moveBefore(anchor);
  for (auto strip : body.getOps<scf::ForOp>()) {
    if (!strip->hasAttr("dsa.strip_mined"))
      continue;
    auto points = *strip.getBody()->getOps<scf::ForOp>().begin();
    Strip state{strip,
                points,
                strip.getLowerBound(),
                strip.getUpperBound(),
                {},
                {},
                {},
                strip->hasAttr("dsa.window_bounds") &&
                    !strip->hasAttr("dsa.paged_bounds")};
    strips.insert({strip, state});
    for (auto [k, v] : llvm::enumerate(strip.getResults())) {
      auto type = panelPlacement(v);
      if (!type)
        continue;
      bool member = isa<RankedTensorType>(v.getType());
      auto physical = strip.getInitArgs()[k]
                          .getDefiningOp<UnrealizedConversionCastOp>()
                          .getInputs()
                          .front();
      Tile t{physical,
             {},
             true,
             false,
             member ? type.getShape().back() : 0,
             member ? type.getStridesAndOffset().first.front() : 0};
      buffers[v] = buffers[points.getRegionIterArgs()[k]] =
          buffers[strip.getRegionIterArgs()[k]] = t;
    }
  }
  // Materialize loop bounds after the placed producers they read.
  for (auto &[key, s] : strips) {
    auto bounds = [&](Value val) {
      auto *def = val.getDefiningOp();
      if (def && def->hasAttr("dsa.member_offsets") && !buffers.count(val)) {
        b.setInsertionPoint(s.tiles);
        buffers[val] = destination(def, nullptr);
      }
    };
    bounds(s.lower);
    bounds(s.upper);
    geometry(s);
    if (s.tiles->hasAttr("dsa.online_math"))
      finishOnlineMass(s);
  }

  RewritePatternSet patterns(fn.getContext());
  populateAccessPatterns(patterns, *this);
  populateDomainPatterns(patterns, *this);
  populateComputePatterns(patterns, *this);
  populateCarryPatterns(patterns, *this);
  walkAndApplyPatterns(&space, FrozenRewritePatternSet(std::move(patterns)));

  for (auto &[key, s] : strips) {
    s.tiles->removeAttr("dsa.online_math");
    s.tiles->removeAttr("dsa.online_mass_offset");
    s.tiles->removeAttr("dsa.online_mass_result");
    auto yield = cast<scf::YieldOp>(s.points.getBody()->getTerminator());
    for (auto [next, iter] :
         llvm::zip_equal(yield.getOperands(), s.points.getRegionIterArgs()))
      if (tile(iter) && next != iter)
        return yield.emitOpError("placed carry has no in-place update");
    // All placed updates now operate on the carried allocation. Inline the
    // strip's point region in situ, keeping the strip loop and its region.
    SmallVector<Value> inside{s.tiles.getInductionVar()};
    llvm::append_range(inside, s.tiles.getRegionIterArgs());
    if (!llvm::equal(yield.getOperands(), s.points.getRegionIterArgs())) {
      // Fission only tile work. The original point loop owns the scalar
      // recurrence, including its source evaluation order and captures.
      DenseSet<Operation *> scalar;
      auto keep = [&](auto &self, Value v) -> void {
        auto *def = v.getDefiningOp();
        if (!def || def->getBlock() != s.points.getBody() ||
            !scalar.insert(def).second)
          return;
        for (auto arg : def->getOperands())
          self(self, arg);
        SetVector<Value> captures;
        getUsedValuesDefinedAbove(def->getRegions(), captures);
        for (auto capture : captures)
          self(self, capture);
      };
      for (Value v : yield.getOperands())
        keep(keep, v);
      for (auto &op : llvm::make_early_inc_range(
               s.points.getBody()->without_terminator())) {
        if (scalar.contains(&op))
          continue;
        SetVector<Value> captures(op.operand_begin(), op.operand_end());
        getUsedValuesDefinedAbove(op.getRegions(), captures);
        for (Value capture : captures) {
          if (auto arg = dyn_cast<BlockArgument>(capture);
              arg && arg.getOwner() == s.points.getBody() &&
              arg.getArgNumber() && !tile(arg) &&
              yield.getOperand(arg.getArgNumber() - 1) != arg)
            return op.emitOpError(
                "tile work depends on a sequential point carry");
          if (scalar.contains(capture.getDefiningOp()))
            return op.emitOpError(
                "tile work depends on a sequential point value");
        }
        for (auto [arg, base] :
             llvm::zip_equal(s.points.getBody()->getArguments(), inside))
          arg.replaceUsesWithIf(base, [&](OpOperand &use) {
            return op.isAncestor(use.getOwner());
          });
        b.moveOpBefore(&op, s.points);
      }
      continue;
    }
    b.eraseOp(yield);
    b.inlineBlockBefore(s.points.getBody(), s.points, inside);
    b.replaceOp(s.points, s.tiles.getRegionIterArgs());
    s.points = {};
  }
  SmallVector<UnrealizedConversionCastOp> casts;
  space.walk([&](UnrealizedConversionCastOp cast) { casts.push_back(cast); });
  for (auto cast : casts) {
    if (cast.getInputs().size() != 1 || cast.getOutputs().empty() ||
        !isa<MemRefType>(cast.getOutputs().front().getType()))
      continue;
    auto placed = tile(cast.getInputs().front());
    if (!placed)
      continue;
    b.setInsertionPoint(cast);
    SmallVector<Value> values{placed->buffer};
    if (cast.getNumResults() == 2)
      values.push_back(b.create<arith::ConstantIndexOp>(loc, placed->pitch));
    b.replaceOp(cast, values);
  }
  for (auto &[key, s] : strips) {
    SmallVector<Value> inputs(s.tiles.getInitArgs());
    for (auto [k, v] : llvm::enumerate(inputs)) {
      if (!panelPlacement(s.tiles.getResult(k)))
        continue;
      v = v.getDefiningOp<UnrealizedConversionCastOp>().getInputs().front();
      s.tiles.getRegionIterArgs()[k].setType(v.getType());
      s.tiles.getResult(k).setType(v.getType());
      if (s.points) {
        s.points.getRegionIterArgs()[k].setType(v.getType());
        s.points.getResult(k).setType(v.getType());
      }
    }
    s.tiles.getInitArgsMutable().assign(inputs);
  }
  b.eraseOp(body.getTerminator());
  b.inlineBlockBefore(&body, anchor, args);
  b.eraseOp(&space);
  RewritePatternSet cleanup(fn.getContext());
  scf::ExecuteRegionOp::getCanonicalizationPatterns(cleanup, fn.getContext());
  scf::ForOp::getCanonicalizationPatterns(cleanup, fn.getContext());
  if (failed(lowerPanelCopies(*schedule)))
    return failure();
  SmallVector<Operation *> structural;
  schedule.walk([&](Operation *op) {
    if (isa<scf::ExecuteRegionOp, scf::ForOp>(op))
      structural.push_back(op);
  });
  GreedyRewriteConfig cfg;
  cfg.strictMode = GreedyRewriteStrictness::ExistingOps;
  cfg.enableRegionSimplification = GreedySimplifyRegionLevel::Disabled;
  if (failed(applyOpPatternsGreedily(structural, std::move(cleanup), cfg)))
    return failure();
  bool changed;
  do {
    changed = false;
    schedule.walk([&](Operation *op) {
      if (op->getParentOfType<PanelReduceOp>() ||
          op->getParentOfType<LocalMapOp>() ||
          op->getParentOfType<PanelMemberFoldOp>())
        return;
      if (op != schedule && !isa<LocalAllocOp>(op) && isOpTriviallyDead(op)) {
        b.eraseOp(op);
        changed = true;
      }
    });
  } while (changed);
  // Global scalar reads which survived promotion use the product ABI strides.
  SmallVector<memref::LoadOp> loads;
  schedule.walk([&](memref::LoadOp op) { loads.push_back(op); });
  for (auto op : loads) {
    if (!isa<BlockArgument>(op.getMemref()))
      return op.emitOpError("unconverted panel load");
    b.setInsertionPoint(op);
    SmallVector<Value> cs, st;
    for (auto [k, c] : llvm::enumerate(op.getIndices())) {
      cs.push_back(toI64(c));
      st.push_back(cI64(dimAttr(op.getMemref(), "block.strides", k)));
    }
    b.replaceOp(op, loadAt(makeAddr(op.getMemref(), cs, st), cI64(0)));
  }
  return success();
}

} // namespace intentdsl::dsa::panel

namespace intentdsl::dsa {
using namespace mlir;
using namespace compilerinfra;
LogicalResult materializeOwnerPanelSchedule(func::FuncOp fn,
                                            const TargetProfile &profile,
                                            RewriterBase &b) {
  return panel::PanelTiling(fn, profile, b).run();
}

bool hasOwnerSchedule(func::FuncOp fn) {
  return fn && !fn.empty() && !fn.front().empty() &&
         isa<OwnerScheduleOp>(fn.front().front());
}

LogicalResult verifyOwnerSchedule(func::FuncOp fn,
                                  const TargetProfile &profile) {
  auto schedule = cast<OwnerScheduleOp>(fn.front().front());
  auto *caps = profile.services.get<LocalSupply>();
  if (!caps || schedule.getParticipants() != caps->consumers ||
      schedule.getTile() <= 0 || schedule.getOwners() <= 0 ||
      schedule.getBody().empty() || fn.front().getOperations().size() != 2)
    return schedule.emitOpError("invalid owner launch");
  auto &body = schedule.getBody().front();
  auto tasks = body.getOps<ParticipantRangeOp>();
  auto clusters = body.getOps<ClusterRangeOp>();
  if (schedule.getCooperative()
          ? !llvm::hasSingleElement(clusters) || !tasks.empty()
          : !llvm::hasSingleElement(tasks) || !clusters.empty())
    return schedule.emitOpError("participant range does not match launch geometry");
  return verifyLocalCapacity(fn, profile);
}
} // namespace intentdsl::dsa
