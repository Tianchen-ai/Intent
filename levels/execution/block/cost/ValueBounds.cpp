#include "../transforms/ValueBounds.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"

namespace intentdsl::block {
void chooseValueBounds(Operation &space, ValueBounds &v,
                       const compilerinfra::TargetProfile &profile) {
  compilerinfra::CostContext ctx(profile, {});
  auto launch = quantity(ctx, "launch", "ns");
  auto dram = quantity(ctx, "read_1", "B/ns");
  auto cache = quantity(ctx, "read_1_shared_bw", "B/ns");
  auto matrix = profile.services.get<MatrixTarget>();
  auto call = profile.services.get<CallFacts>();
  if (!launch || !dram || !cache || !matrix || !call ||
      matrix->smMmaOpsPerNs <= 0)
    return;
  auto fn = space.getParentOfType<func::FuncOp>();
  auto slotBytes = [&](unsigned s) {
    return cast<MemRefType>(fn.getArgument(s).getType())
               .getElementTypeBitWidth() /
           8.;
  };
  double panelElemBytes = 0.;
  ArrayRef<unsigned> panelSlots =
      v.slots.empty() ? ArrayRef<unsigned>(v.slot) : ArrayRef<unsigned>(v.slots);
  for (unsigned s : panelSlots)
    panelElemBytes += slotBytes(s);
  double keyElemBytes = 0.;
  for (unsigned s : v.keySlots)
    keyElemBytes += slotBytes(s);
  double owners = space.getAttrOfType<IntegerAttr>("block.owners").getInt();
  int64_t rows = space.getAttrOfType<IntegerAttr>("block.owner_tile").getInt();
  double jobs = std::ceil(owners / rows);
  int64_t keys = v.shape[v.shape.size() - 2], depth = v.shape.back();
  double plane = double(keys) * (depth * panelElemBytes + keyElemBytes);
  double active = std::min<double>(jobs, call->participants);
  double bw = plane * v.groups <= matrix->l2CacheBytes ? *cache : *dram;
  // Compare incremental work over the masked traversal. For a prefix the
  // mean excluded interval is half the range, rounded down to whole panels.
  double omitted = 0.;
  bool rescale = false;
  unsigned contractions = 0;
  for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>()) {
    auto span = loop->getAttrOfType<IntegerAttr>("block.contribution_width");
    if (!span)
      continue;
    auto range = guardedOwnerRange(loop);
    if (range.lower.value || range.upper.value) {
      omitted =
          std::max(omitted, std::max(0., (keys - double(span.getInt())) / 2.));
      unsigned loopDots = 0;
      loop.walk([&](Operation *inst) {
        if (inst->hasAttr("block.pair_dot") ||
            inst->hasAttr("block.masked_dot_update"))
          ++loopDots;
      });
      contractions = std::max(contractions, loopDots);
    }
    rescale |= loop->hasAttr("block.online_normalization");
  }
  contractions = std::max(1u, contractions);
  // Literal evaluation retains a peak pass before the probability product.
  // A rescaled traversal only evaluates its score once.
  auto machine = profile.services.get<OwnerMachine>();
  auto span = space.getAttrOfType<IntegerAttr>("block.token_span");
  bool retainScores =
      machine && span && rows * double(keys) <= machine->contributionLimit &&
      llvm::divideCeil(keys, span.getInt()) <= machine->fullUnrollTrips &&
      llvm::all_of(space.getRegion(0).front().getOps<scf::ForOp>(),
                   [&](scf::ForOp loop) {
                     return loop->hasAttr("block.full_panels") &&
                            getConstantIntValue(loop.getLowerBound()) == 0 &&
                            getConstantIntValue(loop.getUpperBound()) == keys;
                   });
  double extraKeys =
      omitted + (retainScores ? omitted : (rescale ? keys - omitted : 0.));
  double denseFlops = 2. * contractions * owners * depth * extraKeys;
  double denseBytes =
      jobs * (depth * panelElemBytes + keyElemBytes) * extraKeys;
  double inlineBytes = jobs *
                       (v.suffixOwner ? omitted + v.keysPerBlock : keys) *
                       (depth * panelElemBytes + keyElemBytes);
  double stagedBytes =
      v.groups * plane + (v.groups + jobs) * v.blocks * sizeof(float);
  Builder b(space.getContext());
  SmallVector<NamedAttribute> estimates;
  double best = std::numeric_limits<double>::infinity();
  auto candidate = [&](StringRef name, BoundsPlacement placement, double flops,
                       double reads, int launches, double ns) {
    estimates.push_back(b.getNamedAttr(
        name, b.getDictionaryAttr(
                  {b.getNamedAttr("flop", b.getF64FloatAttr(flops)),
                   b.getNamedAttr("bytes", b.getF64FloatAttr(reads)),
                   b.getNamedAttr("launches", b.getI64IntegerAttr(launches)),
                   b.getNamedAttr("ns", b.getF64FloatAttr(ns))})));
    if (ns < best) {
      best = ns;
      v.placement = placement;
    }
  };
  candidate(
      "dense", BoundsPlacement::Dense, denseFlops, denseBytes, 0,
      std::max(denseBytes / bw, denseFlops / (active * matrix->smMmaOpsPerNs)));
  candidate("prologue", BoundsPlacement::Prologue, 0, inlineBytes, 0,
            inlineBytes / bw);
  candidate("shared", BoundsPlacement::Shared, 0, stagedBytes, 1,
            *launch + stagedBytes / bw);
  space.setAttr("block.value_bounds_cost", b.getDictionaryAttr(estimates));
  space.setAttr("block.value_bounds_placement",
                b.getStringAttr(v.placement == BoundsPlacement::Dense ? "dense"
                                : v.placement == BoundsPlacement::Prologue
                                    ? "prologue"
                                    : "shared"));
  if (retainScores && v.placement == BoundsPlacement::Dense)
    space.setAttr("block.retain_dense_scores", b.getUnitAttr());
  if (v.placement == BoundsPlacement::Prologue) {
    // A CTA can check one resident operand panel with a pair of reductions.
    // Keep the tile within the target's existing fragment storage budget.
    auto machine = profile.services.get<OwnerMachine>();
    if (machine && machine->contributionLimit > 0) {
      auto rowsFit = machine->contributionLimit / llvm::PowerOf2Ceil(depth);
      if (rowsFit)
        v.keysPerBlock = std::max<int64_t>(
            v.keysPerBlock, llvm::bit_floor(std::min<uint64_t>(
                                rowsFit, llvm::PowerOf2Ceil(keys))));
    }
    space.setAttr("block.guard_panel_rows",
                  b.getI64IntegerAttr(v.keysPerBlock));
  }
}
} // namespace intentdsl::block
