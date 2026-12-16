#include "intentdsl/levels/execution/block/ir/OwnerChoice.h"
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/AtomicFolds.h"
#include "intentdsl/levels/execution/block/ir/ColumnFold.h"
#include "intentdsl/levels/execution/block/ir/FoldAnalysis.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/MappedProduct.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/SharedReads.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "intentdsl/levels/structured/shared/ir/GuardedRange.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

using intentdsl::iblock::OwnerChoiceAttr;
using intentdsl::iblock::OwnerMode;

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
void orderedCost(Unit &u) {
  u.costModels.push_back(
      {{"owner-issue", u.qualify("ordered-owners"), "3",
        [](mlir::Operation *op, const StructuralCandidate &c,
           CostContext &ctx) -> llvm::Expected<CostEstimate> {
          auto f = ctx.target.services.get<intentdsl::CallFacts>();
          auto n = intentdsl::block::ownerCount(op, *f);
          auto choice = mlir::cast<OwnerChoiceAttr>(c.value);
          auto w = choice.getWidth().getInt();
          auto caps = ctx.target.services.get<intentdsl::block::OwnerMachine>();
          int64_t lanes = 1;
          op->walk([&](mlir::Operation *inst) {
            for (auto v : inst->getResults())
              if (auto axis = intentdsl::kir::memberAxis(v)) {
                if (auto *sh = f->shapeOf(axis->first))
                  lanes = std::max(
                      lanes, (*sh)[axis->second].getAsInteger().value_or(1));
              }
          });
          int64_t carryLanes = 1;
          for (auto loop : op->getRegion(0).front().getOps<mlir::scf::ForOp>())
            if (auto extent =
                    loop->getAttrOfType<mlir::IntegerAttr>("block.expanded_carry"))
              carryLanes = std::max<int64_t>(
                  carryLanes, llvm::PowerOf2Ceil(extent.getInt()));
          int64_t foldLanes = intentdsl::block::foldGeometry(*op, *f).lanes;
          auto issue = caps ? caps->parallelMembers : 1;
          double blocks = llvm::divideCeil(n, w),
                 waves =
                     std::ceil(blocks / std::max<int64_t>(1, f->participants));
          CostEstimate e;
          e.scope = "full_call";
          e.bottleneck = "sequential work per owner";
          e.terms["independent_blocks"] = {blocks, "count"};
          e.terms["issue_waves"] = {waves, "count"};
          auto launch = intentdsl::quantity(ctx, "launch", "ns"),
               sync = intentdsl::quantity(ctx, "sync", "ns");
          auto span = choice.getSpan();
          if (auto fold = intentdsl::block::columnFold(*op, *f);
              fold && launch) {
            auto bw = intentdsl::quantity(ctx, "read_1", "B/ns");
            if (bw) {
              auto h = choice.getHeight();
              int64_t parts = h ? fold->rows / h.getInt() : 1;
              double groups = blocks * parts;
              double sm = std::max<int64_t>(1, f->participants);
              auto utilization = [&](double grid) {
                return std::min(1., grid / (4 * sm));
              };
              double bytes = fold->readBytes(parts, llvm::divideCeil(n, w));
              // Count contiguous 32-bit load words covered by a warp for
              // each matrix, before converting the narrow elements to FP32.
              double sector =
                  std::min(1., double(w * fold->narrowestMatrixElement) /
                                   (caps->warpSize * sizeof(float)));
              double partialBytes = fold->partialBytes(parts);
              double active = utilization(groups);
              if (h) {
                if (auto regs =
                        intentdsl::quantity(ctx, "register_file", "reg32")) {
                  // A resident tile holds its expanded inputs and partial sum.
                  double tileRegisters =
                      double(h.getInt()) * w * (1 + fold->matrixReads);
                  active = std::min(
                      active,
                      std::clamp(std::floor(*regs / tileRegisters), 1., 4.) /
                          4.);
                }
              }
              e.timeNs =
                  *launch + (bytes / sector + partialBytes) / (*bw * active);
              if (h)
                *e.timeNs += *launch + (partialBytes + n * 4) /
                                           (*bw * utilization(blocks));
              else if (!span)
                *e.timeNs += fold->rows * waves * sync.value_or(1.);
              fold->record(e, parts);
              return e;
            }
          }
          bool isMatrixFoldEarly =
              choice.getMode() == OwnerMode::MatrixFold;
          double issueGroups = std::ceil(
              double(w) *
              (span && !isMatrixFoldEarly ? foldLanes
                                          : std::max(lanes, carryLanes)) /
              issue);
          double dependency = 1;
          // A slice indexed by the fold induction variable is loaded once per
          // visited token per tile of owners. Use its actual access dimension,
          // not the number of tokens in a single issue packet.
          double sweepBytesPerOwner = 0, maxTokenBytes = 0,
                 maxExpectedVisits = 0;
          bool anyPartitionedSegments = false;
          auto fnForSweeps = op->getParentOfType<mlir::func::FuncOp>();
          bool relaxedNormCost =
              intentdsl::block::hasReassociativeNormalization(*op);
          llvm::SmallVector<mlir::scf::ForOp, 4> reassociateLoops;
          for (auto loop :
               op->getRegion(0).front().getOps<mlir::scf::ForOp>())
            if (loop->hasAttr("kir.reassociate"))
              reassociateLoops.push_back(loop);
          bool fuseTwoPassNorm =
              bool(span) && relaxedNormCost && reassociateLoops.size() == 2 &&
              reassociateLoops[0].getNumResults() == 1 &&
              !mlir::isa<mlir::ShapedType>(
                  reassociateLoops[0].getResultTypes()[0]) &&
              llvm::any_of(reassociateLoops[1].getResultTypes(),
                           [](mlir::Type t) {
                             return mlir::isa<mlir::ShapedType>(t);
                           });
          for (auto [loopIdx, loop] : llvm::enumerate(reassociateLoops)) {
            if (fuseTwoPassNorm && loopIdx == 0)
              continue;
            double tokenBytes = 0;
            int64_t extent = 0;
            bool partitionedSegments = false;
            for (auto &inst : loop.getBody()->without_terminator()) {
              bool slice = inst.getName().stripDialect() == "slice_read";
              if (!slice && !mlir::isa<mlir::memref::LoadOp>(inst))
                continue;
              auto sh = f->shapeOf(inst.getOperand(0));
              if (!sh)
                continue;
              if (slice) {
                if (int64_t page =
                        intentdsl::block::pageStreamExtent(mlir::dyn_cast<intentdsl::kir::OwnerSlice>(&inst), loop, *f)) {
                  int64_t depth =
                      (*sh)[inst.getAttrOfType<mlir::IntegerAttr>("axis")
                                .getInt()]
                          .getAsInteger()
                          .value_or(1);
                  tokenBytes +=
                      depth *
                      mlir::cast<mlir::MemRefType>(inst.getOperand(0).getType())
                          .getElementTypeBitWidth() /
                      8.;
                  int64_t batches =
                      (*f->shapeOf(op->getOperand(0)))[0]
                          .getAsInteger()
                          .value_or(1);
                  extent = std::max(
                      extent,
                      std::max<int64_t>(
                          1, (*sh)[0].getAsInteger().value_or(0) * page /
                                 std::max<int64_t>(1, batches)));
                  continue;
                }
              }
              int64_t depth = 1;
              if (slice)
                depth = (*sh)[inst.getAttrOfType<mlir::IntegerAttr>("axis")
                                  .getInt()]
                            .getAsInteger()
                            .value_or(1);
              double accessBytes =
                  depth *
                  mlir::cast<mlir::MemRefType>(inst.getOperand(0).getType())
                      .getElementTypeBitWidth() /
                  8.;
              bool matchedStream = false;
              bool variesWithToken = false;
              unsigned at = 0;
              for (mlir::Value index : inst.getOperands().drop_front()) {
                if (slice &&
                    at == static_cast<unsigned>(
                              inst.getAttrOfType<mlir::IntegerAttr>("axis")
                                  .getInt()))
                  ++at;
                if (!loop.isDefinedOutsideOfLoop(index))
                  variesWithToken = true;
                bool isTranslatedIv = false;
                if (index != loop.getInductionVar()) {
                  if (auto add = index.getDefiningOp<mlir::arith::AddIOp>()) {
                    mlir::Value baseOffset;
                    if (add.getLhs() == loop.getInductionVar() &&
                        loop.isDefinedOutsideOfLoop(add.getRhs()))
                      baseOffset = add.getRhs();
                    else if (add.getRhs() == loop.getInductionVar() &&
                             loop.isDefinedOutsideOfLoop(add.getLhs()))
                      baseOffset = add.getLhs();
                    if (baseOffset && !mlir::getConstantIntValue(baseOffset))
                      isTranslatedIv = true;
                  }
                }
                if (index == loop.getInductionVar() || isTranslatedIv) {
                  matchedStream = true;
                  if (isTranslatedIv)
                    partitionedSegments = true;
                  tokenBytes += accessBytes;
                  extent =
                      std::max(extent, (*sh)[at].getAsInteger().value_or(0));
                }
                ++at;
              }
              if (!matchedStream && variesWithToken)
                tokenBytes += accessBytes;
            }
            if (!extent)
              continue;
            maxTokenBytes = std::max(maxTokenBytes, tokenBytes);
            // For a causal one-to-one owner axis the mean prefix or suffix
            // length is (L+1)/2. For dynamic per-owner segments partitioning
            // a flat buffer of extent Z across n owners, the mean segment
            // length is Z / n. Otherwise count the full sweep.
            double visits = extent;
            auto iv = mlir::dyn_cast<mlir::BlockArgument>(loop.getLowerBound());
            if (!iv)
              iv = mlir::dyn_cast_if_present<mlir::BlockArgument>(
                  intentdsl::block::causalPrefixOwner(loop));
            if (!iv && relaxedNormCost)
              iv = mlir::dyn_cast_if_present<mlir::BlockArgument>(
                  intentdsl::block::causalMaskOwner(loop));
            if (!iv) {
              auto range = intentdsl::block::guardedOwnerRange(loop);
              iv = mlir::dyn_cast_if_present<mlir::BlockArgument>(
                  range.upper.value ? range.upper.value : range.lower.value);
            }
            if (iv && iv.getOwner() == loop->getBlock()) {
              auto axes = op->getAttrOfType<mlir::DenseI64ArrayAttr>("axes");
              auto sh = f->shapeOf(op->getOperand(iv.getArgNumber()));
              if (axes && sh &&
                  (*sh)[axes[iv.getArgNumber()]].getAsInteger() == extent &&
                  (!span || span.getInt() < extent))
                visits = (extent + 1.) / 2;
            } else if (!intentdsl::block::orderedStaticLoopExtent(
                           loop, fnForSweeps, f) &&
                       (partitionedSegments ||
                        !mlir::matchPattern(loop.getLowerBound(),
                                            mlir::m_Zero())) &&
                       n > 1) {
              anyPartitionedSegments = true;
              visits = std::max(1.0, double(extent) / double(n));
            }
            maxExpectedVisits = std::max(maxExpectedVisits, visits);
            sweepBytesPerOwner += visits * tokenBytes;
          }
          if (sweepBytesPerOwner)
            e.terms["sweep_bytes_per_owner"] = {sweepBytesPerOwner, "B"};
          bool isSharedMode = choice.getMode() == OwnerMode::Shared;
          bool isMatrixFold =
              choice.getMode() == OwnerMode::MatrixFold;
          double rawSweepUnits = (isSharedMode || isMatrixFold) ? blocks : n;
          double effectiveSweepUnits =
              sweepBytesPerOwner
                  ? std::max<double>(rawSweepUnits,
                                     std::max<int64_t>(1, f->participants))
                  : rawSweepUnits;
          double panelBytes = sweepBytesPerOwner * effectiveSweepUnits,
                 spillBytes = 0;
          if (span) {
            auto lanesPerPanel = span.getInt() * foldLanes;
            if (!isMatrixFold) {
              int64_t warpW = caps && caps->warpSize > 0 ? caps->warpSize : 32;
              int64_t panelLanes = std::max<int64_t>(warpW, lanesPerPanel);
              double ctasPerSm = std::clamp(
                  std::floor(double(std::max(1, issue)) / double(panelLanes)),
                  1.0, 4.0);
              waves = std::ceil(
                  blocks /
                  (std::max<double>(1, f->participants) * ctasPerSm));
              e.terms["issue_waves"] = {waves, "count"};
            }
            // Independent contributions issue as a tile. Working sets wider
            // than a warp's register budget add register-pressure cost, and
            // token panels wider than the expected trip count evaluate masked
            // inactive lanes without reducing panel iterations.
            double effectiveSpan =
                (!isMatrixFold && maxExpectedVisits > 0.0)
                    ? std::min<double>(span.getInt(), maxExpectedVisits)
                    : double(span.getInt());
            double overshoot =
                double(span.getInt()) / std::max(1.0, effectiveSpan);
            dependency *= (1. + std::max(0., lanesPerPanel / 4096. - 1.)) *
                          overshoot / std::max(1.0, effectiveSpan);
            if (choice.getMode() == OwnerMode::MatrixFold) {
              issueGroups =
                  std::ceil(double(w) / 16.) * std::ceil(double(lanes) / 32.);
              double physicalRows = std::max<int64_t>(w, 16);
              double live = physicalRows * lanes +
                            double(span.getInt()) * lanes +
                            physicalRows * span.getInt();
              double effectiveBlocks = std::max<double>(
                  blocks, std::max<int64_t>(1, f->participants));
              panelBytes = effectiveBlocks * sweepBytesPerOwner;
              if (caps && caps->panelBytes > 0 &&
                  blocks >= 2.0 * std::max<int64_t>(1, f->participants) &&
                  2.0 * span.getInt() * maxTokenBytes > caps->panelBytes / 2.0)
                panelBytes *= 1.25;
              dependency =
                  (1. + std::max(0., live / 32768. - 1.)) / span.getInt();
              // Independent matrix updates compete for resident accumulator
              // fragments and exchange score columns between issue groups.
              unsigned carries = 0, projections = 0;
              double operandWords = 1.;
              bool indirectSlice = false;
              for (auto loop :
                   op->getRegion(0).front().getOps<mlir::scf::ForOp>()) {
                if (!loop->hasAttr("kir.reassociate"))
                  continue;
                for (auto &inst : loop.getBody()->without_terminator())
                  if (auto slice = mlir::dyn_cast<intentdsl::kir::OwnerSlice>(&inst);
                      slice && !slice.getStoredMember()) {
                    operandWords = std::min(
                        operandWords,
                        mlir::cast<mlir::MemRefType>(slice.getOwnerView().getType())
                                .getElementTypeBitWidth() /
                            32.);
                    if (!intentdsl::block::rectangularTokenLoad(slice, loop) &&
                        !intentdsl::block::alignedPageExtent(slice, loop, *f,
                                                             span.getInt()))
                      indirectSlice = true;
                  }
                carries = std::max<unsigned>(
                    carries,
                    llvm::count_if(loop.getResultTypes(), [](mlir::Type t) {
                      return mlir::isa<mlir::ShapedType>(t);
                    }));
                llvm::SmallPtrSet<mlir::Operation *, 4> scores;
                for (auto &s : loop.getBody()->without_terminator()) {
                  if (s.getName().stripDialect() != "lane_sum")
                    continue;
                  auto *consumer =
                      s.hasOneUse() ? *s.getUsers().begin() : nullptr;
                  // Dot products summed directly produce one live score.
                  scores.insert(consumer &&
                                        mlir::isa<mlir::arith::AddFOp>(consumer)
                                    ? consumer
                                    : &s);
                }
                projections = std::max<unsigned>(projections, scores.size());
              }
              auto streams = caps->operandGroupRows
                                 ? projections
                                 : std::max(carries, projections);
              if (sweepBytesPerOwner) {
                // An operand issue group streams both score products through
                // the same staging area. Independent register-fed streams
                // otherwise retain their own pair of operand fragments and
                // narrowed weight fragment.
                double operandStreams =
                    caps->operandGroupRows ? 1. : std::max(1u, streams);
                double scoreSlots = (!caps->operandGroupRows && projections > 1)
                                        ? double(projections + 1u)
                                        : double(std::max(2u, carries));
                double slots =
                    operandWords * operandStreams *
                        (physicalRows + span.getInt()) * lanes +
                    scoreSlots * physicalRows * span.getInt() +
                    carries * physicalRows * lanes +
                    (indirectSlice ? double(span.getInt()) * lanes : 0.);
                auto file =
                    ctx.target.services.facts.find("register_file")
                        ? intentdsl::quantity(ctx, "register_file", "reg32")
                        : std::nullopt;
                double budget = caps->residentRegisters
                                    ? caps->residentRegisters
                                    : file.value_or(0) / 2;
                if (budget && physicalRows >= 128 &&
                    caps->maxWarpgroups >= 2 && carries <= 1 &&
                    projections <= 1)
                  budget *= 1.75;
                // Resident matrix A/B operands, two score intermediates,
                // and each live FP32 accumulator occupy the CTA register file.
                // Excess live words need a store and reload per issue.
                double spill = budget ? std::max(0., slots - budget) : 0.;
                spillBytes =
                    panelBytes * 8. * spill / (span.getInt() * lanes * 4.);
                e.terms["live_fragment_words"] = {slots, "reg32"};
                e.terms["excess_fragment_bytes"] = {spillBytes, "B"};
              }
              if (streams > 1 && caps->exchangeWidth &&
                  caps->residentRegisters) {
                auto rowGroup = caps->operandGroupRows ? caps->operandGroupRows
                                                       : caps->exchangeWidth;
                double packets =
                    std::ceil(double(span.getInt()) / caps->exchangeWidth);
                double slots =
                    operandWords * streams * (physicalRows + span.getInt()) *
                        lanes +
                    streams * physicalRows * span.getInt() +
                    carries * physicalRows * lanes;
                issueGroups = std::ceil(physicalRows / rowGroup) *
                              std::ceil(double(lanes) / 32.);
                dependency *= (1. + (packets - 1.) * streams) *
                              std::max(1., slots / caps->residentRegisters);
                e.terms["concurrent_accumulator_slots"] = {slots, "reg32"};
                e.terms["score_exchange_packets"] = {packets, "count"};
              }
              e.terms["matrix_issue_groups"] = {issueGroups, "count"};
              e.terms["shared_panel_read_bytes"] = {panelBytes, "B"};
            }
          }
          if (auto gain = op->getAttrOfType<mlir::FloatAttr>("block.forward_candidate");
              gain && choice.getMode() != OwnerMode::Forward)
            dependency *= gain.getValueAsDouble();
          e.terms["member_issue_groups"] = {issueGroups, "count"};
          if (intentdsl::block::canGroupReads(op, ctx.target, 4)) {
            auto fnOp = op->getParentOfType<mlir::func::FuncOp>();
            auto fetch = choice.getPrefetch();
            double span = fetch ? fetch.getInt() : 1;
            double independentLoads = 0, wordsPerStep = 0, carryWords = 0;
            double loopSteps = 16.0;
            double maxOwnerCoalesce = 1.0;
            bool hasPrefixCandidate = false;
            auto &ownerBlock = op->getRegion(0).front();
            mlir::Value innerOwner = ownerBlock.getNumArguments()
                                         ? ownerBlock.getArguments().back()
                                         : mlir::Value{};
            for (auto loop : ownerBlock.getOps<mlir::scf::ForOp>()) {
              if (loop->hasAttr("block.prefix_candidate")) {
                hasPrefixCandidate = true;
                if (auto ext = intentdsl::block::orderedStaticLoopExtent(
                        loop, fnOp, f);
                    ext && *ext > 0)
                  loopSteps = std::max(loopSteps, double(*ext));
              } else if (auto bd = loop.getUpperBound()
                                       .getDefiningOp<mlir::memref::DimOp>();
                         bd && bd.getConstantIndex()) {
                if (auto *sh = f->shapeOf(bd.getSource()))
                  if (auto ext = (*sh)[*bd.getConstantIndex()].getAsInteger();
                      ext && *ext > 0)
                    loopSteps = std::max(loopSteps, double(*ext));
              }
              for (auto t : loop.getResultTypes()) {
                if (auto st = mlir::dyn_cast<mlir::ShapedType>(t))
                  carryWords += lanes * (st.getElementTypeBitWidth() / 32.0);
                else
                  carryWords += t.getIntOrFloatBitWidth() / 32.0;
              }
              loop.walk([&](mlir::Operation *v) {
                if (v->getName().stripDialect() == "slice_read") {
                  ++independentLoads;
                  double elemWords =
                      mlir::cast<mlir::ShapedType>(v->getResult(0).getType())
                          .getElementTypeBitWidth() /
                      32.0;
                  wordsPerStep += lanes * elemWords;
                } else if (auto load = mlir::dyn_cast<mlir::memref::LoadOp>(v)) {
                  ++independentLoads;
                  double elemBits = load.getType().getIntOrFloatBitWidth();
                  wordsPerStep += elemBits / 32.0;
                  if (lanes == 1 && innerOwner) {
                    if (auto view = mlir::dyn_cast<mlir::BlockArgument>(
                            load.getMemRef());
                        view && view.getOwner() == &fnOp.front()) {
                      for (auto [ax, idx] :
                           llvm::enumerate(load.getIndices())) {
                        if (idx != innerOwner)
                          continue;
                        auto stride =
                            f->axisStride(op, view.getArgNumber(), ax);
                        if (!stride) {
                          llvm::consumeError(stride.takeError());
                          continue;
                        }
                        double strideBytes =
                            std::abs(*stride) * (elemBits / 8.0);
                        if (strideBytes > 0)
                          maxOwnerCoalesce = std::max(
                              maxOwnerCoalesce,
                              std::max(1.0, 32.0 / strideBytes));
                      }
                    }
                  }
                }
              });
            }
            double live = w * (carryWords + span * wordsPerStep);
            double sms = std::max<double>(1.0, f->participants);
            double residentPerSm = std::clamp(
                std::floor(double(issue) /
                           std::max<double>(1.0, double(w) * lanes)),
                1.0, 4.0);
            double concurrentCtas = std::max<double>(1.0, sms * residentPerSm);
            waves = std::ceil(blocks / concurrentCtas);
            e.terms["issue_waves"] = {waves, "count"};
            double targetCtas = std::min<double>(double(n), sms);
            double activeCtas = std::min<double>(blocks, sms);
            double smUnderutil = targetCtas / std::max<double>(1.0, activeCtas);
            double coalescedOwners =
                std::min<double>(double(w), maxOwnerCoalesce);
            double sectorPenalty =
                lanes == 1 ? (maxOwnerCoalesce / coalescedOwners) : 1.0;
            double effectiveSteps =
                (hasPrefixCandidate && choice.getMode() == OwnerMode::Direct &&
                 w == 1)
                    ? 1.0
                    : (hasPrefixCandidate ? loopSteps : (loopSteps / 16.0));
            // Model serial loop latency, concurrent narrow-CTA residency per
            // SM, and SM underutilization when widening owners drops CTAs below
            // SM count.
            dependency = effectiveSteps * smUnderutil * sectorPenalty *
                         (1.0 + independentLoads / span) *
                         (1.0 + std::max(0., live - 6144.) / 2048.);
            e.terms["grouped_read_elements"] = {live, "count"};
          }
          double readCost = 0;
          if (auto r = intentdsl::block::sharedReads(op, *f)) {
            bool innerUniform =
                w > 1 &&
                r->axis + 1 ==
                    op->getRegion(0).front().getNumArguments() &&
                r->group % w == 0;
            auto shared = isSharedMode || isMatrixFold || innerUniform;
            for (auto *load : r->slices) {
              auto loop = load->getParentOfType<mlir::scf::ForOp>();
              if (loop && loop->hasAttr("kir.reassociate") && sweepBytesPerOwner)
                continue;
              auto v = load->getResult(0);
              auto axis = intentdsl::kir::memberAxis(v);
              const auto *shape = f->shapeOf(axis->first);
              auto bytes = (*shape)[axis->second].getAsInteger().value() *
                           mlir::cast<mlir::ShapedType>(v.getType())
                               .getElementTypeBitWidth() /
                           8.;
              auto bound =
                  loop.getUpperBound().getDefiningOp<mlir::memref::DimOp>();
              if (bound && bound.getConstantIndex())
                bytes *=
                    (*f->shapeOf(bound.getSource()))[*bound.getConstantIndex()]
                        .getAsInteger()
                        .value();
              readCost += bytes * (shared ? blocks : n);
            }
            e.terms["group_input_bytes"] = {readCost, "B"};
          }
          double waveSetup = 0;
          auto memory = choice.getMode();
          auto mapInfo =
              intentdsl::block::transposedMapInfo(*op, ctx.target);
          if (mapInfo &&
              (memory == OwnerMode::TiledMap || memory == OwnerMode::Direct)) {
            int64_t warpW =
                caps && caps->warpSize > 0 ? caps->warpSize : 32;
            int64_t stripW =
                memory == OwnerMode::TiledMap
                    ? choice.getSpan().getInt()
                    : std::max<int64_t>(16, 512 / std::max<int64_t>(1, w));
            int64_t split =
                memory == OwnerMode::TiledMap
                    ? llvm::divideCeil(mapInfo->extent, stripW)
                    : 1;
            double totalBlocks = blocks * double(split);
            double serialSteps =
                memory == OwnerMode::TiledMap
                    ? 1.0
                    : std::ceil(double(mapInfo->extent) / double(stripW));
            double sms = std::max<double>(1.0, f->participants);
            double tileElems = double(w) * double(stripW);
            double residentPerSm = std::clamp(
                std::floor(2048.0 / std::max(128.0, tileElems)), 1.0, 4.0);
            double concurrentBlocks = std::max(1.0, sms * residentPerSm);
            waves = std::ceil(totalBlocks / concurrentBlocks);
            issueGroups =
                std::ceil(tileElems / std::max<double>(1, issue));
            e.terms["independent_blocks"] = {totalBlocks, "count"};
            e.terms["issue_waves"] = {waves, "count"};
            e.terms["member_issue_groups"] = {issueGroups, "count"};
            double activeSms = std::min(totalBlocks, sms);
            double ownerSector =
                32.0 / std::min(32.0, double(w) * mapInfo->minElemBytes);
            double memberSector =
                32.0 / std::min(32.0, double(stripW) * mapInfo->minElemBytes);
            double warpCoalesce = std::pow(
                std::max(1.0, double(warpW) / double(w)) *
                    std::max(1.0, double(warpW) / double(stripW)),
                1.25);
            dependency = (totalBlocks * serialSteps /
                          std::max(1.0, waves * activeSms)) *
                         warpCoalesce;
            waveSetup = 0.2 * waves;
            readCost = double(n) * double(mapInfo->extent) *
                       mapInfo->bytesPerPoint * 0.5 *
                       (ownerSector + memberSector);
            panelBytes = 0;
          }
          int64_t foldExtent = intentdsl::block::atomicFoldExtent(op);
          if (memory == OwnerMode::ScatterFold || (foldExtent && memory == OwnerMode::Direct)) {
            auto splitAttr = choice.getSplit();
            int64_t split = splitAttr ? splitAttr.getInt() : 1;
            double totalBlocks = blocks * double(split);
            double residentPerSm =
                std::clamp(1024.0 / std::max<int64_t>(32, w), 2.0, 8.0);
            double concurrentBlocks = std::max<double>(
                1.0, std::max<int64_t>(1, f->participants) * residentPerSm);
            waves = std::ceil(totalBlocks / concurrentBlocks);
            e.terms["independent_blocks"] = {totalBlocks, "count"};
            e.terms["issue_waves"] = {waves, "count"};
            double itemsPerCta =
                std::ceil(double(std::max<int64_t>(1, foldExtent)) /
                          double(split));
            double panelN = (w >= 16 && foldExtent >= 32) ? 8.0 : 1.0;
            double stepsPerCta = std::ceil(itemsPerCta / panelN);
            double activeSlots = std::min<double>(totalBlocks, concurrentBlocks);
            double smUnderutil = concurrentBlocks / activeSlots;
            double sectorPenalty =
                32.0 / std::min<double>(32.0, double(w) * 4.0);
            dependency = stepsPerCta * smUnderutil * sectorPenalty;
            waveSetup = 0.8 * waves;
            double atomicBytes =
                double(foldExtent) *
                (double(n) * 4.0 * sectorPenalty * 2.0 + 4.0 * blocks);
            readCost += atomicBytes;
            panelBytes = 0;
          }
          if (!mapInfo && !span && choice.getMode() == OwnerMode::Direct) {
            if (anyPartitionedSegments && w > 1) {
              double segSector = std::clamp(
                  std::max(1.0, maxExpectedVisits) * 4.0 / 32.0, 1.0, 8.0);
              dependency *= 1.5 * segSector;
              panelBytes *= segSector;
            }
            auto fnOp = op->getParentOfType<mlir::func::FuncOp>();
            if (auto width = intentdsl::block::projectedRowStripWidth(*op, w, ctx.target);
                width && *width) {
              auto extent = intentdsl::block::projectedRowFoldExtent(*op);
              auto panels = llvm::divideCeil(*extent, *width);
              dependency *= panels;
              e.terms["row_member_panels"] = {double(panels), "count"};
            }
            auto memberLoops = op->getRegion(0).front().getOps<mlir::scf::ForOp>();
            if (caps && llvm::hasSingleElement(memberLoops)) {
              auto loop = *memberLoops.begin();
              auto extent = mlir::getConstantIntValue(loop.getUpperBound());
              if (extent && *extent > 0 &&
                  intentdsl::block::preferMemberCountStrip(loop, *caps)) {
                // A bin vector is resident per owner. The member-strip
                // lowering requires one owner for a histogram carry.
                int64_t width = caps->nativeTileHistogram
                                    ? caps->histogramPanelWidth
                                    : caps->minHistogramPanelWidth;
                auto panels = llvm::divideCeil(
                    *extent, w == 1 ? std::max<int64_t>(1, width) : 1);
                dependency *= panels;
                e.terms["indexed_count_panels"] = {double(panels), "count"};
              }
            }
            if (!op->hasAttr("block.row_projection") &&
                llvm::hasSingleElement(memberLoops)) {
              auto loop = *memberLoops.begin();
              auto extent = intentdsl::block::orderedStaticLoopExtent(loop, fnOp, f);
              if (!loop.getNumResults() && extent && *extent > 1 &&
                  mlir::matchPattern(loop.getLowerBound(), mlir::m_Zero()) &&
                  mlir::matchPattern(loop.getStep(), mlir::m_One()) &&
                  llvm::any_of(loop.getBody()->getOps<mlir::memref::StoreOp>(),
                               [&](mlir::memref::StoreOp store) {
                                 return !store.getIndices().empty() &&
                                        store.getIndices().back() ==
                                            loop.getInductionVar();
                               })) {
                // A row publication issues all members of each packed owner.
                // Counting only owners can put the whole grid on one SM.
                double groups = std::ceil(double(w) * *extent / issue);
                dependency *= std::max(1., groups / issueGroups);
                e.terms["map_member_issue_groups"] = {groups, "count"};
              }
            }
            // Count serial member panels per owner tile. Narrower owner
            // tiles can cover the entire reduction and occupy more SMs.
            double memberSteps = 1.;
            op->walk([&](mlir::scf::ForOp loop) {
              // A nested publication exposes its serial panels when there
              // aren't enough independent blocks to occupy the device.
              auto outer = loop->getParentOfType<mlir::scf::ForOp>();
              if (!loop.getNumResults() && outer && blocks < f->participants) {
                auto extent = intentdsl::block::orderedStaticLoopExtent(loop, fnOp, f);
                auto visits = intentdsl::block::orderedStaticLoopExtent(outer, fnOp, f);
                if (!extent || *extent <= 0 || !visits || *visits <= 0)
                  return;
                if (auto strip = intentdsl::block::classifyMemberStrip(
                        fnOp, *op, w, loop, ctx.target, f))
                  memberSteps += double(*visits) *
                                 llvm::divideCeil(*extent, strip->width);
                return;
              }
              if (loop.getNumResults() != 1 ||
                  !loop.getRegionIterArgs()[0].hasOneUse() ||
                  !mlir::matchPattern(loop.getLowerBound(), mlir::m_Zero()) ||
                  !mlir::matchPattern(loop.getStep(), mlir::m_One()))
                return;
              auto *add = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp();
              if (!add ||
                  !llvm::is_contained(add->getOperands(), loop.getRegionIterArgs()[0]) ||
                  loop.getBody()->getOps<mlir::memref::LoadOp>().empty())
                return;
              auto type = loop.getResult(0).getType();
              bool integerSum =
                  type.isSignlessInteger(32) &&
                  (mlir::isa<mlir::arith::AddIOp>(add) ||
                   (add->getName().getStringRef() == "kir.map" &&
                    add->getAttrOfType<mlir::StringAttr>("opcode") == "add"));
              bool nestedFloatSum =
                  mlir::isa<mlir::FloatType>(type) &&
                  loop->getParentOfType<mlir::scf::ForOp>() &&
                  intentdsl::shared::isReorderableSum(add, loop);
              if (!integerSum && !nestedFloatSum)
                return;
              auto extent = intentdsl::block::orderedStaticLoopExtent(loop, fnOp, f);
              if (extent && *extent >= 16 &&
                  *extent <= (nestedFloatSum ? INT32_MAX : 4096)) {
                auto width = intentdsl::block::memberStripWidth(
                    loop, *op, *extent, w, ctx.target);
                if (width >= 4)
                  memberSteps += llvm::divideCeil(*extent, width);
              }
            });
            if (memberSteps > 1.) {
              auto processors = std::max<int64_t>(1, f->participants);
              auto active = std::min<double>(blocks, processors);
              dependency *= memberSteps * processors / std::max(1., active);
              e.terms["serial_member_panels"] = {memberSteps - 1., "count"};
            }
            dependency *= 1. + std::max(0., double(w) * std::max(lanes, carryLanes) /
                                                4096. -
                                                1.);
            double panelBucketSteps = 0;
            bool hasPanelBucket = false;
            for (auto loop :
                 op->getRegion(0).front().getOps<mlir::scf::ForOp>()) {
              if (loop->hasAttr("block.selection_capacity")) {
                int64_t extent = *mlir::getConstantIntValue(loop.getUpperBound());
                auto width = intentdsl::block::selectionStripWidth(loop, w);
                double slots = loop.getNumRegionIterArgs() / 2;
                if (width) {
                  auto panels = llvm::divideCeil(extent, width);
                  double rounds = slots * (1 + llvm::Log2_64(width));
                  if (panels > 1)
                    rounds += slots * (slots + 1) / 2;
                  dependency *= panels * rounds;
                  e.terms["selection_panels"] = {double(panels), "count"};
                } else {
                  dependency *= extent * slots;
                }
                continue;
              }
              if (auto extent =
                      loop->getAttrOfType<mlir::IntegerAttr>("block.expanded_carry")) {
                int64_t carryExtent = extent.getInt();
                double regBudget = (caps && caps->residentRegisters)
                                       ? double(caps->residentRegisters)
                                       : 32768.0;
                double residentPerSm = std::clamp(
                    regBudget /
                        std::max(1.0, double(w) * double(carryLanes) * 2.0),
                    1.0, 4.0);
                double sms = std::max<double>(1.0, f->participants);
                double concurrentBlocks =
                    std::max<double>(1.0, sms * residentPerSm);
                double activeCtas = std::min<double>(blocks, concurrentBlocks);
                double latencyHide = std::min<double>(
                    2.0, std::max<double>(1.0, activeCtas / sms));
                bool hasNativeGather = caps && caps->nativeTileGather;
                bool uniformExtract = caps && caps->nativeUniformColumnExtract;
                // Without native tile gather, each step reduces a full [w, K]
                // tile per CTA; fewer CTAs halve both reduction barriers and
                // shared column loads. With native gather, extra resident CTAs
                // per SM hide serial loop latency directly.
                double reduceOverhead = hasNativeGather
                                            ? (1.0 / latencyHide)
                                            : (1.0 + 4.0 / double(std::max<int64_t>(1, w))) /
                                                  std::sqrt(latencyHide);
                waves = std::ceil(blocks / sms);
                if (uniformExtract) {
                  // A uniform column extract bypasses the full-tile masked
                  // reduction. Resident blocks can overlap the serial steps,
                  // while a grid smaller than the device leaves SMs idle.
                  waves = std::ceil(blocks / concurrentBlocks);
                  reduceOverhead = 1.0 / (latencyHide * std::min(1.0, blocks / sms));
                }
                e.terms["issue_waves"] = {waves, "count"};
                dependency *=
                    std::max<double>(1.0, double(carryExtent) / 64.0) *
                    reduceOverhead;
                double sharedBatches = std::min<double>(
                    blocks,
                    hasNativeGather
                        ? std::max<double>(1.0, double(n) / 64.0)
                        : blocks);
                double coeffBytes = 0.5 * double(carryExtent) *
                                    double(carryExtent + 1) * 4.0 *
                                    sharedBatches;
                double sectorPenalty =
                    32.0 / std::min<double>(32.0, double(w) * 4.0);
                double stateBytes =
                    2.0 * double(carryExtent) * 4.0 * double(n) *
                    sectorPenalty;
                readCost += coeffBytes + stateBytes;
                continue;
              }
              auto payload = loop->getAttrOfType<mlir::IntegerAttr>("block.carry_payload");
              bool memoryAtomic = loop->hasAttr("block.memory_atomic_strip");
              if (payload || memoryAtomic || loop->hasAttr("block.prefix_candidate")) {
                auto ext = intentdsl::block::orderedStaticLoopExtent(loop, fnOp, f);
                if (ext) {
                  int64_t width = 1;
                  if (w == 1) {
                    width = intentdsl::block::memberStripWidth(loop, *op, *ext, w, ctx.target);
                    if (memoryAtomic && caps) {
                      width = std::min<int64_t>(width,
                                                std::max<int64_t>(1, caps->histogramPanelWidth));
                    } else if (payload && caps) {
                      int64_t bins = payload.getInt();
                      int64_t available = std::max<int64_t>(0, caps->residentRegisters - bins);
                      if (caps->nativeTileHistogram &&
                          loop->hasAttr("block.unit_count_carry") &&
                          !loop->hasAttr("block.prefix_candidate")) {
                        width = std::min<int64_t>(
                            width,
                            std::min<int64_t>(caps->histogramPanelWidth,
                                              std::max<int64_t>(1, available / 4)));
                      } else {
                        width = std::min<int64_t>(
                            width, llvm::bit_floor<uint64_t>(available / (2 * bins)));
                      }
                    }
                  }
                  hasPanelBucket = true;
                  panelBucketSteps += llvm::divideCeil(*ext, std::max<int64_t>(1, width));
                  continue;
                }
              }
              if (lanes == 1 && carryLanes == 1 &&
                  loop.getNumRegionIterArgs() == 0 &&
                  !intentdsl::block::classifyMemberStrip(
                      fnOp, *op, w, loop, ctx.target, f)) {
                bool hasIndirectStore = false;
                loop.walk([&](mlir::memref::StoreOp st) {
                  if (st->getParentOfType<mlir::scf::ForOp>() == loop &&
                      (st.getIndices().empty() ||
                       st.getIndices().back() != loop.getInductionVar()))
                    hasIndirectStore = true;
                });
                if (hasIndirectStore) {
                  if (auto ext = intentdsl::block::orderedStaticLoopExtent(
                          loop, fnOp, f);
                      ext && *ext >= 64) {
                    double warpsInCta = std::ceil(double(w) / 32.0);
                    double activeSm = std::min<double>(
                        blocks, std::max<int64_t>(1, f->participants));
                    double smUnderutil =
                        std::max<double>(1, f->participants) / activeSm;
                    double sectorPenalty =
                        16.0 / std::min<double>(16.0, double(w) * 4.0);
                    dependency *= warpsInCta * smUnderutil * sectorPenalty *
                                  (loop->hasAttr("kir.reassociate") || loop->hasAttr("block.scatter_fold")
                                       ? double(*ext)
                                       : double(*ext) / 64.0);
                  }
                }
              }
            }
            if (hasPanelBucket)
              dependency *= std::max<double>(1.0, panelBucketSteps);
            waveSetup = waves;
          }
          if (ctx.target.name == "triton" || ctx.target.name == "cutile") {
            if (auto splitInfo =
                    intentdsl::block::splitMappedProductInfo(*op, ctx.target)) {
              auto mt =
                  ctx.target.services.get<intentdsl::block::MatrixTarget>();
              auto bw = intentdsl::quantity(ctx, "read_1", "B/ns"),
                   wbw = intentdsl::quantity(ctx, "write_1", "B/ns"),
                   sbw = intentdsl::quantity(ctx, "read_1_shared_bw", "B/ns"),
                   swbw = intentdsl::quantity(ctx, "write_1_shared_bw", "B/ns"),
                   startup = intentdsl::quantity(ctx, "launch", "ns");
              auto [rows, cols] = splitInfo->shape.tile(w);
              bool isSplitChoice = choice.getMode() == OwnerMode::SplitRhs;
              bool isDirectProduct =
                  choice.getMode() == OwnerMode::Direct && rows > 0;
              if (mt && bw && startup && (isSplitChoice || isDirectProduct)) {
                double dramR = *bw;
                double dramW = wbw.value_or(dramR);
                double l2R = std::max(sbw.value_or(dramR), dramR);
                double l2W = std::max(swbw.value_or(dramW), dramW);
                double sms = std::max<double>(1.0, f->participants);
                double M = splitInfo->shape.m, N = splitInfo->shape.n,
                       K = splitInfo->shape.k;
                double B_packed = splitInfo->packedRhsBytes;
                double B_unpacked = K * N * splitInfo->lhsElemBytes;
                double B_lhs = M * K * splitInfo->lhsElemBytes;
                double B_out = M * N * splitInfo->outElemBytes;
                double flops = 2.0 * M * N * K;
                double smMma =
                    mt->smMmaOpsPerNs > 0.0 ? mt->smMmaOpsPerNs : 2000.0;
                CostEstimate pe;
                pe.scope = "full_call";
                if (isSplitChoice) {
                  bool isSplitLib = choice.getSplit().getInt() == 2;
                  double tm = choice.getWidth().getInt();
                  double tn = choice.getHeight().getInt();
                  double tk = choice.getSpan().getInt();
                  bool fitsL2 = mt->l2CacheBytes > 0 &&
                                B_unpacked <= 0.85 * double(mt->l2CacheBytes);
                  double stage1WriteBw = fitsL2 ? l2W : dramW;
                  double dqWriteScale = mt->splitDequantWriteScale > 0.0
                                            ? mt->splitDequantWriteScale
                                            : 1.0;
                  double dqNs = *startup + B_packed / dramR +
                                B_unpacked * dqWriteScale / stage1WriteBw;
                  double gemmNs = 0.0, jobs = 0.0;
                  if (isSplitLib) {
                    double libMma = mt->librarySmMmaOpsPerNs > 0.0
                                        ? mt->librarySmMmaOpsPerNs
                                        : smMma * 1.15;
                    double sDram =
                        (B_lhs + (fitsL2 ? 0.0 : B_unpacked)) / dramR +
                        B_out / dramW;
                    double sL2 = (B_unpacked + B_lhs) / l2R;
                    double sMma = flops / (sms * libMma);
                    gemmNs = *startup + sDram + std::max(sL2, sMma) +
                             0.25 * std::min(sL2, sMma);
                    pe.bottleneck = "split dequant + library contraction";
                  } else {
                    double mBlocks = std::ceil(M / tm);
                    double nBlocks = std::ceil(N / tn);
                    jobs = mBlocks * nBlocks;
                    double panels = std::ceil(K / tk);
                    double pWaves = std::ceil(jobs / sms);
                    double activeSms = jobs / pWaves;
                    double sDram =
                        (B_lhs + (fitsL2 ? 0.0 : B_unpacked)) / dramR +
                        B_out / dramW;
                    double sL2 =
                        (B_unpacked *
                             (1.0 + 0.25 * std::max(0.0, mBlocks - 1.0)) +
                         B_lhs) /
                        l2R;
                    double sMma = flops / (activeSms * smMma);
                    double waveBias = pWaves * panels * 16.0;
                    gemmNs = *startup + sDram + std::max(sL2, sMma) +
                             0.35 * std::min(sL2, sMma) + waveBias;
                    pe.bottleneck = "split dequant + dense contraction";
                  }
                  pe.terms["dequant_stage_ns"] = {dqNs, "ns"};
                  pe.terms["gemm_stage_ns"] = {gemmNs, "ns"};
                  pe.terms["workspace_bytes"] = {B_unpacked, "B"};
                  pe.terms["output_tiles"] = {jobs, "count"};
                  pe.timeNs = dqNs + gemmNs;
                  return pe;
                }
                double mBlocks = std::ceil(M / rows);
                double nBlocks = std::ceil(N / cols);
                double jobs = mBlocks * nBlocks;
                double panels = std::ceil(K / 32.0);
                double pWaves = std::ceil(jobs / sms);
                double activeSms = std::min(jobs, sms);
                double fMem =
                    (B_lhs + B_packed * mBlocks) / dramR + B_out / dramW;
                double fMma = flops / (activeSms * smMma);
                double fDequant = (B_unpacked * mBlocks) / (0.45 * l2R);
                double waveBias = pWaves * panels * 16.0;
                pe.bottleneck = "fused mapped-RHS contraction";
                pe.terms["operand_bytes"] = {B_lhs + B_packed * mBlocks, "B"};
                pe.terms["output_tiles"] = {jobs, "count"};
                pe.terms["contraction_steps"] = {panels, "count"};
                pe.timeNs = *startup + fMem + std::max(fMma, fDequant) +
                            0.5 * std::min(fMma, fDequant) + waveBias;
                return pe;
              }
            }
            if (auto product = intentdsl::block::mappedProductShape(*op, f)) {
              auto [rows, cols] = product->tile(w);
              bool native = choice.getMode() == OwnerMode::Direct && rows;
              auto stages = native ? product->k / 32 : product->k;
              dependency = stages;
              issueGroups = native ? 1. : std::max<double>(1, w / 32);
              if (native)
                panelBytes = double(blocks) * product->k * (rows + cols) * 2.;
              e.terms["contraction_steps"] = {double(stages), "count"};
            }
          }
          if (launch && sync)
            e.timeNs = *launch + *sync * (waves * issueGroups * dependency +
                                          waveSetup +
                                          blocks / std::max<double>(1, n));
          if (e.timeNs && readCost)
            if (auto rate = intentdsl::quantity(ctx, "read_1", "B/ns"))
              *e.timeNs += readCost / *rate;
          if (e.timeNs && panelBytes)
            if (auto rate = intentdsl::quantity(ctx, "read_1", "B/ns"))
              *e.timeNs += panelBytes / intentdsl::quantity(
                                            ctx, "read_1_shared_bw", "B/ns")
                                            .value_or(*rate) +
                           spillBytes / *rate;
          auto *matrix = ctx.target.services.get<intentdsl::block::MatrixTarget>();
          // Two independent owner CTAs let a dependent bounds load overlap
          // another CTA's matrix issue. With a short grid the cost of an
          // unoccupied issue slot is visible for the duration of its panel.
          if (e.timeNs && launch && isMatrixFold && caps && caps->panelBytes &&
              matrix &&
              op->getParentOfType<mlir::func::FuncOp>()
                      ->getAttrOfType<mlir::StringAttr>("kir.normalization") ==
                  "online-eligible") {
            bool masked = false;
            for (auto loop : reassociateLoops) {
              auto range = intentdsl::block::guardedOwnerRange(loop);
              masked |= bool(range.upper.value) || bool(range.lower.value);
            }
            if (masked) {
              double sms = std::max<int64_t>(1, f->participants);
              double m = std::max<int64_t>(16, w), k = span.getInt();
              double staging = 2. * (m + 2. * k) * lanes + 8. * m * k;
              double slots =
                  std::clamp(std::floor(caps->panelBytes / staging), 1., 2.);
              double overlap = std::min(slots, blocks / sms);
              // Limit scheduling bubbles to the fill/drain waves. A long
              // grid has many independent batches available to the device.
              double exposed = std::max(0., 2. - overlap) / waves;
              if (auto bw =
                      intentdsl::quantity(ctx, "read_1_shared_bw", "B/ns")) {
                double fill = 2. * sms * staging / *bw;
                *e.timeNs += exposed * fill;
                e.terms["bounds_panel_fill_ns"] = {exposed * fill, "ns"};
                e.terms["bounds_panel_residency"] = {overlap, "count"};
              }
            }
          }
          if (e.timeNs && isMatrixFold && matrix && matrix->simtFoldFmas > 0 &&
              op->getParentOfType<mlir::func::FuncOp>()->getAttrOfType<mlir::StringAttr>("kir.matmul_precision") != "high") {
            bool simt = false;
            for (auto loop : op->getRegion(0).front().getOps<mlir::scf::ForOp>())
              for (auto &inst : loop.getBody()->without_terminator())
                if (auto product = intentdsl::block::tileDot(mlir::dyn_cast<intentdsl::kir::OwnerLaneSum>(&inst), loop))
                  simt |= mlir::getElementTypeOrSelf(product->tokens).isF32();
            if (simt) {
              double pressure = std::max(1., std::max<int64_t>(16, w) * double(span.getInt()) *
                                             foldLanes / matrix->simtFoldFmas);
              *e.timeNs *= pressure;
              e.terms["simt_tile_pressure"] = {pressure, "ratio"};
            }
          }
          return e;
        }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
