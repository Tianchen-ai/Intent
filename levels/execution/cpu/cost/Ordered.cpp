#include "intentdsl/levels/execution/cpu/ir/OwnerChoice.h"
#include "intentdsl/levels/execution/cpu/ir/FoldProducts.h"
#include "intentdsl/levels/structured/shared/ir/GuardedRange.h"
#include "intentdsl/levels/execution/cpu/cost/PanelLayout.h"
#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include <numeric>

namespace intentdsl::cpu {
int64_t orderedPackedScoreDepth(const RowMachine &machine, int64_t rows,
                                int64_t columns, int64_t depth,
                                int64_t registerDepth) {
  int64_t lanes = machine.vectorBits / 32;
  if (depth <= registerDepth || !lanes || columns % lanes || depth % lanes)
    return registerDepth;
  // Budget the narrow inputs, widened Q and packed K, input validity, and
  // the live score tile. A full-depth panel reuses Q across key strips.
  int64_t live = (rows + columns) * depth * (2 + 4 + 1) +
                 rows * columns * (4 + 1);
  return live <= std::min(machine.ownerStackBytes, machine.l1CacheBytes)
             ? depth : registerDepth;
}

bool fitsHorizontalStrip(const RowMachine &machine, int64_t rows,
                         int64_t scores, int64_t columns, int64_t depth) {
  // A horizontal dot retains its two full-depth input rows alongside the
  // score rows and output carries. If they do not fit together, keep the
  // shared traversal that reduces one key row at a time.
  int64_t lanes = machine.vectorBits / 32;
  int64_t live = orderedRegisterUse(machine, rows, scores, columns, true) +
                 2 * (llvm::divideCeil(depth, lanes) - 1);
  return live <= machine.ownerRegisters;
}

bool preferFiniteValuePrefix(const RowMachine &machine, int64_t owners,
                             int64_t batch, int64_t keys, int64_t columns,
                             int64_t elements) {
  int64_t tile = machine.orderedDotTokens;
  if (!machine.panelRowSweeps || tile <= 0 || keys % tile ||
      keys % batch || batch > tile || keys <= tile)
    return false;
  // For an inclusive owner prefix, round the last shared key up to a
  // packet. Compare the traffic avoided in private cache with one scan
  // of the entire source plane at memory bandwidth.
  double savedElements =
      double(owners) / batch * ((keys - tile) / 2.) * columns;
  double savedBytes = savedElements * sizeof(uint16_t);
  double scanBytes = double(elements) * sizeof(uint16_t);
  return savedBytes > 4. * scanBytes + machine.l1CacheBytes;
}

int64_t orderedRegisterUse(const RowMachine &machine, int64_t rows,
                           int64_t scores, int64_t values, bool widen) {
  int64_t lanes = std::max<int64_t>(1, machine.vectorBits / 32);
  // Keep registers available for the broadcast, the two input packets,
  // widening inputs, and mask/pointwise intermediates.
  int64_t temporary = 1 + 2 + (widen ? 2 : 0) + 3;
  return rows * (llvm::divideCeil(scores, lanes) +
                 llvm::divideCeil(values, lanes)) +
         temporary;
}

int64_t orderedRegisterValueWidth(const RowMachine &machine, int64_t rows,
                                  int64_t scores, int64_t columns, bool widen) {
  if (!rows || !columns || !machine.ownerRegisters ||
      orderedRegisterUse(machine, rows, scores, columns, widen) <=
          machine.ownerRegisters)
    return columns;
  int64_t lanes = std::max<int64_t>(1, machine.vectorBits / 32);
  int64_t free = machine.ownerRegisters -
                 orderedRegisterUse(machine, rows, scores, 0, widen);
  int64_t packets = llvm::bit_floor(uint64_t(std::max<int64_t>(1, free / rows)));
  int64_t width = std::gcd(columns, packets * lanes);
  return width >= lanes ? width : columns;
}

int64_t orderedReplayTokens(const RowMachine &machine, int64_t rows,
                            int64_t tokens, int64_t keys, int64_t columns,
                            int64_t width) {
  if (tokens <= 0 || width <= 0 || width >= columns)
    return tokens;
  int64_t replay = 2 * tokens;
  int64_t cache = std::min(machine.ownerStackBytes, machine.l1CacheBytes);
  int64_t output = rows * columns * sizeof(float);
  int64_t tile = replay * (rows + width) * (sizeof(float) + sizeof(uint16_t));
  // For a weight window larger than L1, load and store the private output
  // once per pair of strips if the working set fits both cache and registers.
  if (keys % replay == 0 &&
      double(keys) * rows * sizeof(float) + output > cache &&
      output + tile <= cache &&
      orderedRegisterUse(machine, rows, 0, width, /*widen=*/true) + 2 <=
          machine.ownerRegisters)
    return replay;
  return tokens;
}

bool preferOutputVectorizedDot(const OrderedDotPanel &panel,
                               const RowMachine &machine, int64_t rows,
                               int64_t outputs) {
  int64_t lanes = machine.vectorBits / 32;
  if (lanes <= 1 || outputs < lanes || outputs > panel.tokens)
    return false;
  int64_t resultVectors = llvm::divideCeil(outputs, lanes);
  if (orderedRegisterUse(machine, rows, outputs, 0, !panel.element.isF32()) >
      machine.ownerRegisters)
    return false;
  int64_t inputVectors = llvm::divideCeil(panel.depth, lanes);
  auto reduce = llvm::Log2_64_Ceil(lanes);
  // The output-axis path transposes the shared operand once per panel.
  // Count its interleave operations and one RHS vector read at each K.
  double horizontal = double(rows) * outputs * (2 * inputVectors + reduce);
  double outer = double(rows + 1) * resultVectors * panel.depth +
                 2. * outputs * inputVectors * reduce;
  return outer < horizontal;
}
} // namespace intentdsl::cpu

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
namespace {
// Packing owners into SIMD lanes can turn a contiguous reduction stream into
// a gather. Interpolate the measured stride-1 and stride-16 FP32 read costs
// in physical bytes; following iterations can reuse the lines in private cache.
bool isReassocFp32Fold(mlir::scf::ForOp loop) {
  using namespace mlir;
  if (loop.getNumResults() != 1 || !loop.getResult(0).getType().isF32())
    return false;
  if (loop->hasAttr("kir.reassociate"))
    return true;
  auto yield = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
  if (!yield || yield.getNumOperands() != 1)
    return false;
  if (auto add = yield.getOperand(0).getDefiningOp<arith::AddFOp>())
    return bitEnumContainsAll(add.getFastmath(), arith::FastMathFlags::reassoc);
  return false;
}

double stridedAccessFraction(mlir::func::FuncOp fn, mlir::Operation &space,
                             const intentdsl::cpu::OwnerReuse &shared,
                             mlir::Value memref, mlir::ValueRange indices,
                             double element,
                             const intentdsl::CallFacts &facts) {
  using namespace mlir;
  auto slot = dyn_cast<BlockArgument>(memref);
  if (!slot || !fn || slot.getOwner() != &fn.front() ||
      slot.getArgNumber() >= facts.arguments.size() || indices.empty())
    return 0.;
  auto *view = facts.arguments[slot.getArgNumber()].getAsObject();
  auto *strides = view ? view->getArray("strides") : nullptr;
  if (!strides || strides->size() != indices.size())
    return 0.;
  double maxStride = 1.;
  for (auto [axis, idx] : llvm::enumerate(indices))
    if (!intentdsl::cpu::invariantOwnerValue(idx, space, shared))
      maxStride = std::max(
          maxStride,
          std::abs(double((*strides)[axis].getAsInteger().value_or(0))));
  return std::clamp((maxStride - 1.) * element / (15. * sizeof(float)), 0., 1.);
}

double stridedFoldBytes(mlir::scf::ForOp loop, mlir::Operation &space,
                        const intentdsl::cpu::OwnerReuse &shared,
                        const intentdsl::CallFacts &facts) {
  using namespace mlir;
  if (!isReassocFp32Fold(loop) ||
      intentdsl::cpu::detail::staticIndexValue(loop.getStep(), facts) != 1)
    return 0.;
  auto lo =
      intentdsl::cpu::detail::staticIndexValue(loop.getLowerBound(), facts);
  auto hi =
      intentdsl::cpu::detail::staticIndexValue(loop.getUpperBound(), facts);
  if (!lo || !hi || *hi <= *lo)
    return 0.;
  auto fn = loop->getParentOfType<func::FuncOp>();
  auto tripOf = [&](scf::ForOp f) -> std::optional<double> {
    auto step = intentdsl::cpu::detail::staticIndexValue(f.getStep(), facts);
    auto lb =
        intentdsl::cpu::detail::staticIndexValue(f.getLowerBound(), facts);
    auto ub =
        intentdsl::cpu::detail::staticIndexValue(f.getUpperBound(), facts);
    if (!step || *step <= 0 || !lb || !ub || *ub <= *lb)
      return std::nullopt;
    return double((*ub - *lb + *step - 1) / *step);
  };
  double bytes = 0.;
  loop.walk([&](Operation *op) {
    Value mem;
    ValueRange indices;
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      mem = load.getMemref();
      indices = load.getIndices();
    } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
      mem = store.getMemref();
      indices = store.getIndices();
    } else {
      return;
    }
    double element =
        cast<MemRefType>(mem.getType()).getElementTypeBitWidth() / 8.;
    double fraction =
        stridedAccessFraction(fn, space, shared, mem, indices, element, facts);
    if (fraction <= 0.)
      return;
    double trips = 1.;
    for (Operation *p = op->getParentOp(); p && p != &space;
         p = p->getParentOp()) {
      if (auto f = dyn_cast<scf::ForOp>(p)) {
        if (auto tr = tripOf(f))
          trips *= *tr;
        else
          return;
      }
    }
    bytes += trips * element * fraction;
  });
  return bytes;
}

// A masked maximum over token <= owner visits the prefix of the last owner
// in the batch. Each downstream matrix panel rounds that prefix to its tile.
double meanKeySpan(const intentdsl::cpu::ScoreCachePlan &panel,
                   mlir::Value owner, int64_t owners, int64_t batch,
                   int64_t tile, bool upperBoundOnly = false) {
  using namespace mlir;
  auto loop = panel.record->getParentOfType<scf::ForOp>();
  auto guard = loop ? intentdsl::shared::guardedOwnerRange(loop)
                    : intentdsl::shared::OwnerGuardRange{};
  if (owners <= 0 || owners % batch || !llvm::isPowerOf2_64(tile) ||
      !llvm::isPowerOf2_64(batch) || guard.upper.value != owner ||
      !guard.upper.inclusive || (guard.lower.value && !upperBoundOnly))
    return panel.keys;
  // Sum ceil(min(j * batch, K) / tile) over complete query batches j.
  // Group equal rounded extents instead of scanning a potentially long axis.
  int64_t groups = owners / batch;
  int64_t growing = std::min(groups, (panel.keys - 1) / batch);
  double total;
  if (batch >= tile)
    total = double(batch) * growing * (growing + 1) * .5;
  else {
    int64_t equal = tile / batch, runs = growing / equal,
            rest = growing % equal;
    total = double(tile) * (double(equal) * runs * (runs + 1) * .5 +
                            double(rest) * (runs + 1));
  }
  total += double(groups - growing) * llvm::divideCeil(panel.keys, tile) * tile;
  return total / groups;
}
} // namespace
void ownerCost(Unit &u) {
  u.costModels.push_back(
      {{"ordered-tasks", u.qualify("ordered-owners"), "18",
        [](mlir::Operation *o, const StructuralCandidate &c,
           CostContext &ctx) -> llvm::Expected<CostEstimate> {
          auto f = ctx.target.services.get<intentdsl::CallFacts>();
          auto n = intentdsl::kir::ownerCount(o, *f);
          auto cache = mlir::cast<intentdsl::cpu::OwnerChoiceAttr>(c.value);
          auto w = cache.getGrain().getInt();
          auto rm = ctx.target.services.get<intentdsl::cpu::RowMachine>();
          auto workers = rm->workers;
          double tasks = llvm::divideCeil(n, w),
                 waves = std::ceil(tasks / workers);
          CostEstimate e;
          e.scope = "full_call";
          e.bottleneck = "owner task granularity";
          e.terms["native_tasks"] = {tasks, "count"};
          e.terms["worker_waves"] = {waves, "count"};
          double launchVal =
              intentdsl::quantity(ctx, "launch", "ns").value_or(4000.);
          double rateVal = intentdsl::quantity(ctx, "vector", "FLOP/ns")
                               .value_or(std::max(1., (rm->vectorBits / 32.) *
                                                          2. * workers));
          double bwVal = intentdsl::quantity(ctx, "read_1", "B/ns")
                             .value_or(std::max(8., 8. * workers));
          double sharedReadBw = bwVal;
          if (auto fold = intentdsl::kir::columnFold(*o, *f);
              fold && intentdsl::cpu::fitsColumnFold(*fold, 2, *rm)) {
            auto partsAttr =
                cache.getColumnPartitions();
            int64_t parts = partsAttr ? partsAttr.getInt() : 1;
            auto batch = cache.getBatch();
            int64_t width = partsAttr ? n : batch ? batch.getInt() : 1;
            // With column ownership each row sweep uses one packet of a cache
            // line. Row partitions read full lines and merge private FP32 rows.
            double use =
                std::min(1., width * fold->narrowestMatrixElement / 64.);
            double active =
                std::min<double>(workers, partsAttr ? parts : tasks);
            double input = fold->readBytes(parts, llvm::divideCeil(n, width));
            double privateBytes = fold->partialBytes(parts);
            double merge =
                partsAttr
                    ? intentdsl::quantity(ctx, "sync", "ns").value_or(launchVal)
                    : 0.;
            e.timeNs = launchVal + input / (bwVal * use * active / workers) +
                       merge + (2 * privateBytes + n * sizeof(float)) / bwVal;
            fold->record(e, parts);
            e.terms["native_tasks"] = {partsAttr ? double(parts) : tasks,
                                       "count"};
            e.terms["worker_waves"] = {partsAttr ? 1. : waves, "count"};
            return e;
          }
          e.timeNs = launchVal +
                     waves * (1 + std::min(w, n)) * workers / rateVal +
                     tasks / rateVal;
          auto panel = intentdsl::cpu::reusableScores(
              o, ctx.target, intentdsl::cpu::scoreSlotLimit(*rm));
          auto shared = intentdsl::cpu::sharedInterval(o, *f, *rm);
          double keySpan = panel ? panel->keys : 1.;
          int64_t batch = cache.getBatch()
                              ? cache.getBatch().getInt()
                              : 1;
          int64_t tile =
              cache.getScoreTile()
                  ? cache.getScoreTile().getInt()
                  : rm->orderedDotTokens;
          if (panel && shared && rm->orderedDotTokens && cache &&
              cache.getWindow()) {
            auto owner = o->getRegion(0).front().getArgument(shared->axis);
            keySpan = meanKeySpan(*panel, owner, shared->extent, batch, tile);
            e.terms["mean_key_span"] = {keySpan, "count"};
          }
          if (panel) {
            bool retained =
                (cache.getScores() ||
                          (cache.getWindow() &&
                           cache.getWindow().getInt() >=
                               panel->keys));
            auto dot = shared ? intentdsl::cpu::orderedDotPanel(
                                    *o, *f, shared->axis, rm->packedOwners,
                                    /*requiresFtz=*/false)
                              : std::nullopt;
            auto value = dot ? intentdsl::cpu::orderedValuePanel(
                                   *o, *f, *dot, /*requiresFtz=*/false)
                             : std::nullopt;
            auto fn = o->getParentOfType<mlir::func::FuncOp>();
            auto weight = value ? value->weightSplat->getOperand(0) : mlir::Value{};
            if (auto extend = weight ? weight.getDefiningOp<mlir::arith::ExtFOp>()
                                     : mlir::arith::ExtFOp{})
              weight = extend.getIn();
            // The CPU online proof cannot rescale a numerator whose weight
            // was already rounded at the final center.
            bool rounded = weight && weight.getDefiningOp<mlir::arith::TruncFOp>();
            bool online = value && !value->separate && !rounded &&
                          !(cache.getEngine()) &&
                          batch <= rm->packedOwners && shared->extent % batch == 0 &&
                          fn->getAttrOfType<mlir::StringAttr>("kir.normalization") ==
                              "online-eligible";
            double scoreSpan = keySpan;
            if (online) {
              auto owner = o->getRegion(0).front().getArgument(shared->axis);
              // The runtime lower bound can shorten the score traversal further.
              // Its scalar value is unavailable at candidate selection.
              scoreSpan = meanKeySpan(*panel, owner, shared->extent, batch, 1,
                                      /*upperBoundOnly=*/true);
              e.terms["online_score_span_upper_estimate"] = {scoreSpan, "count"};
              // The streamed outer product rescales once per score strip.
              // A scalar-key traversal rescales at each authored step.
              auto strip = rm->panelRowSweeps && tile > 0 ? tile : int64_t(1);
              auto strips = std::ceil(scoreSpan / strip);
              double rescale = double(n) * strips * (1. + value->columns);
              e.terms["online_rescale_work"] = {rescale, "FLOP"};
              *e.timeNs += rescale / rateVal;
              if (rm->vectorBits > 0 && rm->ownerRegisters > 0) {
                auto lanes = std::max<int64_t>(1, rm->vectorBits / 32);
                auto widen = !dot->element.isF32();
                auto width = intentdsl::cpu::orderedRegisterValueWidth(
                    *rm, batch, strip, value->columns, widen);
                bool buffered = rm->panelRowSweeps && width < value->columns &&
                    batch * value->columns * int64_t(sizeof(float)) <=
                        std::min(rm->ownerStackBytes, rm->l1CacheBytes);
                auto live = intentdsl::cpu::orderedRegisterUse(
                    *rm, batch, strip, buffered ? width : value->columns, widen);
                auto overflow = std::max<int64_t>(0, live - rm->ownerRegisters);
                double bytes = 2. * sizeof(float) * double(n) *
                               (buffered ? value->columns * strips : 0);
                bytes += 2. * sizeof(float) * lanes * overflow *
                         double(n) / batch * scoreSpan;
                auto privateBw = intentdsl::quantity(ctx, "read_1_private_bw", "B/ns")
                                     .value_or(bwVal);
                e.terms["online_carry_registers"] = {double(live), "count"};
                e.terms["online_private_carry_bytes"] = {bytes, "B"};
                *e.timeNs += bytes / privateBw;
              }
            }
            double dots = double(n) * scoreSpan * (retained || online ? 1 : 2);
            e.terms["score_dot_products"] = {dots, "count"};
            if (retained && !online && !(cache.getEngine())) {
              double bytes = 2. * sizeof(float) * n * scoreSpan;
              auto privateBw = intentdsl::quantity(ctx, "read_1_private_bw", "B/ns")
                                   .value_or(bwVal);
              e.terms["retained_score_bytes"] = {bytes, "B"};
              *e.timeNs += bytes / privateBw;
            }
            double flop = 2. * dots * panel->depth;
            unsigned operandBytes =
                dot ? dot->element.getIntOrFloatBitWidth() / 8 : 0;
            // The vector rate includes all FP32 FMA lanes. Credit hardware
            // matrix rows only when the operand format can use a tile dot.
            bool vectorFma =
                dot && rm->orderedDotTokens &&
                (dot->element.isF32() ||
                 (dot->element.isF16() &&
                  !ctx.target.features.count("amx_fp16")));
            double matrixWidth = vectorFma ? 1 : std::min<int64_t>(batch, 16);
            // Reusing both K and V across query panels requires room for
            // both tables and the score/weight streams between contractions.
            if (value && cache.getValueWidth() &&
                !rm->orderedDotTokens && rm->l2CacheBytes) {
              double perEntry = rm->orderedDotTokens
                  ? sizeof(float) + operandBytes + 2 * sizeof(uint8_t)
                  : 2 * (sizeof(float) + operandBytes);
              double planeBytes =
                  panel->keys * double(operandBytes) * (panel->depth + value->columns);
              double workspace =
                  batch * (panel->keys * perEntry + panel->depth * operandBytes +
                           value->columns * sizeof(float));
              e.terms["prefix_reuse_distance_bytes"] = {planeBytes + workspace, "B"};
              // A plane revisited after a complete sweep is cold when its
              // reuse distance exceeds L2. Charge the reload per owner panel.
              if (planeBytes + workspace > rm->l2CacheBytes)
                *e.timeNs += (double(n) / batch) * planeBytes / bwVal;
              else
                sharedReadBw = intentdsl::quantity(ctx, "read_1_mid_bw", "B/ns").value_or(bwVal);
            }
            if (shared) {
              if (value) {
                double valueSpan = online ? scoreSpan : keySpan;
                double valueFlop = 2. * n * valueSpan * value->columns;
                e.terms["value_contraction_work"] = {valueFlop, "FLOP"};
                bool matrixPV = bool(cache.getValueWidth());
                *e.timeNs +=
                    valueFlop / ((matrixPV ? matrixWidth : 1.) * rateVal);
              }
            }
            if (cache.getEngine()) {

              int64_t tokens =
                  cache.getScoreTile().getInt();
              double tileTrips = keySpan == panel->keys
                                     ? std::ceil(keySpan / tokens)
                                     : keySpan / tokens;
              double panels = std::ceil(double(n) / batch) * tileTrips;
              double pack = panels * batch * panel->depth * operandBytes;
              // Each BRGEMM submission pays for its worker context and panel
              // preparation. Only VNNI layouts can consume a shared pair-pack.
              double sync =
                  intentdsl::quantity(ctx, "sync", "ns").value_or(launchVal);
              e.terms["brgemm_calls"] = {panels, "count"};
              e.terms["query_pack_bytes"] = {pack, "B"};
              // The streamed implementation prepares each physical B tile.
              // A reusable input in the correct layout avoids this local copy.
              if (rm->orderedDotTokens) {
                double panelTokens = tokens;
                double packedElements = panels * panelTokens * panel->depth;
                double scalarRate = rateVal / (rm->vectorBits / 32);
                if (vectorFma && rm->ownerRegisters) {
                  auto lanes = rm->vectorBits / 32;
                  auto available = rm->ownerRegisters -
                      intentdsl::cpu::orderedRegisterUse(
                          *rm, 0, 0, 0, !dot->element.isF32());
                  auto repeatedRightBytes = [&](int64_t reduced, int64_t outputs) {
                    auto packets = llvm::divideCeil(outputs, lanes);
                    auto rows = std::max<int64_t>(1, available / packets);
                    auto reloads = llvm::divideCeil(batch, rows) - 1;
                    return panels * reduced * outputs * operandBytes * reloads;
                  };
                  double bytes = repeatedRightBytes(panel->depth, tokens);
                  if (auto cols = cache.getValueWidth())
                    bytes += repeatedRightBytes(tokens, cols.getInt());
                  auto privateBw = intentdsl::quantity(ctx, "read_1_private_bw", "B/ns")
                                       .value_or(bwVal);
                  e.terms["brgemm_simd_rhs_reloads"] = {bytes, "B"};
                  *e.timeNs += bytes / privateBw;
                }
                auto packingWork = [&](mlir::Operation *read, bool transpose,
                                       double repeated, double &privateBytes) {
                  if (!value || !cache.getValueWidth())
                    return repeated;
                  auto arg =
                      mlir::cast<mlir::BlockArgument>(read->getOperand(0));
                  if (!dot->element.isBF16()) {
                    // Dense BRGEMM accepts B[K,N] directly when N is unit
                    // stride. B[N,K] still needs a local transpose per call.
                    auto *record = f->arguments[arg.getArgNumber()].getAsObject();
                    auto *strides = record ? record->getArray("strides") : nullptr;
                    if (!transpose && strides && !strides->empty() &&
                        strides->back().getAsInteger() == 1) {
                      privateBytes = 0.;
                      return 0.;
                    }
                    return repeated;
                  }
                  int64_t once = intentdsl::cpu::invocationPanelElements(
                      *o, *f, *rm, arg, tokens, batch, transpose);
                  if (!once)
                    return repeated;
                  // The BRGEMM reads a subview of the invocation's VNNI
                  // buffer. The worker does not allocate its own copy.
                  privateBytes = 0.;
                  e.terms[transpose ? "shared_key_pack_elements"
                                    : "shared_value_pack_elements"] = {
                      double(once), "count"};
                  *e.timeNs +=
                      (2. * once + repeated) * sizeof(uint16_t) / bwVal + sync;
                  return double(once);
                };
                double keyPanelBytes = panelTokens * panel->depth * operandBytes;
                if (dot)
                  packedElements = packingWork(dot->key, true, packedElements,
                                               keyPanelBytes);
                e.terms["strided_pack_elements"] = {packedElements, "count"};
                *e.timeNs += 3 * packedElements / scalarRate;
                if (auto cols = cache.getValueWidth()) {
                  // The two calls exchange accumulator scores and rounded
                  // weights through dense payload and validity arrays.
                  double scoreEntries = panels * batch * panelTokens;
                  double valueEntries = panels * panelTokens * cols.getInt();
                  double valuePanelBytes = panelTokens * cols.getInt() * operandBytes;
                  if (value)
                    valueEntries = packingWork(value->read, false, valueEntries,
                                               valuePanelBytes);
                  double packedBytes =
                      2. * scoreEntries *
                      (sizeof(float) + operandBytes + 2 * sizeof(uint8_t));
                  double gather =
                      intentdsl::quantity(ctx, "copy_gather_1_bw", "B/ns")
                          .value_or(bwVal);
                  double scatter =
                      intentdsl::quantity(ctx, "copy_scatter_1_bw", "B/ns")
                          .value_or(bwVal);
                  double outBytes = double(batch) * cols.getInt() *
                                    (sizeof(float) + sizeof(uint8_t));
                  if (rm->maxVectorElements &&
                      double(batch) * cols.getInt() > rm->maxVectorElements) {
                    // Inserting each accumulator row into an array-backed
                    // value copies the entire payload and validity array.
                    double copies = panels * batch * outBytes;
                    double read = intentdsl::quantity(ctx, "read_1_mid_bw", "B/ns")
                                      .value_or(bwVal);
                    double write = intentdsl::quantity(ctx, "write_1_mid_bw", "B/ns")
                                       .value_or(bwVal);
                    e.terms["value_array_copy_bytes"] = {2. * copies, "B"};
                    *e.timeNs += copies * (1. / read + 1. / write);
                  }
                  // The score and value projections execute in different loops.
                  double scoreLive =
                      double(batch) * panelTokens *
                          (sizeof(float) + sizeof(uint8_t)) +
                      batch * panel->depth * operandBytes + keyPanelBytes;
                  // A transformed score feeds both the maximum and the
                  // weight expression. It needs a second FP32 panel while
                  // the contraction result is still live at its producer.
                  if (dot && panel->record != dot->dot)
                    scoreLive += batch * panelTokens *
                                 (sizeof(float) + sizeof(uint8_t));
                  double valueLive =
                      outBytes +
                      double(batch) * panelTokens *
                          (operandBytes + sizeof(uint8_t)) +
                      valuePanelBytes;
                  double liveBytes = std::max(scoreLive, valueLive);
                  double spill = std::max(0., liveBytes - rm->ownerStackBytes);
                  e.terms["matrix_spill_bytes"] = {2 * panels * spill, "B"};
                  e.terms["value_vnni_pack_elements"] = {valueEntries, "count"};
                  e.terms["matrix_exchange_bytes"] = {packedBytes, "B"};
                  e.terms["matrix_tile_live_bytes"] = {liveBytes, "B"};
                  e.terms["brgemm_calls"] = {2 * panels, "count"};
                  *e.timeNs += 3 * valueEntries / scalarRate +
                               .5 * packedBytes * (1. / gather + 1. / scatter) +
                               2 * panels * spill / bwVal +
                               panels * sync * .15 / workers;
                }
              }
              double contexts = tasks;
              e.terms["brgemm_contexts"] = {contexts, "count"};
              double transition = 4 * launchVal + 2 * sync;
              *e.timeNs +=
                  flop / (matrixWidth * rateVal) + 2 * pack / bwVal +
                  (transition * contexts + panels * sync * 0.15) / workers;
            } else
              *e.timeNs += flop / rateVal;
            if (!shared)
              *e.timeNs += (retained || online ? 0. : panel->readBytes) *
                           n * panel->keys / bwVal;
          }
          if (shared) {
            bool together = cache.getMode() == intentdsl::cpu::OwnerMode::Shared;
            auto ownersPerLoad =
                together ? cache.getBatch().getInt()
                         : int64_t(1);
            double trip = keySpan;
            double stridedBytes = 0.;
            int64_t regCarryFloats = 0;
            int64_t vecLanes = std::max<int64_t>(1, rm->vectorBits / 32);
            int64_t innerVecFloats = 0;
            auto evalBound = [&](mlir::Value v) -> std::optional<int64_t> {
              if (auto cOp = v.getDefiningOp<mlir::arith::ConstantIndexOp>())
                return cOp.value();
              if (auto dOp = v.getDefiningOp<mlir::memref::DimOp>()) {
                if (auto ax = dOp.getConstantIndex()) {
                  if (auto *sh = f->shapeOf(dOp.getSource());
                      sh && *ax < sh->size())
                    return (*sh)[*ax].getAsInteger();
                }
              }
              return std::nullopt;
            };
            bool hasReassocFold = false;
            for (auto loop : o->getRegion(0).front().getOps<mlir::scf::ForOp>()) {
              if (together && !panel) {
                hasReassocFold |= isReassocFp32Fold(loop);
                stridedBytes += stridedFoldBytes(loop, *o, *shared, *f);
                loop.walk([&](mlir::scf::ForOp inner) {
                  if (!inner.getBody()->getOps<mlir::scf::ForOp>().empty() ||
                      inner.getNumResults() == 0 ||
                      evalBound(inner.getStep()) != 1)
                    return;
                  auto ilb = evalBound(inner.getLowerBound());
                  auto iub = evalBound(inner.getUpperBound());
                  if (!ilb || !iub || *iub - *ilb < vecLanes)
                    return;
                  bool intCarry = llvm::all_of(
                      inner.getResultTypes(),
                      [](mlir::Type t) { return t.isSignlessInteger(); });
                  bool fpReassoc =
                      inner->hasAttr("kir.reassociate") &&
                      llvm::all_of(inner.getResultTypes(), [](mlir::Type t) {
                        return t.isIntOrFloat();
                      });
                  if (!intCarry && !fpReassoc)
                    return;
                  int64_t ownerLoads = 0;
                  for (auto ld : inner.getBody()->getOps<mlir::memref::LoadOp>())
                    if (llvm::any_of(ld.getIndices(), [&](mlir::Value idx) {
                          return !intentdsl::cpu::invariantOwnerValue(
                              idx, *o, *shared);
                        }))
                      ++ownerLoads;
                  if (ownerLoads >= 2)
                    innerVecFloats = std::max(
                        innerVecFloats,
                        (int64_t(inner.getNumResults()) + ownerLoads) *
                            vecLanes);
                });
              }
              if (!panel) {
                auto lb = evalBound(loop.getLowerBound());
                auto ub = evalBound(loop.getUpperBound());
                if (lb && ub && *ub > *lb)
                  trip = std::max(trip, double(*ub - *lb));
              }
              for (mlir::Value init : loop.getInitArgs()) {
                if (auto rt = mlir::dyn_cast<mlir::RankedTensorType>(init.getType())) {
                  int64_t k = rt.getNumElements();
                  if (k > 0 && k < 64)
                    regCarryFloats += k;
                }
              }
            }
            if (together && !panel && hasReassocFold) {
              auto fn = o->getParentOfType<mlir::func::FuncOp>();
              for (auto store :
                   o->getRegion(0).front().getOps<mlir::memref::StoreOp>()) {
                double element =
                    mlir::cast<mlir::MemRefType>(store.getMemref().getType())
                        .getElementTypeBitWidth() /
                    8.;
                stridedBytes +=
                    element * stridedAccessFraction(fn, *o, *shared,
                                                    store.getMemref(),
                                                    store.getIndices(), element,
                                                    *f);
              }
            }
            regCarryFloats = std::max(regCarryFloats, innerVecFloats);
            auto bytes = shared->readBytes * trip * n / ownersPerLoad;
            // A fully retained window eliminates the second projection's
            // shared input loads. A partial window still replays them.
            if (together && cache.getWindow() &&
                (!panel || cache.getWindow().getInt() >=
                               panel->keys) &&
                !e.terms.count("online_rescale_work")) {
              double savedPerStep =
                  panel ? std::min(shared->readBytes, panel->readBytes)
                        : shared->readBytes * .5;
              bytes = (shared->readBytes - savedPerStep) * trip * n /
                      ownersPerLoad;
              if (!e.terms.count("retained_score_bytes"))
                bytes += 2. * sizeof(float) * trip * n;
            }
            int64_t regCapFloats = (rm->vectorBits >= 512) ? 256 : 128;
            if (together && regCarryFloats * ownersPerLoad > regCapFloats) {
              double spillBytesPerStep =
                  double(regCarryFloats * ownersPerLoad - regCapFloats) * 8.;
              bytes += spillBytesPerStep * trip * (double(n) / ownersPerLoad);
            }
            double activeWorkers =
                std::max(1.0, std::min<double>(workers, tasks));
            double effBw =
                sharedReadBw * (activeWorkers / std::max<double>(1, workers));
            e.terms["common_input_bytes_per_member"] = {bytes, "B"};
            *e.timeNs += bytes / effBw;
            if (stridedBytes > 0.) {
              auto unit = intentdsl::quantity(ctx, "read_1_private_bw", "B/ns");
              auto strided =
                  intentdsl::quantity(ctx, "read_16_private_bw", "B/ns");
              if (unit && strided && *unit > 0 && *strided > 0) {
                double traffic = n * stridedBytes * (1. - 1. / ownersPerLoad);
                e.terms["strided_owner_fold_bytes"] = {traffic, "B"};
                *e.timeNs += traffic *
                             std::max(0., 1. / *strided - 1. / *unit) *
                             workers / activeWorkers;
              }
            }
          }
          if (auto plan = intentdsl::cpu::foldProducts(
                  *o, o->getParentOfType<mlir::func::FuncOp>(), *f)) {
            auto tile = cache.getFoldTile();
            double rows = tile ? tile[0] : 1, keys = tile ? tile[1] : 1;
            double steps = plan->steps * (plan->rectangular ? 1. : 0.5);
            double calls = std::ceil(n / rows) * std::ceil(steps / keys);
            double reductions =
                plan->scores.size() + plan->loop.getNumResults();
            double edge =
                tile ? ((plan->rectangular || plan->maskedTiles)
                            ? 0.
                            : std::min(steps, (rows + keys) * 0.5))
                     : steps;
            double panelBytes =
                n * plan->depth *
                (2 * (steps - edge) * (1 / rows + 1 / keys) + 2 * edge);
            double flop = 2 * n * plan->depth * reductions;
            double width = std::min(rows, keys);
            double callCost = launchVal;
            double privateTraffic = 0.;
            if (tile && (rm->maxVectorElements || rm->materializeMatrixScores)) {
              // The array lowering exchanges score payloads and validity
              // between opaque BRGEMMs. Pointwise evaluation and narrowing
              // revisit the working set once it no longer fits private L1.
              double live = rows * keys *
                  (plan->scores.size() * (sizeof(float) + 1) +
                   plan->loop.getNumResults() * (sizeof(uint16_t) + 1));
              privateTraffic = 2 * calls * std::max(0., live - rm->l1CacheBytes);
              // The right operand is transposed/packed per rectangle; the
              // left operand is contiguous along the reduction axis.
              privateTraffic += calls * keys * plan->depth * 2 * sizeof(uint16_t);
              if (rm->ownerRegisters > 0)
                width = std::min(width, double(rm->ownerRegisters));
              callCost = intentdsl::quantity(ctx, "sync", "ns").value_or(launchVal);
              e.terms["fold_tile_transfer_bytes"] = {privateTraffic, "B"};
            }
            e.terms["panel_input_bytes"] = {panelBytes, "B"};
            e.terms["fringe_steps_per_owner"] = {edge, "count"};
            e.timeNs =
                launchVal + (panelBytes + privateTraffic) / bwVal +
                flop *
                    (edge +
                     (steps - edge) / std::max(1., width / 8.)) /
                    rateVal +
                (tile ? calls * reductions * callCost / workers : 0);
            if (tile && tasks > 0 && rm->staticCyclicFoldTasks) {
              // Contiguous owners share the same read-only row tables.
              // A new task can run on another worker and has to bring its
              // reduction operands into private cache again. A whole plane
              // also gives each task the same triangular iteration count.
              auto axis = o->getAttrOfType<mlir::DenseI64ArrayAttr>("axes")
                              .asArrayRef().back();
              auto plane = (*f->shapeOf(o->getOperands().back()))[axis]
                               .getAsInteger().value();
              double bytes = double(plan->depth) * plan->steps *
                             sizeof(uint16_t) * plan->scores.size();
              double workersPerPlane =
                  std::min<double>(workers, std::ceil(double(plane) / w));
              double handoff = double(n) / plane * (workersPerPlane - 1.);
              double refill = handoff * std::min(bytes, double(rm->l2CacheBytes));
              e.terms["fold_task_refill_bytes"] = {refill, "B"};
              *e.timeNs *= waves * workers / tasks;
              *e.timeNs += refill / bwVal + tasks * callCost / workers;
            }
          }
          return e;
        }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
