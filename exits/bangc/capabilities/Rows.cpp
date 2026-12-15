#include "intentdsl/levels/storage/dsa/ir/ScaledPanels.h"
#include "VectorMath.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"

namespace CI_UNIT_NAMESPACE {
static bool supportsSharedDecode(mlir::Operation *domain, int64_t depth,
                                 const intentdsl::CallFacts &facts) {
  return domain->walk([&](mlir::Operation *op) {
    if (op->getName().stripDialect() != "quant_contract")
      return mlir::WalkResult::advance();
    auto *shape = facts.shapeOf(op->getOperand(0));
    if (shape && shape->size() == 3 &&
        intentdsl::dsa::sharedDecodeGroups(
            intentdsl::kir::quantFormatSpec(*op),
            (*shape)[1].getAsInteger().value_or(0), depth))
      return mlir::WalkResult::interrupt();
    return mlir::WalkResult::advance();
  }).wasInterrupted();
}

static bool supportsCooperativeDense(mlir::Operation *domain, int64_t,
                                     const intentdsl::CallFacts &) {
  return !domain->walk([](mlir::Operation *op) {
    return op->getName().stripDialect() == "contract" &&
                   intentdsl::kir::contractOffsets(*op) &&
                   !intentdsl::kir::contractRoutes(*op)
               ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
  }).wasInterrupted();
}

llvm::Expected<compilerinfra::TargetProfile>
capabilities(const llvm::json::Object &opts) {
  compilerinfra::TargetProfile profile;

  profile.services.calibrationProfile =
      opts.getString("calibration").value_or("mlu370").str();
  if (opts.empty())
    return profile;
  auto isa = opts.getInteger("isa"),
       nram = opts.getInteger("nram_bytes"),
       clusters = opts.getInteger("clusters"), cores = opts.getInteger("cores");
  if (!isa || *isa != 372 || !nram || *nram <= 0 || !clusters ||
      !cores || *clusters <= 0 || *cores <= 0)
    return llvm::createStringError(
        "BANG C requires the MLU370 CNRT ISA, local capacity and core counts");
  // cncc mtp_372 BANG C __bang_atomic_add: FP32 and I32 NRAM vector to GDRAM.
  profile.features.insert("row_atomic_add");
  // bang_device_functions_math.h enables the binary32 convolution overload on mtp_372.
  profile.features.insert("f32-panel-product");
  auto caps = std::make_shared<intentdsl::RowCapacity>();
  auto matrices=std::make_shared<intentdsl::block::MatrixTarget>();
  matrices->structured.sparsePanels=true;
  matrices->sparseFilterChannels=64;
  matrices->tiles = {{8, 64, 64, "{}"},
                     {16, 64, 128, "{}"},
                     {32, 64, 128, "{}"},
                     {64, 64, 128, "{}"},
                     {16, 64, 256, "{}", "contract"},
                     {32, 64, 256, "{}", "contract"},
                     {64, 64, 256, "{}", "contract"},
                     {128, 64, 256, "{}"},
                     {512, 512, 256, "{}", "contract", 2, supportsCooperativeDense},
                     {512, 512, 128, "{}", "scaled_contract", 1, supportsSharedDecode},
                     {64, 1, 256, "{}", "q4k_dot"},
                     {64, 64, 64, "{}", "window_contract"},
                     {32, 64, 64, "{}", "window_contract"}};
  auto wram = opts.getInteger("wram_bytes");
  matrices->structured.segmentedSlices = wram.value_or(0) > 0;
  // MatrixSelection checks adjacent expert bounds, route indexing, and
  // contraction layouts. The routed WRAM pipeline is enabled for native
  // half-width products. FP32 stays in the ordered owner program.
  matrices->structured.routedSlices = wram.value_or(0) > 0;
  matrices->structured.routedElementSupported = [](mlir::Type type) {
    return type.isF16() || type.isBF16();
  };
  if (wram.value_or(0) >= 4096) {
    caps->privateBinCapacity = *nram;
    caps->privateBinGranule = 64;
    caps->privateBinBytes =
        64; // WRAM filter bank requires a 64-byte NRAM comparison row per bin.
  }
  auto sram = opts.getInteger("sram_bytes");
  // Only admit implementations that fit physical owners (and cluster SRAM for
  // 512x512 Union4 cooperative tiles). A row-only offline profile can still
  // compile its original row programs.
  if (opts.getBoolean("cnnl_runtime").value_or(true))
    profile.features.insert("cnnl_runtime");
  matrices->estimate="exits/bangc::matrix-transfer";
  auto storage = std::make_shared<intentdsl::dsa::MatrixStorage>(
      intentdsl::dsa::MatrixStorage{wram.value_or(0),
                                    sram.value_or(0),
                                    *clusters,
                                    *cores,
                                    "exits/bangc::cnnl-matmul-f16",
                                    "exits/bangc::cnnl-matmul-ftz",
                                    "exits/bangc::cnnl-matmul-cost",
                                    {512, 512, 4, 4, 2097152},
                                    {2, 2, 64, 2}, 64});
  const auto privateBudget = std::min<int64_t>(*nram / 3 * 2, 512 * 1024);
  storage->restrictTiles(*matrices, privateBudget);
  matrices->structured.q4kRecordPanels =
      llvm::any_of(matrices->tiles, [](const intentdsl::block::MatrixTile &tile) {
        return tile.operation == "q4k_dot";
      });
  if (auto e = profile.services.provide<intentdsl::dsa::MatrixStorage>(storage))
    return e;
  if(auto e=profile.services.provide<intentdsl::block::MatrixTarget>(matrices))return e;
  if(auto error=caps->bind(opts))return error;
  caps->storeSectorBytes = 128;
  caps->streamingWidths = {128, 512, 4096};
  for (unsigned w = 1; w <= 4096; w *= 2)
    for (unsigned r : {1u, 2u, 16u, 32u, 64u}) {
      if(r>16 && w>128)continue;
      auto tasks = (*clusters) * (*cores);
      auto id=r>16 ? 1048576u+128*w+r : w*32+r;
      caps->rows.push_back({id, r, w, std::to_string(tasks)});
    }
  auto resource =
      std::make_shared<intentdsl::dsa::LocalSupply>(intentdsl::dsa::LocalSupply{
          *nram, privateBudget, 128, (*clusters) * (*cores), sizeof(float),
          true, 16, 12, 8192, "exits/bangc::cnnl-transpose",
          "exits/bangc::cnnl-softmax", "exits/bangc::cnnl-layer-norm",
          "exits/bangc::cnnl-row-cost", "exits/bangc::cnnl-gather-rows",
          approximateOpScratch, true, [](mlir::arith::CmpFPredicate pred) {
            return streamCmpfPredCode(pred, false) != 0;
          }});
  // MLU370 scheduling policy measured on long scalar folds (8e0c5d62):
  // larger persistent launches hit the CNRT watchdog. This is a work budget
  // per IPU, independent of the grid size and the length of the inner fold.
  resource->iterationsPerDispatch = 1 << 20;
  // group_div_rn stores one reciprocal per member in ys[8].
  resource->divisionGroupRows = 8;
  resource->ownerLibraryEstimator = "exits/bangc::cnnl-owner-cost";
  caps->stagedInputBudget=std::min(resource->capacity,resource->budget);
  if (auto err = profile.services.provide<intentdsl::block::OwnerMachine>(
          std::make_shared<intentdsl::block::OwnerMachine>(
              intentdsl::block::OwnerMachine{1, 0})))
    return err;
  if(auto err=intentdsl::bindPerformance(profile,opts,"exits/bangc::dma",opts.getString("calibration").value_or("").str(),*clusters * *cores))return std::move(err);
  if (auto e = profile.services.provide<intentdsl::RowCapacity>(caps))
    return e;
  if (auto e = profile.services.provide<intentdsl::dsa::LocalSupply>(resource))
    return e;
  return profile;
}
} // namespace CI_UNIT_NAMESPACE
