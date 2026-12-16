#include "Index.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/execution/block/decisions/Cuda.h"
namespace CI_UNIT_NAMESPACE {
llvm::Expected<compilerinfra::TargetProfile>
capabilities(const llvm::json::Object &options) {
  compilerinfra::TargetProfile profile;
  if (auto err = intentdsl::block::bindCudaProfile(profile, options))
    return err;
  // tileiras expands nested ranges once their bounds become Python
  // literals. This was observed compiling group_norm_backward tail3
  // (>300 s with folding, 23.9 s with the computed bound; 0d97e7c1).
  if (auto err = profile.services.provide<intentdsl::cutile::TileIRToolchain>(
          std::make_shared<intentdsl::cutile::TileIRToolchain>(
              intentdsl::cutile::TileIRToolchain{/*expandsNestedLiteralBounds=*/true})))
    return err;
  auto architecture = options.getInteger("sm");
  if (!architecture)
    return profile;
  if (options.getBoolean("device_histogram").value_or(false))
    profile.features.insert("composed-key-counts");
  if (*architecture != 90 && *architecture != 120)
    return llvm::createStringError(
        "cuTile requires SM90 or SM120 and a nonnegative bound width");
  auto bits = options.getInteger("index_bits");
  if (bits != 32 && bits != 64)
    return llvm::createStringError(
        "cuTile requires a proven array index class");
  auto indices = std::make_shared<intentdsl::cutile::ArrayIndices>();
  indices->bits = *bits;
  indices->scaledMma=*architecture>=100;
  indices->permitTma = options.getBoolean("allow_tma").value_or(false);
  int64_t warpSize = options.getInteger("warp_size").value_or(32);
  int64_t exchangeW = *architecture == 90 ? 64 : 32;
  int64_t residentEl = 256;
  if(auto registers=options.getInteger("registers"))
    if(auto err=profile.services.facts.query("register_file",{*registers,"reg32","CUDA",llvm::json::Object{{"source","device properties"}}}))return err;
  if (auto err = profile.services.provide<intentdsl::block::OwnerMachine>(
          std::make_shared<intentdsl::block::OwnerMachine>(
              intentdsl::block::OwnerMachine{
                  128, int(residentEl),
                  options.getInteger("dynamic_shared_per_block").value_or(0),
                  *architecture == 90 ? 32768 : 24576, exchangeW,
                  *architecture == 90
                      ? options.getInteger("registers").value_or(0) / 2
                      : options.getInteger("registers").value_or(0) * 3 / 8,
                  *architecture == 90 ? 64 : 0,
                  /*maxWarpgroups=*/1,
                  /*maxGroupReads=*/16,
                  /*nativeTileGather=*/false, warpSize,
                  /*scatterPanelWidth=*/64,
                  /*histogramPanelWidth=*/residentEl * 2,
                  /*minHistogramPanelWidth=*/64,
                  /*sortPanelWidth=*/warpSize * 16, /*minimumMatrixRows=*/16,
                  /*mappedPanelProducts=*/true, /*scalarizeMaskedCAS=*/false,
                  /*atomicOwnerFolds=*/true, /*blockAtomicMemoryBins=*/true,
                  /*nativeTileHistogram=*/false,
                  // cuTile's token_order_pass carries the last store token for
                  // a view across iterations and feeds it to the next gather.
                  /*orderedTileMemory=*/true,
                  /*groupedPanelReads=*/4,
                  /*nativeUniformColumnExtract=*/true})))
    return err;
  std::string cal = options.getString("calibration")
                        .value_or(*architecture == 90 ? "sm90" : "sm120")
                        .str();
  if (auto err = intentdsl::bindPerformance(
          profile, options, "", cal, options.getInteger("sm_count").value_or(1)))
    return std::move(err);
  if (auto e =
          profile.services.provide<intentdsl::cutile::ArrayIndices>(indices))
    return e;
  auto table = std::make_shared<intentdsl::RowCapacity>();
  table->onlineRowReductions = true;
  table->maxColumnPanel = 256;
  table->fixedKeyPanel = 64;
  table->storeSectorBytes = 32;
  table->globalAtomicBins=true;
  auto matrix = intentdsl::block::cudaMatrixTarget(
      "exits/cutile", options,
      intentdsl::block::MatrixTarget::ScaledAccess::CompleteArrays,
      indices->scaledMma, intentdsl::cutile::matrixOperands.mixedMX);
  matrix->globalTransfer =
      intentdsl::block::MatrixTarget::GlobalTransfer::Rectangular;
  matrix->allowTensorMemory = indices->permitTma;
  matrix->flatSplitDequant = false;
  matrix->splitDequantWriteScale = (*architecture == 90 ? 1.5 : 3.5);
  matrix->smMmaOpsPerNs = (*architecture == 90 ? 5200.0 : 1800.0);
  matrix->librarySmMmaOpsPerNs = (*architecture == 90 ? 5500.0 : 2100.0);
  if (*architecture == 90)
    matrix->tiles = {
        {2, 32, 256, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "q4k_dot"},
        {4, 32, 256, R"({"num_ctas":1,"occupancy":4,"opt_level":3})",
         "q4k_dot"},
        {8, 32, 256, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "q4k_dot"},
        {16, 32, 32, R"({"num_ctas":1,"occupancy":2,"opt_level":3})"},
        {32, 64, 32, R"({"num_ctas":1,"occupancy":2,"opt_level":3})"},
        {32, 64, 64, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "contract"},
        {64, 32, 64, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "window_contract"},
        {64, 128, 64, R"({"num_ctas":1,"occupancy":1,"opt_level":3})"},
        {128, 128, 64, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "contract"},
        {64, 64, 256, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "scaled_contract"},
        {64, 128, 128, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "scaled_contract"},
        {128, 128, 128, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "scaled_contract"},
        {32, 64, 128, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "scaled_contract"}};
  else
    matrix->tiles = {
        {2, 32, 256, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "q4k_dot"},
        {4, 32, 256, R"({"num_ctas":1,"occupancy":4,"opt_level":3})",
         "q4k_dot"},
        {8, 32, 256, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "q4k_dot"},
        {16, 32, 32, R"({"num_ctas":1,"occupancy":2,"opt_level":3})"},
        {32, 64, 64, R"({"num_ctas":1,"occupancy":2,"opt_level":3})"},
        {64, 32, 64, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "window_contract"},
        {64, 64, 64, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "contract"},
        {64, 128, 64, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "contract"},
        {128, 128, 64, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "contract", 2},
        {64, 64, 256, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "scaled_contract"},
        {64, 128, 128, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "scaled_contract"},
        {128, 128, 128, R"({"num_ctas":1,"occupancy":1,"opt_level":3})",
         "scaled_contract"},
        {32, 64, 128, R"({"num_ctas":1,"occupancy":2,"opt_level":3})",
         "scaled_contract"}};
  if (*architecture == 120 && !indices->permitTma)
    matrix->tiles.push_back({64, 64, 128,
        R"({"num_ctas":1,"occupancy":2,"opt_level":3})", "contract", 2});
  for (auto &tile : matrix->tiles) {
    auto native = llvm::json::parse(tile.native);
    if (!native)
      return native.takeError();
    tile.pipelineResidentCTAs =
        native->getAsObject()->getInteger("occupancy").value_or(1);
  }
  // IEEE f32 issues scalar FMAs. Keep an operand panel and its accumulator
  // fragment resident together, instead of using a deep Tensor Core tile.
  if (*architecture == 120) {
    matrix->simtTileFmas = 32 * 64 * 16;
    matrix->simtFoldFmas = 16 * 32 * 128;
    matrix->tiles.push_back({32, 64, 16, R"({"num_ctas":1,"occupancy":2,"opt_level":3})", "contract", 0,
                             intentdsl::block::simtF32Contract});
  }
  if (auto err =
          profile.services.provide<intentdsl::block::MatrixTarget>(matrix))
    return std::move(err);
  table->privateBinCapacity=options.getInteger("shared_per_block");
  table->rectangularProjectedRows = true;
  // Bound tileiras expansion of repeated collectives. The limit admits a
  // single streamed 4096-wide row with 16 reductions; expanding that body
  // over two rows exceeded the native compilation budget on both targets.
  table->maxExpandedReductionLanes = 65536;
  table->independentWidths = {8, 16, 32, 64, 128};
  if (auto error = table->bind(options))
    return error;
  // Wide rectangular transfers amortize a large resident tile. For generic
  // strided loads a smaller table also bounds native compile-time expansion.
  const unsigned maxWidth = indices->permitTma ? 4096 : 256;
  const unsigned warpU = unsigned(std::max<int64_t>(1, warpSize));
  const unsigned maxMultiRowElems = warpU * 32u;
  for (unsigned width = 1; width <= maxWidth; width *= 2) {
    for (unsigned rows : {1u, 2u, 8u, 16u}) {
      if (rows > 2 && width > 128)
        continue;
      llvm::SmallVector<unsigned, 2> occupancies;
      bool narrowMultiRow =
          rows == 8 && width >= warpU && rows * width <= maxMultiRowElems;
      if (*architecture == 90) {
        occupancies.push_back(2u);
        if ((rows == 1 && ((width >= 32 && width <= 256) || width >= 1024)) ||
            narrowMultiRow)
          occupancies.push_back(4u);
      } else {
        occupancies.push_back(
            rows == 1 && ((width >= 32 && width <= 256) || width >= 1024)
                ? 2u
                : std::min(rows, 2u));
        if ((rows == 1 && ((width >= 32 && width <= 256) || width >= 512)) ||
            narrowMultiRow)
          occupancies.push_back(
              (rows == 1 &&
               ((width >= 32 && width <= 256) || width >= 1024)) ||
                      narrowMultiRow
                  ? 4u
                  : 2u);
      }
      for (auto [idx, occupancy] : llvm::enumerate(occupancies)) {
        std::string rowOptions;
        llvm::raw_string_ostream(rowOptions) << llvm::json::Value(
            llvm::json::Object{
                {"num_ctas", 1}, {"occupancy", occupancy}, {"opt_level", 3}});
        auto baseId = rows <= 2 ? 2 * width + rows : 65536u + 32 * width + rows;
        auto id = idx == 0 ? baseId : 131072u + baseId;
        table->rows.push_back({id, rows, width, rowOptions});
      }
    }
  }
  if (auto e = profile.services.provide<intentdsl::RowCapacity>(table))
    return e;
  return profile;
}
} // namespace CI_UNIT_NAMESPACE
