#include "Target.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "llvm/Support/MathExtras.h"
#include "intentdsl/levels/execution/block/decisions/Cuda.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
llvm::Expected<TargetProfile> capabilities(const llvm::json::Object &options) {
  TargetProfile profile;
  if (auto err = intentdsl::block::bindCudaProfile(profile, options))
    return err;
  auto arch = options.getInteger("sm");
  if (!arch)
    return profile;
  if (*arch != 90 && *arch != 120)
    return llvm::createStringError("unsupported Triton GPU architecture");
  auto target = std::make_shared<intentdsl::itsrc::TritonTarget>();
  // Triton static_range expands the body in its Python frontend. Budget
  // the expanded operations: the w41 packed reductions needed up to about
  // 500 ops, with Q6 native compile already approaching one second.
  target->expandedReductionOps = 512;
  target->permitTma = options.getBoolean("allow_tma").value_or(false);
  target->scaledMma = (*arch == 90 || *arch == 120);
  if (auto err =
          profile.services.provide<intentdsl::itsrc::TritonTarget>(target))
    return std::move(err);
  auto caps = std::make_shared<intentdsl::RowCapacity>();
  caps->onlineRowReductions = true;
  caps->maxColumnPanel = 256;
  caps->maxKeyPanel = 8192;
  caps->binary64RowReductions = true;
  caps->globalAtomicBins=true;
  auto matrix = intentdsl::block::cudaMatrixTarget(
      "exits/triton", options,
      intentdsl::block::MatrixTarget::ScaledAccess::MaskedTiles,
      target->scaledMma, intentdsl::itsrc::matrixOperands.mixedMX);
  matrix->globalTransfer =
      intentdsl::block::MatrixTarget::GlobalTransfer::Descriptor;
  matrix->allowTensorMemory = target->permitTma;
  matrix->flatRecordBitPlanes = true;
  matrix->flatSplitDequant = (*arch != 90);
  matrix->splitDequantWriteScale = 1.0;
  matrix->smMmaOpsPerNs = (*arch == 90 ? 4500.0 : 1800.0);
  matrix->librarySmMmaOpsPerNs = (*arch == 90 ? 5500.0 : 2100.0);
  if (*arch == 90)
    matrix->tiles = {
        {2, 32, 256, R"({"num_warps":1,"num_stages":2})", "q4k_dot"},
        {4, 32, 256, R"({"num_warps":2,"num_stages":2})", "q4k_dot"},
        {8, 32, 256, R"({"num_warps":2,"num_stages":2})", "q4k_dot"},
        {16, 32, 32, R"({"num_warps":4,"num_stages":2})"},
        {32, 64, 32, R"({"num_warps":4,"num_stages":3})"},
        {32, 64, 64, R"({"num_warps":4,"num_stages":3})", "contract"},
        {64, 64, 32, R"({"num_warps":4,"num_stages":3})"},
        {64, 64, 64, R"({"num_warps":4,"num_stages":5})", "contract", 2},
        {64, 128, 64, R"({"num_warps":4,"num_stages":5})", "contract", 2},
        {64, 128, 64, R"({"num_warps":8,"num_stages":3})"},
        {64, 64, 128, R"({"num_warps":4,"num_stages":3})", "scaled_contract"},
        {64, 128, 128, R"({"num_warps":8,"num_stages":3})", "scaled_contract"},
        {128, 128, 128, R"({"num_warps":8,"num_stages":3})", "scaled_contract"},
        {128, 128, 64, R"({"num_warps":8,"num_stages":3})", "contract"},
        {128, 256, 64, R"({"num_warps":8,"num_stages":4})", "contract", 2}};
  else
    matrix->tiles = {
        {2, 32, 256, R"({"num_warps":1,"num_stages":2})", "q4k_dot"},
        {4, 32, 256, R"({"num_warps":2,"num_stages":2})", "q4k_dot"},
        {8, 32, 256, R"({"num_warps":2,"num_stages":2})", "q4k_dot"},
        {16, 32, 32, R"({"num_warps":4,"num_stages":2})"},
        {32, 64, 32, R"({"num_warps":4,"num_stages":2})"},
        {32, 64, 64, R"({"num_warps":4,"num_stages":3})", "contract"},
        {64, 64, 64, R"({"num_warps":4,"num_stages":4})", "contract", 2},
        {128, 64, 64, R"({"num_warps":8,"num_stages":4})", "contract", 2},
        {64, 64, 64, R"({"num_warps":4,"num_stages":3})"},
        {64, 128, 64, R"({"num_warps":8,"num_stages":4})", "contract", 2},
        {64, 128, 64, R"({"num_warps":8,"num_stages":2})"},
        {128, 128, 64, R"({"num_warps":8,"num_stages":3})", "contract", 2},
        {64, 64, 128, R"({"num_warps":4,"num_stages":3})", "scaled_contract"},
        {64, 128, 128, R"({"num_warps":8,"num_stages":2})", "scaled_contract"},
        {128, 128, 128, R"({"num_warps":8,"num_stages":2})", "scaled_contract"}};

  // IEEE f32 issues scalar FMAs. Keep an operand panel and its accumulator
  // fragment resident together, instead of using a deep Tensor Core tile.
  if (*arch == 120) {
    matrix->simtTileFmas = 64 * 128 * 16;
    matrix->simtFoldFmas = 64 * 32 * 128;
    // Two warps hold 64 or 128 independent accumulators per thread.
    // On the wider tile, another prefetched fragment increases register spills.
    matrix->tiles.push_back({64, 64, 16, R"({"num_warps":2,"num_stages":2})", "contract", 0,
                             intentdsl::block::simtF32Contract});
    matrix->tiles.push_back({64, 128, 16, R"({"num_warps":2,"num_stages":1})", "contract", 0,
                             intentdsl::block::simtF32Contract});
  }
  if (auto err =
          profile.services.provide<intentdsl::block::MatrixTarget>(matrix))
    return std::move(err);
  caps->storeSectorBytes = 32;
  caps->nativePrivateHistogram = true;
  caps->privateBinGranule = 1;
  caps->privateBinCapacity = options.getInteger("shared_per_block");
  caps->maxExpandedReductionLanes = 65536;
  caps->independentWidths = {32, 64, 128};
  if(auto error=caps->bind(options))return error;
  struct NativeRow {
    unsigned id, rows, warps, stages;
  };
  static constexpr NativeRow hopper[] = {{0, 1, 4, 1}, {1, 2, 8, 1}, {2, 1, 8, 1}};
  static constexpr NativeRow blackwell[] = {{0, 1, 4, 1}, {1, 2, 4, 1}, {2, 1, 8, 1}};
  auto warp = options.getInteger("warp_size"),
       threads = options.getInteger("max_threads");
  if (!warp || !threads || *warp <= 0 || *threads <= 0)
    return llvm::createStringError(
        "expected local warp size and block thread limit");
  caps->scheduledWarpWidth = unsigned(*warp);
  for (const auto &r : (*arch == 90 ? hopper : blackwell)) {
    if (r.warps > *threads / *warp)
      continue;
    std::string payload;
    llvm::raw_string_ostream os(payload);
    os << llvm::json::Value(llvm::json::Object{
        {"num_warps", int64_t(r.warps)}, {"num_stages", int64_t(r.stages)}});
    const unsigned minWideRow = unsigned(r.warps) * unsigned(*warp) * 4u;
    for(unsigned width=1; width<=8192; width*=2) {
      if (r.id == 2 && width < minWideRow)
        continue;
      unsigned rowId = r.id < 2 ? (width * 2 + r.id) : (262144u + width);
      caps->rows.push_back({rowId, r.rows, width, payload});
      if(r.id==0 && width<=128)
        for(unsigned group:{8u,16u})
          caps->rows.push_back({65536+32*width+group,group,width,payload});
    }
  }
  if(auto registers=options.getInteger("registers"))
    if(auto err=profile.services.facts.query("register_file",{*registers,"reg32","CUDA",llvm::json::Object{{"source","device properties"}}}))return err;
  int64_t exchangeW = *arch == 90 ? 64 : 32;
  int64_t residentEl = 256;
  if (auto err = profile.services.provide<intentdsl::block::OwnerMachine>(
          std::make_shared<intentdsl::block::OwnerMachine>(
              intentdsl::block::OwnerMachine{
                  128, int(residentEl),
                  options.getInteger("dynamic_shared_per_block").value_or(0),
                  32768, exchangeW,
                  *arch == 90
                      ? options.getInteger("registers").value_or(0) * 7 / 16
                      : options.getInteger("registers").value_or(0) * 3 / 8,
                  *arch == 90 ? 64 : 0, *arch == 90 ? 2 : 1, 16, true, *warp,
                  /*scatterPanelWidth=*/*arch == 90 ? 32 : 64,
                  /*histogramPanelWidth=*/residentEl * 16,
                  /*minHistogramPanelWidth=*/64,
                  /*sortPanelWidth=*/*warp * *warp, /*minimumMatrixRows=*/16,
                  /*mappedPanelProducts=*/true, /*scalarizeMaskedCAS=*/true,
                  /*atomicOwnerFolds=*/true, /*blockAtomicMemoryBins=*/false,
                  /*nativeTileHistogram=*/true})))
    return err;
  std::string cal = options.getString("calibration")
                        .value_or(*arch == 90 ? "sm90" : "sm120")
                        .str();
  if (auto err = intentdsl::bindPerformance(
          profile, options, "", cal, options.getInteger("sm_count").value_or(1)))
    return std::move(err);
  if (auto e = profile.services.provide<intentdsl::RowCapacity>(caps))
    return e;
  return profile;
}
} // namespace CI_UNIT_NAMESPACE
