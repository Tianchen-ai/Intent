#include "../legalize/Matrix.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/DotSemantics.h"
#include "intentdsl/levels/execution/cpu/ir/WeightExp.h"
#include "intentdsl/levels/execution/cpu/ir/NativeVectors.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include <algorithm>
#include <fstream>
#include <set>
#include <string>
#if defined(__riscv) && defined(__linux__)
#include <sched.h>
#endif

using namespace compilerinfra;
using namespace mlir;

namespace CI_UNIT_NAMESPACE {
void registerVectorPatterns(Unit &, DialectGate &);
void registerControlPatterns(Unit &, DialectGate &);
void registerHostTransferPatterns(Unit &, DialectGate &);
void registerOwnerTaskPatterns(Unit &, DialectGate &);
void registerMatrixExecutablePattern(Unit &, DialectGate &);
void registerRegisterTilePatterns(Unit &, DialectGate &);
void dialect(DialectRegistry &);
TerminalPrinter weftTerminalPrinter();
void registerWeftMatrixContracts(Unit &);
void populateWeftMatrixContracts(intentdsl::cpu::MatrixMachine &, int64_t,
                                 bool, bool, int64_t);
void publishWeftABI(OpPassManager &);
void lower(OpPassManager &, StringRef, const intentdsl::CallFacts &,
           const RecordFields &, const TargetProfile &);
LogicalResult verifyHost(ModuleOp, const TargetProfile &, StringRef);

namespace {
std::string probeHostWeftCalibration() {
#if defined(__x86_64__) || defined(_M_X64)
  return "x86";
#elif defined(__riscv)
#if defined(__linux__)
  cpu_set_t mask;
  CPU_ZERO(&mask);
  const bool hasMask = sched_getaffinity(0, sizeof(mask), &mask) == 0;
#endif
  std::ifstream in("/proc/cpuinfo");
  std::string line, curModel, curMv, curMa;
  int curProc = -1;
  std::set<std::string> keys;
  auto flush = [&]() {
    if (curProc < 0)
      return;
#if defined(__linux__)
    if (hasMask && (curProc >= CPU_SETSIZE || !CPU_ISSET(curProc, &mask))) {
      curProc = -1;
      curModel.clear();
      curMv.clear();
      curMa.clear();
      return;
    }
#endif
    std::string key = !curModel.empty() ? curModel : (curMv + "/" + curMa);
    if (!key.empty() && key != "/")
      keys.insert(std::move(key));
    curProc = -1;
    curModel.clear();
    curMv.clear();
    curMa.clear();
  };
  while (std::getline(in, line)) {
    if (llvm::StringRef(line).trim().empty()) {
      flush();
      continue;
    }
    auto pos = line.find(':');
    if (pos == std::string::npos)
      continue;
    auto k = llvm::StringRef(line.data(), pos).trim();
    auto v = llvm::StringRef(line.data() + pos + 1).trim();
    if (k == "processor") {
      int p = -1;
      if (!v.getAsInteger(10, p))
        curProc = p;
    } else if (k == "model name") {
      curModel = v.str();
    } else if (k == "mvendorid") {
      curMv = v.str();
    } else if (k == "marchid") {
      curMa = v.str();
    }
  }
  flush();
  if (keys.size() != 1)
    return "";
  const std::string &model = *keys.begin();
  if (model == "Spacemit(R) X60" || model == "0x710/0x8000000058000001")
    return "k1";
  if (model == "Spacemit(R) X100")
    return "k3-x100";
  if (model == "Spacemit(R) A100")
    return "k3-a100";
  if (model == "0x5b7/0x80000000090c0d00")
    return "sg2044";
  if (model == "0x710/0x8000000058000002")
    return "rvv-v100";
  return "";
#else
  return "";
#endif
}

bool isWeftAtLeastV02(llvm::StringRef ver) {
  if (ver.empty())
    return false;
  llvm::SmallVector<llvm::StringRef, 3> parts;
  ver.split(parts, '.');
  if (parts.size() < 2)
    return false;
  int maj = 0, min = 0;
  if (parts[0].getAsInteger(10, maj) || parts[1].getAsInteger(10, min))
    return false;
  return maj > 0 || (maj == 0 && min >= 2);
}

llvm::Expected<TargetProfile> capabilities(const llvm::json::Object &options) {
  TargetProfile p;
  if (options.empty()) {
    p.services.calibrationProfile = probeHostWeftCalibration();
    return p;
  }
  auto bits = options.getInteger("vector_bits"),
       workers = options.getInteger("workers");
  if (!bits || !workers || *workers <= 0 ||
      (*bits != 128 && *bits != 256 && *bits != 512 && *bits != 1024))
    return llvm::createStringError(
        "invalid execution group or vector capabilities");
  if (auto err = intentdsl::bindPerformance(
          p, options, "",
          options.getString("calibration").value_or("").str(), *workers))
    return std::move(err);

  bool isRvv = options.getString("arch") == "riscv64";
  if (!isRvv) {
    if (*bits >= 256)
      p.features.insert("avx2");
    if (*bits >= 512)
      p.features.insert("avx512f");
    if (options.getBoolean("grouped_i8").value_or(false) ||
        options.getBoolean("avx512_vnni").value_or(false))
      p.features.insert("avx512_vnni");
    for (StringRef feat : {"avx512_fp16", "amx_fp16", "amx_bf16", "amx_int8"})
      if (options.getBoolean(feat).value_or(false))
        p.features.insert(feat.str());

    auto weftVer = options.getString("weft_version").value_or("");
    if (options.getBoolean("weft_amx_vnni").value_or(false))
      p.features.insert("weft_amx_vnni");
    if (isWeftAtLeastV02(weftVer)) {
      p.features.insert("triton_weft_v0_2");
      if (options.getBoolean("weft_brgemm_available").value_or(false) &&
          options.getString("weft_brgemm_runtime").value_or("") == "SEQ") {
        for (StringRef dt : {"f32", "f16", "bf16", "s8"}) {
          std::string key = ("weft_brgemm_" + dt).str();
          if (options.getBoolean(key).value_or(false))
            p.features.insert(key);
        }
      }
    }
  }

  int64_t v = *bits / 32;
  int64_t vecRegs = options.getInteger("vector_registers")
                        .value_or((isRvv || *bits >= 512) ? 32 : 16);
  int64_t maxLmul8 =
      options.getInteger("max_lmul_eighths").value_or(isRvv ? 64 : 8);
  int64_t privStack =
      options.getInteger("private_stack_bytes").value_or(65536);
  bool hasZvfbfmin = options.getBoolean("zvfbfmin").value_or(false);
  if (vecRegs <= 0 || maxLmul8 <= 0 || privStack <= 0)
    return llvm::createStringError("invalid probed vector register budget");

  auto caps = std::make_shared<intentdsl::cpu::RowMachine>();
  caps->vectorBits = *bits;
  caps->legalizeScalars = [](OpPassManager &pm) {
    intentdsl::kir::legalizeElementwise(pm, intentdsl::kir::MathTarget::Weft);
    intentdsl::kir::legalizeArithmetic(pm, intentdsl::kir::MathTarget::Weft);
  };
  caps->l1CacheBytes = options.getInteger("l1_cache_bytes").value_or(0);
  caps->l2CacheBytes = options.getInteger("l2_cache_bytes").value_or(0);
  caps->panelRowSweeps = true;
  // ConvertWeftToX86::physicalType uses private arrays above 4096 elements.
  bool packedAMX = p.features.count("amx_bf16") && p.features.count("weft_amx_vnni");
  if (packedAMX || p.features.count("weft_brgemm_bf16"))
    p.features.insert("weft_native_bf16_dot");
  if (p.features.count("weft_brgemm_bf16") || packedAMX)
    caps->maxVectorElements = 4096;
  caps->orderedDotTokens = isRvv ? std::min<int64_t>(v, intentdsl::cpu::RowMachine::streamedDotTokens)
                                 : intentdsl::cpu::RowMachine::streamedDotTokens;
  caps->ownerStackBytes = privStack;
  caps->ownerRegisters = vecRegs;
  if (!isRvv) {
    // A packed contraction can cover the whole task grain. The CPU decision
    // separately checks score capacity, dot depth and shared-input bounds.
    caps->orderedMatrixOwners = packedAMX || p.features.count("weft_brgemm_bf16") ||
                                        p.features.count("weft_brgemm_f32") ||
                                        p.features.count("weft_brgemm_f16")
                                    ? 256 : 0;
    caps->separateValueProjection = true;
    caps->staticCyclicFoldTasks = true;
  }
  caps->workers = *workers;
  if (isRvv) {
    // Software f32->bf16 RNE requires (4 * groups + 1) <= vector_registers.
    int64_t maxCastGroups =
        hasZvfbfmin ? (vecRegs / 2) : std::max<int64_t>(1, (vecRegs - 1) / 4);
    int64_t maxLmulGroups = std::max<int64_t>(1, maxLmul8 / 8);
    int64_t limitGroups =
        std::min({int64_t(4), maxCastGroups, maxLmulGroups,
                  std::max<int64_t>(1, int64_t(64) / v)});
    int64_t p2Groups = 1;
    while (p2Groups * 2 <= limitGroups)
      p2Groups *= 2;
    caps->wideningPanel = p2Groups * v;
  } else {
    caps->wideningPanel = v;
  }
  caps->boundWidening = isRvv;
  // Partial transfers and masked gathers reconstruct a vector lane by lane.
  caps->scalarizesMaskedReads = isRvv;
  caps->vectorPrivateTransfers = !isRvv;
  // Reserve half the private cache for the input streams of a shared fold.
  caps->sharedFoldRowBytes = caps->l1CacheBytes / 2;
  caps->ownerVectorLanes = caps->narrowOwnerVectorLanes = isRvv ? 8 : 16;
  caps->ownerStreamGrainLimit = 65536;
  caps->rankOneOwnerSlices = true;
  caps->sharedOwnerSlices = true;
  caps->clampOwnerPrefixes = true;
  caps->unsignedOwnerCompare = caps->unorderedOwnerNE = caps->ieeeOwnerExtrema =
      true;
  caps->integerNarrowCarry = true;
  if (isRvv)
    caps->repeatedScoreOwners = std::min<int64_t>(v, vecRegs / 4);
  else if (*bits >= 256)
    caps->packedOwners = std::clamp<int64_t>(*bits / 32, 4, 16);

  auto matrix = std::make_shared<intentdsl::cpu::MatrixMachine>();
  matrix->choices = {
      {2, v, 32, v}, {4, 2 * v, 64, v}, {8, 4 * v, 128, v}, {8, 3 * v, 64, v}};
  matrix->estimate = "exits/weft::native-panels";
  populateWeftMatrixContracts(*matrix, v, isRvv, p.features.count("weft_amx_vnni"),
                              vecRegs);
  if (auto e = p.services.provide<intentdsl::cpu::MatrixMachine>(matrix))
    return e;
  if (auto e = p.services.provide<RecordFields>(std::make_shared<RecordFields>(
          RecordFields{caps->boundWidening, vecRegs, maxLmul8, hasZvfbfmin,
                       privStack})))
    return e;

  if (auto e = p.services.provide<intentdsl::cpu::RowMachine>(caps))
    return e;
  return p;
}
} // namespace

void nativePanelCost(Unit &);
void bind(Unit &u) {
  intentdsl::cpu::registerWeightExp(u);
  intentdsl::kir::registerDotSemantics(
      u, "weft", "bf16", "oneDNN BRGEMM; ATen FlashAttentionKernel.cpp",
      "native",
      "oneDNN Data Types and Floating-point Math Mode; Intel SDM TDPBF16PS and "
      "VDPBF16PS: DAZ inputs, FTZ FP32 results independent of MXCSR. RVV BF16 "
      "extension vfwmaccbf16.vv: FP32 widening FMA, IEEE subnormals.",
      "weft_native_bf16_dot");
  intentdsl::kir::registerDotSemantics(
      u, "weft", "f16", "oneDNN data types; RISC-V V widening FMA", "source",
      "FP16 widened to FP32 for accumulation; RISC-V V §13 vector "
      "floating-point instructions and vfwmacc; Intel SDM VCVTPH2PS.");
  intentdsl::kir::registerDotSemantics(
      u, "weft", "fp8", "target matrix primitive", "undocumented",
      "FP8 matrix unit on this CPU target: no documented implementation.");
  nativePanelCost(u);
  registerWeftMatrixContracts(u);
  auto addParity = [&](ParityDeclaration d) {
    u.parity.push_back({std::move(d), COMPILERINFRA_SOURCE});
  };
  addParity({"levels/execution/cpu::simd-matrix-contraction",
             "*",
             ParityStatus::Implemented,
             {"exits/weft::weft-simd-fma", "exits/weft::weft-f32-panel-fma",
              "levels/execution/cpu::contract-blocks",
              "levels/execution/cpu::matrix-partition"},
             "Weft outer_contract / packed panel FMA on x86 SIMD and RISC-V RVV"});
  addParity({"levels/execution/cpu::vendor-brgemm-contraction",
             "x86",
             ParityStatus::Implemented,
             {"exits/weft::onednn-brgemm-f32", "exits/weft::onednn-brgemm-f16",
              "exits/weft::onednn-brgemm-bf16", "exits/weft::onednn-brgemm-s8",
              "levels/execution/cpu::contract-blocks"},
             "triton-weft >= 0.2.0 oneDNN SEQ BRGeMM ukernels on x86_64"});
  addParity({"levels/execution/cpu::vendor-brgemm-contraction",
             "riscv64",
             ParityStatus::Unsupported,
             {},
             "oneDNN x86 BRGeMM microkernels target x86_64 AVX/AMX ISAs; RISC-V uses native RVV weft-simd-fma / weft-f32-panel-fma"});
  addParity({"levels/execution/cpu::vnni-int8-contraction",
             "x86",
             ParityStatus::Implemented,
             {"exits/weft::onednn-brgemm-s8", "exits/weft::weft-simd-fma",
              "levels/execution/cpu::contract-blocks"},
             "x86 VNNI/AMX-INT8 packed s8 BRGeMM with widened SIMD si32 fallback"});
  addParity({"levels/execution/cpu::vnni-int8-contraction",
             "riscv64",
             ParityStatus::Unsupported,
             {},
             "x86 AVX-512 VNNI dot4 instructions are x86_64-specific; RISC-V lowers INT8 contractions via widened RVV si32 MAC in weft-simd-fma"});
  addParity({"levels/execution/cpu::q4k-packed-contraction",
             "*",
             ParityStatus::Unsupported,
             {},
             "Software quantization is expressed via orthogonal Python author primitives"});
  addParity({"levels/execution/cpu::ordered-owner-pairing",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/cpu::shared-intervals",
              "levels/execution/cpu::ordered-owners",
              "exits/weft::weft-simd-fma"},
             "Multi-owner 2D outer_contract QK/PV panels and proven score window replay"});
  addParity({"levels/execution/cpu::row-reduction-and-scan",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/cpu::member-vectors", "exits/weft::member-vectors"},
             "Vectorized owner reductions, inclusive scan, and Welford moments"});
  addParity({"levels/execution/cpu::keyed-ticket-reservation",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/cpu::group-owners", "levels/execution/cpu::allocate"},
             "Private histogram bins and owner atomic RMW"});
  addParity({"levels/execution/cpu::tile-2d-transpose",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/cpu::member-vectors", "exits/weft::member-vectors"},
             "Register tiles with contiguous output slices"});
  addParity({"levels/execution/cpu::counter-philox-rng",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/cpu::group-owners", "levels/execution/cpu::member-vectors"},
             "10-round Philox-4x32 counter RNG"});
  addParity({"levels/execution/cpu::narrow-i32-addressing",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/cpu::narrow-address"},
             "proveNarrowAddress-verified 32-bit signed host tile offset narrowing"});
  addParity({"levels/execution/cpu::riscv-vector-execution",
             "*",
             ParityStatus::Implemented,
             {"exits/weft::weft-simd-fma", "levels/execution/cpu::allocate"},
             "Native RVV 1.0 vector/panel compilation across SG2044, RVV V100, SpacemiT K1, K3 X100, and K3 A100"});
  u.dialects = dialect;
  for (StringRef phase : {"legal", "realized", "callable"})
    u.boundaries.push_back(
        {{phase.str(),
          [phase](OpPassManager &pm, const TargetProfile &p) {
            int64_t tailVec = 1;
            if (auto *rm = p.services.get<intentdsl::cpu::RowMachine>())
              tailVec = std::max<int64_t>(1, rm->vectorBits / 32);
            if (phase == "legal")
              intentdsl::cpu::addNativeVectorLowering(
                  pm, tailVec * 32, /*lowerRegisterStrips=*/!p.features.count("v"));
            if (phase == "realized")
              intentdsl::cpu::addOwnerGroupProjection(pm, p);
            const auto *rf = p.services.get<RecordFields>();
            lower(pm, phase, *p.services.get<intentdsl::CallFacts>(), *rf,
                  p);
            if (phase == "callable")
              publishWeftABI(pm);
            return llvm::Error::success();
          },
          [phase](ModuleOp m, const TargetProfile &p) {
            return verifyHost(m, p, phase);
          }},
         COMPILERINFRA_SOURCE});
  registerVectorPatterns(u, u.boundaries[u.boundaries.size() - 2].value.gate);
  registerControlPatterns(u, u.boundaries[u.boundaries.size() - 2].value.gate);
  registerHostTransferPatterns(u, u.boundaries[u.boundaries.size() - 2].value.gate);
  registerOwnerTaskPatterns(u, u.boundaries[u.boundaries.size() - 2].value.gate);
  registerMatrixExecutablePattern(u, u.boundaries[u.boundaries.size() - 2].value.gate);
  registerRegisterTilePatterns(u, u.boundaries[u.boundaries.size() - 2].value.gate);
  ExitImplementation exit;
  exit.terminal = weftTerminalPrinter();
  exit.capabilities = capabilities;
  u.exit = Located<ExitImplementation>{std::move(exit), COMPILERINFRA_SOURCE};
}
} // namespace CI_UNIT_NAMESPACE
