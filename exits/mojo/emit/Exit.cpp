#include "intentdsl/levels/algorithm/kir/ir/DotSemantics.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/execution/cpu/ir/WeightExp.h"
#include "intentdsl/levels/execution/cpu/ir/NativeVectors.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include <algorithm>
using namespace compilerinfra;
using namespace mlir;
namespace CI_UNIT_NAMESPACE {
void registerVectorPatterns(Unit &, DialectGate &);
void registerContractionPatterns(Unit &);
void registerControlPatterns(Unit &, DialectGate &);
void registerHostTransferPatterns(Unit &, DialectGate &);
void registerEmptySuitePattern(Unit &, DialectGate &);
void registerOwnerTaskPatterns(Unit &, DialectGate &);
void registerMemoryPatterns(Unit &, DialectGate &);
void registerMatrixEpiloguePatterns(Unit &, DialectGate &);
void registerMatrixExecutablePattern(Unit &, DialectGate &);
void dialect(DialectRegistry &);
TerminalPrinter mojoTerminalPrinter();
void populateMojoMatrixContracts(intentdsl::cpu::MatrixMachine &, int64_t);
void publishABI(OpPassManager &);
LogicalResult verifyLoops(ModuleOp, const TargetProfile &, bool callable);
void realizeMatrix(OpPassManager &, const TargetProfile &);
namespace {
std::string probeHostMojoCalibration() {
#if defined(__x86_64__) || defined(_M_X64)
  return "x86";
#else
  return "";
#endif
}

llvm::Expected<TargetProfile> capabilities(const llvm::json::Object &options) {
  TargetProfile p;
  if (options.empty()) {
    p.services.calibrationProfile = probeHostMojoCalibration();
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
  if (*bits >= 256)
    p.features.insert("avx2");
  if (*bits >= 512)
    p.features.insert("avx512f");
  if (options.getBoolean("grouped_i8").value_or(false))
    p.features.insert("avx512_vnni");
  for (StringRef feat :
       {"avx512_bf16", "avx512_fp16", "amx_int8", "amx_bf16"}) {
    if (options.getBoolean(feat).value_or(false))
      p.features.insert(feat.str());
  }
  if (p.features.count("amx_bf16") || p.features.count("avx512_bf16"))
    p.features.insert("native_bf16_dot");
  if (options.getBoolean("onednn_runtime").value_or(true))
    p.features.insert("onednn_runtime");
  auto caps = std::make_shared<intentdsl::cpu::RowMachine>();
  caps->maskedContiguousLoads = true;
  caps->vectorPrivateTransfers = true;
  // The fringe loads each complete accumulator as a native SIMD[DType,D].
  caps->powerOfTwoFoldAccumulator = true;
  caps->vectorBits = *bits;
  caps->ownerVectorLanes = std::clamp<int64_t>(*bits / 32, 8, 16);
  caps->narrowOwnerVectorLanes = *bits >= 512 ? 32 : caps->ownerVectorLanes;
  caps->windowUnrollBudget = 512;
  caps->legalizeScalars = [](OpPassManager &pm) {
    intentdsl::kir::legalizeElementwise(pm, intentdsl::kir::MathTarget::Mojo);
    intentdsl::kir::legalizeArithmetic(pm, intentdsl::kir::MathTarget::Mojo);
  };
  // The x86-64 AVX-512 encoding addresses 32 vector registers, AVX2 16.
  caps->ownerRegisters = *bits == 512 ? 32 : *bits == 256 ? 16 : 0;
  caps->l1CacheBytes = options.getInteger("l1_cache_bytes").value_or(0);
  caps->l2CacheBytes = options.getInteger("l2_cache_bytes").value_or(0);
  // Reserve half the private cache for the input streams of a shared fold.
  caps->sharedFoldRowBytes = caps->l1CacheBytes / 2;
  caps->packedOwners = std::clamp<int64_t>(*bits / 32, 4, 16);
  // BRGEMM accepts multiple register rows in one task. The shared CPU
  // decision checks owner divisibility and the resident score window.
  caps->orderedMatrixOwners = p.features.count("avx512f") || p.features.count("avx2")
                                  ? 256 : 0;
  // The wide replay loop groups 16-lane chunks in pairs and stages
  // values larger than a single 32-element register block.
  caps->orderedValueMinColumns = 64;
  caps->materializeMatrixScores = true;
  caps->separateValueProjection = true;
  caps->staticCyclicFoldTasks = true;
  caps->orderedValueColumnMultiple = 32;
  caps->handlesPanelTails = true;
  caps->workers = *workers;
  int64_t v = *bits / 32;
  auto matrix = std::make_shared<intentdsl::cpu::MatrixMachine>();
  if (*bits == 512 && options.getBoolean("grouped_i8").value_or(false))
    matrix->integerPacking = "signed-dot4-panels";
  matrix->choices = {{2, v, 32, v},
                     {4, 2 * v, 64, v},
                     {8, 2 * v, 64, v},
                     {8, 4 * v, 64, v},
                     {8, 3 * v, 128, v},
                     {12, 2 * v, 128, v}};
  matrix->estimate = "exits/mojo::register-block";
  populateMojoMatrixContracts(*matrix, v);
  if (auto e = p.services.provide<intentdsl::cpu::MatrixMachine>(matrix))
    return e;
  if (auto e = p.services.provide<intentdsl::cpu::RowMachine>(caps))
    return e;
  return p;
}
} // namespace
void registerBlockCost(Unit &);
void registerOneDNN(Unit &);
void registerMatrixContracts(Unit &);
void bind(Unit &u) {
  intentdsl::cpu::registerWeightExp(u);
  intentdsl::kir::registerDotSemantics(
      u, "mojo", "oneDNN BRGEMM / AVX-512 BF16; ATen CPU FlashAttentionKernel.cpp",
      "native",
      "oneDNN Data Types and Floating-point Math Mode; Intel SDM TDPBF16PS and "
      "VDPBF16PS: DAZ inputs, FTZ FP32 results independent of MXCSR. RVV BF16 "
      "extension vfwmaccbf16.vv: FP32 widening FMA, IEEE subnormals.",
      "native_bf16_dot");
  intentdsl::kir::registerDotSemantics(
      u, "mojo", "f16", "oneDNN data types; RISC-V V widening FMA", "source",
      "FP16 widened to FP32 for accumulation; RISC-V V §13 vector "
      "floating-point instructions and vfwmacc; Intel SDM VCVTPH2PS.");
  intentdsl::kir::registerDotSemantics(
      u, "mojo", "fp8", "target matrix primitive", "undocumented",
      "FP8 matrix unit on this CPU target: no documented implementation.");
  registerBlockCost(u);
  registerOneDNN(u);
  registerMatrixContracts(u);
  auto addParity = [&](ParityDeclaration d) {
    u.parity.push_back({std::move(d), COMPILERINFRA_SOURCE});
  };
  addParity({"levels/execution/cpu::simd-matrix-contraction",
             "x86",
             ParityStatus::Implemented,
             {"exits/mojo::simd-fma", "levels/execution/cpu::contract-blocks",
              "levels/execution/cpu::matrix-partition"},
             "Register-blocked Mojo SIMD FMA and host-packed panel contraction"});
  addParity({"levels/execution/cpu::vendor-brgemm-contraction",
             "x86",
             ParityStatus::Implemented,
             {"exits/mojo::onednn-brgemm-f32", "exits/mojo::onednn-brgemm-f16",
              "exits/mojo::onednn-brgemm-bf16", "exits/mojo::onednn-brgemm-s8",
              "levels/execution/cpu::contract-blocks"},
             "oneDNN 3.13+ BRGeMM / AMX / VNNI ukernel contraction"});
  addParity({"levels/execution/cpu::vnni-int8-contraction",
             "x86",
             ParityStatus::Implemented,
             {"exits/mojo::vnni-dot4", "exits/mojo::onednn-brgemm-s8",
              "levels/execution/cpu::contract-blocks"},
             "AVX-512 VNNI vpdpbusd signed-dot4 and AMX-INT8 BRGeMM contraction"});
  addParity({"levels/execution/cpu::q4k-packed-contraction",
             "x86",
             ParityStatus::Unsupported,
             {},
             "Software quantization is expressed via orthogonal Python author primitives"});
  addParity({"levels/execution/cpu::ordered-owner-pairing",
             "x86",
             ParityStatus::Implemented,
             {"exits/mojo::simd-reduce-16x16",
              "levels/execution/cpu::shared-intervals",
              "levels/execution/cpu::ordered-owners"},
             "16-owner BRGeMM/SIMD QK/PV pairing, proven score replay, and SIMD inner-loop reduction"});
  addParity({"levels/execution/cpu::row-reduction-and-scan",
             "x86",
             ParityStatus::Implemented,
             {"levels/execution/cpu::member-vectors", "exits/mojo::member-vectors"},
             "Vectorized owner reductions, inclusive scan, and Welford moments"});
  addParity({"levels/execution/cpu::keyed-ticket-reservation",
             "x86",
             ParityStatus::Implemented,
             {"levels/execution/cpu::group-owners", "levels/execution/cpu::allocate"},
             "Private histogram bins and owner atomic RMW"});
  addParity({"levels/execution/cpu::tile-2d-transpose",
             "x86",
             ParityStatus::Implemented,
             {"levels/execution/cpu::member-vectors", "exits/mojo::member-vectors"},
             "Register tiles with contiguous output slices"});
  addParity({"levels/execution/cpu::counter-philox-rng",
             "x86",
             ParityStatus::Implemented,
             {"levels/execution/cpu::group-owners", "levels/execution/cpu::member-vectors"},
             "10-round Philox-4x32 counter RNG"});
  addParity({"levels/execution/cpu::narrow-i32-addressing",
             "x86",
             ParityStatus::Implemented,
             {"levels/execution/cpu::narrow-address"},
             "proveNarrowAddress-backed 32-bit signed coordinate and offset narrowing"});
  addParity({"levels/execution/cpu::riscv-vector-execution",
             "riscv64",
             ParityStatus::Unsupported,
             {},
             "Modular Mojo compiler toolchain only targets x86_64/aarch64; RISC-V RVV targets are served by exits/weft"});
  u.dialects = dialect;
  for (StringRef phase : {"legal", "realized", "callable"})
    u.boundaries.push_back(
        {{phase.str(),
          [phase](OpPassManager &pm, const TargetProfile &p) {
            auto *caps = p.services.get<intentdsl::cpu::RowMachine>();
            if (phase == "legal" && caps) {
              // A CPU checkpoint can precede explicit score panel formation.
              intentdsl::cpu::addOrderedProjections(pm, p, /*resume=*/true);
              intentdsl::cpu::addNativeVectorLowering(pm, caps->vectorBits,
                                                      /*lowerRegisterStrips=*/true);
              intentdsl::cpu::addOwnerGroupSchedule(pm, caps->vectorBits);
            }
            if (phase == "callable")
              publishABI(pm);
            if (phase == "realized" && caps) {
              intentdsl::cpu::addOwnerGroupProjection(pm, p);
              realizeMatrix(pm, p);
            }
            return llvm::Error::success();
          },
          [phase](ModuleOp m, const TargetProfile &p) {
            if (phase == "legal")
              return intentdsl::cpu::verifyTask(m, p, "private-values");
            return verifyLoops(m, p, phase == "callable");
          }},
         COMPILERINFRA_SOURCE});
  registerVectorPatterns(u, u.boundaries[u.boundaries.size() - 2].value.gate);
  registerContractionPatterns(u);
  registerControlPatterns(u, u.boundaries[u.boundaries.size() - 2].value.gate);
  registerHostTransferPatterns(u, u.boundaries[u.boundaries.size() - 2].value.gate);
  registerOwnerTaskPatterns(u, u.boundaries[u.boundaries.size() - 2].value.gate);
  registerMemoryPatterns(u, u.boundaries[u.boundaries.size() - 2].value.gate);
  registerMatrixEpiloguePatterns(u, u.boundaries[u.boundaries.size() - 2].value.gate);
  registerMatrixExecutablePattern(u, u.boundaries[u.boundaries.size() - 2].value.gate);
  registerEmptySuitePattern(u, u.boundaries.back().value.gate);
  ExitImplementation exit;
  exit.terminal = mojoTerminalPrinter();
  exit.capabilities = capabilities;
  u.exit = Located<ExitImplementation>{std::move(exit), COMPILERINFRA_SOURCE};
}
} // namespace CI_UNIT_NAMESPACE
