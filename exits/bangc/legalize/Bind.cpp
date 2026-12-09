#include "../capabilities/VectorMath.h"
#include "intentdsl/levels/storage/dsa/Dialect.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "Matrix.h"
#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/DotSemantics.h"
#include "intentdsl/levels/algorithm/kir/ir/Segment.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
using namespace mlir;
namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
llvm::Expected<TargetProfile> capabilities(const llvm::json::Object &);
namespace {
struct Legalize : PassWrapper<Legalize, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Legalize)
  unsigned phase;
  compilerinfra::TargetProfile target;
  Legalize(unsigned step, const compilerinfra::TargetProfile &p)
      : phase(step), target(p) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::bangc_src::BangcSrcDialect, intentdsl::dsa::SupplyDialect,
                    scf::SCFDialect, arith::ArithDialect>();
  }

  void runOnOperation() final {
    auto f = *getOperation().getOps<func::FuncOp>().begin();
    if (phase == 2) {
      // Lowering spells scalar SSA definitions as separate C statements.
      // CNCC's "on" permits contraction within a generated expression only.
      auto policy = f->getAttrOfType<StringAttr>("kir.fp_contract");
      getOperation()->setAttr("bangc.fp_contract", StringAttr::get(
          f.getContext(), !policy || policy == "off" ? "off" : "on"));
    }
    if(intentdsl::kir::matrixDomain(f)){
      if (phase == 2) {
        if (failed(lowerMatrixToCallable(getOperation(), target)))
          signalPassFailure();
        return;
      }
      if(failed(bindMatrix(f,phase,true,target)))signalPassFailure();
      return;
    }
    if (intentdsl::dsa::hasOwnerSchedule(f)) {
      if (phase == 2)
        stampScfCarryIds(getOperation());
      return;
    }
    if (intentdsl::kir::orderedOwners(f)) {
      if (phase == 2) {
        if (!f.front().front().hasAttr("dsa.product_tile")) {
          f.emitOpError("expected a materialized DSA owner schedule");
          signalPassFailure();
          return;
        }
        if (failed(lowerProductTileToCallable(getOperation(), target)))
          signalPassFailure();
        return;
      }
      return;
    }
    Builder b(&getContext());
    auto layout = f->getAttrOfType<DictionaryAttr>("dsa.layout");
    if (layout && layout.contains("library_impl")) {
      if (phase == 0) {
        f->setAttr("bangc.space", b.getStringAttr("external.cnnl"));
        f->setAttr("bangc.participant", b.getStringAttr("host-queue"));
        return;
      }
      if (phase == 1) {
        auto kind = layout.getAs<StringAttr>("library_kind");
        auto &call = f.front().front();
        if (!kind || call.getName().getStringRef() != "dsa.library_call") {
          f.emitError("missing dsa.library_call for external library supply");
          signalPassFailure();
          return;
        }
        call.setAttr("bangc.primitive",
                     b.getStringAttr(("cnnl_" + kind.getValue()).str()));
        return;
      }
      if (failed(lowerLibraryToCallable(getOperation())))
        signalPassFailure();
      return;
    }
    f.emitError("expected a matrix, owner, or external CNNL program");
    signalPassFailure();
  }
};
LogicalResult verify(ModuleOp m, const TargetProfile &p, unsigned stage) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return failure();
  auto fn = *funcs.begin();
  if (stage == 2 && !fn.empty() && !fn.front().empty()) {
    auto top = fn.front().front().getName().getStringRef();
    if (top == "bangc_src.matrix_program")
      return verifyCallableMatrix(m, p);
    if (top == "bangc_src.row_program")
      return verifyCallableRows(m, p);
    if (top == "bangc_src.ordered_program")
      return verifyCallableOrdered(m, p);
    return failure();
  }
  if (stage == 2)
    return failure();
  if (failed(intentdsl::dsa::verifyProgram(m, p, true)))
    return failure();
  if(intentdsl::kir::matrixDomain(fn))return bindMatrix(fn,stage,false,p);
  if (intentdsl::kir::orderedOwners(fn) || intentdsl::dsa::hasOwnerSchedule(fn))
    return success();
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.layout");
  if (layout && layout.contains("library_impl")) {
    if (fn->getAttrOfType<StringAttr>("bangc.space") != "external.cnnl" ||
        fn->getAttrOfType<StringAttr>("bangc.participant") != "host-queue")
      return fn.emitError("missing external CNNL participant mapping");
    if (stage > 0) {
      auto kind = layout.getAs<StringAttr>("library_kind");
      auto &call = fn.front().front();
      if (!kind || call.getName().getStringRef() != "dsa.library_call" ||
          call.getAttrOfType<StringAttr>("bangc.primitive") !=
              ("cnnl_" + kind.getValue()).str())
        return fn.emitError("external library call primitive mismatch");
    }
    return success();
  }
  return fn.emitError("expected a matrix, owner, or external CNNL program");
}
} // namespace
void dmaCost(Unit &);
void panelCost(Unit &);
void registerCNNL(Unit &);
void localMaskPatterns(Unit &);
void bind(Unit &u) {
  u.semantics.push_back(
      {{"exp-accuracy",
        "ordinary FP32 natural and base-2 exponential",
        "torch.softmax on MLU370",
        "u10",
        "torch.softmax -> torch_mlu::ops::cnnl_softmax_out_internal -> "
        "cnnlSoftmaxForward_v2 (CNNL_SOFTMAX_ACCURATE, "
        "CNNL_COMPUTATION_HIGH_PRECISION; MLU370 [256, 4096] FP32 vs FP64 "
        "max_abs 1.62e-9). Ordinary vector exp/exp2 uses SLEEF xexpf "
        "Cody-Waite polynomial (<=1 ULP including subnormal outputs). With "
        "fastmath<afn> (LLVM LangRef: Fast-Math Flags, afn), BANG C selects "
        "__bang_active_exphp (cncc bang_device_functions_math.h; MLU370 "
        "[-15, 15] max relative error 8.88e-4).",
        [](const compilerinfra::TargetProfile &p, const llvm::json::Object &)
            -> std::optional<compilerinfra::SemanticChoice> {
          if (p.name != "bangc")
            return std::nullopt;
          auto flags = p.numerical.defaultFastMath;
          if (auto *policy = p.services.get<intentdsl::kir::FastMathPolicy>();
              policy && policy->explicitFastMath)
            flags = policy->defaultFlags;
          bool afn = mlir::arith::bitEnumContainsAll(
              flags, mlir::arith::FastMathFlags::afn);
          return compilerinfra::SemanticChoice{
              afn ? "exphp" : "u10", afn ? "configuration" : "reference",
              "kir.exp_accuracy", afn ? "Explicit afn fast-math policy" : ""};
        }},
       COMPILERINFRA_SOURCE});
  intentdsl::kir::registerDotSemantics(
      u, "bangc", "bf16", "torch.bmm on MLU370", "native",
      "torch.bmm -> torch_mlu::ops::cnnl_baddbmm_out_internal -> "
      "cnnlStrideBatchMatMul_v3, BF16 inputs and FP32 "
      "accumulation. "
      "MLU370: 256 products 2^-127 * 2^119 and 2^-100 * 2^-33 both give zero "
      "(IEEE: 1 and 2^-125); v0.6-semantics.md, MLU BF16 dot.");
  intentdsl::kir::registerDotSemantics(
      u, "bangc", "f16", "torch.bmm on MLU370", "ieee",
      "torch.bmm -> torch_mlu::ops::cnnl_baddbmm_out_internal -> "
      "cnnlStrideBatchMatMul_v3 / cnnlBatchMatMulBCast_v2, FP16 inputs and "
      "FP32 accumulation. MLU370: 256 products 2^-24 * 2^15 = 0.5, 256 "
      "products 2^-14 * 2^-14 = 2^-20, 16384 products 2^-14 * 2^-14 = 2^-14, "
      "and __bang_conv 256 products 2^-24 * 2^-24 = 2^-40 (all match IEEE).");
  intentdsl::kir::registerDotSemantics(
      u, "bangc", "fp8", "Cambricon BANG C matrix operations", "undocumented",
      "MLU370 cncc 4.7 neuware headers: matrix-unit subnormal and "
      "intermediate-rounding guarantees not found.");
  registerCNNL(u);
  dmaCost(u);
  panelCost(u);
  rowContracts(u);
  addressOptimization(u);
  auto addParity = [&](ParityDeclaration p) {
    u.parity.push_back({std::move(p), COMPILERINFRA_SOURCE});
  };
  addParity({"levels/execution/block::matrix-contraction",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::contraction",
              "levels/storage/dsa::panel-supply", "exits/bangc::wram-conv-f16",
              "exits/bangc::wram-conv-bf16", "exits/bangc::wram-conv-i8",
              "exits/bangc::bf16-ieee-dot"},
             "MLU370 WRAM 64-channel matrix-engine contraction with NRAM IEEE BF16 guard/fallback"});
  addParity({"levels/execution/block::block-scaled-fp8-contraction",
             "*",
             ParityStatus::Unsupported,
             {},
             "MLU370 (mtp_372) lacks native MX8/E8M0 block-scaled FP8 matrix instructions; BANG C decodes E4M3FN and E8M0 on NRAM"});
  addParity({"levels/execution/block::q4k-packed-contraction",
             "*",
             ParityStatus::Unsupported,
             {},
             "Software quantization is expressed via orthogonal Python author primitives"});
  addParity({"levels/execution/block::ordered-owner-pairing",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::ordered-owners",
              "levels/storage/dsa::ordered-supply",
              "exits/bangc::wram-conv-f16", "exits/bangc::wram-conv-bf16",
              "exits/bangc::nram-sumpool"},
             "DSA cooperative panel-fold QK/PV WRAM contraction and packed owner streams"});
  addParity({"levels/execution/block::row-reduction-and-scan",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::rows-to-owners",
              "levels/storage/dsa::ordered-supply", "exits/bangc::row-reduce",
              "exits/bangc::inclusive-scan", "exits/bangc::moments-reduce",
              "exits/bangc::moments-merge"},
             "NRAM sumpool/maxpool row reductions, Hillis-Steele inclusive scan, and binary-tree Welford moments"});
  addParity({"levels/execution/block::shared-private-histogram",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::rows-to-owners",
              "levels/storage/dsa::ordered-supply"},
             "Owner-local bin counters before global merge"});
  addParity({"levels/execution/block::counter-philox-rng",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/block::rows-to-owners",
              "exits/bangc::philox4x32-linear",
              "exits/bangc::philox4x32-element"},
             "Vectorized NRAM 10-round Philox-4x32 uniform random generator"});
  addParity({"levels/execution/block::bulk-tma-transfer",
             "*",
             ParityStatus::Unsupported,
             {},
             "TMA tensor descriptor engines are NVIDIA Hopper/Blackwell specific; MLU370 uses explicit 1D/2D __memcpy/__memcpy_async DMA"});
  addParity({"levels/execution/block::narrow-i32-addressing",
             "*",
             ParityStatus::Implemented,
             {"exits/bangc::narrow-proven-addresses"},
             "Statically proven 32-bit signed coordinate*stride address narrowing via CompilerInfra proveNarrowAddress"});
  addParity({"levels/storage/dsa::double-buffered-dma",
             "*",
             ParityStatus::Implemented,
             {"levels/storage/dsa::ordered-supply", "exits/bangc::dma"},
             "Double-buffered __memcpy_async NRAM/GDRAM input prefetch and writeback overlap"});
  addParity({"levels/storage/dsa::wram-filter-staging",
             "*",
             ParityStatus::Implemented,
             {"levels/storage/dsa::panel-supply", "exits/bangc::nram-transpose",
              "exits/bangc::wram-conv-f16", "exits/bangc::wram-conv-bf16",
              "exits/bangc::wram-conv-i8"},
             "Explicit NRAM transpose and 64-channel WRAM filter bank staging"});
  addParity({"levels/storage/dsa::certified-ieee-math",
             "*",
             ParityStatus::Implemented,
             {"exits/bangc::ieee-div-rn", "exits/bangc::ieee-div-rn-vv",
              "exits/bangc::ieee-div-rn-vs", "exits/bangc::ieee-div-rn-sv",
              "exits/bangc::ieee-sqrt-rn", "exits/bangc::exp-u10",
              "exits/bangc::exp2-u10"},
             "Certified RN division and square root, and <=1 ULP vector exp/exp2"});
  addParity({"levels/storage/dsa::hardware-vector-gather-dma",
             "*",
             ParityStatus::Unsupported,
             {},
             "Neuware BANG C / CNRT mtp_372 toolchain exposes no 64-bit indirect vector gather DMA intrinsic; indexed_dma stages i64 indices into NRAM and issues per-member async DMA"});
  u.dialects = [](DialectRegistry &r) {
    r.insert<intentdsl::bangc_src::BangcSrcDialect, scf::SCFDialect,
             arith::ArithDialect>();
  };
  unsigned stage = 0;
  for (StringRef name : {"bound", "legal", "callable"}) {
    u.boundaries.push_back(
        {{name.str(),
          [stage](OpPassManager &pm, const TargetProfile &p) {
            if (stage == 1)
              intentdsl::kir::legalizeElementwise(pm, intentdsl::kir::MathTarget::BangC);
            if (stage == 2)
              intentdsl::kir::legalizeArithmetic(pm,intentdsl::kir::MathTarget::BangC);
            pm.addPass(std::make_unique<Legalize>(stage, p));
            if (stage == 2) legalizeAddressing(pm);
            return llvm::Error::success();
          },
          [stage](ModuleOp m, const TargetProfile &p) {
            return verify(m, p, stage);
          }},
         COMPILERINFRA_SOURCE});
    ++stage;
  }
  ownerSchedulePatterns(u, u.boundaries.back().value.gate);
  scalarOwnerPatterns(u, u.boundaries.back().value.gate);
  localApplyPatterns(u, u.boundaries.back().value.gate);
  localMaskPatterns(u);
  panelContractPatterns(u, u.boundaries.back().value.gate);
  panelReducePatterns(u, u.boundaries.back().value.gate);
  ExitImplementation exit;
  exit.capabilities = capabilities;
  exit.terminal = rowPrinter();
  u.exit = Located<ExitImplementation>{std::move(exit), COMPILERINFRA_SOURCE};
}
} // namespace CI_UNIT_NAMESPACE
