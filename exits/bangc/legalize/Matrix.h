#pragma once
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
namespace CI_UNIT_NAMESPACE {
inline mlir::LogicalResult bindMatrix(mlir::func::FuncOp fn, unsigned phase,
                                      bool write,
                                      const compilerinfra::TargetProfile &profile) {
  using namespace mlir;
  intentdsl::block::MatrixAccess p(fn);
  auto &setup = p.fold.getRegion(0).front().front();
  Builder b(fn.getContext());
  auto field = [&](Operation &op, StringRef key, Attribute a) {
    if (write)
      op.setAttr(key, a);
    return op.getAttr(key) == a;
  };
  if (setup.hasAttr("library_impl")) {
    if (!field(setup, "bangc.space", b.getStringAttr("external.cnnl")) ||
        !field(setup, "bangc.worker", b.getStringAttr("host-queue")))
      return setup.emitError("external matrix library binding mismatch");
    if (phase >= 1 &&
        (!field(p.dot, "bangc.matrix", b.getStringAttr("cnnl-matmul")) ||
         !field(setup, "bangc.writeback", b.getStringAttr("cnnl-direct"))))
      return setup.emitError("external matrix primitive binding mismatch");
    if (phase >= 2 &&
        !field(setup, "bangc.entry", b.getStringAttr("intent_enqueue")))
      return setup.emitError("missing matrix queue entry");
    return success();
  }
  auto ms = profile.services.get<intentdsl::dsa::MatrixStorage>();
  auto attr = setup.getAttrOfType<StringAttr>("placement");
  StringRef placement = attr ? attr.getValue() : ms->panelPlacement(
      p, setup.getAttrOfType<IntegerAttr>("participants").getInt(), *ms);
  bool isClusterTile = placement == "shared-tile";
  bool shared = isClusterTile || placement == "shared-lhs";
  StringRef spaceName = shared ? "cluster.sram" : "private.nram";
  StringRef workerName = shared ? "cluster-union4" : "task-stride";
  if (!field(setup, "bangc.space", b.getStringAttr(spaceName)) ||
      !field(setup, "bangc.worker", b.getStringAttr(workerName)))
    return setup.emitError("matrix task or local storage mismatch");
  if (phase >= 1) {
    auto a = p.dot.getOperand(0);
    auto type = cast<MemRefType>(a.getType()).getElementType();
    auto name = p.dot.getName().stripDialect();
    if (name == "q4k_dot")
      return p.dot.emitError(
          "software quantization is expressed via orthogonal Python author primitives");
    if (name == "quant_contract") {
      const auto *spec = intentdsl::kir::quantFormatSpec(p.dot);
      if (!spec ||
          spec->roleLayout != intentdsl::kir::QuantRoleLayout::BlockScaledPair ||
          spec->valueCode != intentdsl::kir::QuantValueCode::Fp4E2M1 ||
          spec->scaleCode != intentdsl::kir::QuantScaleCode::E8M0)
        return p.dot.emitError(
            "only hardware BlockScaledPair MXFP4 quant_contract is supported");
    }
    StringRef primitive = name == "sparse_matrix"       ? "sparse-wram"
                          : name == "scaled_contract"     ? "scaled-f32"
                          : name == "quant_contract"      ? "quant-format"
                          : type.isF16() || type.isBF16() ? "wram-conv"
                          : type.isInteger(8)             ? "exact-i8-conv"
                                                          : "f32-outer";
    if (!field(p.dot, "bangc.matrix", b.getStringAttr(primitive)))
      return p.dot.emitError("incorrect matrix microkernel");
    if ((primitive == "wram-conv" || primitive == "exact-i8-conv") &&
        p.tile[1] != 64 && !isClusterTile)
      return p.dot.emitError(
          "native filter copy implements one 64-channel weight bank");
    bool allowFtz =
        type.isBF16()
            ? intentdsl::kir::permitsBf16Dot(&p.dot)
            : compilerinfra::allowsSubnormalFlush(&p.dot, profile.numerical);
    if (type.isBF16() && !allowFtz &&
        !field(p.dot, "bangc.bf16_arithmetic",
               b.getStringAttr("checked-conv-ieee-fallback")))
      return p.dot.emitError(
          "BF16 dot requires an IEEE path outside the native exponent window");
    if (allowFtz && p.dot.hasAttr("bangc.bf16_arithmetic"))
      return p.dot.emitError(
          "BF16 subnormal FTZ contraction must not attach strict fallback");
    if (primitive == "exact-i8-conv" && p.tile[2] > 1024)
      return p.dot.emitError(
          "signed byte partial dot exceeds exact binary32 integer range");

  }
  if (phase >= 2 &&
      !field(setup, "bangc.entry", b.getStringAttr("intent_enqueue")))
    return setup.emitError("missing matrix queue entry");
  return success();
}
} // namespace CI_UNIT_NAMESPACE
