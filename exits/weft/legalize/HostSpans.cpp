#include "compilerinfra/Assembly.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/StringSwitch.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace intentdsl::wefthost;

namespace {
struct LowerHostSpan : OpConversionPattern<HostSpanOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(HostSpanOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rw) const override {
    StringRef instruction = llvm::StringSwitch<StringRef>(op.getOp())
        .Case("memcpy", HostCopySpanOp::getOperationName())
        .Case("zero", HostZeroSpanOp::getOperationName())
        .Case("widen_bf16", HostWidenBf16SpanOp::getOperationName())
        .Case("widen_f16", HostWidenF16SpanOp::getOperationName())
        .Case("widen_transpose_bf16", HostWidenTransposeBf16SpanOp::getOperationName())
        .Case("widen_transpose_f16", HostWidenTransposeF16SpanOp::getOperationName())
        .Case("pack_transpose_u16", HostPackTransposeU16SpanOp::getOperationName())
        .Case("decode_quant_block_lhs", HostDecodeLhsSpanOp::getOperationName())
        .Case("decode_quant_block_rhs", HostDecodeRhsSpanOp::getOperationName())
        .Default({});
    if (instruction.empty())
      return rw.notifyMatchFailure(op, "unknown host span operation");
    OperationState state(op.getLoc(), instruction);
    state.addOperands(operands.getArgs());
    if (instruction == HostDecodeLhsSpanOp::getOperationName() ||
        instruction == HostDecodeRhsSpanOp::getOperationName()) {
      if (!op.getParamsAttr() || !op.getFormatAttr())
        return rw.notifyMatchFailure(op, "quantized span requires format and panel parameters");
      state.addAttribute("params", op.getParamsAttr());
      state.addAttribute("format", op.getFormatAttr());
    } else if (instruction == HostCopySpanOp::getOperationName() ||
               instruction == HostZeroSpanOp::getOperationName()) {
      state.addAttribute("elem_bytes", op.getElemBytesAttr());
    }
    rw.create(state);
    rw.eraseOp(op);
    return success();
  }
};
} // namespace

void registerHostSpanPattern(compilerinfra::Unit &unit,
                             compilerinfra::DialectGate &gate) {
  gate.illegalOps.insert(HostSpanOp::getOperationName().str());
  compilerinfra::PatternContribution pattern;
  pattern.name = "host-span";
  pattern.at = "weft@realized";
  pattern.kind = compilerinfra::PatternKind::Conversion;
  pattern.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                        const compilerinfra::TargetProfile &) {
    patterns.add<LowerHostSpan>(*types, patterns.getContext());
  };
  pattern.dependentDialects = [](DialectRegistry &r) {
    r.insert<WeftHostDialect>();
  };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
