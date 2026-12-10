#include "compilerinfra/Assembly.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/StringSwitch.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace intentdsl::rowmojo;

namespace {
struct LowerHostSpan : OpConversionPattern<MojoHostSpanOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(MojoHostSpanOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rw) const override {
    StringRef instruction = llvm::StringSwitch<StringRef>(op.getOp())
        .Case("memcpy", MojoHostCopySpanOp::getOperationName())
        .Case("zero", MojoHostZeroSpanOp::getOperationName())
        .Case("widen_bf16", MojoHostWidenBf16SpanOp::getOperationName())
        .Case("widen_f16", MojoHostWidenF16SpanOp::getOperationName())
        .Case("widen_transpose_bf16", MojoHostWidenTransposeBf16SpanOp::getOperationName())
        .Case("widen_transpose_f16", MojoHostWidenTransposeF16SpanOp::getOperationName())
        .Case("pack_transpose_u16", MojoHostPackTransposeU16SpanOp::getOperationName())
        .Case("decode_quant_block_lhs", MojoHostDecodeLhsSpanOp::getOperationName())
        .Case("decode_quant_block_rhs", MojoHostDecodeRhsSpanOp::getOperationName())
        .Default({});
    if (instruction.empty())
      return rw.notifyMatchFailure(op, "unknown host span operation");
    OperationState state(op.getLoc(), instruction);
    state.addOperands(operands.getArgs());
    if (instruction == MojoHostDecodeLhsSpanOp::getOperationName() ||
        instruction == MojoHostDecodeRhsSpanOp::getOperationName()) {
      if (!op.getParamsAttr() || !op.getFormatAttr())
        return rw.notifyMatchFailure(op, "quantized span requires format and panel parameters");
      state.addAttribute("params", op.getParamsAttr());
      state.addAttribute("format", op.getFormatAttr());
    } else if (instruction == MojoHostCopySpanOp::getOperationName() ||
               instruction == MojoHostZeroSpanOp::getOperationName()) {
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
  gate.illegalOps.insert(MojoHostSpanOp::getOperationName().str());
  compilerinfra::PatternContribution pattern;
  pattern.name = "host-span";
  pattern.at = "mojo@realized";
  pattern.kind = compilerinfra::PatternKind::Conversion;
  pattern.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                        const compilerinfra::TargetProfile &) {
    patterns.add<LowerHostSpan>(*types, patterns.getContext());
  };
  pattern.dependentDialects = [](DialectRegistry &r) {
    r.insert<RowMojoDialect>();
  };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
