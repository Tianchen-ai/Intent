#include "../capabilities/VectorMath.h"
#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/storage/dsa/Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
using namespace intentdsl::bangc_src;
using intentdsl::dsa::LocalApplyOp;

namespace {
struct StripCompare : OpConversionPattern<LocalApplyOp> {
  StripCompare(TypeConverter &converter, MLIRContext *ctx, const TargetProfile &profile)
      : OpConversionPattern(converter, ctx, 2), profile(profile) {}

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Block &body = op.getBody().front();
    auto cmp = dyn_cast<arith::CmpFOp>(body.front());
    auto finish = cast<intentdsl::dsa::Finish>(body.back());
    if (!cmp || !op.getFull() || !args.getScratch() || args.getInputs().size() != 2)
      return failure();
    auto mask = finish.getValues()[0].getDefiningOp<arith::ExtSIOp>();
    if (!mask || mask.getIn() != cmp.getResult() || cmp.getLhs() != body.getArgument(0) ||
        cmp.getRhs() != body.getArgument(1) || !mask.getType().isInteger(32) ||
        !llvm::hasNItems(body.without_terminator(), 2))
      return failure();
    Value lhs = args.getInputs()[0], rhs = args.getInputs()[1];
    bool swapped = !isa<MemRefType>(lhs.getType());
    if (swapped)
      std::swap(lhs, rhs);
    int32_t predicate = streamCmpfPredCode(cmp.getPredicate(), swapped);
    if (!predicate || !isa<MemRefType>(lhs.getType()) ||
        !getElementTypeOrSelf(lhs).isF32() || !getElementTypeOrSelf(rhs).isF32())
      return b.notifyMatchFailure(op, "expected a supported FP32 strip predicate");
    constexpr StringLiteral implementation = "exits/bangc::ieee-vec-cmpf";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    // The runtime implements the ordered and unordered IEEE predicates over
    // FP32 bit patterns using the mtp_372 NRAM comparison primitives.
    auto result = b.create<VecCmpMaskOp>(op.getLoc(), args.getOutput(), args.getScratch(),
        lhs, rhs, args.getLanes(), b.getI32IntegerAttr(predicate),
        b.getBoolAttr(isa<MemRefType>(rhs.getType())));
    result->setAttr("ci.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.eraseOp(op);
    return success();
  }
  const TargetProfile &profile;
};

struct StripSelect : OpConversionPattern<LocalApplyOp> {
  StripSelect(TypeConverter &converter, MLIRContext *ctx, const TargetProfile &profile)
      : OpConversionPattern(converter, ctx, 2), profile(profile) {}

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Block &body = op.getBody().front();
    auto mask = dyn_cast<arith::TruncIOp>(body.front());
    auto finish = cast<intentdsl::dsa::Finish>(body.back());
    if (!mask || !op.getFull() || !args.getScratch() || args.getInputs().size() != 3)
      return failure();
    auto select = finish.getValues()[0].getDefiningOp<arith::SelectOp>();
    if (!select || select.getCondition() != mask.getResult() ||
        mask.getIn() != body.getArgument(0) || !mask.getIn().getType().isInteger(32) ||
        select.getTrueValue() != body.getArgument(1) ||
        select.getFalseValue() != body.getArgument(2) || !select.getType().isF32() ||
        !llvm::hasNItems(body.without_terminator(), 2))
      return failure();
    Value flags = args.getInputs()[0], yes = args.getInputs()[1], no = args.getInputs()[2];
    bool yesStrip = isa<MemRefType>(yes.getType()), noStrip = isa<MemRefType>(no.getType());
    if (!isa<MemRefType>(flags.getType()) || !(yesStrip || noStrip))
      return b.notifyMatchFailure(op, "expected a resident mask and an FP32 strip");
    StringRef mode = yesStrip ? (noStrip ? "vv" : "vs") : "sv";
    constexpr StringLiteral implementation = "exits/bangc::ieee-vec-bitselect";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto result = b.create<VecBitSelectOp>(op.getLoc(), args.getOutput(), args.getScratch(),
        flags, yes, no, args.getLanes(), b.getStringAttr(mode));
    result->setAttr("ci.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.eraseOp(op);
    return success();
  }
  const TargetProfile &profile;
};
} // namespace

void localMaskPatterns(Unit &unit) {
  compilerinfra::PatternContribution stripMaskPattern;
  stripMaskPattern.name = "strip-mask";
  stripMaskPattern.at = "bangc@callable";
  stripMaskPattern.kind = PatternKind::Conversion;
  stripMaskPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter, const TargetProfile &profile) {
        patterns.add<StripCompare, StripSelect>(*converter, patterns.getContext(), profile);
      };
  unit.patterns.push_back({std::move(stripMaskPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
