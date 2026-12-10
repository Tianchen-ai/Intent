#include "../capabilities/VectorMath.h"
#include "Rows.h"
#include "LocalMap.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
using namespace intentdsl::bangc_src;

namespace {
struct StripCompare : LocalMapConversion<arith::CmpFOp, resultMap> {
  StripCompare(TypeConverter &converter, MLIRContext *ctx, const TargetProfile &profile)
      : LocalMapConversion(converter, ctx, 2), profile(profile) {}

  LogicalResult lowerMap(arith::CmpFOp cmp, LocalMapOp op, LocalMapOp::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    Block &body = op.getBody().front();
    auto finish = cast<LocalYieldOp>(body.back());
    if (!op.getFull() || !args.getScratch() || args.getInputs().size() != 2)
      return failure();
    auto mask = finish.getValue().getDefiningOp<arith::ExtSIOp>();
    if (!mask || mask.getIn() != cmp.getResult() || cmp.getLhs() != body.getArgument(0) ||
        cmp.getRhs() != body.getArgument(1) || !getElementTypeOrSelf(mask.getResult()).isInteger(32) ||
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
    auto result = b.create<VecCmpMaskOp>(
        op.getLoc(), args.getOutput(), args.getScratch(), lhs, rhs,
        args.getLanes(), predicate, isa<MemRefType>(rhs.getType()));
    result->setAttr("ci.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.eraseOp(op);
    return success();
  }
  const TargetProfile &profile;
};

struct StripSelect : LocalMapConversion<arith::SelectOp, resultMap> {
  StripSelect(TypeConverter &converter, MLIRContext *ctx, const TargetProfile &profile)
      : LocalMapConversion(converter, ctx, 2), profile(profile) {}

  LogicalResult lowerMap(arith::SelectOp select, LocalMapOp op, LocalMapOp::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    Block &body = op.getBody().front();
    auto mask = dyn_cast<arith::TruncIOp>(body.front());
    if (!mask || !op.getFull() || !args.getScratch() || args.getInputs().size() != 3)
      return failure();
    if (select.getCondition() != mask.getResult() ||
        mask.getIn() != body.getArgument(0) || !getElementTypeOrSelf(mask.getIn()).isInteger(32) ||
        select.getTrueValue() != body.getArgument(1) ||
        select.getFalseValue() != body.getArgument(2) || !getElementTypeOrSelf(select.getResult()).isF32() ||
        !llvm::hasNItems(body.without_terminator(), 2))
      return failure();
    Value flags = args.getInputs()[0], yes = args.getInputs()[1], no = args.getInputs()[2];
    bool yesStrip = isa<MemRefType>(yes.getType()), noStrip = isa<MemRefType>(no.getType());
    if (!isa<MemRefType>(flags.getType()))
      return b.notifyMatchFailure(op, "expected a resident mask");
    auto mode = yesStrip ? (noStrip ? VectorOperands::VV : VectorOperands::VS)
                         : (noStrip ? VectorOperands::SV : VectorOperands::SS);
    StringRef implementation = mode == VectorOperands::SS
        ? "exits/bangc::ieee-vec-bitselect-scalars"
        : "exits/bangc::ieee-vec-bitselect";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto result = b.create<VecBitSelectOp>(op.getLoc(), args.getOutput(), args.getScratch(),
        flags, yes, no, args.getLanes(), mode);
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
