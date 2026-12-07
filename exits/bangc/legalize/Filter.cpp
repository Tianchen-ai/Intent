#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace compilerinfra;
using namespace intentdsl::bangc_src;

namespace {
Type elementType(Value value) {
  if (auto memref = dyn_cast<MemRefType>(value.getType()))
    return memref.getElementType();
  return value.getType();
}

template <typename ScalarOp>
struct FilterScalarIntrinsic : OpConversionPattern<FilterApplyOp> {
  using OpConversionPattern<FilterApplyOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(FilterApplyOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
    if (!isa<ScalarOp>(op.getBody().front().front()))
      return failure();
    if (!op.getFull())
      return rewriter.notifyMatchFailure(op, "partial strip");
    Value source = operands.getInputs()[0], scalar = operands.getInputs()[1];
    if constexpr (ScalarOp::template hasTrait<OpTrait::IsCommutative>())
      if (!isa<MemRefType>(source.getType()))
        std::swap(source, scalar);
    Type type = elementType(operands.getOutput());
    if (!isa<MemRefType>(source.getType()) || type != elementType(source) ||
        type != scalar.getType() ||
        (std::is_same_v<ScalarOp, arith::MulFOp> ? !type.isF32()
                                                : !type.isInteger(32)))
      return rewriter.notifyMatchFailure(op, "intrinsic requires one NRAM input and one scalar");
    StringRef intrinsic;
    if constexpr (std::is_same_v<ScalarOp, arith::ShRSIOp>)
      intrinsic = "ashr";
    else if constexpr (std::is_same_v<ScalarOp, arith::AndIOp>)
      intrinsic = "band";
    else if constexpr (std::is_same_v<ScalarOp, arith::SubIOp>) {
      Value zero = rewriter.create<arith::ConstantIntOp>(op.getLoc(), 0, 32);
      scalar = rewriter.create<arith::SubIOp>(op.getLoc(), zero, scalar);
      intrinsic = "add";
    } else
      intrinsic = "mul";
    rewriter.create<VecScalarOp>(op.getLoc(), operands.getOutput(), source,
                                 scalar, operands.getLanes(), intrinsic);
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename ScalarOp>
struct FilterCastIntrinsic : OpConversionPattern<FilterApplyOp> {
  using OpConversionPattern<FilterApplyOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(FilterApplyOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
    if (!isa<ScalarOp>(op.getBody().front().front()))
      return failure();
    Value source = operands.getInputs().front(), dst = operands.getOutput();
    Type from = elementType(source), to = elementType(dst);
    constexpr bool fromInt = std::is_same_v<ScalarOp, arith::SIToFPOp>;
    if (!op.getFull() || !isa<MemRefType>(source.getType()) ||
        !(fromInt ? from.isInteger(32) && to.isF32()
                  : from.isF32() && to.isF16()))
      return rewriter.notifyMatchFailure(op, "no native strip conversion for these types or lane count");
    rewriter.create<VecCastOp>(op.getLoc(), dst, source, operands.getLanes(),
                               fromInt ? "i32_to_f32" : "f32_to_f16_ieee");
    rewriter.eraseOp(op);
    return success();
  }
};

struct FilterElementwise : OpConversionPattern<FilterApplyOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(FilterApplyOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    Block &source = op.getBody().front();
    rewriter.create<SyncOp>(loc, "all");
    Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value lanes = rewriter.create<arith::IndexCastOp>(
        loc, rewriter.getIndexType(), operands.getLanes());
    rewriter.create<scf::ForOp>(
        loc, zero, lanes, one, ValueRange{},
        [&](OpBuilder &b, Location loc, Value iv, ValueRange) {
          Value lane = b.create<arith::IndexCastOp>(loc, b.getI64Type(), iv);
          IRMapping mapping;
          for (auto [arg, value] :
               llvm::zip_equal(source.getArguments(), operands.getInputs())) {
            if (isa<MemRefType>(value.getType()))
              value = b.create<LoadScalarOp>(loc, elementType(value), value, lane);
            if (arg.getType().isIndex() && !value.getType().isIndex())
              value = b.create<arith::IndexCastOp>(loc, arg.getType(), value);
            mapping.map(arg, value);
          }
          Value result = b.clone(source.front(), mapping)->getResult(0);
          if (result.getType().isIndex())
            result = b.create<arith::IndexCastOp>(loc, b.getI64Type(), result);
          b.create<StoreScalarOp>(loc, operands.getOutput(), lane, result);
          b.create<scf::YieldOp>(loc);
        });
    rewriter.create<SyncOp>(loc, "all");
    rewriter.eraseOp(op);
    return success();
  }
};
} // namespace

void filterPatterns(Unit &u, DialectGate &gate) {
  const auto root = FilterApplyOp::getOperationName().str();
  gate.illegalOps.insert(root);
  u.patterns.push_back(
      {{"filter-elementwise", "bangc@callable", PatternKind::Conversion, {root},
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const TargetProfile &) {
          patterns.add<FilterElementwise>(*converter, patterns.getContext(), 1);
        }},
       COMPILERINFRA_SOURCE});
  u.patterns.push_back(
      {{"filter-intrinsics", "bangc@callable", PatternKind::Conversion,
        {root, arith::ShRSIOp::getOperationName().str(),
         arith::AndIOp::getOperationName().str(),
         arith::SubIOp::getOperationName().str(),
         arith::MulFOp::getOperationName().str(),
         arith::SIToFPOp::getOperationName().str(),
         arith::TruncFOp::getOperationName().str()},
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const TargetProfile &) {
          patterns.add<FilterScalarIntrinsic<arith::ShRSIOp>,
                       FilterScalarIntrinsic<arith::AndIOp>,
                       FilterScalarIntrinsic<arith::SubIOp>,
                       FilterScalarIntrinsic<arith::MulFOp>,
                       FilterCastIntrinsic<arith::SIToFPOp>,
                       FilterCastIntrinsic<arith::TruncFOp>>(
              *converter, patterns.getContext(), 2);
        }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
