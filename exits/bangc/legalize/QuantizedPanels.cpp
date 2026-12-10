#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "intentdsl/levels/storage/dsa/ir/Mxfp4.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/storage/dsa/Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace compilerinfra;
using namespace intentdsl::bangc_src;
using intentdsl::dsa::DecodeMxfp4PanelOp;
using intentdsl::dsa::E8M0PanelRangeOp;
using intentdsl::dsa::Mxfp4LutOp;

namespace {
template <typename Op, typename Native>
struct NativeCodec : OpConversionPattern<Op> {
  NativeCodec(TypeConverter &converter, MLIRContext *context,
              const TargetProfile &profile, StringRef implementation)
      : OpConversionPattern<Op>(converter, context, 2), profile(profile),
        implementation(implementation) {}

  LogicalResult matchAndRewrite(Op op, typename Op::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    Location loc = op.getLoc();
    auto i32 = [&](int32_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 32);
    };
    SmallVector<Value> operands;
    if constexpr (std::is_same_v<Op, Mxfp4LutOp>) {
      operands = {args.getLut(), i32(1), i32(4), i32(0),
                  args.getLowShift(), args.getHighShift()};
    } else if constexpr (std::is_same_v<Op, DecodeMxfp4PanelOp>) {
      Value layout = op.getColumnRecords()
          ? Value(b.create<arith::SelectOp>(loc, args.getGroupScales(), i32(2), i32(1)))
          : i32(0);
      operands = {args.getOutput(), args.getPacked(), args.getScales(), args.getLut(),
                  args.getIndices(), args.getScaleScratch(), args.getTranspose(),
                  args.getLive(), args.getRows(), args.getGroups(), args.getLanes(),
                  args.getScaleBias(), layout};
    } else {
      llvm::append_range(operands, args.getOperands());
    }
    OperationState state(loc, Native::getOperationName());
    state.addOperands(operands);
    state.addTypes(op->getResultTypes());
    state.addAttribute("ci.implementation", b.getStringAttr(implementation));
    auto *native = b.create(state);
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.replaceOp(op, native->getResults());
    return success();
  }

private:
  const TargetProfile &profile;
  StringRef implementation;
};

struct ScalarDecode : OpConversionPattern<DecodeMxfp4PanelOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(DecodeMxfp4PanelOp op, OpAdaptor,
                                ConversionPatternRewriter &b) const override {
    b.inlineBlockBefore(&op.getScalar().front(), op->getBlock(), op->getIterator());
    b.eraseOp(op);
    return success();
  }
};

struct ScalarScaleRange : OpConversionPattern<E8M0PanelRangeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(E8M0PanelRangeOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto loc = op.getLoc();
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value step = b.create<arith::ConstantIndexOp>(loc, 1);
    int64_t carryId = nextScfCarryId(*op);
    auto scan = [&](Value coefficients, Value count, Value initial) {
      Value end = b.create<arith::IndexCastOp>(loc, b.getIndexType(), count);
      auto loop = b.create<scf::ForOp>(loc, zero, end, step, ValueRange{initial},
          [&](OpBuilder &at, Location, Value i, ValueRange keep) {
            Value index = at.create<arith::IndexCastOp>(loc, at.getI64Type(), i);
            Value byte = at.create<LoadScalarOp>(loc, at.getI8Type(), coefficients, index);
            Value value = at.create<arith::ExtUIOp>(loc, at.getI32Type(), byte);
            Value lower = at.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ule,
                                                   args.getMinimum(), value);
            Value upper = at.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ule,
                                                   value, args.getMaximum());
            Value in = at.create<arith::AndIOp>(loc, lower, upper);
            at.create<scf::YieldOp>(loc, at.create<arith::AndIOp>(loc, keep.front(), in).getResult());
          });
      stampScfCarryId(*loop, carryId++);
      return loop.getResult(0);
    };
    Value yes = b.create<arith::ConstantIntOp>(loc, 1, 1);
    Value lhs = scan(args.getLeft(), args.getLeftElements(), yes);
    b.replaceOp(op, scan(args.getRight(), args.getRightElements(), lhs));
    return success();
  }
};

struct ScalarLut : OpConversionPattern<Mxfp4LutOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(Mxfp4LutOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto loc = op.getLoc();
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value end = b.create<arith::ConstantIndexOp>(loc, 256);
    Value step = b.create<arith::ConstantIndexOp>(loc, 1);
    Value high = b.create<arith::ConstantIntOp>(loc, 16, 32);
    b.create<scf::ForOp>(loc, zero, end, step, ValueRange{},
        [&](OpBuilder &at, Location, Value i, ValueRange) {
          Value code = at.create<arith::IndexCastOp>(loc, at.getI32Type(), i);
          auto bits = [&](Value shift) -> Value {
            Value real = intentdsl::dsa::decodeFp4(at, loc, code, shift);
            Value half = at.create<arith::TruncFOp>(loc, at.getF16Type(), real);
            Value field = at.create<arith::BitcastOp>(loc, at.getI16Type(), half);
            return at.create<arith::ExtUIOp>(loc, at.getI32Type(), field);
          };
          Value low = bits(args.getLowShift());
          Value upper = at.create<arith::ShLIOp>(loc, bits(args.getHighShift()), high);
          Value packed = at.create<arith::OrIOp>(loc, low, upper);
          Value index = at.create<arith::IndexCastOp>(loc, at.getI64Type(), i);
          at.create<StoreScalarOp>(loc, args.getLut(), index, packed);
          at.create<scf::YieldOp>(loc);
        });
    b.eraseOp(op);
    return success();
  }
};
} // namespace

void quantizedPanelPatterns(Unit &u, DialectGate &gate) {
  std::vector<std::string> roots{Mxfp4LutOp::getOperationName().str(),
      E8M0PanelRangeOp::getOperationName().str(), DecodeMxfp4PanelOp::getOperationName().str()};
  gate.illegalOps.insert(roots.begin(), roots.end());
  auto dialects = [](DialectRegistry &r) {
    r.insert<BangcSrcDialect, arith::ArithDialect, scf::SCFDialect>();
  };
  compilerinfra::PatternContribution mxfp4PanelCodecPattern;
  mxfp4PanelCodecPattern.name = "mxfp4-panel-codec";
  mxfp4PanelCodecPattern.at = "bangc@callable";
  mxfp4PanelCodecPattern.kind = PatternKind::Conversion;
  mxfp4PanelCodecPattern.populate =
      [](RewritePatternSet &p, TypeConverter *tc, const TargetProfile &target) {
        auto *ctx = p.getContext();
        p.add<NativeCodec<Mxfp4LutOp, QuantInitLutOp>>(
            *tc, ctx, target, "exits/bangc::quant-lut-init");
        p.add<NativeCodec<E8M0PanelRangeOp, QuantE8m0GuardOp>>(
            *tc, ctx, target, "exits/bangc::quant-e8m0-guard");
        p.add<NativeCodec<DecodeMxfp4PanelOp, QuantDecodeBlockScaledOp>>(
            *tc, ctx, target, "exits/bangc::quant-block-scaled");
      };
  mxfp4PanelCodecPattern.dependentDialects = dialects;
  u.patterns.push_back({std::move(mxfp4PanelCodecPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution mxfp4PanelScalarPattern;
  mxfp4PanelScalarPattern.name = "mxfp4-panel-scalar";
  mxfp4PanelScalarPattern.at = "bangc@callable";
  mxfp4PanelScalarPattern.kind = PatternKind::Conversion;
  mxfp4PanelScalarPattern.populate =
      [](RewritePatternSet &p, TypeConverter *tc, const TargetProfile &) {
        p.add<ScalarDecode, ScalarLut, ScalarScaleRange>(*tc, p.getContext());
      };
  mxfp4PanelScalarPattern.dependentDialects = dialects;
  u.patterns.push_back({std::move(mxfp4PanelScalarPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
