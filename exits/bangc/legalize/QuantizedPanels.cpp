#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/StorageLayout.h"
#include "intentdsl/levels/storage/dsa/Dialect.h.inc"
#include "intentdsl/levels/storage/dsa/ir/Mxfp4.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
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
template <typename Op, typename Native, bool Specialized = false>
struct NativeCodec : OpConversionPattern<Op> {
  NativeCodec(TypeConverter &converter, MLIRContext *context,
              const TargetProfile &profile, StringRef implementation)
      : OpConversionPattern<Op>(converter, context, Specialized ? 3 : 2), profile(profile),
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
    int64_t rows = 0, width = 0, pitch = 0;
    if constexpr (std::is_same_v<Op, Mxfp4LutOp>) {
      operands = {args.getLut(), i32(1), i32(4), i32(0),
                  args.getLowShift(), args.getHighShift()};
    } else if constexpr (std::is_same_v<Op, DecodeMxfp4PanelOp>) {
      if (static_cast<bool>(args.getDenseOutput()) != Specialized)
        return b.notifyMatchFailure(op, Specialized ? "requires a dense staging buffer"
                                               : "destination rows require padding");
      if constexpr (Specialized) {
        auto rowCount = getConstantIntValue(op.getRows());
        auto groups = getConstantIntValue(op.getGroups());
        auto lanes = getConstantIntValue(op.getLanes());
        auto dest = cast<MemRefType>(args.getOutput().getType());
        auto staging = cast<MemRefType>(args.getDenseOutput().getType());
        if (!rowCount || *rowCount <= 0 || !groups || *groups <= 0 ||
            !lanes || *lanes <= 0 || !dest.hasStaticShape() ||
            !staging.hasStaticShape())
          return b.notifyMatchFailure(op, "requires static panel and buffer sizes");
        rows = *rowCount;
        width = *groups * *lanes;
        pitch = dest.getNumElements() / rows;
        if (pitch <= width || dest.getNumElements() % rows ||
            staging.getNumElements() < rows * width)
          return b.notifyMatchFailure(op, "incompatible dense and pitched panel sizes");
      }
      Value layout = op.getColumnRecords()
          ? Value(b.create<arith::SelectOp>(loc, args.getGroupScales(), i32(2), i32(1)))
          : i32(0);
      Value output = Specialized ? args.getDenseOutput() : args.getOutput();
      operands = {output, args.getPacked(), args.getScales(), args.getLut(),
                  args.getIndices(), args.getScaleScratch(), args.getTranspose(),
                  args.getLive(), args.getRows(), args.getGroups(), args.getLanes(),
                  args.getScaleBias(), layout};
    } else {
      if constexpr (Specialized && std::is_same_v<Op, intentdsl::dsa::Q4KPanelDotOp>) {
        constexpr int64_t bytes = intentdsl::kir::Q4KRecord::bytes;
        auto records = cast<MemRefType>(args.getRecords().getType());
        if (!records.hasStaticShape() || records.getNumElements() < 64 * bytes ||
            getConstantIntValue(args.getPitch()) != bytes)
          return b.notifyMatchFailure(op, "requires a padded 64-row Q4_K panel");
      }
      if constexpr (Specialized &&
                    std::is_same_v<Op, intentdsl::dsa::Record2PlaneDotOp>) {
        auto records = cast<MemRefType>(args.getRecords().getType());
        auto transposed = cast<MemRefType>(args.getTransposed().getType());
        if (!records.hasStaticShape() || records.getNumElements() < 64 * 256 ||
            !transposed.hasStaticShape() ||
            transposed.getNumElements() < 64 * 256 ||
            getConstantIntValue(args.getPitch()) != 256)
          return b.notifyMatchFailure(
              op, "requires a 256-byte pitched 64-row record panel");
      }
      llvm::append_range(operands, args.getOperands());
    }
    OperationState state(loc, Native::getOperationName());
    state.addOperands(operands);
    state.addTypes(op->getResultTypes());
    state.addAttribute("ci.implementation", b.getStringAttr(implementation));
    auto *native = b.create(state);
    bindPatternRuntimeSource(b, *op, profile, implementation);
    if constexpr (Specialized && std::is_same_v<Op, DecodeMxfp4PanelOp>) {
      auto count = [&](int64_t n) -> Value {
        return b.create<arith::ConstantIntOp>(loc, n, 64);
      };
      Value zero = b.create<arith::ConstantOp>(loc, b.getF16FloatAttr(0));
      b.create<intentdsl::dsa::LocalFillOp>(loc, args.getOutput(),
                                          count(rows * pitch), zero);
      b.create<intentdsl::dsa::FenceOp>(loc, intentdsl::dsa::FenceScope::Compute);
      b.create<intentdsl::dsa::StridedTransferOp>(
          loc, args.getOutput(), args.getDenseOutput(), count(width),
          count(pitch), count(width), count(rows - 1), false);
      b.create<intentdsl::dsa::FenceOp>(loc, intentdsl::dsa::FenceScope::Transfer);
    }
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

struct ScalarRecord2PlaneLut
    : OpConversionPattern<intentdsl::dsa::Record2PlaneLutOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::dsa::Record2PlaneLutOp op,
                                OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto loc = op.getLoc();
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value two = b.create<arith::ConstantIndexOp>(loc, 2);
    Value four = b.create<arith::ConstantIndexOp>(loc, 4);
    Value n256 = b.create<arith::ConstantIndexOp>(loc, 256);
    Value step = b.create<arith::ConstantIndexOp>(loc, 1);
    Value one32 = b.create<arith::ConstantIntOp>(loc, 1, 32);
    Value mask0 = b.create<arith::SubIOp>(
        loc, b.create<arith::ShLIOp>(loc, one32, args.getBits0()), one32);
    Value mask1 = b.create<arith::SubIOp>(
        loc, b.create<arith::ShLIOp>(loc, one32, args.getBits1()), one32);
    b.create<scf::ForOp>(
        loc, zero, two, step, ValueRange{},
        [&](OpBuilder &o, Location, Value qm, ValueRange) {
          Value qm32 = o.create<arith::IndexCastOp>(loc, o.getI32Type(), qm);
          Value sh = o.create<arith::MulIOp>(loc, qm32, args.getShiftUnit0());
          Value base = o.create<arith::MulIOp>(loc, qm, n256);
          o.create<scf::ForOp>(
              loc, zero, n256, step, ValueRange{},
              [&](OpBuilder &at, Location, Value byteIdx, ValueRange) {
                Value code =
                    at.create<arith::IndexCastOp>(loc, at.getI32Type(), byteIdx);
                Value shifted = at.create<arith::ShRUIOp>(loc, code, sh);
                Value masked = at.create<arith::AndIOp>(loc, shifted, mask0);
                Value centered =
                    at.create<arith::SubIOp>(loc, masked, args.getZeroBias());
                Value val16 =
                    at.create<arith::TruncIOp>(loc, at.getI16Type(), centered);
                Value dstIdx = at.create<arith::IndexCastOp>(
                    loc, at.getI64Type(),
                    at.create<arith::AddIOp>(loc, base, byteIdx));
                at.create<StoreScalarOp>(loc, args.getLut(), dstIdx, val16);
                at.create<scf::YieldOp>(loc);
              });
          o.create<scf::YieldOp>(loc);
        });
    b.create<scf::ForOp>(
        loc, zero, four, step, ValueRange{},
        [&](OpBuilder &o, Location, Value q, ValueRange) {
          Value q32 = o.create<arith::IndexCastOp>(loc, o.getI32Type(), q);
          Value sh = o.create<arith::MulIOp>(loc, q32, args.getShiftUnit1());
          Value slot = o.create<arith::AddIOp>(loc, two, q);
          Value base = o.create<arith::MulIOp>(loc, slot, n256);
          o.create<scf::ForOp>(
              loc, zero, n256, step, ValueRange{},
              [&](OpBuilder &at, Location, Value byteIdx, ValueRange) {
                Value code =
                    at.create<arith::IndexCastOp>(loc, at.getI32Type(), byteIdx);
                Value shifted = at.create<arith::ShRUIOp>(loc, code, sh);
                Value masked = at.create<arith::AndIOp>(loc, shifted, mask1);
                Value hi =
                    at.create<arith::ShLIOp>(loc, masked, args.getDestOffset1());
                Value val16 =
                    at.create<arith::TruncIOp>(loc, at.getI16Type(), hi);
                Value dstIdx = at.create<arith::IndexCastOp>(
                    loc, at.getI64Type(),
                    at.create<arith::AddIOp>(loc, base, byteIdx));
                at.create<StoreScalarOp>(loc, args.getLut(), dstIdx, val16);
                at.create<scf::YieldOp>(loc);
              });
          o.create<scf::YieldOp>(loc);
        });
    b.eraseOp(op);
    return success();
  }
};
} // namespace

void quantizedPanelPatterns(Unit &u, DialectGate &gate) {
  using intentdsl::dsa::EncodeQ8KPanelOp;
  using intentdsl::dsa::Q4KPanelDotOp;
  using intentdsl::dsa::Record2PlaneDotOp;
  using intentdsl::dsa::Record2PlaneLutOp;
  for (auto root :
       {EncodeQ8KPanelOp::getOperationName(), Q4KPanelDotOp::getOperationName(),
        Record2PlaneLutOp::getOperationName(),
        Record2PlaneDotOp::getOperationName()})
    gate.illegalOps.insert(root.str());
  for (bool vector : {true, false}) {
    PatternContribution record;
    record.name = vector ? "packed-record-vector" : "packed-record-scalar";
    record.at = "bangc@callable";
    record.kind = PatternKind::Conversion;
    record.populate = [vector](RewritePatternSet &patterns, TypeConverter *tc,
                               const TargetProfile &target) {
      auto *ctx = patterns.getContext();
      if (vector) {
        patterns.add<NativeCodec<EncodeQ8KPanelOp, Q8KEncodeOp, true>>(
            *tc, ctx, target, "exits/bangc::q8k-panel");
        patterns.add<NativeCodec<Q4KPanelDotOp, Q4KDotOp, true>>(
            *tc, ctx, target, "exits/bangc::q4k-panel");
        patterns.add<NativeCodec<Record2PlaneLutOp, QuantInit2PlaneLutOp>>(
            *tc, ctx, target, "exits/bangc::quant-record-2plane-lut");
        patterns.add<
            NativeCodec<Record2PlaneDotOp, intentdsl::bangc_src::Record2PlaneDotOp, true>>(
            *tc, ctx, target, "exits/bangc::record-2plane-panel");
      } else {
        patterns.add<NativeCodec<EncodeQ8KPanelOp, Q8KEncodeScalarOp>>(
            *tc, ctx, target, "exits/bangc::q8k-scalar");
        patterns.add<NativeCodec<Q4KPanelDotOp, Q4KDotScalarOp>>(
            *tc, ctx, target, "exits/bangc::q4k-scalar");
        patterns.add<ScalarRecord2PlaneLut>(*tc, ctx, 1);
        patterns.add<NativeCodec<Record2PlaneDotOp, Record2PlaneDotScalarOp>>(
            *tc, ctx, target, "exits/bangc::record-2plane-scalar");
      }
    };
    record.dependentDialects = [](DialectRegistry &r) {
      r.insert<BangcSrcDialect, intentdsl::dsa::SupplyDialect,
               arith::ArithDialect, scf::SCFDialect>();
    };
    u.patterns.push_back({std::move(record), COMPILERINFRA_SOURCE});
  }
  std::vector<std::string> roots{Mxfp4LutOp::getOperationName().str(),
      E8M0PanelRangeOp::getOperationName().str(), DecodeMxfp4PanelOp::getOperationName().str()};
  gate.illegalOps.insert(roots.begin(), roots.end());
  auto dialects = [](DialectRegistry &r) {
    r.insert<BangcSrcDialect, intentdsl::dsa::SupplyDialect, arith::ArithDialect,
             scf::SCFDialect>();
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
  compilerinfra::PatternContribution paddedCodec;
  paddedCodec.name = "mxfp4-padded-panel-codec";
  paddedCodec.at = "bangc@callable";
  paddedCodec.kind = PatternKind::Conversion;
  paddedCodec.populate =
      [](RewritePatternSet &p, TypeConverter *tc, const TargetProfile &target) {
        p.add<NativeCodec<DecodeMxfp4PanelOp, QuantDecodeBlockScaledOp, true>>(
            *tc, p.getContext(), target, "exits/bangc::quant-block-scaled");
      };
  paddedCodec.dependentDialects = dialects;
  u.patterns.push_back({std::move(paddedCodec), COMPILERINFRA_SOURCE});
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
