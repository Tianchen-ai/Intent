#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/storage/dsa/Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace compilerinfra;
using namespace intentdsl::bangc_src;
using intentdsl::dsa::LocalApplyOp;

namespace {
Type elementType(Value value) {
  if (auto shaped = dyn_cast<ShapedType>(value.getType()))
    return shaped.getElementType();
  return value.getType();
}

Operation *singleScalar(LocalApplyOp op) {
  auto &body = op.getBody().front();
  if (!llvm::hasSingleElement(body.without_terminator()))
    return nullptr;
  auto yield = cast<intentdsl::dsa::Finish>(body.getTerminator());
  Operation &scalar = body.front();
  return yield.getValues()[0].getDefiningOp() == &scalar &&
                 llvm::equal(scalar.getOperands(), body.getArguments())
      ? &scalar : nullptr;
}

template <typename ScalarOp>
struct LocalScalarIntrinsic : OpConversionPattern<LocalApplyOp> {
  using OpConversionPattern<LocalApplyOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
    if (!isa_and_nonnull<ScalarOp>(singleScalar(op)))
      return failure();
    if (!op.getFull() || op.getIndexedInputsAttr() || op.getInputDivisorsAttr())
      return rewriter.notifyMatchFailure(op, "partial strip");
    Value source = operands.getInputs()[0], scalar = operands.getInputs()[1];
    if constexpr (ScalarOp::template hasTrait<OpTrait::IsCommutative>())
      if (!isa<MemRefType>(source.getType()))
        std::swap(source, scalar);
    Type type = elementType(operands.getOutput());
    if (!isa<MemRefType>(source.getType()) || type != elementType(source) ||
        type != scalar.getType() ||
        !type.isInteger(32))
      return rewriter.notifyMatchFailure(op, "intrinsic requires one NRAM input and one scalar");
    VecScalarOpcode intrinsic;
    if constexpr (std::is_same_v<ScalarOp, arith::ShRSIOp>)
      intrinsic = VecScalarOpcode::ArithmeticShiftRight;
    else if constexpr (std::is_same_v<ScalarOp, arith::AndIOp>)
      intrinsic = VecScalarOpcode::BitAnd;
    else if constexpr (std::is_same_v<ScalarOp, arith::SubIOp>) {
      Value zero = rewriter.create<arith::ConstantIntOp>(op.getLoc(), 0, 32);
      scalar = rewriter.create<arith::SubIOp>(op.getLoc(), zero, scalar);
      intrinsic = VecScalarOpcode::Add;
    }
    rewriter.create<VecScalarOp>(op.getLoc(), operands.getOutput(), source,
                                 scalar, operands.getLanes(), intrinsic);
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename ScalarOp>
struct LocalCastIntrinsic : OpConversionPattern<LocalApplyOp> {
  using OpConversionPattern<LocalApplyOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
    if (!isa_and_nonnull<ScalarOp>(singleScalar(op)))
      return failure();
    Value source = operands.getInputs().front(), dst = operands.getOutput();
    Type from = elementType(source), to = elementType(dst);
    constexpr bool fromInt = std::is_same_v<ScalarOp, arith::SIToFPOp>;
    if (!op.getFull() || operands.getScratch() || op.getIndexedInputsAttr() ||
        op.getInputDivisorsAttr() ||
        !isa<MemRefType>(source.getType()) ||
        !(fromInt ? from.isInteger(32) && to.isF32()
                  : from.isF32() && to.isF16()))
      return rewriter.notifyMatchFailure(op, "no native strip conversion for these types or lane count");
    rewriter.create<VecCastOp>(op.getLoc(), dst, source, operands.getLanes(),
                               fromInt ? VecCastKind::I32ToF32
                                       : VecCastKind::F32ToF16IEEE);
    rewriter.eraseOp(op);
    return success();
  }
};

struct LocalExactHalfCast : OpConversionPattern<LocalApplyOp> {
  LocalExactHalfCast(TypeConverter &converter, MLIRContext *context,
                     const TargetProfile &profile)
      : OpConversionPattern(converter, context, 3), profile(profile) {}

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto lanes = getConstantIntValue(args.getLanes());
    if (!isa_and_nonnull<arith::TruncFOp>(singleScalar(op)) || !op.getFull() ||
        args.getScratch() || op.getIndexedInputsAttr() ||
        op.getInputDivisorsAttr() || !lanes || *lanes <= 0 || *lanes % 64)
      return failure();
    Value src = args.getInputs().front(), dst = args.getOutput();
    if (!isa<MemRefType>(src.getType()) || !elementType(src).isF32() ||
        !elementType(dst).isF16())
      return failure();
    constexpr StringLiteral implementation = "exits/bangc::ieee-half-rn";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto narrow = b.create<VecHalfRnOp>(op.getLoc(), dst, src, args.getLanes());
    narrow->setAttr("ci.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

struct LocalI32Add : OpConversionPattern<LocalApplyOp> {
  using OpConversionPattern<LocalApplyOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    if (!isa_and_nonnull<arith::AddIOp>(singleScalar(op)) ||
        !op.getFull() || op.getIndexedInputsAttr() || op.getInputDivisorsAttr() ||
        !elementType(args.getOutput()).isInteger(32) ||
        !llvm::all_of(args.getInputs(), [](Value v) {
          return isa<MemRefType>(v.getType()) && elementType(v).isInteger(32);
        }))
      return failure();
    // Neuware bang_device_functions_decls.h, __bang_add(int*, ...).
    // On mtp_372 CNCC emits fuse.nram.s32 with a plain .add modifier.
    b.create<VecBinaryOp>(op.getLoc(), args.getOutput(), args.getInputs()[0],
                          args.getInputs()[1], args.getLanes(),
                          VecBinaryOpcode::Add);
    b.eraseOp(op);
    return success();
  }
};

template <typename ScalarOp>
struct LocalFloatBinary : OpConversionPattern<LocalApplyOp> {
  using OpConversionPattern<LocalApplyOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
    if (!isa_and_nonnull<ScalarOp>(singleScalar(op)))
      return failure();
    if (!op.getFull() || op.getIndexedInputsAttr() || op.getInputDivisorsAttr() ||
        !elementType(operands.getOutput()).isF32())
      return rewriter.notifyMatchFailure(op, "vector binary requires a complete f32 strip");
    Value lhs = operands.getInputs()[0], rhs = operands.getInputs()[1];
    bool lhsPanel = isa<MemRefType>(lhs.getType());
    bool rhsPanel = isa<MemRefType>(rhs.getType());
    if (!lhsPanel && !rhsPanel)
      return rewriter.notifyMatchFailure(op, "vector binary requires an NRAM input");
    constexpr bool subtract = std::is_same_v<ScalarOp, arith::SubFOp>;
    constexpr bool add = std::is_same_v<ScalarOp, arith::AddFOp>;
    auto loc = op.getLoc();
    Value output = operands.getOutput(), lanes = operands.getLanes();
    if (lhsPanel && rhsPanel) {
      auto kind = subtract ? VecBinaryOpcode::Sub
                           : add ? VecBinaryOpcode::Add : VecBinaryOpcode::Mul;
      rewriter.create<VecBinaryOp>(loc, output, lhs, rhs, lanes, kind);
    } else {
      auto kind = subtract ? VecScalarOpcode::Sub
                           : add ? VecScalarOpcode::Add : VecScalarOpcode::Mul;
      Value panel = lhsPanel ? lhs : rhs, scalar = lhsPanel ? rhs : lhs;
      if (subtract && !lhsPanel) {
        auto minusOne = rewriter.create<arith::ConstantFloatOp>(
            loc, llvm::APFloat(-1.0f), rewriter.getF32Type());
        rewriter.create<VecScalarOp>(loc, output, panel, minusOne, lanes,
                                     VecScalarOpcode::Mul);
        panel = output;
        kind = VecScalarOpcode::Add;
      }
      rewriter.create<VecScalarOp>(loc, output, panel, scalar, lanes, kind);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename ExpOp>
struct LocalExp : OpConversionPattern<LocalApplyOp> {
  LocalExp(TypeConverter &converter, MLIRContext *context, const TargetProfile &profile)
      : OpConversionPattern(converter, context, 2), profile(profile) {}

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Operation *scalar = singleScalar(op);
    if (!isa_and_nonnull<ExpOp>(scalar))
      return failure();
    Value source = args.getInputs().front();
    if (!args.getScratch() || !isa<MemRefType>(source.getType()) ||
        !elementType(source).isF32() || !elementType(args.getOutput()).isF32())
      return b.notifyMatchFailure(op, "requires f32 input and scratch in NRAM");
    bool approximate = hasFastMath(scalar, arith::FastMathFlags::afn,
                                   profile.numerical);
    constexpr bool baseTwo = std::is_same_v<ExpOp, math::Exp2Op>;
    StringRef key = approximate ? (baseTwo ? "approximate-exp2" : "approximate-exp")
                                : (baseTwo ? "exp2-u10" : "exp-u10");
    auto implementation = ("exits/bangc::" + key).str();
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto build = [&](auto opType) -> Operation * {
      return b.create<decltype(opType)>(op.getLoc(), args.getOutput(),
                                       args.getScratch(), source, args.getLive(),
                                       args.getLanes());
    };
    Operation *exp = approximate
        ? (baseTwo ? build(RowExp2AfnOp{}) : build(RowExpAfnOp{}))
        : (baseTwo ? build(RowExp2Op{}) : build(RowExpOp{}));
    if (approximate)
      exp->setAttr("fastmath", arith::FastMathFlagsAttr::get(
          b.getContext(), effectiveFastMath(scalar, profile.numerical.defaultFastMath)));
    exp->setAttr("ci.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

struct LocalMinimum : OpConversionPattern<LocalApplyOp> {
  LocalMinimum(TypeConverter &converter, MLIRContext *context, const TargetProfile &profile)
      : OpConversionPattern(converter, context, 2), profile(profile) {}

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    if (!isa_and_nonnull<arith::MinimumFOp>(singleScalar(op)) || !args.getScratch())
      return failure();
    auto inputs = args.getInputs();
    Value panel = inputs[0], bound = inputs[1];
    if (!isa<MemRefType>(panel.getType()))
      std::swap(panel, bound);
    if (!isa<MemRefType>(panel.getType()) || !elementType(panel).isF32() ||
        !bound.getType().isF32() || !elementType(args.getOutput()).isF32())
      return failure();
    constexpr StringLiteral impl = "exits/bangc::ieee-vec-min";
    if (auto error = profile.checkImplementation(impl))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto minimum = b.create<VecMinScalarOp>(op.getLoc(), args.getOutput(),
        args.getScratch(), panel, bound, args.getLive(), args.getLanes());
    minimum->setAttr("ci.implementation", b.getStringAttr(impl));
    bindPatternRuntimeSource(b, *op, profile, impl);
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

struct LocalLog : OpConversionPattern<LocalApplyOp> {
  LocalLog(TypeConverter &converter, MLIRContext *context,
           const TargetProfile &profile)
      : OpConversionPattern(converter, context, 2), profile(profile) {}

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    if (!isa_and_nonnull<math::LogOp>(singleScalar(op)))
      return failure();
    Value source = args.getInputs().front();
    if (!op.getFull() || !args.getScratch() || !isa<MemRefType>(source.getType()) ||
        !elementType(source).isF32() || !elementType(args.getOutput()).isF32())
      return b.notifyMatchFailure(op, "requires a full f32 strip and NRAM scratch");
    // row_log in exp.mlu uses CNCC __bang_active_loghp and repairs the
    // values outside the intrinsic's accuracy range with scalar logf.
    constexpr StringLiteral implementation = "exits/bangc::validated-log";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto log = b.create<RowLogOp>(op.getLoc(), args.getOutput(), args.getScratch(),
                                 source, args.getLive(), args.getLanes());
    log->setAttr("ci.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

struct LocalDivision : OpConversionPattern<LocalApplyOp> {
  LocalDivision(TypeConverter &converter, MLIRContext *context,
                const TargetProfile &profile)
      : OpConversionPattern(converter, context, 2), profile(profile) {}

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    if (!isa_and_nonnull<arith::DivFOp>(singleScalar(op)))
      return failure();
    Value numer = args.getInputs()[0], denom = args.getInputs()[1];
    bool numerPanel = isa<MemRefType>(numer.getType());
    bool denomPanel = isa<MemRefType>(denom.getType());
    if (!op.getFull() || !args.getScratch() || !(numerPanel || denomPanel) ||
        !elementType(numer).isF32() || !elementType(denom).isF32())
      return b.notifyMatchFailure(op, "requires a complete f32 strip and scratch");
    auto divisors = op.getInputDivisorsAttr();
    bool grouped = static_cast<bool>(divisors);
    int64_t groupRows = 1, width = 0;
    if (grouped) {
      auto count = args.getLanes().getDefiningOp<arith::ConstantIntOp>();
      width = divisors[1];
      if (divisors[0] != 1 || width <= 1 || !count ||
          count.value() % width || !numerPanel || !denomPanel)
        return b.notifyMatchFailure(op, "requires a fixed number of broadcast rows");
      groupRows = count.value() / width;
    }
    StringRef mode = grouped ? "vg" : !numerPanel ? "sv" : denomPanel ? "vv" : "vs";
    auto implementation = ("exits/bangc::ieee-div-rn-" + mode).str();
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto cI64 = [&](int64_t value) -> Value {
      return b.create<arith::ConstantIntOp>(op.getLoc(), value, 64);
    };
    auto div = b.create<VecDivRnOp>(
        op.getLoc(), args.getOutput(), numer, denom, args.getScratch(),
        grouped ? cI64(groupRows) : args.getLive(),
        grouped ? cI64(width) : args.getLanes(),
        b.getStringAttr(mode));
    div->setAttr("ci.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

template <typename CastOp>
struct LocalPanelCast : OpConversionPattern<LocalApplyOp> {
  LocalPanelCast(TypeConverter &converter, MLIRContext *context,
                 const TargetProfile &profile)
      : OpConversionPattern(converter, context, 2), profile(profile) {}

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    if (!isa_and_nonnull<CastOp>(singleScalar(op)))
      return failure();
    Value source = args.getInputs().front();
    auto lanes = getConstantIntValue(args.getLanes());
    if (!op.getFull() || !isa<MemRefType>(source.getType()) ||
        (!args.getScratch() && (!lanes || *lanes % 32)))
      return b.notifyMatchFailure(op, "requires complete staged panels");
    constexpr bool widening = std::is_same_v<CastOp, arith::ExtFOp>;
    Type narrow = elementType(widening ? source : args.getOutput());
    Type wide = elementType(widening ? args.getOutput() : source);
    if (!wide.isF32() || !(narrow.isF16() || narrow.isBF16()))
      return b.notifyMatchFailure(op, "requires fp16 or bf16 panel conversion");
    if (!widening && narrow.isF16() && !args.getScratch())
      return b.notifyMatchFailure(op, "use the scratch-free IEEE FP16 conversion");
    if (narrow.isF16()) {
      b.create<VecCastOp>(op.getLoc(), args.getOutput(), source, args.getLanes(),
                           widening ? VecCastKind::F16ToF32 : VecCastKind::F32ToF16);
    } else {
      constexpr StringLiteral implementation = "exits/bangc::bf16-tile-convert";
      if (auto error = profile.checkImplementation(implementation))
        return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
      SmallVector<Value> buffers{args.getOutput(), source};
      if (!widening && args.getScratch())
        buffers.push_back(args.getScratch());
      auto convert = b.create<Bf16TileOp>(
          op.getLoc(), buffers, args.getLive(), args.getLanes(),
          b.getStringAttr(widening ? "widen" : "narrow"));
      convert->setAttr("ci.implementation", b.getStringAttr(implementation));
      bindPatternRuntimeSource(b, *op, profile, implementation);
    }
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

// A contiguous selected interval can use nonoverlapping fills and one copy.
// The range is inferred from the scalar expression after strip placement.
struct LocalIntervalSelect : OpConversionPattern<LocalApplyOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto indexed = op.getIndexedInputsAttr();
    auto width = args.getLanes().getDefiningOp<arith::ConstantIntOp>();
    if (!op.getFull() || !indexed || indexed.size() != 1 ||
        !width || width.value() <= 0 || op.getInputDivisorsAttr() ||
        !elementType(args.getOutput()).isF32())
      return failure();
    Block &body = op.getBody().front();
    auto result = cast<intentdsl::dsa::Finish>(body.getTerminator()).getValues()[0];
    auto select = result.getDefiningOp<arith::SelectOp>();
    auto mask = select ? select.getCondition().getDefiningOp<arith::AndIOp>()
                       : arith::AndIOp{};
    if (!mask)
      return failure();
    auto lower = mask.getLhs().getDefiningOp<arith::CmpIOp>();
    auto upper = mask.getRhs().getDefiningOp<arith::CmpIOp>();
    if (!lower || !upper)
      return failure();
    using Predicate = arith::CmpIPredicate;
    if (lower.getPredicate() == Predicate::sle)
      std::swap(lower, upper);
    auto index = body.getArgument(indexed[0]);
    if (lower.getPredicate() != Predicate::sgt ||
        upper.getPredicate() != Predicate::sle ||
        lower.getLhs() != index || upper.getLhs() != index)
      return b.notifyMatchFailure(op, "select predicate is not a contiguous signed interval");
    auto input = [&](Value v) -> Value {
      auto argument = dyn_cast<BlockArgument>(v);
      return argument && argument.getOwner() == &body && argument != index
          ? args.getInputs()[argument.getArgNumber()] : Value{};
    };
    Value lo = input(lower.getRhs()), hi = input(upper.getRhs());
    Value source = input(select.getTrueValue()), pad = input(select.getFalseValue());
    auto i64 = [](Value v) { return v && v.getType().isInteger(64); };
    if (!i64(lo) || !i64(hi) || !source || !isa<MemRefType>(source.getType()) ||
        !elementType(source).isF32() || !pad || !pad.getType().isF32())
      return b.notifyMatchFailure(op, "requires scalar bounds and fill with a local f32 input");
    Location loc = op.getLoc();
    Value base = args.getInputs()[indexed[0]], count = args.getLanes();
    Value one = b.create<arith::ConstantIntOp>(loc, 1, 64);
    Value zero = b.create<arith::ConstantIntOp>(loc, 0, 64);
    Value last = b.create<arith::AddIOp>(
        loc, base, b.create<arith::SubIOp>(loc, count, one));
    auto endpoint = [&](Value bound) -> Value {
      Value clamped = b.create<arith::MaxSIOp>(
          loc, base, b.create<arith::MinSIOp>(loc, last, bound));
      Value length = b.create<arith::AddIOp>(
          loc, b.create<arith::SubIOp>(loc, clamped, base), one);
      Value below = b.create<arith::CmpIOp>(loc, Predicate::slt, bound, base);
      return b.create<arith::SelectOp>(loc, below, zero, length);
    };
    Value begin = endpoint(lo);
    Value end = b.create<arith::MaxSIOp>(loc, begin, endpoint(hi));
    auto address = [&](OpBuilder &at, Value ptr, Value offset) -> Value {
      return at.create<AddressOp>(loc, ptr.getType(), ptr, ValueRange{offset},
                                  ValueRange{one}, at.getI32IntegerAttr(64));
    };
    auto nonempty = [&](Value size, function_ref<void(OpBuilder &)> emit) {
      Value test = b.create<arith::CmpIOp>(loc, Predicate::sgt, size, zero);
      b.create<scf::IfOp>(loc, test, [&](OpBuilder &at, Location loc) {
        emit(at);
        at.create<scf::YieldOp>(loc);
      });
    };
    Value dest = args.getOutput();
    nonempty(begin, [&](OpBuilder &at) { at.create<FillOp>(loc, dest, begin, pad); });
    Value live = b.create<arith::SubIOp>(loc, end, begin);
    nonempty(live, [&](OpBuilder &at) {
      at.create<Memcpy1DOp>(loc, address(at, dest, begin), address(at, source, begin),
                            live, at.getStringAttr("NRAM2NRAM"), false);
    });
    Value tail = b.create<arith::SubIOp>(loc, count, end);
    nonempty(tail, [&](OpBuilder &at) {
      at.create<FillOp>(loc, address(at, dest, end), tail, pad);
    });
    b.eraseOp(op);
    return success();
  }
};

struct LocalElementwise : OpConversionPattern<LocalApplyOp> {
  LocalElementwise(TypeConverter &converter, MLIRContext *context,
                   const TargetProfile &profile)
      : OpConversionPattern(converter, context, 1), profile(profile) {}

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    Block &source = op.getBody().front();
    auto yield = cast<intentdsl::dsa::Finish>(source.getTerminator());
    Operation *scalar = singleScalar(op);
    bool widenBF = isa_and_nonnull<arith::ExtFOp>(scalar) &&
                   scalar->getOperand(0).getType().isBF16();
    bool narrowBF = isa_and_nonnull<arith::TruncFOp>(scalar) &&
                    scalar->getResult(0).getType().isBF16();
    constexpr StringLiteral bf16Implementation = "exits/bangc::bf16-scalar-convert";
    if (widenBF || narrowBF) {
      if (auto error = profile.checkImplementation(bf16Implementation))
        return rewriter.notifyMatchFailure(op, llvm::toString(std::move(error)));
      bindPatternRuntimeSource(rewriter, *op, profile, bf16Implementation);
    }
    Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value live = rewriter.create<arith::IndexCastOp>(
        loc, rewriter.getIndexType(), operands.getLive());
    rewriter.create<scf::ForOp>(
        loc, zero, live, one, ValueRange{},
        [&](OpBuilder &b, Location loc, Value iv, ValueRange) {
          Value lane = b.create<arith::IndexCastOp>(loc, b.getI64Type(), iv);
          IRMapping mapping;
          auto indexed = op.getIndexedInputsAttr();
          for (auto [i, input] : llvm::enumerate(operands.getInputs())) {
            Value value = input;
            Value arg = source.getArgument(i);
            if (isa<MemRefType>(value.getType())) {
              Value address = lane;
              if (auto divisors = op.getInputDivisorsAttr(); divisors && divisors[i] > 1) {
                Value divisor = b.create<arith::ConstantIntOp>(loc, divisors[i], 64);
                address = b.create<arith::DivUIOp>(loc, lane, divisor);
              }
              value = b.create<LoadScalarOp>(loc, elementType(value), value, address);
            } else if (indexed && llvm::is_contained(indexed.asArrayRef(), i))
              value = b.create<arith::AddIOp>(loc, value, lane);
            if (arg.getType().isIndex() && !value.getType().isIndex())
              value = b.create<arith::IndexCastOp>(loc, arg.getType(), value);
            mapping.map(arg, value);
          }
          if (widenBF || narrowBF) {
            auto convert = b.create<Bf16ScalarOp>(
                loc, scalar->getResult(0).getType(),
                ValueRange{mapping.lookup(scalar->getOperand(0))},
                b.getStringAttr(widenBF ? "widen" : "narrow"));
            convert->setAttr("ci.implementation", b.getStringAttr(bf16Implementation));
            mapping.map(scalar->getResult(0), convert.getResult());
          } else {
            for (Operation &site : source.without_terminator()) {
              if (isa<math::ExpOp, math::Exp2Op>(site)) {
                StringRef kind = isa<math::Exp2Op>(site) ? "exp2" : "exp";
                Value input = mapping.lookup(site.getOperand(0));
                auto math = b.create<ScalarMathOp>(
                    loc, site.getResult(0).getType(), ValueRange{input},
                    b.getStringAttr(kind));
                mapping.map(site.getResult(0), math.getResult());
              } else {
                b.clone(site, mapping);
              }
            }
          }
          Value result = mapping.lookup(yield.getValues()[0]);
          if (result.getType().isIndex())
            result = b.create<arith::IndexCastOp>(loc, b.getI64Type(), result);
          b.create<StoreScalarOp>(loc, operands.getOutput(), lane, result);
          b.create<scf::YieldOp>(loc);
        });
    if (operands.getLive() != operands.getLanes()) {
      Value lanes = rewriter.create<arith::IndexCastOp>(
          loc, rewriter.getIndexType(), operands.getLanes());
      Value pad = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getZeroAttr(elementType(operands.getOutput())));
      rewriter.create<scf::ForOp>(
          loc, live, lanes, one, ValueRange{},
          [&](OpBuilder &b, Location loc, Value iv, ValueRange) {
            Value lane = b.create<arith::IndexCastOp>(loc, b.getI64Type(), iv);
            b.create<StoreScalarOp>(loc, operands.getOutput(), lane, pad);
            b.create<scf::YieldOp>(loc);
          });
    }
    rewriter.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

struct ScalarFloorDiv : OpConversionPattern<arith::FloorDivSIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(arith::FloorDivSIOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
    if (!op.getType().isIntOrIndex())
      return rewriter.notifyMatchFailure(op, "expected scalar index arithmetic");
    rewriter.replaceOp(op, emitSignedFloorDiv(rewriter, op.getLoc(),
                                                operands.getLhs(),
                                                operands.getRhs()));
    return success();
  }
};

struct ScalarRsqrt : OpConversionPattern<math::RsqrtOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(math::RsqrtOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
    if (!op.getType().isF32())
      return rewriter.notifyMatchFailure(op, "expected an f32 scalar");
    rewriter.replaceOpWithNewOp<ScalarMathOp>(
        op, op.getType(), ValueRange{operands.getOperand()},
        rewriter.getStringAttr("rsqrt"));
    return success();
  }
};

using intentdsl::dsa::PeriodicScaleOp;

struct NativePeriodicScale : OpConversionPattern<PeriodicScaleOp> {
  NativePeriodicScale(TypeConverter &converter, MLIRContext *context,
                      const TargetProfile &profile)
      : OpConversionPattern(converter, context, 2), profile(profile) {}

  LogicalResult matchAndRewrite(PeriodicScaleOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto count = getConstantIntValue(args.getElements());
    auto period = getConstantIntValue(args.getPeriod());
    if (!count || !period || *period <= 0 || *period % 64 || *count % *period)
      return b.notifyMatchFailure(op, "requires complete hardware cycles");
    constexpr StringLiteral impl = "exits/bangc::cycle-mul";
    if (auto error = profile.checkImplementation(impl))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto scale = b.create<CycleMulOp>(op.getLoc(), args.getOutput(), args.getInput(),
                                     args.getScales(), args.getElements(), args.getPeriod());
    scale->setAttr("ci.implementation", b.getStringAttr(impl));
    bindPatternRuntimeSource(b, *op, profile, impl);
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

struct ScalarPeriodicScale : OpConversionPattern<PeriodicScaleOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(PeriodicScaleOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto loc = op.getLoc();
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    Value count = b.create<arith::IndexCastOp>(loc, b.getIndexType(), args.getElements());
    b.create<scf::ForOp>(loc, zero, count, one, ValueRange{},
        [&](OpBuilder &at, Location, Value iv, ValueRange) {
          Value i = at.create<arith::IndexCastOp>(loc, at.getI64Type(), iv);
          Value lane = at.create<arith::RemUIOp>(loc, i, args.getPeriod());
          Value a = at.create<LoadScalarOp>(loc, at.getF32Type(), args.getInput(), i);
          Value scale = at.create<LoadScalarOp>(loc, at.getF32Type(), args.getScales(), lane);
          Value product = at.create<arith::MulFOp>(loc, a, scale);
          at.create<StoreScalarOp>(loc, args.getOutput(), i, product);
          at.create<scf::YieldOp>(loc);
        });
    b.eraseOp(op);
    return success();
  }
};
} // namespace

Value emitSignedFloorDiv(OpBuilder &b, Location loc, Value lhs, Value rhs) {
  Type type = lhs.getType();
  auto integer = [&](int64_t n) -> Value {
    return b.create<arith::ConstantOp>(loc, b.getIntegerAttr(type, n));
  };
  Value zero = integer(0), one = integer(1);
  Value q = b.create<arith::DivSIOp>(loc, lhs, rhs);
  Value r = b.create<arith::RemSIOp>(loc, lhs, rhs);
  Value nz = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, r, zero);
  Value sign = b.create<arith::XOrIOp>(loc, r, rhs);
  Value diff = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, sign, zero);
  Value adjust = b.create<arith::AndIOp>(loc, nz, diff);
  return b.create<arith::SelectOp>(loc, adjust,
                                  b.create<arith::SubIOp>(loc, q, one), q);
}

void localApplyPatterns(Unit &u, DialectGate &gate) {
  std::string periodic = PeriodicScaleOp::getOperationName().str();
  gate.illegalOps.insert(periodic);
  compilerinfra::PatternContribution localPeriodicScalePattern;
  localPeriodicScalePattern.name = "local-periodic-scale";
  localPeriodicScalePattern.at = "bangc@callable";
  localPeriodicScalePattern.kind = PatternKind::Conversion;
  localPeriodicScalePattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        patterns.add<NativePeriodicScale>(*converter, patterns.getContext(), profile);
      };
  localPeriodicScalePattern.dependentDialects =
      [](DialectRegistry &r) {
        r.insert<BangcSrcDialect, arith::ArithDialect>();
      };
  u.patterns.push_back({std::move(localPeriodicScalePattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution localPeriodicScaleScalarPattern;
  localPeriodicScaleScalarPattern.name = "local-periodic-scale-scalar";
  localPeriodicScaleScalarPattern.at = "bangc@callable";
  localPeriodicScaleScalarPattern.kind = PatternKind::Conversion;
  localPeriodicScaleScalarPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &) {
        patterns.add<ScalarPeriodicScale>(*converter, patterns.getContext());
      };
  localPeriodicScaleScalarPattern.dependentDialects =
      [](DialectRegistry &r) {
        r.insert<BangcSrcDialect, arith::ArithDialect, scf::SCFDialect>();
      };
  u.patterns.push_back(
      {std::move(localPeriodicScaleScalarPattern), COMPILERINFRA_SOURCE});
  const auto root = LocalApplyOp::getOperationName().str();
  gate.illegalOps.insert(root);
  const auto floorDiv = arith::FloorDivSIOp::getOperationName().str();
  gate.illegalOps.insert(floorDiv);
  const auto rsqrt = math::RsqrtOp::getOperationName().str();
  gate.illegalOps.insert(rsqrt);
  // CNCC 4.7.2/mtp_372 accepts __bang_rsqrt for NRAM vectors, but
  // its scalar <math.h> declares sqrtf and has no rsqrtf. ScalarMath's
  // rsqrt expands to 1.0f / sqrtf(x).
  compilerinfra::PatternContribution localIeeeMinimumPattern;
  localIeeeMinimumPattern.name = "local-ieee-minimum";
  localIeeeMinimumPattern.at = "bangc@callable";
  localIeeeMinimumPattern.kind = PatternKind::Conversion;
  localIeeeMinimumPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        patterns.add<LocalMinimum>(*converter, patterns.getContext(), profile);
      };
  localIeeeMinimumPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect>();
      };
  u.patterns.push_back({std::move(localIeeeMinimumPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution scalarRsqrtPattern;
  scalarRsqrtPattern.name = "scalar-rsqrt";
  scalarRsqrtPattern.at = "bangc@callable";
  scalarRsqrtPattern.kind = PatternKind::Conversion;
  scalarRsqrtPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &) {
        patterns.add<ScalarRsqrt>(*converter, patterns.getContext());
      };
  scalarRsqrtPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<math::MathDialect, BangcSrcDialect>();
      };
  u.patterns.push_back({std::move(scalarRsqrtPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution scalarFloorDivPattern;
  scalarFloorDivPattern.name = "scalar-floor-div";
  scalarFloorDivPattern.at = "bangc@callable";
  scalarFloorDivPattern.kind = PatternKind::Conversion;
  scalarFloorDivPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &) {
        patterns.add<ScalarFloorDiv>(*converter, patterns.getContext());
      };
  scalarFloorDivPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<arith::ArithDialect>();
      };
  u.patterns.push_back({std::move(scalarFloorDivPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution localElementwisePattern;
  localElementwisePattern.name = "local-elementwise";
  localElementwisePattern.at = "bangc@callable";
  localElementwisePattern.kind = PatternKind::Conversion;
  localElementwisePattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        patterns.add<LocalElementwise>(*converter, patterns.getContext(), profile);
      };
  localElementwisePattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect, scf::SCFDialect>();
      };
  u.patterns.push_back({std::move(localElementwisePattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution localIntervalSelectPattern;
  localIntervalSelectPattern.name = "local-interval-select";
  localIntervalSelectPattern.at = "bangc@callable";
  localIntervalSelectPattern.kind = PatternKind::Conversion;
  localIntervalSelectPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &) {
        patterns.add<LocalIntervalSelect>(*converter, patterns.getContext(), 2);
      };
  localIntervalSelectPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect, scf::SCFDialect>();
      };
  u.patterns.push_back({std::move(localIntervalSelectPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution localPanelCastPattern;
  localPanelCastPattern.name = "local-panel-cast";
  localPanelCastPattern.at = "bangc@callable";
  localPanelCastPattern.kind = PatternKind::Conversion;
  localPanelCastPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        patterns.add<LocalExactHalfCast, LocalPanelCast<arith::ExtFOp>,
                     LocalPanelCast<arith::TruncFOp>>(
            *converter, patterns.getContext(), profile);
      };
  localPanelCastPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect>();
      };
  u.patterns.push_back({std::move(localPanelCastPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution localStripDivPattern;
  localStripDivPattern.name = "local-strip-div";
  localStripDivPattern.at = "bangc@callable";
  localStripDivPattern.kind = PatternKind::Conversion;
  localStripDivPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        patterns.add<LocalDivision>(*converter, patterns.getContext(), profile);
      };
  localStripDivPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect>();
      };
  u.patterns.push_back({std::move(localStripDivPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution localExpPattern;
  localExpPattern.name = "local-exp";
  localExpPattern.at = "bangc@callable";
  localExpPattern.kind = PatternKind::Conversion;
  localExpPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        patterns.add<LocalExp<math::ExpOp>, LocalExp<math::Exp2Op>>(
            *converter, patterns.getContext(), profile);
      };
  localExpPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect>();
      };
  u.patterns.push_back({std::move(localExpPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution localLogPattern;
  localLogPattern.name = "local-log";
  localLogPattern.at = "bangc@callable";
  localLogPattern.kind = PatternKind::Conversion;
  localLogPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        patterns.add<LocalLog>(*converter, patterns.getContext(), profile);
      };
  localLogPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, math::MathDialect>();
      };
  u.patterns.push_back({std::move(localLogPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution localIntrinsicsPattern;
  localIntrinsicsPattern.name = "local-intrinsics";
  localIntrinsicsPattern.at = "bangc@callable";
  localIntrinsicsPattern.kind = PatternKind::Conversion;
  localIntrinsicsPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &) {
        patterns.add<LocalScalarIntrinsic<arith::ShRSIOp>,
                     LocalScalarIntrinsic<arith::AndIOp>,
                     LocalScalarIntrinsic<arith::SubIOp>,
                     LocalI32Add,
                     LocalFloatBinary<arith::AddFOp>,
                     LocalFloatBinary<arith::SubFOp>,
                     LocalFloatBinary<arith::MulFOp>,
                     LocalCastIntrinsic<arith::SIToFPOp>,
                     LocalCastIntrinsic<arith::TruncFOp>>(
            *converter, patterns.getContext(), 2);
      };
  localIntrinsicsPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect>();
      };
  u.patterns.push_back({std::move(localIntrinsicsPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
