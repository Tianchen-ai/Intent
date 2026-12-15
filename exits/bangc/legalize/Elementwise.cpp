#include "../ir/Alignment.h"
#include "Rows.h"
#include "LocalMap.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace compilerinfra;
using namespace intentdsl::bangc_src;

namespace {
Type elementType(Value value) {
  if (auto shaped = dyn_cast<ShapedType>(value.getType()))
    return shaped.getElementType();
  return value.getType();
}

template <typename ScalarOp>
struct LocalScalarIntrinsic : LocalMapConversion<ScalarOp> {
  using LocalMapConversion<ScalarOp>::LocalMapConversion;

  LogicalResult lowerMap(ScalarOp, LocalMapOp op, LocalMapOp::Adaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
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
    auto loc = op.getLoc();
    Value output = operands.getOutput(), lanes = operands.getLanes();
    if constexpr (std::is_same_v<ScalarOp, arith::ShRSIOp>) {
      rewriter.create<VecShiftRightArithmeticOp>(loc, output, source, scalar, lanes);
    } else if constexpr (std::is_same_v<ScalarOp, arith::ShLIOp>) {
      auto shift = getConstantIntValue(scalar);
      if (!shift || *shift < 0 || *shift >= 32)
        return rewriter.notifyMatchFailure(op, "requires constant i32 shift in [0, 32)");
      Value factor = rewriter.create<arith::ConstantIntOp>(
          loc, int32_t(uint32_t(1) << *shift), 32);
      rewriter.create<VecScalarOp>(loc, output, source, factor, lanes,
                                   VecScalarOpcode::Mul);
    } else if constexpr (std::is_same_v<ScalarOp, arith::AndIOp>) {
      rewriter.create<VecScalarOp>(loc, output, source, scalar, lanes,
                                   VecScalarOpcode::BitAnd);
    } else if constexpr (std::is_same_v<ScalarOp, arith::XOrIOp>) {
      rewriter.create<VecScalarOp>(loc, output, source, scalar, lanes,
                                   VecScalarOpcode::BitXor);
    } else if constexpr (std::is_same_v<ScalarOp, arith::AddIOp>) {
      rewriter.create<VecScalarOp>(loc, output, source, scalar, lanes,
                                   VecScalarOpcode::Add);
    } else if constexpr (std::is_same_v<ScalarOp, arith::MulIOp>) {
      rewriter.create<VecScalarOp>(loc, output, source, scalar, lanes,
                                   VecScalarOpcode::Mul);
    } else {
      Value zero = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
      scalar = rewriter.create<arith::SubIOp>(loc, zero, scalar);
      rewriter.create<VecScalarOp>(loc, output, source, scalar, lanes,
                                   VecScalarOpcode::Add);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename ScalarOp>
struct LocalCastIntrinsic : LocalMapConversion<ScalarOp> {
  using LocalMapConversion<ScalarOp>::LocalMapConversion;

  LogicalResult lowerMap(ScalarOp, LocalMapOp op, LocalMapOp::Adaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
    Value source = operands.getInputs().front(), dst = operands.getOutput();
    Type from = elementType(source), to = elementType(dst);
    constexpr bool fromInt = std::is_same_v<ScalarOp, arith::SIToFPOp>;
    constexpr bool widenHalf = std::is_same_v<ScalarOp, arith::ExtFOp>;
    if (!op.getFull() || operands.getScratch() || op.getIndexedInputsAttr() ||
        op.getInputDivisorsAttr() ||
        !isa<MemRefType>(source.getType()) ||
        !(fromInt     ? from.isInteger(32) && to.isF32()
          : widenHalf ? from.isF16() && to.isF32()
                      : from.isF32() && to.isF16()))
      return rewriter.notifyMatchFailure(op, "no native strip conversion for these types or lane count");
    if constexpr (fromInt)
      rewriter.create<VecI32ToF32Op>(op.getLoc(), dst, source, operands.getLanes());
    else if constexpr (widenHalf)
      rewriter.create<VecF16ToF32Op>(op.getLoc(), dst, source, operands.getLanes());
    else
      rewriter.create<VecF32ToF16RneOp>(op.getLoc(), dst, source, operands.getLanes());
    rewriter.eraseOp(op);
    return success();
  }
};

struct LocalExactHalfCast : LocalMapConversion<arith::TruncFOp> {
  LocalExactHalfCast(TypeConverter &converter, MLIRContext *context,
                     const TargetProfile &profile)
      : LocalMapConversion<arith::TruncFOp>(converter, context, 3), profile(profile) {}

  LogicalResult lowerMap(arith::TruncFOp, LocalMapOp op, LocalMapOp::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    auto lanes = getConstantIntValue(args.getLanes());
    if (!op.getFull() ||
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

// The scalar legalization of maximum preserves NaNs in both operands.
// Recover this operation before the generic lane loop consumes the map.
struct LocalHalfPositive : LocalMapConversion<arith::TruncFOp, resultMap> {
  using LocalMapConversion::LocalMapConversion;

  static Value skipNanArm(Value value, Value operand) {
    auto sel = value.getDefiningOp<arith::SelectOp>();
    if (!sel || sel.getTrueValue() != operand)
      return {};
    auto cmp = sel.getCondition().getDefiningOp<arith::CmpFOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpFPredicate::UNE ||
        cmp.getLhs() != operand || cmp.getRhs() != operand)
      return {};
    return sel.getFalseValue();
  }

  LogicalResult lowerMap(arith::TruncFOp root, LocalMapOp op,
                         LocalMapOp::Adaptor args,
                         ConversionPatternRewriter &b) const override {
    auto lanes = getConstantIntValue(args.getLanes());
    if (!op.getFull() || op.getIndexedInputsAttr() || op.getInputDivisorsAttr() ||
        !lanes || *lanes <= 0 || *lanes % 64 || args.getInputs().size() != 1 ||
        !root.getType().isF16() || !root.getIn().getType().isF32())
      return failure();
    // The comparison writes its mask into dst before multiplying by src.
    Value src = op.getInputs().front();
    if (!src.getDefiningOp<intentdsl::dsa::LocalAllocOp>() ||
        !op.getOutput().getDefiningOp<intentdsl::dsa::LocalAllocOp>() ||
        src == op.getOutput() || !elementType(src).isF16())
      return failure();
    auto first = root.getIn().getDefiningOp<arith::SelectOp>();
    if (!first)
      return failure();
    Value x = first.getTrueValue();
    auto extend = x.getDefiningOp<arith::ExtFOp>();
    if (!extend || extend.getIn() != op.getBody().front().getArgument(0))
      return failure();
    Value rest = skipNanArm(root.getIn(), x);
    auto second = rest ? rest.getDefiningOp<arith::SelectOp>() : arith::SelectOp();
    if (!second)
      return failure();
    Value zero = second.getTrueValue();
    auto promoted = zero.getDefiningOp<arith::ExtFOp>();
    if (!promoted || !matchPattern(promoted.getIn(), m_PosZeroFloat()))
      return failure();
    Value value = skipNanArm(rest, zero);
    auto max = value ? value.getDefiningOp<arith::MaxNumFOp>() : arith::MaxNumFOp();
    if (!max || max.getLhs() != x || max.getRhs() != zero)
      return failure();
    b.create<PositiveHalfOrNanOp>(op.getLoc(), args.getOutput(),
                                  args.getInputs().front(), args.getLanes());
    b.eraseOp(op);
    return success();
  }
};

template <typename ScalarOp>
struct LocalI32Binary : LocalMapConversion<ScalarOp> {
  using LocalMapConversion<ScalarOp>::LocalMapConversion;

  LogicalResult lowerMap(ScalarOp, LocalMapOp op, LocalMapOp::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    if (!op.getFull() || op.getIndexedInputsAttr() || op.getInputDivisorsAttr() ||
        args.getInputs().size() != 2 ||
        !elementType(args.getOutput()).isInteger(32) ||
        !llvm::all_of(args.getInputs(), [](Value v) {
          return isa<MemRefType>(v.getType()) && elementType(v).isInteger(32);
        }))
      return failure();
    if constexpr (std::is_same_v<ScalarOp, arith::ShRSIOp>) {
      b.create<VecShiftRightArithmeticVecOp>(op.getLoc(), args.getOutput(),
                                             args.getInputs()[0],
                                             args.getInputs()[1],
                                             args.getLanes());
    } else {
      constexpr auto opcode = std::is_same_v<ScalarOp, arith::AddIOp>
                                  ? VecBinaryOpcode::Add
                              : std::is_same_v<ScalarOp, arith::SubIOp>
                                  ? VecBinaryOpcode::Sub
                              : std::is_same_v<ScalarOp, arith::MulIOp>
                                  ? VecBinaryOpcode::Mul
                              : std::is_same_v<ScalarOp, arith::XOrIOp>
                                  ? VecBinaryOpcode::BitXor
                                  : VecBinaryOpcode::BitAnd;
      b.create<VecBinaryOp>(op.getLoc(), args.getOutput(), args.getInputs()[0],
                            args.getInputs()[1], args.getLanes(), opcode);
    }
    b.eraseOp(op);
    return success();
  }
};

template <typename ScalarOp>
struct LocalFloatBinary : LocalMapConversion<ScalarOp> {
  using LocalMapConversion<ScalarOp>::LocalMapConversion;

  LogicalResult lowerMap(ScalarOp, LocalMapOp op, LocalMapOp::Adaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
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
      Value panel = lhsPanel ? lhs : rhs, scalar = lhsPanel ? rhs : lhs;
      if constexpr (subtract) {
        if (lhsPanel) {
          rewriter.create<VecAddNegatedScalarOp>(loc, output, panel, scalar, lanes);
        } else {
          auto minusOne = rewriter.create<arith::ConstantFloatOp>(
              loc, llvm::APFloat(-1.0f), rewriter.getF32Type());
          rewriter.create<VecScalarOp>(loc, output, panel, minusOne, lanes,
                                       VecScalarOpcode::Mul);
          rewriter.create<VecScalarOp>(loc, output, output, scalar, lanes,
                                       VecScalarOpcode::Add);
        }
      } else {
        rewriter.create<VecScalarOp>(loc, output, panel, scalar, lanes,
                                     add ? VecScalarOpcode::Add : VecScalarOpcode::Mul);
      }
    }
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename ScalarOp>
struct LocalFloatSign : LocalMapConversion<ScalarOp> {
  using LocalMapConversion<ScalarOp>::LocalMapConversion;

  LogicalResult lowerMap(ScalarOp, LocalMapOp op, LocalMapOp::Adaptor args,
                         ConversionPatternRewriter &b) const override {
    if (!op.getFull() || op.getIndexedInputsAttr() ||
        op.getInputDivisorsAttr() || args.getInputs().size() != 1)
      return failure();
    Value src = args.getInputs().front(), dst = args.getOutput();
    if (!isa<MemRefType>(src.getType()) || !elementType(src).isF32() ||
        !elementType(dst).isF32())
      return failure();
    Location loc = op.getLoc();
    auto dstMem = cast<MemRefType>(dst.getType());
    auto i32PtrTy = MemRefType::get({ShapedType::kDynamic}, b.getI32Type(),
                                    AffineMap{}, dstMem.getMemorySpace());
    Value zero = b.create<arith::ConstantIntOp>(loc, 0, 64);
    Value dstI32 = b.create<NramPtrOp>(loc, i32PtrTy, dst, zero);
    Value srcI32 = b.create<NramPtrOp>(loc, i32PtrTy, src, zero);
    if constexpr (std::is_same_v<ScalarOp, math::AbsFOp>) {
      Value mask = b.create<arith::ConstantIntOp>(loc, 0x7fffffff, 32);
      b.create<VecScalarOp>(loc, dstI32, srcI32, mask, args.getLanes(),
                            VecScalarOpcode::BitAnd);
    } else {
      Value sign =
          b.create<arith::ConstantIntOp>(loc, int32_t(0x80000000u), 32);
      b.create<VecScalarOp>(loc, dstI32, srcI32, sign, args.getLanes(),
                            VecScalarOpcode::BitXor);
    }
    b.eraseOp(op);
    return success();
  }
};

template <typename ExpOp>
struct LocalExp : LocalMapConversion<ExpOp> {
  LocalExp(TypeConverter &converter, MLIRContext *context, const TargetProfile &profile)
      : LocalMapConversion<ExpOp>(converter, context, 2), profile(profile) {}

  LogicalResult lowerMap(ExpOp scalar, LocalMapOp op, LocalMapOp::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    Value source = args.getInputs().front();
    if (!args.getScratch() || !isa<MemRefType>(source.getType()) ||
        !elementType(source).isF32() || !elementType(args.getOutput()).isF32())
      return b.notifyMatchFailure(op, "requires f32 input and scratch in NRAM");
    // The MLU370 SFU has up to 8.88e-4 relative error on [-15, 15].
    // FP32 rows need u10 even when afn permits an approximation.
    auto fn = op->getParentOfType<func::FuncOp>();
    auto slot = intentdsl::domainSlot(fn);
    bool fp32Row = slot >= 0 && elementType(fn.getArgument(slot)).isF32();
    bool approximate = !fp32Row &&
                       hasFastMath(scalar, arith::FastMathFlags::afn, profile.numerical);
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

struct LocalMinimum : LocalMapConversion<arith::MinimumFOp> {
  LocalMinimum(TypeConverter &converter, MLIRContext *context, const TargetProfile &profile)
      : LocalMapConversion<arith::MinimumFOp>(converter, context, 2), profile(profile) {}

  LogicalResult lowerMap(arith::MinimumFOp, LocalMapOp op, LocalMapOp::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    if (!args.getScratch())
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

struct LocalLog : LocalMapConversion<math::LogOp> {
  LocalLog(TypeConverter &converter, MLIRContext *context,
           const TargetProfile &profile)
      : LocalMapConversion<math::LogOp>(converter, context, 2), profile(profile) {}

  LogicalResult lowerMap(math::LogOp, LocalMapOp op, LocalMapOp::Adaptor args,
                                ConversionPatternRewriter &b) const override {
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

struct LocalSqrt : LocalMapConversion<math::SqrtOp> {
  LocalSqrt(TypeConverter &converter, MLIRContext *context,
            const TargetProfile &profile)
      : LocalMapConversion<math::SqrtOp>(converter, context, 2), profile(profile) {}

  LogicalResult lowerMap(math::SqrtOp scalar, LocalMapOp op,
                         LocalMapOp::Adaptor args,
                         ConversionPatternRewriter &b) const override {
    Value source = args.getInputs().front();
    auto lanes = getConstantIntValue(args.getLanes());
    if (!op.getFull() || op.getIndexedInputsAttr() || op.getInputDivisorsAttr() ||
        !lanes || *lanes <= 0 || *lanes % 64 ||
        !isa<MemRefType>(source.getType()) || !elementType(source).isF32() ||
        !elementType(args.getOutput()).isF32())
      return b.notifyMatchFailure(op, "requires a 64-lane aligned f32 strip");
    if (hasFastMath(scalar, arith::FastMathFlags::afn, profile.numerical) &&
        allowsSubnormalFlush(scalar, profile.numerical)) {
      constexpr StringLiteral approxImpl = "exits/bangc::approximate-sqrt";
      auto err = profile.checkImplementation(approxImpl);
      if (!err) {
        auto sqrt = b.create<VecSqrtOp>(op.getLoc(), args.getOutput(), source,
                                        args.getLanes());
        propagateNumericalFlags({scalar}, sqrt, profile.numerical.defaultFastMath);
        sqrt->setAttr("ci.implementation", b.getStringAttr(approxImpl));
        bindPatternRuntimeSource(b, *op, profile, approxImpl);
        b.eraseOp(op);
        return success();
      }
      llvm::consumeError(std::move(err));
    }
    if (!args.getScratch() || args.getOutput() == source)
      return b.notifyMatchFailure(op, "requires distinct NRAM f32 scratch and output");
    constexpr StringLiteral implementation = "exits/bangc::ieee-sqrt-rn";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto sqrt = b.create<VecSqrtRnOp>(op.getLoc(), args.getOutput(), source,
                                      args.getScratch(), args.getLive(),
                                      args.getLanes());
    sqrt->setAttr("ci.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

struct LocalDivision : LocalMapConversion<arith::DivFOp> {
  LocalDivision(TypeConverter &converter, MLIRContext *context,
                const TargetProfile &profile)
      : LocalMapConversion<arith::DivFOp>(converter, context, 2), profile(profile) {}

  LogicalResult lowerMap(arith::DivFOp scalar, LocalMapOp op, LocalMapOp::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    Value numer = args.getInputs()[0], denom = args.getInputs()[1];
    bool numerPanel = isa<MemRefType>(numer.getType());
    bool denomPanel = isa<MemRefType>(denom.getType());
    if (!op.getFull() || !args.getScratch() || !(numerPanel || denomPanel) ||
        !elementType(numer).isF32() || !elementType(denom).isF32() ||
        !elementType(args.getOutput()).isF32())
      return b.notifyMatchFailure(op, "requires a complete f32 strip and scratch");
    auto divisors = op.getInputDivisorsAttr();
    bool grouped = static_cast<bool>(divisors);
    if (!grouped) {
      auto lanes = getConstantIntValue(args.getLanes());
      if (lanes && *lanes > 0 && *lanes % 64 == 0 &&
          hasFastMath(scalar, arith::FastMathFlags::arcp, profile.numerical)) {
        if (allowsSubnormalFlush(scalar, profile.numerical)) {
          constexpr StringLiteral approxImpl = "exits/bangc::reciprocal-product";
          auto err = profile.checkImplementation(approxImpl);
          if (!err) {
            auto div = b.create<VecDivApproxOp>(
                op.getLoc(), args.getOutput(), numer, denom, args.getScratch(),
                args.getLanes());
            propagateNumericalFlags({scalar}, div,
                                    profile.numerical.defaultFastMath);
            div->setAttr("ci.implementation", b.getStringAttr(approxImpl));
            bindPatternRuntimeSource(b, *op, profile, approxImpl);
            b.eraseOp(op);
            return success();
          }
          llvm::consumeError(std::move(err));
        } else {
          constexpr StringLiteral guardedImpl =
              "exits/bangc::guarded-reciprocal-product";
          auto err = profile.checkImplementation(guardedImpl);
          if (!err) {
            auto div = b.create<VecGuardedDivOp>(
                op.getLoc(), args.getOutput(), numer, denom, args.getScratch(),
                args.getLive(), args.getLanes());
            propagateNumericalFlags({scalar}, div,
                                    profile.numerical.defaultFastMath);
            div->setAttr("ci.implementation", b.getStringAttr(guardedImpl));
            bindPatternRuntimeSource(b, *op, profile, guardedImpl);
            b.eraseOp(op);
            return success();
          }
          llvm::consumeError(std::move(err));
        }
      }
    }
    int64_t groupRows = 1, width = 0;
    if (grouped) {
      auto count = args.getLanes().getDefiningOp<arith::ConstantIntOp>();
      width = divisors[1];
      if (divisors[0] != 1 || width <= 1 || !count ||
          count.value() % width || !numerPanel || !denomPanel)
        return b.notifyMatchFailure(op, "requires a fixed number of broadcast rows");
      groupRows = count.value() / width;
    }
    auto mode = grouped ? DivisionOperands::VG
              : !numerPanel ? DivisionOperands::SV
              : denomPanel ? DivisionOperands::VV : DivisionOperands::VS;
    auto implementation =
        ("exits/bangc::ieee-div-rn-" + stringifyDivisionOperands(mode)).str();
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto cI64 = [&](int64_t value) -> Value {
      return b.create<arith::ConstantIntOp>(op.getLoc(), value, 64);
    };
    auto div = b.create<VecDivRnOp>(
        op.getLoc(), args.getOutput(), numer, denom, args.getScratch(),
        grouped ? cI64(groupRows) : args.getLive(),
        grouped ? cI64(width) : args.getLanes(), mode);
    div->setAttr("ci.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

template <typename CastOp>
struct LocalPanelCast : LocalMapConversion<CastOp> {
  LocalPanelCast(TypeConverter &converter, MLIRContext *context,
                 const TargetProfile &profile)
      : LocalMapConversion<CastOp>(converter, context, 2), profile(profile) {}

  LogicalResult lowerMap(CastOp, LocalMapOp op, LocalMapOp::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    Value source = args.getInputs().front();
    auto lanes = getConstantIntValue(args.getLanes());
    constexpr bool widening = std::is_same_v<CastOp, arith::ExtFOp>;
    if (!op.getFull() || !isa<MemRefType>(source.getType()) ||
        (!widening && !args.getScratch() && (!lanes || *lanes % 64)))
      return b.notifyMatchFailure(op, "requires complete staged panels");
    Type narrow = elementType(widening ? source : args.getOutput());
    Type wide = elementType(widening ? args.getOutput() : source);
    if (!wide.isF32() || !(narrow.isF16() || narrow.isBF16()))
      return b.notifyMatchFailure(op, "requires fp16 or bf16 panel conversion");
    if (!widening && narrow.isF16() && !args.getScratch())
      return b.notifyMatchFailure(op, "use the scratch-free IEEE FP16 conversion");
    if (narrow.isF16()) {
      if constexpr (widening)
        b.create<VecF16ToF32Op>(op.getLoc(), args.getOutput(), source, args.getLanes());
      else
        b.create<VecF32ToF16Op>(op.getLoc(), args.getOutput(), source, args.getLanes());
    } else {
      if (intentdsl::bangc::storageAlignment(args.getOutput()) < 64 ||
          intentdsl::bangc::storageAlignment(source) < 64 ||
          (!widening && args.getScratch() &&
           intentdsl::bangc::storageAlignment(args.getScratch()) < 64))
        return b.notifyMatchFailure(
            op, "bf16 tile conversion requires 64-byte alignment");
      constexpr StringLiteral implementation = "exits/bangc::bf16-tile-convert";
      if (auto error = profile.checkImplementation(implementation))
        return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
      SmallVector<Value> buffers{args.getOutput(), source};
      if (!widening && args.getScratch())
        buffers.push_back(args.getScratch());
      auto conversion = widening ? Bf16TileConversion::Widen
          : args.getScratch() ? Bf16TileConversion::NarrowWithScratch
                              : Bf16TileConversion::Narrow;
      auto convert = b.create<Bf16TileOp>(
          op.getLoc(), buffers, args.getLive(), args.getLanes(), conversion);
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
struct LocalIntervalSelect : LocalMapConversion<arith::SelectOp, resultMap> {
  using LocalMapConversion::LocalMapConversion;

  LogicalResult lowerMap(arith::SelectOp select, LocalMapOp op, LocalMapOp::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    auto indexed = op.getIndexedInputsAttr();
    auto width = args.getLanes().getDefiningOp<arith::ConstantIntOp>();
    if (!op.getFull() || !indexed || indexed.size() != 1 ||
        !width || width.value() <= 0 || op.getInputDivisorsAttr() ||
        !elementType(args.getOutput()).isF32())
      return failure();
    Block &body = op.getBody().front();
    auto mask = select.getCondition().getDefiningOp<arith::AndIOp>();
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
                                  ValueRange{one}, 64);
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

template <typename Root>
struct LocalElementwise : LocalMapConversion<Root, resultMap> {
  LocalElementwise(TypeConverter &converter, MLIRContext *context,
                   const TargetProfile &profile)
      : LocalMapConversion<Root, resultMap>(converter, context, 1), profile(profile) {}

  LogicalResult lowerMap(Root, LocalMapOp op, LocalMapOp::Adaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    Block &source = op.getBody().front();
    auto yield = cast<LocalYieldOp>(source.getTerminator());
    Operation *scalar = yield.getValue().getDefiningOp();
    if (scalar && !singleOpMap(scalar))
      scalar = nullptr;
    bool widenBF = isa_and_nonnull<arith::ExtFOp>(scalar) &&
                   getElementTypeOrSelf(scalar->getOperand(0)).isBF16();
    bool narrowBF = isa_and_nonnull<arith::TruncFOp>(scalar) &&
                    getElementTypeOrSelf(scalar->getResult(0)).isBF16();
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
            Type type = getElementTypeOrSelf(arg);
            if (type.isIndex() && !value.getType().isIndex())
              value = b.create<arith::IndexCastOp>(loc, type, value);
            mapping.map(arg, value);
          }
          if (widenBF || narrowBF) {
            auto convert = b.create<Bf16ScalarOp>(
                loc, getElementTypeOrSelf(scalar->getResult(0)),
                mapping.lookup(scalar->getOperand(0)),
                widenBF ? Bf16ScalarConversion::Widen : Bf16ScalarConversion::Narrow);
            convert->setAttr("ci.implementation", b.getStringAttr(bf16Implementation));
            mapping.map(scalar->getResult(0), convert.getResult());
          } else {
            for (Operation &site : source.without_terminator()) {
              if (isa<math::ExpOp, math::Exp2Op, math::LogOp, math::SqrtOp,
                      math::AbsFOp>(site)) {
                Value input = mapping.lookup(site.getOperand(0));
                Type type = getElementTypeOrSelf(site.getResult(0));
                Value result =
                    isa<math::Exp2Op>(site)
                        ? b.create<ScalarExp2Op>(loc, type, input).getResult()
                        : isa<math::LogOp>(site)
                              ? b.create<ScalarLogOp>(loc, type, input).getResult()
                              : isa<math::SqrtOp>(site)
                                    ? b.create<ScalarSqrtOp>(loc, type, input).getResult()
                                    : isa<math::AbsFOp>(site)
                                          ? b.create<ScalarAbsOp>(loc, type, input).getResult()
                                          : b.create<ScalarExpOp>(loc, type, input).getResult();
                mapping.map(site.getResult(0), result);
              } else {
                Operation *lane = b.clone(site, mapping);
                for (OpResult result : lane->getResults())
                  result.setType(getElementTypeOrSelf(result));
              }
            }
          }
          Value result = mapping.lookup(yield.getValue());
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
    if (op->getParentOfType<LocalMapOp>() || !op.getType().isIntOrIndex())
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
    if (op->getParentOfType<LocalMapOp>() || !op.getType().isF32())
      return rewriter.notifyMatchFailure(op, "expected an f32 scalar");
    rewriter.replaceOpWithNewOp<ScalarRsqrtOp>(op, op.getType(),
                                             operands.getOperand());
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
// The region survives only while its result is being converted. If no
// native pattern applies, scalarize from the same root. Expressions whose
// result has no native pattern are scalarized from the terminator.
template <typename... Roots>
struct LocalMapRoots {
  static void setLegality(DialectGate &gate) {
    auto add = [&](StringRef name) {
      auto &rule = gate.dynamicOps[name.str()];
      bool defaultLegal = !gate.illegalOps.count(name.str());
      rule = [previous = std::move(rule), defaultLegal](
                 Operation *op, const TargetProfile &p) {
        if (isa<LocalMapOp>(op->getParentOp()))
          return !resultMap(op);
        return previous ? previous(op, p) : defaultLegal;
      };
    };
    (add(Roots::getOperationName()), ...);
  }

  static void addFallbacks(RewritePatternSet &patterns, TypeConverter &converter,
                           const TargetProfile &profile) {
    patterns.add<LocalElementwise<Roots>..., LocalElementwise<LocalYieldOp>>(
        converter, patterns.getContext(), profile);
  }
};

using NativeLocalRoots =
    LocalMapRoots<arith::ShRSIOp, arith::ShLIOp, arith::AndIOp, arith::XOrIOp,
                  arith::SubIOp, arith::AddIOp, arith::MulIOp,
                  arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::NegFOp,
                  arith::SIToFPOp, arith::TruncFOp, arith::ExtFOp, arith::DivFOp,
                  arith::MinimumFOp, arith::MaxNumFOp, arith::MinNumFOp,
                  arith::CmpFOp, arith::SelectOp, math::AbsFOp,
                  math::ExpOp, math::Exp2Op, math::LogOp, math::SqrtOp>;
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

void localMapPatterns(Unit &u, DialectGate &gate) {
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
  gate.dynamicOps[LocalMapOp::getOperationName().str()] =
      [](Operation *, const TargetProfile &) { return true; };
  gate.illegalOps.insert(LocalYieldOp::getOperationName().str());
  NativeLocalRoots::setLegality(gate);
  auto insideLocalMap = [](Operation *op, const TargetProfile &) {
    return isa<LocalMapOp>(op->getParentOp());
  };
  gate.dynamicOps[arith::FloorDivSIOp::getOperationName().str()] = insideLocalMap;
  gate.dynamicOps[math::RsqrtOp::getOperationName().str()] = insideLocalMap;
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
        NativeLocalRoots::addFallbacks(patterns, *converter, profile);
      };
  localElementwisePattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect, math::MathDialect,
                        scf::SCFDialect>();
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
  compilerinfra::PatternContribution localSqrtPattern;
  localSqrtPattern.name = "local-sqrt";
  localSqrtPattern.at = "bangc@callable";
  localSqrtPattern.kind = PatternKind::Conversion;
  localSqrtPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        patterns.add<LocalSqrt>(*converter, patterns.getContext(), profile);
      };
  localSqrtPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, math::MathDialect>();
      };
  u.patterns.push_back({std::move(localSqrtPattern), COMPILERINFRA_SOURCE});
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
                     LocalScalarIntrinsic<arith::ShLIOp>,
                     LocalScalarIntrinsic<arith::AndIOp>,
                     LocalScalarIntrinsic<arith::XOrIOp>,
                     LocalScalarIntrinsic<arith::AddIOp>,
                     LocalScalarIntrinsic<arith::SubIOp>,
                     LocalScalarIntrinsic<arith::MulIOp>,
                     LocalHalfPositive,
                     LocalI32Binary<arith::AddIOp>,
                     LocalI32Binary<arith::SubIOp>,
                     LocalI32Binary<arith::MulIOp>,
                     LocalI32Binary<arith::AndIOp>,
                     LocalI32Binary<arith::XOrIOp>,
                     LocalI32Binary<arith::ShRSIOp>,
                     LocalFloatBinary<arith::AddFOp>,
                     LocalFloatBinary<arith::SubFOp>,
                     LocalFloatBinary<arith::MulFOp>,
                     LocalFloatSign<math::AbsFOp>,
                     LocalFloatSign<arith::NegFOp>,
                     LocalCastIntrinsic<arith::SIToFPOp>,
                     LocalCastIntrinsic<arith::ExtFOp>,
                     LocalCastIntrinsic<arith::TruncFOp>>(
            *converter, patterns.getContext(), 2);
      };
  localIntrinsicsPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect,
                        math::MathDialect>();
      };
  u.patterns.push_back({std::move(localIntrinsicsPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
