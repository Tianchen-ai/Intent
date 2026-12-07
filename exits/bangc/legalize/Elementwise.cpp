#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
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
  if (auto shaped = dyn_cast<ShapedType>(value.getType()))
    return shaped.getElementType();
  return value.getType();
}

template <typename ScalarOp>
struct LocalScalarIntrinsic : OpConversionPattern<LocalApplyOp> {
  using OpConversionPattern<LocalApplyOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
    if (!isa<ScalarOp>(op.getBody().front().front()))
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
    if (!isa<ScalarOp>(op.getBody().front().front()))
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

template <typename ScalarOp>
struct LocalFloatBinary : OpConversionPattern<LocalApplyOp> {
  using OpConversionPattern<LocalApplyOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
    if (!isa<ScalarOp>(op.getBody().front().front()))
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
    Operation &scalar = op.getBody().front().front();
    if (!isa<ExpOp>(scalar))
      return failure();
    Value source = args.getInputs().front();
    if (!args.getScratch() || !isa<MemRefType>(source.getType()) ||
        !elementType(source).isF32() || !elementType(args.getOutput()).isF32())
      return b.notifyMatchFailure(op, "requires f32 input and scratch in NRAM");
    bool approximate = hasFastMath(&scalar, arith::FastMathFlags::afn,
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
          b.getContext(), effectiveFastMath(&scalar, profile.numerical.defaultFastMath)));
    exp->setAttr("ci.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

struct LocalBroadcastDiv : OpConversionPattern<LocalApplyOp> {
  LocalBroadcastDiv(TypeConverter &converter, MLIRContext *context,
                    const TargetProfile &profile)
      : OpConversionPattern(converter, context, 2), profile(profile) {}

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    if (!isa<arith::DivFOp>(op.getBody().front().front()))
      return failure();
    Value numer = args.getInputs()[0], denom = args.getInputs()[1];
    if (!op.getFull() || !args.getScratch() ||
        !isa<MemRefType>(numer.getType()) || !elementType(numer).isF32())
      return b.notifyMatchFailure(op, "requires a complete f32 strip and scratch");
    auto divisors = op.getInputDivisorsAttr();
    bool grouped = static_cast<bool>(divisors);
    int64_t groupRows = 1, width = 0;
    if (grouped) {
      auto count = args.getLanes().getDefiningOp<arith::ConstantIntOp>();
      width = divisors[1];
      if (divisors[0] != 1 || width <= 1 || !count ||
          count.value() % width || !isa<MemRefType>(denom.getType()))
        return b.notifyMatchFailure(op, "requires a fixed number of broadcast rows");
      groupRows = count.value() / width;
    } else if (!denom.getType().isF32()) {
      return b.notifyMatchFailure(op, "requires a scalar divisor");
    }
    StringRef implementation = grouped ? "exits/bangc::ieee-div-rn-vg"
                                       : "exits/bangc::ieee-div-rn-vs";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto cI64 = [&](int64_t value) -> Value {
      return b.create<arith::ConstantIntOp>(op.getLoc(), value, 64);
    };
    auto div = b.create<VecDivRnOp>(
        op.getLoc(), args.getOutput(), numer, denom, args.getScratch(),
        grouped ? cI64(groupRows) : args.getLive(),
        grouped ? cI64(width) : args.getLanes(),
        b.getStringAttr(grouped ? "vg" : "vs"));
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
    if (!isa<CastOp>(op.getBody().front().front()))
      return failure();
    Value source = args.getInputs().front();
    if (!op.getFull() || !args.getScratch() || !isa<MemRefType>(source.getType()))
      return b.notifyMatchFailure(op, "requires complete staged panels");
    constexpr bool widening = std::is_same_v<CastOp, arith::ExtFOp>;
    Type narrow = elementType(widening ? source : args.getOutput());
    Type wide = elementType(widening ? args.getOutput() : source);
    if (!wide.isF32() || !(narrow.isF16() || narrow.isBF16()))
      return b.notifyMatchFailure(op, "requires fp16 or bf16 panel conversion");
    if (narrow.isF16()) {
      b.create<VecCastOp>(op.getLoc(), args.getOutput(), source, args.getLanes(),
                           widening ? VecCastKind::F16ToF32 : VecCastKind::F32ToF16);
    } else {
      constexpr StringLiteral implementation = "exits/bangc::bf16-tile-convert";
      if (auto error = profile.checkImplementation(implementation))
        return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
      SmallVector<Value> buffers{args.getOutput(), source};
      if (!widening)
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

struct LocalElementwise : OpConversionPattern<LocalApplyOp> {
  LocalElementwise(TypeConverter &converter, MLIRContext *context,
                   const TargetProfile &profile)
      : OpConversionPattern(converter, context, 1), profile(profile) {}

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    Block &source = op.getBody().front();
    Operation &scalar = source.front();
    bool widenBF = isa<arith::ExtFOp>(scalar) &&
                   scalar.getOperand(0).getType().isBF16();
    bool narrowBF = isa<arith::TruncFOp>(scalar) &&
                    scalar.getResult(0).getType().isBF16();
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
          Value result;
          if (widenBF || narrowBF) {
            auto convert = b.create<Bf16ScalarOp>(
                loc, scalar.getResult(0).getType(),
                ValueRange{mapping.lookup(scalar.getOperand(0))},
                b.getStringAttr(widenBF ? "widen" : "narrow"));
            convert->setAttr("ci.implementation", b.getStringAttr(bf16Implementation));
            result = convert.getResult();
          } else if (isa<math::ExpOp, math::Exp2Op>(source.front())) {
            StringRef kind = isa<math::Exp2Op>(source.front()) ? "exp2" : "exp";
            Value input = mapping.lookup(source.front().getOperand(0));
            result = b.create<ScalarMathOp>(
                loc, b.getF32Type(), ValueRange{input}, b.getStringAttr(kind));
          } else {
            result = b.clone(source.front(), mapping)->getResult(0);
          }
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

void emitLocalApply(OpBuilder &b, Operation &source, Value output, Value lanes,
                    bool full, ValueRange inputs, ArrayRef<int64_t> indexed,
                    Value scratch, Value live, ArrayRef<int64_t> inputDivisors) {
  const auto loc = source.getLoc();
  auto apply = b.create<LocalApplyOp>(loc, output, lanes, live ? live : lanes,
                                    full ? b.getUnitAttr() : UnitAttr{},
                                    indexed.empty() ? DenseI64ArrayAttr{}
                                                    : b.getDenseI64ArrayAttr(indexed),
                                    inputDivisors.empty() ? DenseI64ArrayAttr{}
                                                          : b.getDenseI64ArrayAttr(inputDivisors),
                                    scratch, inputs);
  OpBuilder::InsertionGuard insertion(b);
  Block *body = b.createBlock(&apply.getBody());
  IRMapping args;
  for (Value operand : source.getOperands())
    args.map(operand, body->addArgument(elementType(operand), loc));
  auto *scalar = b.clone(source, args);
  scalar->getResult(0).setType(elementType(source.getResult(0)));
  llvm::SmallVector<mlir::StringAttr> placement;
  for (auto attr : scalar->getAttrs())
    if (attr.getName().strref().starts_with("dsa."))
      placement.push_back(attr.getName());
  for (auto attr : placement)
    scalar->removeAttr(attr);
}

void localApplyPatterns(Unit &u, DialectGate &gate) {
  const auto root = LocalApplyOp::getOperationName().str();
  gate.illegalOps.insert(root);
  const auto floorDiv = arith::FloorDivSIOp::getOperationName().str();
  gate.illegalOps.insert(floorDiv);
  u.patterns.push_back(
      {{"scalar-floor-div", "bangc@callable", PatternKind::Conversion, {floorDiv},
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const TargetProfile &) {
          patterns.add<ScalarFloorDiv>(*converter, patterns.getContext());
        }},
       COMPILERINFRA_SOURCE});
  u.patterns.push_back(
      {{"local-elementwise", "bangc@callable", PatternKind::Conversion, {root},
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const TargetProfile &profile) {
          patterns.add<LocalElementwise>(*converter, patterns.getContext(), profile);
        }},
       COMPILERINFRA_SOURCE});
  u.patterns.push_back(
      {{"local-panel-cast", "bangc@callable", PatternKind::Conversion,
        {root, arith::ExtFOp::getOperationName().str(),
         arith::TruncFOp::getOperationName().str()},
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const TargetProfile &profile) {
          patterns.add<LocalPanelCast<arith::ExtFOp>, LocalPanelCast<arith::TruncFOp>>(
              *converter, patterns.getContext(), profile);
        }},
       COMPILERINFRA_SOURCE});
  u.patterns.push_back(
      {{"local-broadcast-div", "bangc@callable", PatternKind::Conversion,
        {root, arith::DivFOp::getOperationName().str()},
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const TargetProfile &profile) {
          patterns.add<LocalBroadcastDiv>(*converter, patterns.getContext(), profile);
        }},
       COMPILERINFRA_SOURCE});
  u.patterns.push_back(
      {{"local-exp", "bangc@callable", PatternKind::Conversion,
        {root, math::ExpOp::getOperationName().str(),
         math::Exp2Op::getOperationName().str()},
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const TargetProfile &profile) {
          patterns.add<LocalExp<math::ExpOp>, LocalExp<math::Exp2Op>>(
              *converter, patterns.getContext(), profile);
        }},
       COMPILERINFRA_SOURCE});
  u.patterns.push_back(
      {{"local-intrinsics", "bangc@callable", PatternKind::Conversion,
        {root, arith::ShRSIOp::getOperationName().str(),
         arith::AndIOp::getOperationName().str(),
         arith::SubIOp::getOperationName().str(),
         arith::AddFOp::getOperationName().str(),
         arith::SubFOp::getOperationName().str(),
         arith::MulFOp::getOperationName().str(),
         arith::SIToFPOp::getOperationName().str(),
         arith::TruncFOp::getOperationName().str()},
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const TargetProfile &) {
          patterns.add<LocalScalarIntrinsic<arith::ShRSIOp>,
                       LocalScalarIntrinsic<arith::AndIOp>,
                       LocalScalarIntrinsic<arith::SubIOp>,
                       LocalFloatBinary<arith::AddFOp>,
                       LocalFloatBinary<arith::SubFOp>,
                       LocalFloatBinary<arith::MulFOp>,
                       LocalCastIntrinsic<arith::SIToFPOp>,
                       LocalCastIntrinsic<arith::TruncFOp>>(
              *converter, patterns.getContext(), 2);
        }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
