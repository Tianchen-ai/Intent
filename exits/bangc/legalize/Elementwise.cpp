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
    if (!op.getFull() || op.getIndexedInputsAttr())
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
    StringRef intrinsic;
    if constexpr (std::is_same_v<ScalarOp, arith::ShRSIOp>)
      intrinsic = "ashr";
    else if constexpr (std::is_same_v<ScalarOp, arith::AndIOp>)
      intrinsic = "band";
    else if constexpr (std::is_same_v<ScalarOp, arith::SubIOp>) {
      Value zero = rewriter.create<arith::ConstantIntOp>(op.getLoc(), 0, 32);
      scalar = rewriter.create<arith::SubIOp>(op.getLoc(), zero, scalar);
      intrinsic = "add";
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
    if (!op.getFull() || op.getIndexedInputsAttr() || !isa<MemRefType>(source.getType()) ||
        !(fromInt ? from.isInteger(32) && to.isF32()
                  : from.isF32() && to.isF16()))
      return rewriter.notifyMatchFailure(op, "no native strip conversion for these types or lane count");
    rewriter.create<VecCastOp>(op.getLoc(), dst, source, operands.getLanes(),
                               fromInt ? "i32_to_f32" : "f32_to_f16_ieee");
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
    if (!op.getFull() || op.getIndexedInputsAttr() ||
        !elementType(operands.getOutput()).isF32())
      return rewriter.notifyMatchFailure(op, "vector binary requires a complete f32 strip");
    Value lhs = operands.getInputs()[0], rhs = operands.getInputs()[1];
    bool lhsPanel = isa<MemRefType>(lhs.getType());
    bool rhsPanel = isa<MemRefType>(rhs.getType());
    if (!lhsPanel && !rhsPanel)
      return rewriter.notifyMatchFailure(op, "vector binary requires an NRAM input");
    constexpr bool subtract = std::is_same_v<ScalarOp, arith::SubFOp>;
    StringRef kind = subtract ? "sub" : std::is_same_v<ScalarOp, arith::AddFOp>
                                           ? "add"
                                           : "mul";
    auto loc = op.getLoc();
    Value output = operands.getOutput(), lanes = operands.getLanes();
    if (lhsPanel && rhsPanel) {
      rewriter.create<VecBinaryOp>(loc, output, lhs, rhs, lanes, kind);
    } else {
      Value panel = lhsPanel ? lhs : rhs, scalar = lhsPanel ? rhs : lhs;
      if (subtract && !lhsPanel) {
        auto minusOne = rewriter.create<arith::ConstantFloatOp>(
            loc, llvm::APFloat(-1.0f), rewriter.getF32Type());
        rewriter.create<VecScalarOp>(loc, output, panel, minusOne, lanes, "mul");
        panel = output;
        kind = "add";
      }
      rewriter.create<VecScalarOp>(loc, output, panel, scalar, lanes, kind);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct LocalElementwise : OpConversionPattern<LocalApplyOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(LocalApplyOp op, OpAdaptor operands,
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
          auto indexed = op.getIndexedInputsAttr();
          for (auto [i, input] : llvm::enumerate(operands.getInputs())) {
            Value value = input;
            Value arg = source.getArgument(i);
            if (isa<MemRefType>(value.getType()))
              value = b.create<LoadScalarOp>(loc, elementType(value), value, lane);
            else if (indexed && llvm::is_contained(indexed.asArrayRef(), i))
              value = b.create<arith::AddIOp>(loc, value, lane);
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
                    bool full, ValueRange inputs, ArrayRef<int64_t> indexed) {
  const auto loc = source.getLoc();
  auto apply = b.create<LocalApplyOp>(loc, output, lanes,
                                    full ? b.getUnitAttr() : UnitAttr{},
                                    indexed.empty() ? DenseI64ArrayAttr{}
                                                    : b.getDenseI64ArrayAttr(indexed),
                                    inputs);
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
           const TargetProfile &) {
          patterns.add<LocalElementwise>(*converter, patterns.getContext(), 1);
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
