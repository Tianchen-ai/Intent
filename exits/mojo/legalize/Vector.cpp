#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Analysis/FlatLinearValueConstraints.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/DialectConversion.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace intentdsl::rowmojo;

namespace {
Value splat(OpBuilder &b, Location loc, ShapedType type, Value value) {
  return b.create<MojoSplatScalar>(loc, type, value, type.getNumElements());
}

Value laneIds(OpBuilder &b, Location loc, VectorType type, Value base) {
  return b.create<MojoSimdIotaAdd>(loc, type, base, type.getNumElements());
}

template <typename Op>
struct Transfer : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;
  LogicalResult matchAndRewrite(
      Op op, typename Op::Adaptor a,
      ConversionPatternRewriter &rw) const override {
    auto view = dyn_cast<BlockArgument>(a.getSource());
    auto fn = op->template getParentOfType<func::FuncOp>();
    auto type = op.getVectorType();
    if (!fn || !view || type.isScalable() || type.getRank() != 1 ||
        !op.getPermutationMap().isMinorIdentity() || a.getIndices().empty())
      return failure();
    auto strides = fn.template getArgAttrOfType<DenseI64ArrayAttr>(
        view.getArgNumber(), "cpu.strides");
    if (!strides || strides.size() != a.getIndices().size() || strides.asArrayRef().back() != 1)
      return failure();
    Location loc = op.getLoc();
    auto offset = rw.create<MojoAddress>(
        loc, view, a.getIndices(), strides, rw.getI32IntegerAttr(64),
        DenseI64ArrayAttr(), DenseI64ArrayAttr(), DenseI64ArrayAttr());
    Value mask = a.getMask();
    if (!op.isDimInBounds(0)) {
      auto shape = fn.template getArgAttrOfType<DenseI64ArrayAttr>(
          view.getArgNumber(), "cpu.shape");
      if (!shape || shape.size() != strides.size())
        return failure();
      auto indices = VectorType::get(type.getShape(), rw.getIndexType());
      Value lane = laneIds(rw, loc, indices, a.getIndices().back());
      Value extent = rw.create<arith::ConstantIndexOp>(loc, shape.asArrayRef().back());
      // Unsigned comparison excludes negative indices as well.
      Value valid = rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                            lane, splat(rw, loc, indices, extent));
      mask = mask ? rw.create<arith::AndIOp>(loc, mask, valid).getResult() : valid;
    }
    auto width = rw.getI64IntegerAttr(type.getNumElements());
    if constexpr (std::is_same_v<Op, vector::TransferReadOp>) {
      if (mask) {
        auto bytes = llvm::divideCeil(type.getElementTypeBitWidth(), 8);
        rw.replaceOpWithNewOp<MojoMaskedSlice>(
            op, type, view, offset, mask,
            splat(rw, loc, type, a.getPadding()), width, rw.getI64IntegerAttr(bytes));
      } else {
        rw.replaceOpWithNewOp<MojoLoadSlice>(op, type, view, offset, width, IntegerAttr());
      }
    } else {
      if (mask)
        rw.replaceOpWithNewOp<MojoMaskedStore>(op, view, offset, a.getVector(), mask, width);
      else
        rw.replaceOpWithNewOp<MojoStoreSlice>(op, view, offset, a.getVector(), IntegerAttr());
    }
    return success();
  }
};

// Address a complete physical lane span. Reinterpretation uses an absolute
// offset relative to the allocated pointer, so the ABI base must itself have
// zero offset. Keep the coordinates for the native address-range analysis.
template<class Op>
struct StridedTransfer : OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;
  LogicalResult matchAndRewrite(Op op, PatternRewriter &rw) const override {
    auto cast = op.getSource().template getDefiningOp<memref::ReinterpretCastOp>();
    auto vector = op.getVectorType();
    if (!cast || !op->template getParentOfType<intentdsl::cpu::MatrixExecutable>() ||
        vector.getRank() != 1 || vector.isScalable() || op.getMask() ||
        !op.isDimInBounds(0) || !op.getPermutationMap().isIdentity() ||
        cast.getType().getRank() != 1 || cast.getOffsets().size() != 1 ||
        !matchPattern(op.getIndices().front(), m_Zero()))
      return failure();
    int64_t baseOffset;
    SmallVector<int64_t> baseStrides;
    auto baseType = dyn_cast<MemRefType>(cast.getSource().getType());
    if (!baseType || failed(baseType.getStridesAndOffset(baseStrides, baseOffset)) ||
        baseOffset != 0)
      return failure();
    auto addr = cast.getOffsets().front().template getDefiningOp<affine::AffineApplyOp>();
    if (!addr || addr.getAffineMap().getNumSymbols())
      return failure();
    auto map = addr.getAffineMap();
    SmallVector<int64_t> coeffs;
    if (failed(getFlattenedAffineExpr(map.getResult(0), map.getNumDims(), 0, &coeffs)) ||
        coeffs.size() != map.getNumDims() + 1 || coeffs.pop_back_val() != 0)
      return failure();
    auto elementStride = cast.getStaticStrides().front();
    if (ShapedType::isDynamic(elementStride))
      return failure();
    auto geometry = [&](StringRef key) { return op->template getAttrOfType<DenseI64ArrayAttr>(key); };
    Value offset = rw.create<MojoAddress>(op.getLoc(), cast.getSource(), addr.getMapOperands(),
        rw.getDenseI64ArrayAttr(coeffs), rw.getI32IntegerAttr(64), geometry("cpu.extents"),
        geometry("cpu.tile_axes"), geometry("cpu.tile_sizes"));
    if constexpr (std::is_same_v<Op, vector::TransferReadOp>)
      rw.template replaceOpWithNewOp<MojoLoadVec>(op, vector, cast.getSource(), offset,
                                                  vector.getNumElements(), elementStride);
    else
      rw.template replaceOpWithNewOp<MojoStoreVec>(op, cast.getSource(), offset, op.getVector(),
                                                    vector.getNumElements(), elementStride);
    return success();
  }
};

struct Broadcast : OpConversionPattern<vector::BroadcastOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(vector::BroadcastOp op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    if (!a.getSource().getType().isIntOrIndexOrFloat())
      return failure();
    rw.replaceOp(op, splat(rw, op.getLoc(), cast<VectorType>(op.getType()), a.getSource()));
    return success();
  }
};

struct BitCast : OpConversionPattern<vector::BitCastOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(vector::BitCastOp op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    auto type = op.getResult().getType();
    if (type.getRank() != 1 || type.isScalable())
      return failure();
    rw.replaceOpWithNewOp<MojoSimdBitcast>(op, type, a.getSource(),
                                          rw.getI64IntegerAttr(type.getNumElements()));
    return success();
  }
};

struct FromElements : OpConversionPattern<vector::FromElementsOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(vector::FromElementsOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto type = cast<VectorType>(op.getType());
    Type elem = type.getElementType();
    if (type.getRank() != 1 ||
        !(isa<FloatType>(elem) || elem.isSignlessInteger(1) ||
          elem.isSignlessInteger(32) || elem.isSignlessInteger(64)))
      return failure();
    rw.replaceOpWithNewOp<MojoPackSimd>(op, type, adaptor.getElements());
    return success();
  }
};

struct ReduceRows16 : OpRewritePattern<vector::MultiDimReductionOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::MultiDimReductionOp op,
                                PatternRewriter &rw) const override {
    auto program = op->getParentOfType<MojoOrderedProgram>();
    auto type = op.getSourceVectorType();
    if (!program || type.isScalable() ||
        type.getShape() != ArrayRef<int64_t>{16, 16} ||
        !type.getElementType().isF32() ||
        op.getReductionDims() != ArrayRef<int64_t>{1} ||
        op.getKind() != vector::CombiningKind::ADD ||
        !matchPattern(op.getAcc(), m_NegZeroFloat()))
      return failure();
    SmallVector<Value, 16> rows(16);
    Value panel = op.getSource();
    for (int64_t row = 15; row >= 0; --row) {
      auto insert = panel.getDefiningOp<vector::InsertOp>();
      if (!insert || insert.getStaticPosition() != ArrayRef<int64_t>{row})
        return failure();
      rows[row] = insert.getSource();
      panel = insert.getDest();
    }
    constexpr llvm::StringLiteral impl = "exits/mojo::simd-reduce-16x16";
    Block &kernel = program->getRegion(0).front();
    if (llvm::none_of(kernel.getOps<MojoRuntimeSource>(), [&](auto source) {
          return source.getImplementation() == impl;
        })) {
      OpBuilder::InsertionGuard guard(rw);
      rw.setInsertionPointToStart(&kernel);
      rw.create<MojoRuntimeSource>(op.getLoc(),
                                   FlatSymbolRefAttr::get(rw.getContext(), impl));
    }
    auto result = rw.replaceOpWithNewOp<MojoReduceSum16x16>(
        op, op.getDestType(), rows);
    result->setAttr("ci.implementation", rw.getStringAttr(impl));
    return success();
  }
};

struct Gather : OpConversionPattern<vector::GatherOp> {
  Gather(TypeConverter &converter, MLIRContext *ctx, bool hardwareGather)
      : OpConversionPattern(converter, ctx), hardwareGather(hardwareGather) {}

  LogicalResult matchAndRewrite(vector::GatherOp op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    auto view = dyn_cast<BlockArgument>(a.getBase());
    auto fn = op->getParentOfType<func::FuncOp>();
    auto type = op.getVectorType();
    if (!fn || !view || type.getRank() != 1 || type.isScalable())
      return failure();
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(
        view.getArgNumber(), "cpu.strides");
    if (!strides || strides.empty() || strides.size() != a.getIndices().size() ||
        strides.asArrayRef().back() != 1)
      return failure();
    Value base = rw.create<MojoAddress>(
        op.getLoc(), view, a.getIndices(), strides, rw.getI32IntegerAttr(64),
        DenseI64ArrayAttr(), DenseI64ArrayAttr(), DenseI64ArrayAttr());
    unsigned bits = type.getElementTypeBitWidth();
    if (hardwareGather && (bits == 32 || bits == 64))
      rw.replaceOpWithNewOp<MojoMaskedGather>(
          op, type, view, base, a.getIndexVec(), a.getMask(), a.getPassThru());
    else
      rw.replaceOpWithNewOp<MojoMaskedGatherLanes>(
          op, type, view, base, a.getIndexVec(), a.getMask(), a.getPassThru());
    return success();
  }

  bool hardwareGather;
};

struct Step : OpConversionPattern<vector::StepOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(vector::StepOp op, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    Value zero = rw.create<arith::ConstantIndexOp>(op.getLoc(), 0);
    rw.replaceOp(op, laneIds(rw, op.getLoc(), op.getResult().getType(), zero));
    return success();
  }
};

struct Mask : OpConversionPattern<vector::CreateMaskOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(vector::CreateMaskOp op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    if (a.getOperands().size() != 1)
      return failure();
    auto loc = op.getLoc();
    auto type = VectorType::get(op.getVectorType().getShape(), rw.getIndexType());
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    rw.replaceOpWithNewOp<arith::CmpIOp>(
        op, arith::CmpIPredicate::slt, laneIds(rw, loc, type, zero),
        splat(rw, loc, type, a.getOperands().front()));
    return success();
  }
};

// Mojo's SIMD floating comparisons are ordered. Classify NaNs by their
// magnitude bits before selecting the numeric operand.
Value nanMask(OpBuilder &b, Location loc, Value input) {
  auto type = cast<ShapedType>(input.getType());
  auto element = cast<FloatType>(type.getElementType());
  auto infinity = APFloat::getInf(element.getFloatSemantics()).bitcastToAPInt();
  auto intType = b.getIntegerType(infinity.getBitWidth());
  auto intVector = type.clone(intType);
  auto constant = [&](const APInt &value) {
    Value scalar = b.create<arith::ConstantOp>(loc, b.getIntegerAttr(intType, value));
    return splat(b, loc, intVector, scalar);
  };
  Value bits = b.create<arith::BitcastOp>(loc, intVector, input);
  Value magnitude = b.create<arith::AndIOp>(
      loc, bits, constant(APInt::getSignedMaxValue(infinity.getBitWidth())));
  return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, magnitude,
                                constant(infinity));
}

bool simdMaxNum(Type result) {
  auto type = dyn_cast<ShapedType>(result);
  if (!type || !type.hasStaticShape() || type.getRank() != 1 ||
      (isa<VectorType>(type) && cast<VectorType>(type).isScalable()))
    return false;
  auto elem = type.getElementType();
  return elem.isF16() || elem.isBF16() || elem.isF32() || elem.isF64();
}

struct VectorMaxNum : OpConversionPattern<arith::MaxNumFOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(arith::MaxNumFOp op,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!simdMaxNum(op.getType()))
      return failure();
    auto loc = op.getLoc();
    Value lhs = adaptor.getLhs(), rhs = adaptor.getRhs();
    Value greater = rw.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, lhs, rhs);
    Value chooseLhs = rw.create<arith::OrIOp>(loc, greater, nanMask(rw, loc, rhs));
    rw.replaceOpWithNewOp<arith::SelectOp>(op, chooseLhs, lhs, rhs);
    return success();
  }
};

StringRef nativeReduction(vector::CombiningKind kind, Type type) {
  using Kind = vector::CombiningKind;
  switch (kind) {
  case Kind::ADD:
    return type.isInteger(1) ? "" : "add";
  case Kind::MUL:
    return type.isInteger(1) ? "and" : "mul";
  case Kind::AND:
    return "and";
  case Kind::OR:
    return "or";
  case Kind::MINSI:
    return type.isInteger(1) ? "or" : "min";
  case Kind::MAXSI:
    return type.isInteger(1) ? "and" : "max";
  case Kind::MINUI:
    return type.isInteger(1) ? "and" : "";
  case Kind::MAXUI:
    return type.isInteger(1) ? "or" : "";
  default:
    return "";
  }
}

struct Reduction : OpConversionPattern<vector::ReductionOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(vector::ReductionOp op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    auto loc = op.getLoc();
    auto type = op.getType();
    Value acc = a.getAcc();
    auto vectorType = cast<VectorType>(op.getVector().getType());
    if (vectorType.isScalable())
      return failure();
    if (type.isF32() && vectorType.getRank() == 1 &&
        op.getKind() == vector::CombiningKind::MAXNUMF) {
      Value input = a.getVector();
      Value nan = nanMask(rw, loc, input);
      Value negativeInfinity = rw.create<arith::ConstantFloatOp>(
          loc, APFloat::getInf(APFloat::IEEEsingle(), true), cast<FloatType>(type));
      Value numbers = rw.create<arith::SelectOp>(
          loc, nan, splat(rw, loc, vectorType, negativeInfinity), input);
      Value maximum = rw.create<MojoLaneMax>(loc, type, numbers,
                                              vectorType.getNumElements());
      Value allNaN = rw.create<MojoLaneAll>(loc, rw.getI1Type(), nan);
      Value quietNaN = rw.create<arith::ConstantFloatOp>(
          loc, APFloat::getNaN(APFloat::IEEEsingle()), cast<FloatType>(type));
      Value reduced = rw.create<arith::SelectOp>(loc, allNaN, quietNaN, maximum);
      rw.replaceOp(op, acc ? vector::makeArithReduction(
                                 rw, loc, op.getKind(), reduced, acc, op.getFastmathAttr())
                           : reduced);
      return success();
    }
    StringRef method = nativeReduction(op.getKind(), type);
    if (vectorType.getRank() == 1 && !method.empty()) {
      Value reduced = rw.create<MojoHorizontalReduce>(loc, type, a.getVector(), method);
      rw.replaceOp(op, acc ? vector::makeArithReduction(
                                 rw, loc, op.getKind(), reduced, acc, op.getFastmathAttr())
                           : reduced);
      return success();
    }
    for (int64_t i = 0; i < vectorType.getNumElements(); ++i) {
      Value point = rw.create<arith::ConstantIndexOp>(loc, i);
      Value element = rw.create<MojoExtractLaneDyn>(loc, type, a.getVector(), point);
      acc = acc ? vector::makeArithReduction(rw, loc, op.getKind(), element, acc,
                                            op.getFastmathAttr())
                : element;
    }
    rw.replaceOp(op, acc);
    return success();
  }
};

struct Shuffle : OpConversionPattern<vector::ShuffleOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(vector::ShuffleOp op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    auto type = op.getResult().getType();
    if (type.isScalable() || type.getRank() != 1)
      return failure();
    SmallVector<int64_t> lanes;
    for (int64_t lane : op.getMask())
      lanes.push_back(std::max<int64_t>(0, lane));
    auto mask = rw.getDenseI64ArrayAttr(lanes);
    if (type == a.getV1().getType() && type == a.getV2().getType())
      rw.replaceOpWithNewOp<MojoSimdShuffle>(op, type, a.getV1(), a.getV2(), mask);
    else
      rw.replaceOpWithNewOp<MojoCollectLanes>(op, type, a.getV1(), a.getV2(), mask);
    return success();
  }
};

struct Extract : OpConversionPattern<vector::ExtractOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(vector::ExtractOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (op.getSourceVectorType().getRank() != 1 || op.getStaticPosition().size() != 1)
      return failure();
    Location loc = op.getLoc();
    Value position = adaptor.getDynamicPosition().empty()
                         ? rw.create<arith::ConstantIndexOp>(
                                 loc, op.getStaticPosition().front()).getResult()
                         : adaptor.getDynamicPosition().front();
    rw.replaceOpWithNewOp<MojoExtractLaneDyn>(op, op.getType(), adaptor.getVector(),
                                             position);
    return success();
  }
};

// Extract the local prefix before adding the previous strip's carry. This
// keeps the extract off the loop-carried dependency chain.
struct ExtractCarriedSum : OpConversionPattern<vector::ExtractOp> {
  ExtractCarriedSum(const TypeConverter &types, MLIRContext *ctx)
      : OpConversionPattern(types, ctx, 2) {}

  LogicalResult matchAndRewrite(vector::ExtractOp op, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    auto type = op.getSourceVectorType();
    if (type.getRank() != 1 || type.isScalable() || op.getStaticPosition().size() != 1 ||
        !op.getDynamicPosition().empty() ||
        op.getStaticPosition().front() != type.getNumElements() - 1)
      return failure();
    auto sum = op.getVector().getDefiningOp<arith::AddFOp>();
    if (!sum || sum->hasOneUse())
      return failure();
    for (unsigned i : {0u, 1u}) {
      auto broadcast = sum->getOperand(i).getDefiningOp<vector::BroadcastOp>();
      if (!broadcast || broadcast.getSource().getType() != op.getType())
        continue;
      Value carry = rw.getRemappedValue(broadcast.getSource());
      Value local = rw.getRemappedValue(sum->getOperand(1 - i));
      if (!carry || !local)
        return failure();
      auto loc = op.getLoc();
      Value lane = rw.create<arith::ConstantIndexOp>(loc, type.getNumElements() - 1);
      Value prefix = rw.create<MojoExtractLaneDyn>(loc, op.getType(), local, lane);
      rw.replaceOpWithNewOp<arith::AddFOp>(
          op, i == 0 ? carry : prefix, i == 0 ? prefix : carry, sum.getFastmathAttr());
      return success();
    }
    return failure();
  }
};

template <typename Loop>
struct UnrollShortVectorCopy : OpRewritePattern<Loop> {
  UnrollShortVectorCopy(MLIRContext *ctx, int64_t maxPackets)
      : OpRewritePattern<Loop>(ctx), maxPackets(maxPackets) {}

  LogicalResult matchAndRewrite(Loop op, PatternRewriter &rw) const override {
    if (op->getNumResults() != 0 || !op->template getParentOfType<MojoOwnerFn>())
      return failure();
    auto lower = getConstantIntValue(op->getOperand(0));
    auto upper = getConstantIntValue(op->getOperand(1));
    auto step = getConstantIntValue(op->getOperand(2));
    if (!lower || !upper || !step || *lower < 0 || *upper <= *lower || *step <= 0)
      return failure();
    int64_t extent = *upper - *lower;
    int64_t packets = extent / *step;
    if (extent % *step != 0 || packets < 2 || packets > maxPackets)
      return failure();
    Block &body = op->getRegion(0).front();
    auto reads = body.getOps<vector::TransferReadOp>();
    auto writes = body.getOps<vector::TransferWriteOp>();
    if (!llvm::hasSingleElement(reads) || !llvm::hasSingleElement(writes))
      return failure();
    auto read = *reads.begin();
    auto write = *writes.begin();
    auto fullPacket = [&](auto access) {
      auto type = access.getVectorType();
      return type.getRank() == 1 && !type.isScalable() &&
             type.getNumElements() == *step && access.isDimInBounds(0) &&
             !access.getMask() && access.getPermutationMap().isMinorIdentity() &&
             !access.getIndices().empty() &&
             access.getIndices().back() == body.getArgument(0);
    };
    if (write.getVector() != read.getVector() || !fullPacket(read) || !fullPacket(write) ||
        !llvm::all_of(body.without_terminator(), [&](Operation &nested) {
          return &nested == read.getOperation() || &nested == write.getOperation() ||
                 isa<arith::ConstantOp>(nested);
        }))
      return failure();
    for (int64_t i = 0; i < packets; ++i) {
      IRMapping map;
      Value offset = rw.create<arith::ConstantIndexOp>(op.getLoc(), *lower + i * *step);
      map.map(body.getArgument(0), offset);
      for (Operation &nested : body.without_terminator())
        rw.clone(nested, map);
    }
    rw.eraseOp(op);
    return success();
  }

  int64_t maxPackets;
};

// A selected matrix implementation records the physical input layouts on
// its multiply-accumulate. Retain them for the native contract verifier.
template<class Op>
struct NativeMac : OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;
  LogicalResult matchAndRewrite(Op op, PatternRewriter &rw) const override {
    auto lhsLayout = op->template getAttrOfType<DenseI64ArrayAttr>("cpu.lhs_strides");
    auto rhsLayout = op->template getAttrOfType<DenseI64ArrayAttr>("cpu.rhs_strides");
    auto impl = op->template getAttrOfType<StringAttr>("ci.implementation");
    if (!lhsLayout || !rhsLayout || !impl)
      return failure();
    Value lhs, rhs, prior;
    constexpr bool integer = std::is_same_v<Op, arith::AddIOp>;
    if constexpr (integer) {
      auto mul = op.getRhs().template getDefiningOp<arith::MulIOp>();
      if (!mul)
        return failure();
      lhs = mul.getLhs();
      rhs = mul.getRhs();
      prior = op.getLhs();
    } else {
      lhs = op.getLhs();
      rhs = op.getRhs();
      prior = op.getAcc();
    }
    auto native = rw.template replaceOpWithNewOp<MojoSimdFma>(
        op, prior.getType(), prior, lhs, rhs, rw.getBoolAttr(integer), lhsLayout, rhsLayout);
    native->setAttr("ci.implementation", impl);
    return success();
  }
};

struct Fma : OpConversionPattern<vector::FMAOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(vector::FMAOp op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<math::FmaOp>(op, a.getLhs(), a.getRhs(), a.getAcc());
    return success();
  }
};
} // namespace

void registerVectorPatterns(compilerinfra::Unit &unit, compilerinfra::DialectGate &gate) {
  compilerinfra::PatternContribution panel;
  panel.name = "matrix-lanes";
  panel.at = "mojo@realized";
  panel.kind = compilerinfra::PatternKind::Rewrite;
  panel.populate = [](RewritePatternSet &patterns, TypeConverter *, const compilerinfra::TargetProfile &) {
    patterns.add<NativeMac<vector::FMAOp>, NativeMac<arith::AddIOp>,
                 StridedTransfer<vector::TransferReadOp>, StridedTransfer<vector::TransferWriteOp>>(patterns.getContext());
  };
  unit.patterns.push_back({std::move(panel), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution packedRowReduction;
  packedRowReduction.name = "packed-row-reduction";
  packedRowReduction.at = "mojo@realized";
  packedRowReduction.kind = compilerinfra::PatternKind::Rewrite;
  packedRowReduction.populate =
      [](RewritePatternSet &patterns, TypeConverter *,
         const compilerinfra::TargetProfile &) {
        patterns.add<ReduceRows16>(patterns.getContext());
      };
  packedRowReduction.dependentDialects = [](DialectRegistry &r) {
    r.insert<RowMojoDialect, vector::VectorDialect>();
  };
  unit.patterns.push_back({std::move(packedRowReduction), COMPILERINFRA_SOURCE});
  gate.illegalDialects.insert(vector::VectorDialect::getDialectNamespace().str());
  compilerinfra::PatternContribution shortVectorCopyPattern;
  shortVectorCopyPattern.name = "short-vector-copy";
  shortVectorCopyPattern.at = "mojo@realized";
  shortVectorCopyPattern.kind = compilerinfra::PatternKind::Rewrite;
  shortVectorCopyPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const compilerinfra::TargetProfile &p) {
        if (auto *cpu = p.services.get<intentdsl::cpu::RowMachine>())
          patterns.add<UnrollShortVectorCopy<MojoForRange>, UnrollShortVectorCopy<scf::ForOp>>(
              patterns.getContext(), std::min<int64_t>(8, cpu->ownerRegisters / 4));
      };
  shortVectorCopyPattern.dependentDialects =
      [](DialectRegistry &r) {
        r.insert<RowMojoDialect, arith::ArithDialect, vector::VectorDialect>();
      };
  unit.patterns.push_back({std::move(shortVectorCopyPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution vectorMaxnumPattern;
  vectorMaxnumPattern.name = "vector-maxnum";
  vectorMaxnumPattern.at = "mojo@realized";
  vectorMaxnumPattern.kind = compilerinfra::PatternKind::Conversion;
  vectorMaxnumPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *types,
         const compilerinfra::TargetProfile &) {
        patterns.add<VectorMaxNum>(*types, patterns.getContext());
      };
  vectorMaxnumPattern.dynamicOps =
      {{arith::MaxNumFOp::getOperationName().str(),
        [](Operation *op, const compilerinfra::TargetProfile &) {
          return !simdMaxNum(op->getResult(0).getType());
        }}};
  vectorMaxnumPattern.dependentDialects =
      [](DialectRegistry &r) { r.insert<RowMojoDialect, arith::ArithDialect>(); };
  unit.patterns.push_back({std::move(vectorMaxnumPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution memberVectorsPattern;
  memberVectorsPattern.name = "member-vectors";
  memberVectorsPattern.at = "mojo@realized";
  memberVectorsPattern.kind = compilerinfra::PatternKind::Conversion;
  memberVectorsPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const compilerinfra::TargetProfile &profile) {
        patterns.add<Transfer<vector::TransferReadOp>, Transfer<vector::TransferWriteOp>,
                     BitCast, Broadcast, FromElements, Step, Mask, Reduction, Shuffle, Extract,
                     ExtractCarriedSum, Fma>(
                         *converter, patterns.getContext());
        patterns.add<Gather>(*converter, patterns.getContext(),
                             profile.features.count("avx2") ||
                                 profile.features.count("avx512f"));
      };
  memberVectorsPattern.dependentDialects =
      [](DialectRegistry &r) {
        r.insert<RowMojoDialect, arith::ArithDialect, math::MathDialect,
                 vector::VectorDialect>();
      };
  unit.patterns.push_back({std::move(memberVectorsPattern), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
