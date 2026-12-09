#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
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
    rw.replaceOpWithNewOp<MojoMaskedGather>(
        op, type, view, base, a.getIndexVec(), a.getMask(), a.getPassThru(),
        rw.getBoolAttr(hardwareGather && (bits == 32 || bits == 64)));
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
    rw.replaceOpWithNewOp<MojoSimdShuffle>(op, type, a.getV1(), a.getV2(),
                                           op.getMaskAttr());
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

struct Conditional : OpConversionPattern<scf::IfOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(scf::IfOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto loc = op.getLoc();
    SmallVector<Value> slots;
    for (Type type : op.getResultTypes())
      slots.push_back(rw.create<MojoVarDecl>(loc, type));
    bool hasElse = !op.getElseRegion().empty();
    auto branch = rw.create<MojoIf>(loc, adaptor.getCondition(), hasElse);
    for (NamedAttribute attr : op->getDiscardableAttrDictionary())
      if (!isa<StringAttr>(attr.getValue()))
        branch->setAttr(attr.getName(), attr.getValue());
    auto moveArm = [&](Region &from, Region &to) {
      rw.inlineRegionBefore(from, to, to.end());
      auto &body = to.front();
      rw.setInsertionPoint(body.getTerminator());
      if (auto yield = dyn_cast<scf::YieldOp>(body.getTerminator())) {
        for (auto [slot, value] : llvm::zip_equal(slots, yield.getOperands()))
          rw.create<MojoVarAssign>(loc, slot, value);
        rw.eraseOp(yield);
      }
      rw.setInsertionPointToEnd(&body);
      if (body.empty())
        rw.create<MojoPass>(loc);
      rw.create<MojoEnd>(loc);
    };
    moveArm(op.getThenRegion(), branch.getThenRegion());
    if (hasElse)
      moveArm(op.getElseRegion(), branch.getElseRegion());
    rw.replaceOp(op, slots);
    return success();
  }
};

struct ForRange : OpConversionPattern<scf::ForOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(scf::ForOp op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    auto loc = op.getLoc();
    SmallVector<Value> slots;
    for (Value init : a.getInitArgs())
      slots.push_back(rw.create<MojoScalarDecl>(loc, init.getType(), ValueRange(init)));
    auto range = rw.create<MojoForRange>(loc, a.getLowerBound(), a.getUpperBound(), a.getStep());
    auto *body = rw.createBlock(&range.getBody(), {}, {rw.getIndexType()}, {loc});
    SmallVector<Value> args{body->getArgument(0)};
    for (Value slot : slots)
      args.push_back(rw.create<MojoAccRead>(loc, slot.getType(), slot));
    auto yield = cast<scf::YieldOp>(op.getBody()->getTerminator());
    rw.inlineBlockBefore(op.getBody(), body, body->end(), args);
    rw.setInsertionPoint(yield);
    for (auto [slot, value] : llvm::zip_equal(slots, yield.getOperands()))
      rw.create<MojoAccWrite>(loc, slot, value);
    rw.replaceOpWithNewOp<MojoEnd>(yield);
    rw.setInsertionPointAfter(range);
    SmallVector<Value> results;
    for (Value slot : slots)
      results.push_back(rw.create<MojoAccRead>(loc, slot.getType(), slot));
    rw.replaceOp(op, results);
    return success();
  }
};

bool isEmptyMojoSuite(Operation *end) {
  return !end->getPrevNode() &&
         isa<MojoIf, MojoForRange, MojoWhile, MojoOwnerFn, MojoRowFn>(end->getParentOp());
}

struct FillEmptySuite : OpConversionPattern<MojoEnd> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(MojoEnd op, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!isEmptyMojoSuite(op))
      return failure();
    rw.create<MojoPass>(op.getLoc());
    rw.replaceOpWithNewOp<MojoEnd>(op);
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
  gate.illegalDialects.insert(vector::VectorDialect::getDialectNamespace().str());
  unit.patterns.push_back(
      {{"short-vector-copy", "mojo@realized", compilerinfra::PatternKind::Rewrite,
        {MojoForRange::getOperationName().str(), scf::ForOp::getOperationName().str()},
        [](RewritePatternSet &patterns, TypeConverter *, const compilerinfra::TargetProfile &p) {
          if (auto *cpu = p.services.get<intentdsl::cpu::RowMachine>())
            patterns.add<UnrollShortVectorCopy<MojoForRange>, UnrollShortVectorCopy<scf::ForOp>>(
                patterns.getContext(), std::min<int64_t>(8, cpu->ownerRegisters / 4));
        }, true, {},
        [](DialectRegistry &r) {
          r.insert<RowMojoDialect, arith::ArithDialect, vector::VectorDialect>();
        }}, COMPILERINFRA_SOURCE});
  unit.patterns.push_back(
      {{"vector-maxnum", "mojo@realized", compilerinfra::PatternKind::Conversion,
        {arith::MaxNumFOp::getOperationName().str()},
        [](RewritePatternSet &patterns, TypeConverter *types,
           const compilerinfra::TargetProfile &) {
          patterns.add<VectorMaxNum>(*types, patterns.getContext());
        }, true,
        {{arith::MaxNumFOp::getOperationName().str(),
          [](Operation *op, const compilerinfra::TargetProfile &) {
            return !simdMaxNum(op->getResult(0).getType());
          }}},
        [](DialectRegistry &r) { r.insert<RowMojoDialect, arith::ArithDialect>(); }},
       COMPILERINFRA_SOURCE});
  unit.patterns.push_back(
      {{"member-vectors", "mojo@realized", compilerinfra::PatternKind::Conversion,
        {vector::TransferReadOp::getOperationName().str(),
         vector::TransferWriteOp::getOperationName().str(),
         vector::GatherOp::getOperationName().str(),
         vector::BroadcastOp::getOperationName().str(),
         vector::StepOp::getOperationName().str(),
         vector::CreateMaskOp::getOperationName().str(),
         vector::ReductionOp::getOperationName().str(),
         vector::ShuffleOp::getOperationName().str(),
         vector::ExtractOp::getOperationName().str(),
         vector::FMAOp::getOperationName().str()},
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const compilerinfra::TargetProfile &profile) {
          patterns.add<Transfer<vector::TransferReadOp>, Transfer<vector::TransferWriteOp>,
                       Broadcast, Step, Mask, Reduction, Shuffle, Extract,
                       ExtractCarriedSum, Fma>(
                           *converter, patterns.getContext());
          patterns.add<Gather>(*converter, patterns.getContext(),
                               profile.features.count("avx2") ||
                                   profile.features.count("avx512f"));
        }, true, {},
        [](DialectRegistry &r) {
          r.insert<RowMojoDialect, arith::ArithDialect, math::MathDialect,
                   vector::VectorDialect>();
        }},
       COMPILERINFRA_SOURCE});
}

void registerControlPatterns(compilerinfra::Unit &unit,
                             compilerinfra::DialectGate &gate) {
  gate.illegalOps.insert(scf::IfOp::getOperationName().str());
  gate.illegalOps.insert(scf::ForOp::getOperationName().str());
  unit.patterns.push_back(
      {{"control", "mojo@realized", compilerinfra::PatternKind::Conversion,
        {scf::IfOp::getOperationName().str(), scf::ForOp::getOperationName().str()},
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const compilerinfra::TargetProfile &) {
          patterns.add<Conditional, ForRange>(*converter, patterns.getContext());
        }, true, {},
        [](DialectRegistry &r) { r.insert<RowMojoDialect, scf::SCFDialect>(); }},
       COMPILERINFRA_SOURCE});
}

void registerEmptySuitePattern(compilerinfra::Unit &unit, compilerinfra::DialectGate &gate) {
  auto end = MojoEnd::getOperationName().str();
  gate.dynamicOps.emplace(end, [](Operation *op, const compilerinfra::TargetProfile &) {
    return !isEmptyMojoSuite(op);
  });
  unit.patterns.push_back(
      {{"empty-suite", "mojo@callable", compilerinfra::PatternKind::Conversion, {end},
        [](RewritePatternSet &patterns, TypeConverter *types,
           const compilerinfra::TargetProfile &) {
          patterns.add<FillEmptySuite>(*types, patterns.getContext());
        }, true, {},
        [](DialectRegistry &r) { r.insert<RowMojoDialect>(); }}, COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
