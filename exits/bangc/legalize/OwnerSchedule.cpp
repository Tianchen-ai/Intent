#include "Rows.h"
#include "../ir/Alignment.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/JSON.h"
#include "llvm/ADT/StringSwitch.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/storage/dsa/Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
using namespace intentdsl::bangc_src;
namespace dsa = intentdsl::dsa;

namespace {
std::optional<unsigned> physicalSpace(MemRefType type) {
  auto space = dyn_cast_or_null<StringAttr>(type.getMemorySpace());
  if (!space)
    return std::nullopt;
  return llvm::StringSwitch<std::optional<unsigned>>(space.getValue())
      .Case("external", 0).Case("private", 1).Case("weights", 3).Case("shared", 4)
      .Default(std::nullopt);
}

template <typename Source, typename Target>
struct ConvertLocalMemory : OpConversionPattern<Source> {
  using OpConversionPattern<Source>::OpConversionPattern;
  LogicalResult matchAndRewrite(Source op, typename Source::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    SmallVector<Type> results;
    if (failed(this->getTypeConverter()->convertTypes(op->getResultTypes(), results)))
      return b.notifyMatchFailure(op, "unsupported local result type");
    b.template replaceOpWithNewOp<Target>(op, results, args.getOperands());
    return success();
  }
};

struct ConvertAllocation : OpConversionPattern<dsa::LocalAllocOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(dsa::LocalAllocOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Type type = getTypeConverter()->convertType(op.getType());
    auto alignment = intentdsl::bangc::localAllocationAlignment;
    switch (physicalSpace(cast<MemRefType>(op.getType())).value_or(0)) {
    case 1:
      b.replaceOpWithNewOp<NramBufferOp>(op, type, args.getElements(), alignment);
      break;
    case 3:
      b.replaceOpWithNewOp<WramBufferOp>(op, type, args.getElements(), alignment);
      break;
    case 4:
      b.replaceOpWithNewOp<SramBufferOp>(op, type, args.getElements(), alignment);
      break;
    default: return b.notifyMatchFailure(op, "cannot allocate external memory");
    }
    return success();
  }
};

struct ConvertAddress : OpConversionPattern<dsa::LinearAddressOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(dsa::LinearAddressOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto address = b.replaceOpWithNewOp<AddressOp>(
        op, getTypeConverter()->convertType(op.getType()), args.getBase(),
        args.getCoordinates(), args.getStrides(), 64);
    for (StringRef attr : {"block.tile_axes", "block.tile_sizes"})
      if (auto fact = op->getAttr(attr))
        address->setAttr(("bangc." + attr.drop_front(6)).str(), fact);
    return success();
  }
};

template <typename Source, typename Target>
struct ConvertTransfer : OpConversionPattern<Source> {
  using OpConversionPattern<Source>::OpConversionPattern;
  LogicalResult matchAndRewrite(Source op, typename Source::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    auto memory = [](Value value) -> StringRef {
      auto memref = cast<MemRefType>(value.getType());
      auto attr = dyn_cast_or_null<IntegerAttr>(memref.getMemorySpace());
      switch (attr ? attr.getInt() : 0) {
      case 0: return "GDRAM";
      case 1: return "NRAM";
      case 3: return "WRAM";
      case 4: return "SRAM";
      default: return {};
      }
    };
    StringRef src = memory(args.getSource()), dst = memory(args.getDestination());
    if (src.empty() || dst.empty())
      return b.notifyMatchFailure(op, "unsupported DMA address space");
    if constexpr (std::is_same_v<Source, dsa::StridedTransferOp>) {
      // CNCC bang_device_functions.h:1092 and :1238 take byte pitches.
      // In particular, the source pitch is signed even for positive strides.
      auto fits = [&](Value count, Value view, uint64_t max) {
        auto size = getConstantIntValue(count);
        auto type = cast<MemRefType>(view.getType());
        uint64_t bytes = llvm::divideCeil(type.getElementTypeBitWidth(), 8u);
        return !size || (*size >= 0 && uint64_t(*size) <= max / bytes);
      };
      if (!fits(args.getSourceStride(), args.getSource(), INT32_MAX) ||
          !fits(args.getDestinationStride(), args.getDestination(), UINT32_MAX) ||
          !fits(args.getWidth(), args.getSource(), UINT32_MAX))
        return b.notifyMatchFailure(op, "byte pitch or copy width exceeds CNCC DMA fields");
    }
    auto direction = b.getStringAttr((src + "2" + dst).str());
    b.template replaceOpWithNewOp<Target>(op, TypeRange{}, args.getOperands(),
        ArrayRef<NamedAttribute>{b.getNamedAttr("direction", direction),
                                 b.getNamedAttr("async", args.getAsyncAttr())});
    return success();
  }
};

struct ScalarStridedTransfer : OpConversionPattern<dsa::StridedTransferOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(dsa::StridedTransferOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Type element = cast<MemRefType>(args.getSource().getType()).getElementType();
    if (args.getAsync() ||
        element != cast<MemRefType>(args.getDestination().getType()).getElementType())
      return b.notifyMatchFailure(op, "scalar copy requires synchronous matching elements");
    Location loc = op.getLoc();
    Value one = b.create<arith::ConstantIntOp>(loc, 1, 64);
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value step = b.create<arith::ConstantIndexOp>(loc, 1);
    Value rows = b.create<arith::AddIOp>(loc, args.getAdditionalRows(), one);
    Value end = b.create<arith::IndexCastOp>(loc, b.getIndexType(), rows);
    Value width = b.create<arith::IndexCastOp>(loc, b.getIndexType(), args.getWidth());
    b.create<scf::ForOp>(
        loc, zero, end, step, ValueRange{},
        [&](OpBuilder &outer, Location loc, Value row, ValueRange) {
          Value r = outer.create<arith::IndexCastOp>(loc, outer.getI64Type(), row);
          Value from = outer.create<arith::MulIOp>(loc, r, args.getSourceStride());
          Value to = outer.create<arith::MulIOp>(loc, r, args.getDestinationStride());
          outer.create<scf::ForOp>(
              loc, zero, width, step, ValueRange{},
              [&](OpBuilder &inner, Location loc, Value column, ValueRange) {
                Value c = inner.create<arith::IndexCastOp>(loc, inner.getI64Type(), column);
                Value src = inner.create<arith::AddIOp>(loc, from, c);
                Value dst = inner.create<arith::AddIOp>(loc, to, c);
                Value value = inner.create<LoadScalarOp>(loc, element, args.getSource(), src);
                inner.create<StoreScalarOp>(loc, args.getDestination(), dst, value);
                inner.create<scf::YieldOp>(loc);
              });
          outer.create<scf::YieldOp>(loc);
        });
    b.eraseOp(op);
    return success();
  }
};

struct ScalarTransposePanel : OpConversionPattern<dsa::TransposePanelOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(dsa::TransposePanelOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Type elem = cast<MemRefType>(args.getInput().getType()).getElementType();
    if (elem != cast<MemRefType>(args.getOutput().getType()).getElementType())
      return b.notifyMatchFailure(op,
                                  "transpose requires matching element types");
    Location loc = op.getLoc();
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value step = b.create<arith::ConstantIndexOp>(loc, 1);
    Value rows =
        b.create<arith::IndexCastOp>(loc, b.getIndexType(), args.getRows());
    Value cols =
        b.create<arith::IndexCastOp>(loc, b.getIndexType(), args.getColumns());
    b.create<scf::ForOp>(
        loc, zero, rows, step, ValueRange{},
        [&](OpBuilder &outer, Location, Value r, ValueRange) {
          Value r64 =
              outer.create<arith::IndexCastOp>(loc, outer.getI64Type(), r);
          outer.create<scf::ForOp>(
              loc, zero, cols, step, ValueRange{},
              [&](OpBuilder &inner, Location, Value c, ValueRange) {
                Value c64 = inner.create<arith::IndexCastOp>(
                    loc, inner.getI64Type(), c);
                Value srcIdx = inner.create<arith::AddIOp>(
                    loc, inner.create<arith::MulIOp>(loc, r64, args.getColumns()),
                    c64);
                Value dstIdx = inner.create<arith::AddIOp>(
                    loc, inner.create<arith::MulIOp>(loc, c64, args.getRows()),
                    r64);
                Value item =
                    inner.create<LoadScalarOp>(loc, elem, args.getInput(), srcIdx);
                inner.create<StoreScalarOp>(loc, args.getOutput(), dstIdx, item);
                inner.create<scf::YieldOp>(loc);
              });
          outer.create<scf::YieldOp>(loc);
        });
    b.eraseOp(op);
    return success();
  }
};

struct ConvertFence : OpConversionPattern<dsa::FenceOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(dsa::FenceOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto instruction = [](dsa::FenceScope scope) {
      using Scope = dsa::FenceScope;
      switch (scope) {
      case Scope::Transfer: return FenceInstruction::Io;
      case Scope::Compute: return FenceInstruction::Compute;
      case Scope::All: return FenceInstruction::All;
      case Scope::GlobalRead: return FenceInstruction::DramToNram;
      case Scope::SharedRead: return FenceInstruction::SramToNram;
      case Scope::SharedWeights: return FenceInstruction::SramToWram;
      case Scope::Cluster: return FenceInstruction::Cluster;
      }
      llvm_unreachable("invalid DSA fence scope");
    };
    b.replaceOpWithNewOp<SyncOp>(op, instruction(args.getScope()));
    return success();
  }
};

struct ConvertRange : OpConversionPattern<dsa::ParticipantRangeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(dsa::ParticipantRangeOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto symbol = [&](StringRef name) -> Value {
      return b.create<SymbolOp>(op.getLoc(), b.getI64Type(), b.getStringAttr(name));
    };
    Value limit = symbol(args.getDispatchSubset() ? "dispatch_end" : "grid");
    Value id = symbol("taskId");
    if (args.getDispatchSubset())
      id = b.create<arith::AddIOp>(op.getLoc(), id, symbol("dispatch_begin"));
    b.replaceOp(op, {id, limit, symbol("taskDim")});
    return success();
  }
};

struct ConvertClusterRange : OpConversionPattern<dsa::ClusterRangeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(dsa::ClusterRangeOp op, OpAdaptor,
                                ConversionPatternRewriter &b) const override {
    auto loc = op.getLoc();
    auto symbol = [&](StringRef name) -> Value {
      return b.create<SymbolOp>(loc, b.getI64Type(), b.getStringAttr(name));
    };
    Value memory = b.create<IsMpuOp>(loc, b.getI1Type());
    b.replaceOp(op, {symbol("clusterId"), symbol("grid"), symbol("clusterDim"),
                     symbol("coreId"), memory});
    return success();
  }
};

template <typename Source, typename Target>
struct ConvertPanelPrimitive : OpConversionPattern<Source> {
  ConvertPanelPrimitive(TypeConverter &converter, MLIRContext *ctx,
                        const TargetProfile &profile, StringRef implementation,
                        PatternBenefit benefit = 1)
      : OpConversionPattern<Source>(converter, ctx, benefit),
        profile(profile), implementation(implementation) {}
  LogicalResult matchAndRewrite(Source op, typename Source::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto loc = op.getLoc();
    Target native;
    if constexpr (std::is_same_v<Target, TileTransposeOp>) {
      auto dst = cast<MemRefType>(args.getOperands().front().getType());
      unsigned bits = dst.getElementTypeBitWidth();
      if (bits != 8 && bits != 16 && bits != 32)
        return b.notifyMatchFailure(op, "unsupported transpose element width");
      unsigned bytes = bits / 8;
      auto rows = getConstantIntValue(args.getRows());
      auto cols = getConstantIntValue(args.getColumns());
      if ((rows && (*rows <= 0 || (*rows * bytes) % 64 != 0)) ||
          (cols && (*cols <= 0 || (*cols * bytes) % 64 != 0)))
        return b.notifyMatchFailure(
            op, "NRAM transpose requires 64-byte aligned extents");
      auto instruction = bits == 8 ? TransposeInstruction::B8
                         : bits == 16 ? TransposeInstruction::B16
                                      : TransposeInstruction::B32;
      native = b.template create<Target>(loc, args.getOutput(), args.getInput(),
                                         args.getRows(), args.getColumns(),
                                         instruction);
    } else if constexpr (std::is_same_v<Source, dsa::FinitePanelOp>) {
      Type element = cast<MemRefType>(args.getInput().getType()).getElementType();
      Value exponent = b.create<arith::ConstantIntOp>(
          loc, element.isF16() ? 0x7c00 : 0x7f80, 32);
      native = b.template create<Target>(loc, args.getInput(), args.getScratch(),
                                         args.getElements(), exponent);
    } else if constexpr (std::is_same_v<Source, dsa::NormalProductPanelOp>) {
      native = b.template create<Target>(
          loc, args.getInput(), args.getMagnitudeScratch(),
          args.getFlagScratch(), args.getElements(), args.getScratchElements());
    } else {
      if constexpr (std::is_same_v<Source, dsa::MemberRampOp>) {
        if (!cast<MemRefType>(args.getDestination().getType())
                 .getElementType()
                 .isSignlessInteger(32))
          return b.notifyMatchFailure(op, "expected i32 member ramp destination");
      } else if constexpr (std::is_same_v<Source, dsa::StableFilterOp>) {
        Type dstElem =
            cast<MemRefType>(args.getDestination().getType()).getElementType();
        Type srcElem =
            cast<MemRefType>(args.getPayload().getType()).getElementType();
        Type predElem =
            cast<MemRefType>(args.getPredicate().getType()).getElementType();
        Type scratchElem =
            cast<MemRefType>(args.getScratch().getType()).getElementType();
        if (!dstElem.isSignlessInteger(32) || !srcElem.isSignlessInteger(32) ||
            !scratchElem.isSignlessInteger(32) ||
            (!predElem.isF32() && !predElem.isSignlessInteger(32)))
          return b.notifyMatchFailure(op, "unsupported stable filter types");
      }
      native = b.template create<Target>(loc, op->getResultTypes(),
                                         args.getOperands());
    }
    native->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    native->setAttr("ci.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.replaceOp(op, native->getResults());
    return success();
  }

private:
  const TargetProfile &profile;
  StringRef implementation;
};

struct VectorInclusiveScan : OpConversionPattern<dsa::InclusiveScanOp> {
  VectorInclusiveScan(TypeConverter &converter, MLIRContext *ctx,
                      const TargetProfile &profile)
      : OpConversionPattern(converter, ctx, 2), profile(profile) {}

  LogicalResult matchAndRewrite(dsa::InclusiveScanOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    constexpr StringLiteral impl = "exits/bangc::inclusive-scan";
    if (auto error = profile.checkImplementation(impl))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    Type elem = cast<MemRefType>(args.getDestination().getType()).getElementType();
    if (elem.isF32()) {
      NumericalOptions opts = profile.numerical;
      if (auto *fmp = profile.services.get<intentdsl::kir::FastMathPolicy>())
        opts.defaultFastMath = opts.defaultFastMath | fmp->defaultFlags;
      if (!hasFastMath(op, arith::FastMathFlags::reassoc | arith::FastMathFlags::nsz, opts) ||
          !allowsSubnormalFlush(op, opts))
        return b.notifyMatchFailure(op, "f32 tree scan requires reassoc, nsz, and FTZ");
    } else if (!elem.isSignlessInteger(32)) {
      return b.notifyMatchFailure(op, "unsupported inclusive scan element type");
    }
    auto scan = b.create<ScanSumOp>(op.getLoc(), args.getDestination(),
                                    args.getSource(), args.getScratch(),
                                    args.getLanes(), args.getLive());
    scan->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    scan->setAttr("ci.implementation", b.getStringAttr(impl));
    bindPatternRuntimeSource(b, *op, profile, impl);
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

struct ScalarInclusiveScan : OpConversionPattern<dsa::InclusiveScanOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(dsa::InclusiveScanOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Type elem = cast<MemRefType>(args.getDestination().getType()).getElementType();
    if (!elem.isF32() && !elem.isSignlessInteger(32))
      return b.notifyMatchFailure(op, "unsupported scalar scan element type");
    Location loc = op.getLoc();
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value step = b.create<arith::ConstantIndexOp>(loc, 1);
    Value end = b.create<arith::IndexCastOp>(loc, b.getIndexType(), args.getLive());
    Value seed = elem.isF32()
                     ? Value(b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.0f)))
                     : Value(b.create<arith::ConstantIntOp>(loc, 0, 32));
    b.create<scf::ForOp>(
        loc, zero, end, step, ValueRange{seed},
        [&](OpBuilder &body, Location loc, Value iv, ValueRange carry) {
          Value idx = body.create<arith::IndexCastOp>(loc, body.getI64Type(), iv);
          Value val = body.create<LoadScalarOp>(loc, elem, args.getSource(), idx);
          Value next = elem.isF32()
                           ? Value(body.create<arith::AddFOp>(loc, carry[0], val))
                           : Value(body.create<arith::AddIOp>(loc, carry[0], val));
          body.create<StoreScalarOp>(loc, args.getDestination(), idx, next);
          body.create<scf::YieldOp>(loc, next);
        });
    b.eraseOp(op);
    return success();
  }
};

struct ScalarMemberRamp : OpConversionPattern<dsa::MemberRampOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(dsa::MemberRampOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Type elem = cast<MemRefType>(args.getDestination().getType()).getElementType();
    if (!elem.isSignlessInteger(32))
      return b.notifyMatchFailure(op, "unsupported scalar member ramp type");
    Location loc = op.getLoc();
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value step = b.create<arith::ConstantIndexOp>(loc, 1);
    Value end = b.create<arith::IndexCastOp>(loc, b.getIndexType(), args.getLive());
    b.create<scf::ForOp>(
        loc, zero, end, step, ValueRange{},
        [&](OpBuilder &body, Location loc, Value iv, ValueRange) {
          Value idx = body.create<arith::IndexCastOp>(loc, body.getI64Type(), iv);
          Value sum = body.create<arith::AddIOp>(loc, args.getFirst(), idx);
          Value val = body.create<arith::TruncIOp>(loc, elem, sum);
          body.create<StoreScalarOp>(loc, args.getDestination(), idx, val);
          body.create<scf::YieldOp>(loc);
        });
    b.eraseOp(op);
    return success();
  }
};

struct ScalarStableFilter : OpConversionPattern<dsa::StableFilterOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(dsa::StableFilterOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Type dstElem =
        cast<MemRefType>(args.getDestination().getType()).getElementType();
    Type srcElem =
        cast<MemRefType>(args.getPayload().getType()).getElementType();
    Type predElem =
        cast<MemRefType>(args.getPredicate().getType()).getElementType();
    if (!dstElem.isSignlessInteger(32) || !srcElem.isSignlessInteger(32) ||
        (!predElem.isF32() && !predElem.isSignlessInteger(32)))
      return b.notifyMatchFailure(op, "unsupported scalar stable filter types");
    Location loc = op.getLoc();
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value step = b.create<arith::ConstantIndexOp>(loc, 1);
    Value end = b.create<arith::IndexCastOp>(loc, b.getIndexType(), args.getLive());
    Value seed = b.create<arith::ConstantIntOp>(loc, 0, 32);
    Value predZero =
        predElem.isF32()
            ? Value(b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.0f)))
            : seed;
    auto loop = b.create<scf::ForOp>(
        loc, zero, end, step, ValueRange{seed},
        [&](OpBuilder &body, Location loc, Value iv, ValueRange carry) {
          Value idx = body.create<arith::IndexCastOp>(loc, body.getI64Type(), iv);
          Value pred = body.create<LoadScalarOp>(loc, predElem, args.getPredicate(), idx);
          Value keep =
              predElem.isF32()
                  ? Value(body.create<arith::CmpFOp>(
                        loc, arith::CmpFPredicate::UNE, pred, predZero))
                  : Value(body.create<arith::CmpIOp>(
                        loc, arith::CmpIPredicate::sgt, pred, predZero));
          body.create<scf::IfOp>(loc, keep, [&](OpBuilder &thenB, Location loc) {
            Value item =
                thenB.create<LoadScalarOp>(loc, srcElem, args.getPayload(), idx);
            Value outIdx =
                thenB.create<arith::ExtSIOp>(loc, thenB.getI64Type(), carry[0]);
            thenB.create<StoreScalarOp>(loc, args.getDestination(), outIdx, item);
            thenB.create<scf::YieldOp>(loc);
          });
          Value delta = body.create<arith::ExtUIOp>(loc, body.getI32Type(), keep);
          Value next = body.create<arith::AddIOp>(loc, carry[0], delta);
          body.create<scf::YieldOp>(loc, next);
        });
    b.replaceOp(op, loop.getResult(0));
    return success();
  }
};

bool isBf16Cast(Operation *op) {
  Type input = op->getOperand(0).getType(), output = op->getResult(0).getType();
  return (input.isBF16() && output.isF32()) ||
         (input.isF32() && output.isBF16());
}

template <typename Op>
struct ConvertBf16Cast : OpConversionPattern<Op> {
  ConvertBf16Cast(TypeConverter &converter, MLIRContext *ctx,
                  const TargetProfile &profile)
      : OpConversionPattern<Op>(converter, ctx), profile(profile) {}
  LogicalResult matchAndRewrite(Op op, typename Op::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    if (op->template getParentOfType<dsa::LocalMapOp>() || !isBf16Cast(op))
      return failure();
    constexpr StringLiteral implementation = "exits/bangc::bf16-scalar-convert";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto scalar = b.create<Bf16ScalarOp>(
        op.getLoc(), op.getType(), args.getIn(),
        op.getType().isBF16() ? Bf16ScalarConversion::Narrow
                              : Bf16ScalarConversion::Widen);
    scalar->setAttr("ci.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.replaceOp(op, scalar.getResult());
    return success();
  }

private:
  const TargetProfile &profile;
};

bool isI32ToBf16(Operation *op) {
  return op->getOperand(0).getType().isSignlessInteger(32) &&
         op->getResult(0).getType().isBF16();
}

struct ConvertI32ToBf16 : OpConversionPattern<arith::SIToFPOp> {
  ConvertI32ToBf16(TypeConverter &converter, MLIRContext *context,
                   const TargetProfile &profile)
      : OpConversionPattern(converter, context), profile(profile) {}

  LogicalResult matchAndRewrite(arith::SIToFPOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    if (op->getParentOfType<dsa::LocalMapOp>() || !isI32ToBf16(op))
      return failure();
    constexpr StringLiteral impl = "exits/bangc::i32-to-bf16";
    if (auto error = profile.checkImplementation(impl))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto cast = b.create<I32ToBf16Op>(op.getLoc(), op.getType(), args.getIn());
    cast->setAttr("ci.implementation", b.getStringAttr(impl));
    bindPatternRuntimeSource(b, *op, profile, impl);
    b.replaceOp(op, cast.getResult());
    return success();
  }

private:
  const TargetProfile &profile;
};

struct ConvertPhilox : OpConversionPattern<intentdsl::iblock::PhiloxUniform> {
  ConvertPhilox(TypeConverter &converter, MLIRContext *ctx,
                const TargetProfile &profile)
      : OpConversionPattern(converter, ctx), profile(profile) {}

  LogicalResult matchAndRewrite(intentdsl::iblock::PhiloxUniform op,
                                OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    if (!op.getValue().getType().isF32())
      return b.notifyMatchFailure(op, "requires one logical Philox counter");
    // Use the former row lowering's exact Philox4x32-10 element primitive.
    constexpr StringLiteral implementation = "exits/bangc::philox4x32-element";
    if (auto e = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(e)));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    auto scalar = b.replaceOpWithNewOp<PhiloxAtOp>(
        op, op.getValue().getType(), args.getKey(), args.getPosition());
    scalar->setAttr("ci.implementation", b.getStringAttr(implementation));
    return success();
  }

private:
  const TargetProfile &profile;
};

struct ConvertOwnerSchedule : OpConversionPattern<dsa::OwnerScheduleOp> {
  ConvertOwnerSchedule(TypeConverter &converter, MLIRContext *ctx,
                       const TargetProfile &profile)
      : OpConversionPattern(converter, ctx), profile(profile) {}

  LogicalResult matchAndRewrite(dsa::OwnerScheduleOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto fn = op->getParentOfType<func::FuncOp>();
    auto metadata = orderedPackage(fn, args.getOwners(), args.getTile(),
                                  args.getParticipants(), args.getOwnerBytes());
    if (failed(metadata))
      return failure();
    auto module = fn->getParentOfType<ModuleOp>();
    b.modifyOpInPlace(module, [&] { module->setAttr("bangc_src.package", *metadata); });
    b.modifyOpInPlace(fn, [&] { fn->setAttr("bangc.entry", b.getStringAttr("intent_enqueue")); });
    Location loc = op.getLoc();
    auto program = b.create<OrderedProgramOp>(loc, args.getTile(), args.getOwners(),
                                               args.getParticipants(), args.getOwnerBytes());
    b.createBlock(&program.getSources());
    IntegerAttr span;
    if (args.getDispatchSpan())
      span = args.getDispatchSpanAttr();
    b.createBlock(&program.getDevice());
    auto kernel = b.create<DeviceKernelOp>(loc, fn.getArguments(), span);
    b.inlineRegionBefore(op.getBody(), kernel.getBody(), kernel.getBody().end());
    b.createBlock(&program.getHost());
    if (span)
      b.create<ChunkedEnqueueOp>(loc, fn.getArguments(), span);
    else if (op.getCooperative())
      b.create<UnionEnqueueOp>(loc, fn.getArguments());
    else
      b.create<BlockEnqueueOp>(loc, fn.getArguments());
    kernel.walk([&](Operation *site) {
      if (auto impl = site->getAttrOfType<StringAttr>("ci.implementation"))
        bindPatternRuntimeSource(b, *site, profile, impl.getValue());
    });
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

struct ConvertAtomicUpdate : OpConversionPattern<dsa::AtomicUpdateOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(dsa::AtomicUpdateOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    using Kind = dsa::AtomicUpdateKind;
    if (args.getKind() == Kind::Load) {
      b.replaceOpWithNewOp<AtomicReadByAddOp>(op, op.getOld().getType(),
                                             args.getAddress());
      return success();
    }
    auto instruction = [](Kind kind) {
      switch (kind) {
      case Kind::Add: return AtomicInstruction::Add;
      case Kind::Store:
      case Kind::Exchange: return AtomicInstruction::Exchange;
      case Kind::CompareExchange: return AtomicInstruction::CompareExchange;
      case Kind::And: return AtomicInstruction::And;
      case Kind::Or: return AtomicInstruction::Or;
      case Kind::Xor: return AtomicInstruction::Xor;
      case Kind::Min: return AtomicInstruction::Min;
      case Kind::Max: return AtomicInstruction::Max;
      case Kind::Load: break;
      }
      llvm_unreachable("invalid DSA atomic update");
    };
    b.replaceOpWithNewOp<ScalarAtomicOp>(
        op, op.getOld().getType(), args.getAddress(), args.getData(),
        instruction(args.getKind()));
    return success();
  }
};

struct ConvertTicketBatch : OpConversionPattern<dsa::ReserveTicketBatchOp> {
  ConvertTicketBatch(TypeConverter &converter, MLIRContext *ctx,
                     const TargetProfile &profile)
      : OpConversionPattern(converter, ctx), profile(profile) {}

  LogicalResult matchAndRewrite(dsa::ReserveTicketBatchOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    // reservations.mlu groups touched bins for the mtp_372 __bang_atomic_add
    // overload declared in CNCC bang_device_functions_decls.h.
    constexpr StringLiteral implementation = "exits/bangc::key-reservation";
    if (auto e = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(e)));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    auto batch = b.replaceOpWithNewOp<ReserveTicketsOp>(
        op, TypeRange{}, args.getOperands());
    batch->setAttr("ci.implementation", b.getStringAttr(implementation));
    return success();
  }

private:
  const TargetProfile &profile;
};

struct NativeAtomicSlice : OpConversionPattern<dsa::AtomicAddSliceOp> {
  NativeAtomicSlice(TypeConverter &converter, MLIRContext *ctx,
                    const TargetProfile &profile)
      : OpConversionPattern(converter, ctx, 2), profile(profile) {}

  LogicalResult matchAndRewrite(dsa::AtomicAddSliceOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    constexpr StringLiteral implementation = "exits/bangc::native-row-atomic-add";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    // CNCC bang_device_functions_decls.h permits the old-value output to
    // overlap the NRAM delta vector for the FP32 __bang_atomic_add overload.
    auto update = b.replaceOpWithNewOp<AtomicAddOp>(
        op, args.getStaging(), args.getDestination(), args.getStaging(), args.getElements());
    update->setAttr("ci.implementation", b.getStringAttr(implementation));
    return success();
  }
  const TargetProfile &profile;
};

struct ScalarAtomicSlice : OpConversionPattern<dsa::AtomicAddSliceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(dsa::AtomicAddSliceOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Location loc = op.getLoc();
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value step = b.create<arith::ConstantIndexOp>(loc, 1);
    Value end = b.create<arith::IndexCastOp>(loc, b.getIndexType(), args.getElements());
    Value one = b.create<arith::ConstantIntOp>(loc, 1, 64);
    b.create<scf::ForOp>(loc, zero, end, step, ValueRange{},
        [&](OpBuilder &at, Location loc, Value lane, ValueRange) {
          Value offset = at.create<arith::IndexCastOp>(loc, b.getI64Type(), lane);
          auto pointer = [&](Value base) -> Value {
            MemRefType type = MemRefType::Builder(cast<MemRefType>(base.getType()))
                                  .setShape({ShapedType::kDynamic});
            return at.create<AddressOp>(loc, type, base, ValueRange{offset},
                                        ValueRange{one}, int32_t(64));
          };
          Value delta = pointer(args.getStaging());
          auto update = at.create<AtomicAddOp>(
              loc, delta, pointer(args.getDestination()), delta, one);
          update->setAttr("ci.implementation",
                          at.getStringAttr("exits/bangc::native-row-atomic-add"));
          at.create<scf::YieldOp>(loc);
        });
    b.eraseOp(op);
    return success();
  }
};
} // namespace

void ownerSchedulePatterns(Unit &u, DialectGate &gate) {
  auto philox = intentdsl::iblock::PhiloxUniform::getOperationName().str();
  gate.illegalOps.insert(philox);
  compilerinfra::PatternContribution ownerPhiloxPattern;
  ownerPhiloxPattern.name = "owner-philox";
  ownerPhiloxPattern.at = "bangc@callable";
  ownerPhiloxPattern.kind = PatternKind::Conversion;
  ownerPhiloxPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        patterns.add<ConvertPhilox>(*converter, patterns.getContext(), profile);
      };
  ownerPhiloxPattern.dependentDialects =
      [](DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, intentdsl::iblock::IblockDialect>();
      };
  u.patterns.push_back({std::move(ownerPhiloxPattern), COMPILERINFRA_SOURCE});

  auto illegal = [&](StringRef name) {
    gate.illegalOps.insert(name.str());
  };
  illegal(dsa::OwnerScheduleOp::getOperationName());
  illegal(dsa::LocalAllocOp::getOperationName());
  illegal(dsa::LocalViewOp::getOperationName());
  illegal(dsa::SelectPanelOp::getOperationName());
  illegal(dsa::LinearAddressOp::getOperationName());
  illegal(dsa::TransferOp::getOperationName());
  illegal(dsa::StridedTransferOp::getOperationName());
  illegal(dsa::FenceOp::getOperationName());
  illegal(dsa::ParticipantRangeOp::getOperationName());
  illegal(dsa::ClusterRangeOp::getOperationName());
  illegal(dsa::LoadElementOp::getOperationName());
  illegal(dsa::StoreElementOp::getOperationName());
  illegal(dsa::AtomicUpdateOp::getOperationName());
  illegal(dsa::AtomicAddSliceOp::getOperationName());
  illegal(dsa::OrderedSelectionOp::getOperationName());
  illegal(dsa::SegmentedProductOp::getOperationName());
  illegal(dsa::OrderedScatterOp::getOperationName());
  illegal(dsa::CountEncodedKeysOp::getOperationName());
  illegal(dsa::KeyHistogramOp::getOperationName());
  illegal(dsa::PhiloxStripOp::getOperationName());
  illegal(dsa::InclusiveScanOp::getOperationName());
  illegal(dsa::MemberRampOp::getOperationName());
  illegal(dsa::StableFilterOp::getOperationName());
  illegal(dsa::ReserveTicketBatchOp::getOperationName());
  illegal(dsa::LocalFillOp::getOperationName());
  illegal(dsa::TransposePanelOp::getOperationName());
  illegal(dsa::NormalProductPanelOp::getOperationName());
  illegal(dsa::SubnormalBf16ProductOp::getOperationName());
  illegal(dsa::NarrowBf16AccumulatorOp::getOperationName());
  illegal(dsa::FinitePanelOp::getOperationName());
  illegal(dsa::PanelMagnitudeOp::getOperationName());
  PatternContribution vectorAtomic;
  vectorAtomic.name = "vector-atomic-add";
  vectorAtomic.at = "bangc@callable";
  vectorAtomic.kind = PatternKind::Conversion;
  vectorAtomic.populate = [](RewritePatternSet &patterns, TypeConverter *converter,
                             const TargetProfile &profile) {
    patterns.add<NativeAtomicSlice>(*converter, patterns.getContext(), profile);
  };
  u.patterns.push_back({std::move(vectorAtomic), COMPILERINFRA_SOURCE});
  PatternContribution scalarAtomic;
  scalarAtomic.name = "scalar-atomic-add";
  scalarAtomic.at = "bangc@callable";
  scalarAtomic.kind = PatternKind::Conversion;
  scalarAtomic.populate = [](RewritePatternSet &patterns, TypeConverter *converter,
                             const TargetProfile &) {
    patterns.add<ScalarAtomicSlice>(*converter, patterns.getContext());
  };
  u.patterns.push_back({std::move(scalarAtomic), COMPILERINFRA_SOURCE});
  for (auto [name, implementation, benefit] :
       {std::tuple{"vector-ordered-selection", "exits/bangc::ordered-selection", 2},
        {"scalar-ordered-selection", "exits/bangc::ordered-selection-scalar", 1}}) {
    PatternContribution selection;
    selection.name = name;
    selection.at = "bangc@callable";
    selection.kind = PatternKind::Conversion;
    selection.populate =
        [implementation, benefit](RewritePatternSet &patterns, TypeConverter *converter,
                                  const TargetProfile &profile) {
          patterns.add<ConvertPanelPrimitive<dsa::OrderedSelectionOp, OrderedSelectOp>>(
              *converter, patterns.getContext(), profile, implementation, benefit);
        };
    u.patterns.push_back({std::move(selection), COMPILERINFRA_SOURCE});
  }
  for (auto [name, implementation, benefit] :
       {std::tuple{"vector-segmented-product", "exits/bangc::segmented-indexed-product", 2},
        {"scalar-segmented-product", "exits/bangc::segmented-indexed-product-scalar", 1}}) {
    PatternContribution segment;
    segment.name = name;
    segment.at = "bangc@callable";
    segment.kind = PatternKind::Conversion;
    segment.populate =
        [implementation, benefit](RewritePatternSet &patterns, TypeConverter *converter,
                                  const TargetProfile &profile) {
          patterns.add<ConvertPanelPrimitive<dsa::SegmentedProductOp, SegmentProductOp>>(
              *converter, patterns.getContext(), profile, implementation, benefit);
        };
    u.patterns.push_back({std::move(segment), COMPILERINFRA_SOURCE});
  }
  PatternContribution scatter;
  scatter.name = "lower-ordered-scatter";
  scatter.at = "bangc@callable";
  scatter.kind = PatternKind::Conversion;
  scatter.populate = [](RewritePatternSet &patterns, TypeConverter *converter,
                        const TargetProfile &profile) {
    patterns.add<ConvertPanelPrimitive<dsa::OrderedScatterOp, OrderedScatterOp>>(
        *converter, patterns.getContext(), profile, "exits/bangc::ordered-indexed-publish");
    patterns.add<ConvertPanelPrimitive<dsa::CountEncodedKeysOp, CountEncodedKeysOp>>(
        *converter, patterns.getContext(), profile, "exits/bangc::encoded-bin-accumulate");
    patterns.add<ConvertPanelPrimitive<dsa::KeyHistogramOp, KeyHistogramOp>>(
        *converter, patterns.getContext(), profile, "exits/bangc::wram-key-count");
  };
  u.patterns.push_back({std::move(scatter), COMPILERINFRA_SOURCE});
  PatternContribution philoxStrip;
  philoxStrip.name = "lower-philox-strip";
  philoxStrip.at = "bangc@callable";
  philoxStrip.kind = PatternKind::Conversion;
  philoxStrip.populate = [](RewritePatternSet &patterns, TypeConverter *converter,
                            const TargetProfile &profile) {
    patterns.add<ConvertPanelPrimitive<dsa::PhiloxStripOp, PhiloxUniformOp>>(
        *converter, patterns.getContext(), profile, "exits/bangc::philox4x32-linear");
  };
  u.patterns.push_back({std::move(philoxStrip), COMPILERINFRA_SOURCE});
  PatternContribution inclusiveScan;
  inclusiveScan.name = "lower-inclusive-scan";
  inclusiveScan.at = "bangc@callable";
  inclusiveScan.kind = PatternKind::Conversion;
  inclusiveScan.populate = [](RewritePatternSet &patterns, TypeConverter *converter,
                              const TargetProfile &profile) {
    patterns.add<VectorInclusiveScan>(*converter, patterns.getContext(), profile);
    patterns.add<ScalarInclusiveScan>(*converter, patterns.getContext());
  };
  u.patterns.push_back({std::move(inclusiveScan), COMPILERINFRA_SOURCE});
  PatternContribution stableFilter;
  stableFilter.name = "lower-stable-filter";
  stableFilter.at = "bangc@callable";
  stableFilter.kind = PatternKind::Conversion;
  stableFilter.populate = [](RewritePatternSet &patterns, TypeConverter *converter,
                             const TargetProfile &profile) {
    auto *ctx = patterns.getContext();
    patterns.add<ConvertPanelPrimitive<dsa::MemberRampOp, MemberRampOp>>(
        *converter, ctx, profile, "exits/bangc::member-ramp", 2);
    patterns.add<ScalarMemberRamp>(*converter, ctx, 1);
    patterns.add<ConvertPanelPrimitive<dsa::StableFilterOp, StableFilterOp>>(
        *converter, ctx, profile, "exits/bangc::stable-filter", 2);
    patterns.add<ScalarStableFilter>(*converter, ctx, 1);
  };
  u.patterns.push_back({std::move(stableFilter), COMPILERINFRA_SOURCE});
  for (StringRef name : {"arith.extf", "arith.truncf"}) {
    gate.dynamicOps.emplace(name.str(), [](Operation *site, const TargetProfile &) {
      return !isBf16Cast(site);
    });
  }
  gate.dynamicOps.emplace(arith::SIToFPOp::getOperationName().str(),
                          [](Operation *site, const TargetProfile &) {
                            return !isI32ToBf16(site);
                          });
  for (StringRef name : {"scf.for", "scf.if", "scf.while", "scf.yield", "scf.condition"}) {
    gate.dynamicOps.emplace(name.str(), [](Operation *site, const TargetProfile &) {
      auto scheduled = [](Type type) {
        auto memref = dyn_cast<MemRefType>(type);
        return memref && physicalSpace(memref).has_value();
      };
      if (llvm::any_of(site->getOperandTypes(), scheduled) ||
          llvm::any_of(site->getResultTypes(), scheduled))
        return false;
      for (Region &region : site->getRegions())
        for (Block &block : region)
          if (llvm::any_of(block.getArgumentTypes(), scheduled))
            return false;
      return true;
    });
  }
  compilerinfra::PatternContribution orderedSchedulePattern;
  orderedSchedulePattern.name = "ordered-schedule";
  orderedSchedulePattern.at = "bangc@callable";
  orderedSchedulePattern.kind = PatternKind::Conversion;
  orderedSchedulePattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &p) {
        auto *ctx = patterns.getContext();
        converter->addConversion([](MemRefType type) -> Type {
          auto space = physicalSpace(type);
          if (!space)
            return type;
          return MemRefType::Builder(type).setMemorySpace(
              IntegerAttr::get(IntegerType::get(type.getContext(), 32), *space));
        });
        scf::populateSCFStructuralTypeConversions(*converter, patterns);
        patterns.add<ConvertRange, ConvertClusterRange, ConvertAllocation,
                     ConvertAddress, ConvertFence,
                     ConvertLocalMemory<dsa::LocalViewOp, NramPtrOp>,
                     ConvertLocalMemory<dsa::SelectPanelOp, arith::SelectOp>,
                     ConvertLocalMemory<dsa::LoadElementOp, LoadScalarOp>,
                     ConvertLocalMemory<dsa::StoreElementOp, StoreScalarOp>,
                     ConvertLocalMemory<dsa::LocalFillOp, FillOp>,
                     ConvertTransfer<dsa::TransferOp, Memcpy1DOp>>(*converter, ctx);
        patterns.add<ConvertTransfer<dsa::StridedTransferOp, Memcpy2DOp>>(
            *converter, ctx, 2);
        patterns.add<ScalarStridedTransfer>(*converter, ctx, 1);
        patterns.add<ConvertPanelPrimitive<dsa::TransposePanelOp, TileTransposeOp>>(
            *converter, ctx, p, "exits/bangc::nram-transpose", 2);
        patterns.add<ScalarTransposePanel>(*converter, ctx, 1);
        patterns.add<ConvertPanelPrimitive<dsa::FinitePanelOp, FinitePanelOp>>(
            *converter, ctx, p, "exits/bangc::finite-panel");
        patterns.add<
            ConvertPanelPrimitive<dsa::PanelMagnitudeOp, PanelMagnitudeOp>>(
            *converter, ctx, p, "exits/bangc::panel-magnitude");
        patterns.add<ConvertPanelPrimitive<dsa::NormalProductPanelOp, Bf16PanelGuardOp>>(
            *converter, ctx, p, "exits/bangc::bf16-panel-guard");
        patterns.add<ConvertPanelPrimitive<dsa::SubnormalBf16ProductOp, Bf16IeeeDotOp>>(
            *converter, ctx, p, "exits/bangc::bf16-ieee-dot");
        patterns.add<ConvertPanelPrimitive<dsa::NarrowBf16AccumulatorOp, Bf16AccNarrowOp>>(
            *converter, ctx, p, "exits/bangc::bf16-acc-narrow");
        patterns.add<ConvertBf16Cast<arith::ExtFOp>, ConvertBf16Cast<arith::TruncFOp>>(
            *converter, ctx, p);
        patterns.add<ConvertI32ToBf16>(*converter, ctx, p);
        patterns.add<ConvertAtomicUpdate>(*converter, ctx);
        patterns.add<ConvertTicketBatch>(*converter, ctx, p);
        patterns.add<ConvertOwnerSchedule>(*converter, ctx, p);
      };
  orderedSchedulePattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect, scf::SCFDialect>();
      };
  u.patterns.push_back({std::move(orderedSchedulePattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
