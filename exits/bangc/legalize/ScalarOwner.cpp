#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/storage/dsa/Dialect.h.inc"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Transforms/DialectConversion.h"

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
using intentdsl::iblock::OrderedOwnerAtomic;

namespace {
DenseI64ArrayAttr viewLayout(Value base, StringRef key) {
  auto arg = dyn_cast<BlockArgument>(base);
  auto fn = arg ? dyn_cast_or_null<func::FuncOp>(arg.getOwner()->getParentOp())
                : func::FuncOp();
  return fn ? fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), key)
            : DenseI64ArrayAttr();
}

Value integer(OpBuilder &b, Location loc, int64_t value) {
  return b.create<arith::ConstantIntOp>(loc, value, 64);
}

MemRefType pointerType(OpBuilder &b, Type element) {
  return MemRefType::get({ShapedType::kDynamic}, element, AffineMap{},
                         b.getI32IntegerAttr(0));
}

Value address(OpBuilder &b, Location loc, Value base, ValueRange indices,
              ArrayRef<int64_t> strides) {
  SmallVector<Value> coords, steps;
  for (auto [coord, stride] : llvm::zip_equal(indices, strides)) {
    coords.push_back(b.create<arith::IndexCastOp>(loc, b.getI64Type(), coord));
    steps.push_back(integer(b, loc, stride));
  }
  Type element = cast<MemRefType>(base.getType()).getElementType();
  return b.create<AddressOp>(loc, pointerType(b, element), base, coords, steps,
                              b.getI32IntegerAttr(64));
}

template <typename Access>
struct ScalarAccess : OpConversionPattern<Access> {
  using OpConversionPattern<Access>::OpConversionPattern;

  LogicalResult matchAndRewrite(Access op, typename Access::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    auto strides = viewLayout(op.getMemref(), "block.strides");
    if (!strides || strides.size() != args.getIndices().size())
      return b.notifyMatchFailure(op, "expected a bound external view");
    auto loc = op.getLoc();
    Value ptr = address(b, loc, args.getMemref(), args.getIndices(), strides);
    Value zero = integer(b, loc, 0);
    if constexpr (std::is_same_v<Access, memref::LoadOp>)
      b.replaceOpWithNewOp<LoadScalarOp>(op, op.getType(), ptr, zero);
    else
      b.replaceOpWithNewOp<StoreScalarOp>(op, ptr, zero, args.getValue());
    return success();
  }
};

struct ScalarDim : OpConversionPattern<memref::DimOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(memref::DimOp op, OpAdaptor,
                                ConversionPatternRewriter &b) const override {
    auto shape = viewLayout(op.getSource(), "block.shape");
    auto axis = op.getConstantIndex();
    if (!shape || !axis || *axis < 0 || size_t(*axis) >= shape.size())
      return b.notifyMatchFailure(op, "expected a bound argument extent");
    b.replaceOpWithNewOp<arith::ConstantIndexOp>(op, shape[*axis]);
    return success();
  }
};

struct OwnerAtomic : OpConversionPattern<OrderedOwnerAtomic> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(OrderedOwnerAtomic op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    if (op.getOrdering() == "seq_cst")
      return op.emitError("MLU370 has no cross-address sequential-consistency primitive");
    auto strides = viewLayout(op.getBase(), "block.strides");
    auto kind = dsa::symbolizeAtomicUpdateKind(op.getKind());
    if (!strides || !kind)
      return b.notifyMatchFailure(op, "expected a bound view and supported atomic");
    auto loc = op.getLoc();
    auto elements = args.getOperands().drop_front();
    Value ptr = address(b, loc, args.getBase(), elements.take_front(strides.size()),
                        strides);
    if (op.getOrdering() == "release" || op.getOrdering() == "acq_rel")
      b.create<dsa::FenceOp>(loc, dsa::FenceScope::All);
    auto atomic = b.create<dsa::AtomicUpdateOp>(
        loc, b.getI32Type(), ptr, elements.drop_front(strides.size()), *kind);
    if (op.getOrdering() == "acquire" || op.getOrdering() == "acq_rel")
      b.create<dsa::FenceOp>(loc, dsa::FenceScope::All);
    b.replaceOp(op, atomic.getOld());
    return success();
  }
};

template <typename Math>
struct ScalarMath : OpConversionPattern<Math> {
  using OpConversionPattern<Math>::OpConversionPattern;

  LogicalResult matchAndRewrite(Math op, typename Math::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    if (op->template getParentOfType<dsa::LocalMapOp>() || !op.getType().isF32())
      return b.notifyMatchFailure(op, "expected scalar FP32 math");
    StringRef intrinsic = Math::getOperationName().split('.').second;
    if constexpr (std::is_same_v<Math, math::AbsFOp>)
      intrinsic = "fabs";
    if constexpr (std::is_same_v<Math, arith::MinimumFOp>)
      intrinsic = "min_ieee";
    b.replaceOpWithNewOp<ScalarMathOp>(op, op.getType(), args.getOperands(),
                                      b.getStringAttr(intrinsic));
    return success();
  }
};

LoadScalarOp externalI64Load(Value value) {
  if (!value.getType().isInteger(64))
    return {};
  auto load = value.getDefiningOp<LoadScalarOp>();
  if (!load)
    return {};
  auto type = cast<MemRefType>(load.getPtr().getType());
  auto space = dyn_cast_or_null<IntegerAttr>(type.getMemorySpace());
  return !space || space.getInt() == 0 ? load : LoadScalarOp();
}

Value stripWideIndexCasts(Value value) {
  // The BANG C terminal represents index and i64 as long long. Signed
  // and unsigned index casts between these two types preserve all bits.
  auto wide = [](Type type) { return type.isIndex() || type.isInteger(64); };
  while (wide(value.getType())) {
    auto *cast = value.getDefiningOp();
    if (!isa_and_nonnull<arith::IndexCastOp, arith::IndexCastUIOp>(cast))
      break;
    Value input = cast->getOperand(0);
    if (!wide(input.getType()))
      break;
    value = input;
  }
  return value;
}

bool requiresWordCompare(arith::CmpIOp op) {
  auto predicate = op.getPredicate();
  if (predicate != arith::CmpIPredicate::eq && predicate != arith::CmpIPredicate::ne)
    return false;
  auto fromExternal = [](Value v) {
    v = stripWideIndexCasts(v);
    return v.getType().isInteger(64) &&
           (externalI64Load(v) || v.getDefiningOp<memref::LoadOp>());
  };
  return fromExternal(op.getLhs()) || fromExternal(op.getRhs());
}

struct CompareExternalWords : OpConversionPattern<arith::CmpIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(arith::CmpIOp op, OpAdaptor,
                                ConversionPatternRewriter &b) const override {
    if (!requiresWordCompare(op))
      return failure();
    // On mtp_372, GDRAM scalar loads followed by eq.gpr.s64 may
    // ignore bits 48–63. Read and compare the two little-endian words.
    auto loc = op.getLoc();
    auto words = [&](Value original) -> std::pair<Value, Value> {
      Value v = b.getRemappedValue(stripWideIndexCasts(original));
      if (auto load = externalI64Load(v)) {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPoint(load);
        auto ptr = b.create<AddressOp>(
            loc, pointerType(b, b.getI32Type()), load.getPtr(), ValueRange{},
            ValueRange{}, b.getI32IntegerAttr(64));
        Value low = b.create<arith::MulIOp>(loc, load.getIndex(), integer(b, loc, 2));
        Value high = b.create<arith::AddIOp>(loc, low, integer(b, loc, 1));
        return {b.create<LoadScalarOp>(loc, b.getI32Type(), ptr, low),
                b.create<LoadScalarOp>(loc, b.getI32Type(), ptr, high)};
      }
      if (v.getType().isIndex())
        v = b.create<arith::IndexCastOp>(loc, b.getI64Type(), v);
      Value high = b.create<arith::ShRUIOp>(loc, v, integer(b, loc, 32));
      return {b.create<arith::TruncIOp>(loc, b.getI32Type(), v),
              b.create<arith::TruncIOp>(loc, b.getI32Type(), high)};
    };
    auto [l0, l1] = words(op.getLhs());
    auto [r0, r1] = words(op.getRhs());
    Value lo = b.create<arith::CmpIOp>(loc, op.getPredicate(), l0, r0);
    Value hi = b.create<arith::CmpIOp>(loc, op.getPredicate(), l1, r1);
    if (op.getPredicate() == arith::CmpIPredicate::eq)
      b.replaceOpWithNewOp<arith::AndIOp>(op, lo, hi);
    else
      b.replaceOpWithNewOp<arith::OrIOp>(op, lo, hi);
    return success();
  }
};

template <typename... Patterns>
void contribute(Unit &unit, DialectGate &gate, const char *name,
                std::vector<std::string> roots) {
  gate.illegalOps.insert(roots.begin(), roots.end());
  compilerinfra::PatternContribution ownerAccessPattern;
  ownerAccessPattern.name = name;
  ownerAccessPattern.at = "bangc@callable";
  ownerAccessPattern.kind = PatternKind::Conversion;
  ownerAccessPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &) {
        patterns.add<Patterns...>(*converter, patterns.getContext());
      };
  ownerAccessPattern.dependentDialects =
      [](DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, dsa::SupplyDialect, arith::ArithDialect>();
      };
  unit.patterns.push_back({std::move(ownerAccessPattern), COMPILERINFRA_SOURCE});
}
} // namespace

void scalarOwnerPatterns(Unit &unit, DialectGate &gate) {
  contribute<ScalarAccess<memref::LoadOp>, ScalarAccess<memref::StoreOp>, ScalarDim>(
      unit, gate, "owner-scalar-access", {"memref.load", "memref.store", "memref.dim"});
  contribute<OwnerAtomic>(unit, gate, "owner-atomic",
                          {OrderedOwnerAtomic::getOperationName().str()});
  contribute<ScalarMath<math::SqrtOp>, ScalarMath<math::ExpOp>,
             ScalarMath<math::Exp2Op>, ScalarMath<math::LogOp>,
             ScalarMath<math::AbsFOp>, ScalarMath<math::FloorOp>,
             ScalarMath<arith::MinimumFOp>>(
      unit, gate, "owner-scalar-math",
      {"math.sqrt", "math.exp", "math.exp2", "math.log", "math.absf", "math.floor",
       "arith.minimumf"});
  for (StringRef name : {math::SqrtOp::getOperationName(),
                         math::AbsFOp::getOperationName(),
                         math::FloorOp::getOperationName()})
    gate.dynamicOps[name.str()] = [](Operation *site, const TargetProfile &) {
      return isa<dsa::LocalMapOp>(site->getParentOp());
    };
  auto cmp = arith::CmpIOp::getOperationName().str();
  gate.dynamicOps.emplace(cmp, [](Operation *op, const TargetProfile &) {
    return !requiresWordCompare(cast<arith::CmpIOp>(op));
  });
  compilerinfra::PatternContribution ownerCompareExternalWordsPattern;
  ownerCompareExternalWordsPattern.name = "owner-compare-external-words";
  ownerCompareExternalWordsPattern.at = "bangc@callable";
  ownerCompareExternalWordsPattern.kind = PatternKind::Conversion;
  ownerCompareExternalWordsPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &) {
        patterns.add<CompareExternalWords>(*converter, patterns.getContext());
      };
  ownerCompareExternalWordsPattern.dependentDialects =
      [](DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect>();
      };
  unit.patterns.push_back(
      {std::move(ownerCompareExternalWordsPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
