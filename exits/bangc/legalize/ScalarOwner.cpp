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
    if (!op.getType().isF32())
      return b.notifyMatchFailure(op, "expected scalar FP32 math");
    StringRef intrinsic = Math::getOperationName().split('.').second;
    if constexpr (std::is_same_v<Math, math::AbsFOp>)
      intrinsic = "fabs";
    b.replaceOpWithNewOp<ScalarMathOp>(op, op.getType(), args.getOperands(),
                                      b.getStringAttr(intrinsic));
    return success();
  }
};

template <typename... Patterns>
void contribute(Unit &unit, DialectGate &gate, const char *name,
                std::vector<std::string> roots) {
  gate.illegalOps.insert(roots.begin(), roots.end());
  unit.patterns.push_back(
      {{name, "bangc@callable", PatternKind::Conversion, std::move(roots),
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const TargetProfile &) {
          patterns.add<Patterns...>(*converter, patterns.getContext());
        }, true, {}, [](DialectRegistry &registry) {
          registry.insert<BangcSrcDialect, dsa::SupplyDialect, arith::ArithDialect>();
        }},
       COMPILERINFRA_SOURCE});
}
} // namespace

void scalarOwnerPatterns(Unit &unit, DialectGate &gate) {
  contribute<ScalarAccess<memref::LoadOp>, ScalarAccess<memref::StoreOp>, ScalarDim>(
      unit, gate, "owner-scalar-access", {"memref.load", "memref.store", "memref.dim"});
  contribute<OwnerAtomic>(unit, gate, "owner-atomic",
                          {OrderedOwnerAtomic::getOperationName().str()});
  contribute<ScalarMath<math::SqrtOp>, ScalarMath<math::ExpOp>,
             ScalarMath<math::Exp2Op>, ScalarMath<math::LogOp>,
             ScalarMath<math::AbsFOp>, ScalarMath<math::FloorOp>>(
      unit, gate, "owner-scalar-math",
      {"math.sqrt", "math.exp", "math.exp2", "math.log", "math.absf", "math.floor"});
}
} // namespace CI_UNIT_NAMESPACE
