#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
namespace {
using namespace mlir;
using namespace intentdsl;

// A generator represents a tensor value during dialect conversion. At each
// consumer we pull its point calculation into the member loop, keeping scalar
// dependencies as SSA operands. The generators themselves have no consumers
// after conversion.
Value point(OpBuilder &b, Location loc, Value value, Value member,
            DenseMap<Value, Value> &points) {
  if (!isa<RankedTensorType>(value.getType()))
    return value;
  if (auto known = points.lookup(value))
    return known;
  auto generate = value.getDefiningOp<tensor::GenerateOp>();
  if (!generate)
    return b.create<tensor::ExtractOp>(loc, value, member);
  IRMapping mapping;
  Block &body = generate.getBody().front();
  mapping.map(body.getArgument(0), member);
  for (Operation &op : body.without_terminator()) {
    if (auto extract = dyn_cast<tensor::ExtractOp>(op);
        extract && extract.getIndices().size() == 1 &&
        extract.getIndices().front() == body.getArgument(0)) {
      mapping.map(extract.getResult(),
                  point(b, loc, extract.getTensor(), member, points));
    } else {
      b.clone(op, mapping);
    }
  }
  Value result = mapping.lookupOrDefault(body.back().getOperand(0));
  points.try_emplace(value, result);
  return result;
}

Value length(OpBuilder &b, Location loc, Value value) {
  auto type = cast<RankedTensorType>(value.getType());
  if (!type.isDynamicDim(0))
    return b.create<arith::ConstantIndexOp>(loc, type.getDimSize(0));
  if (auto generate = value.getDefiningOp<tensor::GenerateOp>())
    return generate.getDynamicExtents().front();
  return b.create<tensor::DimOp>(loc, value, 0);
}

Value generate(OpBuilder &b, Location loc, RankedTensorType type, Value extent,
               function_ref<Value(OpBuilder &, Value)> item) {
  return b.create<tensor::GenerateOp>(
      loc, type, type.isDynamicDim(0) ? ValueRange(extent) : ValueRange(),
      [&](OpBuilder &body, Location loc, ValueRange indices) {
        body.create<tensor::YieldOp>(loc, item(body, indices.front()));
      });
}

Value memberLength(OpBuilder &b, Location loc, Value view) {
  auto type = cast<MemRefType>(view.getType());
  unsigned axis = type.getRank() - 1;
  if (!type.isDynamicDim(axis))
    return b.create<arith::ConstantIndexOp>(loc, type.getDimSize(axis));
  return b.create<memref::DimOp>(loc, view, axis);
}

struct FormOwners : OpConversionPattern<iblock::parallel> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(iblock::parallel row, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    Value domain = adaptor.getDomain();
    auto view = cast<MemRefType>(domain.getType());
    if (view.getRank() < 2 || !llvm::hasSingleElement(row.getBody()) ||
        row.getBody().front().getNumArguments() != 1)
      return rw.notifyMatchFailure(row, "expected a rectangular row domain");
    SmallVector<Value> views(view.getRank() - 1, domain);
    SmallVector<int64_t> axes;
    for (int64_t i = 0; i < view.getRank() - 1; ++i)
      axes.push_back(i);
    auto space = rw.create<iblock::OrderedOwnerSpace>(
        row.getLoc(), views, rw.getDenseI64ArrayAttr(axes));
    space->setAttr("block.row_projection", rw.getUnitAttr());
    Block *body = rw.createBlock(&space.getBody());
    for (int64_t axis : axes)
      body->addArgument(rw.getIndexType(), row.getLoc());
    auto end = rw.create<iblock::end>(row.getLoc());
    auto &old = row.getBody().front();
    rw.eraseOp(old.getTerminator());
    rw.inlineBlockBefore(&old, end, body->getArgument(0));
    rw.eraseOp(row);
    return success();
  }
};

FailureOr<SmallVector<Value>> coordinates(Operation *op, Value view,
                                          Value member = {}) {
  auto space = op->getParentOfType<iblock::OrderedOwnerSpace>();
  auto type = cast<MemRefType>(view.getType());
  if (!space || type.getRank() == 0)
    return failure();
  auto owners = space.getBody().front().getArguments();
  int64_t rank = type.getRank() - bool(member);
  if (rank != 0 && rank != int64_t(owners.size()))
    return failure();
  SmallVector<Value> indices;
  if (rank)
    llvm::append_range(indices, owners);
  if (member)
    indices.push_back(member);
  return indices;
}

struct Read : OpConversionPattern<iblock::read> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::read op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto type = dyn_cast<RankedTensorType>(op.getResult().getType());
    Value view = adaptor.getView();
    if (!type || type.getRank() != 1)
      return failure();
    Value extent = memberLength(rw, op.getLoc(), view);
    auto indices = coordinates(op, view, extent);
    if (failed(indices))
      return rw.notifyMatchFailure(op, "member read projection disagrees with its view");
    auto result = generate(rw, op.getLoc(), type, extent,
                           [&](OpBuilder &b, Value member) -> Value {
      indices->back() = member;
      return b.create<memref::LoadOp>(op.getLoc(), view, *indices);
    });
    rw.replaceOp(op, result);
    return success();
  }
};

struct Write : OpConversionPattern<iblock::write> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::write op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    Location loc = op.getLoc();
    Value view = adaptor.getView();
    Value extent = memberLength(rw, loc, view);
    auto indices = coordinates(op, view, extent);
    if (failed(indices))
      return rw.notifyMatchFailure(op, "member write projection disagrees with its view");
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value one = rw.create<arith::ConstantIndexOp>(loc, 1);
    rw.create<scf::ForOp>(loc, zero, extent, one, ValueRange{},
                         [&](OpBuilder &b, Location loc, Value member, ValueRange) {
      DenseMap<Value, Value> points;
      indices->back() = member;
      b.create<memref::StoreOp>(loc, point(b, loc, adaptor.getValue(), member, points),
                               view, *indices);
      b.create<scf::YieldOp>(loc);
    });
    rw.eraseOp(op);
    return success();
  }
};

struct ReadOwner : OpConversionPattern<iblock::OwnerReadOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::OwnerReadOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto indices = coordinates(op, adaptor.getSource());
    if (failed(indices))
      return failure();
    rw.replaceOpWithNewOp<memref::LoadOp>(op, adaptor.getSource(), *indices);
    return success();
  }
};

struct WriteOwner : OpConversionPattern<iblock::OwnerWriteOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::OwnerWriteOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto indices = coordinates(op, adaptor.getDestination());
    if (failed(indices))
      return failure();
    rw.replaceOpWithNewOp<memref::StoreOp>(op, adaptor.getScalar(),
                                          adaptor.getDestination(), *indices);
    return success();
  }
};

template <typename Op, typename Emit>
struct Pointwise : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;
  using OpAdaptor = typename Op::Adaptor;

  LogicalResult matchAndRewrite(Op op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    Location loc = op.getLoc();
    Type result = op->getResult(0).getType();
    auto scalar = [&](OpBuilder &b, Value member) -> Value {
      SmallVector<Value> values;
      for (Value v : adaptor.getOperands()) {
        if (isa<RankedTensorType>(v.getType()))
          v = b.create<tensor::ExtractOp>(loc, v, member);
        values.push_back(v);
      }
      return Emit{}(b, op, getElementTypeOrSelf(result), values);
    };
    if (auto type = dyn_cast<RankedTensorType>(result)) {
      auto operands = adaptor.getOperands();
      auto input = llvm::find_if(operands, [](Value v) {
        return isa<RankedTensorType>(v.getType());
      });
      if (input == operands.end() || type.getRank() != 1)
        return failure();
      rw.replaceOp(op, generate(rw, loc, type, length(rw, loc, *input), scalar));
    } else {
      rw.replaceOp(op, scalar(rw, {}));
    }
    return success();
  }
};

arith::FastMathFlags flags(Operation *op) {
  auto attr = op->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
  return attr ? attr.getValue() : arith::FastMathFlags::none;
}

template <typename Floating, typename Integer>
struct Binary {
  Value operator()(OpBuilder &b, Operation *op, Type type, ValueRange v) const {
    if (isa<FloatType>(type))
      return b.create<Floating>(op->getLoc(), v[0], v[1], flags(op));
    return b.create<Integer>(op->getLoc(), v[0], v[1]);
  }
};

template <typename Target>
struct Unary {
  Value operator()(OpBuilder &b, Operation *op, Type, ValueRange v) const {
    return b.create<Target>(op->getLoc(), v[0], flags(op));
  }
};

struct Cast {
  Value operator()(OpBuilder &b, Operation *op, Type to, ValueRange v) const {
    Value value = v.front();
    Type from = value.getType();
    Location loc = op->getLoc();
    if (from == to)
      return value;
    if (from.isIndex() || to.isIndex())
      return b.create<arith::IndexCastOp>(loc, to, value);
    if (isa<FloatType>(from) && isa<FloatType>(to)) {
      if (from.getIntOrFloatBitWidth() < to.getIntOrFloatBitWidth())
        return b.create<arith::ExtFOp>(loc, to, value);
      return b.create<arith::TruncFOp>(loc, to, value);
    }
    if (isa<FloatType>(to)) {
      if (from.isInteger(1))
        return b.create<arith::UIToFPOp>(loc, to, value);
      return b.create<arith::SIToFPOp>(loc, to, value);
    }
    if (isa<FloatType>(from))
      return b.create<arith::FPToSIOp>(loc, to, value);
    if (from.getIntOrFloatBitWidth() > to.getIntOrFloatBitWidth())
      return b.create<arith::TruncIOp>(loc, to, value);
    if (from.isInteger(1))
      return b.create<arith::ExtUIOp>(loc, to, value);
    return b.create<arith::ExtSIOp>(loc, to, value);
  }
};

template <typename Op, typename Combine>
struct Fold : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;
  using OpAdaptor = typename Op::Adaptor;

  LogicalResult matchAndRewrite(Op op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    Location loc = op.getLoc();
    Value input = adaptor.getInput();
    Type type = op.getResult().getType();
    auto fm = flags(op);
    TypedAttr identity;
    if constexpr (std::is_same_v<Op, iblock::max_num>)
      identity = rw.getFloatAttr(type, -INFINITY);
    else
      identity = rw.getZeroAttr(type);
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value one = rw.create<arith::ConstantIndexOp>(loc, 1);
    Value seed = rw.create<arith::ConstantOp>(loc, identity);
    auto loop = rw.create<scf::ForOp>(
        loc, zero, length(rw, loc, input), one, seed,
        [&](OpBuilder &b, Location loc, Value member, ValueRange args) {
          DenseMap<Value, Value> points;
          Value term = point(b, loc, input, member, points);
          Value update = Combine{}(b, op, type, ValueRange{args.front(), term});
          b.create<scf::YieldOp>(loc, update);
        });
    if (!isa<FloatType>(type) || bitEnumContainsAll(fm, arith::FastMathFlags::reassoc) ||
        std::is_same_v<Op, iblock::max_num>)
      loop->setAttr("kir.reassociate", rw.getUnitAttr());
    rw.replaceOp(op, loop.getResults());
    return success();
  }
};

using Add = Binary<arith::AddFOp, arith::AddIOp>;
using MaxNum = Binary<arith::MaxNumFOp, arith::MaxSIOp>;

struct CleanRowProjection
    : PassWrapper<CleanRowProjection, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CleanRowProjection)
  void runOnOperation() override {
    auto fn = getOperation();
    if (fn.empty() || fn.front().empty())
      return;
    auto &space = fn.front().front();
    if (!space.hasAttr("block.row_projection"))
      return;
    auto &body = space.getRegion(0).front();
    for (auto &op : llvm::make_early_inc_range(llvm::reverse(body))) {
      if (isa<tensor::GenerateOp>(op) && op.use_empty())
        op.erase();
    }
    IRRewriter rewriter(fn.getContext());
    DominanceInfo dominance(fn);
    eliminateCommonSubExpressions(rewriter, dominance, &space);
  }
};

template <typename... Patterns>
void registerConversion(compilerinfra::Unit &unit,
                        std::vector<std::string> operations) {
  std::map<std::string, compilerinfra::OpLegality> legality;
  for (const auto &op : operations)
    legality.emplace(op, [](Operation *, const compilerinfra::TargetProfile &p) {
      return p.name != "triton" && p.name != "cutile";
    });
  unit.patterns.push_back(
      {{"rows-to-owners", "block@panels", compilerinfra::PatternKind::Conversion,
        std::move(operations),
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const compilerinfra::TargetProfile &) {
          patterns.add<Patterns...>(*converter, patterns.getContext());
        }, false, std::move(legality), [](DialectRegistry &r) {
          r.insert<arith::ArithDialect, math::MathDialect, memref::MemRefDialect,
                   scf::SCFDialect, tensor::TensorDialect>();
        }}, COMPILERINFRA_SOURCE});
}
} // namespace

void cleanRowProjection(OpPassManager &pm) {
  pm.addNestedPass<func::FuncOp>(std::make_unique<CleanRowProjection>());
}

void registerRowToOwner(compilerinfra::Unit &unit) {
  registerConversion<
      FormOwners, Read, Write, ReadOwner, WriteOwner,
      Pointwise<iblock::cast, Cast>, Pointwise<iblock::add, Add>,
      Pointwise<iblock::sub, Binary<arith::SubFOp, arith::SubIOp>>,
      Pointwise<iblock::mul, Binary<arith::MulFOp, arith::MulIOp>>,
      Pointwise<iblock::div, Binary<arith::DivFOp, arith::DivSIOp>>,
      Pointwise<iblock::exp, Unary<math::ExpOp>>,
      Pointwise<iblock::sqrt, Unary<math::SqrtOp>>,
      Pointwise<iblock::rsqrt, Unary<math::RsqrtOp>>,
      Fold<iblock::sum, Add>, Fold<iblock::max_num, MaxNum>>(
      unit, {"block.parallel", "block.read", "block.write", "block.read_owner",
             "block.write_owner", "block.cast", "block.add", "block.sub",
             "block.mul", "block.div", "block.exp", "block.sqrt", "block.rsqrt",
             "block.sum", "block.max_num"});
}
} // namespace CI_UNIT_NAMESPACE
