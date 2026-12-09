#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/algorithm/kir/ir/RowSemantics.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/RegionUtils.h"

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
  // A shape-only cast does not change the member index. Peel it before
  // extracting a value from a statically shaped carry.
  while (auto cast = value.getDefiningOp<tensor::CastOp>())
    value = cast.getSource();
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

Value memberLength(OpBuilder &b, Operation *site) {
  auto space = site->getParentOfType<iblock::OrderedOwnerSpace>();
  auto extent = space->getAttrOfType<IntegerAttr>("block.row_projection");
  return b.create<arith::ConstantIndexOp>(site->getLoc(), extent.getInt());
}

struct FormOwners : OpConversionPattern<iblock::parallel> {
  FormOwners(TypeConverter &converter, MLIRContext *ctx, const RowCapacity &caps)
      : OpConversionPattern(converter, ctx), caps(caps) {}

  LogicalResult matchAndRewrite(iblock::parallel row, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    Value domain = adaptor.getDomain();
    auto view = cast<MemRefType>(domain.getType());
    if (view.getRank() == 0 || !llvm::hasSingleElement(row.getBody()) ||
        row.getBody().front().getNumArguments() != 1)
      return rw.notifyMatchFailure(row, "expected a rectangular row domain");
    if (failed(verifyLogicalRows(row->getParentOfType<ModuleOp>(), "block", true)))
      return failure();
    auto extent = caps.width(row);
    if (!extent)
      return rw.notifyMatchFailure(row, llvm::toString(extent.takeError()));
    SmallVector<int64_t> axes;
    auto fn = row->getParentOfType<func::FuncOp>();
    if (auto axis = fn->getAttrOfType<IntegerAttr>("kir.owner_axis")) {
      if (view.getRank() != 2 || axis.getInt() < 0 || axis.getInt() >= 2)
        return rw.notifyMatchFailure(row, "expected two axes for a projected row");
      axes.push_back(axis.getInt());
    } else if (view.getRank() == 1 &&
               !row.getBody().front().getOps<iblock::Dialect_Ranges>().empty()) {
      axes.push_back(0);
    } else {
      for (int64_t i = 0; i < view.getRank() - 1; ++i)
        axes.push_back(i);
    }
    SmallVector<Value> views(axes.size(), domain);
    auto space = rw.create<iblock::OrderedOwnerSpace>(
        row.getLoc(), views, rw.getDenseI64ArrayAttr(axes));
    space->setAttr("block.row_projection", rw.getI64IntegerAttr(*extent));
    Block *body = rw.createBlock(&space.getBody());
    for (int64_t axis : axes)
      body->addArgument(rw.getIndexType(), row.getLoc());
    auto end = rw.create<iblock::end>(row.getLoc());
    auto &old = row.getBody().front();
    rw.setInsertionPoint(end);
    Value outer = body->getNumArguments()
                      ? Value(body->getArgument(0))
                      : Value(rw.create<arith::ConstantIndexOp>(row.getLoc(), 0));
    rw.eraseOp(old.getTerminator());
    rw.inlineBlockBefore(&old, end, outer);
    rw.eraseOp(row);
    return success();
  }
  const RowCapacity &caps;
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
  if (auto axes = op->getAttrOfType<DenseI64ArrayAttr>("axes")) {
    if (indices.size() != 2 || axes.size() != 2 ||
        (axes.asArrayRef() != ArrayRef<int64_t>{0, 1} &&
         axes.asArrayRef() != ArrayRef<int64_t>{1, 0}))
      return failure();
    if (axes[0] == 1)
      std::swap(indices.front(), indices.back());
  } else if (indices.size() == 2 && space.getAxes() == ArrayRef<int64_t>{1}) {
    std::swap(indices.front(), indices.back());
  }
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
    Value extent = memberLength(rw, op);
    auto indices = coordinates(op, view, extent);
    if (failed(indices))
      return rw.notifyMatchFailure(op, "member read projection disagrees with its view");
    auto memberAxis = llvm::find(*indices, extent) - indices->begin();
    auto result = generate(rw, op.getLoc(), type, extent,
                           [&](OpBuilder &b, Value member) -> Value {
      (*indices)[memberAxis] = member;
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
    Value extent = memberLength(rw, op);
    auto indices = coordinates(op, view, extent);
    if (failed(indices))
      return rw.notifyMatchFailure(op, "member write projection disagrees with its view");
    auto memberAxis = llvm::find(*indices, extent) - indices->begin();
    Value input = adaptor.getValue();
    if (auto cast = input.getDefiningOp<tensor::CastOp>())
      input = cast.getSource();
    if (kir::memberAxis(input) && getConstantIntValue(extent) ==
                                     cast<RankedTensorType>(input.getType()).getDimSize(0)) {
      indices->erase(indices->begin() + memberAxis);
      rw.replaceOpWithNewOp<iblock::OrderedSliceWrite>(op, input, view, *indices,
                                                      memberAxis);
      return success();
    }
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value one = rw.create<arith::ConstantIndexOp>(loc, 1);
    rw.create<scf::ForOp>(loc, zero, extent, one, ValueRange{},
                         [&](OpBuilder &b, Location loc, Value member, ValueRange) {
      DenseMap<Value, Value> points;
      (*indices)[memberAxis] = member;
      b.create<memref::StoreOp>(loc, point(b, loc, input, member, points),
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
    if (to.isInteger(1)) {
      Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(from));
      if (isa<FloatType>(from))
        return b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNE, value,
                                      zero);
      return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, value, zero);
    }
    if (from.isIndex() || to.isIndex())
      return b.create<arith::IndexCastOp>(loc, to, value);
    if (isa<FloatType>(from) && isa<FloatType>(to)) {
      if (from.getIntOrFloatBitWidth() < to.getIntOrFloatBitWidth())
        return b.create<arith::ExtFOp>(loc, to, value);
      if (from.getIntOrFloatBitWidth() == to.getIntOrFloatBitWidth())
        value = b.create<arith::ExtFOp>(loc, b.getF32Type(), value);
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
    if constexpr (std::is_same_v<Op, iblock::max_num>) {
      if (auto floating = dyn_cast<FloatType>(type))
        identity = rw.getFloatAttr(floating, -INFINITY);
      else
        identity = rw.getIntegerAttr(
            type, APInt::getSignedMinValue(type.getIntOrFloatBitWidth()));
    } else {
      identity = rw.getZeroAttr(type);
    }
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

struct Constant : OpConversionPattern<iblock::constant> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::constant op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto value = dyn_cast<TypedAttr>(adaptor.getValue());
    if (!value || value.getType() != op.getResult().getType())
      return failure();
    rw.replaceOpWithNewOp<arith::ConstantOp>(op, value);
    return success();
  }
};

struct BitAnd {
  Value operator()(OpBuilder &b, Operation *op, Type, ValueRange v) const {
    return b.create<arith::AndIOp>(op->getLoc(), v[0], v[1]);
  }
};

template <typename Target>
struct IntegerBinary {
  Value operator()(OpBuilder &b, Operation *op, Type, ValueRange v) const {
    return b.create<Target>(op->getLoc(), v[0], v[1]);
  }
};

struct Select {
  Value operator()(OpBuilder &b, Operation *op, Type, ValueRange v) const {
    return b.create<arith::SelectOp>(op->getLoc(), v[0], v[1], v[2]);
  }
};

template <arith::CmpFPredicate FloatPredicate,
          arith::CmpIPredicate IntegerPredicate>
struct Compare {
  Value operator()(OpBuilder &b, Operation *op, Type, ValueRange v) const {
    if (isa<FloatType>(v[0].getType()))
      return b.create<arith::CmpFOp>(op->getLoc(), FloatPredicate, v[0], v[1],
                                    flags(op));
    return b.create<arith::CmpIOp>(op->getLoc(), IntegerPredicate, v[0], v[1]);
  }
};

struct CountKeys : OpConversionPattern<iblock::Dialect_CountKeys> {
  CountKeys(TypeConverter &converter, MLIRContext *ctx, const CallFacts &facts,
            const intentdsl::block::OwnerMachine &owner)
      : OpConversionPattern(converter, ctx), facts(facts), owner(owner) {}

  LogicalResult matchAndRewrite(iblock::Dialect_CountKeys op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto space = op->getParentOfType<iblock::OrderedOwnerSpace>();
    Value view = space.getViews().front();
    auto bins = space->getAttrOfType<IntegerAttr>("block.row_projection").getInt();
    auto shape = facts.shapeOf(adaptor.getSource());
    if (!shape || shape->size() != 1 || bins < 1 || bins > INT32_MAX)
      return rw.notifyMatchFailure(op, "expected a bounded histogram view");
    auto extent = shape->front().getAsInteger();
    if (!extent || *extent < 0)
      return rw.notifyMatchFailure(op, "missing histogram input extent");
    Location loc = op.getLoc();
    if (owner.residentRegisters <= 0) {
      Value dimension = rw.create<arith::ConstantIndexOp>(loc, bins);
      Value stride = rw.create<arith::ConstantIndexOp>(loc, op.getSpan());
      Value start = rw.create<arith::MulIOp>(loc, adaptor.getOwner(), stride);
      Value limit = rw.create<arith::ConstantIndexOp>(loc, *extent);
      Value end = rw.create<arith::MinSIOp>(
          loc, rw.create<arith::AddIOp>(loc, start, stride), limit);
      Value step = rw.create<arith::ConstantIndexOp>(loc, 1);
      Value zero = rw.create<arith::ConstantIntOp>(loc, 0, 32);
      Value one = rw.create<arith::ConstantIntOp>(loc, 1, 32);
      auto histogram = generate(
          rw, loc, cast<RankedTensorType>(op.getCounts().getType()), dimension,
          [&](OpBuilder &b, Value bin) -> Value {
            auto count = b.create<scf::ForOp>(
                loc, start, end, step, zero,
                [&](OpBuilder &body, Location loc, Value pos, ValueRange iter) {
                  Value key = body.create<memref::LoadOp>(
                      loc, adaptor.getSource(), pos);
                  if (isa<FloatType>(key.getType()))
                    key = body.create<arith::FPToSIOp>(loc, body.getI32Type(), key);
                  if (!key.getType().isIndex())
                    key = body.create<arith::IndexCastOp>(
                        loc, body.getIndexType(), key);
                  Value eq = body.create<arith::CmpIOp>(
                      loc, arith::CmpIPredicate::eq, key, bin);
                  Value delta = body.create<arith::SelectOp>(loc, eq, one, zero);
                  body.create<scf::YieldOp>(
                      loc, body.create<arith::AddIOp>(loc, iter.front(), delta)
                               .getResult());
                });
            return count.getResult(0);
          });
      rw.replaceOp(op, histogram);
      return success();
    }
    auto counts = RankedTensorType::get({bins}, rw.getI32Type());
    auto indices = counts.clone(rw.getIndexType());
    Value zero = rw.create<arith::ConstantIntOp>(loc, 0, 32);
    Value seed = rw.create<iblock::OrderedLaneSplat>(loc, counts, zero, view, 1);
    if (*extent == 0) {
      rw.replaceOpWithNewOp<tensor::CastOp>(op, op.getCounts().getType(), seed);
      return success();
    }
    Value lo = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value span = rw.create<arith::ConstantIndexOp>(loc, op.getSpan());
    Value step = rw.create<arith::ConstantIndexOp>(loc, 1);
    Value limit = rw.create<arith::ConstantIndexOp>(loc, *extent);
    Value last = rw.create<arith::ConstantIndexOp>(loc, *extent - 1);
    Value start = rw.create<arith::MulIOp>(loc, adaptor.getOwner(), span);
    auto labels = llvm::to_vector(llvm::seq<int64_t>(0, bins));
    auto labelsAttr = DenseIntElementsAttr::get(indices, labels);
    Value increment = rw.create<arith::ConstantIntOp>(loc, 1, 32);
    auto loop = rw.create<scf::ForOp>(
        loc, lo, span, step, seed,
        [&](OpBuilder &b, Location loc, Value member, ValueRange args) {
          Value pos = b.create<arith::AddIOp>(loc, start, member);
          Value safe = b.create<arith::MinSIOp>(loc, pos, last);
          Value key = b.create<memref::LoadOp>(loc, adaptor.getSource(), safe);
          if (isa<FloatType>(key.getType()))
            key = b.create<arith::FPToSIOp>(loc, b.getI32Type(), key);
          if (!key.getType().isIndex())
            key = b.create<arith::IndexCastOp>(loc, b.getIndexType(), key);
          Value live = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                              pos, limit);
          Value delta = b.create<arith::SelectOp>(loc, live, increment, zero);
          auto splat = [&](Value value, RankedTensorType type) -> Value {
            return b.create<iblock::OrderedLaneSplat>(loc, type, value, view, 1);
          };
          Value bin = b.create<arith::ConstantOp>(loc, labelsAttr);
          Value same = b.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::eq, splat(key, indices), bin);
          Value term = b.create<arith::SelectOp>(
              loc, same, splat(delta, counts), splat(zero, counts));
          Value next = b.create<arith::AddIOp>(loc, args.front(), term);
          b.create<scf::YieldOp>(loc, next);
        });
    rw.replaceOpWithNewOp<tensor::CastOp>(op, op.getCounts().getType(),
                                         loop.getResult(0));
    return success();
  }
  const CallFacts &facts;
  const intentdsl::block::OwnerMachine &owner;
};

struct ColumnSum : OpConversionPattern<iblock::Dialect_ColumnSum> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(iblock::Dialect_ColumnSum op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto space = op->getParentOfType<iblock::OrderedOwnerSpace>();
    auto src = cast<MemRefType>(adaptor.getSource().getType());
    if (!space || src.getRank() != 2 || !space.getAxes().empty())
      return rw.notifyMatchFailure(op, "expected one owner for the column sum");
    Location loc = op.getLoc();
    auto width = space->getAttrOfType<IntegerAttr>("block.row_projection").getInt();
    auto type = RankedTensorType::get({width}, rw.getI32Type());
    Value zero = rw.create<arith::ConstantIntOp>(loc, 0, 32);
    // The source's column axis determines the carry shape, including when
    // the result is cast before it reaches a store.
    Value seed = rw.create<iblock::OrderedLaneSplat>(
        loc, type, zero, adaptor.getSource(), 1);
    Value lo = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value hi = rw.createOrFold<memref::DimOp>(loc, adaptor.getSource(), 0);
    Value step = rw.create<arith::ConstantIndexOp>(loc, 1);
    auto loop = rw.create<scf::ForOp>(
        loc, lo, hi, step, seed,
        [&](OpBuilder &b, Location loc, Value row, ValueRange args) {
          Value values = b.create<iblock::OrderedSliceRead>(
              loc, type, adaptor.getSource(), ValueRange{row}, 1);
          Value sum = b.create<arith::AddIOp>(loc, args.front(), values);
          b.create<scf::YieldOp>(loc, sum);
        });
    rw.replaceOpWithNewOp<tensor::CastOp>(op, op.getCounts().getType(),
                                         loop.getResult(0));
    return success();
  }
};

struct Scan : OpConversionPattern<iblock::Dialect_ScanSum> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult scatter(iblock::Dialect_ScanSum op, Value input,
                        iblock::Dialect_PrefixScatter scatter,
                        ConversionPatternRewriter &rw) const {
    auto positions = scatter.getValues().getDefiningOp<iblock::Dialect_ColumnsI32>();
    if (!positions)
      return rw.notifyMatchFailure(op, "expected stable member ordinals");
    Location loc = op.getLoc();
    Value end = length(rw, loc, input);
    Value view = scatter.getOutput();
    auto indices = coordinates(op, view, end);
    auto counts = coordinates(op, scatter.getCounts());
    if (failed(indices) || failed(counts))
      return failure();
    auto axis = llvm::find(*indices, end) - indices->begin();
    rw.setInsertionPoint(scatter);
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value one = rw.create<arith::ConstantIndexOp>(loc, 1);
    Value seed = rw.create<arith::ConstantIntOp>(loc, 0, 32);
    Value fill = rw.create<arith::ConstantIntOp>(loc, scatter.getFill(), 32);
    auto total = rw.create<scf::ForOp>(
        loc, zero, end, one, seed,
        [&](OpBuilder &b, Location loc, Value member, ValueRange carry) {
          DenseMap<Value, Value> points;
          Value delta = point(b, loc, input, member, points);
          Value sum = b.create<arith::AddIOp>(loc, carry.front(), delta);
          b.create<scf::YieldOp>(loc, sum);
        });
    Value last = rw.create<arith::IndexCastOp>(loc, rw.getIndexType(),
                                                total.getResult(0));
    rw.create<scf::ForOp>(
        loc, zero, end, one, seed,
        [&](OpBuilder &b, Location loc, Value member, ValueRange carry) {
          DenseMap<Value, Value> points;
          Value delta = point(b, loc, input, member, points);
          Value prefix = b.create<arith::AddIOp>(loc, carry.front(), delta);
          Value present = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                                  delta, seed);
          Value count = b.create<arith::IndexCastOp>(loc, b.getIndexType(), prefix);
          Value valid = b.create<arith::SubIOp>(loc, count, one);
          Value missing = b.create<arith::SubIOp>(loc, member, count);
          Value tail = b.create<arith::AddIOp>(loc, last, missing);
          (*indices)[axis] = b.create<arith::SelectOp>(loc, present, valid, tail);
          Value position = b.create<arith::IndexCastOp>(loc, b.getI32Type(), member);
          Value value = b.create<arith::SelectOp>(loc, present, position, fill);
          b.create<memref::StoreOp>(loc, value, view, *indices);
          b.create<scf::YieldOp>(loc, prefix);
        });
    rw.create<memref::StoreOp>(loc, total.getResult(0), scatter.getCounts(),
                               *counts);
    rw.eraseOp(scatter);
    rw.eraseOp(op);
    return success();
  }

  LogicalResult matchAndRewrite(iblock::Dialect_ScanSum op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!op.getPrefix().hasOneUse())
      return rw.notifyMatchFailure(op, "scan needs one publication");
    auto *user = *op.getPrefix().getUsers().begin();
    if (auto put = dyn_cast<iblock::Dialect_PrefixScatter>(user))
      return scatter(op, adaptor.getInput(), put, rw);
    auto write = dyn_cast<iblock::write>(user);
    auto offsets = dyn_cast<iblock::Dialect_WriteOffsets>(user);
    if (!write && !offsets)
      return rw.notifyMatchFailure(op, "scan publication is not a row or offsets");
    Location loc = op.getLoc();
    Value input = adaptor.getInput();
    Value end = length(rw, loc, input);
    Value view = write ? write.getView() : offsets.getOffsets();
    auto indices = coordinates(op, view, end);
    if (failed(indices) || (offsets && indices->size() != 1))
      return rw.notifyMatchFailure(op, "invalid prefix publication coordinates");
    Type type = getElementTypeOrSelf(input.getType());
    Value seed = rw.create<arith::ConstantOp>(loc, rw.getZeroAttr(type));
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value step = rw.create<arith::ConstantIndexOp>(loc, 1);
    auto axis = llvm::find(*indices, end) - indices->begin();
    rw.setInsertionPoint(user);
    if (offsets)
      rw.create<memref::StoreOp>(loc, seed, view, ValueRange{zero});
    auto loop = rw.create<scf::ForOp>(
        loc, zero, end, step, seed,
        [&](OpBuilder &b, Location loc, Value member, ValueRange state) {
          DenseMap<Value, Value> points;
          Value delta = point(b, loc, input, member, points);
          Value sum = Add{}(b, op, type, {state.front(), delta});
          (*indices)[axis] = offsets
                                 ? Value(b.create<arith::AddIOp>(loc, member, step))
                                 : member;
          b.create<memref::StoreOp>(loc, sum, view, *indices);
          b.create<scf::YieldOp>(loc, sum);
        });
    if (offsets)
      rw.create<memref::StoreOp>(loc, loop.getResult(0), offsets.getTotal(),
                                 ValueRange{zero});
    rw.eraseOp(user);
    rw.eraseOp(op);
    return success();
  }
};

std::pair<Value, Value> segmentBounds(OpBuilder &b, Location loc,
                                      Value offsets, Value row) {
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value next = b.create<arith::AddIOp>(loc, row, one);
  auto load = [&](Value index) -> Value {
    Value offset = b.create<memref::LoadOp>(loc, offsets, index);
    if (offset.getType().isIndex())
      return offset;
    return b.create<arith::IndexCastOp>(loc, b.getIndexType(), offset);
  };
  return {load(row), load(next)};
}

struct SegmentFold : OpConversionPattern<iblock::Dialect_Ordered> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::Dialect_Ordered op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto space = op->getParentOfType<iblock::OrderedOwnerSpace>();
    if (!space || !llvm::hasSingleElement(op.getTerms()) ||
        op.getTerms().front().getNumArguments() != 2)
      return rw.notifyMatchFailure(op, "expected token and feature coordinates");
    Location loc = op.getLoc();
    auto type = cast<RankedTensorType>(op.getValue().getType());
    Value extent = memberLength(rw, op);
    bool scalarSegments = space.getAxes().empty();
    auto element = generate(rw, loc, type, extent,
                            [&](OpBuilder &b, Value feature) -> Value {
      Value row = scalarSegments ? feature : adaptor.getOwner();
      auto [begin, end] = segmentBounds(b, loc, adaptor.getOffsets(), row);
      Value one = b.create<arith::ConstantIndexOp>(loc, 1);
      Value seed = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0));
      auto loop = b.create<scf::ForOp>(loc, begin, end, one, seed);
      if (bitEnumContainsAll(flags(op), arith::FastMathFlags::reassoc))
        loop->setAttr("kir.reassociate", b.getUnitAttr());
      OpBuilder::InsertionGuard insertion(b);
      b.setInsertionPointToEnd(loop.getBody());
      auto term = b.create<scf::YieldOp>(loc, loop.getRegionIterArgs());
      rw.inlineBlockBefore(&op.getTerms().front(), term,
                           ValueRange{loop.getInductionVar(), feature});
      rw.eraseOp(term);
      return loop.getResult(0);
    });
    rw.replaceOp(op, element);
    return success();
  }
};

struct SegmentTerm : OpConversionPattern<iblock::Dialect_Term> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::Dialect_Term op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto loop = op->getParentOfType<scf::ForOp>();
    if (!loop || loop.getNumRegionIterArgs() != 1)
      return failure();
    Value updated = rw.create<arith::AddFOp>(op.getLoc(), loop.getRegionIterArgs()[0],
                                             adaptor.getValue());
    rw.replaceOpWithNewOp<scf::YieldOp>(op, updated);
    return success();
  }
};

struct SegmentLength : OpConversionPattern<iblock::Dialect_Length> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::Dialect_Length op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto space = op->getParentOfType<iblock::OrderedOwnerSpace>();
    Location loc = op.getLoc();
    Value extent = memberLength(rw, op);
    auto type = cast<RankedTensorType>(op.getValue().getType());
    Value result = generate(rw, loc, type, extent,
                            [&](OpBuilder &b, Value feature) -> Value {
      Value row = space.getAxes().empty() ? feature : adaptor.getOwner();
      auto [begin, end] = segmentBounds(b, loc, adaptor.getOffsets(), row);
      auto length = b.create<arith::SubIOp>(loc, end, begin);
      auto count = b.create<arith::IndexCastOp>(loc, b.getI64Type(), length);
      return b.create<arith::SIToFPOp>(loc, b.getF32Type(), count);
    });
    rw.replaceOp(op, result);
    return success();
  }
};

struct SegmentRead : OpConversionPattern<iblock::Dialect_MemberLoad> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::Dialect_MemberLoad op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<memref::LoadOp>(op, adaptor.getSource(),
                                        adaptor.getCoordinates());
    return success();
  }
};

struct Ordinal : OpConversionPattern<iblock::ordinal> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::ordinal op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto type = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!type)
      return failure();
    Type element = type.getElementType();
    bool unsignedCounter = element.isUnsignedInteger(64);
    if (!element.isIndex() && !element.isSignlessInteger() && !unsignedCounter)
      return failure();
    if (unsignedCounter)
      type = type.clone(rw.getI64Type());
    Location loc = op.getLoc();
    Value width = memberLength(rw, op);
    Value base = rw.create<arith::MulIOp>(loc, adaptor.getRow(), width);
    auto result = generate(rw, loc, type, width,
                           [&](OpBuilder &b, Value member) -> Value {
      Value index = b.create<arith::AddIOp>(loc, base, member);
      if (type.getElementType().isIndex())
        return index;
      return b.create<arith::IndexCastOp>(loc, type.getElementType(), index);
    });
    if (unsignedCounter)
      result = rw.create<UnrealizedConversionCastOp>(
                     loc, op->getResultTypes(), result)
                   .getResult(0);
    rw.replaceOp(op, result);
    return success();
  }
};

struct Uniform : OpConversionPattern<iblock::uniform> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::uniform op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto counter = adaptor.getCounter();
    auto bridge = counter.getDefiningOp<UnrealizedConversionCastOp>();
    if (!bridge || bridge.getInputs().size() != 1 ||
        !getElementTypeOrSelf(bridge.getInputs().front()).isInteger(64))
      return rw.notifyMatchFailure(op, "expected an integer Philox counter");
    counter = bridge.getInputs().front();
    Location loc = op.getLoc();
    auto type = cast<RankedTensorType>(op.getResult().getType());
    auto result = generate(rw, loc, type, length(rw, loc, counter),
                           [&](OpBuilder &b, Value member) -> Value {
      DenseMap<Value, Value> points;
      Value index = point(b, loc, counter, member, points);
      return b.create<iblock::PhiloxUniform>(loc, b.getF32Type(),
                                              adaptor.getSeed(), index);
    });
    rw.replaceOp(op, result);
    return success();
  }
};

struct MemberIndex : OpConversionPattern<iblock::Dialect_ColumnsI32> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::Dialect_ColumnsI32 op, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    Location loc = op.getLoc();
    auto type = cast<RankedTensorType>(op.getMembers().getType());
    auto result = generate(rw, loc, type, memberLength(rw, op),
                           [&](OpBuilder &b, Value member) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getI32Type(), member);
    });
    rw.replaceOp(op, result);
    return success();
  }
};

struct FillRanges : OpConversionPattern<iblock::Dialect_Ranges> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::Dialect_Ranges op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!op->hasAttrOfType<UnitAttr>("disjoint_in_bounds"))
      return rw.notifyMatchFailure(op, "intervals must be disjoint and in bounds");
    auto space = op->getParentOfType<iblock::OrderedOwnerSpace>();
    if (!space || space.getAxes() != ArrayRef<int64_t>{0})
      return failure();
    Location loc = op.getLoc();
    Value owner = adaptor.getOwner();
    Value step = rw.create<arith::ConstantIndexOp>(loc, 1);
    Value last = rw.create<arith::AddIOp>(loc, owner, step);
    Value limit = rw.createOrFold<memref::DimOp>(loc, adaptor.getOffsets(), 0);
    Value active = rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                            last, limit);
    rw.create<scf::IfOp>(loc, active, [&](OpBuilder &b, Location loc) {
      Value unit = b.create<arith::ConstantIndexOp>(loc, op.getUnit());
      auto endpoint = [&](Value position) -> Value {
        Value value = b.create<memref::LoadOp>(loc, adaptor.getOffsets(), position);
        Value index = b.create<arith::IndexCastOp>(loc, b.getIndexType(), value);
        return b.create<arith::FloorDivSIOp>(loc, index, unit);
      };
      Value low = endpoint(owner), high = endpoint(last);
      Value capacity = b.createOrFold<memref::DimOp>(loc, adaptor.getOut(), 0);
      high = b.create<arith::MinSIOp>(loc, high, capacity);
      Value label = b.create<arith::IndexCastOp>(loc, b.getI32Type(), owner);
      b.create<scf::ForOp>(
          loc, low, high, step, ValueRange{},
          [&](OpBuilder &b, Location loc, Value member, ValueRange) {
            auto store = b.create<memref::StoreOp>(loc, label, adaptor.getOut(),
                                                   member);
            store->setAttr("kir.disjoint_write", b.getUnitAttr());
            b.create<scf::YieldOp>(loc);
          });
      b.create<scf::YieldOp>(loc);
    });
    rw.eraseOp(op);
    return success();
  }
};

struct GatherRow : OpConversionPattern<iblock::Dialect_GatherRow> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::Dialect_GatherRow op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!op->hasAttr("in_bounds"))
      return failure();
    Location loc = op.getLoc();
    Value key = rw.create<memref::LoadOp>(loc, adaptor.getIndices(),
                                          adaptor.getOwner());
    Value index = rw.create<arith::IndexCastOp>(loc, rw.getIndexType(), key);
    auto type = cast<RankedTensorType>(op.getFragment().getType());
    auto result = generate(rw, loc, type, memberLength(rw, op),
                           [&](OpBuilder &b, Value member) -> Value {
      return b.create<memref::LoadOp>(loc, adaptor.getTable(),
                                      ValueRange{index, member});
    });
    rw.replaceOp(op, result);
    return success();
  }
};

struct Gather : OpConversionPattern<iblock::Dialect_Input> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::Dialect_Input op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!op->hasAttr("in_bounds"))
      return failure();
    Location loc = op.getLoc();
    auto type = cast<RankedTensorType>(op.getValues().getType());
    auto result = generate(rw, loc, type, length(rw, loc, adaptor.getKey()),
                            [&](OpBuilder &b, Value member) -> Value {
      Value key = b.create<tensor::ExtractOp>(loc, adaptor.getKey(), member);
      Value index = b.create<arith::IndexCastOp>(loc, b.getIndexType(), key);
      return b.create<memref::LoadOp>(loc, adaptor.getBase(), index);
    });
    rw.replaceOp(op, result);
    return success();
  }
};

struct ReserveTicket : OpConversionPattern<iblock::Dialect_Ticket> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::Dialect_Ticket op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    // An atomic must have one point consumer so inlining cannot repeat it.
    // Require its path through pure arithmetic to end at scatter_unique.
    Value use = op.getValues();
    while (use.hasOneUse()) {
      Operation *user = *use.getUsers().begin();
      if (isa<iblock::Dialect_Put>(user))
        break;
      if (user->getNumResults() != 1 || !isPure(user))
        return failure();
      use = user->getResult(0);
    }
    if (!use.hasOneUse() || !op->hasAttr("in_bounds"))
      return rw.notifyMatchFailure(op, "ticket needs a unique point consumer");
    Location loc = op.getLoc();
    auto type = cast<RankedTensorType>(op.getValues().getType());
    Value extent = length(rw, loc, adaptor.getKey());
    auto result = generate(rw, loc, type, extent,
                            [&](OpBuilder &b, Value member) -> Value {
      Value key = b.create<tensor::ExtractOp>(loc, adaptor.getKey(), member);
      Value index = b.create<arith::IndexCastOp>(loc, b.getIndexType(), key);
      return b.create<iblock::OrderedOwnerAtomic>(
          loc, b.getI32Type(), adaptor.getBase(),
          ValueRange{index, adaptor.getDelta()}, b.getStringAttr("add"),
          adaptor.getOrderingAttr());
    });
    rw.replaceOp(op, result);
    return success();
  }
};

struct ScatterUnique : OpConversionPattern<iblock::Dialect_Put> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(iblock::Dialect_Put op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!op->hasAttr("in_bounds"))
      return failure();
    Location loc = op.getLoc();
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value one = rw.create<arith::ConstantIndexOp>(loc, 1);
    Value end = length(rw, loc, adaptor.getKey());
    rw.create<scf::ForOp>(loc, zero, end, one, ValueRange{},
                         [&](OpBuilder &b, Location loc, Value member, ValueRange) {
      DenseMap<Value, Value> points;
      Value key = point(b, loc, adaptor.getKey(), member, points);
      Value value = point(b, loc, adaptor.getValue(), member, points);
      Value index = b.create<arith::IndexCastOp>(loc, b.getIndexType(), key);
      auto store = b.create<memref::StoreOp>(loc, value, adaptor.getBase(), index);
      store->setAttr("kir.disjoint_write", b.getUnitAttr());
      b.create<scf::YieldOp>(loc);
    });
    rw.eraseOp(op);
    return success();
  }
};

struct Welford : OpConversionPattern<iblock::Dialect_welfordOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(iblock::Dialect_welfordOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    Location loc = op.getLoc();
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value one = rw.create<arith::ConstantIndexOp>(loc, 1);
    Value count = rw.create<arith::ConstantIntOp>(loc, 0, 32);
    Value empty = rw.create<arith::ConstantFloatOp>(loc, APFloat(0.f), rw.getF32Type());
    Value samples = adaptor.getSamples();
    auto loop = rw.create<scf::ForOp>(
        loc, zero, length(rw, loc, samples), one, ValueRange{count, empty, empty},
        [&](OpBuilder &b, Location loc, Value member, ValueRange state) {
          DenseMap<Value, Value> points;
          Value sample = point(b, loc, samples, member, points);
          // Merge the accumulated summary with the one-point summary
          // (1, sample, 0). Select the singleton explicitly for an empty
          // left summary so that an infinite sample cannot poison its M2.
          Value oneCount = b.create<arith::ConstantIntOp>(loc, 1, 32);
          Value n = b.create<arith::AddIOp>(loc, state[0], oneCount);
          Value a = b.create<arith::SIToFPOp>(loc, b.getF32Type(), state[0]);
          Value total = b.create<arith::SIToFPOp>(loc, b.getF32Type(), n);
          auto delta = b.create<arith::SubFOp>(loc, sample, state[1]);
          delta->setAttr("block.moment_sample", b.getUnitAttr());
          Value oneSample = b.create<arith::ConstantFloatOp>(
              loc, APFloat(1.f), b.getF32Type());
          Value fraction = b.create<arith::DivFOp>(loc, oneSample, total);
          Value shift = b.create<arith::MulFOp>(loc, delta, fraction);
          Value mean = b.create<arith::AddFOp>(loc, state[1], shift);
          Value separation = b.create<arith::MulFOp>(loc, delta, a);
          Value spread = b.create<arith::AddFOp>(
              loc, state[2], b.create<arith::MulFOp>(loc, separation, shift));
          Value first = b.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::eq, state[0], count);
          mean = b.create<arith::SelectOp>(loc, first, sample, mean);
          spread = b.create<arith::SelectOp>(loc, first, empty, spread);
          b.create<scf::YieldOp>(loc, ValueRange{n, mean, spread});
        });
    loop->setAttr("block.moments", rw.getUnitAttr());
    auto fields = rw.create<UnrealizedConversionCastOp>(
        loc, op->getResultTypes(), loop.getResults());
    rw.replaceOp(op, fields.getResults());
    return success();
  }
};

struct SummaryField : OpConversionPattern<iblock::Dialect_fieldOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(iblock::Dialect_fieldOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto values = adaptor.getState().getDefiningOp<UnrealizedConversionCastOp>();
    if (!values || op.getPosition() >= values->getNumOperands())
      return failure();
    rw.replaceOp(op, values->getOperand(op.getPosition()));
    return success();
  }
};

bool readOnlyFold(scf::ForOp loop) {
  return loop && loop.getNumResults() &&
         llvm::all_of(loop.getBody()->without_terminator(), [](Operation &op) {
           return isa<memref::LoadOp>(op) || isPure(&op);
         });
}

void fuseReadOnlyFolds(Block &body, IRRewriter &rw) {
  for (Operation *op = &body.front(); op;) {
    auto first = dyn_cast<scf::ForOp>(op);
    op = op->getNextNode();
    auto second = dyn_cast_or_null<scf::ForOp>(op);
    if (!readOnlyFold(first) || !readOnlyFold(second) ||
        first->getAttrs() != second->getAttrs() ||
        first.getLowerBound() != second.getLowerBound() ||
        first.getUpperBound() != second.getUpperBound() ||
        first.getStep() != second.getStep())
      continue;
    llvm::SetVector<Value> inputs;
    getUsedValuesDefinedAbove(second.getRegion(), inputs);
    inputs.insert(second->operand_begin(), second->operand_end());
    if (llvm::any_of(first.getResults(), [&](Value value) {
          return inputs.contains(value);
        }))
      continue;
    op = fuseIndependentSiblingForLoops(first, second, rw);
  }
}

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
    for (auto *op = body.getTerminator()->getPrevNode(); op;) {
      auto *previous = op->getPrevNode();
      if (isa<tensor::GenerateOp, UnrealizedConversionCastOp>(op) && op->use_empty())
        op->erase();
      op = previous;
    }
    IRRewriter rewriter(fn.getContext());
    DominanceInfo dominance(fn);
    eliminateCommonSubExpressions(rewriter, dominance, &space);
    fuseReadOnlyFolds(body, rewriter);
    eliminateCommonSubExpressions(rewriter, dominance, &space);
  }
};

template <typename... Patterns>
compilerinfra::DialectGate registerConversion(compilerinfra::Unit &unit,
                                               std::vector<std::string> operations) {
  compilerinfra::DialectGate gate;
  for (const auto &op : operations)
    gate.illegalOps.insert(op);
  unit.patterns.push_back(
      {{"rows-to-owners", "block@panels", compilerinfra::PatternKind::Conversion,
        std::move(operations),
        [](RewritePatternSet &patterns, TypeConverter *converter,
           const compilerinfra::TargetProfile &profile) {
          patterns.add<FormOwners>(*converter, patterns.getContext(),
                                   *profile.services.get<RowCapacity>());
          patterns.add<CountKeys>(*converter, patterns.getContext(),
                                  *profile.services.get<CallFacts>(),
                                  *profile.services.get<intentdsl::block::OwnerMachine>());
          patterns.add<Patterns...>(*converter, patterns.getContext());
        }, true, {}, [](DialectRegistry &r) {
          r.insert<arith::ArithDialect, math::MathDialect, memref::MemRefDialect,
                   scf::SCFDialect, tensor::TensorDialect>();
        }}, COMPILERINFRA_SOURCE});
  return gate;
}
} // namespace

void cleanRowProjection(OpPassManager &pm) {
  pm.addNestedPass<func::FuncOp>(std::make_unique<CleanRowProjection>());
}

compilerinfra::DialectGate registerRowToOwner(compilerinfra::Unit &unit) {
  return registerConversion<
      Read, Write, ReadOwner, WriteOwner, Constant, ColumnSum, Scan,
      SegmentFold, SegmentLength, SegmentRead, SegmentTerm,
      Ordinal, Uniform, Gather, GatherRow, MemberIndex, FillRanges, ReserveTicket,
      ScatterUnique,
      Pointwise<iblock::andOp, BitAnd>, Pointwise<iblock::select, Select>,
      Pointwise<iblock::xorOp, IntegerBinary<arith::XOrIOp>>,
      Pointwise<iblock::shlOp, IntegerBinary<arith::ShLIOp>>,
      Pointwise<iblock::shrOp, IntegerBinary<arith::ShRUIOp>>,
      Pointwise<iblock::gtOp,
                Compare<arith::CmpFPredicate::OGT, arith::CmpIPredicate::sgt>>,
      Pointwise<iblock::Dialect_Different,
                Compare<arith::CmpFPredicate::UNE, arith::CmpIPredicate::ne>>,
      Pointwise<iblock::maximum, Binary<arith::MaximumFOp, arith::MaxSIOp>>,
      Pointwise<iblock::cast, Cast>, Pointwise<iblock::add, Add>,
      Pointwise<iblock::sub, Binary<arith::SubFOp, arith::SubIOp>>,
      Pointwise<iblock::mul, Binary<arith::MulFOp, arith::MulIOp>>,
      Pointwise<iblock::div, Binary<arith::DivFOp, arith::DivSIOp>>,
      Pointwise<iblock::exp, Unary<math::ExpOp>>,
      Pointwise<iblock::sqrt, Unary<math::SqrtOp>>,
      Pointwise<iblock::rsqrt, Unary<math::RsqrtOp>>,
      Fold<iblock::sum, Add>, Fold<iblock::max_num, MaxNum>, Welford,
      SummaryField>(
      unit, {"block.parallel", "block.read", "block.write", "block.read_owner",
             "block.write_owner", "block.cast", "block.add", "block.sub",
             "block.mul", "block.div", "block.exp", "block.sqrt", "block.rsqrt",
             "block.sum", "block.max_num", "block.welford", "block.field",
             "block.constant", "block.and", "block.count_keys", "block.column_sum",
             "block.scan_sum", "block.write_offsets", "block.ordered_sum",
             "block.segment_length", "block.member_load", "block.term",
             "block.ordinal", "block.index_read", "block.atomic_add",
             "block.unique_put", "block.prefix_scatter", "block.member_index",
             "block.gather_row", "block.select", "block.xor", "block.shl",
             "block.shr", "block.gt", "block.ne", "block.maximum", "block.uniform",
             "block.fill_ranges", "block.tiles", "block.combine",
             "block.axis_reduce", "block.map", "block.key_counts",
             "block.sum_columns", "block.segment_fold", "block.segment_size",
             "block.publish_offsets", "block.scatter_fragment",
             "block.indexed_tile_read", "block.index_read_at",
             "block.atomic_add_at", "block.unique_put_at", "block.fill_ranges_at",
             "block.stripe_loop", "block.stripe_load", "block.stripe_store"});
}
} // namespace CI_UNIT_NAMESPACE
