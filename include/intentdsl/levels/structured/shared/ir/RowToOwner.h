#ifndef INTENTDSL_LEVELS_STRUCTURED_SHARED_IR_ROWTOOWNER_H
#define INTENTDSL_LEVELS_STRUCTURED_SHARED_IR_ROWTOOWNER_H

#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"

namespace intentdsl::shared::rows {
using namespace mlir;

// A generator represents a tensor value during dialect conversion. At each
// consumer we pull its point calculation into the member loop, keeping scalar
// dependencies as SSA operands. The generators themselves have no consumers
// after conversion.
inline Value point(OpBuilder &b, Location loc, Value value, Value member,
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

inline Value length(OpBuilder &b, Location loc, Value value) {
  auto type = cast<RankedTensorType>(value.getType());
  if (!type.isDynamicDim(0))
    return b.create<arith::ConstantIndexOp>(loc, type.getDimSize(0));
  if (auto generate = value.getDefiningOp<tensor::GenerateOp>())
    return generate.getDynamicExtents().front();
  return b.create<tensor::DimOp>(loc, value, 0);
}

inline Value generate(OpBuilder &b, Location loc, RankedTensorType type, Value extent,
               function_ref<Value(OpBuilder &, Value)> item) {
  return b.create<tensor::GenerateOp>(
      loc, type, type.isDynamicDim(0) ? ValueRange(extent) : ValueRange(),
      [&](OpBuilder &body, Location loc, ValueRange indices) {
        body.create<tensor::YieldOp>(loc, item(body, indices.front()));
      });
}

template <typename Row>
Value memberLength(OpBuilder &b, Operation *site) {
  auto space = site->getParentOfType<typename Row::OrderedOwnerSpace>();
  auto extent = space->template getAttrOfType<IntegerAttr>(Row::projectionAttr);
  return b.create<arith::ConstantIndexOp>(site->getLoc(), extent.getInt());
}

template <typename Row>
FailureOr<SmallVector<Value>> coordinates(Operation *op, Value view,
                                          Value member = {}) {
  auto space = op->getParentOfType<typename Row::OrderedOwnerSpace>();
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

template <typename Row>
struct Read : OpConversionPattern<typename Row::read> {
  using Base = OpConversionPattern<typename Row::read>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::read op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto type = dyn_cast<RankedTensorType>(op.getResult().getType());
    Value view = adaptor.getView();
    if (!type || type.getRank() != 1)
      return failure();
    Value extent = memberLength<Row>(rw, op);
    auto indices = coordinates<Row>(op, view, extent);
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

template <typename Row>
struct Write : OpConversionPattern<typename Row::write> {
  using Base = OpConversionPattern<typename Row::write>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::write op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    Location loc = op.getLoc();
    Value view = adaptor.getView();
    Value extent = memberLength<Row>(rw, op);
    auto indices = coordinates<Row>(op, view, extent);
    if (failed(indices))
      return rw.notifyMatchFailure(op, "member write projection disagrees with its view");
    auto memberAxis = llvm::find(*indices, extent) - indices->begin();
    Value input = adaptor.getValue();
    if (auto cast = input.getDefiningOp<tensor::CastOp>())
      input = cast.getSource();
    if (kir::memberAxis(input) && getConstantIntValue(extent) ==
                                     cast<RankedTensorType>(input.getType()).getDimSize(0)) {
      indices->erase(indices->begin() + memberAxis);
      rw.replaceOpWithNewOp<typename Row::OrderedSliceWrite>(op, input, view, *indices,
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

template <typename Row>
struct ReadOwner : OpConversionPattern<typename Row::OwnerReadOp> {
  using Base = OpConversionPattern<typename Row::OwnerReadOp>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::OwnerReadOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto indices = coordinates<Row>(op, adaptor.getSource());
    if (failed(indices))
      return failure();
    rw.replaceOpWithNewOp<memref::LoadOp>(op, adaptor.getSource(), *indices);
    return success();
  }
};

template <typename Row>
struct WriteOwner : OpConversionPattern<typename Row::OwnerWriteOp> {
  using Base = OpConversionPattern<typename Row::OwnerWriteOp>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::OwnerWriteOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto indices = coordinates<Row>(op, adaptor.getDestination());
    if (failed(indices))
      return failure();
    rw.replaceOpWithNewOp<memref::StoreOp>(op, adaptor.getScalar(),
                                          adaptor.getDestination(), *indices);
    return success();
  }
};

template <typename Emit>
LogicalResult rewritePointwise(Operation *op, ValueRange operands,
                               ConversionPatternRewriter &rw) {
    Location loc = op->getLoc();
    Type result = op->getResult(0).getType();
    auto scalar = [&](OpBuilder &b, Value member) -> Value {
      SmallVector<Value> values;
      for (Value v : operands) {
        if (isa<RankedTensorType>(v.getType()))
          v = b.create<tensor::ExtractOp>(loc, v, member);
        values.push_back(v);
      }
      return Emit{}(b, op, getElementTypeOrSelf(result), values);
    };
    if (auto type = dyn_cast<RankedTensorType>(result)) {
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

template <typename Op, typename Emit>
struct Pointwise : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;
  using OpAdaptor = typename Op::Adaptor;

  LogicalResult matchAndRewrite(Op op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    return rewritePointwise<Emit>(op, adaptor.getOperands(), rw);
  }
};

inline arith::FastMathFlags flags(Operation *op) {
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

template <typename Op, typename Combine, bool IsMaximum = false>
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
    if constexpr (IsMaximum) {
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
        IsMaximum)
      loop->setAttr("kir.reassociate", rw.getUnitAttr());
    rw.replaceOp(op, loop.getResults());
    return success();
  }
};

using Add = Binary<arith::AddFOp, arith::AddIOp>;
using MaxNum = Binary<arith::MaxNumFOp, arith::MaxSIOp>;

template <typename Row>
struct Constant : OpConversionPattern<typename Row::constant> {
  using Base = OpConversionPattern<typename Row::constant>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::constant op, OpAdaptor adaptor,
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

template <typename Row>
struct ColumnSum : OpConversionPattern<typename Row::Dialect_ColumnSum> {
  using Base = OpConversionPattern<typename Row::Dialect_ColumnSum>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  LogicalResult matchAndRewrite(typename Row::Dialect_ColumnSum op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto space = op->template getParentOfType<typename Row::OrderedOwnerSpace>();
    auto src = cast<MemRefType>(adaptor.getSource().getType());
    if (!space || src.getRank() != 2 || !space.getAxes().empty())
      return rw.notifyMatchFailure(op, "expected one owner for the column sum");
    Location loc = op.getLoc();
    auto width = space->template getAttrOfType<IntegerAttr>(Row::projectionAttr).getInt();
    auto type = RankedTensorType::get({width}, rw.getI32Type());
    Value zero = rw.create<arith::ConstantIntOp>(loc, 0, 32);
    // The source's column axis determines the carry shape, including when
    // the result is cast before it reaches a store.
    Value seed = rw.create<typename Row::OrderedLaneSplat>(
        loc, type, zero, adaptor.getSource(), 1);
    Value lo = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value hi = rw.createOrFold<memref::DimOp>(loc, adaptor.getSource(), 0);
    Value step = rw.create<arith::ConstantIndexOp>(loc, 1);
    auto loop = rw.create<scf::ForOp>(
        loc, lo, hi, step, seed,
        [&](OpBuilder &b, Location loc, Value row, ValueRange args) {
          Value values = b.create<typename Row::OrderedSliceRead>(
              loc, type, adaptor.getSource(), ValueRange{row}, 1);
          Value sum = b.create<arith::AddIOp>(loc, args.front(), values);
          b.create<scf::YieldOp>(loc, sum);
        });
    rw.replaceOpWithNewOp<tensor::CastOp>(op, op.getCounts().getType(),
                                         loop.getResult(0));
    return success();
  }
};

template <typename Row>
struct Scan : OpConversionPattern<typename Row::Dialect_ScanSum> {
  using Base = OpConversionPattern<typename Row::Dialect_ScanSum>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  LogicalResult scatter(typename Row::Dialect_ScanSum op, Value input,
                        typename Row::Dialect_PrefixScatter scatter,
                        ConversionPatternRewriter &rw) const {
    auto positions = scatter.getValues().template getDefiningOp<typename Row::Dialect_ColumnsI32>();
    if (!positions)
      return rw.notifyMatchFailure(op, "expected stable member ordinals");
    Location loc = op.getLoc();
    Value end = length(rw, loc, input);
    Value view = scatter.getOutput();
    auto indices = coordinates<Row>(op, view, end);
    auto counts = coordinates<Row>(op, scatter.getCounts());
    if (failed(indices) || failed(counts))
      return failure();
    auto axis = llvm::find(*indices, end) - indices->begin();
    rw.setInsertionPoint(scatter);
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value one = rw.create<arith::ConstantIndexOp>(loc, 1);
    Value seed = rw.create<arith::ConstantIntOp>(loc, 0, 32);
    Value fill = rw.create<arith::ConstantIntOp>(loc, scatter.getFill(), 32);
    if constexpr (Row::linearCompact) {
      auto total = rw.create<scf::ForOp>(
          loc, zero, end, one, seed,
          [&](OpBuilder &b, Location loc, Value member, ValueRange carry) {
            DenseMap<Value, Value> points;
            Value delta = point(b, loc, input, member, points);
            Value present = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                                    delta, seed);
            b.create<scf::IfOp>(loc, present, [&](OpBuilder &b, Location loc) {
              (*indices)[axis] =
                  b.create<arith::IndexCastOp>(loc, b.getIndexType(), carry.front());
              Value position = b.create<arith::IndexCastOp>(loc, b.getI32Type(), member);
              b.create<memref::StoreOp>(loc, position, view, *indices);
              b.create<scf::YieldOp>(loc);
            });
            Value prefix = b.create<arith::AddIOp>(loc, carry.front(), delta);
            b.create<scf::YieldOp>(loc, prefix);
          });
      Value last = rw.create<arith::IndexCastOp>(loc, rw.getIndexType(),
                                                  total.getResult(0));
      rw.create<scf::ForOp>(
          loc, last, end, one, ValueRange{},
          [&](OpBuilder &b, Location loc, Value member, ValueRange) {
            (*indices)[axis] = member;
            b.create<memref::StoreOp>(loc, fill, view, *indices);
            b.create<scf::YieldOp>(loc);
          });
      rw.create<memref::StoreOp>(loc, total.getResult(0), scatter.getCounts(),
                                 *counts);
      rw.eraseOp(scatter);
      rw.eraseOp(op);
      return success();
    }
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

  LogicalResult matchAndRewrite(typename Row::Dialect_ScanSum op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!op.getPrefix().hasOneUse())
      return rw.notifyMatchFailure(op, "scan needs one publication");
    auto *user = *op.getPrefix().getUsers().begin();
    if (auto put = dyn_cast<typename Row::Dialect_PrefixScatter>(user))
      return scatter(op, adaptor.getInput(), put, rw);
    Operation *publishCast = nullptr;
    if constexpr (Row::convertsScanCast) {
      if (auto cast = dyn_cast<typename Row::CastOp>(user);
          cast && cast->getResult(0).hasOneUse()) {
        publishCast = cast;
        user = *cast->getResult(0).getUsers().begin();
      }
    }
    auto write = dyn_cast<typename Row::write>(user);
    auto offsets = dyn_cast<typename Row::Dialect_WriteOffsets>(user);
    if (!write && !offsets)
      return rw.notifyMatchFailure(op, "scan publication is not a row or offsets");
    Location loc = op.getLoc();
    Value input = adaptor.getInput();
    Value end = length(rw, loc, input);
    Value view = write ? write.getView() : offsets.getOffsets();
    auto indices = coordinates<Row>(op, view, end);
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
          if constexpr (Row::convertsScanCast) {
            if (auto floating = dyn_cast<arith::AddFOp>(sum.getDefiningOp()))
              floating.setFastmath(floating.getFastmath() |
                                   arith::FastMathFlags::reassoc);
          }
          (*indices)[axis] = offsets
                                 ? Value(b.create<arith::AddIOp>(loc, member, step))
                                 : member;
          Value published = sum;
          if (publishCast)
            published = Cast{}(b, publishCast,
                               getElementTypeOrSelf(publishCast->getResult(0).getType()), sum);
          b.create<memref::StoreOp>(loc, published, view, *indices);
          b.create<scf::YieldOp>(loc, sum);
        });
    if (offsets)
      rw.create<memref::StoreOp>(loc, loop.getResult(0), offsets.getTotal(),
                                 ValueRange{zero});
    rw.eraseOp(user);
    if (publishCast)
      rw.eraseOp(publishCast);
    rw.eraseOp(op);
    return success();
  }
};

inline std::pair<Value, Value> segmentBounds(OpBuilder &b, Location loc,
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

template <typename Row>
struct SegmentFold : OpConversionPattern<typename Row::Dialect_Ordered> {
  using Base = OpConversionPattern<typename Row::Dialect_Ordered>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::Dialect_Ordered op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto space = op->template getParentOfType<typename Row::OrderedOwnerSpace>();
    if (!space || !llvm::hasSingleElement(op.getTerms()) ||
        op.getTerms().front().getNumArguments() != 2)
      return rw.notifyMatchFailure(op, "expected token and feature coordinates");
    Location loc = op.getLoc();
    auto type = cast<RankedTensorType>(op.getValue().getType());
    Value extent = memberLength<Row>(rw, op);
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

template <typename Row>
struct SegmentTerm : OpConversionPattern<typename Row::Dialect_Term> {
  using Base = OpConversionPattern<typename Row::Dialect_Term>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::Dialect_Term op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto loop = op->template getParentOfType<scf::ForOp>();
    if (!loop || loop.getNumRegionIterArgs() != 1)
      return failure();
    Value updated = rw.create<arith::AddFOp>(op.getLoc(), loop.getRegionIterArgs()[0],
                                             adaptor.getValue());
    rw.replaceOpWithNewOp<scf::YieldOp>(op, updated);
    return success();
  }
};

template <typename Row>
struct SegmentLength : OpConversionPattern<typename Row::Dialect_Length> {
  using Base = OpConversionPattern<typename Row::Dialect_Length>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::Dialect_Length op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto space = op->template getParentOfType<typename Row::OrderedOwnerSpace>();
    Location loc = op.getLoc();
    Value extent = memberLength<Row>(rw, op);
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

template <typename Row>
struct SegmentRead : OpConversionPattern<typename Row::Dialect_MemberLoad> {
  using Base = OpConversionPattern<typename Row::Dialect_MemberLoad>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::Dialect_MemberLoad op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<memref::LoadOp>(op, adaptor.getSource(),
                                        adaptor.getCoordinates());
    return success();
  }
};

template <typename Row>
struct Ordinal : OpConversionPattern<typename Row::ordinal> {
  using Base = OpConversionPattern<typename Row::ordinal>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::ordinal op, OpAdaptor adaptor,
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
    Value width = memberLength<Row>(rw, op);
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

template <typename Row>
struct Uniform : OpConversionPattern<typename Row::uniform> {
  using Base = OpConversionPattern<typename Row::uniform>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::uniform op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    Value counter = adaptor.getCounter();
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
      return b.create<typename Row::PhiloxUniform>(loc, b.getF32Type(),
                                              adaptor.getSeed(), index);
    });
    rw.replaceOp(op, result);
    return success();
  }
};

template <typename Row>
struct MemberIndex : OpConversionPattern<typename Row::Dialect_ColumnsI32> {
  using Base = OpConversionPattern<typename Row::Dialect_ColumnsI32>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::Dialect_ColumnsI32 op, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    Location loc = op.getLoc();
    auto type = cast<RankedTensorType>(op.getMembers().getType());
    auto result = generate(rw, loc, type, memberLength<Row>(rw, op),
                           [&](OpBuilder &b, Value member) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getI32Type(), member);
    });
    rw.replaceOp(op, result);
    return success();
  }
};

template <typename Row>
struct FillRanges : OpConversionPattern<typename Row::Dialect_Ranges> {
  using Base = OpConversionPattern<typename Row::Dialect_Ranges>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::Dialect_Ranges op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!op->template hasAttrOfType<UnitAttr>("disjoint_in_bounds"))
      return rw.notifyMatchFailure(op, "intervals must be disjoint and in bounds");
    auto space = op->template getParentOfType<typename Row::OrderedOwnerSpace>();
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

template <typename Row>
struct GatherRow : OpConversionPattern<typename Row::Dialect_GatherRow> {
  using Base = OpConversionPattern<typename Row::Dialect_GatherRow>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::Dialect_GatherRow op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!op->hasAttr("in_bounds"))
      return failure();
    Location loc = op.getLoc();
    Value key = rw.create<memref::LoadOp>(loc, adaptor.getIndices(),
                                          adaptor.getOwner());
    Value index = rw.create<arith::IndexCastOp>(loc, rw.getIndexType(), key);
    auto type = cast<RankedTensorType>(op.getFragment().getType());
    auto result = generate(rw, loc, type, memberLength<Row>(rw, op),
                           [&](OpBuilder &b, Value member) -> Value {
      return b.create<memref::LoadOp>(loc, adaptor.getTable(),
                                      ValueRange{index, member});
    });
    rw.replaceOp(op, result);
    return success();
  }
};

template <typename Row>
struct Gather : OpConversionPattern<typename Row::Dialect_Input> {
  using Base = OpConversionPattern<typename Row::Dialect_Input>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::Dialect_Input op, OpAdaptor adaptor,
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

template <typename Row>
struct ReserveTicket : OpConversionPattern<typename Row::Dialect_Ticket> {
  using Base = OpConversionPattern<typename Row::Dialect_Ticket>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::Dialect_Ticket op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    // An atomic must have one point consumer so inlining cannot repeat it.
    // Require its path through pure arithmetic to end at scatter_unique.
    Value use = op.getValues();
    while (use.hasOneUse()) {
      Operation *user = *use.getUsers().begin();
      if (isa<typename Row::Dialect_Put>(user))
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
      return b.create<typename Row::OrderedOwnerAtomic>(
          loc, b.getI32Type(), adaptor.getBase(),
          ValueRange{index, adaptor.getDelta()}, b.getStringAttr("add"),
          adaptor.getOrderingAttr());
    });
    rw.replaceOp(op, result);
    return success();
  }
};

template <typename Row>
struct ScatterUnique : OpConversionPattern<typename Row::Dialect_Put> {
  using Base = OpConversionPattern<typename Row::Dialect_Put>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;
  LogicalResult matchAndRewrite(typename Row::Dialect_Put op, OpAdaptor adaptor,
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

template <typename Row>
struct Welford : OpConversionPattern<typename Row::Dialect_welfordOp> {
  using Base = OpConversionPattern<typename Row::Dialect_welfordOp>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  LogicalResult matchAndRewrite(typename Row::Dialect_welfordOp op, OpAdaptor adaptor,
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
          delta->setAttr(Row::momentSampleAttr, b.getUnitAttr());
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
    loop->setAttr(Row::momentsAttr, rw.getUnitAttr());
    auto fields = rw.create<UnrealizedConversionCastOp>(
        loc, op->getResultTypes(), loop.getResults());
    rw.replaceOp(op, fields.getResults());
    return success();
  }
};

template <typename Row>
struct SummaryField : OpConversionPattern<typename Row::Dialect_fieldOp> {
  using Base = OpConversionPattern<typename Row::Dialect_fieldOp>;
  using Base::Base;
  using OpAdaptor = typename Base::OpAdaptor;

  LogicalResult matchAndRewrite(typename Row::Dialect_fieldOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    Value summary = adaptor.getOperands().front();
    auto values = summary.getDefiningOp<UnrealizedConversionCastOp>();
    if (!values || op.getPosition() >= values->getNumOperands())
      return failure();
    rw.replaceOp(op, values->getOperand(op.getPosition()));
    return success();
  }
};

} // namespace intentdsl::shared::rows

#endif
