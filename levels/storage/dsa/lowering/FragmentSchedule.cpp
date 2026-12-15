#include "OwnerTransferStaging.h"
#include "StreamMaterialization.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/MathExtras.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
using iblock::OrderedLaneSplat;
using iblock::OrderedLaneSum;
using iblock::OrderedSliceRead;
using iblock::OrderedSliceWrite;

LogicalResult stagePairedStripWrites(func::FuncOp, Operation &, Operation *,
                                    const LocalSupply &);

namespace {
Value number(OpBuilder &b, Location loc, int64_t n) {
  return b.create<arith::ConstantIntOp>(loc, n, 64);
}

Value asI64(OpBuilder &b, Location loc, Value v) {
  if (v.getType().isIndex())
    return b.create<arith::IndexCastOp>(loc, b.getI64Type(), v);
  return v;
}

Value asIndex(OpBuilder &b, Location loc, Value v) {
  return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
}

MemRefType pointer(Type element, StringRef space) {
  return MemRefType::get({ShapedType::kDynamic}, element, AffineMap{},
                        StringAttr::get(element.getContext(), space));
}

Value address(OpBuilder &b, Location loc, Value base, StringRef space,
              ValueRange coords, ValueRange strides) {
  Type element = cast<MemRefType>(base.getType()).getElementType();
  return b.create<LinearAddressOp>(loc, pointer(element, space), base, coords, strides);
}

MemberMode mode(Operation *op) {
  auto attr = op->getAttrOfType<MemberModeAttr>("dsa.vector_mode");
  return attr ? attr.getValue() : MemberMode::PoolMembers;
}

bool hasMembers(Operation *op) {
  return llvm::any_of(op->getOperandTypes(), llvm::IsaPred<RankedTensorType>) ||
         llvm::any_of(op->getResultTypes(), llvm::IsaPred<RankedTensorType>);
}

struct Placement {
  func::FuncOp fn;
  Value members, scratch, scalar, slab, stream, deferred;
  Value memberScratch, accumStage, accumPartial;
  DenseMap<Value, Value> privateRows;
  DenseMap<Operation *, Value> transferred;
  DenseMap<Operation *, SmallVector<int64_t>> widths;

  DenseI64ArrayAttr layout(Value view, StringRef name) const {
    func::FuncOp function = fn;
    return function.getArgAttrOfType<DenseI64ArrayAttr>(
        cast<BlockArgument>(view).getArgNumber(), name);
  }

  int64_t width(Operation *op, unsigned result = 0) const {
    return widths.find(op)->second[result];
  }

  Value slot(OpBuilder &b, Location loc, int64_t offset, Type element) const {
    return b.create<LocalViewOp>(loc, pointer(element, "private"), members,
                                 number(b, loc, offset));
  }

  Value slot(OpBuilder &b, Operation *op) const {
    auto offsets = op->getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets");
    auto type = cast<RankedTensorType>(op->getResult(0).getType());
    return slot(b, op->getLoc(), offsets[0], type.getElementType());
  }

  Value streamRow(OpBuilder &b, Operation *op, int64_t width) const {
    Location loc = op->getLoc();
    Value row = asI64(b, loc, cast<scf::ForOp>(op->getParentOp()).getInductionVar());
    return address(b, loc, transferred.lookup(op), "private", row, number(b, loc, width));
  }

  Value external(OpBuilder &b, Location loc, Value view, ValueRange indices,
                 std::optional<unsigned> skippedAxis = {}) const {
    auto layoutStrides = layout(view, "block.strides");
    SmallVector<Value> coords, strides;
    for (auto [i, coord] : llvm::enumerate(indices)) {
      unsigned axis = i + (skippedAxis && i >= *skippedAxis);
      coords.push_back(asI64(b, loc, coord));
      strides.push_back(number(b, loc, layoutStrides[axis]));
    }
    return address(b, loc, view, "external", coords, strides);
  }

  bool isLocal(Value view) const {
    if (privateRows.contains(view))
      return true;
    if (auto space = dyn_cast_or_null<StringAttr>(
            cast<MemRefType>(view.getType()).getMemorySpace()))
      return space == "private";
    func::FuncOp function = fn;
    return slab && view == function.getArgument(0);
  }
};

template <typename Op>
struct PlacedPattern : OpConversionPattern<Op> {
  PlacedPattern(TypeConverter &converter, MLIRContext *ctx, const Placement &p)
      : OpConversionPattern<Op>(converter, ctx), placement(p) {}
  const Placement &placement;
};

template <typename Access>
struct Slice : PlacedPattern<Access> {
  using PlacedPattern<Access>::PlacedPattern;
  LogicalResult matchAndRewrite(Access op, typename Access::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    const auto &p = this->placement;
    constexpr bool write = std::is_same_v<Access, OrderedSliceWrite>;
    Location loc = op.getLoc();
    int64_t width = p.width(op), axis = op.getAxis();
    if constexpr (!write) {
      if (auto buffer = p.transferred.lookup(op)) {
        Value row = p.streamRow(b, op, width);
        if (mode(op) == MemberMode::StreamView) {
          b.replaceOp(op, row);
        } else {
          Value local = p.slot(b, op);
          b.create<TransferOp>(loc, local, row, number(b, loc, width), false);
          b.replaceOp(op, local);
        }
        return success();
      }
    }
    auto global = p.external(b, loc, args.getView(), args.getIndices(), axis);
    int64_t stride = p.layout(op.getView(), "block.strides")[axis];
    Value local;
    if constexpr (write) {
      local = args.getValues();
      b.create<FenceOp>(loc, FenceScope::Compute);
    } else {
      local = p.slot(b, op);
      if (auto padded = op->template getAttrOfType<IntegerAttr>("dsa.padded_lanes")) {
        Type element = cast<MemRefType>(local.getType()).getElementType();
        Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(element));
        Value begin = b.create<arith::ConstantIndexOp>(loc, width);
        Value end = b.create<arith::ConstantIndexOp>(loc, padded.getInt());
        Value step = b.create<arith::ConstantIndexOp>(loc, 1);
        b.create<scf::ForOp>(loc, begin, end, step, ValueRange{},
            [&](OpBuilder &at, Location loc, Value lane, ValueRange) {
              at.create<StoreElementOp>(loc, local, asI64(at, loc, lane), zero);
              at.create<scf::YieldOp>(loc);
            });
      }
    }
    Value dst = write ? global : local, src = write ? local : global;
    if (stride == 1) {
      b.create<TransferOp>(loc, dst, src, number(b, loc, width), false);
    } else {
      b.create<StridedTransferOp>(loc, dst, src, number(b, loc, 1),
          number(b, loc, write ? stride : 1), number(b, loc, write ? 1 : stride),
          number(b, loc, width - 1), false);
    }
    if constexpr (write) {
      b.eraseOp(op);
    } else {
      b.create<FenceOp>(loc, FenceScope::Transfer);
      b.replaceOp(op, local);
    }
    return success();
  }
};

struct Splat : PlacedPattern<OrderedLaneSplat> {
  using PlacedPattern::PlacedPattern;
  LogicalResult matchAndRewrite(OrderedLaneSplat op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Value slot = placement.slot(b, op);
    if (mode(op) != MemberMode::BroadcastMultiplier) {
      auto padded = op->getAttrOfType<IntegerAttr>("dsa.padded_lanes");
      int64_t lanes = padded ? padded.getInt() : placement.width(op);
      b.create<LocalFillOp>(op.getLoc(), slot, number(b, op.getLoc(), lanes),
                            args.getScalar());
    }
    b.replaceOp(op, slot);
    return success();
  }
};

template <typename Map>
struct MapFragment : PlacedPattern<Map> {
  using PlacedPattern<Map>::PlacedPattern;
  LogicalResult matchAndRewrite(Map op, typename Map::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    const auto &p = this->placement;
    Location loc = op.getLoc();
    auto padded = op->template getAttrOfType<IntegerAttr>("dsa.padded_lanes");
    int64_t width = padded ? padded.getInt() : p.width(op);
    Value lanes = number(b, loc, width);
    Value slot;
    if (mode(op) == MemberMode::DeferredReduction) {
      Value row = asI64(b, loc, op->template getParentOfType<scf::ForOp>().getInductionVar());
      slot = address(b, loc, p.deferred, "private", row, lanes);
    } else {
      slot = p.slot(b, op);
    }
    SmallVector<Value> inputs(args.getOperands());
    if constexpr (std::is_same_v<Map, arith::MulFOp> ||
                  std::is_same_v<Map, arith::DivFOp>) {
      for (auto [i, source] : llvm::enumerate(op->getOperands()))
        if (auto splat = source.template getDefiningOp<OrderedLaneSplat>();
            splat && mode(splat) == MemberMode::BroadcastMultiplier)
          inputs[i] = b.getRemappedValue(splat.getScalar());
      if (llvm::none_of(inputs, [](Value v) { return isa<MemRefType>(v.getType()); })) {
        Value scalarVal = std::is_same_v<Map, arith::MulFOp>
                              ? b.create<arith::MulFOp>(loc, inputs[0], inputs[1]).getResult()
                              : b.create<arith::DivFOp>(loc, inputs[0], inputs[1]).getResult();
        b.create<LocalFillOp>(loc, slot, lanes, scalarVal);
        b.replaceOp(op, slot);
        return success();
      }
    }
    Value scratch;
    if constexpr (std::is_same_v<Map, arith::DivFOp> ||
                  std::is_same_v<Map, math::SqrtOp> ||
                  std::is_same_v<Map, math::ExpOp> ||
                  std::is_same_v<Map, math::Exp2Op> ||
                  std::is_same_v<Map, math::LogOp>)
      scratch = p.memberScratch;
    emitLocalMap(b, *op, slot, lanes, width % 32 == 0, inputs, {}, scratch);
    b.replaceOp(op, slot);
    return success();
  }
};

struct Sum : PlacedPattern<OrderedLaneSum> {
  using PlacedPattern::PlacedPattern;
  LogicalResult matchAndRewrite(OrderedLaneSum op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Location loc = op.getLoc();
    auto padded = op->getAttrOfType<IntegerAttr>("dsa.padded_lanes");
    int64_t width = padded ? padded.getInt() : placement.width(op);
    Value lanes = number(b, loc, width);
    if (mode(op) == MemberMode::DeferredReduction) {
      b.eraseOp(op);
      return success();
    }
    if (mode(op) == MemberMode::ReduceProduct) {
      b.replaceOpWithNewOp<FragmentSumOp>(op, op.getType(), args.getValues(), lanes);
      return success();
    }
    b.create<FenceOp>(loc, FenceScope::Compute);
    Value zero = b.create<arith::ConstantFloatOp>(loc, APFloat(0.0f), b.getF32Type());
    Value other = b.create<arith::ConstantFloatOp>(loc, APFloat(0.0f), b.getF32Type());
    auto combine = b.create<arith::AddFOp>(loc, zero, other);
    emitPanelReduction(b, *combine, placement.scalar, placement.scratch,
                       args.getValues(), number(b, loc, 1), lanes, lanes);
    b.eraseOp(combine);
    b.replaceOpWithNewOp<LoadElementOp>(op, op.getType(), placement.scalar,
                                        number(b, loc, 0));
    return success();
  }
};

struct Extract : PlacedPattern<tensor::ExtractOp> {
  using PlacedPattern::PlacedPattern;
  LogicalResult matchAndRewrite(tensor::ExtractOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    if (op.getIndices().size() != 1)
      return b.notifyMatchFailure(op, "expected a rank-one owner fragment");
    b.create<FenceOp>(op.getLoc(), FenceScope::Compute);
    b.replaceOpWithNewOp<LoadElementOp>(
        op, op.getType(), args.getTensor(), asI64(b, op.getLoc(), args.getIndices()[0]));
    return success();
  }
};

struct Carry : PlacedPattern<scf::ForOp> {
  using PlacedPattern::PlacedPattern;
  LogicalResult matchAndRewrite(scf::ForOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Location loc = op.getLoc();
    auto offsets = op->getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets");
    auto seeds = op->getAttrOfType<DenseI64ArrayAttr>("dsa.carry_seed_lanes");
    auto originalYield = cast<scf::YieldOp>(op.getBody()->getTerminator());
    if (placement.accumStage && placement.accumPartial && !placement.slab &&
        placement.privateRows.empty() && op->hasAttr("kir.reassociate") &&
        op.getNumResults() == 1 &&
        matchPattern(op.getLowerBound(), m_Zero()) &&
        matchPattern(op.getStep(), m_One())) {
      auto resTy = dyn_cast<RankedTensorType>(op.getResult(0).getType());
      if (resTy && resTy.getElementType().isF32()) {
        int64_t width = placement.width(op, 0);
        auto addOp = originalYield.getOperand(0).getDefiningOp<arith::AddFOp>();
        Value iterArg = op.getRegionIterArgs()[0];
        Value other = addOp && addOp->getBlock() == op.getBody() &&
                              addOp->hasOneUse() && iterArg.hasOneUse()
                          ? (addOp.getLhs() == iterArg
                                 ? addOp.getRhs()
                                 : (addOp.getRhs() == iterArg ? addOp.getLhs()
                                                              : Value{}))
                          : Value{};
        auto slice =
            other ? other.getDefiningOp<OrderedSliceRead>() : OrderedSliceRead{};
        auto viewArg =
            slice ? dyn_cast<BlockArgument>(slice.getView()) : BlockArgument{};
        func::FuncOp function = placement.fn;
        auto strides = viewArg && viewArg.getOwner() == &function.front()
                           ? placement.layout(viewArg, "block.strides")
                           : DenseI64ArrayAttr{};
        bool legalBody =
            width >= 32 && width % 32 == 0 && slice &&
            slice->getBlock() == op.getBody() && slice->hasOneUse() &&
            !placement.transferred.contains(slice.getOperation()) &&
            !slice->hasAttr("dsa.padded_lanes") && strides &&
            int64_t(slice.getAxis()) == int64_t(strides.size()) - 1 &&
            strides[slice.getAxis()] == 1 &&
            cast<MemRefType>(viewArg.getType()).getElementType().isF32();
        if (legalBody) {
          for (Operation &bodyOp : op.getBody()->without_terminator()) {
            if (&bodyOp == slice.getOperation() ||
                &bodyOp == addOp.getOperation())
              continue;
            if (hasMembers(&bodyOp)) {
              legalBody = false;
              break;
            }
            if (isMemoryEffectFree(&bodyOp) ||
                isa<LoadElementOp, scf::IfOp>(bodyOp))
              continue;
            if (auto ld = dyn_cast<memref::LoadOp>(bodyOp);
                ld && !placement.isLocal(ld.getMemref()) &&
                !placement.transferred.contains(ld.getOperation()))
              continue;
            legalBody = false;
            break;
          }
        }
        if (legalBody) {
          Value whole0 = placement.slot(b, loc, offsets[0], b.getF32Type());
          int64_t seed = seeds && seeds[0] ? seeds[0] : width;
          b.create<FenceOp>(loc, FenceScope::Compute);
          b.create<TransferOp>(loc, whole0, args.getInitArgs()[0],
                               number(b, loc, seed), false);
          b.create<FenceOp>(loc, FenceScope::Transfer);
          constexpr int64_t kChunk = 16;
          Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
          Value c1 = b.create<arith::ConstantIndexOp>(loc, 1);
          Value cStep = b.create<arith::ConstantIndexOp>(loc, kChunk);
          Value ub = args.getUpperBound();
          b.create<scf::ForOp>(
              loc, c0, ub, cStep, ValueRange{},
              [&](OpBuilder &outer, Location loc, Value start, ValueRange) {
                Value rem = outer.create<arith::SubIOp>(loc, ub, start);
                Value chunk = outer.create<arith::MinUIOp>(loc, rem, cStep);
                Value widthVal = number(outer, loc, width);
                outer.create<scf::ForOp>(
                    loc, c0, chunk, c1, ValueRange{},
                    [&](OpBuilder &inner, Location loc, Value k, ValueRange) {
                      Value curIv = inner.create<arith::AddIOp>(loc, start, k);
                      IRMapping map;
                      op.getBody()->walk([&](Operation *nested) {
                        for (Value operand : nested->getOperands())
                          if (!op.getRegion().isAncestor(
                                  operand.getParentRegion()))
                            map.map(operand, b.getRemappedValue(operand));
                      });
                      map.map(op.getInductionVar(), curIv);
                      for (Operation &bodyOp :
                           op.getBody()->without_terminator()) {
                        if (&bodyOp == slice.getOperation() ||
                            &bodyOp == addOp.getOperation())
                          continue;
                        inner.clone(bodyOp, map);
                      }
                      SmallVector<Value> sliceIndices;
                      for (Value idx : slice.getIndices())
                        sliceIndices.push_back(map.lookupOrDefault(idx));
                      Value global = placement.external(
                          inner, loc, b.getRemappedValue(slice.getView()),
                          sliceIndices, slice.getAxis());
                      Value dstRow = address(inner, loc, placement.accumStage,
                                             "private", asI64(inner, loc, k),
                                             widthVal);
                      inner.create<TransferOp>(loc, dstRow, global, widthVal,
                                               true);
                      inner.create<scf::YieldOp>(loc);
                    });
                outer.create<FenceOp>(loc, FenceScope::Transfer);
                Value isOne = outer.create<arith::CmpIOp>(
                    loc, arith::CmpIPredicate::eq, chunk, c1);
                outer.create<scf::IfOp>(
                    loc, isOne,
                    [&](OpBuilder &thenB, Location loc) {
                      emitLocalMap(thenB, *addOp, whole0, widthVal, true,
                                   ValueRange{whole0, placement.accumStage});
                      thenB.create<FenceOp>(loc, FenceScope::Compute);
                      thenB.create<scf::YieldOp>(loc);
                    },
                    [&](OpBuilder &elseB, Location loc) {
                      elseB.create<ColumnSumOp>(loc, placement.accumPartial,
                                                placement.accumStage,
                                                asI64(elseB, loc, chunk),
                                                widthVal);
                      emitLocalMap(elseB, *addOp, whole0, widthVal, true,
                                   ValueRange{whole0, placement.accumPartial});
                      elseB.create<FenceOp>(loc, FenceScope::Compute);
                      elseB.create<scf::YieldOp>(loc);
                    });
                outer.create<scf::YieldOp>(loc);
              });
          b.replaceOp(op, ValueRange{whole0});
          return success();
        }
      }
    }
    SmallVector<Value> init, whole(op.getNumResults()), temporary(op.getNumResults());
    SmallVector<int64_t> widths(op.getNumResults());
    unsigned next = 0;
    for (auto [i, result] : llvm::enumerate(op.getResults())) {
      if (auto type = dyn_cast<RankedTensorType>(result.getType())) {
        widths[i] = placement.width(op, i);
        whole[i] = placement.slot(b, loc, offsets[next++], type.getElementType());
        temporary[i] = placement.slot(b, loc, offsets[next++], type.getElementType());
        int64_t seed = seeds && seeds[i] ? seeds[i] : widths[i];
        b.create<TransferOp>(loc, whole[i], args.getInitArgs()[i],
                             number(b, loc, seed), false);
      } else {
        init.push_back(args.getInitArgs()[i]);
      }
    }
    auto loop = b.create<scf::ForOp>(loc, args.getLowerBound(), args.getUpperBound(),
                                    args.getStep(), init);
    if (!loop.getBody()->empty())
      b.eraseOp(loop.getBody()->getTerminator());
    SmallVector<Value> blockArguments{loop.getInductionVar()};
    SmallVector<Value> results;
    unsigned scalar = 0;
    for (Value buffer : whole) {
      blockArguments.push_back(buffer ? buffer : loop.getRegionIterArgs()[scalar]);
      results.push_back(buffer ? buffer : loop.getResult(scalar++));
    }
    b.inlineBlockBefore(op.getBody(), loop.getBody(), loop.getBody()->end(),
                        blockArguments);
    b.setInsertionPoint(originalYield);
    SmallVector<Value> yields;
    bool single = mode(op) == MemberMode::SingleCarry;
    for (auto [i, original] : llvm::enumerate(originalYield.getResults())) {
      Value value = b.getRemappedValue(original);
      if (Value destination = whole[i]) {
        b.create<TransferOp>(loc, single ? destination : temporary[i], value,
                             number(b, loc, widths[i]), false);
      } else {
        yields.push_back(value);
      }
    }
    if (!single)
      for (auto [i, destination] : llvm::enumerate(whole))
        if (destination)
          b.create<TransferOp>(loc, destination, temporary[i],
                               number(b, loc, widths[i]), false);
    b.replaceOpWithNewOp<scf::YieldOp>(originalYield, yields);
    b.replaceOp(op, results);
    return success();
  }
};

template <typename Access>
struct LocalAccess : PlacedPattern<Access> {
  using PlacedPattern<Access>::PlacedPattern;
  LogicalResult matchAndRewrite(Access op, typename Access::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    Location loc = op.getLoc();
    const auto &p = this->placement;
    Value ptr = args.getMemref(), index;
    if (auto stream = op->template getAttrOfType<StreamAccessAttr>("dsa.stream")) {
      if (mode(op) == MemberMode::DeferredReduction) {
        b.eraseOp(op);
        return success();
      }
      ptr = p.transferred.lookup(op);
      index = asI64(b, loc, args.getIndices()[stream.getAxis()]);
    } else if (Value row = p.privateRows.lookup(op.getMemref())) {
      ptr = row;
      index = asI64(b, loc, args.getIndices().back());
    } else if (ptr.getType() == pointer(cast<MemRefType>(ptr.getType()).getElementType(),
                                      "private")) {
      index = asI64(b, loc, args.getIndices().front());
    } else {
      auto strides = p.layout(op.getMemref(), "block.strides");
      SmallVector<Value> indices, steps;
      for (auto [coord, step] : llvm::zip_equal(args.getIndices().drop_front(),
                                               strides.asArrayRef().drop_front())) {
        indices.push_back(asI64(b, loc, coord));
        steps.push_back(number(b, loc, step));
      }
      ptr = address(b, loc, p.slab, "private", indices, steps);
      index = number(b, loc, 0);
    }
    if constexpr (std::is_same_v<Access, memref::LoadOp>)
      b.template replaceOpWithNewOp<LoadElementOp>(op, op.getType(), ptr, index);
    else
      b.template replaceOpWithNewOp<StoreElementOp>(op, ptr, index, args.getValue());
    return success();
  }
};

// The verified placement supplies each transfer's offset, repeated axis,
// width, and steps. Only the addresses depend on the current owner.
void materializeOwnerTransfers(OpBuilder &b, scf::ForOp loop, Placement &p) {
  OpBuilder::InsertionGuard guard(b);
  for (Operation &op : loop.getBody()->without_terminator()) {
    auto plan = op.getAttrOfType<StreamAccessAttr>("dsa.stream");
    if (!plan)
      continue;
    auto write = dyn_cast<memref::StoreOp>(op);
    Value base;
    SmallVector<Value> indices;
    if (auto read = dyn_cast<OrderedSliceRead>(op)) {
      base = read.getView();
      llvm::append_range(indices, read.getIndices());
      indices.insert(indices.begin() + read.getAxis(), Value{});
    } else if (write) {
      base = write.getMemref();
      llvm::append_range(indices, write.getIndices());
    } else if (auto read = dyn_cast<memref::LoadOp>(op)) {
      base = read.getMemref();
      llvm::append_range(indices, read.getIndices());
    }
    Location loc = op.getLoc();
    b.setInsertionPoint(loop);
    Type element = cast<MemRefType>(base.getType()).getElementType();
    Value local = b.create<LocalViewOp>(loc, pointer(element, "private"), p.stream,
                                       number(b, loc, plan.getOffset()));
    p.transferred[&op] = local;
    if (write)
      b.setInsertionPointAfter(loop);
    if (write && mode(&op) == MemberMode::DeferredReduction) {
      auto sum = write.getValue().getDefiningOp<OrderedLaneSum>();
      int64_t width = kir::memberExtent(p.fn, sum.getValues(), "block.shape");
      Value rows = number(b, loc, plan.getSteps()), cols = number(b, loc, width);
      Value transpose = address(b, loc, p.deferred, "private",
          number(b, loc, plan.getSteps() * width), number(b, loc, 1));
      b.create<FenceOp>(loc, FenceScope::Compute);
      b.create<TransposePanelOp>(loc, transpose, p.deferred, rows, cols);
      b.create<ColumnSumOp>(loc, local, transpose, cols, rows);
      b.create<FenceOp>(loc, FenceScope::Compute);
    }
    SmallVector<Value> coords, strides;
    auto layout = p.layout(base, "block.strides");
    for (auto [axis, coord] : llvm::enumerate(indices))
      if (coord && int64_t(axis) != plan.getAxis()) {
        coords.push_back(asI64(b, loc, coord));
        strides.push_back(number(b, loc, layout[axis]));
      }
    Value global = address(b, loc, base, "external", coords, strides);
    Value dst = write ? global : local, src = write ? local : global;
    int64_t width = plan.getWidth(), pitch = layout[plan.getAxis()];
    auto binding = op.getAttrOfType<DictionaryAttr>("dsa.access_binding");
    if (binding && binding.contains("linear_stream")) {
      b.create<TransferOp>(loc, dst, src, number(b, loc, plan.getSteps() * width), false);
    } else {
      b.create<StridedTransferOp>(loc, dst, src, number(b, loc, width),
          number(b, loc, write ? pitch : width), number(b, loc, write ? width : pitch),
          number(b, loc, plan.getSteps() - 1), false);
    }
    if (!write)
      b.create<FenceOp>(loc, FenceScope::Transfer);
  }
}

// The private window schedule contains three ordinary local strip operations
// per tap. Their target implementations are selected at the callable boundary.
void applyStrip(OpBuilder &b, Location loc, Value dst, Value lanes,
                ValueRange inputs,
                llvm::function_ref<Value(OpBuilder &, ValueRange)> scalar) {
  auto apply = b.create<LocalMapOp>(loc, dst, lanes, lanes, b.getUnitAttr(),
                                    DenseI64ArrayAttr{}, DenseI64ArrayAttr{},
                                    Value{}, inputs);
  OpBuilder::InsertionGuard guard(b);
  Block *body = b.createBlock(&apply.getBody());
  SmallVector<Value> args;
  for (Value input : inputs)
    args.push_back(body->addArgument(getElementTypeOrSelf(input), loc));
  emitLocalYield(b, loc, scalar(b, args));
}

void convolvePrivateWindow(OpBuilder &b, Location loc, const PrivateRows &plan,
                           const Placement &p, Value folded, Value samples,
                           Value products, Value lanes) {
  const auto &window = *plan.windowFold;
  Type sampleTy = getElementTypeOrSelf(window.samples.getType());
  Type weightTy = getElementTypeOrSelf(window.weights.getType());
  int64_t prefix = window.taps - 1;
  if (prefix) {
    Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(sampleTy));
    b.create<LocalFillOp>(loc, samples, number(b, loc, prefix), zero);
  }
  b.create<FenceOp>(loc, FenceScope::Compute);
  Value dst = address(b, loc, samples, "private", number(b, loc, prefix),
                      number(b, loc, 1));
  b.create<TransferOp>(loc, dst, p.privateRows.lookup(window.samples), lanes, false);
  Value zero = b.create<arith::ConstantFloatOp>(loc, APFloat(0.0f), b.getF32Type());
  b.create<LocalFillOp>(loc, folded, lanes, zero);
  b.create<FenceOp>(loc, FenceScope::All);
  b.create<scf::ForOp>(
      loc, b.create<arith::ConstantIndexOp>(loc, 0),
      b.create<arith::ConstantIndexOp>(loc, window.taps),
      b.create<arith::ConstantIndexOp>(loc, 1), ValueRange{},
      [&](OpBuilder &at, Location loc, Value tap, ValueRange) {
        Value lane = asI64(at, loc, tap);
        Value row = address(at, loc, samples, "private", lane, number(at, loc, 1));
        applyStrip(at, loc, products, lanes, row, [&](OpBuilder &scalar, ValueRange args) {
          return scalar.create<arith::ExtFOp>(loc, scalar.getF32Type(), args[0]);
        });
        Value narrow = at.create<LoadElementOp>(
            loc, weightTy, p.privateRows.lookup(window.weights), lane);
        Value weight = at.create<arith::ExtFOp>(loc, at.getF32Type(), narrow);
        applyStrip(at, loc, products, lanes, ValueRange{products, weight},
                   [&](OpBuilder &scalar, ValueRange args) {
          return scalar.create<arith::MulFOp>(loc, args[0], args[1]);
        });
        applyStrip(at, loc, folded, lanes, ValueRange{folded, products},
                   [&](OpBuilder &scalar, ValueRange args) {
          return scalar.create<arith::AddFOp>(loc, args[0], args[1]);
        });
        at.create<scf::YieldOp>(loc);
      });
  b.create<FenceOp>(loc, FenceScope::Compute);
}
} // namespace

LogicalResult materializeFragmentOwnerSchedule(
    func::FuncOp fn, const compilerinfra::TargetProfile &profile, RewriterBase &b) {
  auto &space = fn.front().front();
  auto supply = space.getAttrOfType<OwnerSupplyModeAttr>("dsa.owner_supply");
  if ((supply.getValue() != OwnerSupplyMode::Direct &&
       supply.getValue() != OwnerSupplyMode::Slab &&
       supply.getValue() != OwnerSupplyMode::Batch &&
       supply.getValue() != OwnerSupplyMode::Streamed &&
       supply.getValue() != OwnerSupplyMode::PrivateRows &&
       supply.getValue() != OwnerSupplyMode::Tickets) ||
      space.hasAttr("dsa.product_tile"))
    return success();

  auto group = space.getAttrOfType<DenseI64ArrayAttr>("dsa.key_group");
  Operation *filter = nullptr;
  if (group) {
    auto filters = keyFilters(fn->getParentOp()->getRegion(0).front());
    if (filters.size() != 1)
      return space.emitError("expected one supplied key compaction");
    filter = filters.front();
    auto &body = filter->getRegion(0).front();
    if (body.getNumArguments() != 6 || body.back().getNumOperands() != 1)
      return filter->emitError("invalid key compaction signature");
  }
  std::optional<OwnerTicketBatch> tickets;
  if (supply.getValue() == OwnerSupplyMode::Tickets) {
    tickets = ownerTicketBatch(fn, profile);
    if (!tickets)
      return space.emitError("missing verified owner tickets");
  }
  std::optional<PrivateRows> privateRows;
  if (supply.getValue() == OwnerSupplyMode::PrivateRows) {
    privateRows = readPrivateRows(fn);
    if (!privateRows)
      return space.emitError("missing placed private owner rows");
  }
  auto launch = space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch");
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto buffers = fn->getAttrOfType<DictionaryAttr>("dsa.buffers");
  auto span = space.getAttrOfType<IntegerAttr>("dsa.dispatch_span");
  auto slabBytes = space.getAttrOfType<IntegerAttr>("dsa.owner_bytes");
  auto &source = space.getRegion(0).front();
  Location loc = space.getLoc();
  b.setInsertionPoint(&space);
  auto schedule = b.create<OwnerScheduleOp>(
      loc, launch[0], launch[1], profile.services.get<LocalSupply>()->consumers,
      slabBytes.getInt(), span ? span.getInt() : 0);
  b.createBlock(&schedule.getBody());
  auto alloc = [&](StringRef name) -> Value {
    auto attr = buffers.getAs<TypeAttr>(name);
    if (!attr)
      return {};
    auto type = cast<MemRefType>(attr.getValue());
    return b.create<LocalAllocOp>(loc, pointer(type.getElementType(), "private"),
                                  type.getDimSize(1));
  };
  Placement placement{fn, alloc("members"), alloc("pool_scratch"),
                      alloc("pool_scratch"), alloc("slab"), alloc("streams"),
                      alloc("deferred"), alloc("member_scratch"),
                      alloc("accum_stage"), alloc("accum_partial"),
                      DenseMap<Value, Value>{},
                      DenseMap<Operation *, Value>{},
                      DenseMap<Operation *, SmallVector<int64_t>>{}};
  Value keyBuffer, matching, counts, bases, reserved;
  if (filter) {
    keyBuffer = alloc("keys");
    matching = alloc("matching_indices");
    b.create<TransferOp>(loc, keyBuffer, fn.getArgument(group[0]),
                         number(b, loc, group[1]), false);
    b.create<FenceOp>(loc, FenceScope::Transfer);
  }
  if (tickets) {
    keyBuffer = alloc("ticket_keys");
    reserved = alloc("ticket_values");
    counts = alloc("ticket_counts");
    bases = alloc("ticket_bases");
  }
  DenseMap<Value, Value> rowValues;
  Value folded, samples, products, rowScratch;
  if (privateRows && privateRows->lanes > 1) {
    for (Value view : privateRows->views)
      placement.privateRows[view] = alloc(
          "row_" + std::to_string(cast<BlockArgument>(view).getArgNumber()));
    if (privateRows->windowFold) {
      folded = alloc("folded");
      samples = alloc("samples");
      products = alloc("products");
    }
    if (privateRows->pointwise) {
      rowScratch = alloc("row_scratch");
      for (auto [i, v] : llvm::enumerate(privateRows->inputs))
        rowValues[v] = alloc("input_" + std::to_string(i));
      for (auto [i, v] : llvm::enumerate(privateRows->temporaries))
        rowValues[v] = alloc("temporary_" + std::to_string(i));
    }
  }
  auto cache = space.getAttrOfType<DenseI64ArrayAttr>("dsa.cached_row");
  auto pool = space.getAttrOfType<DenseI64ArrayAttr>("dsa.vector_pool");
  auto batch = readOwnerBatch(space);
  DenseMap<Value, Value> batchStorage, batchRows;
  if (batch)
    for (const auto &view : batch->views)
      batchStorage[view.value] = alloc(
          "owner_batch_" + std::to_string(cast<BlockArgument>(view.value).getArgNumber()));
  StreamBuffers stream{alloc("vector_pool"), alloc("cached_raw"), alloc("cached_f32"),
                       alloc("cached_philox"),
                       pool ? pool[1] : 0, pool ? pool[2] : 0, batchRows};
  SmallVector<scf::ForOp> strips;
  Type i64 = b.getI64Type();
  auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, bool(span));
  if (supply.getValue() == OwnerSupplyMode::Direct &&
      failed(stagePairedStripWrites(fn, space, range, *profile.services.get<LocalSupply>())))
    return failure();
  auto ownerCoordinates = [&](OpBuilder &at, Value id, IRMapping &mapping) {
    int64_t pitch = 1;
    for (unsigned i = axes.size(); i-- > 0;) {
      auto size = placement.layout(space.getOperand(i), "block.shape")[axes[i]];
      Value coord = id;
      if (pitch > 1)
        coord = llvm::isPowerOf2_64(pitch)
                    ? at.create<arith::ShRUIOp>(
                          loc, coord, number(at, loc, llvm::Log2_64(pitch))).getResult()
                    : at.create<arith::DivSIOp>(loc, coord, number(at, loc, pitch)).getResult();
      if (size == 1)
        coord = number(at, loc, 0);
      else
        coord = llvm::isPowerOf2_64(size)
                    ? at.create<arith::AndIOp>(loc, coord, number(at, loc, size - 1)).getResult()
                    : at.create<arith::RemSIOp>(loc, coord, number(at, loc, size)).getResult();
      mapping.map(source.getArgument(i), asIndex(at, loc, coord));
      pitch *= size;
    }
  };
  auto emitOwner = [&](OpBuilder &at, Value id, Value ticketBase = {}) {
    IRMapping mapping;
    ownerCoordinates(at, id, mapping);
    if (cache) {
      Value view = fn.getArgument(cache[0]);
      SmallVector<Value> coordinates;
      for (int64_t i : cache.asArrayRef().drop_front(3))
        coordinates.push_back(mapping.lookup(source.getArgument(i)));
      Value global = placement.external(at, loc, view, coordinates);
      Value count = number(at, loc, cache[1]);
      Type element = cast<MemRefType>(view.getType()).getElementType();
      if (element.isF32()) {
        at.create<TransferOp>(loc, stream.f32Cache, global, count, false);
        at.create<FenceOp>(loc, FenceScope::Transfer);
      } else {
        Value raw = batchRows.lookup(view);
        if (raw) {
          stream.rawCache = raw;
        } else {
          raw = stream.rawCache;
          if (!raw)
            raw = at.create<LocalViewOp>(loc, pointer(element, "private"), stream.pool,
                                          number(at, loc, 0));
          at.create<TransferOp>(loc, raw, global, count, false);
          at.create<FenceOp>(loc, FenceScope::Transfer);
        }
        applyStrip(at, loc, stream.f32Cache, count, raw,
                   [&](OpBuilder &scalar, ValueRange args) {
          return scalar.create<arith::ExtFOp>(loc, scalar.getF32Type(), args[0]);
        });
        at.create<FenceOp>(loc, FenceScope::Compute);
      }
    }
    Value global, elements;
    if (placement.slab) {
      Value view = fn.getArgument(0);
      global = address(at, loc, view, "external", id,
                       number(at, loc, placement.layout(view, "block.strides")[0]));
      elements = number(at, loc, cast<MemRefType>(
          buffers.getAs<TypeAttr>("slab").getValue()).getDimSize(1));
      at.create<TransferOp>(loc, placement.slab, global, elements, false);
      at.create<FenceOp>(loc, FenceScope::Transfer);
    }
    for (Operation &op : source.without_terminator()) {
      Operation *copy = at.clone(op, mapping);
      copy->walk([&](scf::ForOp loop) {
        if (loop->hasAttr("dsa.stream_tile"))
          strips.push_back(loop);
      });
    }
    if (tickets) {
      auto replace = [&](Operation *source, Value buffer) {
        Value result = mapping.lookup(source->getResult(0));
        OpBuilder::InsertionGuard guard(at);
        auto *site = result.getDefiningOp();
        at.setInsertionPoint(site);
        Value lane = asI64(at, loc, mapping.lookup(tickets->member));
        lane = at.create<arith::AddIOp>(loc, ticketBase, lane);
        Value value = at.create<LoadElementOp>(loc, result.getType(), buffer, lane);
        result.replaceAllUsesWith(value);
        site->erase();
      };
      replace(tickets->read, keyBuffer);
      replace(tickets->fetch, reserved);
    }
    if (placement.slab) {
      at.create<FenceOp>(loc, FenceScope::Compute);
      at.create<TransferOp>(loc, global, placement.slab, elements, false);
    }
  };
  auto emitPrivateRows = [&](OpBuilder &at, Value job) {
    IRMapping owner;
    Value lanes = number(at, loc, privateRows->lanes);
    auto first = at.create<arith::MulIOp>(loc, asI64(at, loc, job), lanes);
    ownerCoordinates(at, first, owner);
    auto copy = [&](Value view, bool write) {
      SmallVector<Value> coords;
      for (Value prefix : privateRows->prefixes.lookup(view))
        coords.push_back(owner.lookup(prefix));
      Value local = placement.privateRows.lookup(view);
      Value global = placement.external(at, loc, view, coords);
      auto width = placement.layout(view, "block.shape").asArrayRef().back();
      at.create<TransferOp>(loc, write ? global : local, write ? local : global,
                            number(at, loc, width), false);
    };
    for (Value view : privateRows->views)
      if (!privateRows->writes.contains(view))
        copy(view, false);
    at.create<FenceOp>(loc, FenceScope::Transfer);
    if (privateRows->windowFold)
      convolvePrivateWindow(at, loc, *privateRows, placement, folded, samples,
                            products, lanes);
    at.create<FenceOp>(loc, FenceScope::All);
    at.create<scf::ForOp>(
        loc, at.create<arith::ConstantIndexOp>(loc, 0), asIndex(at, loc, lanes),
        at.create<arith::ConstantIndexOp>(loc, 1), ValueRange{},
        [&](OpBuilder &inner, Location loc, Value lane, ValueRange) {
          owner.map(source.getArguments().back(), lane);
          Value index = asI64(inner, loc, lane);
          for (Operation &op : source.without_terminator()) {
            if (&op == privateRows->pointwise)
              break;
            if (privateRows->windowFold && &op == privateRows->windowFold->loop) {
              auto value = inner.create<LoadElementOp>(
                  loc, inner.getF32Type(), folded, index);
              owner.map(op.getResult(0), value);
            } else {
              inner.clone(op, owner);
            }
          }
          for (Value input : privateRows->inputs)
            inner.create<StoreElementOp>(loc, rowValues.lookup(input), index,
                                          owner.lookup(input));
          inner.create<scf::YieldOp>(loc);
        });
    if (privateRows->pointwise)
      at.create<FenceOp>(loc, FenceScope::All);
    for (Operation *op = privateRows->pointwise;
         op && !op->hasTrait<OpTrait::IsTerminator>(); op = op->getNextNode()) {
      if (auto store = dyn_cast<memref::StoreOp>(op)) {
        at.create<FenceOp>(loc, FenceScope::Compute);
        at.create<TransferOp>(loc, placement.privateRows.lookup(store.getMemref()),
                              rowValues.lookup(store.getValue()), lanes, false);
        at.create<FenceOp>(loc, FenceScope::Transfer);
      } else if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        rowValues[constant.getResult()] =
            at.create<arith::ConstantOp>(loc, constant.getValue());
      } else {
        SmallVector<Value> inputs;
        for (Value operand : op->getOperands()) {
          if (Value mapped = rowValues.lookup(operand)) {
            inputs.push_back(mapped);
          } else if (auto c = operand.getDefiningOp<arith::ConstantOp>()) {
            inputs.push_back(at.create<arith::ConstantOp>(loc, c.getValue()));
          }
        }
        if (auto cmp = dyn_cast<arith::CmpFOp>(op)) {
          auto apply = at.create<LocalMapOp>(
              loc, rowValues.lookup(cmp.getResult()), lanes, lanes,
              at.getUnitAttr(), DenseI64ArrayAttr{}, DenseI64ArrayAttr{},
              rowScratch, inputs);
          OpBuilder::InsertionGuard guard(at);
          Block *entry = at.createBlock(&apply.getBody());
          Value lhs = entry->addArgument(at.getF32Type(), loc);
          Value rhs = entry->addArgument(at.getF32Type(), loc);
          Value bit = at.create<arith::CmpFOp>(loc, cmp.getPredicate(), lhs,
                                               rhs, cmp.getFastmath());
          emitLocalYield(at, loc,
                         at.create<arith::ExtSIOp>(loc, at.getI32Type(), bit));
        } else if (auto sel = dyn_cast<arith::SelectOp>(op)) {
          auto apply = at.create<LocalMapOp>(
              loc, rowValues.lookup(sel.getResult()), lanes, lanes,
              at.getUnitAttr(), DenseI64ArrayAttr{}, DenseI64ArrayAttr{},
              rowScratch, inputs);
          OpBuilder::InsertionGuard guard(at);
          Block *entry = at.createBlock(&apply.getBody());
          Value mask = entry->addArgument(at.getI32Type(), loc);
          Value yes = entry->addArgument(sel.getType(), loc);
          Value no = entry->addArgument(sel.getType(), loc);
          Value bit = at.create<arith::TruncIOp>(loc, at.getI1Type(), mask);
          emitLocalYield(at, loc,
                         at.create<arith::SelectOp>(loc, bit, yes, no));
        } else {
          Value scratch = rowScratch;
          if (auto tr = dyn_cast<arith::TruncFOp>(op)) {
            if (tr.getType().isF16()) {
              scratch = Value{};
            } else if (tr.getType().isBF16()) {
              scratch = at.create<LocalViewOp>(
                  loc, pointer(at.getBF16Type(), "private"), rowScratch,
                  number(at, loc, 0));
            }
          }
          emitLocalMap(at, *op, rowValues.lookup(op->getResult(0)), lanes, true,
                       inputs, {}, scratch);
        }
      }
    }
    at.create<FenceOp>(loc, FenceScope::All);
    for (Value view : privateRows->views)
      if (privateRows->writes.contains(view))
        copy(view, true);
  };
  if (batch) {
    emitStreamBatches(b, loc, *batch, range.getId(), range.getLimit(), range.getStride(),
        batchStorage, [&](OpBuilder &at, Value id, const DenseMap<Value, Value> &rows) {
          batchRows = rows;
          emitOwner(at, id);
        });
  } else {
    b.create<scf::ForOp>(
      loc, asIndex(b, loc, range.getId()), asIndex(b, loc, range.getLimit()),
      asIndex(b, loc, range.getStride()), ValueRange{},
      [&](OpBuilder &at, Location loc, Value job, ValueRange) {
        if (filter) {
          auto &body = filter->getRegion(0).front();
          IRMapping map;
          map.map(body.getArguments(), ValueRange{keyBuffer, matching,
              asI64(at, loc, job), number(at, loc, group[1]), number(at, loc, 0),
              number(at, loc, 1)});
          for (Operation &op : body.without_terminator())
            at.clone(op, map);
          Value matches = asIndex(at, loc, map.lookup(body.back().getOperand(0)));
          at.create<scf::ForOp>(
              loc, at.create<arith::ConstantIndexOp>(loc, 0),
              at.create<arith::ConstantIndexOp>(loc, group[2]),
              at.create<arith::ConstantIndexOp>(loc, 1), ValueRange{},
              [&](OpBuilder &inner, Location loc, Value col, ValueRange) {
                IRMapping mapping;
                mapping.map(source.getArguments(), ValueRange{job, col});
                for (Operation &op : source.without_terminator()) {
                  auto copy = inner.clone(op, mapping);
                  copy->walk([&](scf::ForOp loop) {
                    if (!loop->hasAttr("dsa.key_iteration"))
                      return;
                    loop.setUpperBound(matches);
                    OpBuilder::InsertionGuard guard(inner);
                    inner.setInsertionPointToStart(loop.getBody());
                    Value index = asI64(inner, loc, loop.getInductionVar());
                    Value row = inner.create<LoadElementOp>(
                        loc, inner.getI32Type(), matching, index);
                    auto actual = asIndex(inner, loc, row);
                    loop.getInductionVar().replaceAllUsesExcept(actual,
                                                                 index.getDefiningOp());
                    loop->removeAttr("dsa.key_iteration");
                  });
                }
                inner.create<scf::YieldOp>(loc);
              });
        } else if (!placement.privateRows.empty()) {
          emitPrivateRows(at, job);
        } else if (launch[1] == 1 && !tickets) {
          emitOwner(at, asI64(at, loc, job));
        } else {
          Value count = number(at, loc, launch[1]);
          Value first = at.create<arith::MulIOp>(loc, asI64(at, loc, job), count);
          Value end = at.create<arith::AddIOp>(loc, first, count);
          end = at.create<arith::MinUIOp>(loc, end, number(at, loc, launch[0]));
          Value width;
          if (tickets) {
            width = number(at, loc, tickets->width);
            Value rows = at.create<arith::SubIOp>(loc, end, first);
            Value live = at.create<arith::MulIOp>(loc, rows, width);
            Value global = address(at, loc, tickets->keys, "external", first, width);
            at.create<TransferOp>(loc, keyBuffer, global, live, false);
            at.create<FenceOp>(loc, FenceScope::Transfer);
            Value replay = at.create<arith::ConstantIntOp>(loc, 1, 1);
            at.create<ReserveTicketBatchOp>(loc, tickets->counters, keyBuffer, counts,
                bases, reserved, rows, width, width, number(at, loc, tickets->bins), replay);
          }
          at.create<scf::ForOp>(
              loc, asIndex(at, loc, first), asIndex(at, loc, end),
              at.create<arith::ConstantIndexOp>(loc, 1), ValueRange{},
              [&](OpBuilder &inner, Location loc, Value owner, ValueRange) {
                Value ownerId = asI64(inner, loc, owner), ticketBase;
                if (tickets) {
                  Value row = inner.create<arith::SubIOp>(loc, ownerId, first);
                  ticketBase = inner.create<arith::MulIOp>(loc, row, width);
                }
                emitOwner(inner, ownerId, ticketBase);
                inner.create<scf::YieldOp>(loc);
              });
        }
        at.create<scf::YieldOp>(loc);
      });
  }
  for (scf::ForOp strip : strips)
    if (failed(materializeStreamStrip(strip, stream, b)))
      return failure();
  if (placement.stream)
    schedule.walk([&](scf::ForOp loop) { materializeOwnerTransfers(b, loop, placement); });

  // Keep the logical extents from the tensor SSA before rewriting loop
  // arguments into views of the placed carry buffers.
  schedule.walk([&](Operation *op) {
    if (op->getParentOfType<LocalMapOp>())
      return;
    auto extent = [&](Value v) { return kir::memberExtent(fn, v, "block.shape"); };
    if (auto store = dyn_cast<OrderedSliceWrite>(op)) {
      placement.widths[op] = {extent(store.getValues())};
    } else if (auto sum = dyn_cast<OrderedLaneSum>(op)) {
      placement.widths[op] = {extent(sum.getValues())};
    } else if (llvm::any_of(op->getResultTypes(), llvm::IsaPred<RankedTensorType>)) {
      auto &widths = placement.widths[op];
      for (Value result : op->getResults())
        widths.push_back(isa<RankedTensorType>(result.getType()) ? extent(result) : 0);
    }
  });
  TypeConverter converter;
  converter.addConversion([](Type type) { return type; });
  converter.addConversion([](RankedTensorType type) -> Type {
    return pointer(type.getElementType(), "private");
  });
  ConversionTarget target(*fn.getContext());
  target.addLegalOp<LocalMapOp>();
  target.markOpRecursivelyLegal<LocalMapOp>();
  target.markUnknownOpDynamicallyLegal([](Operation *op) { return !hasMembers(op); });
  target.addDynamicallyLegalOp<memref::LoadOp>([&](memref::LoadOp op) {
    return !placement.isLocal(op.getMemref()) && !placement.transferred.contains(op);
  });
  target.addDynamicallyLegalOp<memref::StoreOp>([&](memref::StoreOp op) {
    return !placement.isLocal(op.getMemref()) && !placement.transferred.contains(op);
  });
  RewritePatternSet patterns(fn.getContext());
  patterns.add<Slice<OrderedSliceRead>, Slice<OrderedSliceWrite>, Splat, Sum, Extract,
               Carry, MapFragment<arith::AddFOp>, MapFragment<arith::SubFOp>,
               MapFragment<arith::MulFOp>, MapFragment<arith::DivFOp>,
               MapFragment<arith::ExtFOp>, MapFragment<arith::TruncFOp>,
               MapFragment<arith::AddIOp>, MapFragment<arith::SIToFPOp>,
               MapFragment<math::ExpOp>, MapFragment<math::Exp2Op>,
               MapFragment<math::LogOp>, MapFragment<math::Log2Op>,
               MapFragment<math::SqrtOp>, MapFragment<math::AbsFOp>>(
      converter, fn.getContext(), placement);
  patterns.add<LocalAccess<memref::LoadOp>, LocalAccess<memref::StoreOp>>(
      converter, fn.getContext(), placement);
  if (failed(applyFullConversion(schedule.getOperation(), target, std::move(patterns))))
    return failure();
  b.eraseOp(&space);
  if (filter)
    b.eraseOp(filter);
  if (!batch && !tickets && !filter && placement.privateRows.empty())
    if (failed(optimizeScheduledOwnerTransfers(
            fn, schedule.getOperation(), stream.pool,
            *profile.services.get<LocalSupply>())))
      return failure();
  return success();
}
} // namespace intentdsl::dsa
