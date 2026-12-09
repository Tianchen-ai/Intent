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
  Value members, scratch, scalar, slab;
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
    Value slot = p.slot(b, op);
    auto padded = op->template getAttrOfType<IntegerAttr>("dsa.padded_lanes");
    int64_t width = padded ? padded.getInt() : p.width(op);
    Value lanes = number(b, loc, width);
    SmallVector<Value> inputs(args.getOperands());
    if constexpr (std::is_same_v<Map, arith::MulFOp>) {
      for (auto [i, source] : llvm::enumerate(op->getOperands()))
        if (auto splat = source.template getDefiningOp<OrderedLaneSplat>();
            splat && mode(splat) == MemberMode::BroadcastMultiplier)
          inputs[i] = b.getRemappedValue(splat.getScalar());
      if (llvm::none_of(inputs, [](Value v) { return isa<MemRefType>(v.getType()); })) {
        Value product = b.create<arith::MulFOp>(loc, inputs[0], inputs[1]);
        b.create<LocalFillOp>(loc, slot, lanes, product);
        b.replaceOp(op, slot);
        return success();
      }
    }
    emitLocalApply(b, *op, slot, lanes, width % 32 == 0, inputs);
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
struct SlabAccess : PlacedPattern<Access> {
  using PlacedPattern<Access>::PlacedPattern;
  LogicalResult matchAndRewrite(Access op, typename Access::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    Location loc = op.getLoc();
    auto strides = this->placement.layout(op.getMemref(), "block.strides");
    SmallVector<Value> indices, steps;
    for (auto [index, step] : llvm::zip_equal(args.getIndices().drop_front(),
                                             strides.asArrayRef().drop_front())) {
      indices.push_back(asI64(b, loc, index));
      steps.push_back(number(b, loc, step));
    }
    Value ptr = address(b, loc, this->placement.slab, "private", indices, steps);
    if constexpr (std::is_same_v<Access, memref::LoadOp>)
      b.template replaceOpWithNewOp<LoadElementOp>(op, op.getType(), ptr, number(b, loc, 0));
    else
      b.template replaceOpWithNewOp<StoreElementOp>(op, ptr, number(b, loc, 0), args.getValue());
    return success();
  }
};
} // namespace

LogicalResult materializeFragmentOwnerSchedule(
    func::FuncOp fn, const compilerinfra::TargetProfile &profile, RewriterBase &b) {
  auto &space = fn.front().front();
  auto supply = space.getAttrOfType<OwnerSupplyModeAttr>("dsa.owner_supply");
  if ((supply.getValue() != OwnerSupplyMode::Direct &&
       supply.getValue() != OwnerSupplyMode::Slab) ||
      space.hasAttr("dsa.product_tile") || space.hasAttr("dsa.key_group") ||
      space.hasAttr("dsa.vector_pool") || space.hasAttr("dsa.stream_scratch"))
    return success();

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
                      alloc("pool_scratch"), alloc("slab"),
                      DenseMap<Operation *, SmallVector<int64_t>>{}};
  Type i64 = b.getI64Type();
  auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, bool(span));
  auto emitOwner = [&](OpBuilder &at, Value id) {
    IRMapping mapping;
    int64_t pitch = 1;
    for (unsigned i = axes.size(); i-- > 0;) {
      auto size = placement.layout(space.getOperand(i), "block.shape")[axes[i]];
      Value coord = id;
      if (pitch > 1)
        coord = at.create<arith::DivUIOp>(loc, coord, number(at, loc, pitch));
      coord = size == 1 ? number(at, loc, 0)
                        : at.create<arith::RemUIOp>(loc, coord, number(at, loc, size)).getResult();
      mapping.map(source.getArgument(i), asIndex(at, loc, coord));
      pitch *= size;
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
    for (Operation &op : source.without_terminator())
      at.clone(op, mapping);
    if (placement.slab) {
      at.create<FenceOp>(loc, FenceScope::Compute);
      at.create<TransferOp>(loc, global, placement.slab, elements, false);
    }
  };
  b.create<scf::ForOp>(
      loc, asIndex(b, loc, range.getId()), asIndex(b, loc, range.getLimit()),
      asIndex(b, loc, range.getStride()), ValueRange{},
      [&](OpBuilder &at, Location loc, Value job, ValueRange) {
        if (launch[1] == 1) {
          emitOwner(at, asI64(at, loc, job));
        } else {
          Value count = number(at, loc, launch[1]);
          Value first = at.create<arith::MulIOp>(loc, asI64(at, loc, job), count);
          Value end = at.create<arith::AddIOp>(loc, first, count);
          end = at.create<arith::MinUIOp>(loc, end, number(at, loc, launch[0]));
          at.create<scf::ForOp>(
              loc, asIndex(at, loc, first), asIndex(at, loc, end),
              at.create<arith::ConstantIndexOp>(loc, 1), ValueRange{},
              [&](OpBuilder &inner, Location loc, Value owner, ValueRange) {
                emitOwner(inner, asI64(inner, loc, owner));
                inner.create<scf::YieldOp>(loc);
              });
        }
        at.create<scf::YieldOp>(loc);
      });

  // Keep the logical extents from the tensor SSA before rewriting loop
  // arguments into views of the placed carry buffers.
  schedule.walk([&](Operation *op) {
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
  target.markUnknownOpDynamicallyLegal([](Operation *op) { return !hasMembers(op); });
  if (placement.slab) {
    auto external = [&](Value view) { return view != fn.getArgument(0); };
    target.addDynamicallyLegalOp<memref::LoadOp>([external](memref::LoadOp op) {
      return external(op.getMemref());
    });
    target.addDynamicallyLegalOp<memref::StoreOp>([external](memref::StoreOp op) {
      return external(op.getMemref());
    });
  }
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
  if (placement.slab)
    patterns.add<SlabAccess<memref::LoadOp>, SlabAccess<memref::StoreOp>>(
        converter, fn.getContext(), placement);
  if (failed(applyFullConversion(schedule.getOperation(), target, std::move(patterns))))
    return failure();
  b.eraseOp(&space);
  return success();
}
} // namespace intentdsl::dsa
