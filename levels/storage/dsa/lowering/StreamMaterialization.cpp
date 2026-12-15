#include "StreamMaterialization.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
namespace {
Value number(OpBuilder &b, Location loc, int64_t n) {
  return b.create<arith::ConstantIntOp>(loc, n, 64);
}

Value i64(OpBuilder &b, Location loc, Value index) {
  return index.getType().isIndex()
             ? b.create<arith::IndexCastOp>(loc, b.getI64Type(), index).getResult()
             : index;
}

MemRefType pointer(Type element, StringRef space) {
  return MemRefType::get({ShapedType::kDynamic}, element, AffineMap{},
                        StringAttr::get(element.getContext(), space));
}

Value view(OpBuilder &b, Location loc, Value pool, int64_t offset, Type element) {
  return b.create<LocalViewOp>(loc, pointer(element, "private"), pool,
                               number(b, loc, offset));
}

Value startAt(OpBuilder &b, Location loc, Value buffer, Value offset) {
  Type element = cast<MemRefType>(buffer.getType()).getElementType();
  return b.create<LinearAddressOp>(loc, pointer(element, "private"), buffer,
                                    offset, number(b, loc, 1));
}

std::optional<CacheAccess> cacheAccess(Operation *op) {
  auto attr = op->getAttrOfType<CacheAccessAttr>("dsa.cached_access");
  if (attr)
    return attr.getValue();
  return std::nullopt;
}

struct Strip {
  const StreamBuffers &buffers;
  Value iv, start, lanes, scratch, scalar;
  Operation *combiner = nullptr;
  Value carry;
  scf::YieldOp momentYield;
  DenseMap<Operation *, Value> activeMasks;

  Value slot(OpBuilder &b, Operation *op, Type element) const {
    if (op->getNumResults() == 1 && op->getResult(0).getType() == element &&
        op->getResult(0).hasOneUse()) {
      auto store = dyn_cast<memref::StoreOp>(*op->getResult(0).user_begin());
      if (store && store->getBlock() == op->getBlock() &&
          store.getValue() == op->getResult(0)) {
        if (Value row = buffers.batchRows.lookup(store.getMemref()))
          return startAt(b, op->getLoc(), row, start);
      }
    }
    auto offsets = op->getAttrOfType<DenseI64ArrayAttr>("dsa.stream_offsets");
    return view(b, op->getLoc(), buffers.pool, offsets.asArrayRef().back(), element);
  }

  Value global(OpBuilder &b, Location loc, Value base, ValueRange indices) const {
    auto arg = cast<BlockArgument>(base);
    auto fn = cast<func::FuncOp>(arg.getOwner()->getParentOp());
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(
        arg.getArgNumber(), "block.strides");
    SmallVector<Value> coords, strides;
    for (auto [index, stride] : llvm::zip_equal(indices.drop_back(),
                                               shape.asArrayRef().drop_back())) {
      coords.push_back(i64(b, loc, index));
      strides.push_back(number(b, loc, stride));
    }
    coords.push_back(indices.back() == iv ? start : i64(b, loc, indices.back()));
    strides.push_back(number(b, loc, 1));
    auto element = cast<MemRefType>(base.getType()).getElementType();
    return b.create<LinearAddressOp>(loc, pointer(element, "external"), base,
                                      coords, strides);
  }
};

template <typename Op>
struct StripPattern : OpConversionPattern<Op> {
  StripPattern(MLIRContext *ctx, const Strip &strip, PatternBenefit benefit = 1)
      : OpConversionPattern<Op>(ctx, benefit), strip(strip) {}
  const Strip &strip;
};

template <typename Body>
void maskApply(OpBuilder &, Location, const Strip &, Value, ValueRange, Body);

struct ReadStrip : StripPattern<memref::LoadOp> {
  using StripPattern::StripPattern;
  LogicalResult matchAndRewrite(memref::LoadOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Location loc = op.getLoc();
    if (cacheAccess(op) == CacheAccess::ReadRow) {
      Value base = op.getType().isF32() ? strip.buffers.f32Cache
                                      : strip.buffers.rawCache;
      if (!base)
        base = strip.buffers.f32Cache;
      b.replaceOp(op, startAt(b, loc, base, strip.start));
      return success();
    }
    if (Value local = strip.buffers.batchRows.lookup(op.getMemref())) {
      b.replaceOp(op, startAt(b, loc, local, strip.start));
      return success();
    }
    Value dest = strip.slot(b, op, op.getType());
    Value src = strip.global(b, loc, args.getMemref(), args.getIndices());
    b.create<TransferOp>(loc, dest, src, strip.lanes, false);
    b.create<FenceOp>(loc, FenceScope::Transfer);
    b.replaceOp(op, dest);
    return success();
  }
};

struct WriteStrip : StripPattern<memref::StoreOp> {
  using StripPattern::StripPattern;
  LogicalResult matchAndRewrite(memref::StoreOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto loc = op.getLoc();
    Value local = strip.buffers.batchRows.lookup(op.getMemref());
    if (local) {
      auto staged = args.getValue().getDefiningOp<LinearAddressOp>();
      if (staged && staged.getBase() == local &&
          llvm::equal(staged.getCoordinates(), ValueRange{strip.start})) {
        // The producer already wrote the slice in the DMA writeback bank.
        b.eraseOp(op);
        return success();
      }
    }
    Value dst = local ? startAt(b, loc, local, strip.start)
                      : strip.global(b, loc, args.getMemref(), args.getIndices());
    b.create<FenceOp>(loc, FenceScope::Compute);
    b.create<TransferOp>(loc, dst, args.getValue(), strip.lanes, false);
    b.create<FenceOp>(loc, FenceScope::Transfer);
    b.eraseOp(op);
    return success();
  }
};

struct GeneratePhilox : StripPattern<iblock::PhiloxUniform> {
  using StripPattern::StripPattern;
  LogicalResult matchAndRewrite(iblock::PhiloxUniform op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto annotation = cacheAccess(op);
    if (annotation == CacheAccess::ReusePhilox) {
      b.replaceOp(op, startAt(b, op.getLoc(), strip.buffers.philoxCache,
                              strip.start));
      return success();
    }
    Value samples = annotation == CacheAccess::WritePhilox
                        ? startAt(b, op.getLoc(), strip.buffers.philoxCache,
                                  strip.start)
                        : strip.slot(b, op, b.getF32Type());
    Value scratch = view(b, op.getLoc(), strip.buffers.pool,
                         strip.buffers.scratchOffset, b.getI32Type());
    b.create<PhiloxStripOp>(op.getLoc(), samples, scratch, args.getKey(),
                           args.getPosition(), strip.lanes);
    b.create<FenceOp>(op.getLoc(), FenceScope::Compute);
    b.replaceOp(op, samples);
    return success();
  }
};

template <typename Map>
struct Apply : StripPattern<Map> {
  using StripPattern<Map>::StripPattern;
  LogicalResult matchAndRewrite(Map op, typename Map::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    const auto &strip = this->strip;
    auto annotation = cacheAccess(op);
    auto loc = op.getLoc();
    if constexpr (std::is_same_v<Map, arith::ExtFOp>) {
      if (auto *input = op.getIn().getDefiningOp();
          input && cacheAccess(input) == CacheAccess::ReadRow) {
        b.replaceOp(op, startAt(b, loc, strip.buffers.f32Cache, strip.start));
        return success();
      }
    }
    if (annotation == CacheAccess::ReuseExp || annotation == CacheAccess::ReuseShift) {
      // The cache binding proves that the shift's uses are all replaced by
      // cached exponential reads in this pass over the row.
      b.replaceOp(op, startAt(b, loc, strip.buffers.f32Cache, strip.start));
      return success();
    }
    Type elem = op.getType();
    Value output = annotation == CacheAccess::WriteExp
                       ? startAt(b, loc, strip.buffers.f32Cache, strip.start)
                       : strip.slot(b, op, elem);
    Value scratch;
    if (isa<math::ExpOp, math::Exp2Op, math::LogOp, math::Log2Op, math::SqrtOp,
            arith::DivFOp>(*op))
      scratch = strip.scratch;
    else if (elem.isBF16())
      scratch = view(b, loc, strip.buffers.pool, strip.buffers.scratchOffset, elem);
    SmallVector<Value> inputs(args.getOperands());
    if constexpr (std::is_same_v<Map, math::LogOp>) {
      if (Value active = strip.activeMasks.lookup(op)) {
        auto offsets = op->template getAttrOfType<DenseI64ArrayAttr>("dsa.stream_offsets");
        Value safe = view(b, loc, strip.buffers.pool, offsets.asArrayRef().front(), elem);
        Value mask = b.getRemappedValue(active);
        Value one = b.create<arith::ConstantFloatOp>(loc, APFloat(1.0f), b.getF32Type());
        maskApply(b, loc, strip, safe, ValueRange{mask, inputs.front(), one},
                  [&](ValueRange values) -> Value {
          Value bit = b.create<arith::TruncIOp>(loc, b.getI1Type(), values[0]);
          return b.create<arith::SelectOp>(loc, bit, values[1], values[2]);
        });
        inputs.front() = safe;
      }
    }
    emitLocalMap(b, *op, output, strip.lanes, true, inputs, {}, scratch);
    b.replaceOp(op, output);
    return success();
  }
};

template <typename Combiner>
struct Reduce : StripPattern<Combiner> {
  using StripPattern<Combiner>::StripPattern;
  LogicalResult matchAndRewrite(Combiner op, typename Combiner::Adaptor args,
                                ConversionPatternRewriter &b) const override {
    const auto &strip = this->strip;
    if (op != strip.combiner)
      return failure();
    auto loc = op.getLoc();
    unsigned carryOperand = op.getLhs() == strip.carry ? 0 : 1;
    Value input = args.getOperands()[1 - carryOperand];
    emitPanelReduction(b, *op, strip.scalar, strip.scratch, input,
                       number(b, loc, 1), strip.lanes, strip.lanes,
                       {}, carryOperand);
    Value total = b.create<LoadElementOp>(loc, b.getF32Type(), strip.scalar,
                                          number(b, loc, 0));
    b.replaceOpWithNewOp<Combiner>(op, strip.carry, total, op.getFastmathAttr());
    return success();
  }
};

template <typename Body>
void maskApply(OpBuilder &b, Location loc, const Strip &strip,
               Value dst, ValueRange inputs, Body body) {
  auto apply = b.create<LocalMapOp>(loc, dst, strip.lanes, strip.lanes,
      b.getUnitAttr(), DenseI64ArrayAttr{}, DenseI64ArrayAttr{}, strip.scratch, inputs);
  OpBuilder::InsertionGuard guard(b);
  Block *entry = b.createBlock(&apply.getBody());
  SmallVector<Value> args;
  for (Value input : inputs)
    args.push_back(entry->addArgument(getElementTypeOrSelf(input), loc));
  emitLocalYield(b, loc, body(args));
}

struct Compare : StripPattern<arith::CmpFOp> {
  using StripPattern::StripPattern;
  LogicalResult matchAndRewrite(arith::CmpFOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Location loc = op.getLoc();
    Value dst = strip.slot(b, op, b.getI32Type());
    maskApply(b, loc, strip, dst, args.getOperands(), [&](ValueRange values) -> Value {
      Value cmp = b.create<arith::CmpFOp>(loc, op.getPredicate(), values[0],
                                          values[1], op.getFastmath());
      return b.create<arith::ExtSIOp>(loc, b.getI32Type(), cmp);
    });
    b.replaceOp(op, dst);
    return success();
  }
};

template <typename CastOp>
struct IndexRamp : StripPattern<CastOp> {
  using StripPattern<CastOp>::StripPattern;
  LogicalResult matchAndRewrite(CastOp op, typename CastOp::Adaptor,
                                ConversionPatternRewriter &b) const override {
    if (!op->hasAttr("dsa.stream_offsets") || !op.getType().isInteger(32))
      return failure();
    const auto &strip = this->strip;
    Location loc = op.getLoc();
    Value base = strip.start;
    if (op.getIn() != strip.iv) {
      auto add = op.getIn().template getDefiningOp<arith::AddIOp>();
      if (!add || (add.getLhs() != strip.iv && add.getRhs() != strip.iv))
        return failure();
      Value outer = add.getLhs() == strip.iv ? add.getRhs() : add.getLhs();
      base = b.create<arith::AddIOp>(loc, i64(b, loc, b.getRemappedValue(outer)),
                                     strip.start);
    }
    Value dst = strip.slot(b, op, b.getI32Type());
    b.create<MemberRampOp>(loc, dst, base, strip.lanes);
    b.create<FenceOp>(loc, FenceScope::Compute);
    b.replaceOp(op, dst);
    return success();
  }
};

struct Select : StripPattern<arith::SelectOp> {
  using StripPattern::StripPattern;
  LogicalResult matchAndRewrite(arith::SelectOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Location loc = op.getLoc();
    Type elem = op.getType();
    Value dst = strip.slot(b, op, elem);
    if (isa<MemRefType>(args.getCondition().getType())) {
      if (elem.isF16() || elem.isBF16()) {
        auto offsets =
            op->getAttrOfType<DenseI64ArrayAttr>("dsa.stream_offsets");
        unsigned nextSlot = 0;
        auto widenArm = [&](Value arm) -> Value {
          if (!isa<MemRefType>(arm.getType()))
            return b.create<arith::ExtFOp>(loc, b.getF32Type(), arm);
          Value wide = view(b, loc, strip.buffers.pool, offsets[nextSlot++],
                            b.getF32Type());
          auto extMap = b.create<LocalMapOp>(
              loc, wide, strip.lanes, strip.lanes, b.getUnitAttr(),
              DenseI64ArrayAttr{}, DenseI64ArrayAttr{}, Value{},
              ValueRange{arm});
          {
            OpBuilder::InsertionGuard g(b);
            Block *entry = b.createBlock(&extMap.getBody());
            Value in = entry->addArgument(elem, loc);
            emitLocalYield(b, loc,
                           b.create<arith::ExtFOp>(loc, b.getF32Type(), in));
          }
          return wide;
        };
        Value yesF32 = widenArm(args.getTrueValue());
        Value noF32 = widenArm(args.getFalseValue());
        Value selF32 = view(b, loc, strip.buffers.pool, offsets[nextSlot++],
                            b.getF32Type());
        maskApply(b, loc, strip, selF32,
                  ValueRange{args.getCondition(), yesF32, noF32},
                  [&](ValueRange values) -> Value {
                    Value mask =
                        b.create<arith::TruncIOp>(loc, b.getI1Type(), values[0]);
                    return b.create<arith::SelectOp>(loc, mask, values[1],
                                                     values[2]);
                  });
        Value narrowScratch;
        if (elem.isBF16())
          narrowScratch = view(b, loc, strip.buffers.pool,
                               strip.buffers.scratchOffset, elem);
        auto trMap = b.create<LocalMapOp>(
            loc, dst, strip.lanes, strip.lanes, b.getUnitAttr(),
            DenseI64ArrayAttr{}, DenseI64ArrayAttr{}, narrowScratch,
            ValueRange{selF32});
        {
          OpBuilder::InsertionGuard g(b);
          Block *entry = b.createBlock(&trMap.getBody());
          Value in = entry->addArgument(b.getF32Type(), loc);
          emitLocalYield(b, loc, b.create<arith::TruncFOp>(loc, elem, in));
        }
        b.replaceOp(op, dst);
        return success();
      }
      maskApply(b, loc, strip, dst, args.getOperands(), [&](ValueRange values) -> Value {
        Value mask = b.create<arith::TruncIOp>(loc, b.getI1Type(), values[0]);
        return b.create<arith::SelectOp>(loc, mask, values[1], values[2]);
      });
    } else {
      auto cmp = op.getCondition().getDefiningOp<arith::CmpIOp>();
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::eq ||
          (cmp.getLhs() != strip.iv && cmp.getRhs() != strip.iv))
        return b.notifyMatchFailure(op, "expected a placed mask or a single selected lane");
      Value index = cmp.getLhs() == strip.iv ? cmp.getRhs() : cmp.getLhs();
      index = b.getRemappedValue(index);
      b.create<LocalFillOp>(loc, dst, strip.lanes, args.getFalseValue());
      Value relative = b.create<arith::SubIOp>(loc, i64(b, loc, index), strip.start);
      Value present = b.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::ult, relative, strip.lanes);
      b.create<scf::IfOp>(loc, present, [&](OpBuilder &at, Location loc) {
        at.create<FenceOp>(loc, FenceScope::All);
        at.create<StoreElementOp>(loc, dst, relative, args.getTrueValue());
        at.create<FenceOp>(loc, FenceScope::All);
        at.create<scf::YieldOp>(loc);
      });
    }
    b.replaceOp(op, dst);
    return success();
  }
};

struct AdjustMember : StripPattern<scf::IfOp> {
  using StripPattern::StripPattern;
  LogicalResult matchAndRewrite(scf::IfOp op, OpAdaptor,
                                ConversionPatternRewriter &b) const override {
    auto cmp = op.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::eq ||
        (cmp.getLhs() != strip.iv && cmp.getRhs() != strip.iv))
      return b.notifyMatchFailure(op, "expected a single selected member");
    auto loc = op.getLoc();
    Value base = op.elseYield().getOperand(0);
    Value output = b.getRemappedValue(base);
    if (op->hasAttr("dsa.stream_offsets")) {
      Value copy = strip.slot(b, op, b.getF32Type());
      b.create<FenceOp>(loc, FenceScope::Compute);
      b.create<TransferOp>(loc, copy, output, strip.lanes, false);
      b.create<FenceOp>(loc, FenceScope::Transfer);
      output = copy;
    }
    Value index = cmp.getLhs() == strip.iv ? cmp.getRhs() : cmp.getLhs();
    index = i64(b, loc, b.getRemappedValue(index));
    Value high = b.create<arith::ShRUIOp>(loc, index, number(b, loc, 32));
    auto narrow = [&](Value value) -> Value {
      return b.create<arith::TruncIOp>(loc, b.getI32Type(), value);
    };
    Value low = narrow(index), first = narrow(strip.start);
    Value end = b.create<arith::AddIOp>(loc, first, narrow(strip.lanes));
    Value zero = b.create<arith::ConstantIntOp>(loc, 0, 32);
    using P = arith::CmpIPredicate;
    Value highZero = b.create<arith::CmpIOp>(loc, P::eq, narrow(high), zero);
    Value ge = b.create<arith::CmpIOp>(loc, P::sge, low, first);
    Value lt = b.create<arith::CmpIOp>(loc, P::slt, low, end);
    Value inside = b.create<arith::AndIOp>(
        loc, highZero, b.create<arith::AndIOp>(loc, ge, lt));
    b.create<scf::IfOp>(loc, inside, [&](OpBuilder &at, Location loc) {
      at.create<FenceOp>(loc, FenceScope::All);
      Value relative = at.create<arith::SubIOp>(loc, low, first);
      Value lane = at.create<arith::ExtUIOp>(loc, at.getI64Type(), relative);
      Value previous = at.create<LoadElementOp>(loc, at.getF32Type(), output, lane);
      IRMapping map;
      map.map(base, previous);
      for (Operation &site : op.thenBlock()->without_terminator())
        at.clone(site, map);
      at.create<StoreElementOp>(loc, output, lane, map.lookup(op.thenYield().getOperand(0)));
      at.create<FenceOp>(loc, FenceScope::All);
      at.create<scf::YieldOp>(loc);
    });
    b.replaceOp(op, output);
    return success();
  }
};

// Placement admits pure FP32 arms for a lane predicate. Materialize those
// arms in the strip and retain the guarded value selection as SSA.
void materializeMaskedBranches(scf::ForOp loop, RewriterBase &b,
                               DenseMap<Operation *, Value> &activeMasks) {
  auto branches = llvm::to_vector(loop.getBody()->getOps<scf::IfOp>());
  for (auto branch : branches) {
    auto cmp = branch.getCondition().getDefiningOp<arith::CmpFOp>();
    if (!cmp)
      continue;
    b.setInsertionPoint(branch);
    auto arm = [&](Block *region, bool guarded) {
      IRMapping map;
      for (Operation &op : region->without_terminator()) {
        auto *copy = b.clone(op, map);
        if (guarded && isa<math::LogOp>(copy))
          activeMasks[copy] = branch.getCondition();
      }
      return map.lookupOrDefault(cast<scf::YieldOp>(region->back()).getOperand(0));
    };
    Value yes = arm(branch.thenBlock(), true);
    Value no = arm(branch.elseBlock(), false);
    auto select = b.create<arith::SelectOp>(branch.getLoc(), branch.getCondition(), yes, no);
    select->setAttr("dsa.stream_offsets", branch->getAttr("dsa.stream_offsets"));
    b.replaceOp(branch, select.getResult());
  }
}

struct MergeMoments : StripPattern<scf::YieldOp> {
  using StripPattern::StripPattern;
  LogicalResult matchAndRewrite(scf::YieldOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    if (op != strip.momentYield)
      return failure();
    Location loc = op.getLoc();
    Value input = args.getResults().front();
    if (!isa<MemRefType>(input.getType()))
      return b.notifyMatchFailure(op, "expected a placed sample strip");
    Type summary = strip.carry.getType();
    Value part = b.create<MomentStripOp>(loc, summary, input, strip.scratch, strip.lanes);
    Value merged = b.create<MomentMergeOp>(loc, summary, strip.carry, part);
    b.replaceOpWithNewOp<scf::YieldOp>(op, merged);
    return success();
  }
};
} // namespace

void emitStreamBatches(
    OpBuilder &b, Location loc, const OwnerBatch &plan, Value participant,
    Value end, Value stride, const DenseMap<Value, Value> &storage,
    llvm::function_ref<void(OpBuilder &, Value, const DenseMap<Value, Value> &)> body) {
  auto constant = [&](int64_t n) { return number(b, loc, n); };
  auto add = [&](Value lhs, Value rhs) -> Value {
    return b.create<arith::AddIOp>(loc, lhs, rhs);
  };
  auto multiply = [&](Value lhs, int64_t rhs) -> Value {
    return b.create<arith::MulIOp>(loc, lhs, constant(rhs));
  };
  auto live = [&](Value first) -> Value {
    Value remaining = b.create<arith::SubIOp>(loc, constant(plan.owners), first);
    return b.create<arith::MinSIOp>(loc, remaining, constant(plan.batch));
  };
  auto available = [&](Value batch) -> Value {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, batch, end);
  };
  auto loop = [&](Value lb, Value ub, Value step, auto body) {
    auto index = [&](Value v) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
    };
    b.create<scf::ForOp>(loc, index(lb), index(ub), index(step), ValueRange{},
        [&](OpBuilder &at, Location loc, Value iv, ValueRange) {
          OpBuilder::InsertionGuard guard(b);
          b.restoreInsertionPoint(at.saveInsertionPoint());
          body(i64(b, loc, iv));
          b.create<scf::YieldOp>(loc);
        });
  };
  auto guard = [&](Value condition, auto body) {
    b.create<scf::IfOp>(loc, condition, [&](OpBuilder &at, Location loc) {
      OpBuilder::InsertionGuard insertion(b);
      b.restoreInsertionPoint(at.saveInsertionPoint());
      body();
      b.create<scf::YieldOp>(loc);
    });
  };
  auto slot = [&](const OwnerBatch::View &view, Value bank, Value row) -> Value {
    Value base = storage.lookup(view.value);
    if (view.invariant && plan.shared)
      return base;
    Value slot = view.invariant ? bank : add(multiply(bank, plan.batch), row);
    return startAt(b, loc, base, multiply(slot, view.width));
  };
  bool pipelined = plan.depth == 2;
  auto transfer = [&](Value job, Value bank, bool write) {
    Value first = multiply(job, plan.batch), rows = live(first);
    for (const auto &view : plan.views) {
      if (view.output != write || (view.invariant && plan.shared))
        continue;
      Value local = slot(view, bank, constant(0));
      Value global = view.value;
      if (!view.invariant) {
        Type element = cast<MemRefType>(global.getType()).getElementType();
        global = b.create<LinearAddressOp>(loc, pointer(element, "external"),
                                           global, first, constant(view.width));
      }
      Value count = view.invariant ? constant(view.width) : multiply(rows, view.width);
      b.create<TransferOp>(loc, write ? global : local, write ? local : global,
                            count, pipelined);
    }
  };
  guard(available(participant), [&] {
    for (const auto &view : plan.views)
      if (view.invariant && plan.shared)
        b.create<TransferOp>(loc, storage.lookup(view.value), view.value,
                              constant(view.width), pipelined);
    if (pipelined)
      transfer(participant, constant(0), false);
    loop(participant, end, stride, [&](Value job) {
      Value bank = constant(0);
      if (pipelined) {
        Value delta = b.create<arith::SubIOp>(loc, job, participant);
        Value iteration = b.create<arith::DivSIOp>(loc, delta, stride);
        bank = b.create<arith::AndIOp>(loc, iteration, constant(1));
        b.create<FenceOp>(loc, FenceScope::Transfer);
        Value next = add(job, stride);
        guard(available(next), [&] {
          Value other = b.create<arith::XOrIOp>(loc, bank, constant(1));
          transfer(next, other, false);
        });
      } else {
        transfer(job, bank, false);
        b.create<FenceOp>(loc, FenceScope::Transfer);
      }
      Value first = multiply(job, plan.batch);
      loop(constant(0), live(first), constant(1), [&](Value row) {
        DenseMap<Value, Value> views;
        for (const auto &view : plan.views)
          views[view.value] = slot(view, bank, row);
        body(b, add(first, row), views);
      });
      b.create<FenceOp>(loc, FenceScope::Compute);
      transfer(job, bank, true);
    });
    b.create<FenceOp>(loc, FenceScope::Transfer);
  });
}

LogicalResult materializeStreamStrip(scf::ForOp loop, const StreamBuffers &buffers,
                                     RewriterBase &b) {
  auto tile = loop->getAttrOfType<StreamTileAttr>("dsa.stream_tile");
  if (!tile)
    return loop.emitOpError("missing stream strip placement");
  auto loc = loop.getLoc();
  b.setInsertionPoint(loop);
  Value scratch = view(b, loc, buffers.pool, buffers.scratchOffset, b.getF32Type());
  Value scalar = view(b, loc, buffers.pool, buffers.scalarOffset, b.getF32Type());
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  Operation *combiner = loop.getNumResults() == 1
                            ? yield.getOperand(0).getDefiningOp()
                            : nullptr;
  if (cacheAccess(loop) == CacheAccess::ReduceRow) {
    Value initial = loop.getInitArgs()[0];
    unsigned carry = combiner->getOperand(0) == loop.getRegionIterArgs()[0] ? 0 : 1;
    Value count = number(b, loc, tile.getExtent());
    emitPanelReduction(b, *combiner, scalar, scratch, buffers.f32Cache,
                       number(b, loc, 1), count, count, {}, carry);
    Value total = b.create<LoadElementOp>(loc, b.getF32Type(), scalar, number(b, loc, 0));
    IRMapping args;
    args.map(combiner->getOperand(carry), initial);
    args.map(combiner->getOperand(1 - carry), total);
    b.replaceOp(loop, b.clone(*combiner, args)->getResult(0));
    return success();
  }

  auto ubConst = getConstantIntValue(loop.getUpperBound());
  bool zeroLb = matchPattern(loop.getLowerBound(), m_Zero());
  bool singleTrip = zeroLb && ubConst && *ubConst == tile.getExtent() &&
                    *ubConst > 0 && tile.getChunk() >= *ubConst;
  bool fullChunks = zeroLb && ubConst && *ubConst > 0 &&
                    tile.getChunk() > 0 && *ubConst % tile.getChunk() == 0;
  auto step = b.create<arith::ConstantIndexOp>(loc, tile.getChunk());
  auto moments = block::momentTerms(loop);
  SmallVector<Value> init(loop.getInitArgs());
  if (!moments.empty()) {
    auto type = b.getTupleType({b.getI32Type(), b.getF32Type(), b.getF32Type()});
    init = {b.create<MomentIdentityOp>(loc, type).getResult()};
  }
  auto stripLoop = b.create<scf::ForOp>(loc, loop.getLowerBound(), loop.getUpperBound(),
                                         step, init);
  if (!stripLoop.getBody()->empty())
    b.eraseOp(stripLoop.getBody()->getTerminator());
  b.setInsertionPointToStart(stripLoop.getBody());
  Value iv = stripLoop.getInductionVar();
  Value start = singleTrip ? number(b, loc, 0) : i64(b, loc, iv);
  Value lanes;
  if (singleTrip) {
    lanes = number(b, loc, *ubConst);
  } else if (fullChunks) {
    lanes = number(b, loc, tile.getChunk());
  } else {
    Value remaining = b.create<arith::SubIOp>(loc, loop.getUpperBound(), iv);
    Value live = b.create<arith::MinUIOp>(loc, remaining, step);
    lanes = i64(b, loc, live);
  }
  IRMapping mapping;
  scf::YieldOp momentYield;
  if (moments.empty()) {
    mapping.map(loop.getBody()->getArguments(), stripLoop.getBody()->getArguments());
    for (Operation &op : *loop.getBody())
      b.clone(op, mapping);
  } else {
    mapping.map(loop.getInductionVar(), iv);
    for (Operation *op : moments)
      b.clone(*op, mapping);
    Value sample = mapping.lookupOrDefault(block::momentSample(*loop.getBody()));
    momentYield = b.create<scf::YieldOp>(loc, sample);
  }
  DenseMap<Operation *, Value> masks;
  materializeMaskedBranches(stripLoop, b, masks);
  Strip strip{buffers, iv, start, lanes, scratch, scalar,
              combiner ? mapping.lookup(combiner) : nullptr,
              combiner || momentYield ? stripLoop.getRegionIterArgs()[0] : Value{},
              momentYield, std::move(masks)};
  ConversionTarget target(*b.getContext());
  target.markUnknownOpDynamicallyLegal([&](Operation *op) {
    if (op == strip.combiner || op == strip.momentYield ||
        op->hasAttr("dsa.stream_offsets") ||
        isa<memref::StoreOp>(op) || (isa<scf::IfOp>(op) && op->getNumResults()))
      return false;
    if (auto access = cacheAccess(op); access && !isa<scf::ForOp>(op))
      return false;
    if (auto cast = dyn_cast<arith::ExtFOp>(op))
      if (auto *input = cast.getIn().getDefiningOp();
          input && cacheAccess(input) == CacheAccess::ReadRow)
        return false;
    return true;
  });
  RewritePatternSet patterns(b.getContext());
  patterns.add<ReadStrip, WriteStrip, GeneratePhilox, Compare, Select,
               IndexRamp<arith::IndexCastOp>, IndexRamp<arith::IndexCastUIOp>,
               Apply<arith::AddIOp>, Apply<arith::SubIOp>, Apply<arith::MulIOp>,
               Apply<arith::AndIOp>, Apply<arith::XOrIOp>,
               Apply<arith::ShRSIOp>, Apply<arith::ShLIOp>,
               Apply<arith::SIToFPOp>, Apply<arith::AddFOp>,
               Apply<arith::SubFOp>, Apply<arith::MulFOp>, Apply<arith::DivFOp>,
               Apply<arith::NegFOp>, Apply<arith::ExtFOp>,
               Apply<arith::TruncFOp>, Apply<math::AbsFOp>, Apply<math::ExpOp>,
               Apply<math::Exp2Op>, Apply<math::LogOp>, Apply<math::Log2Op>,
               Apply<math::SqrtOp>>(b.getContext(), strip);
  patterns.add<Reduce<arith::AddFOp>, Reduce<arith::MaxNumFOp>>(
      b.getContext(), strip, 2);
  patterns.add<MergeMoments, AdjustMember>(b.getContext(), strip);
  if (failed(applyFullConversion(stripLoop.getOperation(), target, std::move(patterns))))
    return failure();
  bool erased;
  do {
    erased = false;
    for (Operation &dead :
         llvm::make_early_inc_range(stripLoop.getBody()->without_terminator())) {
      if (isOpTriviallyDead(&dead)) {
        b.eraseOp(&dead);
        erased = true;
      }
    }
  } while (erased);
  SmallVector<Value> stripResults;
  if (singleTrip) {
    iv.replaceAllUsesWith(loop.getLowerBound());
    for (auto [arg, val] : llvm::zip_equal(stripLoop.getRegionIterArgs(), init))
      arg.replaceAllUsesWith(val);
    for (Operation &inst :
         llvm::make_early_inc_range(stripLoop.getBody()->without_terminator())) {
      std::optional<int64_t> folded;
      if (auto ic = dyn_cast<arith::IndexCastOp>(inst)) {
        folded = getConstantIntValue(ic.getIn());
      } else if (auto icu = dyn_cast<arith::IndexCastUIOp>(inst)) {
        folded = getConstantIntValue(icu.getIn());
      } else if (auto add = dyn_cast<arith::AddIOp>(inst)) {
        if (auto l = getConstantIntValue(add.getLhs()))
          if (auto r = getConstantIntValue(add.getRhs()))
            folded = *l + *r;
      } else if (auto sub = dyn_cast<arith::SubIOp>(inst)) {
        if (auto l = getConstantIntValue(sub.getLhs()))
          if (auto r = getConstantIntValue(sub.getRhs()))
            folded = *l - *r;
      } else if (auto mul = dyn_cast<arith::MulIOp>(inst)) {
        if (auto l = getConstantIntValue(mul.getLhs()))
          if (auto r = getConstantIntValue(mul.getRhs()))
            folded = *l * *r;
      }
      if (folded && (inst.getResult(0).getType().isIndex() ||
                     inst.getResult(0).getType().isInteger(64))) {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPoint(&inst);
        Value repl = inst.getResult(0).getType().isIndex()
                         ? b.create<arith::ConstantIndexOp>(inst.getLoc(), *folded)
                               .getResult()
                         : b.create<arith::ConstantIntOp>(inst.getLoc(), *folded, 64)
                               .getResult();
        inst.getResult(0).replaceAllUsesWith(repl);
        b.eraseOp(&inst);
      }
    }
    auto stripYield = cast<scf::YieldOp>(stripLoop.getBody()->getTerminator());
    stripResults.assign(stripYield.operand_begin(), stripYield.operand_end());
    b.eraseOp(stripYield);
    stripLoop->getBlock()->getOperations().splice(
        Block::iterator(stripLoop), stripLoop.getBody()->getOperations());
    b.eraseOp(stripLoop);
  } else {
    stripResults.assign(stripLoop.result_begin(), stripLoop.result_end());
  }
  b.setInsertionPoint(loop);
  if (cacheAccess(loop) == CacheAccess::PublishExp)
    b.create<FenceOp>(loc, FenceScope::Compute);
  if (moments.empty()) {
    b.replaceOp(loop, stripResults);
  } else {
    SmallVector<Value> results;
    for (auto [position, type] : llvm::enumerate(loop.getResultTypes()))
      results.push_back(b.create<MomentFieldOp>(
          loc, type, stripResults[0], b.getI64IntegerAttr(position)));
    b.replaceOp(loop, results);
  }
  return success();
}
} // namespace intentdsl::dsa
