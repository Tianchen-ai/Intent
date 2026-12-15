#include "compilerinfra/Contract.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include <numeric>

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
namespace {
struct View {
  Value base;
  DenseI64ArrayAttr strides;
};

bool hasDisjointOwnerOffsets(ArrayRef<int64_t> shape,
                             ArrayRef<int64_t> strides) {
  SmallVector<std::pair<int64_t, int64_t>> axes;
  for (auto [dim, stride] : llvm::zip(shape, strides)) {
    if (dim <= 0 || stride <= 0)
      return false;
    if (dim > 1)
      axes.emplace_back(stride, dim);
  }
  llvm::sort(axes, [](auto a, auto b) { return a.first < b.first; });
  int64_t span = 1;
  for (auto [stride, dim] : axes) {
    if (stride < span)
      return false;
    int64_t delta = 0;
    if (llvm::MulOverflow(dim - 1, stride, delta) ||
        llvm::AddOverflow(span, delta, span))
      return false;
  }
  return true;
}

bool canStepVectorize(Operation &op, const llvm::DenseSet<Value> &scalars) {
  if (op.getNumResults() != 1)
    return false;
  Type out = op.getResult(0).getType();
  auto isPanel = [&](Value v) { return !scalars.contains(v); };
  if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp>(op))
    return out.isF32() &&
           llvm::all_of(op.getOperands(), [](Value v) { return v.getType().isF32(); }) &&
           (isPanel(op.getOperand(0)) || isPanel(op.getOperand(1)));
  if (isa<arith::MinimumFOp>(op))
    return out.isF32() && op.getOperand(0).getType().isF32() &&
           op.getOperand(1).getType().isF32() &&
           (isPanel(op.getOperand(0)) != isPanel(op.getOperand(1)));
  if (isa<math::SqrtOp, math::ExpOp, math::Exp2Op, math::LogOp>(op))
    return out.isF32() && op.getOperand(0).getType().isF32() &&
           isPanel(op.getOperand(0));
  if (isa<arith::ExtFOp>(op)) {
    Type in = op.getOperand(0).getType();
    return out.isF32() && (in.isF16() || in.isBF16()) &&
           isPanel(op.getOperand(0));
  }
  if (isa<arith::TruncFOp>(op))
    return (out.isF16() || out.isBF16()) && op.getOperand(0).getType().isF32() &&
           isPanel(op.getOperand(0));
  if (isa<arith::SIToFPOp>(op))
    return out.isF32() && op.getOperand(0).getType().isInteger(32) &&
           isPanel(op.getOperand(0));
  if (isa<arith::AddIOp>(op))
    return out.isInteger(32) && isPanel(op.getOperand(0)) &&
           isPanel(op.getOperand(1));
  if (isa<arith::AndIOp>(op))
    return out.isInteger(32) &&
           (isPanel(op.getOperand(0)) != isPanel(op.getOperand(1)));
  if (isa<arith::ShRSIOp, arith::SubIOp>(op))
    return out.isInteger(32) && isPanel(op.getOperand(0)) &&
           !isPanel(op.getOperand(1));
  return false;
}

int64_t f32ScratchTilesFor(Operation &op,
                           const compilerinfra::TargetProfile &profile) {
  if (isa<math::ExpOp, math::Exp2Op, math::LogOp, arith::MinimumFOp>(op))
    return 1;
  if (isa<math::SqrtOp>(op)) {
    if (compilerinfra::hasFastMath(&op, arith::FastMathFlags::afn,
                                   profile.numerical) &&
        compilerinfra::allowsSubnormalFlush(&op, profile.numerical) &&
        !profile.checkImplementation("exits/bangc::approximate-sqrt"))
      return 0;
    return 6;
  }
  if (isa<arith::DivFOp>(op)) {
    if (compilerinfra::hasFastMath(&op, arith::FastMathFlags::arcp,
                                   profile.numerical)) {
      if (compilerinfra::allowsSubnormalFlush(&op, profile.numerical) &&
          !profile.checkImplementation("exits/bangc::reciprocal-product"))
        return 1;
      if (!profile.checkImplementation(
              "exits/bangc::guarded-reciprocal-product"))
        return 5;
    }
    return 6;
  }
  return 0;
}
} // namespace

LogicalResult materializePointwiseOwnerSchedule(
    func::FuncOp fn, const compilerinfra::TargetProfile &profile,
    RewriterBase &b) {
  auto &space = fn.front().front();
  auto &owner = space.getRegion(0).front();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto *caps = profile.services.get<LocalSupply>();
  if (!caps || caps->alignment <= 0 || !axes || axes.empty())
    return success();

  DenseI64ArrayAttr shape;
  auto view = [&](Value base) -> std::optional<View> {
    auto ptr = dyn_cast<BlockArgument>(base);
    if (!ptr || ptr.getOwner() != &fn.front())
      return {};
    auto argShape =
        fn.getArgAttrOfType<DenseI64ArrayAttr>(ptr.getArgNumber(), "block.shape");
    if (!argShape)
      return {};
    if (!shape) {
      if (argShape.size() != axes.size() ||
          !llvm::all_of(llvm::enumerate(axes.asArrayRef()),
                        [](auto entry) {
                          return int64_t(entry.index()) == entry.value();
                        }) ||
          llvm::any_of(argShape.asArrayRef(), [](int64_t n) { return n <= 0; }))
        return {};
      shape = argShape;
    } else if (argShape != shape) {
      return {};
    }
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(ptr.getArgNumber(),
                                                          "block.strides");
    if (!strides || strides.size() != shape.size() ||
        llvm::any_of(strides.asArrayRef(), [](int64_t n) { return n <= 0; }))
      return {};
    return View{base, strides};
  };

  SmallVector<View> sources, dests;
  llvm::DenseMap<Value, unsigned> sourceIndex;
  llvm::DenseSet<Value> writtenArgs;
  SmallVector<Value> loadCaptures, scalarArgCaptures;
  llvm::DenseSet<Value> knownValues, scalarValues;
  for (BlockArgument arg : fn.getArguments()) {
    if (arg.getType().isIntOrFloat()) {
      knownValues.insert(arg);
      scalarValues.insert(arg);
    }
  }

  SmallVector<Operation *> expr;
  SmallVector<memref::StoreOp> stores;
  for (Operation &op : owner.without_terminator()) {
    if (auto read = dyn_cast<memref::LoadOp>(op)) {
      auto src = view(read.getMemRef());
      if (!src || !llvm::equal(read.getIndices(), owner.getArguments()) ||
          writtenArgs.contains(src->base))
        return success();
      if (!sourceIndex.contains(src->base)) {
        sourceIndex[src->base] = sources.size();
        sources.push_back(*src);
      }
      loadCaptures.push_back(read.getResult());
      knownValues.insert(read.getResult());
    } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
      auto dst = view(store.getMemRef());
      if (!dst || !llvm::equal(store.getIndices(), owner.getArguments()) ||
          !hasDisjointOwnerOffsets(shape.asArrayRef(), dst->strides.asArrayRef()) ||
          !writtenArgs.insert(dst->base).second ||
          !knownValues.contains(store.getValue()) ||
          scalarValues.contains(store.getValue()))
        return success();
      dests.push_back(*dst);
      stores.push_back(store);
    } else {
      if ((!isa<arith::ArithDialect, math::MathDialect>(op.getDialect())) ||
          !isMemoryEffectFree(&op) || op.getNumResults() != 1 ||
          !op.getResult(0).getType().isIntOrFloat() ||
          llvm::any_of(op.getOperands(),
                       [&](Value v) { return !knownValues.contains(v); }))
        return success();
      for (Value v : op.getOperands())
        if (auto ba = dyn_cast<BlockArgument>(v);
            ba && ba.getOwner() == &fn.front() &&
            !llvm::is_contained(scalarArgCaptures, v))
          scalarArgCaptures.push_back(v);
      Value res = op.getResult(0);
      knownValues.insert(res);
      if (llvm::all_of(op.getOperands(),
                       [&](Value v) { return scalarValues.contains(v); }))
        scalarValues.insert(res);
      expr.push_back(&op);
    }
  }
  if (sources.empty() || stores.empty() || expr.empty())
    return success();

  // Verify pairwise alias-group disjointness between any written view and any
  // other distinct memref argument (allowing InOut on the identical argument).
  auto aliasGroup = [&](Value v) -> std::optional<int64_t> {
    auto ba = cast<BlockArgument>(v);
    auto attr = fn.getArgAttrOfType<IntegerAttr>(ba.getArgNumber(),
                                                 "block.alias_group");
    if (!attr || attr.getInt() < 0)
      return {};
    return attr.getInt();
  };
  SmallVector<View> allViews(sources);
  for (const View &dst : dests)
    if (!sourceIndex.contains(dst.base))
      allViews.push_back(dst);
  for (const View &dst : dests) {
    auto outGroup = aliasGroup(dst.base);
    if (!outGroup)
      return success();
    for (const View &other : allViews) {
      if (other.base == dst.base)
        continue;
      auto otherGroup = aliasGroup(other.base);
      if (!otherGroup || *otherGroup == *outGroup)
        return success();
    }
  }

  SmallVector<Operation *> scalarOps, vectorOps;
  for (Operation *op : expr) {
    if (scalarValues.contains(op->getResult(0)))
      scalarOps.push_back(op);
    else
      vectorOps.push_back(op);
  }
  if (vectorOps.empty())
    return success();

  bool stepMode = llvm::all_of(vectorOps, [&](Operation *op) {
    return canStepVectorize(*op, scalarValues);
  });
  if (!stepMode) {
    // Compound single-map fallback (e.g. NaN-preserving half maximum).
    if (stores.size() != 1 ||
        stores.front().getValue() != expr.back()->getResult(0) ||
        llvm::any_of(expr, [](Operation *op) {
          return !isa<arith::ArithDialect>(op->getDialect());
        }))
      return success();
  }

  int64_t alignment = caps->alignment;
  int64_t laneAlignment = std::max<int64_t>(1, alignment / 2);
  for (const View &access : allViews) {
    int64_t bytes = llvm::divideCeil(
        cast<MemRefType>(access.base.getType()).getElementTypeBitWidth(), 8u);
    laneAlignment =
        std::lcm(laneAlignment, alignment / std::gcd(alignment, bytes));
  }

  // Allocate typed NRAM value slots (using liveness reuse in stepMode so
  // destination never aliases active inputs of the same op).
  SmallVector<Type> slotTypes;
  llvm::DenseMap<Value, unsigned> valueSlot;
  SmallVector<unsigned> opDstSlot(vectorOps.size());
  int64_t f32ScratchTiles = 0;
  bool needsBf16Scratch = false;

  if (stepMode) {
    for (const View &src : sources)
      slotTypes.push_back(cast<MemRefType>(src.base.getType()).getElementType());
    for (Operation &op : owner.without_terminator())
      if (auto read = dyn_cast<memref::LoadOp>(op))
        valueSlot[read.getResult()] = sourceIndex.lookup(read.getMemRef());

    llvm::DenseMap<Value, unsigned> lastUse;
    for (auto [idx, op] : llvm::enumerate(vectorOps))
      for (Value operand : op->getOperands())
        if (!scalarValues.contains(operand))
          lastUse[operand] = idx;
    unsigned storePhase = vectorOps.size();
    for (memref::StoreOp store : stores)
      lastUse[store.getValue()] = storePhase;

    // Input source slots may have multiple loads sharing one buffer; keep track
    // of the latest lastUse per slot before recycling.
    SmallVector<unsigned> slotLastUse(slotTypes.size(), 0);
    for (auto [val, slot] : valueSlot)
      slotLastUse[slot] = std::max(slotLastUse[slot], lastUse.lookup(val));

    SmallVector<unsigned> freePool;
    auto releaseCompleted = [&](unsigned stepIdx) {
      for (unsigned s = 0; s < slotLastUse.size(); ++s)
        if (slotLastUse[s] == stepIdx && !llvm::is_contained(freePool, s))
          freePool.push_back(s);
    };
    // Free any loaded source that had no uses (defensive).
    for (unsigned s = 0; s < slotLastUse.size(); ++s) {
      bool used = false;
      for (auto [val, slot] : valueSlot)
        if (slot == s && lastUse.contains(val))
          used = true;
      if (!used)
        freePool.push_back(s);
    }

    for (auto [idx, op] : llvm::enumerate(vectorOps)) {
      f32ScratchTiles =
          std::max(f32ScratchTiles, f32ScratchTilesFor(*op, profile));
      if (isa<arith::TruncFOp>(*op) && op->getResult(0).getType().isBF16())
        needsBf16Scratch = true;

      Type elem = op->getResult(0).getType();
      unsigned chosen = slotTypes.size();
      for (auto it = freePool.begin(); it != freePool.end(); ++it) {
        if (slotTypes[*it] == elem) {
          chosen = *it;
          freePool.erase(it);
          break;
        }
      }
      if (chosen == slotTypes.size()) {
        slotTypes.push_back(elem);
        slotLastUse.push_back(0);
      }
      opDstSlot[idx] = chosen;
      Value res = op->getResult(0);
      valueSlot[res] = chosen;
      slotLastUse[chosen] = lastUse.lookup(res);
      releaseCompleted(idx);
    }
  } else {
    for (const View &src : sources)
      slotTypes.push_back(cast<MemRefType>(src.base.getType()).getElementType());
    slotTypes.push_back(
        cast<MemRefType>(dests.front().base.getType()).getElementType());
  }

  int64_t bytesPerLane = f32ScratchTiles * 4 + (needsBf16Scratch ? 2 : 0);
  for (Type t : slotTypes)
    bytesPerLane += llvm::divideCeil(t.getIntOrFloatBitWidth(), 8u);
  for (Type t : slotTypes) {
    int64_t bytes = llvm::divideCeil(t.getIntOrFloatBitWidth(), 8u);
    laneAlignment =
        std::lcm(laneAlignment, alignment / std::gcd(alignment, bytes));
  }

  auto oldOwners = space.getAttrOfType<IntegerAttr>("block.owners").getInt();
  int64_t capacity = llvm::alignDown(
      std::min(caps->budget, caps->capacity) / bytesPerLane, laneAlignment);
  if (capacity <= 0)
    return success();

  // Coalesce trailing axes that are linearly contiguous across all accessed
  // views so non-power-of-two and prime row/column shapes batch seamlessly.
  unsigned firstFlatAxis = shape.size() - 1;
  int64_t flatWidth = shape.asArrayRef().back();
  if (llvm::all_of(allViews, [](const View &v) {
        return v.strides.asArrayRef().back() == 1;
      })) {
    while (firstFlatAxis > 0) {
      bool contiguous = llvm::all_of(allViews, [&](const View &v) {
        return v.strides[firstFlatAxis - 1] == flatWidth;
      });
      if (!contiguous)
        break;
      int64_t merged = 0;
      if (llvm::MulOverflow(flatWidth, shape[firstFlatAxis - 1], merged))
        break;
      flatWidth = merged;
      --firstFlatAxis;
    }
  }

  int64_t perConsumer = caps->consumers > 0
                            ? llvm::divideCeil(oldOwners, caps->consumers)
                            : oldOwners;
  int64_t targetWidth =
      std::min<int64_t>(flatWidth, std::max<int64_t>(perConsumer, laneAlignment));
  int64_t lanes =
      std::min<int64_t>(llvm::alignTo(targetWidth, laneAlignment), capacity);
  if (lanes <= 0 || oldOwners < laneAlignment)
    return success();

  int64_t tiles = llvm::divideCeil(flatWidth, lanes);
  int64_t outerCount = oldOwners / flatWidth;
  int64_t owners = 0;
  if (llvm::MulOverflow(outerCount, tiles, owners) ||
      llvm::MulOverflow(owners, lanes, owners))
    return space.emitError("pointwise owner grid overflows");

  LocalMemory plan(fn);
  Location loc = space.getLoc();
  b.setInsertionPoint(&space);
  auto schedule =
      b.create<OwnerScheduleOp>(loc, owners, lanes, caps->consumers, 0, 0);
  b.createBlock(&schedule.getBody());
  Type i64 = b.getI64Type();
  auto constant = [&](int64_t value) {
    return b.create<arith::ConstantIntOp>(loc, value, 64).getResult();
  };
  auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);

  SmallVector<Value> slotBuffers;
  for (auto [n, element] : llvm::enumerate(slotTypes)) {
    plan.privateBuffer("pointwise_" + std::to_string(n), element, lanes);
    auto type =
        MemRefType::get({lanes}, element, AffineMap{}, b.getStringAttr("private"));
    slotBuffers.push_back(b.create<LocalAllocOp>(loc, type, lanes));
  }
  Value f32Scratch;
  if (f32ScratchTiles > 0) {
    int64_t scratchElems = f32ScratchTiles * lanes;
    plan.privateBuffer("pointwise_scratch", b.getF32Type(), scratchElems);
    auto type = MemRefType::get({scratchElems}, b.getF32Type(), AffineMap{},
                                b.getStringAttr("private"));
    f32Scratch = b.create<LocalAllocOp>(loc, type, scratchElems);
  }
  Value bf16Scratch;
  if (needsBf16Scratch) {
    plan.privateBuffer("pointwise_bf16_scratch", b.getBF16Type(), lanes);
    auto type = MemRefType::get({lanes}, b.getBF16Type(), AffineMap{},
                                b.getStringAttr("private"));
    bf16Scratch = b.create<LocalAllocOp>(loc, type, lanes);
  }

  Value count = constant(lanes), one = constant(1), tileCount = constant(tiles);
  if (flatWidth % lanes) {
    for (unsigned n = 0; n < sources.size(); ++n) {
      Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(slotTypes[n]));
      b.create<LocalFillOp>(loc, slotBuffers[n], count, zero);
    }
    b.create<FenceOp>(loc, FenceScope::Compute);
  }

  IRMapping scalarMap;
  for (BlockArgument arg : fn.getArguments())
    if (arg.getType().isIntOrFloat())
      scalarMap.map(arg, arg);
  if (stepMode) {
    for (Operation *op : scalarOps)
      b.clone(*op, scalarMap);
  }

  Value lb = b.create<arith::IndexCastOp>(loc, b.getIndexType(), range.getId());
  Value ub =
      b.create<arith::IndexCastOp>(loc, b.getIndexType(), range.getLimit());
  Value step =
      b.create<arith::IndexCastOp>(loc, b.getIndexType(), range.getStride());
  b.create<scf::ForOp>(
      loc, lb, ub, step, ValueRange{},
      [&](OpBuilder &at, Location loc, Value iv, ValueRange) {
        Value job = at.create<arith::IndexCastOp>(loc, i64, iv);
        Value outer = at.create<arith::DivUIOp>(loc, job, tileCount);
        Value tile = at.create<arith::RemUIOp>(loc, job, tileCount);
        Value first = at.create<arith::MulIOp>(loc, tile, count);
        auto number = [&](int64_t n) {
          return at.create<arith::ConstantIntOp>(loc, n, 64).getResult();
        };
        Value live = count;
        if (flatWidth % lanes) {
          Value remaining =
              at.create<arith::SubIOp>(loc, number(flatWidth), first);
          live = at.create<arith::MinUIOp>(loc, remaining, count);
        }

        SmallVector<Value> coordinates(shape.size());
        Value remFlat = first;
        for (unsigned axis = shape.size(); axis > firstFlatAxis; --axis) {
          if (axis - 1 == firstFlatAxis) {
            coordinates[axis - 1] = remFlat;
          } else {
            Value size = number(shape[axis - 1]);
            coordinates[axis - 1] =
                at.create<arith::RemUIOp>(loc, remFlat, size);
            remFlat = at.create<arith::DivUIOp>(loc, remFlat, size);
          }
        }
        Value remOuter = outer;
        for (unsigned axis = firstFlatAxis; axis > 0; --axis) {
          if (axis == 1) {
            coordinates[0] = remOuter;
          } else {
            Value size = number(shape[axis - 1]);
            coordinates[axis - 1] =
                at.create<arith::RemUIOp>(loc, remOuter, size);
            remOuter = at.create<arith::DivUIOp>(loc, remOuter, size);
          }
        }

        auto copy = [&](const View &access, Value localBuf, bool write) {
          SmallVector<Value> strides;
          for (int64_t stride : access.strides.asArrayRef())
            strides.push_back(number(stride));
          auto type = MemRefType::get(
              {ShapedType::kDynamic},
              cast<MemRefType>(access.base.getType()).getElementType(),
              AffineMap{}, at.getStringAttr("external"));
          Value global =
              at.create<LinearAddressOp>(loc, type, access.base, coordinates,
                                         strides);
          Value dst = write ? global : localBuf;
          Value src = write ? localBuf : global;
          if (access.strides.asArrayRef().back() == 1) {
            at.create<TransferOp>(loc, dst, src, live, false);
          } else {
            Value pitch = strides.back();
            Value segments = at.create<arith::SubIOp>(loc, live, one);
            at.create<StridedTransferOp>(loc, dst, src, one,
                                         write ? pitch : one,
                                         write ? one : pitch, segments, false);
          }
        };

        for (unsigned n = 0; n < sources.size(); ++n)
          copy(sources[n], slotBuffers[n], false);
        at.create<FenceOp>(loc, FenceScope::Transfer);

        if (stepMode) {
          for (auto [idx, op] : llvm::enumerate(vectorOps)) {
            SmallVector<Value> inputs;
            for (Value operand : op->getOperands()) {
              if (scalarValues.contains(operand))
                inputs.push_back(scalarMap.lookup(operand));
              else
                inputs.push_back(slotBuffers[valueSlot.lookup(operand)]);
            }
            Value scratch;
            if (isa<arith::TruncFOp>(*op) &&
                op->getResult(0).getType().isBF16()) {
              scratch = bf16Scratch;
            } else if (f32ScratchTilesFor(*op, profile) > 0) {
              scratch = f32Scratch;
            }
            emitLocalMap(at, *op, slotBuffers[opDstSlot[idx]], count, true,
                         inputs, {}, scratch, live);
          }
          at.create<FenceOp>(loc, FenceScope::Compute);
          for (auto [i, store] : llvm::enumerate(stores))
            copy(dests[i], slotBuffers[valueSlot.lookup(store.getValue())],
                 true);
        } else {
          SmallVector<Value> captures, mapInputs;
          for (Operation &op : owner.without_terminator()) {
            if (auto read = dyn_cast<memref::LoadOp>(op)) {
              captures.push_back(read.getResult());
              mapInputs.push_back(
                  slotBuffers[sourceIndex.lookup(read.getMemRef())]);
            }
          }
          for (Value sc : scalarArgCaptures) {
            captures.push_back(sc);
            mapInputs.push_back(sc);
          }
          emitLocalExpression(at, expr, captures, mapInputs, slotBuffers.back(),
                              count, {}, true, live);
          at.create<FenceOp>(loc, FenceScope::Compute);
          copy(dests.front(), slotBuffers.back(), true);
        }
        at.create<FenceOp>(loc, FenceScope::Transfer);
        at.create<scf::YieldOp>(loc);
      });
  b.eraseOp(&space);
  return plan.bind(fn, true);
}
} // namespace intentdsl::dsa
