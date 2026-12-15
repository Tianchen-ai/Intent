#include "compilerinfra/Contract.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"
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

int64_t f32ScratchTilesFor(Operation &op, const LocalSupply &caps,
                           const compilerinfra::TargetProfile &profile) {
  if (isa<math::ExpOp, math::Exp2Op, math::LogOp, arith::MinimumFOp>(op))
    return 1;
  if (isa<math::SqrtOp, arith::DivFOp>(op)) {
    if (caps.approxScratch)
      if (auto bytes = caps.approxScratch(&op, profile))
        return llvm::divideCeil(*bytes, int64_t(sizeof(float)));
    return 6;
  }
  return 0;
}

std::pair<Value, Value> divModConst(OpBuilder &at, Location loc, Value x,
                                    int64_t d) {
  Value zero = at.create<arith::ConstantIntOp>(loc, 0, 64);
  if (d <= 1)
    return {x, zero};
  if (llvm::isPowerOf2_64(uint64_t(d))) {
    Value shift =
        at.create<arith::ConstantIntOp>(loc, llvm::Log2_64(uint64_t(d)), 64);
    Value mask = at.create<arith::ConstantIntOp>(loc, d - 1, 64);
    return {at.create<arith::ShRUIOp>(loc, x, shift),
            at.create<arith::AndIOp>(loc, x, mask)};
  }
  Value div = at.create<arith::ConstantIntOp>(loc, d, 64);
  return {at.create<arith::DivUIOp>(loc, x, div),
          at.create<arith::RemUIOp>(loc, x, div)};
}

LogicalResult materializeTransposeSchedule(
    func::FuncOp fn, const compilerinfra::TargetProfile &profile,
    RewriterBase &b) {
  auto &space = fn.front().front();
  if (space.hasAttr("dsa.product_tile") || space.hasAttr("dsa.key_group") ||
      space.hasAttr("dsa.cached_row"))
    return success();
  auto &owner = space.getRegion(0).front();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto *caps = profile.services.get<LocalSupply>();
  if (!caps || caps->alignment <= 0 || caps->consumers <= 0 || !axes ||
      axes.empty() || owner.getNumArguments() != axes.size() ||
      !llvm::all_of(llvm::enumerate(axes.asArrayRef()),
                    [](auto e) { return int64_t(e.index()) == e.value(); }))
    return success();

  scf::ForOp strip;
  for (Operation &op : owner.without_terminator()) {
    if (isa<arith::ConstantOp>(op))
      continue;
    if (strip || !isa<scf::ForOp>(op))
      return success();
    strip = cast<scf::ForOp>(op);
  }
  auto nOpt = strip ? getConstantIntValue(strip.getUpperBound()) : std::nullopt;
  if (!strip || strip.getNumResults() != 0 ||
      !matchPattern(strip.getLowerBound(), m_Zero()) ||
      !matchPattern(strip.getStep(), m_One()) || !nOpt || *nOpt <= 1)
    return success();
  int64_t n = *nOpt;

  memref::LoadOp read;
  memref::StoreOp write;
  for (Operation &op : strip.getBody()->without_terminator()) {
    if (isa<arith::ConstantOp>(op))
      continue;
    if (auto ld = dyn_cast<memref::LoadOp>(op); ld && !read) {
      read = ld;
    } else if (auto st = dyn_cast<memref::StoreOp>(op); st && !write) {
      write = st;
    } else {
      return success();
    }
  }
  if (!read || !write || write.getValue() != read.getResult())
    return success();

  auto srcArg = dyn_cast<BlockArgument>(read.getMemRef());
  auto dstArg = dyn_cast<BlockArgument>(write.getMemRef());
  if (!srcArg || !dstArg || srcArg.getOwner() != &fn.front() ||
      dstArg.getOwner() != &fn.front() || srcArg == dstArg)
    return success();
  auto srcGroup = fn.getArgAttrOfType<IntegerAttr>(srcArg.getArgNumber(),
                                                   "block.alias_group");
  auto dstGroup = fn.getArgAttrOfType<IntegerAttr>(dstArg.getArgNumber(),
                                                   "block.alias_group");
  if (!srcGroup || !dstGroup || srcGroup.getInt() < 0 ||
      dstGroup.getInt() < 0 || srcGroup == dstGroup)
    return success();

  size_t k = axes.size(), rank = k + 1;
  auto srcShape =
      fn.getArgAttrOfType<DenseI64ArrayAttr>(srcArg.getArgNumber(), "block.shape");
  auto srcStrides = fn.getArgAttrOfType<DenseI64ArrayAttr>(
      srcArg.getArgNumber(), "block.strides");
  auto dstShape =
      fn.getArgAttrOfType<DenseI64ArrayAttr>(dstArg.getArgNumber(), "block.shape");
  auto dstStrides = fn.getArgAttrOfType<DenseI64ArrayAttr>(
      dstArg.getArgNumber(), "block.strides");
  if (!srcShape || !srcStrides || !dstShape || !dstStrides ||
      srcShape.size() != rank || srcStrides.size() != rank ||
      dstShape.size() != rank || dstStrides.size() != rank ||
      llvm::any_of(srcShape.asArrayRef(), [](int64_t d) { return d <= 0; }) ||
      llvm::any_of(srcStrides.asArrayRef(), [](int64_t s) { return s <= 0; }) ||
      llvm::any_of(dstStrides.asArrayRef(), [](int64_t s) { return s <= 0; }))
    return success();
  for (size_t d = 0; d + 1 < k; ++d)
    if (dstShape[d] != srcShape[d])
      return success();
  int64_t m = srcShape[k - 1];
  if (m <= 1 || srcShape[k] != n || dstShape[k - 1] != n || dstShape[k] != m ||
      srcStrides[k] != 1 || srcStrides[k - 1] < n || dstStrides[k] != 1 ||
      dstStrides[k - 1] < m ||
      !hasDisjointOwnerOffsets(dstShape.asArrayRef(), dstStrides.asArrayRef()))
    return success();

  if (read.getIndices().size() != rank || write.getIndices().size() != rank ||
      !llvm::equal(read.getIndices().drop_back(), owner.getArguments()) ||
      read.getIndices().back() != strip.getInductionVar() ||
      !llvm::equal(write.getIndices().drop_back(2),
                   owner.getArguments().drop_back()) ||
      write.getIndices()[k - 1] != strip.getInductionVar() ||
      write.getIndices()[k] != owner.getArguments().back())
    return success();

  Type elem = read.getType();
  if (!elem.isIntOrFloat())
    return success();
  unsigned bits = elem.getIntOrFloatBitWidth();
  if (bits != 8 && bits != 16 && bits != 32)
    return success();
  int64_t elemBytes = bits / 8;
  if (uint64_t(srcStrides[k - 1]) > uint64_t(INT32_MAX) / uint64_t(elemBytes) ||
      uint64_t(dstStrides[k - 1]) > uint64_t(INT32_MAX) / uint64_t(elemBytes))
    return success();

  int64_t limit = std::min(caps->capacity, caps->budget);
  int64_t tile = 64;
  if (2 * llvm::alignTo(tile * tile * elemBytes, caps->alignment) > limit) {
    if ((32 * elemBytes) % 64 == 0)
      tile = 32;
  }
  if (2 * llvm::alignTo(tile * tile * elemBytes, caps->alignment) > limit)
    return success();

  int64_t outerCount = 1;
  for (size_t d = 0; d + 1 < k; ++d)
    if (llvm::MulOverflow(outerCount, srcShape[d], outerCount))
      return success();
  int64_t rowTiles = llvm::divideCeil(m, tile);
  int64_t colTiles = llvm::divideCeil(n, tile);
  int64_t totalJobs = 0;
  if (llvm::MulOverflow(outerCount, rowTiles, totalJobs) ||
      llvm::MulOverflow(totalJobs, colTiles, totalJobs) || totalJobs <= 0)
    return success();

  LocalMemory plan(fn);
  Location loc = space.getLoc();
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(&space);
  auto schedule =
      b.create<OwnerScheduleOp>(loc, totalJobs, 1, caps->consumers, 0, 0);
  b.createBlock(&schedule.getBody());
  Type i64 = b.getI64Type();
  auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
  int64_t tileElems = tile * tile;
  auto alloc = [&](StringRef name) -> Value {
    plan.privateBuffer(name, elem, tileElems);
    auto type =
        MemRefType::get({tileElems}, elem, AffineMap{}, b.getStringAttr("private"));
    return b.create<LocalAllocOp>(loc, type, tileElems);
  };
  Value srcBuf = alloc("transpose_src");
  Value dstBuf = alloc("transpose_dst");
  if ((m % tile) != 0 || (n % tile) != 0) {
    Value zeroElem = b.create<arith::ConstantOp>(loc, b.getZeroAttr(elem));
    Value count = b.create<arith::ConstantIntOp>(loc, tileElems, 64);
    b.create<LocalFillOp>(loc, srcBuf, count, zeroElem);
    b.create<FenceOp>(loc, FenceScope::Compute);
  }

  Value lb = b.create<arith::IndexCastOp>(loc, b.getIndexType(), range.getId());
  Value ub =
      b.create<arith::IndexCastOp>(loc, b.getIndexType(), range.getLimit());
  Value step =
      b.create<arith::IndexCastOp>(loc, b.getIndexType(), range.getStride());
  auto extType =
      MemRefType::get({ShapedType::kDynamic}, elem, AffineMap{},
                      b.getStringAttr("external"));
  b.create<scf::ForOp>(
      loc, lb, ub, step, ValueRange{},
      [&](OpBuilder &at, Location loc, Value iv, ValueRange) {
        auto number = [&](int64_t v) -> Value {
          return at.create<arith::ConstantIntOp>(loc, v, 64);
        };
        Value job = at.create<arith::IndexCastOp>(loc, i64, iv);
        auto [rem0, colTile] = divModConst(at, loc, job, colTiles);
        Value outerIdx = number(0), rowTile = rem0;
        if (k > 1)
          std::tie(outerIdx, rowTile) = divModConst(at, loc, rem0, rowTiles);
        SmallVector<Value> prefixCoords(k - 1);
        Value remOuter = outerIdx;
        for (size_t axis = k - 1; axis > 0; --axis) {
          if (axis == 1) {
            prefixCoords[0] = remOuter;
          } else {
            auto [q, r] = divModConst(at, loc, remOuter, srcShape[axis - 1]);
            prefixCoords[axis - 1] = r;
            remOuter = q;
          }
        }

        Value tileVal = number(tile), one = number(1);
        Value r0 = at.create<arith::MulIOp>(loc, rowTile, tileVal);
        Value c0 = at.create<arith::MulIOp>(loc, colTile, tileVal);
        Value mr = (m % tile) == 0
                       ? tileVal
                       : at.create<arith::MinUIOp>(
                             loc, at.create<arith::SubIOp>(loc, number(m), r0),
                             tileVal);
        Value nc = (n % tile) == 0
                       ? tileVal
                       : at.create<arith::MinUIOp>(
                             loc, at.create<arith::SubIOp>(loc, number(n), c0),
                             tileVal);

        SmallVector<Value> srcCoords(prefixCoords.begin(), prefixCoords.end());
        srcCoords.push_back(r0);
        srcCoords.push_back(c0);
        SmallVector<Value> srcPitchVals;
        for (int64_t s : srcStrides.asArrayRef())
          srcPitchVals.push_back(number(s));
        Value srcGlobal = at.create<LinearAddressOp>(loc, extType, srcArg,
                                                     srcCoords, srcPitchVals);
        at.create<StridedTransferOp>(
            loc, srcBuf, srcGlobal, nc, tileVal, number(srcStrides[k - 1]),
            at.create<arith::SubIOp>(loc, mr, one), false);
        at.create<FenceOp>(loc, FenceScope::Transfer);

        at.create<TransposePanelOp>(loc, dstBuf, srcBuf, tileVal, tileVal);
        at.create<FenceOp>(loc, FenceScope::Compute);

        SmallVector<Value> dstCoords(prefixCoords.begin(), prefixCoords.end());
        dstCoords.push_back(c0);
        dstCoords.push_back(r0);
        SmallVector<Value> dstPitchVals;
        for (int64_t s : dstStrides.asArrayRef())
          dstPitchVals.push_back(number(s));
        Value dstGlobal = at.create<LinearAddressOp>(loc, extType, dstArg,
                                                     dstCoords, dstPitchVals);
        at.create<StridedTransferOp>(
            loc, dstGlobal, dstBuf, mr, number(dstStrides[k - 1]), tileVal,
            at.create<arith::SubIOp>(loc, nc, one), false);
        at.create<FenceOp>(loc, FenceScope::Transfer);
        at.create<scf::YieldOp>(loc);
      });
  b.eraseOp(&space);
  return plan.bind(fn, true);
}

LogicalResult materializeIndexedGatherSchedule(
    func::FuncOp fn, const compilerinfra::TargetProfile &profile,
    RewriterBase &b) {
  auto &space = fn.front().front();
  if (space.hasAttr("dsa.product_tile") || space.hasAttr("dsa.key_group") ||
      space.hasAttr("dsa.cached_row"))
    return success();
  auto &owner = space.getRegion(0).front();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto *caps = profile.services.get<LocalSupply>();
  if (!caps || caps->alignment <= 0 || caps->consumers <= 0 || !axes ||
      axes.empty() || owner.getNumArguments() != axes.size() ||
      !llvm::all_of(llvm::enumerate(axes.asArrayRef()),
                    [](auto e) { return int64_t(e.index()) == e.value(); }))
    return success();

  llvm::DenseSet<Value> knownScalars;
  for (BlockArgument arg : fn.getArguments())
    if (arg.getType().isIntOrIndex())
      knownScalars.insert(arg);
  for (BlockArgument arg : owner.getArguments())
    knownScalars.insert(arg);

  memref::LoadOp idLoad;
  SmallVector<Operation *> scalarOps;
  scf::ForOp strip;
  for (Operation &op : owner.without_terminator()) {
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (strip)
        return success();
      strip = loop;
      continue;
    }
    if (strip) {
      if (!isa<arith::ConstantOp>(op))
        return success();
      continue;
    }
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      if (idLoad)
        return success();
      idLoad = ld;
      knownScalars.insert(ld.getResult());
      continue;
    }
    if (!isa<arith::ArithDialect>(op.getDialect()) ||
        !isMemoryEffectFree(&op) || op.getNumResults() != 1 ||
        !op.getResult(0).getType().isIntOrIndex() ||
        llvm::any_of(op.getOperands(),
                     [&](Value v) { return !knownScalars.contains(v); }))
      return success();
    knownScalars.insert(op.getResult(0));
    scalarOps.push_back(&op);
  }
  auto widthOpt =
      strip ? getConstantIntValue(strip.getUpperBound()) : std::nullopt;
  if (!idLoad || !strip || strip.getNumResults() != 0 ||
      !matchPattern(strip.getLowerBound(), m_Zero()) ||
      !matchPattern(strip.getStep(), m_One()) || !widthOpt || *widthOpt < 1)
    return success();
  int64_t width = *widthOpt;
  Type idType = idLoad.getType();
  if ((!idType.isInteger(32) && !idType.isInteger(64)) ||
      !llvm::equal(idLoad.getIndices(), owner.getArguments()))
    return success();

  memref::LoadOp tableLoad;
  memref::StoreOp outStore;
  for (Operation &op : strip.getBody()->without_terminator()) {
    if (isa<arith::ConstantOp>(op))
      continue;
    if (auto ld = dyn_cast<memref::LoadOp>(op); ld && !tableLoad) {
      tableLoad = ld;
    } else if (auto st = dyn_cast<memref::StoreOp>(op); st && !outStore) {
      outStore = st;
    } else {
      return success();
    }
  }
  if (!tableLoad || !outStore || outStore.getValue() != tableLoad.getResult() ||
      tableLoad.getIndices().size() != 2 ||
      tableLoad.getIndices()[1] != strip.getInductionVar() ||
      !knownScalars.contains(tableLoad.getIndices()[0]))
    return success();
  Value rowIndex = tableLoad.getIndices()[0];
  size_t k = axes.size();
  if (outStore.getIndices().size() != k + 1 ||
      !llvm::equal(outStore.getIndices().drop_back(), owner.getArguments()) ||
      outStore.getIndices().back() != strip.getInductionVar())
    return success();

  auto idsArg = dyn_cast<BlockArgument>(idLoad.getMemRef());
  auto tableArg = dyn_cast<BlockArgument>(tableLoad.getMemRef());
  auto outArg = dyn_cast<BlockArgument>(outStore.getMemRef());
  if (!idsArg || !tableArg || !outArg || idsArg.getOwner() != &fn.front() ||
      tableArg.getOwner() != &fn.front() || outArg.getOwner() != &fn.front() ||
      outArg == idsArg || outArg == tableArg)
    return success();
  auto aliasOf = [&](BlockArgument arg) -> std::optional<int64_t> {
    auto attr = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(),
                                                 "block.alias_group");
    if (!attr || attr.getInt() < 0)
      return {};
    return attr.getInt();
  };
  auto idsGroup = aliasOf(idsArg), tableGroup = aliasOf(tableArg),
       outGroup = aliasOf(outArg);
  if (!idsGroup || !tableGroup || !outGroup || *outGroup == *idsGroup ||
      *outGroup == *tableGroup)
    return success();

  auto idsShape =
      fn.getArgAttrOfType<DenseI64ArrayAttr>(idsArg.getArgNumber(), "block.shape");
  auto idsStrides = fn.getArgAttrOfType<DenseI64ArrayAttr>(
      idsArg.getArgNumber(), "block.strides");
  auto tableShape = fn.getArgAttrOfType<DenseI64ArrayAttr>(
      tableArg.getArgNumber(), "block.shape");
  auto tableStrides = fn.getArgAttrOfType<DenseI64ArrayAttr>(
      tableArg.getArgNumber(), "block.strides");
  auto outShape =
      fn.getArgAttrOfType<DenseI64ArrayAttr>(outArg.getArgNumber(), "block.shape");
  auto outStrides = fn.getArgAttrOfType<DenseI64ArrayAttr>(
      outArg.getArgNumber(), "block.strides");
  if (!idsShape || !idsStrides || !tableShape || !tableStrides || !outShape ||
      !outStrides || idsShape.size() != k || idsStrides.size() != k ||
      tableShape.size() != 2 || tableStrides.size() != 2 ||
      outShape.size() != k + 1 || outStrides.size() != k + 1 ||
      llvm::any_of(idsShape.asArrayRef(), [](int64_t d) { return d <= 0; }) ||
      llvm::any_of(idsStrides.asArrayRef(), [](int64_t s) { return s <= 0; }) ||
      llvm::any_of(outStrides.asArrayRef(), [](int64_t s) { return s <= 0; }) ||
      idsStrides[k - 1] != 1 || tableShape[0] <= 0 || tableShape[1] != width ||
      tableStrides[1] != 1 || tableStrides[0] < width || outShape[k] != width ||
      outStrides[k] != 1 || outStrides[k - 1] < width ||
      !hasDisjointOwnerOffsets(outShape.asArrayRef(), outStrides.asArrayRef()))
    return success();
  for (size_t d = 0; d < k; ++d)
    if (outShape[d] != idsShape[d])
      return success();

  Type elem = tableLoad.getType();
  if (!elem.isIntOrFloat())
    return success();
  unsigned bits = elem.getIntOrFloatBitWidth();
  if (bits != 8 && bits != 16 && bits != 32 && bits != 64)
    return success();
  int64_t elemBytes = bits / 8;
  if (outStrides[k - 1] != width &&
      uint64_t(outStrides[k - 1]) > uint64_t(INT32_MAX) / uint64_t(elemBytes))
    return success();

  int64_t outerCount = 1;
  for (size_t d = 0; d + 1 < k; ++d)
    if (llvm::MulOverflow(outerCount, idsShape[d], outerCount))
      return success();
  int64_t innerOwners = idsShape[k - 1];
  int64_t totalOwners = 0;
  if (llvm::MulOverflow(outerCount, innerOwners, totalOwners) ||
      totalOwners <= caps->consumers || innerOwners < 2)
    return success();

  int64_t jobsPerOuter =
      std::max<int64_t>(1, llvm::divideCeil(caps->consumers, outerCount));
  int64_t maxParallelBatch = llvm::divideCeil(innerOwners, jobsPerOuter);
  int64_t limit = std::min(caps->capacity, caps->budget);
  int64_t rowBytes = 0;
  if (llvm::MulOverflow(width, elemBytes, rowBytes) || rowBytes <= 0 ||
      limit <= 2 * caps->alignment)
    return success();
  int64_t idxBytes = idType.getIntOrFloatBitWidth() / 8;
  int64_t maxMemBatch = (limit - 2 * caps->alignment) / (rowBytes + idxBytes);
  int64_t rawBatch =
      std::min<int64_t>({innerOwners, maxParallelBatch, maxMemBatch, 256});
  if (rawBatch < 2)
    return success();
  int64_t innerTiles = llvm::divideCeil(innerOwners, rawBatch);
  int64_t batchRows = llvm::divideCeil(innerOwners, innerTiles);
  int64_t totalBufBytes =
      llvm::alignTo(batchRows * idxBytes, caps->alignment) +
      llvm::alignTo(batchRows * rowBytes, caps->alignment);
  if (batchRows < 2 || totalBufBytes > limit)
    return success();

  int64_t totalJobs = 0, scheduledOwners = 0;
  if (llvm::MulOverflow(outerCount, innerTiles, totalJobs) ||
      llvm::MulOverflow(totalJobs, batchRows, scheduledOwners) ||
      totalJobs <= 0)
    return success();

  LocalMemory plan(fn);
  Location loc = space.getLoc();
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(&space);
  auto schedule = b.create<OwnerScheduleOp>(loc, scheduledOwners, batchRows,
                                            caps->consumers, 0, 0);
  b.createBlock(&schedule.getBody());
  Type i64 = b.getI64Type();
  auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);

  plan.privateBuffer("gather_ids", idType, batchRows);
  Value idsBuf = b.create<LocalAllocOp>(
      loc,
      MemRefType::get({batchRows}, idType, AffineMap{},
                      b.getStringAttr("private")),
      batchRows);
  int64_t rowsElems = batchRows * width;
  plan.privateBuffer("gather_rows", elem, rowsElems);
  Value rowsBuf = b.create<LocalAllocOp>(
      loc,
      MemRefType::get({rowsElems}, elem, AffineMap{},
                      b.getStringAttr("private")),
      rowsElems);

  Value lb = b.create<arith::IndexCastOp>(loc, b.getIndexType(), range.getId());
  Value ub =
      b.create<arith::IndexCastOp>(loc, b.getIndexType(), range.getLimit());
  Value step =
      b.create<arith::IndexCastOp>(loc, b.getIndexType(), range.getStride());
  auto idsExtType = MemRefType::get({ShapedType::kDynamic}, idType, AffineMap{},
                                    b.getStringAttr("external"));
  auto elemExtType = MemRefType::get({ShapedType::kDynamic}, elem, AffineMap{},
                                     b.getStringAttr("external"));
  auto elemPrivType = MemRefType::get({ShapedType::kDynamic}, elem, AffineMap{},
                                      b.getStringAttr("private"));
  bool asyncGather = caps->asynchronous;

  b.create<scf::ForOp>(
      loc, lb, ub, step, ValueRange{},
      [&](OpBuilder &at, Location loc, Value iv, ValueRange) {
        auto number = [&](int64_t v) -> Value {
          return at.create<arith::ConstantIntOp>(loc, v, 64);
        };
        Value job = at.create<arith::IndexCastOp>(loc, i64, iv);
        Value outerIdx = number(0), tileIdx = job;
        if (k > 1)
          std::tie(outerIdx, tileIdx) = divModConst(at, loc, job, innerTiles);
        SmallVector<Value> prefixCoords(k - 1);
        Value remOuter = outerIdx;
        for (size_t axis = k - 1; axis > 0; --axis) {
          if (axis == 1) {
            prefixCoords[0] = remOuter;
          } else {
            auto [q, r] = divModConst(at, loc, remOuter, idsShape[axis - 1]);
            prefixCoords[axis - 1] = r;
            remOuter = q;
          }
        }

        Value batchVal = number(batchRows), widthVal = number(width),
              zero = number(0), one = number(1);
        Value baseInner = at.create<arith::MulIOp>(loc, tileIdx, batchVal);
        Value live = (innerOwners % batchRows) == 0
                         ? batchVal
                         : at.create<arith::MinUIOp>(
                               loc,
                               at.create<arith::SubIOp>(
                                   loc, number(innerOwners), baseInner),
                               batchVal);

        SmallVector<Value> idsCoords(prefixCoords.begin(), prefixCoords.end());
        idsCoords.push_back(baseInner);
        SmallVector<Value> idsPitches;
        for (int64_t s : idsStrides.asArrayRef())
          idsPitches.push_back(number(s));
        Value idsGlobal = at.create<LinearAddressOp>(loc, idsExtType, idsArg,
                                                     idsCoords, idsPitches);
        at.create<TransferOp>(loc, idsBuf, idsGlobal, live, false);
        at.create<FenceOp>(loc, FenceScope::Transfer);

        SmallVector<Value> prefixIdx;
        for (Value c : prefixCoords)
          prefixIdx.push_back(
              at.create<arith::IndexCastOp>(loc, at.getIndexType(), c));
        Value liveIdx =
            at.create<arith::IndexCastOp>(loc, at.getIndexType(), live);
        Value tablePitch = number(tableStrides[0]);
        at.create<scf::ForOp>(
            loc, at.create<arith::ConstantIndexOp>(loc, 0), liveIdx,
            at.create<arith::ConstantIndexOp>(loc, 1), ValueRange{},
            [&](OpBuilder &inner, Location loc, Value rIdx, ValueRange) {
              Value r64 = inner.create<arith::IndexCastOp>(loc, i64, rIdx);
              Value idVal = inner.create<LoadElementOp>(loc, idType, idsBuf, r64);
              Value curInner = inner.create<arith::AddIOp>(loc, baseInner, r64);
              Value curInnerIdx = inner.create<arith::IndexCastOp>(
                  loc, inner.getIndexType(), curInner);

              IRMapping map;
              for (BlockArgument arg : fn.getArguments())
                if (arg.getType().isIntOrIndex())
                  map.map(arg, arg);
              for (size_t d = 0; d + 1 < k; ++d)
                map.map(owner.getArgument(d), prefixIdx[d]);
              map.map(owner.getArgument(k - 1), curInnerIdx);
              map.map(idLoad.getResult(), idVal);
              for (Operation *op : scalarOps)
                inner.clone(*op, map);

              Value mappedRow = map.lookup(rowIndex);
              Value row64 = mappedRow.getType().isIndex()
                                ? inner.create<arith::IndexCastOp>(loc, i64,
                                                                   mappedRow)
                                      .getResult()
                                : inner.create<arith::ExtSIOp>(loc, i64,
                                                               mappedRow)
                                      .getResult();
              Value srcRow = inner.create<LinearAddressOp>(
                  loc, elemExtType, tableArg, ValueRange{row64},
                  ValueRange{tablePitch});
              Value dstRow = inner.create<LinearAddressOp>(
                  loc, elemPrivType, rowsBuf, ValueRange{r64},
                  ValueRange{widthVal});
              inner.create<TransferOp>(loc, dstRow, srcRow, widthVal,
                                       asyncGather);
              if (!asyncGather)
                inner.create<FenceOp>(loc, FenceScope::Transfer);
              inner.create<scf::YieldOp>(loc);
            });
        if (asyncGather)
          at.create<FenceOp>(loc, FenceScope::Transfer);

        SmallVector<Value> outCoords(prefixCoords.begin(), prefixCoords.end());
        outCoords.push_back(baseInner);
        outCoords.push_back(zero);
        SmallVector<Value> outPitches;
        for (int64_t s : outStrides.asArrayRef())
          outPitches.push_back(number(s));
        Value outGlobal = at.create<LinearAddressOp>(loc, elemExtType, outArg,
                                                     outCoords, outPitches);
        if (outStrides[k - 1] == width) {
          Value totalElems = at.create<arith::MulIOp>(loc, live, widthVal);
          at.create<TransferOp>(loc, outGlobal, rowsBuf, totalElems, false);
        } else {
          at.create<StridedTransferOp>(
              loc, outGlobal, rowsBuf, widthVal, number(outStrides[k - 1]),
              widthVal, at.create<arith::SubIOp>(loc, live, one), false);
        }
        at.create<FenceOp>(loc, FenceScope::Transfer);
        at.create<scf::YieldOp>(loc);
      });
  b.eraseOp(&space);
  return plan.bind(fn, true);
}

LogicalResult materializeFlatPointwiseSchedule(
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
          std::max(f32ScratchTiles, f32ScratchTilesFor(*op, *caps, profile));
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
            } else if (f32ScratchTilesFor(*op, *caps, profile) > 0) {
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
} // namespace

LogicalResult materializePointwiseOwnerSchedule(
    func::FuncOp fn, const compilerinfra::TargetProfile &profile,
    RewriterBase &b) {
  if (failed(materializeFlatPointwiseSchedule(fn, profile, b)))
    return failure();
  if (!hasOwnerSchedule(fn) &&
      failed(materializeTransposeSchedule(fn, profile, b)))
    return failure();
  if (!hasOwnerSchedule(fn) &&
      failed(materializeIndexedGatherSchedule(fn, profile, b)))
    return failure();
  return success();
}
} // namespace intentdsl::dsa
