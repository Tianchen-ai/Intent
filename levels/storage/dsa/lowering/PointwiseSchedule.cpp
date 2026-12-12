#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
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
  auto store = dyn_cast_or_null<memref::StoreOp>(owner.getTerminator()->getPrevNode());
  if (!store || !llvm::equal(store.getIndices(), owner.getArguments()))
    return success();
  auto arg = dyn_cast<BlockArgument>(store.getMemRef());
  if (!arg || arg.getOwner() != &fn.front())
    return success();
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
  if (!shape || shape.size() != axes.size() ||
      !llvm::all_of(llvm::enumerate(axes.asArrayRef()),
                    [](auto entry) { return int64_t(entry.index()) == entry.value(); }) ||
      llvm::any_of(shape.asArrayRef(), [](int64_t n) { return n <= 0; }))
    return success();
  auto view = [&](Value base) -> std::optional<View> {
    auto ptr = dyn_cast<BlockArgument>(base);
    if (!ptr || ptr.getOwner() != &fn.front() ||
        fn.getArgAttr(ptr.getArgNumber(), "block.shape") != shape)
      return {};
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(ptr.getArgNumber(), "block.strides");
    if (!strides || strides.size() != shape.size() ||
        llvm::any_of(strides.asArrayRef(), [](int64_t n) { return n <= 0; }))
      return {};
    return View{base, strides};
  };
  auto dest = view(store.getMemRef());
  if (!dest)
    return success();
  SmallVector<View> sources;
  SmallVector<Value> captures;
  SmallVector<Operation *> expr;
  for (Operation &op : owner.without_terminator()) {
    if (&op == store.getOperation())
      break;
    if (auto read = dyn_cast<memref::LoadOp>(op)) {
      auto src = view(read.getMemRef());
      if (!src || !llvm::equal(read.getIndices(), owner.getArguments()))
        return success();
      auto input = cast<BlockArgument>(src->base);
      auto inputGroup = fn.getArgAttrOfType<IntegerAttr>(input.getArgNumber(), "block.alias_group");
      auto outputGroup = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(), "block.alias_group");
      if (!inputGroup || !outputGroup || inputGroup == outputGroup)
        return success();
      sources.push_back(*src);
      captures.push_back(read.getResult());
    } else {
      if (!isa<arith::ArithDialect>(op.getDialect()) || !isMemoryEffectFree(&op) ||
          op.getNumResults() != 1 ||
          !op.getResult(0).getType().isIntOrFloat() ||
          llvm::any_of(op.getOperands(), [&](Value operand) {
            auto *def = operand.getDefiningOp();
            return !llvm::is_contained(captures, operand) &&
                   (!def || !llvm::is_contained(expr, def));
          }))
        return success();
      expr.push_back(&op);
    }
  }
  if (sources.empty() || expr.empty() ||
      expr.back()->getResult(0) != store.getValue())
    return success();
  SmallVector<View> views(sources);
  views.push_back(*dest);
  int64_t alignment = caps->alignment;
  int64_t bytesPerLane = 0, laneAlignment = 1;
  for (View access : views) {
    int64_t bytes = llvm::divideCeil(
        cast<MemRefType>(access.base.getType()).getElementTypeBitWidth(), 8u);
    bytesPerLane += bytes;
    laneAlignment = std::lcm(laneAlignment, alignment / std::gcd(alignment, bytes));
  }
  int64_t width = shape.asArrayRef().back();
  auto oldOwners = space.getAttrOfType<IntegerAttr>("block.owners").getInt();
  int64_t capacity = llvm::alignDown(
      std::min(caps->budget, caps->capacity) / bytesPerLane, laneAlignment);
  // Amortize the two transfers and fences over consecutive whole rows.
  // Bound the batch by both private storage and work per participant.
  int64_t batch = 1;
  if (shape.size() >= 2 && caps->consumers > 0 && width % laneAlignment == 0 &&
      llvm::all_of(views, [&](View view) {
        auto strides = view.strides.asArrayRef();
        return strides.back() == 1 && strides[strides.size() - 2] == width;
      })) {
    int64_t rows = shape[shape.size() - 2];
    int64_t limit = std::min(capacity, oldOwners / caps->consumers) / width;
    while (batch <= limit / 2 && rows % (2 * batch) == 0)
      batch *= 2;
    width *= batch;
  }
  int64_t lanes = std::min<int64_t>(llvm::alignTo(width, laneAlignment), capacity);
  if (lanes <= 0 || width < laneAlignment)
    return success();
  int64_t tiles = llvm::divideCeil(width, lanes);
  int64_t owners;
  if (llvm::MulOverflow(oldOwners / width, tiles, owners) ||
      llvm::MulOverflow(owners, lanes, owners))
    return space.emitError("pointwise owner grid overflows");

  LocalMemory plan(fn);
  Location loc = space.getLoc();
  b.setInsertionPoint(&space);
  auto schedule = b.create<OwnerScheduleOp>(loc, owners, lanes, caps->consumers,
                                             0, 0);
  b.createBlock(&schedule.getBody());
  Type i64 = b.getI64Type();
  auto constant = [&](int64_t value) {
    return b.create<arith::ConstantIntOp>(loc, value, 64).getResult();
  };
  auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
  SmallVector<Value> buffers;
  for (auto [n, access] : llvm::enumerate(views)) {
    Type element = cast<MemRefType>(access.base.getType()).getElementType();
    plan.privateBuffer("pointwise_" + std::to_string(n), element, lanes);
    auto type = MemRefType::get({lanes}, element, AffineMap{}, b.getStringAttr("private"));
    buffers.push_back(b.create<LocalAllocOp>(loc, type, lanes));
  }
  Value count = constant(lanes), one = constant(1), tileCount = constant(tiles);
  Value lb = b.create<arith::IndexCastOp>(loc, b.getIndexType(), range.getId());
  Value ub = b.create<arith::IndexCastOp>(loc, b.getIndexType(), range.getLimit());
  Value step = b.create<arith::IndexCastOp>(loc, b.getIndexType(), range.getStride());
  b.create<scf::ForOp>(
      loc, lb, ub, step, ValueRange{},
      [&](OpBuilder &at, Location loc, Value iv, ValueRange) {
        Value job = at.create<arith::IndexCastOp>(loc, i64, iv);
        Value row = at.create<arith::DivUIOp>(loc, job, tileCount);
        if (batch > 1)
          row = at.create<arith::MulIOp>(
              loc, row, at.create<arith::ConstantIntOp>(loc, batch, 64));
        Value tile = at.create<arith::RemUIOp>(loc, job, tileCount);
        Value first = at.create<arith::MulIOp>(loc, tile, count);
        auto number = [&](int64_t n) {
          return at.create<arith::ConstantIntOp>(loc, n, 64).getResult();
        };
        Value live = count;
        if (width % lanes) {
          Value remaining = at.create<arith::SubIOp>(loc, number(width), first);
          live = at.create<arith::MinUIOp>(loc, remaining, count);
        }
        SmallVector<Value> coordinates(shape.size());
        coordinates.back() = first;
        for (unsigned axis = shape.size() - 1; axis > 0; --axis) {
          Value size = number(shape[axis - 1]);
          coordinates[axis - 1] = at.create<arith::RemUIOp>(loc, row, size);
          row = at.create<arith::DivUIOp>(loc, row, size);
        }
        auto copy = [&](unsigned n, bool write) {
          auto access = views[n];
          SmallVector<Value> strides;
          for (int64_t stride : access.strides.asArrayRef())
            strides.push_back(number(stride));
          auto type = MemRefType::get(
              {ShapedType::kDynamic}, cast<MemRefType>(access.base.getType()).getElementType(),
              AffineMap{}, at.getStringAttr("external"));
          Value global = at.create<LinearAddressOp>(loc, type, access.base,
                                                     coordinates, strides);
          Value dst = write ? global : buffers[n];
          Value src = write ? buffers[n] : global;
          if (access.strides.asArrayRef().back() == 1) {
            at.create<TransferOp>(loc, dst, src, live, false);
          } else {
            Value pitch = strides.back();
            Value segments = at.create<arith::SubIOp>(loc, live, one);
            at.create<StridedTransferOp>(loc, dst, src, one,
                write ? pitch : one, write ? one : pitch, segments, false);
          }
        };
        for (unsigned n = 0; n < sources.size(); ++n)
          copy(n, false);
        at.create<FenceOp>(loc, FenceScope::Transfer);
        emitLocalExpression(at, expr, captures, ArrayRef<Value>(buffers).drop_back(),
                            buffers.back(), live, {}, width % lanes == 0);
        at.create<FenceOp>(loc, FenceScope::Compute);
        copy(sources.size(), true);
        at.create<FenceOp>(loc, FenceScope::Transfer);
        at.create<scf::YieldOp>(loc);
      });
  b.eraseOp(&space);
  return plan.bind(fn, true);
}
} // namespace intentdsl::dsa
