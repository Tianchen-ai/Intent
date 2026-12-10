#include "PanelCoordinates.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
using iblock::OrderedSliceRead;
using iblock::OrderedSliceWrite;

static memref::ReinterpretCastOp panelView(OpBuilder &b, Location loc,
                                           Value base, OpFoldResult rows,
                                           int64_t columns,
                                           ArrayRef<OpFoldResult> strides) {
  auto original = cast<MemRefType>(base.getType());
  SmallVector<int64_t, 2> staticStrides;
  for (OpFoldResult stride : strides)
    staticStrides.push_back(getConstantIntValue(stride).value_or(ShapedType::kDynamic));
  auto layout = StridedLayoutAttr::get(b.getContext(), 0, staticStrides);
  int64_t extent = getConstantIntValue(rows).value_or(ShapedType::kDynamic);
  auto type = MemRefType::get({extent, columns}, original.getElementType(),
                              layout, original.getMemorySpace());
  return b.create<memref::ReinterpretCastOp>(
      loc, type, base, b.getIndexAttr(0),
      ArrayRef<OpFoldResult>{rows, b.getIndexAttr(columns)},
      strides);
}

static memref::ReinterpretCastOp panelView(OpBuilder &b, Location loc,
                                           Value base, OpFoldResult rows,
                                           int64_t columns, int64_t rowPitch,
                                           int64_t columnPitch) {
  return panelView(b, loc, base, rows, columns,
                   {b.getIndexAttr(rowPitch), b.getIndexAttr(columnPitch)});
}

void copyPanel(OpBuilder &b, Location loc, Value destination, Value source,
               Value rows, int64_t columns, int64_t destinationPitch,
               int64_t sourcePitch) {
  OpFoldResult rowCount;
  if (auto count = getConstantIntValue(rows))
    rowCount = b.getIndexAttr(*count);
  else if (rows.getType().isIndex())
    rowCount = rows;
  else
    rowCount = b.create<arith::IndexCastOp>(loc, b.getIndexType(), rows).getResult();
  auto src = panelView(b, loc, source, rowCount, columns, sourcePitch, 1);
  auto dst = panelView(b, loc, destination, rowCount, columns, destinationPitch, 1);
  b.create<memref::CopyOp>(loc, src, dst);
}

void transposePanel(OpBuilder &b, Location loc, Value destination, Value source,
                    int64_t rows, int64_t columns) {
  auto src = panelView(b, loc, source, b.getIndexAttr(columns), rows,
                       1, columns);
  auto dst = panelView(b, loc, destination, b.getIndexAttr(columns), rows,
                       rows, 1);
  b.create<memref::CopyOp>(loc, src, dst);
}

namespace {
scf::ForOp enclosingStrip(Operation *read) {
  auto points = dyn_cast<scf::ForOp>(read->getParentOp());
  auto strip = points ? dyn_cast<scf::ForOp>(points->getParentOp()) : scf::ForOp{};
  return strip && strip->hasAttr("dsa.strip_mined") ? strip : scf::ForOp{};
}

struct OwnerRows {
  Value coordinate;
  int64_t extent, rows, tile;

  explicit OwnerRows(Operation &space) {
    auto fn = space.getParentOfType<func::FuncOp>();
    auto rowAxis = space.getAttrOfType<IntegerAttr>("dsa.panel_axis").getInt();
    auto axis = space.getAttrOfType<DenseI64ArrayAttr>("axes")[rowAxis];
    auto domain = cast<BlockArgument>(space.getOperand(rowAxis));
    extent = fn.getArgAttrOfType<DenseI64ArrayAttr>(domain.getArgNumber(),
                                                   "block.shape")[axis];
    coordinate = space.getRegion(0).front().getArgument(rowAxis);
    rows = space.getAttrOfType<IntegerAttr>("dsa.panel_rows").getInt();
    tile = space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch")[1];
  }

  Value live(OpBuilder &b, Location loc, Value base) const {
    Value span = b.create<arith::ConstantIntOp>(loc, rows, 64);
    if (extent % tile == 0)
      return span;
    Value end = b.create<arith::ConstantIntOp>(loc, extent, 64);
    Value zero = b.create<arith::ConstantIntOp>(loc, 0, 64);
    Value left = b.create<arith::SubIOp>(loc, end, base);
    Value remaining = b.create<arith::MaxSIOp>(loc, zero, left);
    return b.create<arith::MinSIOp>(loc, span, remaining);
  }
};

// Bind one author load to the private storage selected by placement. Keep
// staging at the access so scratch slots can be reused at their SSA lifetimes.
struct PromoteStripLoad : OpRewritePattern<memref::LoadOp> {
  PromoteStripLoad(MLIRContext *ctx, Value storage, int64_t rows, int64_t width)
      : OpRewritePattern(ctx), storage(storage), rows(rows), width(width) {}

  LogicalResult matchAndRewrite(memref::LoadOp load,
                                PatternRewriter &b) const override {
    auto offsets = load->getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets");
    auto strip = enclosingStrip(load);
    auto arg = dyn_cast<BlockArgument>(load.getMemref());
    if (!offsets || !arg || !strip)
      return failure();
    auto fn = load->getParentOfType<func::FuncOp>();
    if (arg.getOwner() != &fn.front())
      return failure();
    auto points = cast<scf::ForOp>(load->getParentOp());
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),
                                                        "block.strides");
    auto extent = strip->getAttrOfType<IntegerAttr>("dsa.strip_extent");
    if (!strides || !extent || offsets.size() != 1 || strides.empty() ||
        load.getIndices().size() != strides.size() ||
        load.getIndices().back() != points.getInductionVar())
      return b.notifyMatchFailure(load, "requires an affine strip access with placed storage");

    Location loc = load.getLoc();
    Type element = load.getType();
    auto privateView = MemRefType::get({ShapedType::kDynamic}, element,
                                       AffineMap{}, b.getStringAttr("private"));
    auto externalView = MemRefType::get({ShapedType::kDynamic}, element,
                                        AffineMap{}, b.getStringAttr("external"));
    auto staging = b.create<scf::ExecuteRegionOp>(loc, TypeRange{privateView});
    {
      OpBuilder::InsertionGuard guard(b);
      b.createBlock(&staging.getRegion());
      auto c = [&](int64_t n) -> Value {
        return b.create<arith::ConstantIntOp>(loc, n, 64);
      };
      auto coordinate = [&](Value v) -> Value {
        return b.create<arith::IndexCastOp>(loc, b.getI64Type(), v);
      };
      Value base = coordinate(strip.getInductionVar());
      Value end = strip->hasAttr("dsa.paged_bounds")
          ? coordinate(strip.getUpperBound()) : c(extent.getInt());
      Value span = c(width);
      Value remaining = b.create<arith::SubIOp>(loc, end, base);
      Value live = b.create<arith::MinSIOp>(loc, span, remaining);
      SmallVector<Value> indices, pitches;
      for (Value v : load.getIndices().drop_back())
        indices.push_back(coordinate(v));
      indices.push_back(base);
      for (int64_t stride : strides.asArrayRef())
        pitches.push_back(c(stride));
      Value source = b.create<LinearAddressOp>(loc, externalView, load.getMemref(),
                                               indices, pitches);
      Value slot = b.create<LocalViewOp>(loc, privateView, storage, c(offsets[0]));
      Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(element));
      b.create<LocalFillOp>(loc, slot, span, zero);
      copyPanel(b, loc, slot, source, live, 1, 1, strides.asArrayRef().back());
      Value one = b.create<arith::ConstantIndexOp>(loc, 1);
      Value endRow = b.create<arith::ConstantIndexOp>(loc, rows);
      b.create<scf::ForOp>(loc, one, endRow, one, ValueRange{},
          [&](OpBuilder &body, Location loc, Value row, ValueRange) {
            Value r = body.create<arith::IndexCastOp>(loc, body.getI64Type(), row);
            Value out = body.create<LinearAddressOp>(
                loc, privateView, slot, ValueRange{r}, ValueRange{span});
            body.create<TransferOp>(loc, out, slot, span, false);
            body.create<scf::YieldOp>(loc);
          });
      b.create<scf::YieldOp>(loc, slot);
    }
    Value lane = b.create<arith::SubIOp>(loc, points.getInductionVar(),
                                        strip.getInductionVar());
    b.replaceOpWithNewOp<memref::LoadOp>(load, staging.getResult(0), ValueRange{lane});
    return success();
  }

  Value storage;
  int64_t rows, width;
};

struct PromoteSliceRead : OpRewritePattern<OrderedSliceRead> {
  PromoteSliceRead(MLIRContext *ctx, Operation &space, Value storage)
      : OpRewritePattern(ctx), space(space), storage(storage) {}

  LogicalResult matchAndRewrite(OrderedSliceRead read,
                                PatternRewriter &b) const override {
    if (read->hasAttr("dsa.panel_paged"))
      return failure();
    auto offsets = read->getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets");
    auto view = dyn_cast<BlockArgument>(read.getView());
    auto strip = enclosingStrip(read);
    Block &owner = space.getRegion(0).front();
    if (!offsets || !view || (read->getBlock() != &owner && !strip))
      return failure();
    auto fn = read->getParentOfType<func::FuncOp>();
    if (view.getOwner() != &fn.front())
      return failure();
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                        "block.strides");
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                      "block.shape");
    if (!strides || !shape || shape.size() < 2 || read.getIndices().empty() ||
        read.getIndices().size() != shape.size() - 1 ||
        (offsets.size() != 1 && offsets.size() != 2))
      return b.notifyMatchFailure(read, "requires a placed rectangular slice");
    auto rowsFact = strip ? "dsa.panel_span" : "dsa.panel_rows";
    int64_t rows = space.getAttrOfType<IntegerAttr>(rowsFact).getInt();
    int64_t columns = shape.asArrayRef().back();
    int64_t pitch = columns;
    if (auto pitches = space.getAttrOfType<DenseI64ArrayAttr>("dsa.panel_pitches"))
      for (size_t i = 0; i < pitches.size(); i += 2)
        if (pitches[i] == columns)
          pitch = pitches[i + 1];
    unsigned axis = read.getIndices().size() - 1;
    Value origin;
    Value shift;
    int64_t extent, tile;
    if (strip) {
      auto points = cast<scf::ForOp>(read->getParentOp());
      auto offset = panelCoordinateOffset(read.getIndices()[axis],
                                          points.getInductionVar());
      if (!offset)
        return failure();
      shift = *offset;
      origin = strip.getInductionVar();
      extent = strip->getAttrOfType<IntegerAttr>("dsa.strip_extent").getInt();
      tile = rows;
    } else {
      auto ownerRows = OwnerRows(space);
      auto it = llvm::find(read.getIndices(), ownerRows.coordinate);
      if (it == read.getIndices().end())
        return failure();
      axis = it - read.getIndices().begin();
      origin = *it;
      extent = ownerRows.extent;
      tile = ownerRows.tile;
    }

    Location loc = read.getLoc();
    Type element = read.getValues().getType().getElementType();
    auto privateView = MemRefType::get({ShapedType::kDynamic}, element,
                                      AffineMap{}, b.getStringAttr("private"));
    auto externalView = MemRefType::get({ShapedType::kDynamic}, element,
                                       AffineMap{}, b.getStringAttr("external"));
    SmallVector<Type, 2> resultTypes(offsets.size(), privateView);
    auto stage = b.create<scf::ExecuteRegionOp>(loc, resultTypes);
    {
      OpBuilder::InsertionGuard guard(b);
      b.createBlock(&stage.getRegion());
      auto c = [&](int64_t n) -> Value {
        return b.create<arith::ConstantIntOp>(loc, n, 64);
      };
      auto coordinate = [&](Value value) -> Value {
        return value.getType().isIndex()
            ? b.create<arith::IndexCastOp>(loc, b.getI64Type(), value).getResult()
            : value;
      };
      SmallVector<Value> coords, pitches;
      Value first = coordinate(origin);
      for (auto [i, v] : llvm::enumerate(read.getIndices()))
        coords.push_back(i == axis ? first : coordinate(v));
      if (shift)
        coords[axis] = b.create<arith::AddIOp>(loc, first, coordinate(shift));
      for (int64_t stride : strides.asArrayRef().drop_back())
        pitches.push_back(c(stride));
      Value source = b.create<LinearAddressOp>(loc, externalView, view, coords, pitches);
      Value dst = b.create<LocalViewOp>(loc, privateView, storage, c(offsets[0]));
      Value live = c(rows);
      bool shiftedBounds = strip && strip->hasAttr("dsa.shifted_bounds");
      bool tail = shiftedBounds || extent % tile != 0;
      if (strip || tail) {
        Value stop = shiftedBounds ? coordinate(strip.getUpperBound()) : c(extent);
        Value remaining = b.create<arith::SubIOp>(loc, stop, first);
        if (!strip)
          remaining = b.create<arith::MaxSIOp>(loc, remaining, c(0));
        live = b.create<arith::MinSIOp>(loc, live, remaining);
      }
      auto fill = [&](OpBuilder &at) {
        Value count = at.create<arith::ConstantIntOp>(loc, rows * pitch, 64);
        Value pad = at.create<arith::ConstantOp>(loc, at.getZeroAttr(element));
        at.create<LocalFillOp>(loc, dst, count, pad);
      };
      if (pitch != columns) {
        fill(b);
        b.create<FenceOp>(loc, FenceScope::Compute);
      } else if (tail) {
        Value partial = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                                live, c(rows));
        b.create<scf::IfOp>(loc, partial, [&](OpBuilder &at, Location loc) {
          fill(at);
          at.create<scf::YieldOp>(loc);
        });
      }
      copyPanel(b, loc, dst, source, live, columns, pitch, strides[axis]);
      b.create<FenceOp>(loc, FenceScope::Transfer);
      SmallVector<Value, 2> staged{dst};
      if (offsets.size() == 2) {
        auto transposed = b.create<LocalViewOp>(loc, privateView, storage, c(offsets[1]));
        transposePanel(b, loc, transposed, dst, rows, pitch);
        b.create<FenceOp>(loc, FenceScope::Compute);
        staged.push_back(transposed);
      }
      b.create<scf::YieldOp>(loc, staged);
    }
    auto resident = panelView(b, loc, stage.getResult(0), b.getIndexAttr(rows),
                               columns, pitch, 1);
    Value index = strip
        ? b.create<arith::SubIOp>(loc, cast<scf::ForOp>(read->getParentOp())
                                          .getInductionVar(), origin).getResult()
        : b.create<arith::ConstantIndexOp>(loc, 0).getResult();
    b.modifyOpInPlace(read, [&] {
      read.getViewMutable().set(resident);
      read.getIndicesMutable().assign(ValueRange{index});
      read.setAxis(1);
    });
    return success();
  }

  Operation &space;
  Value storage;
};

struct PromoteSliceWrite : OpRewritePattern<OrderedSliceWrite> {
  PromoteSliceWrite(MLIRContext *ctx, Operation &space)
      : OpRewritePattern(ctx), space(space) {}

  LogicalResult matchAndRewrite(OrderedSliceWrite write,
                                PatternRewriter &b) const override {
    if (write->getBlock() != &space.getRegion(0).front())
      return failure();
    auto view = cast<BlockArgument>(write.getView());
    auto fn = write->getParentOfType<func::FuncOp>();
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                      "block.shape");
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                        "block.strides");
    OwnerRows rows(space);
    auto row = llvm::find(write.getIndices(), rows.coordinate);
    if (row == write.getIndices().end())
      return b.notifyMatchFailure(write, "slice destination has no owner-row coordinate");
    auto rowAxis = std::distance(write.getIndices().begin(), row);
    Location loc = write.getLoc();
    Type element = cast<MemRefType>(view.getType()).getElementType();
    auto privateView = MemRefType::get({ShapedType::kDynamic}, element,
                                      AffineMap{}, b.getStringAttr("private"));
    auto externalView = MemRefType::get({ShapedType::kDynamic}, element,
                                       AffineMap{}, b.getStringAttr("external"));
    auto storage = b.create<UnrealizedConversionCastOp>(
        loc, TypeRange{privateView, b.getIndexType()}, ValueRange{write.getValues()});
    auto stage = b.create<scf::ExecuteRegionOp>(loc, TypeRange{});
    {
      OpBuilder::InsertionGuard guard(b);
      b.createBlock(&stage.getRegion());
      SmallVector<Value> coordinates, pitches;
      for (Value index : write.getIndices())
        coordinates.push_back(index.getType().isIndex()
            ? b.create<arith::IndexCastOp>(loc, b.getI64Type(), index).getResult()
            : index);
      for (int64_t stride : strides.asArrayRef().drop_back())
        pitches.push_back(b.create<arith::ConstantIntOp>(loc, stride, 64));
      Value destination = b.create<LinearAddressOp>(loc, externalView, view,
                                                    coordinates, pitches);
      int64_t columns = shape.asArrayRef().back();
      Value count = rows.live(b, loc, coordinates[rowAxis]);
      OpFoldResult extent;
      if (auto n = getConstantIntValue(count))
        extent = b.getIndexAttr(*n);
      else
        extent = b.create<arith::IndexCastOp>(loc, b.getIndexType(), count).getResult();
      auto dst = panelView(b, loc, destination, extent, columns, strides[rowAxis], 1);
      auto src = panelView(b, loc, storage.getResult(0), extent, columns,
                           {storage.getResult(1), b.getIndexAttr(1)});
      b.create<memref::CopyOp>(loc, src, dst);
      b.create<scf::YieldOp>(loc);
    }
    b.eraseOp(write);
    return success();
  }

  Operation &space;
};

struct PromoteOwnerStore : OpRewritePattern<memref::StoreOp> {
  PromoteOwnerStore(MLIRContext *ctx, Operation &space)
      : OpRewritePattern(ctx), space(space) {}

  LogicalResult matchAndRewrite(memref::StoreOp store,
                                PatternRewriter &b) const override {
    if (store->getBlock() != &space.getRegion(0).front())
      return failure();
    auto view = cast<BlockArgument>(store.getMemref());
    auto fn = store->getParentOfType<func::FuncOp>();
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                        "block.strides");
    OwnerRows rows(space);
    Location loc = store.getLoc();
    Type element = store.getValue().getType();
    auto privateView = MemRefType::get({ShapedType::kDynamic}, element,
                                      AffineMap{}, b.getStringAttr("private"));
    auto externalView = MemRefType::get({ShapedType::kDynamic}, element,
                                       AffineMap{}, b.getStringAttr("external"));
    auto storage = b.create<UnrealizedConversionCastOp>(
        loc, TypeRange{privateView}, ValueRange{store.getValue()});
    auto stage = b.create<scf::ExecuteRegionOp>(loc, TypeRange{});
    {
      OpBuilder::InsertionGuard guard(b);
      b.createBlock(&stage.getRegion());
      Value base = b.create<arith::IndexCastOp>(loc, b.getI64Type(), rows.coordinate);
      Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
      Value one = b.create<arith::ConstantIndexOp>(loc, 1);
      Value end = b.create<arith::IndexCastOp>(loc, b.getIndexType(),
                                              rows.live(b, loc, base));
      b.create<scf::ForOp>(loc, zero, end, one, ValueRange{},
          [&](OpBuilder &at, Location loc, Value iv, ValueRange) {
            Value r = at.create<arith::IndexCastOp>(loc, at.getI64Type(), iv);
            SmallVector<Value> coordinates, pitches;
            for (auto [axis, index] : llvm::enumerate(store.getIndices())) {
              Value coordinate = index == rows.coordinate
                  ? at.create<arith::AddIOp>(loc, base, r).getResult()
                  : at.create<arith::IndexCastOp>(loc, at.getI64Type(), index).getResult();
              coordinates.push_back(coordinate);
              pitches.push_back(at.create<arith::ConstantIntOp>(loc, strides[axis], 64));
            }
            Value out = at.create<LinearAddressOp>(loc, externalView, view,
                                                    coordinates, pitches);
            Value value = at.create<LoadElementOp>(loc, element, storage.getResult(0), r);
            Value offset = at.create<arith::ConstantIntOp>(loc, 0, 64);
            at.create<StoreElementOp>(loc, out, offset, value);
            at.create<scf::YieldOp>(loc);
          });
      b.create<scf::YieldOp>(loc);
    }
    b.eraseOp(store);
    return success();
  }

  Operation &space;
};

struct PlacePanelCarries : OpRewritePattern<scf::ForOp> {
  PlacePanelCarries(MLIRContext *ctx, Value storage)
      : OpRewritePattern(ctx), storage(storage) {}

  LogicalResult matchAndRewrite(scf::ForOp strip,
                                PatternRewriter &b) const override {
    auto offsets = strip->getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets");
    if (!strip->hasAttr("dsa.strip_mined") || !offsets ||
        offsets.size() != strip.getNumResults() || !strip.getNumResults())
      return failure();
    SmallVector<unsigned> placed;
    SmallVector<Type> types;
    for (auto [k, carry] : llvm::enumerate(strip.getResults())) {
      auto type = panelPlacement(carry);
      if (!type)
        continue;
      if (auto cast = strip.getInitArgs()[k]
                          .getDefiningOp<UnrealizedConversionCastOp>();
          cast &&
          cast.getInputs().front().getDefiningOp<scf::ExecuteRegionOp>())
        return failure();
      if (type.getRank() < 1 || type.getRank() > 2)
        return b.notifyMatchFailure(strip, "carry has no placed owner view");
      placed.push_back(k);
      types.push_back(type);
    }
    if (placed.empty())
      return failure();

    Location loc = strip.getLoc();
    SmallVector<Value> seeds;
    for (unsigned k : placed) {
      Value seed = strip.getInitArgs()[k];
      Value input = seed;
      if (!panelPlacement(seed) && isa<RankedTensorType>(seed.getType()))
        input = panelSource(seed);
      if (auto type = panelPlacement(input))
        input = b.create<UnrealizedConversionCastOp>(loc, TypeRange{type},
                                                     ValueRange{input}).getResult(0);
      seeds.push_back(input);
    }
    auto stage = b.create<scf::ExecuteRegionOp>(loc, types);
    {
      OpBuilder::InsertionGuard guard(b);
      b.createBlock(&stage.getRegion());
      auto c = [&](int64_t n) -> Value {
        return b.create<arith::ConstantIntOp>(loc, n, 64);
      };
      SmallVector<Value> views;
      for (auto [k, seed] : llvm::enumerate(seeds)) {
        auto type = cast<MemRefType>(types[k]);
        Value dst =
            b.create<LocalViewOp>(loc, type, storage, c(offsets[placed[k]]));
        views.push_back(dst);
        auto online = strip->getAttrOfType<IntegerAttr>("dsa.online_mass_result");
        if (online && online.getInt() == placed[k])
          continue;
        auto [strides, offset] = type.getStridesAndOffset();
        int64_t cells = type.getDimSize(0) * strides.front();
        if (auto seedType = dyn_cast<MemRefType>(seed.getType())) {
          if (seedType.getRank() == type.getRank()) {
            b.create<TransferOp>(loc, dst, seed, c(cells), false);
            continue;
          }
          Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
          Value one = b.create<arith::ConstantIndexOp>(loc, 1);
          Value rows = b.create<arith::ConstantIndexOp>(loc, type.getDimSize(0));
          Value pitch = c(strides.front());
          b.create<scf::ForOp>(loc, zero, rows, one, ValueRange{},
              [&](OpBuilder &at, Location loc, Value iv, ValueRange) {
                Value r = at.create<arith::IndexCastOp>(loc, at.getI64Type(), iv);
                Value out = at.create<LinearAddressOp>(
                    loc, type, dst, ValueRange{r}, ValueRange{pitch});
                Value fill = at.create<LoadElementOp>(
                    loc, type.getElementType(), seed, r);
                at.create<LocalFillOp>(loc, out, pitch, fill);
                at.create<scf::YieldOp>(loc);
              });
        } else {
          b.create<LocalFillOp>(loc, dst, c(cells), seed);
        }
      }
      b.create<FenceOp>(loc, FenceScope::Compute);
      b.create<scf::YieldOp>(loc, views);
    }
    SmallVector<Value> inputs(strip.getInitArgs());
    for (auto [k, view] : llvm::zip_equal(placed, stage.getResults()))
      inputs[k] = b.create<UnrealizedConversionCastOp>(
                       loc, strip.getResult(k).getType(), view)
                      .getResult(0);
    b.modifyOpInPlace(strip,
                      [&] { strip.getInitArgsMutable().assign(inputs); });
    return success();
  }

  Value storage;
};

void eraseCopy(memref::CopyOp op, memref::ReinterpretCastOp dst,
               memref::ReinterpretCastOp src, PatternRewriter &b) {
  b.eraseOp(op);
  if (src != dst && src->use_empty())
    b.eraseOp(src);
  if (dst->use_empty())
    b.eraseOp(dst);
}

struct TransposedPanelCopy : OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp op,
                                PatternRewriter &b) const override {
    auto dst = op.getTarget().getDefiningOp<memref::ReinterpretCastOp>();
    auto src = op.getSource().getDefiningOp<memref::ReinterpretCastOp>();
    auto local = b.getStringAttr("private");
    if (!dst || !src || !dst.getType().hasStaticShape() ||
        dst.getType().getRank() != 2 || dst.getType().getShape() != src.getType().getShape() ||
        dst.getType().getMemorySpace() != local || src.getType().getMemorySpace() != local)
      return failure();
    auto [columns, rows] = std::pair{dst.getType().getDimSize(0),
                                    dst.getType().getDimSize(1)};
    if (rows <= 0 || columns <= 0 ||
        getConstantIntValue(src.getMixedOffsets().front()) != 0 ||
        getConstantIntValue(dst.getMixedOffsets().front()) != 0 ||
        getConstantIntValue(src.getMixedStrides()[0]) != 1 ||
        getConstantIntValue(src.getMixedStrides()[1]) != columns ||
        getConstantIntValue(dst.getMixedStrides()[0]) != rows ||
        getConstantIntValue(dst.getMixedStrides()[1]) != 1)
      return failure();
    auto loc = op.getLoc();
    auto height = b.create<arith::ConstantIntOp>(loc, rows, 64);
    auto width = b.create<arith::ConstantIntOp>(loc, columns, 64);
    b.create<TransposePanelOp>(loc, dst.getSource(), src.getSource(), height,
                               width);
    eraseCopy(op, dst, src, b);
    return success();
  }
};

struct PanelCopy {
  memref::ReinterpretCastOp dst, src;
  OpFoldResult rows;
  int64_t columns, dstPitch, srcPitch;

  static FailureOr<PanelCopy> get(memref::CopyOp copy) {
    auto dst = copy.getTarget().getDefiningOp<memref::ReinterpretCastOp>();
    auto src = copy.getSource().getDefiningOp<memref::ReinterpretCastOp>();
    if (!dst || !src || dst.getType().getRank() != 2 ||
        src.getType().getRank() != 2)
      return failure();
    auto sizes = src.getMixedSizes();
    if (!llvm::equal(sizes, dst.getMixedSizes()) ||
        getConstantIntValue(src.getMixedOffsets().front()) != 0 ||
        getConstantIntValue(dst.getMixedOffsets().front()) != 0)
      return failure();
    auto columns = getConstantIntValue(sizes[1]);
    auto dp = getConstantIntValue(dst.getMixedStrides()[0]);
    auto sp = getConstantIntValue(src.getMixedStrides()[0]);
    if (!columns || !dp || !sp || *columns <= 0 ||
        getConstantIntValue(dst.getMixedStrides()[1]) != 1 ||
        getConstantIntValue(src.getMixedStrides()[1]) != 1)
      return failure();
    int64_t bytes = llvm::divideCeil(dst.getType().getElementTypeBitWidth(), 8u);
    if (*columns > INT32_MAX / bytes || *dp > INT32_MAX / bytes ||
        *sp > INT32_MAX / bytes || *dp < *columns || *sp < *columns)
      return failure();
    return PanelCopy{dst, src, sizes[0], *columns, *dp, *sp};
  }

  Value rowCount(PatternRewriter &b, Location loc) const {
    if (auto count = getConstantIntValue(rows))
      return b.create<arith::ConstantIntOp>(loc, *count, 64);
    Value v = cast<Value>(rows);
    if (auto cast = v.getDefiningOp<arith::IndexCastOp>();
        cast && cast.getIn().getType().isInteger(64))
      return cast.getIn();
    return b.create<arith::IndexCastOp>(loc, b.getI64Type(), v);
  }

};

struct ContiguousPanelCopy : OpRewritePattern<memref::CopyOp> {
  ContiguousPanelCopy(MLIRContext *context) : OpRewritePattern(context, 2) {}

  LogicalResult matchAndRewrite(memref::CopyOp op,
                                PatternRewriter &b) const override {
    auto copy = PanelCopy::get(op);
    if (failed(copy))
      return failure();
    auto rows = getConstantIntValue(copy->rows);
    if (rows && !*rows) {
      eraseCopy(op, copy->dst, copy->src, b);
      return success();
    }
    bool contiguous = copy->dstPitch == copy->columns && copy->srcPitch == copy->columns;
    if (!contiguous && rows != 1)
      return b.notifyMatchFailure(op, "rows are not contiguous in both views");
    Location loc = op.getLoc();
    Value count = rows
        ? b.create<arith::ConstantIntOp>(loc, *rows * copy->columns, 64).getResult()
        : b.create<arith::MulIOp>(
              loc, copy->rowCount(b, loc),
              b.create<arith::ConstantIntOp>(loc, copy->columns, 64)).getResult();
    b.create<TransferOp>(loc, copy->dst.getSource(), copy->src.getSource(), count, false);
    eraseCopy(op, copy->dst, copy->src, b);
    return success();
  }
};

struct StridedPanelCopy : OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp op,
                                PatternRewriter &b) const override {
    auto copy = PanelCopy::get(op);
    if (failed(copy))
      return b.notifyMatchFailure(op, "requires unit element strides and valid DMA pitches");
    Location loc = op.getLoc();
    auto c = [&](OpBuilder &at, int64_t n) -> Value {
      return at.create<arith::ConstantIntOp>(loc, n, 64);
    };
    Value rows = copy->rowCount(b, loc);
    Value dst = copy->dst.getSource(), src = copy->src.getSource();
    auto emit = [&](OpBuilder &at) {
      Value additional = at.create<arith::SubIOp>(loc, rows, c(at, 1));
      at.create<StridedTransferOp>(loc, dst, src, c(at, copy->columns),
                                   c(at, copy->dstPitch), c(at, copy->srcPitch),
                                   additional, false);
    };
    if (getConstantIntValue(copy->rows)) {
      emit(b);
    } else {
      Value nonempty = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                              rows, c(b, 0));
      b.create<scf::IfOp>(loc, nonempty, [&](OpBuilder &at, Location l) {
        emit(at);
        at.create<scf::YieldOp>(l);
      });
    }
    eraseCopy(op, copy->dst, copy->src, b);
    return success();
  }
};
} // namespace

LogicalResult promotePanelAccesses(Operation &space, Value storage) {
  SmallVector<Operation *> reads;
  space.walk([&](memref::LoadOp load) {
    if (enclosingStrip(load) && load->hasAttr("dsa.member_offsets"))
      reads.push_back(load);
  });
  space.walk([&](OrderedSliceRead read) {
    if (!read->hasAttr("dsa.panel_paged") &&
        (read->getBlock() == &space.getRegion(0).front() || enclosingStrip(read)))
      reads.push_back(read);
  });
  Block &owners = space.getRegion(0).front();
  for (Operation &op : owners.without_terminator())
    if (isa<OrderedSliceWrite, memref::StoreOp>(op) || op.hasAttr("dsa.strip_mined"))
      reads.push_back(&op);
  RewritePatternSet patterns(space.getContext());
  int64_t rows = space.getAttrOfType<IntegerAttr>("dsa.panel_rows").getInt();
  int64_t span = space.getAttrOfType<IntegerAttr>("dsa.panel_span").getInt();
  patterns.add<PromoteStripLoad>(space.getContext(), storage, rows, span);
  patterns.add<PromoteSliceRead>(space.getContext(), space, storage);
  patterns.add<PromoteSliceWrite, PromoteOwnerStore>(space.getContext(), space);
  patterns.add<PlacePanelCarries>(space.getContext(), storage);
  GreedyRewriteConfig config;
  config.fold = false;
  config.cseConstants = false;
  config.strictMode = GreedyRewriteStrictness::ExistingOps;
  config.enableRegionSimplification = GreedySimplifyRegionLevel::Disabled;
  if (failed(applyOpPatternsGreedily(reads, std::move(patterns), config)))
    return failure();
  auto unpromoted = space.walk([](memref::LoadOp load) {
    if (enclosingStrip(load) && load->hasAttr("dsa.member_offsets")) {
      load.emitOpError("could not promote the selected strip load");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (unpromoted.wasInterrupted())
    return failure();
  for (auto strip : owners.getOps<scf::ForOp>()) {
    if (!strip->hasAttr("dsa.strip_mined"))
      continue;
    for (auto [result, input] :
         llvm::zip_equal(strip.getResults(), strip.getInitArgs())) {
      if (!panelPlacement(result))
        continue;
      auto binding = input.getDefiningOp<UnrealizedConversionCastOp>();
      if (!binding ||
          !binding.getInputs().front().getDefiningOp<scf::ExecuteRegionOp>())
        return strip.emitOpError(
            "could not initialize the selected carry placement");
    }
  }
  return success(!space.walk([&](OrderedSliceRead read) {
    if (read->hasAttr("dsa.panel_paged") ||
        (read->getBlock() != &space.getRegion(0).front() && !enclosingStrip(read)))
      return WalkResult::advance();
    auto cast = read.getView().getDefiningOp<memref::ReinterpretCastOp>();
    if (cast && cast.getSource().getDefiningOp<scf::ExecuteRegionOp>())
      return WalkResult::advance();
    read.emitOpError("could not promote the selected rectangular read");
    return WalkResult::interrupt();
  }).wasInterrupted());
}

LogicalResult lowerPanelCopies(Operation &schedule) {
  SmallVector<Operation *> copies;
  schedule.walk([&](memref::CopyOp op) { copies.push_back(op); });
  RewritePatternSet patterns(schedule.getContext());
  patterns.add<ContiguousPanelCopy, StridedPanelCopy, TransposedPanelCopy>(
      schedule.getContext());
  GreedyRewriteConfig config;
  config.fold = false;
  config.cseConstants = false;
  config.strictMode = GreedyRewriteStrictness::ExistingOps;
  config.enableRegionSimplification = GreedySimplifyRegionLevel::Disabled;
  if (failed(applyOpPatternsGreedily(copies, std::move(patterns), config)))
    return failure();
  auto unlowered = schedule.walk([](memref::CopyOp op) {
    op.emitOpError("cannot schedule this rectangular local copy");
    return WalkResult::interrupt();
  });
  return success(!unlowered.wasInterrupted());
}
} // namespace intentdsl::dsa
