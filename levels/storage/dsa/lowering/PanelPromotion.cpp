#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "mlir/Dialect/Arith/IR/Arith.h"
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

static memref::ReinterpretCastOp panelView(OpBuilder &b, Location loc,
                                           Value base, OpFoldResult rows,
                                           int64_t columns,
                                           ArrayRef<int64_t> strides) {
  auto original = cast<MemRefType>(base.getType());
  auto layout = StridedLayoutAttr::get(b.getContext(), 0, strides);
  int64_t extent = getConstantIntValue(rows).value_or(ShapedType::kDynamic);
  auto type = MemRefType::get({extent, columns}, original.getElementType(),
                              layout, original.getMemorySpace());
  return b.create<memref::ReinterpretCastOp>(
      loc, type, base, b.getIndexAttr(0),
      ArrayRef<OpFoldResult>{rows, b.getIndexAttr(columns)},
      ArrayRef<OpFoldResult>{b.getIndexAttr(strides[0]),
                             b.getIndexAttr(strides[1])});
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
  auto src = panelView(b, loc, source, rowCount, columns, {sourcePitch, 1});
  auto dst = panelView(b, loc, destination, rowCount, columns,
                       {destinationPitch, 1});
  b.create<memref::CopyOp>(loc, src, dst);
}

void transposePanel(OpBuilder &b, Location loc, Value destination, Value source,
                    int64_t rows, int64_t columns) {
  auto src = panelView(b, loc, source, b.getIndexAttr(columns), rows,
                       {1, columns});
  auto dst = panelView(b, loc, destination, b.getIndexAttr(columns), rows,
                       {rows, 1});
  b.create<memref::CopyOp>(loc, src, dst);
}

namespace {
scf::ForOp enclosingStrip(Operation *read) {
  auto points = dyn_cast<scf::ForOp>(read->getParentOp());
  auto strip = points ? dyn_cast<scf::ForOp>(points->getParentOp()) : scf::ForOp{};
  return strip && strip->hasAttr("dsa.strip_mined") ? strip : scf::ForOp{};
}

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
    Value point = read.getIndices().back();
    Value origin = strip ? strip.getInductionVar() : point;
    int64_t extent, tile;
    if (strip) {
      extent = strip->getAttrOfType<IntegerAttr>("dsa.strip_extent").getInt();
      tile = rows;
    } else {
      auto rowAxis = space.getAttrOfType<IntegerAttr>("dsa.panel_axis").getInt();
      auto axis = space.getAttrOfType<DenseI64ArrayAttr>("axes")[rowAxis];
      auto domain = cast<BlockArgument>(space.getOperand(rowAxis));
      extent = fn.getArgAttrOfType<DenseI64ArrayAttr>(domain.getArgNumber(),
                                                     "block.shape")[axis];
      tile = space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch")[1];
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
      for (Value v : read.getIndices().drop_back())
        coords.push_back(coordinate(v));
      coords.push_back(coordinate(origin));
      for (int64_t stride : strides.asArrayRef().drop_back())
        pitches.push_back(c(stride));
      Value source = b.create<LinearAddressOp>(loc, externalView, view, coords, pitches);
      Value dst = b.create<LocalViewOp>(loc, privateView, storage, c(offsets[0]));
      Value live = c(rows);
      bool tail = extent % tile != 0;
      if (strip || tail) {
        Value remaining = b.create<arith::SubIOp>(loc, c(extent), coords.back());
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
      copyPanel(b, loc, dst, source, live, columns, pitch, strides[strides.size() - 2]);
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
                               columns, {pitch, 1});
    Value index = strip ? b.create<arith::SubIOp>(loc, point, origin).getResult()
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

LogicalResult promotePanelReads(Operation &space, Value storage) {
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
  RewritePatternSet patterns(space.getContext());
  int64_t rows = space.getAttrOfType<IntegerAttr>("dsa.panel_rows").getInt();
  int64_t span = space.getAttrOfType<IntegerAttr>("dsa.panel_span").getInt();
  patterns.add<PromoteStripLoad>(space.getContext(), storage, rows, span);
  patterns.add<PromoteSliceRead>(space.getContext(), space, storage);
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
