#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"

#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"

namespace intentdsl::cpu {
using namespace mlir;

namespace {

Value constIdx(OpBuilder &b, Location loc, int64_t v) {
  return b.create<arith::ConstantIndexOp>(loc, v);
}

Value addOffset(OpBuilder &b, Location loc, Value base, int64_t delta) {
  if (delta == 0)
    return base;
  return b.create<arith::AddIOp>(loc, base, constIdx(b, loc, delta));
}

PanelLaneAccessAttr laneAccess(OpBuilder &b, ArrayRef<int64_t> strides,
                               int64_t laneStride = 1,
                               ArrayRef<int64_t> extents = {},
                               ArrayRef<int64_t> tileAxes = {},
                               ArrayRef<int64_t> tileSizes = {}) {
  auto optional = [&](ArrayRef<int64_t> values) {
    return values.empty() ? DenseI64ArrayAttr{} : b.getDenseI64ArrayAttr(values);
  };
  return PanelLaneAccessAttr::get(b.getContext(), b.getDenseI64ArrayAttr(strides),
                                  laneStride, optional(extents),
                                  optional(tileAxes), optional(tileSizes));
}

// A packed engine may address a different rank than the source tensor. Expose
// the physical lane span, starting at the element offset of its first lane.
Value laneView(OpBuilder &b, Location loc, Value panel, ValueRange coordinates,
               int64_t width, PanelLaneAccessAttr access) {
  auto strides = access.getStrides().asArrayRef();
  auto map = makeStridedLinearLayoutMap(strides, 0, b.getContext());
  Value offset = b.create<affine::AffineApplyOp>(loc, map, coordinates);
  return b.create<memref::ReinterpretCastOp>(loc, panel, OpFoldResult(offset),
      ArrayRef<OpFoldResult>{b.getIndexAttr(width)},
      ArrayRef<OpFoldResult>{b.getIndexAttr(access.getLaneStride())});
}

Value readLanes(OpBuilder &b, Location loc, Type element, int64_t width,
                Value panel, ValueRange indices, PanelLaneAccessAttr access) {
  Value view = laneView(b, loc, panel, indices, width, access);
  auto type = VectorType::get({width}, element);
  Value zero = constIdx(b, loc, 0);
  Value pad = b.create<arith::ConstantOp>(loc, b.getZeroAttr(element));
  auto read = b.create<vector::TransferReadOp>(loc, type, view, zero, pad, ArrayRef<bool>{true});
  if (access.getExtents()) {
    read->setAttr("cpu.extents", access.getExtents());
    read->setAttr("cpu.tile_axes", access.getTileAxes());
    read->setAttr("cpu.tile_sizes", access.getTileSizes());
  }
  return read;
}

void writeLanes(OpBuilder &b, Location loc, Value panel, Value row, Value column,
                Value value, const PanelParameter &layout) {
  SmallVector<Value> coords{row};
  if (layout.strides.size() != 1)
    coords.push_back(column);
  auto width = cast<VectorType>(value.getType()).getNumElements();
  auto access = laneAccess(b, layout.strides, layout.strides.back());
  Value view = laneView(b, loc, panel, coords, width, access);
  b.create<vector::TransferWriteOp>(loc, value, view, constIdx(b, loc, 0), ArrayRef<bool>{true});
}

Block &appendFullTile(OpBuilder &b, Location loc, Value rows, Value columns,
                      int64_t mr, int64_t nr, bool checkColumns) {
  auto equal = [&](Value dimension, int64_t extent) -> Value {
    auto bound = b.create<arith::ConstantIntOp>(loc, extent, 64);
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, dimension, bound);
  };
  Value full = equal(rows, mr);
  if (checkColumns)
    full = b.create<arith::AndIOp>(loc, full, equal(columns, nr));
  auto branch = b.create<scf::IfOp>(loc, full, false);
  branch->setAttr("cpu.panel_full_tile", b.getDenseI64ArrayAttr({mr, nr}));
  Block &body = branch.getThenRegion().front();
  b.setInsertionPoint(body.getTerminator());
  return body;
}

void finishFullTile(OpBuilder &b, Location loc, Block &panel) {
  b.create<PanelReturn>(loc, b.getI32IntegerAttr(0));
  b.setInsertionPointToEnd(&panel);
}

void tileLiveLanes(OpBuilder &b, Location loc, Value rows, Value columns,
                   int64_t lanes,
                   llvm::function_ref<void(Value, Value, int64_t)> apply,
                   llvm::function_ref<void(Value, Value)> prepareRow = {}) {
  Value zero = constIdx(b, loc, 0), one = constIdx(b, loc, 1);
  Value rowCount = b.create<arith::IndexCastOp>(loc, b.getIndexType(), rows);
  Value columnCount = b.create<arith::IndexCastOp>(loc, b.getIndexType(), columns);
  Value step;
  if (!prepareRow)
    step = constIdx(b, loc, lanes);
  auto rowLoop = b.create<scf::ForOp>(loc, zero, rowCount, one);
  Value row = rowLoop.getInductionVar();
  b.setInsertionPoint(rowLoop.getBody()->getTerminator());
  if (prepareRow) {
    prepareRow(row, columnCount);
    step = constIdx(b, loc, lanes);
  }
  auto laneLoop = [&](Value begin, Value stride, int64_t width, bool full) {
    Value bound = columnCount;
    if (full)
      bound = b.create<arith::SubIOp>(loc, columnCount, constIdx(b, loc, width - 1));
    auto loop = b.create<scf::ForOp>(loc, begin, bound, stride);
    loop->setAttr("cpu.panel_tail", b.getBoolAttr(full));
    b.setInsertionPoint(loop.getBody()->getTerminator());
    apply(row, loop.getInductionVar(), width);
    b.setInsertionPoint(rowLoop.getBody()->getTerminator());
  };
  laneLoop(zero, step, lanes, true);
  Value fullColumns = b.create<arith::MulIOp>(
      loc, b.create<arith::DivSIOp>(loc, columnCount, step), step);
  laneLoop(fullColumns, one, 1, false);
}
// Bind one register-blocked or preplanned contraction to resident panel views.
struct LanePanel {
  OpBuilder &b;
  Operation &domain;
  Block &pfnBb;
  Operation &dot = calculation(domain);
  Location loc = domain.getParentOfType<func::FuncOp>().getLoc();
  StringAttr implAttr = domain.getAttrOfType<StringAttr>("cpu.implementation");
  ArrayRef<int64_t> extents = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  ArrayRef<int64_t> tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  int64_t N = extents[1], K = extents[2];
  int64_t mr = tile[0], nr = tile[1], depth = callerTileSizes(domain)[2], lanes = tile[3];
  StringAttr packingAttr = domain.getAttrOfType<StringAttr>("cpu.packing");
  StringRef packing = packingAttr ? packingAttr.getValue() : StringRef{};
  PackedPanelGeometry geometry = readPackedPanelGeometry(domain);
  MatrixEngine engine = matrixEngine(domain);
  bool usesBrgemm = engine == MatrixEngine::Brgemm;
  bool usesVnni = engine == MatrixEngine::VnniDot4;
  bool usesBf16Dot = engine == MatrixEngine::Bf16Dot;
  Type brgemmType = brgemmElementType(domain);
  MatrixEpilogue epilogue{domain};
  NamedAttribute implNamedAttr = b.getNamedAttr("ci.implementation", implAttr);
  ArrayRef<PanelParameter> views;
  SmallVector<Value> panelViews;
  Value argR, argC, argBrgH, argBrgS;

  void bind();
  scf::ForOp reductionLoop(Value lo, Value hi, Value step, ValueRange init);
  Value emitEpilogue(Value accumulator, Value column, int64_t width);
  void publish(Value result, Value row, Value column, int64_t width);
  void publishGrid(ValueRange results, VectorType type, int64_t rows,
                   int64_t vectors, Value rowBase, Value columnBase = {});
  void brgemm();
  void packedDot();
  void simdFma();
};

void LanePanel::bind() {
  for (const auto &view : views)
    panelViews.push_back(pfnBb.addArgument(view.type(), loc));
  argR = pfnBb.addArgument(b.getI64Type(), loc);
  argC = pfnBb.addArgument(b.getI64Type(), loc);
  if (usesBrgemm) {
    argBrgH = pfnBb.addArgument(b.getIndexType(), loc);
    argBrgS = pfnBb.addArgument(b.getIndexType(), loc);
  }
}

scf::ForOp LanePanel::reductionLoop(Value lo, Value hi, Value step, ValueRange init) {
  auto loop = b.create<scf::ForOp>(
      loc, lo, hi, step, init,
      [](OpBuilder &bodyBuilder, Location loc, Value, ValueRange carries) {
        bodyBuilder.create<scf::YieldOp>(loc, carries);
      });
  loop->setAttr("cpu.panel_reduction", b.getUnitAttr());
  return loop;
}

Value LanePanel::emitEpilogue(Value accumulator, Value column, int64_t width) {
  return epilogue.apply(
      b, loc, accumulator,
      [&](unsigned i) -> Value {
        unsigned slot = 2 + i;
        const auto &view = views[slot];
        return readLanes(b, loc, view.element, width, panelViews[slot], {column},
                         laneAccess(b, view.strides, view.strides.back()));
      },
      [&](Type element) { return VectorType::get({width}, element); });
}

void LanePanel::publish(Value result, Value row, Value column, int64_t width) {
  Value value = emitEpilogue(result, column, width);
  writeLanes(b, loc, panelViews.back(), row, column, value, views.back());
}

void LanePanel::publishGrid(ValueRange results, VectorType type, int64_t rows,
                            int64_t vectors, Value rowBase, Value columnBase) {
  int64_t width = type.getDimSize(0);
  for (int64_t r = 0; r < rows; ++r) {
    Value row = addOffset(b, loc, rowBase, r);
    for (int64_t v = 0; v < vectors; ++v) {
      Value column = columnBase ? addOffset(b, loc, columnBase, v * width)
                                : constIdx(b, loc, v * width);
      Value result = b.create<PanelAccumulatorRead>(
          loc, type, results[r * vectors + v]).getValue();
      publish(result, row, column, width);
    }
  }
}

void LanePanel::brgemm() {
  // BRGeMM tile path (f32, f16, bf16, s8)
  bool isInt = brgemmType.isInteger(8);
  Type accType = isInt ? Type(b.getI32Type()) : Type(b.getF32Type());
  Value cBuf = b.create<memref::AllocaOp>(
      loc, MemRefType::get({mr * nr}, accType), b.getI64IntegerAttr(64)).getResult();
  Value status = b.create<PanelBrgemm>(
      loc, b.getI32Type(), argBrgH, panelViews[0], panelViews[1], cBuf, argBrgS,
      TypeAttr::get(brgemmType), FlatSymbolRefAttr::get(implAttr),
      b.getBoolAttr(brgemmType.isBF16()));
  b.create<CheckPanelStatus>(loc, status);

  // Fast full-tile epilogue when R == mr and C == nr
  {
    Block &fBb = appendFullTile(b, loc, argR, argC, mr, nr, true);
    int64_t vecs = nr / lanes;
    auto emitFullRow = [&](Value rIdx) {
      for (int64_t v = 0; v < vecs; ++v) {
        Value cIdx = constIdx(b, loc, v * lanes);
        Value vec = readLanes(b, loc, accType, lanes, cBuf, {rIdx, cIdx},
                              laneAccess(b, {nr, 1}));
        publish(vec, rIdx, cIdx, lanes);
      }
    };
    if (mr <= 16) {
      for (int64_t r = 0; r < mr; ++r)
        emitFullRow(constIdx(b, loc, r));
    } else {
      Value lo = constIdx(b, loc, 0), hi = constIdx(b, loc, mr);
      auto loop = b.create<scf::ForOp>(loc, lo, hi, constIdx(b, loc, 1));
      b.setInsertionPoint(loop.getBody()->getTerminator());
      emitFullRow(loop.getInductionVar());
      b.setInsertionPoint(fBb.getTerminator());
    }
    finishFullTile(b, loc, pfnBb);
  }

  // The BRGeMM scratch panel has a tightly packed tail (ldc == C).
  Value rowBase;
  tileLiveLanes(b, loc, argR, argC, lanes,
                [&](Value row, Value column, int64_t width) {
    Value linear = b.create<arith::AddIOp>(loc, rowBase, column);
    Value value = readLanes(b, loc, accType, width, cBuf, {linear},
                            laneAccess(b, {1}));
    publish(value, row, column, width);
  }, [&](Value row, Value columnCount) {
    rowBase = b.create<arith::MulIOp>(loc, row, columnCount);
  });
}

void LanePanel::packedDot() {
  // Packed dot products share a register block and a row-tail loop.
  int64_t vectors = nr / 16;
  int64_t kStep = geometry.rhsReductionGroup;
  auto accumulator = VectorType::get({16}, usesBf16Dot ? Type(b.getF32Type())
                                                       : Type(b.getI32Type()));
  auto u8Vec64Ty = VectorType::get({64}, b.getIntegerType(8, false));
  Type rhsElement = usesBf16Dot ? Type(b.getBF16Type()) : Type(b.getI8Type());
  // Packed dot groups are adjacent in the logical reduction dimension.
  ArrayRef<int64_t> lhsStrides = views[0].strides;
  SmallVector<int64_t, 2> flatLhs{lhsStrides.front(), lhsStrides.back()};
  auto emitPackedBody = [&](int64_t rows, Value rBase, Block *targetBb) {
    b.setInsertionPoint(targetBb->getTerminator());
    SmallVector<Value> accs(rows * vectors);
    for (int64_t v = 0; v < vectors; ++v) {
      Value corr;
      if (usesVnni) {
        Value corrIdx = constIdx(b, loc, K * nr + 64 * v);
        corr = b.create<PanelLoadBitcast>(
            loc, accumulator, panelViews[1], ValueRange{corrIdx},
            laneAccess(b, {1}), b.getI32Type());
      }
      for (int64_t m = 0; m < rows; ++m)
        accs[m * vectors + v] =
            b.create<PanelAccumulatorInit>(loc, accumulator, corr, 16);
    }
    Value c0 = constIdx(b, loc, 0), kBound = constIdx(b, loc, K),
          step = constIdx(b, loc, kStep);
    auto kLoop = reductionLoop(c0, kBound, step, accs);
    Value kIv = kLoop.getInductionVar();
    b.setInsertionPoint(kLoop.getBody()->getTerminator());
    SmallVector<Value> next(accs.size());
    SmallVector<Value> bVecs(vectors);
    for (int64_t v = 0; v < vectors; ++v) {
      Value vOff = constIdx(b, loc, 16 * kStep * v);
      bVecs[v] = readLanes(b, loc, rhsElement, 16 * kStep, panelViews[1],
                           {kIv, vOff}, laneAccess(b, {nr, 1}));
      if (usesBf16Dot)
        bVecs[v] = b.create<vector::ShapeCastOp>(
            loc, VectorType::get({16, 2}, b.getBF16Type()), bVecs[v]);
    }
    for (int64_t m = 0; m < rows; ++m) {
      Value rCoord = addOffset(b, loc, rBase, m);
      auto access = laneAccess(b, flatLhs);
      Value aVec =
          usesBf16Dot
              ? readLanes(b, loc, b.getBF16Type(), 2, panelViews[0],
                          {rCoord, kIv}, access)
              : b.create<PanelLoadDot4Lhs>(
                    loc, u8Vec64Ty, panelViews[0], ValueRange{rCoord, kIv},
                    access).getValue();
      for (int64_t v = 0; v < vectors; ++v) {
        Value slot = kLoop.getRegionIterArgs()[m * vectors + v];
        Value cur =
            b.create<PanelAccumulatorRead>(loc, accumulator, slot)->getResult(0);
        Value upd;
        if (usesBf16Dot) {
          auto n = b.getAffineDimExpr(0), k = b.getAffineDimExpr(1);
          auto map = [&](ArrayRef<AffineExpr> axes) {
            return AffineMapAttr::get(
                AffineMap::get(2, 0, axes, b.getContext()));
          };
          auto contraction = b.create<vector::ContractionOp>(
              loc, accumulator, aVec, bVecs[v], cur,
              b.getArrayAttr({map({k}), map({n, k}), map({n})}),
              b.getArrayAttr({vector::IteratorTypeAttr::get(
                                  b.getContext(), vector::IteratorType::parallel),
                              vector::IteratorTypeAttr::get(
                                  b.getContext(), vector::IteratorType::reduction)}));
          contraction->setAttr(implNamedAttr.getName(), implAttr);
          if (auto mode = dot.getAttr("denormal-fp-math"))
            contraction->setAttr("denormal-fp-math", mode);
          upd = contraction;
        } else {
          auto native = b.create<PanelDot4>(loc, accumulator, cur, aVec, bVecs[v],
                                            flatLhs, packing, nr, K);
          native->setAttr(implNamedAttr.getName(), implAttr);
          upd = native;
        }
        next[m * vectors + v] = b.create<PanelAccumulatorUpdate>(
            loc, accumulator, slot, upd);
      }
    }
    kLoop.getBody()->getTerminator()->setOperands(next);
    b.setInsertionPointAfter(kLoop);
    publishGrid(kLoop.getResults(), accumulator, rows, vectors, rBase);
  };

  {
    Block &fBb = appendFullTile(b, loc, argR, argC, mr, nr, false);
    emitPackedBody(mr, constIdx(b, loc, 0), &fBb);
    finishFullTile(b, loc, pfnBb);
  }
  Value c0 = constIdx(b, loc, 0), c1 = constIdx(b, loc, 1);
  Value rBound =
      b.create<arith::IndexCastOp>(loc, b.getIndexType(), argR).getResult();
  auto rLoop = b.create<scf::ForOp>(loc, c0, rBound, c1);
  Block &rBb = *rLoop.getBody();
  Value rIv = rLoop.getInductionVar();
  emitPackedBody(1, rIv, &rBb);
}

void LanePanel::simdFma() {
  // Native SIMD FMA path
  bool isInt = views[0].element.isSignlessInteger(8);
  Type accType = isInt ? Type(b.getI32Type()) : Type(b.getF32Type());
  auto emitSimdBody = [&](int64_t w, int64_t rows, int64_t vectors,
                          Value rBase, Value cBase, Block *targetBb) {
    b.setInsertionPoint(targetBb->getTerminator());
    auto accVecTy = VectorType::get({w}, accType);
    SmallVector<Value> accs(rows * vectors);
    for (int64_t r = 0; r < rows; ++r)
      for (int64_t v = 0; v < vectors; ++v)
        accs[r * vectors + v] =
            b.create<PanelAccumulatorInit>(loc, accVecTy, Value{}, w);

    Value c0 = constIdx(b, loc, 0), kTotal = constIdx(b, loc, K),
          kStep = constIdx(b, loc, depth), c1 = constIdx(b, loc, 1);
    scf::ForOp blockLoop;
    Value kLb = c0, kUb = kTotal;
    ValueRange initial(accs);
    if (K > depth) {
      blockLoop = reductionLoop(c0, kTotal, kStep, initial);
      b.setInsertionPoint(blockLoop.getBody()->getTerminator());
      kLb = blockLoop.getInductionVar();
      kUb = b.create<arith::AddIOp>(loc, kLb, kStep);
      if (K % depth)
        kUb = b.create<arith::MinSIOp>(loc, kUb, kTotal);
      initial = blockLoop.getRegionIterArgs();
    }
    auto kLoop = reductionLoop(kLb, kUb, c1, initial);
    Value kIv = kLoop.getInductionVar();
    b.setInsertionPoint(kLoop.getBody()->getTerminator());
    SmallVector<Value> next(accs.size());

    SmallVector<Value> bVecs(vectors);
    for (int64_t v = 0; v < vectors; ++v) {
      Value cCoord = addOffset(b, loc, cBase, v * w);
      Value raw = readLanes(
          b, loc, views[1].element, w, panelViews[1], {kIv, cCoord},
          laneAccess(b, views[1].strides, views[1].strides[1],
                     {K, N}, {0}, {1}));
      bVecs[v] = b.create<PanelVectorCast>(loc, accVecTy, raw, w, false);
    }
    bool contigLhsRows = w > 1 && rows >= 2 && (rows & (rows - 1)) == 0 &&
                         views[0].strides[0] == 1 &&
                         (rows * vectors + vectors + 2 <= 32);
    Value aColVec;
    if (contigLhsRows) {
      Value aRawCol = readLanes(b, loc, views[0].element, rows, panelViews[0],
                                {rBase, kIv}, laneAccess(b, views[0].strides));
      aColVec = b.create<PanelVectorCast>(
          loc, VectorType::get({rows}, accType), aRawCol, rows, false);
    }
    for (int64_t r = 0; r < rows; ++r) {
      Value aVec;
      if (contigLhsRows) {
        aVec = b.create<PanelBroadcastLane>(loc, accVecTy, aColVec, w, r);
      } else {
        Value rCoord = addOffset(b, loc, rBase, r);
        Value aSca = readLanes(b, loc, views[0].element, 1, panelViews[0],
                               {rCoord, kIv}, laneAccess(b, views[0].strides));
        aVec = b.create<PanelVectorCast>(loc, accVecTy, aSca, w, true);
      }
      for (int64_t v = 0; v < vectors; ++v) {
        Value slot = kLoop.getRegionIterArgs()[r * vectors + v];
        Value cur = b.create<PanelAccumulatorRead>(loc, accVecTy, slot)->getResult(0);
        auto upd = b.create<PanelFma>(loc, accVecTy, cur, aVec, bVecs[v], isInt,
                                      views[0].strides, views[1].strides);
        upd->setAttr(implNamedAttr.getName(), implAttr);
        next[r * vectors + v] = b.create<PanelAccumulatorUpdate>(
            loc, accVecTy, slot, upd);
      }
    }
    kLoop.getBody()->getTerminator()->setOperands(next);
    ValueRange outputs = kLoop.getResults();
    if (blockLoop) {
      blockLoop.getBody()->getTerminator()->setOperands(outputs);
      outputs = blockLoop.getResults();
      b.setInsertionPointAfter(blockLoop);
    } else {
      b.setInsertionPointAfter(kLoop);
    }

    publishGrid(outputs, accVecTy, rows, vectors, rBase, cBase);
  };

  auto emitPanel = [&](int64_t columns) {
    Block &fBb = appendFullTile(b, loc, argR, argC, mr, columns, true);
    Value z0 = constIdx(b, loc, 0);
    // A partial column panel still shares each RHS vector across all rows.
    // Cover the remainder with legal SIMD widths without overreading.
    int64_t done = 0;
    for (int64_t width = lanes; width > 0 && done < columns; width /= 2) {
      int64_t vectors = (columns - done) / width;
      if (vectors) {
        emitSimdBody(width, mr, vectors, z0, done ? constIdx(b, loc, done) : z0, &fBb);
        done += width * vectors;
      }
    }
    finishFullTile(b, loc, pfnBb);
  };
  emitPanel(nr);
  if (int64_t remainder = N % nr)
    emitPanel(remainder);

  tileLiveLanes(b, loc, argR, argC, lanes,
                [&](Value row, Value column, int64_t width) {
    emitSimdBody(width, 1, 1, row, column, b.getInsertionBlock());
  });
}
} // namespace

void materializeLanePanel(OpBuilder &b, Operation &domain,
                          ArrayRef<PanelParameter> views, Block &body) {
  LanePanel panel{b, domain, body};
  panel.views = views;
  panel.bind();
  if (panel.usesBrgemm)
    panel.brgemm();
  else if (panel.usesVnni || panel.usesBf16Dot)
    panel.packedDot();
  else
    panel.simdFma();
  b.setInsertionPointToEnd(&body);
  b.create<PanelReturn>(panel.loc, b.getI32IntegerAttr(0));
  b.create<BoundPanelYield>(panel.loc, ValueRange{});
}

} // namespace intentdsl::cpu
