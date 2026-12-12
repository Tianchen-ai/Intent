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

// A packed engine may address a different rank than the source tensor. Expose
// the physical lane span, starting at the element offset of its first lane.
Value laneView(OpBuilder &b, Location loc, Value panel, ValueRange coordinates,
               int64_t width, ArrayRef<int64_t> strides, int64_t laneStride) {
  auto map = makeStridedLinearLayoutMap(strides, 0, b.getContext());
  Value offset = b.create<affine::AffineApplyOp>(loc, map, coordinates);
  return b.create<memref::ReinterpretCastOp>(loc, panel, OpFoldResult(offset),
      ArrayRef<OpFoldResult>{b.getIndexAttr(width)},
      ArrayRef<OpFoldResult>{b.getIndexAttr(laneStride)});
}

Value readLanes(OpBuilder &b, Location loc, Type element, int64_t width,
                Value panel, ValueRange indices, ArrayRef<int64_t> strides,
                int64_t laneStride = 1) {
  Value view = laneView(b, loc, panel, indices, width, strides, laneStride);
  auto type = VectorType::get({width}, element);
  Value zero = constIdx(b, loc, 0);
  Value pad = b.create<arith::ConstantOp>(loc, b.getZeroAttr(element));
  return b.create<vector::TransferReadOp>(loc, type, view, zero, pad, ArrayRef<bool>{true});
}

void writeLanes(OpBuilder &b, Location loc, Value panel, Value row, Value column,
                Value value, const PanelParameter &layout) {
  SmallVector<Value> coords{row};
  if (layout.strides.size() != 1)
    coords.push_back(column);
  auto width = cast<VectorType>(value.getType()).getNumElements();
  Value view = laneView(b, loc, panel, coords, width, layout.strides, layout.strides.back());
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
  auto branch = b.create<scf::IfOp>(loc, full, true);
  branch->setAttr("cpu.panel_full_tile", b.getDenseI64ArrayAttr({mr, nr}));
  Block &body = branch.getThenRegion().front();
  b.setInsertionPoint(body.getTerminator());
  return body;
}

void enterRemainder(OpBuilder &b, Block &full) {
  auto branch = cast<scf::IfOp>(full.getParentOp());
  b.setInsertionPoint(branch.getElseRegion().front().getTerminator());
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
  void contractGrid(int64_t width, int64_t rows, int64_t vectors,
                    Value rowBase, Value columnBase = {});
  Value update(OpBuilder &b, Value left, Value right, Value prior);
  SmallVector<int64_t, 2> packedLhsStrides() const {
    const auto &strides = views.front().strides;
    return {strides.front(), strides.back()};
  }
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

Value LanePanel::emitEpilogue(Value accumulator, Value column, int64_t width) {
  return epilogue.apply(
      b, loc, accumulator,
      [&](unsigned i) -> Value {
        unsigned slot = 2 + i;
        const auto &view = views[slot];
        return readLanes(b, loc, view.element, width, panelViews[slot], {column},
                         view.strides, view.strides.back());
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
      publish(results[r * vectors + v], row, column, width);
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
                              {nr, 1});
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
    enterRemainder(b, fBb);
  }

  // The BRGeMM scratch panel has a tightly packed tail (ldc == C).
  Value rowBase;
  tileLiveLanes(b, loc, argR, argC, lanes,
                [&](Value row, Value column, int64_t width) {
    Value linear = b.create<arith::AddIOp>(loc, rowBase, column);
    Value value = readLanes(b, loc, accType, width, cBuf, {linear},
                            {1});
    publish(value, row, column, width);
  }, [&](Value row, Value columnCount) {
    rowBase = b.create<arith::MulIOp>(loc, row, columnCount);
  });
}

Value LanePanel::update(OpBuilder &b, Value left, Value right, Value prior) {
  Value result;
  if (usesBf16Dot) {
    auto n = b.getAffineDimExpr(0), k = b.getAffineDimExpr(1);
    using Iter = vector::IteratorType;
    result = b.create<vector::ContractionOp>(
        loc, left, right, prior, ArrayRef<ArrayRef<AffineExpr>>{{k}, {n, k}, {n}},
        ArrayRef<Iter>{Iter::parallel, Iter::reduction});
    if (auto mode = dot.getAttr("denormal-fp-math"))
      result.getDefiningOp()->setAttr("denormal-fp-math", mode);
  } else if (usesVnni) {
    result = b.create<PanelDot4>(loc, prior.getType(), prior, left, right, packedLhsStrides(),
                                packing, nr, K);
  } else {
    if (getElementTypeOrSelf(prior).isInteger(32))
      result = b.create<arith::AddIOp>(loc, prior, b.create<arith::MulIOp>(loc, left, right));
    else
      result = b.create<vector::FMAOp>(loc, left, right, prior);
    result.getDefiningOp()->setAttr("cpu.lhs_strides", b.getDenseI64ArrayAttr(views[0].strides));
    result.getDefiningOp()->setAttr("cpu.rhs_strides", b.getDenseI64ArrayAttr(views[1].strides));
  }
  result.getDefiningOp()->setAttr(implNamedAttr.getName(), implAttr);
  return result;
}

void LanePanel::contractGrid(int64_t width, int64_t rows, int64_t vectors,
                             Value rowBase, Value columnBase) {
  bool packed = usesVnni || usesBf16Dot;
  Type accElement = (usesVnni || views[0].element.isSignlessInteger(8)) ? Type(b.getI32Type()) : b.getF32Type();
  auto accumulator = VectorType::get({width}, accElement);
  int64_t group = packed ? geometry.rhsReductionGroup : 1;
  SmallVector<Value> init(rows * vectors);
  if (packed) {
    for (int64_t col = 0; col < vectors; ++col) {
      Value correction;
      if (usesVnni) {
        Value offset = constIdx(b, loc, K * nr + 64 * col);
        Value bytes = readLanes(b, loc, b.getI8Type(), 64, panelViews[1], offset, {1});
        correction = b.create<vector::BitCastOp>(loc, accumulator, bytes);
      }
      for (int64_t r = 0; r < rows; ++r)
        init[r * vectors + col] = correction ? correction
            : b.create<arith::ConstantOp>(loc, b.getZeroAttr(accumulator)).getResult();
    }
  } else {
    std::fill(init.begin(), init.end(), b.create<arith::ConstantOp>(loc, b.getZeroAttr(accumulator)).getResult());
  }
  Value zero = constIdx(b, loc, 0), end = constIdx(b, loc, K);
  Value step = constIdx(b, loc, packed ? group : depth);
  Value innerStep = packed ? step : constIdx(b, loc, 1);
  auto reduce = [&](OpBuilder &builder, Value lo, Value hi, ValueRange previous) {
    return scf::buildLoopNest(builder, loc, lo, hi, innerStep, previous,
        [&](OpBuilder &b, Location loc, ValueRange ivs, ValueRange carry) {
      Value k = ivs.front();
      SmallVector<Value> right, next;
      for (int64_t v = 0; v < vectors; ++v) {
        if (packed) {
          Value offset = constIdx(b, loc, width * group * v);
          auto element = usesVnni ? Type(b.getI8Type()) : b.getBF16Type();
          Value value = readLanes(b, loc, element, width * group, panelViews[1], {k, offset}, {nr, 1});
          if (usesBf16Dot)
            value = b.create<vector::ShapeCastOp>(loc, VectorType::get({width, group}, element), value);
          right.push_back(value);
        } else {
          Value column = addOffset(b, loc, columnBase, v * width);
          Value value = readLanes(b, loc, views[1].element, width, panelViews[1], {k, column},
                                  views[1].strides, views[1].strides[1]);
          value.getDefiningOp()->setAttr("cpu.extents", b.getDenseI64ArrayAttr({K, N}));
          value.getDefiningOp()->setAttr("cpu.tile_axes", b.getDenseI64ArrayAttr({0}));
          value.getDefiningOp()->setAttr("cpu.tile_sizes", b.getDenseI64ArrayAttr({1}));
          right.push_back(convertMatrixElement(b, loc, value, accumulator));
        }
      }
      Value column;
      if (!packed && width > 1 && rows >= 2 && llvm::isPowerOf2_64(rows) &&
          views[0].strides.front() == 1 && rows * vectors + vectors + 2 <= 32) {
        Value input = readLanes(b, loc, views[0].element, rows, panelViews[0], {rowBase, k},
                                views[0].strides);
        column = convertMatrixElement(b, loc, input, VectorType::get({rows}, accElement));
      }
      for (int64_t r = 0; r < rows; ++r) {
        Value left;
        if (column) {
          left = b.create<vector::ShuffleOp>(loc, column, column, SmallVector<int64_t>(width, r));
        } else {
          Value row = addOffset(b, loc, rowBase, r);
          auto strides = packed ? packedLhsStrides() : views[0].strides;
          left = readLanes(b, loc, views[0].element, group, panelViews[0], {row, k}, strides);
          if (usesVnni) {
            Value word = b.create<vector::BitCastOp>(loc, VectorType::get({1}, b.getI32Type()), left);
            word = b.create<vector::ExtractOp>(loc, word, 0);
            Value mask = b.create<arith::ConstantIntOp>(loc, -2139062144LL, 32);
            Value shifted = b.create<arith::XOrIOp>(loc, word, mask);
            Value repeated = b.create<vector::BroadcastOp>(loc, accumulator, shifted);
            left = b.create<vector::BitCastOp>(loc, VectorType::get({64}, b.getIntegerType(8, false)), repeated);
          } else if (!packed) {
            Value scalar = b.create<vector::ExtractOp>(loc, left, 0);
            left = b.create<vector::BroadcastOp>(loc, accumulator, convertMatrixElement(b, loc, scalar, accElement));
          }
        }
        for (auto [v, rhs] : llvm::enumerate(right))
          next.push_back(update(b, left, rhs, carry[r * vectors + v]));
      }
      return next;
    }).results;
  };
  auto results = packed || K <= depth ? reduce(b, zero, end, init) :
      scf::buildLoopNest(b, loc, zero, end, step, init,
          [&](OpBuilder &b, Location loc, ValueRange ivs, ValueRange carry) {
        Value upper = b.create<arith::AddIOp>(loc, ivs.front(), step);
        if (K % depth)
          upper = b.create<arith::MinSIOp>(loc, upper, end);
        return reduce(b, ivs.front(), upper, carry);
      }).results;
  publishGrid(results, accumulator, rows, vectors, rowBase, columnBase);
}

void LanePanel::packedDot() {
  auto &full = appendFullTile(b, loc, argR, argC, mr, nr, false);
  contractGrid(16, mr, nr / 16, constIdx(b, loc, 0));
  enterRemainder(b, full);
  Value zero = constIdx(b, loc, 0), one = constIdx(b, loc, 1);
  Value rows = b.create<arith::IndexCastOp>(loc, b.getIndexType(), argR);
  auto loop = b.create<scf::ForOp>(loc, zero, rows, one);
  b.setInsertionPoint(loop.getBody()->getTerminator());
  contractGrid(16, 1, nr / 16, loop.getInductionVar());
}

void LanePanel::simdFma() {
  auto emitPanel = [&](int64_t columns) {
    Block &fBb = appendFullTile(b, loc, argR, argC, mr, columns, true);
    Value z0 = constIdx(b, loc, 0);
    // A partial column panel still shares each RHS vector across all rows.
    // Cover the remainder with legal SIMD widths without overreading.
    int64_t done = 0;
    for (int64_t width = lanes; width > 0 && done < columns; width /= 2) {
      int64_t vectors = (columns - done) / width;
      if (vectors) {
        contractGrid(width, mr, vectors, z0, done ? constIdx(b, loc, done) : z0);
        done += width * vectors;
      }
    }
    enterRemainder(b, fBb);
  };
  emitPanel(nr);
  if (int64_t remainder = N % nr)
    emitPanel(remainder);

  tileLiveLanes(b, loc, argR, argC, lanes,
                [&](Value row, Value column, int64_t width) {
    contractGrid(width, 1, 1, row, column);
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
  b.create<BoundPanelYield>(panel.loc, ValueRange{});
}

} // namespace intentdsl::cpu
