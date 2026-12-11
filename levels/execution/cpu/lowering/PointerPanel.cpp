#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"

#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"

namespace intentdsl::cpu {
using namespace mlir;

namespace {
struct ViewDesc {
  Type element;
  SmallVector<int64_t> panelStrides;
};

Type mlirVecElemType(OpBuilder &b, StringRef dt) {
  if (dt == "bf16" || dt == "bfloat16")
    return b.getBF16Type();
  if (dt == "f16" || dt == "float16")
    return b.getF16Type();
  if (dt == "i8" || dt == "int8")
    return b.getI8Type();
  if (dt == "u8" || dt == "uint8")
    return IntegerType::get(b.getContext(), 8, IntegerType::Unsigned);
  if (dt == "f8e4m3fn" || dt == "float8_e4m3fn")
    return Float8E4M3FNType::get(b.getContext());
  if (dt == "f8e5m2" || dt == "float8_e5m2")
    return Float8E5M2Type::get(b.getContext());
  if (dt == "i32" || dt == "int32" || dt == "Int32")
    return b.getI32Type();
  return b.getF32Type();
}

VectorType mlirVecType(OpBuilder &b, int64_t width, StringRef dt) {
  return VectorType::get({std::max<int64_t>(1, width)}, mlirVecElemType(b, dt));
}

Value constIdx(OpBuilder &b, Location loc, int64_t v) {
  return b.create<arith::ConstantIndexOp>(loc, v);
}

Value addOffset(OpBuilder &b, Location loc, Value base, int64_t delta) {
  if (delta == 0)
    return base;
  return b.create<arith::AddIOp>(loc, base, constIdx(b, loc, delta));
}

Value makeAddr(OpBuilder &b, Location loc, Value ptr, ValueRange indices,
               ArrayRef<int64_t> strides, ArrayRef<int64_t> extents = {},
               ArrayRef<int64_t> tileAxes = {},
               ArrayRef<int64_t> tileSizes = {}) {
  auto optional = [&](ArrayRef<int64_t> values) {
    return values.empty() ? DenseI64ArrayAttr{} : b.getDenseI64ArrayAttr(values);
  };
  return b.create<PanelVectorAddress>(loc, b.getIndexType(), ptr, indices,
                               b.getDenseI64ArrayAttr(strides),
                               b.getI32IntegerAttr(64), optional(extents),
                               optional(tileAxes), optional(tileSizes));
}

void emitStoreOut(OpBuilder &b, Location loc, Value outPtr, Value rowCoord,
                  Value colCoord, Value val, int64_t width,
                  const ViewDesc &outView) {
  SmallVector<Value> coords;
  if (outView.panelStrides.size() == 1)
    coords.push_back(rowCoord);
  else {
    coords.push_back(rowCoord);
    coords.push_back(colCoord);
  }
  Value addr = makeAddr(b, loc, outPtr, coords, outView.panelStrides);
  b.create<PanelVectorWrite>(loc, outPtr, addr, val, width,
                         outView.panelStrides.back());
}
} // namespace

void buildPointerPanel(OpBuilder &b, func::FuncOp fn, Operation &domain,
                       Block &taskBody, Block &pfnBb) {
  auto &dot = calculation(domain);
  auto implAttr = domain.getAttrOfType<StringAttr>("cpu.implementation");
  auto extents = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  int64_t N = extents[1], K = extents[2];
  int64_t mr = tile[0], nr = tile[1], depth = tile[2], lanes = tile[3];
  auto packingAttr = domain.getAttrOfType<StringAttr>("cpu.packing");
  StringRef packing = packingAttr ? packingAttr.getValue() : StringRef();
  auto geometry = readPackedPanelGeometry(domain);
  auto engine = matrixEngine(domain);
  bool usesBrgemm = engine == MatrixEngine::Brgemm;
  bool usesVnni = engine == MatrixEngine::VnniDot4;
  bool usesBf16Dot = engine == MatrixEngine::Bf16Dot;
  bool useKcMacro = domain.hasAttr("cpu.k_block");
  Type brgemmType = brgemmElementType(domain);
  Location loc = fn.getLoc();
  MatrixEpilogue epilogue(domain);
  constexpr unsigned firstBias = 2;
  SmallVector<ViewDesc> views;
  SmallVector<Value> panelPtrs;
  for (auto view : taskBody.getOps<PanelView>()) {
    views.push_back({view.getElementType(), SmallVector<int64_t>(view.getStrides())});
    panelPtrs.push_back(pfnBb.addArgument(b.getIndexType(), loc));
  }
  Value argR = pfnBb.addArgument(b.getI64Type(), loc);
  Value argC = pfnBb.addArgument(b.getI64Type(), loc);
  Value argBrgH, argBrgS, argExtCBuf;
  if (usesBrgemm) {
    argBrgH = pfnBb.addArgument(b.getIndexType(), loc);
    argBrgS = pfnBb.addArgument(b.getIndexType(), loc);
    if (useKcMacro)
      argExtCBuf = pfnBb.addArgument(b.getIndexType(), loc);
  }
  auto reductionLoop = [&](Value lo, Value hi, Value step, ValueRange init) {
    auto loop = b.create<scf::ForOp>(
        loc, lo, hi, step, init,
        [](OpBuilder &bodyBuilder, Location loc, Value, ValueRange carries) {
          bodyBuilder.create<scf::YieldOp>(loc, carries);
        });
    loop->setAttr("cpu.panel_reduction", b.getUnitAttr());
    return loop;
  };

  auto emitEpilogue = [&](Value accumulator, Value column, int64_t width) {
    return epilogue.apply(
        b, loc, accumulator,
        [&](unsigned i) -> Value {
          unsigned slot = firstBias + i;
          const auto &view = views[slot];
          Value ptr = panelPtrs[slot];
          Value offset = makeAddr(b, loc, ptr, {column}, view.panelStrides);
          return b.create<PanelVectorRead>(
              loc, VectorType::get({width}, view.element), ptr, offset, width,
              view.panelStrides.back());
        },
        [&](Type element) { return VectorType::get({width}, element); });
  };

  auto implNamedAttr = b.getNamedAttr("ci.implementation", implAttr);

  if (usesBrgemm) {
    // BRGeMM tile path (f32, f16, bf16, s8)
    bool isInt = brgemmType.isInteger(8);
    StringRef accDtype = isInt ? "int32" : "float32";
    Value cBuf =
        useKcMacro
            ? argExtCBuf
            : b.create<PanelAccumulatorBuffer>(
                   loc, TypeRange{b.getIndexType()}, ValueRange{},
                   ArrayRef<NamedAttribute>{
                       b.getNamedAttr("dtype", TypeAttr::get(mlirVecElemType(
                                                   b, accDtype))),
                       b.getNamedAttr("count", b.getI64IntegerAttr(mr * nr)),
                       b.getNamedAttr("alignment", b.getI64IntegerAttr(64))})
                  ->getResult(0);
    Value status = b.create<PanelBrgemm>(
        loc, b.getI32Type(), argBrgH, panelPtrs[0], panelPtrs[1], cBuf, argBrgS,
        TypeAttr::get(brgemmType), FlatSymbolRefAttr::get(implAttr),
        b.getBoolAttr(brgemmType.isBF16()));
    b.create<CheckPanelStatus>(loc, status);

    // Fast full-tile epilogue when R == mr and C == nr
    {
      OperationState fullIf(loc, PanelFullTile::getOperationName());
      fullIf.addOperands({argR, argC});
      fullIf.addAttribute("rows", b.getI64IntegerAttr(mr));
      fullIf.addAttribute("cols", b.getI64IntegerAttr(nr));
      fullIf.addAttribute("check_cols", b.getBoolAttr(true));
      Block &fBb = fullIf.addRegion()->emplaceBlock();
      b.create(fullIf);
      b.setInsertionPointToEnd(&fBb);
      int64_t vecs = nr / lanes;
      auto emitFullRow = [&](Value rIdx) {
        for (int64_t v = 0; v < vecs; ++v) {
          Value cIdx = constIdx(b, loc, v * lanes);
          Value cAddr = makeAddr(b, loc, cBuf, {rIdx, cIdx}, {nr, 1});
          Value vec =
              b.create<PanelVectorRead>(
                   loc, TypeRange{mlirVecType(b, lanes, accDtype)},
                   ValueRange{cBuf, cAddr},
                   ArrayRef<NamedAttribute>{
                       b.getNamedAttr("width", b.getI64IntegerAttr(lanes)),
                       b.getNamedAttr("lane_stride", b.getI64IntegerAttr(1))})
                  ->getResult(0);
          Value epi = emitEpilogue(vec, cIdx, lanes);
          emitStoreOut(b, loc, panelPtrs.back(), rIdx, cIdx, epi, lanes,
                       views.back());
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
        b.setInsertionPointToEnd(&fBb);
      }
      b.create<PanelReturn>(loc, b.getI32IntegerAttr(0));
      b.create<end>(loc);
      b.setInsertionPointToEnd(&pfnBb);
    }

    // Dynamic R x C tail epilogue (note: ldc == C on tail tiles!)
    Value c0 = constIdx(b, loc, 0);
    Value c1 = constIdx(b, loc, 1);
    Value rBound =
        b.create<arith::IndexCastOp>(loc, b.getIndexType(), argR).getResult();
    Value cBound =
        b.create<arith::IndexCastOp>(loc, b.getIndexType(), argC).getResult();
    auto rLoop = b.create<scf::ForOp>(loc, c0, rBound, c1);
    Value rIv = rLoop.getInductionVar();
    b.setInsertionPoint(rLoop.getBody()->getTerminator());

    Value rowBase = b.create<arith::MulIOp>(loc, rIv, cBound);
    Value laneStep = constIdx(b, loc, lanes);
    // Vector tail loop: while c + lanes <= C
    OperationState wVec(loc, PanelTailLoop::getOperationName());
    wVec.addOperands({c0, cBound, laneStep});
    wVec.addAttribute("check_step", b.getBoolAttr(true));
    Block &wvBb = wVec.addRegion()->emplaceBlock();
    Value cVecIv = wvBb.addArgument(b.getIndexType(), loc);
    b.create(wVec);
    b.setInsertionPointToEnd(&wvBb);
    {
      Value flatIdx = b.create<arith::AddIOp>(loc, rowBase, cVecIv);
      Value cAddr = makeAddr(b, loc, cBuf, {flatIdx}, {1});
      Value vec =
          b.create<PanelVectorRead>(
               loc, TypeRange{mlirVecType(b, lanes, accDtype)},
               ValueRange{cBuf, cAddr},
               ArrayRef<NamedAttribute>{
                   b.getNamedAttr("width", b.getI64IntegerAttr(lanes)),
                   b.getNamedAttr("lane_stride", b.getI64IntegerAttr(1))})
              ->getResult(0);
      Value epi = emitEpilogue(vec, cVecIv, lanes);
      emitStoreOut(b, loc, panelPtrs.back(), rIv, cVecIv, epi, lanes,
                   views.back());
      b.create<end>(loc);
    }
    b.setInsertionPoint(rLoop.getBody()->getTerminator());

    // Scalar tail loop: while c < C (starting at (C // lanes) * lanes)
    Value vecDone = b.create<arith::MulIOp>(
        loc, b.create<arith::DivSIOp>(loc, cBound, laneStep), laneStep);
    OperationState wSca(loc, PanelTailLoop::getOperationName());
    wSca.addOperands({vecDone, cBound, c1});
    wSca.addAttribute("check_step", b.getBoolAttr(false));
    Block &wsBb = wSca.addRegion()->emplaceBlock();
    Value cScaIv = wsBb.addArgument(b.getIndexType(), loc);
    b.create(wSca);
    b.setInsertionPointToEnd(&wsBb);
    {
      Value flatIdx = b.create<arith::AddIOp>(loc, rowBase, cScaIv);
      Value cAddr = makeAddr(b, loc, cBuf, {flatIdx}, {1});
      Value sca =
          b.create<PanelVectorRead>(
               loc, TypeRange{mlirVecType(b, 1, accDtype)},
               ValueRange{cBuf, cAddr},
               ArrayRef<NamedAttribute>{
                   b.getNamedAttr("width", b.getI64IntegerAttr(1)),
                   b.getNamedAttr("lane_stride", b.getI64IntegerAttr(1))})
              ->getResult(0);
      Value epi = emitEpilogue(sca, cScaIv, 1);
      emitStoreOut(b, loc, panelPtrs.back(), rIv, cScaIv, epi, 1, views.back());
      b.create<end>(loc);
    }
    b.setInsertionPointToEnd(&pfnBb);
    b.create<PanelReturn>(loc, b.getI32IntegerAttr(0));
    b.create<BoundPanelYield>(loc, ValueRange{});
  } else if (usesVnni || usesBf16Dot) {
    // Packed dot products share a register block and a row-tail loop.
    int64_t vectors = nr / 16;
    int64_t kStep = geometry.rhsReductionGroup;
    auto accumulator = mlirVecType(b, 16, usesBf16Dot ? "float32" : "int32");
    auto u8Vec64Ty = mlirVecType(b, 64, "uint8");
    auto rhsVector = mlirVecType(b, 16 * kStep, usesBf16Dot ? "bf16" : "int8");
    auto loadVector = [&](Value ptr, Value address, Type type, int64_t width) {
      return b
          .create<PanelVectorRead>(
              loc, TypeRange{type}, ValueRange{ptr, address},
              ArrayRef<NamedAttribute>{
                  b.getNamedAttr("width", b.getI64IntegerAttr(width)),
                  b.getNamedAttr("lane_stride", b.getI64IntegerAttr(1))})
          ->getResult(0);
    };
    auto lhsStAttr = b.getNamedAttr(
        "lhs_strides", b.getDenseI64ArrayAttr(views[0].panelStrides));
    auto rhsPackAttr =
        b.getNamedAttr("rhs_packing", b.getStringAttr(packing));
    auto rhsPanelWAttr =
        b.getNamedAttr("rhs_panel_width", b.getI64IntegerAttr(nr));
    auto kExtentAttr = b.getNamedAttr("k_extent", b.getI64IntegerAttr(K));
    auto emitPackedBody = [&](int64_t rows, Value rBase, Block *targetBb) {
      if (!targetBb->empty() && targetBb->back().hasTrait<OpTrait::IsTerminator>())
        b.setInsertionPoint(targetBb->getTerminator());
      else
        b.setInsertionPointToEnd(targetBb);
      SmallVector<Value> accs(rows * vectors);
      for (int64_t v = 0; v < vectors; ++v) {
        Value corr;
        if (usesVnni) {
          Value corrIdx = constIdx(b, loc, K * nr + 64 * v);
          Value corrAddr = makeAddr(b, loc, panelPtrs[1], {corrIdx}, {1});
          corr = b.create<PanelLoadBitcast>(
                      loc, TypeRange{accumulator},
                      ValueRange{panelPtrs[1], corrAddr},
                      ArrayRef<NamedAttribute>{
                          b.getNamedAttr("scalar_type",
                                         TypeAttr::get(b.getI32Type())),
                          b.getNamedAttr("width", b.getI64IntegerAttr(16))})
                     ->getResult(0);
        }
        for (int64_t m = 0; m < rows; ++m)
          accs[m * vectors + v] =
              b.create<PanelAccumulatorInit>(loc, TypeRange{accumulator},
                                    corr ? ValueRange{corr} : ValueRange{},
                                    ArrayRef<NamedAttribute>{b.getNamedAttr(
                                        "width", b.getI64IntegerAttr(16))})
                  ->getResult(0);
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
        Value bAddr = makeAddr(b, loc, panelPtrs[1], {kIv, vOff}, {nr, 1});
        bVecs[v] = loadVector(panelPtrs[1], bAddr, rhsVector, 16 * kStep);
        if (usesBf16Dot)
          bVecs[v] = b.create<vector::ShapeCastOp>(
              loc, VectorType::get({16, 2}, b.getBF16Type()), bVecs[v]);
      }
      for (int64_t m = 0; m < rows; ++m) {
        Value rCoord = addOffset(b, loc, rBase, m);
        Value aAddr = makeAddr(b, loc, panelPtrs[0], {rCoord, kIv},
                               views[0].panelStrides);
        Value aVec =
            usesBf16Dot
                ? loadVector(panelPtrs[0], aAddr,
                             VectorType::get({2}, b.getBF16Type()), 2)
                : b.create<PanelLoadDot4Lhs>(loc, u8Vec64Ty, panelPtrs[0], aAddr)
                      ->getResult(0);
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
            upd = b.create<PanelDot4>(
                       loc, TypeRange{accumulator},
                       ValueRange{cur, aVec, bVecs[v]},
                       ArrayRef<NamedAttribute>{lhsStAttr, rhsPackAttr,
                                                rhsPanelWAttr, kExtentAttr,
                                                implNamedAttr})
                      ->getResult(0);
          }
          next[m * vectors + v] = b.create<PanelAccumulatorUpdate>(
              loc, accumulator, slot, upd);
        }
      }
      kLoop.getBody()->getTerminator()->setOperands(next);
      b.setInsertionPointAfter(kLoop);
      for (int64_t m = 0; m < rows; ++m) {
        Value rCoord = addOffset(b, loc, rBase, m);
        for (int64_t v = 0; v < vectors; ++v) {
          Value cCoord = constIdx(b, loc, v * 16);
          Value accVal =
              b.create<PanelAccumulatorRead>(loc, accumulator, kLoop.getResult(m * vectors + v))
                  ->getResult(0);
          Value epi = emitEpilogue(accVal, cCoord, 16);
          emitStoreOut(b, loc, panelPtrs.back(), rCoord, cCoord, epi, 16,
                       views.back());
        }
      }
    };

    {
      OperationState fullIf(loc, PanelFullTile::getOperationName());
      fullIf.addOperands({argR, argC});
      fullIf.addAttribute("rows", b.getI64IntegerAttr(mr));
      fullIf.addAttribute("cols", b.getI64IntegerAttr(nr));
      fullIf.addAttribute("check_cols", b.getBoolAttr(false));
      Block &fBb = fullIf.addRegion()->emplaceBlock();
      b.create(fullIf);
      b.setInsertionPointToEnd(&fBb);
      emitPackedBody(mr, constIdx(b, loc, 0), &fBb);
      b.create<PanelReturn>(loc, b.getI32IntegerAttr(0));
      b.create<end>(loc);
      b.setInsertionPointToEnd(&pfnBb);
    }
    Value c0 = constIdx(b, loc, 0), c1 = constIdx(b, loc, 1);
    Value rBound =
        b.create<arith::IndexCastOp>(loc, b.getIndexType(), argR).getResult();
    auto rLoop = b.create<scf::ForOp>(loc, c0, rBound, c1);
    Block &rBb = *rLoop.getBody();
    Value rIv = rLoop.getInductionVar();
    emitPackedBody(1, rIv, &rBb);
    b.setInsertionPointToEnd(&pfnBb);
    b.create<PanelReturn>(loc, b.getI32IntegerAttr(0));
    b.create<BoundPanelYield>(loc, ValueRange{});
  } else {
    // Native SIMD FMA path
    bool isInt = views[0].element.isSignlessInteger(8);
    StringRef accDtype = isInt ? "int32" : "float32";
    auto lhsStAttr = b.getNamedAttr(
        "lhs_strides", b.getDenseI64ArrayAttr(views[0].panelStrides));
    auto rhsStAttr = b.getNamedAttr(
        "rhs_strides", b.getDenseI64ArrayAttr(views[1].panelStrides));
    auto emitSimdBody = [&](int64_t w, int64_t rows, int64_t vectors,
                            Value rBase, Value cBase, Block *targetBb) {
      b.setInsertionPointToEnd(targetBb);
      auto accVecTy = mlirVecType(b, w, accDtype);
      SmallVector<Value> accs(rows * vectors);
      for (int64_t r = 0; r < rows; ++r)
        for (int64_t v = 0; v < vectors; ++v)
          accs[r * vectors + v] =
              b.create<PanelAccumulatorInit>(loc, TypeRange{accVecTy}, ValueRange{},
                                    ArrayRef<NamedAttribute>{b.getNamedAttr(
                                        "width", b.getI64IntegerAttr(w))})
                  ->getResult(0);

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
        Value bAddr =
            makeAddr(b, loc, panelPtrs[1], {kIv, cCoord}, views[1].panelStrides,
                     {K, N}, {0}, {1});
        Value raw = b.create<PanelVectorRead>(
                         loc, TypeRange{VectorType::get({w}, views[1].element)},
                         ValueRange{panelPtrs[1], bAddr},
                         ArrayRef<NamedAttribute>{
                             b.getNamedAttr("width", b.getI64IntegerAttr(w)),
                             b.getNamedAttr("lane_stride",
                                            b.getI64IntegerAttr(
                                                views[1].panelStrides[1]))})
                        ->getResult(0);
        bVecs[v] =
            b.create<PanelVectorCast>(
                 loc, TypeRange{accVecTy}, ValueRange{raw},
                 ArrayRef<NamedAttribute>{
                     b.getNamedAttr("width", b.getI64IntegerAttr(w)),
                     b.getNamedAttr("from_scalar", b.getBoolAttr(false))})
                ->getResult(0);
      }
      bool contigLhsRows = w > 1 && rows >= 2 && (rows & (rows - 1)) == 0 &&
                           views[0].panelStrides[0] == 1 &&
                           (rows * vectors + vectors + 2 <= 32);
      Value aColVec;
      if (contigLhsRows) {
        Value aColAddr =
            makeAddr(b, loc, panelPtrs[0], {rBase, kIv}, views[0].panelStrides);
        Value aRawCol =
            b.create<PanelVectorRead>(
                 loc, TypeRange{VectorType::get({rows}, views[0].element)},
                 ValueRange{panelPtrs[0], aColAddr},
                 ArrayRef<NamedAttribute>{
                     b.getNamedAttr("width", b.getI64IntegerAttr(rows)),
                     b.getNamedAttr("lane_stride", b.getI64IntegerAttr(1))})
                ->getResult(0);
        aColVec = b.create<PanelVectorCast>(
                       loc, TypeRange{mlirVecType(b, rows, accDtype)},
                       ValueRange{aRawCol},
                       ArrayRef<NamedAttribute>{
                           b.getNamedAttr("width", b.getI64IntegerAttr(rows)),
                           b.getNamedAttr("from_scalar", b.getBoolAttr(false))})
                      ->getResult(0);
      }
      for (int64_t r = 0; r < rows; ++r) {
        Value aVec;
        if (contigLhsRows) {
          aVec = b.create<PanelBroadcastLane>(
                      loc, TypeRange{accVecTy}, ValueRange{aColVec},
                      ArrayRef<NamedAttribute>{
                          b.getNamedAttr("width", b.getI64IntegerAttr(w)),
                          b.getNamedAttr("lane", b.getI64IntegerAttr(r))})
                     ->getResult(0);
        } else {
          Value rCoord = addOffset(b, loc, rBase, r);
          Value aAddr = makeAddr(b, loc, panelPtrs[0], {rCoord, kIv},
                                 views[0].panelStrides);
          Value aSca =
              b.create<PanelVectorRead>(
                   loc, TypeRange{VectorType::get({1}, views[0].element)},
                   ValueRange{panelPtrs[0], aAddr},
                   ArrayRef<NamedAttribute>{
                       b.getNamedAttr("width", b.getI64IntegerAttr(1)),
                       b.getNamedAttr("lane_stride", b.getI64IntegerAttr(1))})
                  ->getResult(0);
          aVec = b.create<PanelVectorCast>(
                      loc, TypeRange{accVecTy}, ValueRange{aSca},
                      ArrayRef<NamedAttribute>{
                          b.getNamedAttr("width", b.getI64IntegerAttr(w)),
                          b.getNamedAttr("from_scalar", b.getBoolAttr(true))})
                     ->getResult(0);
        }
        for (int64_t v = 0; v < vectors; ++v) {
          Value slot = kLoop.getRegionIterArgs()[r * vectors + v];
          Value cur = b.create<PanelAccumulatorRead>(loc, accVecTy, slot)->getResult(0);
          Value upd =
              b.create<PanelFma>(
                   loc, TypeRange{accVecTy}, ValueRange{cur, aVec, bVecs[v]},
                   ArrayRef<NamedAttribute>{
                       b.getNamedAttr("is_int", b.getBoolAttr(isInt)),
                       lhsStAttr, rhsStAttr, implNamedAttr})
                  ->getResult(0);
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

      for (int64_t r = 0; r < rows; ++r) {
        Value rCoord = addOffset(b, loc, rBase, r);
        for (int64_t v = 0; v < vectors; ++v) {
          Value cCoord = addOffset(b, loc, cBase, v * w);
          Value accVal =
              b.create<PanelAccumulatorRead>(loc, accVecTy, outputs[r * vectors + v])
                  ->getResult(0);
          Value epi = emitEpilogue(accVal, cCoord, w);
          emitStoreOut(b, loc, panelPtrs.back(), rCoord, cCoord, epi, w,
                       views.back());
        }
      }
    };

    auto emitPanel = [&](int64_t columns) {
      OperationState fullIf(loc, PanelFullTile::getOperationName());
      fullIf.addOperands({argR, argC});
      fullIf.addAttribute("rows", b.getI64IntegerAttr(mr));
      fullIf.addAttribute("cols", b.getI64IntegerAttr(columns));
      fullIf.addAttribute("check_cols", b.getBoolAttr(true));
      Block &fBb = fullIf.addRegion()->emplaceBlock();
      b.create(fullIf);
      b.setInsertionPointToEnd(&fBb);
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
      b.create<PanelReturn>(loc, b.getI32IntegerAttr(0));
      b.create<end>(loc);
      b.setInsertionPointToEnd(&pfnBb);
    };
    emitPanel(nr);
    if (int64_t remainder = N % nr)
      emitPanel(remainder);

    Value c0 = constIdx(b, loc, 0), c1 = constIdx(b, loc, 1);
    Value rBound =
        b.create<arith::IndexCastOp>(loc, b.getIndexType(), argR).getResult();
    Value cBound =
        b.create<arith::IndexCastOp>(loc, b.getIndexType(), argC).getResult();
    Value laneStep = constIdx(b, loc, lanes);

    auto rLoop = b.create<scf::ForOp>(loc, c0, rBound, c1);
    Block &rBb = *rLoop.getBody();
    Value rIv = rLoop.getInductionVar();
    b.setInsertionPoint(rBb.getTerminator());

    OperationState wVec(loc, PanelTailLoop::getOperationName());
    wVec.addOperands({c0, cBound, laneStep});
    wVec.addAttribute("check_step", b.getBoolAttr(true));
    Block &wvBb = wVec.addRegion()->emplaceBlock();
    Value cVecIv = wvBb.addArgument(b.getIndexType(), loc);
    b.create(wVec);
    emitSimdBody(lanes, 1, 1, rIv, cVecIv, &wvBb);
    b.create<end>(loc);
    b.setInsertionPoint(rBb.getTerminator());

    Value vecDone = b.create<arith::MulIOp>(
        loc, b.create<arith::DivSIOp>(loc, cBound, laneStep), laneStep);
    OperationState wSca(loc, PanelTailLoop::getOperationName());
    wSca.addOperands({vecDone, cBound, c1});
    wSca.addAttribute("check_step", b.getBoolAttr(false));
    Block &wsBb = wSca.addRegion()->emplaceBlock();
    Value cScaIv = wsBb.addArgument(b.getIndexType(), loc);
    b.create(wSca);
    emitSimdBody(1, 1, 1, rIv, cScaIv, &wsBb);
    b.create<end>(loc);
    b.setInsertionPointToEnd(&pfnBb);
    b.create<PanelReturn>(loc, b.getI32IntegerAttr(0));
    b.create<BoundPanelYield>(loc, ValueRange{});

  }
}

} // namespace intentdsl::cpu
