#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/HostBuilder.h"
#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Matrix.h"
#include "compilerinfra/Proofs.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
using namespace intentdsl::rowmojo;

TerminalPrinter mojoTerminalPrinter();

namespace {
struct ViewDesc {
  intentdsl::cpu::PanelView view;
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
  return b.create<MojoAddress>(loc, b.getIndexType(), ptr, indices,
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
  b.create<MojoStoreVec>(loc, outPtr, addr, val, width,
                         outView.panelStrides.back());
}

struct LowerPanelAdd : OpConversionPattern<intentdsl::cpu::PanelAdd> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelAdd op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<MojoEpilogueAdd>(op, op.getType(),
                                          args.getLhs(), args.getRhs());
    return success();
  }
};

struct LowerPanelRoundBf16 : OpConversionPattern<intentdsl::cpu::PanelConvert> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelConvert op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    if (!op.getRoundBf16())
      return failure();
    auto vector = dyn_cast<VectorType>(op.getType());
    if (!vector || vector.getRank() != 1 || !vector.getElementType().isBF16())
      return rw.notifyMatchFailure(op, "BF16 rounding requires a lane vector");
    rw.replaceOpWithNewOp<MojoEpilogueRoundBf16>(
        op, op.getType(), args.getInput(), vector.getDimSize(0));
    return success();
  }
};

struct LowerPanelConvert : OpConversionPattern<intentdsl::cpu::PanelConvert> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelConvert op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    if (op.getRoundBf16())
      return failure();
    rw.replaceOpWithNewOp<MojoEpilogueCast>(op, op.getType(), args.getInput());
    return success();
  }
};

struct LowerPanelBrgemm : OpConversionPattern<intentdsl::cpu::PanelBrgemm> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelBrgemm op,
                                OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    auto call = rw.create<MojoBrgemmCall>(
        op.getLoc(), op.getType(), args.getContext(), args.getLhs(), args.getRhs(),
        args.getOutput(), args.getScratch(), op.getAllowSubnormalFtzAttr());
    call->setAttr("ci.implementation", rw.getStringAttr(op.getImplementation()));
    rw.replaceOp(op, call.getResult());
    return success();
  }
};

struct LowerCheckPanelStatus
    : OpConversionPattern<intentdsl::cpu::CheckPanelStatus> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::CheckPanelStatus op,
                                OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<MojoCheckStatus>(op, args.getStatus());
    return success();
  }
};
} // namespace

void registerMatrixEpiloguePatterns(Unit &unit, DialectGate &gate) {
  gate.illegalOps.insert(intentdsl::cpu::PanelBrgemm::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::CheckPanelStatus::getOperationName().str());
  PatternContribution matrixEngine;
  matrixEngine.name = "matrix-engines";
  matrixEngine.at = "mojo@realized";
  matrixEngine.kind = PatternKind::Conversion;
  matrixEngine.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                              const TargetProfile &) {
    patterns.add<LowerPanelBrgemm, LowerCheckPanelStatus>(*types,
                                                          patterns.getContext());
  };
  unit.patterns.push_back({std::move(matrixEngine), COMPILERINFRA_SOURCE});
  gate.illegalOps.insert(intentdsl::cpu::PanelAdd::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::PanelConvert::getOperationName().str());
  PatternContribution pattern;
  pattern.name = "matrix-epilogue";
  pattern.at = "mojo@realized";
  pattern.kind = PatternKind::Conversion;
  pattern.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                        const TargetProfile &) {
    patterns.add<LowerPanelAdd, LowerPanelConvert>(*types, patterns.getContext());
    patterns.add<LowerPanelRoundBf16>(*types, patterns.getContext(), PatternBenefit(2));
  };
  pattern.dependentDialects = [](DialectRegistry &r) {
    r.insert<intentdsl::cpu::CpuDialect, RowMojoDialect>();
  };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}

llvm::Error describeMojoMatrixPackage(func::FuncOp fn, MojoMatrixProgram prog,
                                      llvm::raw_pwrite_stream &out) {
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi)
    return abi.takeError();
  auto tile = prog.getTile();
  out << llvm::json::Value(llvm::json::Object{
      {"version", 2},
      {"fp_contract",
       fn->getAttrOfType<StringAttr>("mojo_row.fp_contract").str()},
      {"source", ""},
      {"host", ""},
      {"returns_status", true},
      {"onednn", prog.getUsesBrgemm()},
      {"allow_subnormal_ftz", intentdsl::kir::permitsBf16Dot(prog)},
      {"domain", intentdsl::publishDomain(fn)},
      {"abi", std::move(*abi)},
      {"rows", llvm::json::Array{llvm::json::Object{{"grain", tile[0]},
                                                    {"columns", tile[1]}}}}});
  return llvm::Error::success();
}

LogicalResult lowerMojoMatrix(func::FuncOp fn) {
  auto *task = intentdsl::cpu::findMatrixTask(fn);
  if (!task)
    return failure();
  auto &domain = task->getRegion(0).front().front();
  auto &dot = intentdsl::cpu::calculation(domain);
  auto kind = dot.getName().stripDialect();
  auto extents = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  auto implAttr = domain.getAttrOfType<StringAttr>("cpu.implementation");
  if (!implAttr)
    return domain.emitError("missing cpu.implementation at mojo@realized");
  StringRef implId = implAttr.getValue();
  auto packingAttr = domain.getAttrOfType<StringAttr>("cpu.packing");
  StringRef packing = packingAttr ? packingAttr.getValue() : StringRef();
  bool routed = domain.hasAttr("cpu.route_storage");
  using intentdsl::cpu::MatrixEngine;
  auto engine = intentdsl::cpu::matrixEngine(domain);
  bool usesBrgemm = engine == MatrixEngine::Brgemm;
  Type brgemmType = intentdsl::cpu::brgemmElementType(domain);
  if (usesBrgemm && !brgemmType)
    return domain.emitError("BRGeMM requires a bound element type");
  int64_t M = extents[0], N = extents[1], K = extents[2], G = extents[3];
  int64_t mr = tile[0], nr = tile[1], depth = tile[2], lanes = tile[3];
  auto geometry = intentdsl::cpu::readPackedPanelGeometry(domain);

  auto slotOf = [](Value v) { return cast<BlockArgument>(v).getArgNumber(); };
  auto argStrides = [&](unsigned s) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(s, "cpu.strides");
  };
  auto argShape = [&](unsigned s) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(s, "cpu.shape");
  };

  if (failed(intentdsl::cpu::materializeMatrixPanelViews(fn, false)) ||
      failed(intentdsl::cpu::materializeMatrixPanelEngines(fn, false)))
    return failure();
  intentdsl::cpu::materializeHostThreadPartition(fn, false);
  intentdsl::cpu::materializeRoutedScatter(fn);
  intentdsl::cpu::materializeHostPreparations(fn, false);
  intentdsl::cpu::materializeBrgemmPlan(fn);
  if (failed(intentdsl::cpu::materializePointerPanelHost(fn)))
    return failure();
  auto [offsetsSlot, offsetsStride, routesSlot, routesStride, multiplicity] =
      intentdsl::cpu::matrixRouting(domain);
  bool grouped = offsetsSlot >= 0;
  Value dstArg = domain.getOperand(0);
  intentdsl::cpu::MatrixEpilogue epilogue(domain);
  constexpr unsigned firstBias = 2;
  SmallVector<ViewDesc> views;
  for (auto view : task->getRegion(0).front().getOps<intentdsl::cpu::PanelView>())
    views.push_back({view, view.getElementType(), SmallVector<int64_t>(view.getStrides())});

  // Collect cpu@buffers preparation & release ops before replacing body
  intentdsl::cpu::MatrixBuffers buffers(fn);

  Location loc = fn.getLoc();
  OpBuilder b(&fn.front().front());
  auto prog = b.create<MojoMatrixProgram>(
      loc, tile, extents, FlatSymbolRefAttr::get(fn.getContext(), implId),
      b.getBoolAttr(usesBrgemm));
  prog->setAttr("denormal-fp-math",
                b.getStringAttr(intentdsl::kir::getDenormalFpMath(&dot)));

  // ---------------- Region 0: Panel ("row.mojo") ----------------
  Block &panelTop = prog.getPanel().emplaceBlock();
  b.setInsertionPointToEnd(&panelTop);
  SmallVector<Attribute> paramDtypes;
  for (auto &v : views)
    paramDtypes.push_back(TypeAttr::get(v.element));
  bool usesVnni = engine == MatrixEngine::VnniDot4;
  bool usesBf16Dot = engine == MatrixEngine::Bf16Dot;
  auto kBlock = domain.getAttrOfType<IntegerAttr>("cpu.k_block");
  bool useKcMacro = bool(kBlock);
  int64_t kBrgemmKc = kBlock ? kBlock.getInt() : K;
  bool usesStack = usesBrgemm && !useKcMacro;

  auto pfnOp = b.create<MojoPanelFn>(
      loc, b.getArrayAttr(paramDtypes), b.getBoolAttr(usesBrgemm),
      b.getBoolAttr(epilogue.roundsBf16()),
      b.getBoolAttr(usesVnni || usesBf16Dot), b.getBoolAttr(usesStack),
      b.getDenseI64ArrayAttr({mr, nr}), b.getBoolAttr(useKcMacro));
  b.create<MojoEnd>(loc);

  Block &pfnBb = pfnOp.getBody().emplaceBlock();
  SmallVector<Value> panelPtrs;
  for (size_t i = 0; i < views.size(); ++i)
    panelPtrs.push_back(pfnBb.addArgument(b.getIndexType(), loc));
  Value argR = pfnBb.addArgument(b.getI64Type(), loc);
  Value argC = pfnBb.addArgument(b.getI64Type(), loc);
  Value argBrgH, argBrgS, argExtCBuf;
  if (usesBrgemm) {
    argBrgH = pfnBb.addArgument(b.getIndexType(), loc);
    argBrgS = pfnBb.addArgument(b.getIndexType(), loc);
    if (useKcMacro)
      argExtCBuf = pfnBb.addArgument(b.getIndexType(), loc);
  }
  b.setInsertionPointToEnd(&pfnBb);

  auto emitEpilogue = [&](Value accumulator, Value column, int64_t width) {
    return epilogue.apply(
        b, loc, accumulator,
        [&](unsigned i) -> Value {
          unsigned slot = firstBias + i;
          const auto &view = views[slot];
          Value ptr = panelPtrs[slot];
          Value offset = makeAddr(b, loc, ptr, {column}, view.panelStrides);
          return b.create<MojoLoadVec>(
              loc, VectorType::get({width}, view.element), ptr, offset, width,
              view.panelStrides.back());
        },
        [&](Type element) { return VectorType::get({width}, element); });
  };

  auto implNamedAttr = b.getNamedAttr("ci.implementation", implAttr);
  struct DeferredTailClamp {
    Operation *kLoopOp;
    Operation *accessOp;
    Value nextP;
    Value kTotal;
  };
  SmallVector<DeferredTailClamp, 4> tailClamps;

  if (usesBrgemm) {
    // BRGeMM tile path (f32, f16, bf16, s8)
    bool isInt = brgemmType.isInteger(8);
    StringRef accDtype = isInt ? "int32" : "float32";
    Value cBuf =
        useKcMacro
            ? argExtCBuf
            : b.create<MojoStackAlloc>(
                   loc, TypeRange{b.getIndexType()}, ValueRange{},
                   ArrayRef<NamedAttribute>{
                       b.getNamedAttr("dtype", TypeAttr::get(mlirVecElemType(
                                                   b, accDtype))),
                       b.getNamedAttr("count", b.getI64IntegerAttr(mr * nr)),
                       b.getNamedAttr("alignment", b.getI64IntegerAttr(64))})
                  ->getResult(0);
    intentdsl::cpu::bindMatrixPanelEngine(
        b, task, {argBrgH, panelPtrs[0], panelPtrs[1], cBuf, argBrgS});

    // Fast full-tile epilogue when R == mr and C == nr
    {
      OperationState fullIf(loc, MojoIfFullTile::getOperationName());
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
              b.create<MojoLoadVec>(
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
      b.create<MojoEnd>(loc);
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
    OperationState wVec(loc, MojoWhileLt::getOperationName());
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
          b.create<MojoLoadVec>(
               loc, TypeRange{mlirVecType(b, lanes, accDtype)},
               ValueRange{cBuf, cAddr},
               ArrayRef<NamedAttribute>{
                   b.getNamedAttr("width", b.getI64IntegerAttr(lanes)),
                   b.getNamedAttr("lane_stride", b.getI64IntegerAttr(1))})
              ->getResult(0);
      Value epi = emitEpilogue(vec, cVecIv, lanes);
      emitStoreOut(b, loc, panelPtrs.back(), rIv, cVecIv, epi, lanes,
                   views.back());
      b.create<MojoEnd>(loc);
    }
    b.setInsertionPoint(rLoop.getBody()->getTerminator());

    // Scalar tail loop: while c < C (starting at (C // lanes) * lanes)
    Value vecDone = b.create<arith::MulIOp>(
        loc, b.create<arith::DivSIOp>(loc, cBound, laneStep), laneStep);
    OperationState wSca(loc, MojoWhileLt::getOperationName());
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
          b.create<MojoLoadVec>(
               loc, TypeRange{mlirVecType(b, 1, accDtype)},
               ValueRange{cBuf, cAddr},
               ArrayRef<NamedAttribute>{
                   b.getNamedAttr("width", b.getI64IntegerAttr(1)),
                   b.getNamedAttr("lane_stride", b.getI64IntegerAttr(1))})
              ->getResult(0);
      Value epi = emitEpilogue(sca, cScaIv, 1);
      emitStoreOut(b, loc, panelPtrs.back(), rIv, cScaIv, epi, 1, views.back());
      b.create<MojoEnd>(loc);
    }
    b.setInsertionPointToEnd(&pfnBb);
    b.create<MojoPanelReturn>(loc, TypeRange{}, ValueRange{},
                              ArrayRef<NamedAttribute>{b.getNamedAttr(
                                  "code", b.getI32IntegerAttr(0))});
    b.create<MojoEnd>(loc);
  } else if (usesVnni || usesBf16Dot) {
    // Packed dot products share a register block and a row-tail loop.
    int64_t vectors = nr / 16;
    int64_t kStep = geometry.rhsReductionGroup;
    auto accumulator = mlirVecType(b, 16, usesBf16Dot ? "float32" : "int32");
    auto u8Vec64Ty = mlirVecType(b, 64, "uint8");
    auto rhsVector = mlirVecType(b, 16 * kStep, usesBf16Dot ? "bf16" : "int8");
    auto loadVector = [&](Value ptr, Value address, Type type, int64_t width) {
      return b
          .create<MojoLoadVec>(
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
      b.setInsertionPointToEnd(targetBb);
      SmallVector<Value> accs(rows * vectors);
      for (int64_t v = 0; v < vectors; ++v) {
        Value corr;
        if (usesVnni) {
          Value corrIdx = constIdx(b, loc, K * nr + 64 * v);
          Value corrAddr = makeAddr(b, loc, panelPtrs[1], {corrIdx}, {1});
          corr = b.create<MojoLoadBitcastVec>(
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
              b.create<MojoAccDecl>(loc, TypeRange{accumulator},
                                    corr ? ValueRange{corr} : ValueRange{},
                                    ArrayRef<NamedAttribute>{b.getNamedAttr(
                                        "width", b.getI64IntegerAttr(16))})
                  ->getResult(0);
      }
      Value c0 = constIdx(b, loc, 0), kBound = constIdx(b, loc, K),
            step = constIdx(b, loc, kStep);
      auto kLoop = b.create<scf::ForOp>(loc, c0, kBound, step);
      Value kIv = kLoop.getInductionVar();
      b.setInsertionPoint(kLoop.getBody()->getTerminator());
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
                : b.create<MojoLoadI32Xor>(loc, u8Vec64Ty, panelPtrs[0], aAddr)
                      ->getResult(0);
        for (int64_t v = 0; v < vectors; ++v) {
          Value slot = accs[m * vectors + v];
          Value cur =
              b.create<MojoAccRead>(loc, accumulator, slot)->getResult(0);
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
            upd = b.create<MojoVnniDot4>(
                       loc, TypeRange{accumulator},
                       ValueRange{cur, aVec, bVecs[v]},
                       ArrayRef<NamedAttribute>{lhsStAttr, rhsPackAttr,
                                                rhsPanelWAttr, kExtentAttr,
                                                implNamedAttr})
                      ->getResult(0);
          }
          b.create<MojoAccWrite>(loc, slot, upd);
        }
      }
      b.setInsertionPointAfter(kLoop);
      for (int64_t m = 0; m < rows; ++m) {
        Value rCoord = addOffset(b, loc, rBase, m);
        for (int64_t v = 0; v < vectors; ++v) {
          Value cCoord = constIdx(b, loc, v * 16);
          Value accVal =
              b.create<MojoAccRead>(loc, accumulator, accs[m * vectors + v])
                  ->getResult(0);
          Value epi = emitEpilogue(accVal, cCoord, 16);
          emitStoreOut(b, loc, panelPtrs.back(), rCoord, cCoord, epi, 16,
                       views.back());
        }
      }
    };

    {
      OperationState fullIf(loc, MojoIfFullTile::getOperationName());
      fullIf.addOperands({argR, argC});
      fullIf.addAttribute("rows", b.getI64IntegerAttr(mr));
      fullIf.addAttribute("cols", b.getI64IntegerAttr(nr));
      fullIf.addAttribute("check_cols", b.getBoolAttr(false));
      Block &fBb = fullIf.addRegion()->emplaceBlock();
      b.create(fullIf);
      b.setInsertionPointToEnd(&fBb);
      emitPackedBody(mr, constIdx(b, loc, 0), &fBb);
      b.create<MojoEnd>(loc);
      b.setInsertionPointToEnd(&pfnBb);
    }
    Value c0 = constIdx(b, loc, 0), c1 = constIdx(b, loc, 1);
    Value rBound =
        b.create<arith::IndexCastOp>(loc, b.getIndexType(), argR).getResult();
    OperationState rLoop(loc, MojoForRange::getOperationName());
    rLoop.addOperands({c0, rBound, c1});
    Block &rBb = rLoop.addRegion()->emplaceBlock();
    Value rIv = rBb.addArgument(b.getIndexType(), loc);
    b.create(rLoop);
    emitPackedBody(1, rIv, &rBb);
    b.create<MojoEnd>(loc);
    b.setInsertionPointToEnd(&pfnBb);
    b.create<MojoPanelReturn>(loc, TypeRange{}, ValueRange{},
                              ArrayRef<NamedAttribute>{b.getNamedAttr(
                                  "code", b.getI32IntegerAttr(0))});
    b.create<MojoEnd>(loc);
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
              b.create<MojoAccDecl>(loc, TypeRange{accVecTy}, ValueRange{},
                                    ArrayRef<NamedAttribute>{b.getNamedAttr(
                                        "width", b.getI64IntegerAttr(w))})
                  ->getResult(0);

      Value c0 = constIdx(b, loc, 0), kTotal = constIdx(b, loc, K),
            kStep = constIdx(b, loc, depth), c1 = constIdx(b, loc, 1);
      Block *pBb = nullptr;
      Value kLb = c0, kUb = kTotal, nextPVal;
      if (K > depth) {
        OperationState pLoop(loc, MojoForRange::getOperationName());
        pLoop.addOperands({c0, kTotal, kStep});
        pBb = &pLoop.addRegion()->emplaceBlock();
        Value pIv = pBb->addArgument(b.getIndexType(), loc);
        b.create(pLoop);
        b.setInsertionPointToEnd(pBb);
        kLb = pIv;
        nextPVal = b.create<arith::AddIOp>(loc, pIv, kStep);
        kUb = nextPVal;
      }
      OperationState kLoop(loc, MojoForRange::getOperationName());
      kLoop.addOperands({kLb, kUb, c1});
      Block &kBb = kLoop.addRegion()->emplaceBlock();
      Value kIv = kBb.addArgument(b.getIndexType(), loc);
      Operation *kLoopOp = b.create(kLoop);
      b.setInsertionPointToEnd(&kBb);

      SmallVector<Value> bVecs(vectors);
      for (int64_t v = 0; v < vectors; ++v) {
        Value cCoord = addOffset(b, loc, cBase, v * w);
        Value bAddr =
            makeAddr(b, loc, panelPtrs[1], {kIv, cCoord}, views[1].panelStrides,
                     {K, N}, {0}, {1});
        Value raw = b.create<MojoLoadVec>(
                         loc, TypeRange{VectorType::get({w}, views[1].element)},
                         ValueRange{panelPtrs[1], bAddr},
                         ArrayRef<NamedAttribute>{
                             b.getNamedAttr("width", b.getI64IntegerAttr(w)),
                             b.getNamedAttr("lane_stride",
                                            b.getI64IntegerAttr(
                                                views[1].panelStrides[1]))})
                        ->getResult(0);
        if (K > depth && v == 0)
          tailClamps.push_back({kLoopOp, raw.getDefiningOp(), nextPVal, kTotal});
        bVecs[v] =
            b.create<MojoSplatCast>(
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
            b.create<MojoLoadVec>(
                 loc, TypeRange{VectorType::get({rows}, views[0].element)},
                 ValueRange{panelPtrs[0], aColAddr},
                 ArrayRef<NamedAttribute>{
                     b.getNamedAttr("width", b.getI64IntegerAttr(rows)),
                     b.getNamedAttr("lane_stride", b.getI64IntegerAttr(1))})
                ->getResult(0);
        aColVec = b.create<MojoSplatCast>(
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
          aVec = b.create<MojoSplatLane>(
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
              b.create<MojoLoadVec>(
                   loc, TypeRange{VectorType::get({1}, views[0].element)},
                   ValueRange{panelPtrs[0], aAddr},
                   ArrayRef<NamedAttribute>{
                       b.getNamedAttr("width", b.getI64IntegerAttr(1)),
                       b.getNamedAttr("lane_stride", b.getI64IntegerAttr(1))})
                  ->getResult(0);
          aVec = b.create<MojoSplatCast>(
                      loc, TypeRange{accVecTy}, ValueRange{aSca},
                      ArrayRef<NamedAttribute>{
                          b.getNamedAttr("width", b.getI64IntegerAttr(w)),
                          b.getNamedAttr("from_scalar", b.getBoolAttr(true))})
                     ->getResult(0);
        }
        for (int64_t v = 0; v < vectors; ++v) {
          Value slot = accs[r * vectors + v];
          Value cur = b.create<MojoAccRead>(loc, accVecTy, slot)->getResult(0);
          Value upd =
              b.create<MojoSimdFma>(
                   loc, TypeRange{accVecTy}, ValueRange{cur, aVec, bVecs[v]},
                   ArrayRef<NamedAttribute>{
                       b.getNamedAttr("is_int", b.getBoolAttr(isInt)),
                       lhsStAttr, rhsStAttr, implNamedAttr})
                  ->getResult(0);
          b.create<MojoAccWrite>(loc, slot, upd);
        }
      }
      b.create<MojoEnd>(loc);
      if (pBb) {
        b.setInsertionPointToEnd(pBb);
        b.create<MojoEnd>(loc);
      }
      b.setInsertionPointToEnd(targetBb);

      for (int64_t r = 0; r < rows; ++r) {
        Value rCoord = addOffset(b, loc, rBase, r);
        for (int64_t v = 0; v < vectors; ++v) {
          Value cCoord = addOffset(b, loc, cBase, v * w);
          Value accVal =
              b.create<MojoAccRead>(loc, accVecTy, accs[r * vectors + v])
                  ->getResult(0);
          Value epi = emitEpilogue(accVal, cCoord, w);
          emitStoreOut(b, loc, panelPtrs.back(), rCoord, cCoord, epi, w,
                       views.back());
        }
      }
    };

    auto emitPanel = [&](int64_t columns) {
      OperationState fullIf(loc, MojoIfFullTile::getOperationName());
      fullIf.addOperands({argR, argC});
      fullIf.addAttribute("rows", b.getI64IntegerAttr(mr));
      fullIf.addAttribute("cols", b.getI64IntegerAttr(columns));
      fullIf.addAttribute("check_cols", b.getBoolAttr(true));
      Block &fBb = fullIf.addRegion()->emplaceBlock();
      b.create(fullIf);
      b.setInsertionPointToEnd(&fBb);
      Value z0 = constIdx(b, loc, 0);
      // A partial column panel still shares each RHS vector across all rows.
      // Cover the remainder with legal Mojo SIMD widths without overreading.
      int64_t done = 0;
      for (int64_t width = lanes; width > 0 && done < columns; width /= 2) {
        int64_t vectors = (columns - done) / width;
        if (vectors) {
          emitSimdBody(width, mr, vectors, z0, done ? constIdx(b, loc, done) : z0, &fBb);
          done += width * vectors;
        }
      }
      b.create<MojoEnd>(loc);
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

    OperationState rLoop(loc, MojoForRange::getOperationName());
    rLoop.addOperands({c0, rBound, c1});
    Block &rBb = rLoop.addRegion()->emplaceBlock();
    Value rIv = rBb.addArgument(b.getIndexType(), loc);
    b.create(rLoop);
    b.setInsertionPointToEnd(&rBb);

    OperationState wVec(loc, MojoWhileLt::getOperationName());
    wVec.addOperands({c0, cBound, laneStep});
    wVec.addAttribute("check_step", b.getBoolAttr(true));
    Block &wvBb = wVec.addRegion()->emplaceBlock();
    Value cVecIv = wvBb.addArgument(b.getIndexType(), loc);
    b.create(wVec);
    emitSimdBody(lanes, 1, 1, rIv, cVecIv, &wvBb);
    b.create<MojoEnd>(loc);
    b.setInsertionPointToEnd(&rBb);

    Value vecDone = b.create<arith::MulIOp>(
        loc, b.create<arith::DivSIOp>(loc, cBound, laneStep), laneStep);
    OperationState wSca(loc, MojoWhileLt::getOperationName());
    wSca.addOperands({vecDone, cBound, c1});
    wSca.addAttribute("check_step", b.getBoolAttr(false));
    Block &wsBb = wSca.addRegion()->emplaceBlock();
    Value cScaIv = wsBb.addArgument(b.getIndexType(), loc);
    b.create(wSca);
    emitSimdBody(1, 1, 1, rIv, cScaIv, &wsBb);
    b.create<MojoEnd>(loc);
    b.setInsertionPointToEnd(&rBb);
    b.create<MojoEnd>(loc);
    b.setInsertionPointToEnd(&pfnBb);
    b.create<MojoPanelReturn>(loc, TypeRange{}, ValueRange{},
                              ArrayRef<NamedAttribute>{b.getNamedAttr(
                                  "code", b.getI32IntegerAttr(0))});
    b.create<MojoEnd>(loc);

    if (!tailClamps.empty()) {
      compilerinfra::IntegerRangeContext tailRanges(pfnOp);
      for (auto &tc : tailClamps) {
        auto kTailProof =
            compilerinfra::proveTailAccess(tc.accessOp, &tailRanges);
        if (!kTailProof.proven ||
            kTailProof.kind != compilerinfra::TailKind::ExactInBounds) {
          OpBuilder cb(tc.kLoopOp);
          Value clamped =
              cb.create<arith::MinSIOp>(tc.kLoopOp->getLoc(), tc.nextP, tc.kTotal);
          tc.kLoopOp->setOperand(1, clamped);
        }
      }
    }
  }

  // ---------------- Region 1: Host ("entry.c") ----------------
  Block &hostTop = prog.getHost().emplaceBlock();
  b.setInsertionPointToEnd(&hostTop);

  OperationState hfnState(loc, MojoHostFn::getOperationName());
  hfnState.addAttribute("extents", extents);
  hfnState.addAttribute("tile", tile);
  hfnState.addAttribute("uses_brgemm", b.getBoolAttr(usesBrgemm));
  buffers.addHostRequirements(hfnState, dot, packing);
  hfnState.addAttribute("panel_arity", b.getI64IntegerAttr(views.size()));
  hfnState.addAttribute("external_c_buf", b.getBoolAttr(useKcMacro));
  hfnState.addRegion();
  Operation *hfnOp = b.create(hfnState);
  b.create<MojoEnd>(loc);
  Block &hBb = hfnOp->getRegion(0).emplaceBlock();
  SmallVector<Value> hostArgs;
  for (auto arg : fn.getArguments())
    hostArgs.push_back(hBb.addArgument(arg.getType(), loc));
  Value workersVal = hBb.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToEnd(&hBb);
  b.create<MojoEnd>(loc);

  b.setInsertionPoint(hBb.getTerminator());
  intentdsl::cpu::bindMatrixHost(b, task, hostArgs, workersVal);

  // Erase old cpu@buffers ops (keep prog and func.return)
  SmallVector<Operation *> toErase;
  for (auto &op : fn.front()) {
    if (&op != prog.getOperation() && !isa<func::ReturnOp>(op))
      toErase.push_back(&op);
  }
  for (Operation *op : llvm::reverse(toErase))
    op->erase();

  return success();
}

bool hasMojoMatrixProgram(ModuleOp m) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return false;
  auto fn = *funcs.begin();
  return !fn.empty() && !fn.front().empty() &&
         isa<MojoMatrixProgram>(fn.front().front());
}

LogicalResult verifyMojoMatrix(ModuleOp m, const TargetProfile &p,
                               bool callable) {
  auto fn = *m.getOps<func::FuncOp>().begin();
  auto prog = cast<MojoMatrixProgram>(fn.front().front());
  if (prog.getPanel().empty() || prog.getHost().empty())
    return prog.emitError("incomplete mojo_row.matrix_program regions");

  bool usesBrgemm = prog.getUsesBrgemm();
  bool sawBrgemmCall = false;

  bool badWalk =
      m.walk([&](Operation *op) {
         if (auto addr = dyn_cast<MojoAddress>(op)) {
           auto bits = addr.getIndexBits();
           if (bits != 32 && bits != 64) {
             op->emitError("mojo_row.address requires i32 or i64 index_bits");
             return WalkResult::interrupt();
           }
           if (bits == 32 && !intentdsl::cpu::canNarrowLinearAddress(*op)) {
             op->emitError(
                 "32-bit matrix address lacks a proven signed i32 range");
             return WalkResult::interrupt();
           }
         } else if (auto call = dyn_cast<MojoBrgemmCall>(op)) {
           sawBrgemmCall = true;
           auto impl = op->getAttrOfType<StringAttr>("ci.implementation");
           if (!impl) {
             op->emitError("brgemm_call requires ci.implementation");
             return WalkResult::interrupt();
           }
           bool isBf16 = impl.getValue() == "exits/mojo::onednn-brgemm-bf16";
           if (call.getAllowSubnormalFtz() != isBf16) {
             op->emitError(
                 "brgemm_call allow_subnormal_ftz disagrees with implementation contract");
             return WalkResult::interrupt();
           }
           auto next = dyn_cast_or_null<MojoCheckStatus>(op->getNextNode());
           if (!next || next.getStatus() != call.getStatus()) {
             op->emitError(
                 "brgemm_call status must be immediately checked by mojo_row.check_status");
             return WalkResult::interrupt();
           }
         }
         return WalkResult::advance();
       }).wasInterrupted();
  if (badWalk)
    return failure();

  if (usesBrgemm != sawBrgemmCall)
    return prog.emitError("matrix_program uses_brgemm disagrees with panel body");

  if (usesBrgemm) {
    bool sawScratchAlloc = false, sawScratchFree = false, sawCtxSwitch = false,
         sawCtxRelease = false;
    llvm::SmallPtrSet<Block *, 2> grids;
    SmallVector<Operation *> calls;
    prog.getHost().walk([&](Operation *op) {
      if (auto alloc = dyn_cast<MojoHostThreadScratchAlloc>(op)) {
        sawScratchAlloc =
            alloc.getStackBytes() > 0 && alloc.getAlignment() == 64;
      } else if (isa<MojoHostThreadScratchFree>(op)) {
        sawScratchFree = true;
      } else if (isa<MojoHostCallPanel>(op)) {
        calls.push_back(op);
      } else if (isa<MojoHostOmpThreadInfo>(op)) {
        grids.insert(op->getBlock());
      } else if (isa<MojoHostBrgemmCtxSwitch>(op)) {
        sawCtxSwitch = true;
      } else if (isa<MojoHostBrgemmCtxRelease>(op)) {
        sawCtxRelease = true;
      }
    });
    // Validate compute worksharing at each panel call. The preceding packing
    // loop can require an OpenMP barrier even with a static compute grid.
    auto scheduled = [&](Operation *call) {
      for (auto *op = call; op != prog.getOperation(); op = op->getParentOp()) {
        if (auto workshare = dyn_cast<MojoHostOmpFor>(op))
          return workshare.getNowait();
        if (grids.contains(op->getBlock()))
          return true;
      }
      return false;
    };
    if (!sawScratchAlloc || !sawScratchFree || calls.empty() ||
        !llvm::all_of(calls, scheduled) || !sawCtxSwitch ||
        !sawCtxRelease)
      return prog.emitError(
          "BRGeMM host region lacks explicit scratch, nowait, or context IR");
  }

  if (failed(mojoTerminalPrinter().verify(m, p)))
    return failure();

  if (callable) {
    if (fn->getAttrOfType<StringAttr>("mojo_row.entry") != "intent_entry")
      return fn.emitError("missing synchronous Mojo host entry");
    llvm::SmallVector<char> expected;
    llvm::raw_svector_ostream os(expected);
    if (auto err = describeMojoMatrixPackage(fn, prog, os))
      return fn.emitError() << llvm::toString(std::move(err)), failure();
    auto pkg = m->getAttrOfType<StringAttr>("mojo_row.package");
    if (!pkg || pkg.getValue() != StringRef(expected.data(), expected.size()))
      return fn.emitError("mojo_row.package disagrees with verified matrix ABI"),
             failure();
  }
  return success();
}
} // namespace CI_UNIT_NAMESPACE
