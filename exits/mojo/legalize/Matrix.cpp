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
using intentdsl::cpu::OriginTerm;
using intentdsl::cpu::PanelCoord;

struct ViewDesc {
  unsigned slot;
  std::string dtype;
  SmallVector<OriginTerm, 4> originTerms;
  SmallVector<int64_t> panelStrides;
  bool writes = false;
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

Operation *makeOp(OpBuilder &b, Location loc, StringRef name,
                  ValueRange operands = {}, TypeRange types = {},
                  ArrayRef<NamedAttribute> attrs = {}) {
  OperationState s(loc, ("mojo_row." + name).str());
  s.addOperands(operands);
  s.addTypes(types);
  s.addAttributes(attrs);
  return b.create(s);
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
} // namespace

void registerMatrixEpiloguePatterns(Unit &unit, DialectGate &gate) {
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

llvm::Error describeMojoMatrixPackage(func::FuncOp fn, Operation &prog,
                                      llvm::raw_pwrite_stream &out) {
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi)
    return abi.takeError();
  auto tile = prog.getAttrOfType<DenseI64ArrayAttr>("tile");
  bool usesBrgemm = prog.getAttrOfType<BoolAttr>("uses_brgemm").getValue();
  out << llvm::json::Value(llvm::json::Object{
      {"version", 2},
      {"fp_contract",
       fn->getAttrOfType<StringAttr>("mojo_row.fp_contract").str()},
      {"source", ""},
      {"host", ""},
      {"returns_status", true},
      {"onednn", usesBrgemm},
      {"allow_subnormal_ftz", intentdsl::kir::permitsBf16Dot(&prog)},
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
  bool allowSubnormalFtz = intentdsl::kir::permitsBf16Dot(&dot);
  bool emitFtz = usesBrgemm && brgemmType.isBF16();
  if (emitFtz && !allowSubnormalFtz) {
    auto contract = fn->getAttrOfType<StringAttr>("kir.bf16_dot");
    return dot.emitError("exits/mojo::onednn-brgemm-bf16 requires the native "
                         "BF16 dot contract (exits/mojo::bf16-dot-denormal -> "
                         "kir.bf16_dot=\"native\", got \"")
           << (contract ? contract.getValue() : StringRef("unset"))
           << "\") or subnormal flush permission; authorize with default BF16 "
              "dot semantics, denormal_fp_math=\"preserve-sign\", or "
              "allow_subnormal_ftz=True";
  }

  int64_t M = extents[0], N = extents[1], K = extents[2], G = extents[3];
  int64_t mr = tile[0], nr = tile[1], depth = tile[2], lanes = tile[3];
  auto geometry = intentdsl::cpu::readPackedPanelGeometry(domain);

  auto abiJson =
      llvm::cantFail(llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi")));
  auto slotOf = [](Value v) { return cast<BlockArgument>(v).getArgNumber(); };
  auto argDtype = [&](unsigned s) {
    return (*abiJson.getAsArray())[s]
        .getAsObject()
        ->getString("dtype")
        ->str();
  };
  auto argStrides = [&](unsigned s) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(s, "cpu.strides");
  };
  auto argShape = [&](unsigned s) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(s, "cpu.shape");
  };

  SmallVector<ViewDesc> views;
  auto addOrigin = [&](Value v, ArrayRef<PanelCoord> idxSyms,
                       ArrayRef<int> panelAxes, bool isOut = false) {
    unsigned s = slotOf(v);
    auto st = argStrides(s);
    SmallVector<OriginTerm, 4> terms;
    for (auto [ax, sym] : llvm::enumerate(idxSyms))
      if (sym != PanelCoord::Zero && st[ax] != 0)
        terms.push_back({sym, st[ax]});
    SmallVector<int64_t> pSt;
    for (int ax : panelAxes)
      pSt.push_back(st[ax]);
    views.push_back({s, argDtype(s), std::move(terms), std::move(pSt), isOut});
  };

  auto [offsetsSlot, offsetsStride, routesSlot, routesStride, multiplicity] =
      intentdsl::cpu::matrixRouting(domain);
  bool grouped = offsetsSlot >= 0;

  if (kind == "contract") {
    for (unsigned i = 0; i < 2; ++i) {
      auto layout = intentdsl::cpu::readContractLayout(domain, i);
      if (failed(layout))
        return failure();
      addOrigin(dot.getOperand(i), layout->origin, layout->axes);
    }
    if (packing == "f32-panels-per-call") {
      views[0].dtype = views[1].dtype = "f32";
      views[0].panelStrides = {geometry.lhsRowStride, 1};
      views[1].panelStrides = {nr, 1};
    } else if (!packing.empty()) {
      views[1].panelStrides = {nr, 1};
    }
  } else if (kind == "window_contract") {
    addOrigin(dot.getOperand(0),
              {PanelCoord::Batch, PanelCoord::ChunkTimesK, PanelCoord::Head,
               PanelCoord::Src},
              {3, 1});
    views.push_back({slotOf(dot.getOperand(1)),
                     argDtype(slotOf(dot.getOperand(1))),
                     {{PanelCoord::Group, K * N}, {PanelCoord::Col, 1}},
                     {N, 1},
                     false});
    if (packing == "mapped-f32-panels") {
      views[0].dtype = views[1].dtype = "f32";
      views[0].originTerms = {{PanelCoord::Group, M * K}, {PanelCoord::Src, K}};
      views[0].panelStrides = {K, 1};
    }
  } else if (kind == "scaled_contract") {
    views.push_back({slotOf(dot.getOperand(0)),
                     "f32",
                     {{PanelCoord::Src, K}},
                     {K, 1},
                     false});
    views.push_back({slotOf(dot.getOperand(2)),
                     "f32",
                     {{PanelCoord::Col, 1}},
                     {N, 1},
                     false});
  } else if (kind == "quant_contract" && packing == "decoded-f32-panels") {
    const auto *qSpec = intentdsl::kir::lookupQuantFormat(
        dot.getAttrOfType<StringAttr>("format").getValue());
    if (!qSpec ||
        qSpec->roleLayout != intentdsl::kir::QuantRoleLayout::BlockScaledPair)
      return dot.emitError("unsupported software-quantized contraction in exits/mojo");
    views.push_back({slotOf(dot.getOperand(0)),
                     "f32",
                     {{PanelCoord::Src, K}},
                     {K, 1},
                     false});
    views.push_back({slotOf(dot.getOperand(2)),
                     "f32",
                     {{PanelCoord::Col, 1}},
                     {nr, 1},
                     false});
  } else {
    return dot.emitError("unsupported contraction kind in exits/mojo: ") << kind;
  }

  Value dstArg = domain.getOperand(0);
  intentdsl::cpu::MatrixEpilogue epilogue(domain);
  unsigned firstBias = views.size();
  PanelCoord biasCoord = cast<MemRefType>(dstArg.getType()).getRank() == 1
                            ? PanelCoord::Dest : PanelCoord::Col;
  for (Value bias : epilogue.biases())
    addOrigin(bias, {biasCoord}, {0});

  if (kind == "window_contract")
    addOrigin(dstArg,
              {PanelCoord::Batch, PanelCoord::Chunk, PanelCoord::Head,
               PanelCoord::Dest, PanelCoord::Col},
              {3, 4}, true);
  else if (routed)
    addOrigin(
        dstArg,
        {PanelCoord::DestDivMult, PanelCoord::DestModMult, PanelCoord::Col},
        {0, 2}, true);
  else {
    int dstRank = cast<MemRefType>(dstArg.getType()).getRank();
    if (dstRank == 1)
      addOrigin(dstArg, {PanelCoord::Dest}, {0}, true);
    else if (dstRank == 2)
      addOrigin(dstArg, {PanelCoord::Dest, PanelCoord::Col}, {0, 1}, true);
    else
      addOrigin(dstArg, {PanelCoord::Group, PanelCoord::Dest, PanelCoord::Col},
                {1, 2}, true);
  }
  SmallVector<int64_t> origDstStrides(
      argStrides(slotOf(dstArg)).asArrayRef().begin(),
      argStrides(slotOf(dstArg)).asArrayRef().end());
  if (routed) {
    views.front().panelStrides = {K, 1};
    views.back().panelStrides = {nr, 1};
  }

  // Collect cpu@buffers preparation & release ops before replacing body
  intentdsl::cpu::MatrixBuffers buffers(fn);

  Location loc = fn.getLoc();
  OpBuilder b(&fn.front().front());
  OperationState progState(loc, "mojo_row.matrix_program");
  progState.addAttribute("tile", tile);
  progState.addAttribute("extents", extents);
  progState.addAttribute("uses_brgemm", b.getBoolAttr(usesBrgemm));
  progState.addAttribute(
      "denormal-fp-math",
      b.getStringAttr(intentdsl::kir::getDenormalFpMath(&dot)));
  progState.addAttribute("implementation",
                         FlatSymbolRefAttr::get(fn.getContext(), implId));
  progState.addRegion();
  progState.addRegion();
  Operation *prog = b.create(progState);

  // ---------------- Region 0: Panel ("row.mojo") ----------------
  Block &panelTop = prog->getRegion(0).emplaceBlock();
  b.setInsertionPointToEnd(&panelTop);
  SmallVector<Attribute> paramDtypes;
  for (auto &v : views)
    paramDtypes.push_back(TypeAttr::get(mlirVecElemType(b, v.dtype)));
  bool usesVnni = engine == MatrixEngine::VnniDot4;
  bool usesBf16Dot = engine == MatrixEngine::Bf16Dot;
  auto kBlock = domain.getAttrOfType<IntegerAttr>("cpu.k_block");
  bool useKcMacro = bool(kBlock);
  int64_t kBrgemmKc = kBlock ? kBlock.getInt() : K;
  bool usesStack = usesBrgemm && !useKcMacro;

  OperationState pfnState(loc, "mojo_row.panel_fn");
  pfnState.addAttribute("param_dtypes", b.getArrayAttr(paramDtypes));
  pfnState.addAttribute("uses_brgemm", b.getBoolAttr(usesBrgemm));
  pfnState.addAttribute("uses_round_bf16", b.getBoolAttr(epilogue.roundsBf16()));
  pfnState.addAttribute("uses_vnni", b.getBoolAttr(usesVnni || usesBf16Dot));
  pfnState.addAttribute("uses_stack", b.getBoolAttr(usesStack));
  pfnState.addAttribute("tile_bounds", b.getDenseI64ArrayAttr({mr, nr}));
  pfnState.addAttribute("external_c_buf", b.getBoolAttr(useKcMacro));
  pfnState.addRegion();
  Operation *pfnOp = b.create(pfnState);
  makeOp(b, loc, "end");

  Block &pfnBb = pfnOp->getRegion(0).emplaceBlock();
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
              loc, mlirVecType(b, width, view.dtype), ptr, offset, width,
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
            : makeOp(b, loc, "stack_alloc", {}, {b.getIndexType()},
                     {b.getNamedAttr("dtype",
                                     TypeAttr::get(mlirVecElemType(b, accDtype))),
                      b.getNamedAttr("count", b.getI64IntegerAttr(mr * nr)),
                      b.getNamedAttr("alignment", b.getI64IntegerAttr(64))})
                  ->getResult(0);
    Value tileSt =
        makeOp(b, loc, "brgemm_call",
               {argBrgH, panelPtrs[0], panelPtrs[1], cBuf, argBrgS},
               {b.getI32Type()},
               {b.getNamedAttr("allow_subnormal_ftz", b.getBoolAttr(emitFtz)),
                implNamedAttr})
            ->getResult(0);
    makeOp(b, loc, "check_status", {tileSt});

    // Fast full-tile epilogue when R == mr and C == nr
    {
      OperationState fullIf(loc, "mojo_row.if_full_tile");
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
              makeOp(b, loc, "load_vec", {cBuf, cAddr},
                     {mlirVecType(b, lanes, accDtype)},
                     {b.getNamedAttr("width", b.getI64IntegerAttr(lanes)),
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
        OperationState frLoop(loc, "mojo_row.for_range");
        frLoop.addOperands(
            {constIdx(b, loc, 0), constIdx(b, loc, mr), constIdx(b, loc, 1)});
        Block &frBb = frLoop.addRegion()->emplaceBlock();
        Value frIv = frBb.addArgument(b.getIndexType(), loc);
        b.create(frLoop);
        b.setInsertionPointToEnd(&frBb);
        emitFullRow(frIv);
        makeOp(b, loc, "end");
        b.setInsertionPointToEnd(&fBb);
      }
      makeOp(b, loc, "end");
      b.setInsertionPointToEnd(&pfnBb);
    }

    // Dynamic R x C tail epilogue (note: ldc == C on tail tiles!)
    Value c0 = constIdx(b, loc, 0);
    Value c1 = constIdx(b, loc, 1);
    Value rBound =
        b.create<arith::IndexCastOp>(loc, b.getIndexType(), argR).getResult();
    Value cBound =
        b.create<arith::IndexCastOp>(loc, b.getIndexType(), argC).getResult();
    OperationState rLoop(loc, "mojo_row.for_range");
    rLoop.addOperands({c0, rBound, c1});
    Block &rBb = rLoop.addRegion()->emplaceBlock();
    Value rIv = rBb.addArgument(b.getIndexType(), loc);
    b.create(rLoop);
    b.setInsertionPointToEnd(&rBb);

    Value rowBase = b.create<arith::MulIOp>(loc, rIv, cBound);
    Value laneStep = constIdx(b, loc, lanes);
    // Vector tail loop: while c + lanes <= C
    OperationState wVec(loc, "mojo_row.while_lt");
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
          makeOp(b, loc, "load_vec", {cBuf, cAddr},
                 {mlirVecType(b, lanes, accDtype)},
                 {b.getNamedAttr("width", b.getI64IntegerAttr(lanes)),
                  b.getNamedAttr("lane_stride", b.getI64IntegerAttr(1))})
              ->getResult(0);
      Value epi = emitEpilogue(vec, cVecIv, lanes);
      emitStoreOut(b, loc, panelPtrs.back(), rIv, cVecIv, epi, lanes,
                   views.back());
      makeOp(b, loc, "end");
    }
    b.setInsertionPointToEnd(&rBb);

    // Scalar tail loop: while c < C (starting at (C // lanes) * lanes)
    Value vecDone = b.create<arith::MulIOp>(
        loc, b.create<arith::DivSIOp>(loc, cBound, laneStep), laneStep);
    OperationState wSca(loc, "mojo_row.while_lt");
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
          makeOp(b, loc, "load_vec", {cBuf, cAddr},
                 {mlirVecType(b, 1, accDtype)},
                 {b.getNamedAttr("width", b.getI64IntegerAttr(1)),
                  b.getNamedAttr("lane_stride", b.getI64IntegerAttr(1))})
              ->getResult(0);
      Value epi = emitEpilogue(sca, cScaIv, 1);
      emitStoreOut(b, loc, panelPtrs.back(), rIv, cScaIv, epi, 1, views.back());
      makeOp(b, loc, "end");
    }
    b.setInsertionPointToEnd(&rBb);
    makeOp(b, loc, "end");
    b.setInsertionPointToEnd(&pfnBb);
    makeOp(b, loc, "panel_return", {}, {},
           {b.getNamedAttr("code", b.getI32IntegerAttr(0))});
    makeOp(b, loc, "end");
  } else if (usesVnni || usesBf16Dot) {
    // Packed dot products share a register block and a row-tail loop.
    int64_t vectors = nr / 16;
    int64_t kStep = geometry.rhsReductionGroup;
    auto accumulator = mlirVecType(b, 16, usesBf16Dot ? "float32" : "int32");
    auto u8Vec64Ty = mlirVecType(b, 64, "uint8");
    auto rhsVector = mlirVecType(b, 16 * kStep, usesBf16Dot ? "bf16" : "int8");
    auto loadVector = [&](Value ptr, Value address, Type type, int64_t width) {
      return makeOp(b, loc, "load_vec", {ptr, address}, {type},
                    {b.getNamedAttr("width", b.getI64IntegerAttr(width)),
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
          corr = makeOp(b, loc, "load_bitcast_vec",
                        {panelPtrs[1], corrAddr}, {accumulator},
                        {b.getNamedAttr("scalar_type",
                                        TypeAttr::get(b.getI32Type())),
                         b.getNamedAttr("width", b.getI64IntegerAttr(16))})
                     ->getResult(0);
        }
        for (int64_t m = 0; m < rows; ++m)
          accs[m * vectors + v] =
              makeOp(b, loc, "acc_decl", corr ? ValueRange{corr} : ValueRange{},
                     {accumulator},
                     {b.getNamedAttr("width", b.getI64IntegerAttr(16))})
                  ->getResult(0);
      }
      Value c0 = constIdx(b, loc, 0), kBound = constIdx(b, loc, K),
            step = constIdx(b, loc, kStep);
      OperationState kLoop(loc, "mojo_row.for_range");
      kLoop.addOperands({c0, kBound, step});
      Block &kBb = kLoop.addRegion()->emplaceBlock();
      Value kIv = kBb.addArgument(b.getIndexType(), loc);
      b.create(kLoop);
      b.setInsertionPointToEnd(&kBb);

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
        Value aVec = usesBf16Dot
                         ? loadVector(panelPtrs[0], aAddr,
                                      VectorType::get({2}, b.getBF16Type()), 2)
                         : makeOp(b, loc, "load_i32_xor", {panelPtrs[0], aAddr},
                                  {u8Vec64Ty})->getResult(0);
        for (int64_t v = 0; v < vectors; ++v) {
          Value slot = accs[m * vectors + v];
          Value cur =
              makeOp(b, loc, "acc_read", {slot}, {accumulator})->getResult(0);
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
            upd = makeOp(b, loc, "vnni_dot4", {cur, aVec, bVecs[v]},
                         {accumulator},
                         {lhsStAttr, rhsPackAttr, rhsPanelWAttr,
                          kExtentAttr, implNamedAttr})->getResult(0);
          }
          makeOp(b, loc, "acc_write", {slot, upd});
        }
      }
      makeOp(b, loc, "end");
      b.setInsertionPointToEnd(targetBb);
      for (int64_t m = 0; m < rows; ++m) {
        Value rCoord = addOffset(b, loc, rBase, m);
        for (int64_t v = 0; v < vectors; ++v) {
          Value cCoord = constIdx(b, loc, v * 16);
          Value accVal =
              makeOp(b, loc, "acc_read", {accs[m * vectors + v]}, {accumulator})
                  ->getResult(0);
          Value epi = emitEpilogue(accVal, cCoord, 16);
          emitStoreOut(b, loc, panelPtrs.back(), rCoord, cCoord, epi, 16,
                       views.back());
        }
      }
    };

    {
      OperationState fullIf(loc, "mojo_row.if_full_tile");
      fullIf.addOperands({argR, argC});
      fullIf.addAttribute("rows", b.getI64IntegerAttr(mr));
      fullIf.addAttribute("cols", b.getI64IntegerAttr(nr));
      fullIf.addAttribute("check_cols", b.getBoolAttr(false));
      Block &fBb = fullIf.addRegion()->emplaceBlock();
      b.create(fullIf);
      b.setInsertionPointToEnd(&fBb);
      emitPackedBody(mr, constIdx(b, loc, 0), &fBb);
      makeOp(b, loc, "end");
      b.setInsertionPointToEnd(&pfnBb);
    }
    Value c0 = constIdx(b, loc, 0), c1 = constIdx(b, loc, 1);
    Value rBound =
        b.create<arith::IndexCastOp>(loc, b.getIndexType(), argR).getResult();
    OperationState rLoop(loc, "mojo_row.for_range");
    rLoop.addOperands({c0, rBound, c1});
    Block &rBb = rLoop.addRegion()->emplaceBlock();
    Value rIv = rBb.addArgument(b.getIndexType(), loc);
    b.create(rLoop);
    emitPackedBody(1, rIv, &rBb);
    makeOp(b, loc, "end");
    b.setInsertionPointToEnd(&pfnBb);
    makeOp(b, loc, "panel_return", {}, {},
           {b.getNamedAttr("code", b.getI32IntegerAttr(0))});
    makeOp(b, loc, "end");
  } else {
    // Native SIMD FMA path
    bool isInt = views[0].dtype == "i8";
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
              makeOp(b, loc, "acc_decl", {}, {accVecTy},
                     {b.getNamedAttr("width", b.getI64IntegerAttr(w))})
                  ->getResult(0);

      Value c0 = constIdx(b, loc, 0), kTotal = constIdx(b, loc, K),
            kStep = constIdx(b, loc, depth), c1 = constIdx(b, loc, 1);
      Block *pBb = nullptr;
      Value kLb = c0, kUb = kTotal, nextPVal;
      if (K > depth) {
        OperationState pLoop(loc, "mojo_row.for_range");
        pLoop.addOperands({c0, kTotal, kStep});
        pBb = &pLoop.addRegion()->emplaceBlock();
        Value pIv = pBb->addArgument(b.getIndexType(), loc);
        b.create(pLoop);
        b.setInsertionPointToEnd(pBb);
        kLb = pIv;
        nextPVal = b.create<arith::AddIOp>(loc, pIv, kStep);
        kUb = nextPVal;
      }
      OperationState kLoop(loc, "mojo_row.for_range");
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
        Value raw =
            makeOp(b, loc, "load_vec", {panelPtrs[1], bAddr},
                   {mlirVecType(b, w, views[1].dtype)},
                   {b.getNamedAttr("width", b.getI64IntegerAttr(w)),
                    b.getNamedAttr("lane_stride",
                                   b.getI64IntegerAttr(views[1].panelStrides[1]))})
                ->getResult(0);
        if (K > depth && v == 0)
          tailClamps.push_back({kLoopOp, raw.getDefiningOp(), nextPVal, kTotal});
        bVecs[v] =
            makeOp(b, loc, "splat_cast", {raw}, {accVecTy},
                   {b.getNamedAttr("width", b.getI64IntegerAttr(w)),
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
            makeOp(b, loc, "load_vec", {panelPtrs[0], aColAddr},
                   {mlirVecType(b, rows, views[0].dtype)},
                   {b.getNamedAttr("width", b.getI64IntegerAttr(rows)),
                    b.getNamedAttr("lane_stride", b.getI64IntegerAttr(1))})
                ->getResult(0);
        aColVec =
            makeOp(b, loc, "splat_cast", {aRawCol},
                   {mlirVecType(b, rows, accDtype)},
                   {b.getNamedAttr("width", b.getI64IntegerAttr(rows)),
                    b.getNamedAttr("from_scalar", b.getBoolAttr(false))})
                ->getResult(0);
      }
      for (int64_t r = 0; r < rows; ++r) {
        Value aVec;
        if (contigLhsRows) {
          aVec =
              makeOp(b, loc, "splat_lane", {aColVec}, {accVecTy},
                     {b.getNamedAttr("width", b.getI64IntegerAttr(w)),
                      b.getNamedAttr("lane", b.getI64IntegerAttr(r))})
                  ->getResult(0);
        } else {
          Value rCoord = addOffset(b, loc, rBase, r);
          Value aAddr = makeAddr(b, loc, panelPtrs[0], {rCoord, kIv},
                                 views[0].panelStrides);
          Value aSca =
              makeOp(b, loc, "load_vec", {panelPtrs[0], aAddr},
                     {mlirVecType(b, 1, views[0].dtype)},
                     {b.getNamedAttr("width", b.getI64IntegerAttr(1)),
                      b.getNamedAttr("lane_stride", b.getI64IntegerAttr(1))})
                  ->getResult(0);
          aVec =
              makeOp(b, loc, "splat_cast", {aSca}, {accVecTy},
                     {b.getNamedAttr("width", b.getI64IntegerAttr(w)),
                      b.getNamedAttr("from_scalar", b.getBoolAttr(true))})
                  ->getResult(0);
        }
        for (int64_t v = 0; v < vectors; ++v) {
          Value slot = accs[r * vectors + v];
          Value cur =
              makeOp(b, loc, "acc_read", {slot}, {accVecTy})->getResult(0);
          Value upd =
              makeOp(b, loc, "simd_fma", {cur, aVec, bVecs[v]}, {accVecTy},
                     {b.getNamedAttr("is_int", b.getBoolAttr(isInt)),
                      lhsStAttr, rhsStAttr, implNamedAttr})
                  ->getResult(0);
          makeOp(b, loc, "acc_write", {slot, upd});
        }
      }
      makeOp(b, loc, "end");
      if (pBb) {
        b.setInsertionPointToEnd(pBb);
        makeOp(b, loc, "end");
      }
      b.setInsertionPointToEnd(targetBb);

      for (int64_t r = 0; r < rows; ++r) {
        Value rCoord = addOffset(b, loc, rBase, r);
        for (int64_t v = 0; v < vectors; ++v) {
          Value cCoord = addOffset(b, loc, cBase, v * w);
          Value accVal =
              makeOp(b, loc, "acc_read", {accs[r * vectors + v]}, {accVecTy})
                  ->getResult(0);
          Value epi = emitEpilogue(accVal, cCoord, w);
          emitStoreOut(b, loc, panelPtrs.back(), rCoord, cCoord, epi, w,
                       views.back());
        }
      }
    };

    auto emitPanel = [&](int64_t columns) {
      OperationState fullIf(loc, "mojo_row.if_full_tile");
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
      makeOp(b, loc, "end");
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

    OperationState rLoop(loc, "mojo_row.for_range");
    rLoop.addOperands({c0, rBound, c1});
    Block &rBb = rLoop.addRegion()->emplaceBlock();
    Value rIv = rBb.addArgument(b.getIndexType(), loc);
    b.create(rLoop);
    b.setInsertionPointToEnd(&rBb);

    OperationState wVec(loc, "mojo_row.while_lt");
    wVec.addOperands({c0, cBound, laneStep});
    wVec.addAttribute("check_step", b.getBoolAttr(true));
    Block &wvBb = wVec.addRegion()->emplaceBlock();
    Value cVecIv = wvBb.addArgument(b.getIndexType(), loc);
    b.create(wVec);
    emitSimdBody(lanes, 1, 1, rIv, cVecIv, &wvBb);
    makeOp(b, loc, "end");
    b.setInsertionPointToEnd(&rBb);

    Value vecDone = b.create<arith::MulIOp>(
        loc, b.create<arith::DivSIOp>(loc, cBound, laneStep), laneStep);
    OperationState wSca(loc, "mojo_row.while_lt");
    wSca.addOperands({vecDone, cBound, c1});
    wSca.addAttribute("check_step", b.getBoolAttr(false));
    Block &wsBb = wSca.addRegion()->emplaceBlock();
    Value cScaIv = wsBb.addArgument(b.getIndexType(), loc);
    b.create(wSca);
    emitSimdBody(1, 1, 1, rIv, cScaIv, &wsBb);
    makeOp(b, loc, "end");
    b.setInsertionPointToEnd(&rBb);
    makeOp(b, loc, "end");
    b.setInsertionPointToEnd(&pfnBb);
    makeOp(b, loc, "panel_return", {}, {},
           {b.getNamedAttr("code", b.getI32IntegerAttr(0))});
    makeOp(b, loc, "end");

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
  Block &hostTop = prog->getRegion(1).emplaceBlock();
  b.setInsertionPointToEnd(&hostTop);

  OperationState hfnState(loc, "mojo_row.host_fn");
  hfnState.addAttribute("extents", extents);
  hfnState.addAttribute("tile", tile);
  hfnState.addAttribute("uses_brgemm", b.getBoolAttr(usesBrgemm));
  buffers.addHostRequirements(hfnState, dot, packing);
  hfnState.addAttribute("panel_arity", b.getI64IntegerAttr(views.size()));
  hfnState.addAttribute("external_c_buf", b.getBoolAttr(useKcMacro));
  hfnState.addRegion();
  Operation *hfnOp = b.create(hfnState);
  makeOp(b, loc, "end");
  Block &hBb = hfnOp->getRegion(0).emplaceBlock();
  SmallVector<Value> hostArgs;
  for (auto arg : fn.getArguments())
    hostArgs.push_back(hBb.addArgument(arg.getType(), loc));
  Value workersVal = hBb.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToEnd(&hBb);
  makeOp(b, loc, "end");

  intentdsl::cpu::HostBuilder host(b, loc, "mojo_row");

  Type f32Ty = b.getF32Type();
  Type i32Ty = b.getI32Type();
  Type i8Ty = b.getI8Type();
  Type u8Ty = IntegerType::get(b.getContext(), 8, IntegerType::Unsigned);
  Type u16Ty = IntegerType::get(b.getContext(), 16, IntegerType::Unsigned);
  Type u32Ty = IntegerType::get(b.getContext(), 32, IntegerType::Unsigned);

  auto makeHostOmpFor = [&](Value lb, Value ub, Value step, bool nowait,
                            bool simd, StringRef sched = "static",
                            int64_t chunkSize = 0) -> Block * {
    SmallVector<NamedAttribute> clauses;
    if (!nowait)
      clauses.push_back(b.getNamedAttr("nowait", b.getBoolAttr(false)));
    if (chunkSize > 0)
      clauses.push_back(
          b.getNamedAttr("chunk_size", b.getI64IntegerAttr(chunkSize)));
    return host.workshare({lb, ub, step}, simd, nowait, sched, clauses);
  };
  auto switchBrgemmContext = [&](Value rows, Value cols, Value reductionOffset = {},
                                bool enterOnce = false) -> Value {
    SmallVector<Value> operands{rows, cols};
    SmallVector<NamedAttribute> attrs{
        b.getNamedAttr("plan_table",
                       b.getStringAttr(reductionOffset ? "brg_kc0" : "brg_plan"))};
    if (reductionOffset) {
      operands.push_back(reductionOffset);
      attrs.push_back(b.getNamedAttr("next_plan_table", b.getStringAttr("brg_kc1")));
    }
    if (enterOnce)
      attrs.push_back(b.getNamedAttr("enter_once", b.getBoolAttr(true)));
    return makeOp(b, loc, "host_brgemm_ctx_switch", operands,
                  b.getIndexType(), attrs)->getResult(0);
  };
  auto emitGuardNotThrOk = [&]() {
    Value ok = makeOp(b, loc, "host_thr_ok", {}, {b.getI1Type()})->getResult(0);
    makeOp(b, loc, "host_guard_continue", {host.logicalNot(ok)});
  };

  auto *tlsLhsPrep = buffers.streamLeft, *tlsRhsPrep = buffers.streamRight;
  int64_t ncStatic = nr > 0 ? (N + nr - 1) / nr : 0;
  int64_t mbStatic = mr > 0 ? (M + mr - 1) / mr : 0;
  int64_t jobsStatic = G * mbStatic * ncStatic;
  auto stream = domain.getAttrOfType<IntegerAttr>("cpu.stream_panel_group");
  bool useTlsPanelStream = bool(stream);
  int64_t tlsCg = stream ? stream.getInt() : 0;

  host.enter(&hBb);
  Value z0 = host.index(0), c1 = host.index(1);
  Value M_v = host.index(M), N_v = host.index(N), K_v = host.index(K),
        G_v = host.index(G);
  Value mr_v = host.index(mr), nr_v = host.index(nr);
  Value mb_v = host.index(mbStatic), nc_v = host.index(ncStatic),
        jobs_v = host.index(jobsStatic);

  llvm::DenseMap<Value, std::pair<Value, int64_t>> hostBufs;
  Value leftBuf, rhsBuf, membersBuf;
  SmallVector<Value> activeHeapPtrs;
  SmallVector<int64_t> activeHeapSlots;
  for (Operation *aop : buffers.allocations) {
    StringRef role = aop->getAttrOfType<StringAttr>("role").getValue();
    StringRef place = aop->getAttrOfType<StringAttr>("placement").getValue();
    int64_t elemBytes =
        aop->getAttrOfType<IntegerAttr>("element_bytes").getInt();
    int64_t wsSlot = role == "lhs-panels"   ? 0
                     : role == "rhs-panels" ? 1
                     : role == "routed-lhs" ? 2
                                            : 3;
    if (useTlsPanelStream && (wsSlot == 0 || wsSlot == 1))
      continue;
    Type elemTy = elemBytes == 4 ? f32Ty : elemBytes == 2 ? u16Ty : u8Ty;
    int64_t count = aop->getAttrOfType<IntegerAttr>("elements").getInt();
    Value buf =
        host.allocate(host.index(count), elemTy, wsSlot, place, elemBytes,
                      std::nullopt, activeHeapPtrs, activeHeapSlots);
    hostBufs[aop->getResult(0)] = {buf, wsSlot};
    if (wsSlot == 0)
      leftBuf = buf;
    else if (wsSlot == 1)
      rhsBuf = buf;
    else if (wsSlot == 2)
      membersBuf = buf;
    if (place == "heap") {
      activeHeapPtrs.push_back(buf);
      activeHeapSlots.push_back(wsSlot);
    }
  }

  host.enter(&hBb);
  if (usesBrgemm) {
    int64_t aDt = brgemmType.isF32() ? 0
                  : brgemmType.isBF16() ? 1
                  : brgemmType.isF16() ? 2
                  : brgemmType.isInteger(8) ? 3
                                            : 4;
    int64_t bDt = aDt;
    int64_t cDt = (aDt == 3) ? 5 : 0;
    int64_t lda = views[0].panelStrides[0];
    int64_t ldb = views[1].panelStrides[0];
    makeOp(b, loc, "host_brgemm_plan_decl", {}, {},
           {b.getNamedAttr("kc_split", b.getBoolAttr(useKcMacro))});
    Block *planIf =
        host.guard(host.bitAnd(host.cmp(arith::CmpIPredicate::sgt, jobs_v, z0),
                               host.cmp(arith::CmpIPredicate::sgt, K_v, z0)));
    host.enter(planIf);
    if (grouped) {
      Block *gBb = host.loop(z0, G_v, c1);
      host.enter(gBb);
      Value gIv = gBb->getArgument(0);
      Value offHi = host.loadIndex(
          hostArgs[offsetsSlot],
          host.mul(host.add(gIv, c1), host.index(offsetsStride)), i32Ty);
      Value offLo =
          host.loadIndex(hostArgs[offsetsSlot],
                         host.mul(gIv, host.index(offsetsStride)), i32Ty);
      makeOp(b, loc, "host_brgemm_mark_rows", {host.sub(offHi, offLo)});
      host.enter(planIf);
    } else {
      makeOp(b, loc, "host_brgemm_mark_rows", {M_v});
    }
    Block *ciBb = host.loop(z0, host.index(2), c1);
    host.enter(ciBb);
    Value ciIv = ciBb->getArgument(0);
    Value fullN =
        host.select(host.cmp(arith::CmpIPredicate::sge, N_v, nr_v), nr_v, z0);
    Value remN = host.rem(N_v, nr_v);
    Value cVal =
        host.select(host.cmp(arith::CmpIPredicate::eq, ciIv, z0), fullN, remN);
    Block *cPosIf = host.guard(host.cmp(arith::CmpIPredicate::sgt, cVal, z0));
    host.enter(cPosIf);
    Block *rtBb = host.loop(c1, host.index(mr + 1), c1);
    host.enter(rtBb);
    Value rtIv = rtBb->getArgument(0);
    // Check r_seen[rt] via host_brgemm_lookup which guards on r_seen internally,
    // or load from r_seen? Even simpler: keep r_seen check inside lookup or
    // emit lookup directly when r_seen[rt] is nonzero!
    auto emitLookup = [&](StringRef planTable, Value kVal, int64_t addC) {
      SmallVector<Value> ops{rtIv, ciIv, cVal, kVal};
      ops.append(activeHeapPtrs.begin(), activeHeapPtrs.end());
      makeOp(b, loc, "host_brgemm_lookup", ops, {},
             {b.getNamedAttr("a_dt", b.getI64IntegerAttr(aDt)),
              b.getNamedAttr("b_dt", b.getI64IntegerAttr(bDt)),
              b.getNamedAttr("c_dt", b.getI64IntegerAttr(cDt)),
              b.getNamedAttr("lda", b.getI64IntegerAttr(lda)),
              b.getNamedAttr("ldb", b.getI64IntegerAttr(ldb)),
              b.getNamedAttr("cleanup_slots",
                             b.getDenseI64ArrayAttr(activeHeapSlots)),
              b.getNamedAttr("plan_table", b.getStringAttr(planTable)),
              b.getNamedAttr("add_c", b.getI64IntegerAttr(addC))});
    };
    if (useKcMacro) {
      int64_t kTail = K - ((K - 1) / kBrgemmKc) * kBrgemmKc;
      emitLookup("brg_kc0", host.index(kBrgemmKc), 0);
      emitLookup("brg_kc1", host.index(kBrgemmKc), 1);
      emitLookup("brg_plan", host.index(kTail), 1);
    } else {
      emitLookup("brg_plan", K_v, 0);
    }
  }

  host.enter(&hBb);
  bool windowed = kind == "window_contract";
  int64_t headExt = 1, chunkExt = 1;
  if (windowed) {
    auto outSh = argShape(slotOf(dstArg));
    headExt = std::max<int64_t>(1, outSh[2]);
    chunkExt = std::max<int64_t>(1, outSh[1]);
  }
  Block *jobsIf = host.guard(host.cmp(arith::CmpIPredicate::sgt, jobs_v, z0));
  host.enter(jobsIf);
  Value ntVal;
  if (useTlsPanelStream) {
    ntVal = host.min(nc_v, workersVal);
  } else if (buffers.preparations.empty()) {
    ntVal = host.min(jobs_v, workersVal);
  } else {
    ntVal = (G * (M * K + K * N) > 32768) ? workersVal
                                          : host.min(jobs_v, workersVal);
  }
  Block *parBb =
      host.region("host_omp_parallel",
                  {ntVal, host.cmp(arith::CmpIPredicate::sgt, ntVal, c1)},
                  {b.getNamedAttr("reduce_rc", b.getBoolAttr(true))}, false);

  if (!useTlsPanelStream &&
      failed(buffers.prepare(
          b, parBb, [&](Operation *pop, bool more) -> LogicalResult {
            bool hasNextPrep = more;
            StringRef pk = pop->getAttrOfType<StringAttr>("kind").getValue();
            SmallVector<int64_t> opSlots;
            for (Value v : pop->getOperands().drop_back())
              opSlots.push_back(slotOf(v));
            Value dstBuf = hostBufs.lookup(pop->getOperands().back()).first;

            intentdsl::cpu::PanelHost panel{host, b,    *pop, hostArgs, dstBuf,
                                            z0,   c1,   M_v,  N_v,      K_v,
                                            nr_v, nc_v, K,    nr};
            if (pk.starts_with("map-window-rhs-")) {
              Block *gBb = makeHostOmpFor(z0, G_v, c1, false, false);
              panel.mappedWindow(
                  gBb, argShape(slotOf(dstArg)),
                  [&](Value lo, Value hi, Value step) {
                    return makeHostOmpFor(lo, hi, step, false, true);
                  },
                  [&]() { return host.allocate(K_v, f32Ty, 3, "stack", 4); },
                  [&](Value value, Value buffer, Value offset, Type type,
                      bool widen) {
                    makeOp(
                        b, loc, "host_panel_yield", {buffer, offset, value}, {},
                        {b.getNamedAttr("dst_type", TypeAttr::get(type)),
                         b.getNamedAttr("widen_bf16", b.getBoolAttr(widen))});
                  });
            } else if (pk == "widen-window-lhs") {
              auto outSh = argShape(slotOf(dstArg));
              int64_t H = std::max<int64_t>(1, outSh[2]);
              int64_t chunks = std::max<int64_t>(1, outSh[1]);
              auto st = argStrides(opSlots[0]);
              int64_t kTiles = (K + 7) / 8;
              Block *pBb = makeHostOmpFor(z0, host.index(G * kTiles), c1,
                                          hasNextPrep, false);
              host.enter(pBb);
              Value pWl = pBb->getArgument(0);
              Value gV = kTiles ? host.div(pWl, host.index(kTiles)) : z0;
              Value kbV = kTiles ? host.mul(host.rem(pWl, host.index(kTiles)),
                                            host.index(8))
                                 : z0;
              Value kEnd = host.min(host.add(kbV, host.index(8)), K_v);
              Value batchV =
                  host.div(host.div(gV, host.index(H)), host.index(chunks));
              Value chunkV =
                  host.rem(host.div(gV, host.index(H)), host.index(chunks));
              Value headV = host.rem(gV, host.index(H));
              Block *mbBb = host.loop(z0, M_v, host.index(8));
              host.enter(mbBb);
              Value mbIv = mbBb->getArgument(0);
              Value mEnd = host.min(host.add(mbIv, host.index(8)), M_v);
              Block *kBb = host.loop(kbV, kEnd, c1);
              host.enter(kBb);
              Value kIv = kBb->getArgument(0);
              Value srcOff = host.add(
                  host.add(host.mul(batchV, host.index(st[0])),
                           host.mul(host.add(host.mul(chunkV, K_v), kIv),
                                    host.index(st[1]))),
                  host.mul(headV, host.index(st[2])));
              Type storage = panel.inputStorage();
              Value srcRow =
                  host.address(storage, true, hostArgs[opSlots[0]], srcOff);
              Block *mBb = makeHostOmpFor(mbIv, mEnd, c1, false, true);
              host.enter(mBb);
              Value mIv = mBb->getArgument(0);
              Value dstIdx = host.add(
                  host.mul(host.add(host.mul(gV, M_v), mIv), K_v), kIv);
              panel.widenInput(dstIdx, srcRow,
                               host.mul(mIv, host.index(st[3])));
            } else if (intentdsl::cpu::hasPanelLoop(pk)) {
              if (failed(panel.pack(
                      [&](int64_t count, bool vnni) {
                        return makeHostOmpFor(z0, host.index(count), c1,
                                              !vnni && hasNextPrep, false);
                      })))
                return failure();
            } else if (pk == "pack-signed-dot4") {
              auto st = argStrides(opSlots[0]);
              int64_t bk = pop->getAttrOfType<IntegerAttr>("rhs_k").getInt();
              int64_t bb =
                  pop->getAttrOfType<IntegerAttr>("rhs_batch").getInt();
              int64_t bn =
                  pop->getAttrOfType<IntegerAttr>("cpu.free_axis").getInt();
              int64_t banks =
                  pop->getAttrOfType<IntegerAttr>("cpu.banks").getInt();
              Block *pBb = makeHostOmpFor(z0, host.index(banks * ncStatic), c1,
                                          false, false);
              host.enter(pBb);
              Value pIv = pBb->getArgument(0);
              Value gV = ncStatic ? host.div(pIv, nc_v) : z0;
              Value cV = ncStatic ? host.mul(host.rem(pIv, nc_v), nr_v) : z0;
              Value outPtr = host.address(
                  u8Ty, false, dstBuf,
                  host.mul(pIv, host.index(nr * geometry.rhsStorageDepth)));
              Value corrPtr = host.address(
                  u32Ty, false,
                  host.address(u8Ty, false, outPtr, host.index(K * nr)), z0);
              host.span("zero", {corrPtr, nr_v}, 4);
              Block *kBb = host.loop(z0, K_v, host.index(4));
              host.enter(kBb);
              Value kIv = kBb->getArgument(0);
              Value baseOff = host.add(
                  host.add(host.mul(gV, host.index(bb < 0 ? 0 : st[bb])),
                           host.mul(cV, host.index(st[bn]))),
                  host.mul(kIv, host.index(st[bk])));
              Value basePtr =
                  host.address(i8Ty, true, hostArgs[opSlots[0]], baseOff);
              Value dstKPtr =
                  host.address(u8Ty, false, outPtr, host.mul(kIv, nr_v));
              Block *jBb = makeHostOmpFor(z0, nr_v, c1, false, true);
              host.enter(jBb);
              Value jIv = jBb->getArgument(0);
              makeOp(
                  b, loc, "host_elem_op", {dstKPtr, basePtr, corrPtr, jIv}, {},
                  {b.getNamedAttr("op", b.getStringAttr("dot4_quad")),
                   b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(1)),
                   b.getNamedAttr("strides",
                                  b.getDenseI64ArrayAttr({st[bn], st[bk]}))});
            } else if (pk == "decode-mx8-lhs") {
              auto stA = argStrides(opSlots[0]);
              auto stS = argStrides(opSlots[1]);
              Block *rBb = makeHostOmpFor(z0, M_v, c1, hasNextPrep, false);
              host.enter(rBb);
              Value rIv = rBb->getArgument(0);
              Block *gBb = host.loop(z0, host.index(K / 32), c1);
              host.enter(gBb);
              Value gIv = gBb->getArgument(0);
              Value scVal =
                  host.loadIndex(hostArgs[opSlots[1]],
                                 host.add(host.mul(rIv, host.index(stS[0])),
                                          host.mul(gIv, host.index(stS[1]))),
                                 u8Ty);
              Block *tBb = host.loop(z0, host.index(32), c1);
              host.enter(tBb);
              Value tIv = tBb->getArgument(0);
              Value aVal = host.loadIndex(
                  hostArgs[opSlots[0]],
                  host.add(host.add(host.mul(rIv, host.index(stA[0])),
                                    host.mul(gIv, host.index(stA[1]))),
                           host.mul(tIv, host.index(stA[2]))),
                  u8Ty);
              Value dstIdx = host.add(
                  host.add(host.mul(rIv, K_v), host.mul(gIv, host.index(32))),
                  tIv);
              makeOp(b, loc, "host_elem_op", {dstBuf, dstIdx, aVal, scVal}, {},
                     {b.getNamedAttr("op", b.getStringAttr("decode_mx8")),
                      b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(4))});
            } else if (pk == "decode-mx8-rhs") {
              auto stB = argStrides(opSlots[0]);
              auto stS = argStrides(opSlots[1]);
              int64_t colAx =
                  pop->getAttrOfType<IntegerAttr>("scale_column_axis").getInt();
              Block *gBb =
                  makeHostOmpFor(z0, host.index(K / 32), c1, false, false);
              host.enter(gBb);
              Value gIv = gBb->getArgument(0);
              Block *tBb = host.loop(z0, host.index(32), c1);
              host.enter(tBb);
              Value tIv = tBb->getArgument(0);
              Block *cBb = host.loop(z0, N_v, c1);
              host.enter(cBb);
              Value cIv = cBb->getArgument(0);
              Value bVal = host.loadIndex(
                  hostArgs[opSlots[0]],
                  host.add(host.add(host.mul(gIv, host.index(stB[0])),
                                    host.mul(tIv, host.index(stB[1]))),
                           host.mul(cIv, host.index(stB[2]))),
                  u8Ty);
              Value scIdx = colAx == 0
                                ? host.add(host.mul(cIv, host.index(stS[0])),
                                           host.mul(gIv, host.index(stS[1])))
                                : host.add(host.mul(gIv, host.index(stS[0])),
                                           host.mul(cIv, host.index(stS[1])));
              Value scVal = host.loadIndex(hostArgs[opSlots[1]], scIdx, u8Ty);
              Value dstIdx = host.add(
                  host.mul(host.add(host.mul(gIv, host.index(32)), tIv), N_v),
                  cIv);
              makeOp(b, loc, "host_elem_op", {dstBuf, dstIdx, bVal, scVal}, {},
                     {b.getNamedAttr("op", b.getStringAttr("decode_mx8")),
                      b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(4))});
            } else if (pk == "decode-quant-block-lhs") {
              Block *rBb = makeHostOmpFor(z0, M_v, c1, hasNextPrep, false);
              panel.decodeBlock(rBb, true);
            } else if (pk == "decode-quant-block-rhs") {
              Block *pBb = makeHostOmpFor(z0, nc_v, c1, hasNextPrep, false);
              panel.decodeBlock(pBb, false);
            } else if (pk == "gather-routed-lhs" ||
                       pk == "gather-widen-routed-lhs-f32") {
              Block *rBb = makeHostOmpFor(z0, M_v, c1, false, false);
              panel.gatherRows(
                  rBb,
                  pop->getAttrOfType<IntegerAttr>("multiplicity").getInt());
            } else {
              return pop->emitError("unsupported matrix preparation kind ")
                     << pk;
            }
            return success();
          })))
    return failure();

  struct HostCoordEnv {
    Value g, c, r, dest, src, R, C, batch, chunk, head, ci, cb, aTile, bGrp;
    Value routedOutBuf;
  };
  auto evalOrigin = [&](const ViewDesc &v, const HostCoordEnv &env) -> Value {
    Value acc = z0;
    intentdsl::cpu::PanelOrigin origin{
        z0,        env.g,     env.c,    env.r, env.src, env.dest,
        env.batch, env.chunk, env.head, K_v,   nr,      multiplicity};
    for (const auto &term : v.originTerms) {
      Value symVal = origin.coordinate(host, term.coord);
      acc = host.add(acc, host.mul(symVal, host.index(term.stride)));
    }
    return acc;
  };

  auto emitViewPtrVal = [&](size_t i, HostCoordEnv &env,
                            Value floatOff = {}) -> Value {
    const auto &v = views[i];
    int64_t argElemBytes =
        cast<MemRefType>(fn.getArgument(v.slot).getType()).getElementTypeBitWidth() /
        8;
    Value basePtr;
    if (routed && i == 0) {
      int64_t mBytes = packing == "f32-panels-per-call" ? 4 : argElemBytes;
      basePtr = host.address(u8Ty, false, membersBuf,
                             host.mul(env.r, host.index(K * mBytes)));
    } else if (routed && v.writes) {
      env.routedOutBuf = host.allocate(host.index(mr * nr * argElemBytes), u8Ty,
                                       3, "stack", 1);
      basePtr = env.routedOutBuf;
    } else if (useTlsPanelStream && i == 0) {
      basePtr = env.aTile;
    } else if (useTlsPanelStream && i == 1) {
      basePtr =
          host.address(f32Ty, false, env.bGrp,
                       host.mul(host.sub(env.ci, env.cb), host.index(K * nr)));
    } else if (i == 0 && (packing == "mapped-f32-panels" ||
                          packing == "decoded-f32-per-call" ||
                          packing == "decoded-f32-panels")) {
      basePtr = host.address(f32Ty, false, leftBuf, evalOrigin(v, env));
    } else if (i == 0 && packing == "f32-panels-per-call") {
      int64_t ab = dot.getAttrOfType<IntegerAttr>("lhs_batch").getInt();
      Value rowIdx = ab < 0 ? env.src : host.add(host.mul(env.g, M_v), env.src);
      basePtr = host.address(
          f32Ty, false, leftBuf,
          host.mul(rowIdx,
                   host.index(geometry.lhsRowStride)));
    } else if (i == 1 &&
               (packing == "mapped-right-per-call" ||
                packing == "mapped-f32-panels" ||
                packing == "decoded-f32-per-call")) {
      Type rTy = (packing == "mapped-right-per-call" && v.dtype != "f32") ? u16Ty : f32Ty;
      basePtr = host.address(rTy, false, rhsBuf, evalOrigin(v, env));
    } else if (i == 1 && packing == "signed-dot4-panels") {
      int64_t bb = dot.getAttrOfType<IntegerAttr>("rhs_batch").getInt();
      Value pIdx = bb < 0
                       ? host.div(env.c, nr_v)
                       : host.add(host.mul(env.g, nc_v), host.div(env.c, nr_v));
      basePtr = host.address(u8Ty, false, rhsBuf,
                             host.mul(pIdx, host.index(
                                 nr * geometry.rhsStorageDepth)));
    } else if (i == 1 && (packing == "rhs-panels-per-call" ||
                          packing == "f32-panels-per-call" ||
                          packing == "decoded-f32-panels" ||
                          packing == "vnni-pack32-panels")) {
      int64_t bb = dot.hasAttr("rhs_batch")
                       ? dot.getAttrOfType<IntegerAttr>("rhs_batch").getInt()
                       : -1;
      int64_t pBytes =
          (packing == "f32-panels-per-call" || packing == "decoded-f32-panels")
              ? 4
              : argElemBytes;
      Value pIdx = bb < 0
                       ? host.div(env.c, nr_v)
                       : host.add(host.mul(env.g, nc_v), host.div(env.c, nr_v));
      basePtr = host.address(u8Ty, false, rhsBuf,
                             host.mul(pIdx, host.index(
                                 geometry.rhsStorageDepth * nr * pBytes)));
    } else {
      basePtr =
          host.address(u8Ty, false, hostArgs[v.slot],
                       host.mul(evalOrigin(v, env), host.index(argElemBytes)));
    }
    if (floatOff)
      basePtr = host.address(f32Ty, true, basePtr, floatOff);
    return basePtr;
  };

  auto emitCallPanel = [&](ArrayRef<Value> pVals, Value rVal, Value cVal,
                           Value bhVal = {}, Value scratchVal = {},
                           Value extCVal = {}) {
    SmallVector<Value> args(pVals.begin(), pVals.end());
    args.push_back(rVal);
    args.push_back(cVal);
    if (usesBrgemm) {
      args.push_back(bhVal);
      args.push_back(scratchVal);
      if (extCVal)
        args.push_back(extCVal);
    }
    makeOp(b, loc, "host_call_panel", args, {},
           {b.getNamedAttr("arity", b.getI64IntegerAttr(views.size())),
            b.getNamedAttr("uses_brgemm", b.getBoolAttr(usesBrgemm)),
            b.getNamedAttr("has_ext_c", b.getBoolAttr(bool(extCVal)))});
  };

  host.enter(parBb);
  Value brgScratchVal;
  if (usesBrgemm) {
    brgScratchVal =
        makeOp(b, loc, "host_thread_scratch_alloc", {}, {b.getIndexType()},
               {b.getNamedAttr("stack_bytes", b.getI64IntegerAttr(8192)),
                b.getNamedAttr("alignment", b.getI64IntegerAttr(64))})
            ->getResult(0);
    makeOp(b, loc, "host_brgemm_ctx_decl");
  }
  Block *routedPostScope = nullptr;
  HostCoordEnv routedEnv{};

  if (useTlsPanelStream) {
    int64_t ldaPad = geometry.lhsRowStride;
    int64_t ldb = views[1].panelStrides[0];
    int64_t kLastStatic = ((K - 1) / kBrgemmKc) * kBrgemmKc;
    Operation *tinfo = makeOp(b, loc, "host_omp_thread_info", {},
                              {b.getIndexType(), b.getIndexType()});
    Value tidV = tinfo->getResult(0), nthV = tinfo->getResult(1);
    Value c0t = host.div(host.mul(nc_v, tidV), nthV);
    Value c1t = host.div(host.mul(nc_v, host.add(tidV, c1)), nthV);
    Value bGrpBuf =
        host.allocate(host.index(tlsCg * K * nr), f32Ty, 1, "tls", 4);
    Value aTileBuf = host.allocate(host.index(mr * ldaPad), f32Ty, 0, "tls", 4);
    Value cMacroBuf;
    if (useKcMacro)
      cMacroBuf = host.allocate(host.index(mr * nr), f32Ty, 3, "stack", 4);
    Value okCond = host.bitAnd(
        host.bitAnd(
            makeOp(b, loc, "host_thr_ok", {}, {b.getI1Type()})->getResult(0),
            makeOp(b, loc, "host_ptr_valid", {bGrpBuf}, {b.getI1Type()})
                ->getResult(0)),
        makeOp(b, loc, "host_ptr_valid", {aTileBuf}, {b.getI1Type()})
            ->getResult(0));
    Block *okIf = host.guard(okCond);
    host.enter(okIf);
    Block *cbBb = host.loop(c0t, c1t, host.index(tlsCg));
    host.enter(cbBb);
    Value cbIv = cbBb->getArgument(0);
    Value ceV = host.min(host.add(cbIv, host.index(tlsCg)), c1t);
    {
      unsigned rhsSlot = slotOf(tlsRhsPrep->getOperand(0));
      auto stB = argStrides(rhsSlot);
      std::string dtB = argDtype(rhsSlot);
      int64_t bk = tlsRhsPrep->getAttrOfType<IntegerAttr>("rhs_k").getInt();
      int64_t bb = tlsRhsPrep->getAttrOfType<IntegerAttr>("rhs_batch").getInt();
      int64_t bn =
          tlsRhsPrep->getAttrOfType<IntegerAttr>("cpu.free_axis").getInt();
      Block *pbBb = host.loop(cbIv, ceV, c1);
      host.enter(pbBb);
      Value ciIv = pbBb->getArgument(0);
      Value cV = host.mul(ciIv, nr_v);
      Value validV = host.min(host.sub(N_v, cV), nr_v);
      if (stB[bn] == 1) {
        Block *kBb = host.loop(z0, K_v, c1);
        host.enter(kBb);
        Value kIv = kBb->getArgument(0);
        Value srcPtr =
            host.address(u16Ty, true, hostArgs[rhsSlot],
                         host.add(host.mul(kIv, host.index(stB[bk])), cV));
        Value outPtr = host.address(
            f32Ty, false, bGrpBuf,
            host.mul(host.add(host.mul(host.sub(ciIv, cbIv), K_v), kIv), nr_v));
        host.span(dtB == "bf16" ? "widen_bf16" : "widen_f16",
                  {outPtr, srcPtr, validV}, 4);
        Block *zIf =
            host.guard(host.cmp(arith::CmpIPredicate::slt, validV, nr_v));
        host.enter(zIf);
        host.span("zero",
                  {host.address(f32Ty, false, outPtr, validV),
                   host.sub(nr_v, validV)},
                  4);
      } else if (stB[bk] == 1) {
        Value srcPtr = host.address(u16Ty, true, hostArgs[rhsSlot],
                                    host.mul(cV, host.index(stB[bn])));
        Value outPtr =
            host.address(f32Ty, false, bGrpBuf,
                         host.mul(host.sub(ciIv, cbIv), host.index(K * nr)));
        host.span(dtB == "bf16" ? "widen_transpose_bf16"
                                : "widen_transpose_f16",
                  {outPtr, srcPtr, K_v, validV, nr_v, host.index(stB[bn])}, 4);
      } else {
        Block *kBb = host.loop(z0, K_v, c1);
        host.enter(kBb);
        Value kIv = kBb->getArgument(0);
        Value srcPtr =
            host.address(u16Ty, true, hostArgs[rhsSlot],
                         host.add(host.mul(kIv, host.index(stB[bk])),
                                  host.mul(cV, host.index(stB[bn]))));
        Value outPtr = host.address(
            f32Ty, false, bGrpBuf,
            host.mul(host.add(host.mul(host.sub(ciIv, cbIv), K_v), kIv), nr_v));
        Block *jBb = host.loop(z0, validV, c1);
        host.enter(jBb);
        Value jIv = jBb->getArgument(0);
        host.element(dtB == "bf16" ? "expand_bf" : "expand_f16", outPtr, jIv,
                     f32Ty, srcPtr, host.mul(jIv, host.index(stB[bn])), u16Ty,
                     4);
        host.enter(kBb);
        Block *zIf =
            host.guard(host.cmp(arith::CmpIPredicate::slt, validV, nr_v));
        host.enter(zIf);
        host.span("zero",
                  {host.address(f32Ty, false, outPtr, validV),
                   host.sub(nr_v, validV)},
                  4);
      }
    }
    host.enter(cbBb);
    Block *riBb = host.loop(z0, mb_v, c1);
    host.enter(riBb);
    Value riIv = riBb->getArgument(0);
    emitGuardNotThrOk();
    Value rV = host.mul(riIv, mr_v);
    Value RV = host.min(host.sub(M_v, rV), mr_v);
    {
      unsigned lhsSlot = slotOf(tlsLhsPrep->getOperand(0));
      auto stA = argStrides(lhsSlot);
      std::string dtA = argDtype(lhsSlot);
      int64_t ak = tlsLhsPrep->getAttrOfType<IntegerAttr>("lhs_k").getInt();
      int64_t ab = tlsLhsPrep->getAttrOfType<IntegerAttr>("lhs_batch").getInt();
      int64_t am =
          tlsLhsPrep->getAttrOfType<IntegerAttr>("cpu.free_axis").getInt();
      Block *rwBb = host.loop(z0, RV, c1);
      host.enter(rwBb);
      Value rwIv = rwBb->getArgument(0);
      Value aIn =
          host.address(u16Ty, true, hostArgs[lhsSlot],
                       host.mul(host.add(rV, rwIv), host.index(stA[am])));
      Value aOut = host.address(f32Ty, false, aTileBuf,
                                host.mul(rwIv, host.index(ldaPad)));
      host.span(dtA == "bf16" ? "widen_bf16" : "widen_f16", {aOut, aIn, K_v},
                4);
    }
    host.enter(riBb);
    Block *ciBb = host.loop(cbIv, ceV, c1);
    host.enter(ciBb);
    Value ciIv = ciBb->getArgument(0);
    emitGuardNotThrOk();
    Value cV = host.mul(ciIv, nr_v);
    Value CV = host.min(host.sub(N_v, cV), nr_v);
    HostCoordEnv env{z0, cV, rV, rV, rV, RV, CV, z0, z0, z0,
                     ciIv, cbIv, aTileBuf, bGrpBuf, {}};
    if (useKcMacro) {
      Value kLastV = host.index(kLastStatic);
      {
        Block *k0Bb = host.loop(z0, kLastV, host.index(kBrgemmKc));
        host.enter(k0Bb);
        Value k0Iv = k0Bb->getArgument(0);
        Value p0 = emitViewPtrVal(0, env);
        Value aSub = host.address(f32Ty, true, p0, k0Iv);
        Value p1 = emitViewPtrVal(1, env);
        Value bSub =
            host.address(f32Ty, true, p1, host.mul(k0Iv, host.index(ldb)));
        Value bh = switchBrgemmContext(RV, CV, k0Iv, true);
        makeOp(b, loc, "host_brgemm_acc_call",
               {bh, aSub, bSub, cMacroBuf, brgScratchVal});
      }
      host.enter(ciBb);
      Value bh = switchBrgemmContext(RV, CV, {}, true);
      SmallVector<Value> pVals;
      for (size_t i = 0; i < views.size(); ++i)
        pVals.push_back(emitViewPtrVal(
            i, env,
            i == 0 ? kLastV
                   : (i == 1 ? host.index(kLastStatic * ldb) : Value{})));
      emitCallPanel(pVals, RV, CV, bh, brgScratchVal, cMacroBuf);
    } else {
      Value bh = switchBrgemmContext(RV, CV, {}, true);
      SmallVector<Value> pVals;
      for (size_t i = 0; i < views.size(); ++i)
        pVals.push_back(emitViewPtrVal(i, env));
      emitCallPanel(pVals, RV, CV, bh, brgScratchVal);
    }
    host.enter(parBb);
    makeOp(b, loc, "host_free", {aTileBuf}, {},
           {b.getNamedAttr("ws_slot", b.getI64IntegerAttr(0))});
    makeOp(b, loc, "host_free", {bGrpBuf}, {},
           {b.getNamedAttr("ws_slot", b.getI64IntegerAttr(1))});
  } else if (useKcMacro && domain.hasAttr("cpu.grid_2d")) {
    int64_t ldb = views[1].panelStrides[0];
    int64_t kLastStatic = ((K - 1) / kBrgemmKc) * kBrgemmKc;
    Value kLastV = host.index(kLastStatic);
    Operation *tinfo = makeOp(b, loc, "host_omp_thread_info", {},
                              {b.getIndexType(), b.getIndexType()});
    Value tidV = tinfo->getResult(0), nthV = tinfo->getResult(1);
    Value mod4Eq0 =
        host.cmp(arith::CmpIPredicate::eq, host.rem(nthV, host.index(4)), z0);
    Value mod2Eq0 =
        host.cmp(arith::CmpIPredicate::eq, host.rem(nthV, host.index(2)), z0);
    Value tnV =
        ncStatic >= 4
            ? host.select(mod4Eq0, host.index(4),
                          host.select(mod2Eq0, host.index(2), c1))
            : (ncStatic >= 2 ? host.select(mod2Eq0, host.index(2), c1) : c1);
    Value tmV = host.div(nthV, tnV);
    Value txV = host.rem(tidV, tnV);
    Value tyV = host.div(tidV, tnV);
    Value c0t = host.div(host.mul(nc_v, txV), tnV);
    Value c1t = host.div(host.mul(nc_v, host.add(txV, c1)), tnV);
    Value r0t = host.div(host.mul(mb_v, tyV), tmV);
    Value r1t = host.div(host.mul(mb_v, host.add(tyV, c1)), tmV);
    Value cMacroBuf = host.allocate(host.index(mr * nr), f32Ty, 3, "stack", 4);
    Block *ciBb = host.loop(c0t, c1t, c1);
    host.enter(ciBb);
    Value ciIv = ciBb->getArgument(0);
    Value cV = host.mul(ciIv, nr_v);
    Value CV = host.min(host.sub(N_v, cV), nr_v);
    Block *riBb = host.loop(r0t, r1t, c1);
    host.enter(riBb);
    Value riIv = riBb->getArgument(0);
    emitGuardNotThrOk();
    Value rV = host.mul(riIv, mr_v);
    Value RV = host.min(host.sub(M_v, rV), mr_v);
    HostCoordEnv env{z0, cV, rV, rV, rV, RV, CV, z0, z0, z0, {}, {}, {}, {}, {}};
    {
      Block *k0Bb = host.loop(z0, kLastV, host.index(kBrgemmKc));
      host.enter(k0Bb);
      Value k0Iv = k0Bb->getArgument(0);
      Value p0 = emitViewPtrVal(0, env);
      Value aSub = host.address(f32Ty, true, p0, k0Iv);
      Value p1 = emitViewPtrVal(1, env);
      Value bSub =
          host.address(f32Ty, true, p1, host.mul(k0Iv, host.index(ldb)));
      Value bh = switchBrgemmContext(RV, CV, k0Iv);
      makeOp(b, loc, "host_brgemm_acc_call",
             {bh, aSub, bSub, cMacroBuf, brgScratchVal});
    }
    host.enter(riBb);
    Value bh = switchBrgemmContext(RV, CV);
    SmallVector<Value> pVals;
    for (size_t i = 0; i < views.size(); ++i)
      pVals.push_back(emitViewPtrVal(
          i, env,
          i == 0 ? kLastV
                 : (i == 1 ? host.index(kLastStatic * ldb) : Value{})));
    emitCallPanel(pVals, RV, CV, bh, brgScratchVal, cMacroBuf);
  } else if (useKcMacro) {
    int64_t cb = ncStatic >= 4 ? 4 : (ncStatic >= 2 ? 2 : 1);
    int64_t rb = std::min<int64_t>(2, std::max<int64_t>(1, mbStatic));
    int64_t ldb = views[1].panelStrides[0];
    int64_t tileElems = mr * nr;
    int64_t mbM = (mbStatic + rb - 1) / rb;
    int64_t ncM = (ncStatic + cb - 1) / cb;
    int64_t mjobs = G * ncM * mbM;
    int64_t kLastStatic = ((K - 1) / kBrgemmKc) * kBrgemmKc;
    Value kLastV = host.index(kLastStatic);
    Value cMacroBuf =
        host.allocate(host.index(rb * cb * tileElems), f32Ty, 3, "stack", 4);
    Block *ptBb =
        makeHostOmpFor(z0, host.index(mjobs), c1, true, false, "dynamic", 1);
    host.enter(ptBb);
    Value mjobIv = ptBb->getArgument(0);
    emitGuardNotThrOk();
    Value gV = host.div(mjobIv, host.index(ncM * mbM));
    Value mrem = host.rem(mjobIv, host.index(ncM * mbM));
    Value cmV = host.div(mrem, host.index(mbM));
    Value rmV = host.rem(mrem, host.index(mbM));
    Value cbCur =
        host.min(host.sub(nc_v, host.mul(cmV, host.index(cb))), host.index(cb));
    Value rbCur =
        host.min(host.sub(mb_v, host.mul(rmV, host.index(rb))), host.index(rb));
    {
      Block *k0Bb = host.loop(z0, kLastV, host.index(kBrgemmKc));
      host.enter(k0Bb);
      Value k0Iv = k0Bb->getArgument(0);
      Block *ci1Bb = host.loop(z0, cbCur, c1);
      host.enter(ci1Bb);
      Value ciIv = ci1Bb->getArgument(0);
      Value cV = host.mul(host.add(host.mul(cmV, host.index(cb)), ciIv), nr_v);
      Value CV = host.min(host.sub(N_v, cV), nr_v);
      HostCoordEnv envB{gV, cV, z0, z0, z0, z0, CV, z0, z0, z0, {}, {}, {}, {}, {}};
      Value p1 = emitViewPtrVal(1, envB);
      Value bSub =
          host.address(f32Ty, true, p1, host.mul(k0Iv, host.index(ldb)));
      Block *ri1Bb = host.loop(z0, rbCur, c1);
      host.enter(ri1Bb);
      Value riIv = ri1Bb->getArgument(0);
      emitGuardNotThrOk();
      Value rV = host.mul(host.add(host.mul(rmV, host.index(rb)), riIv), mr_v);
      Value RV = host.min(host.sub(M_v, rV), mr_v);
      HostCoordEnv envA{gV, cV, rV, rV, rV, RV, CV, z0, z0, z0, {}, {}, {}, {}, {}};
      Value p0 = emitViewPtrVal(0, envA);
      Value aSub = host.address(f32Ty, true, p0, k0Iv);
      Value cSub =
          host.address(f32Ty, false, cMacroBuf,
                       host.mul(host.add(host.mul(riIv, host.index(cb)), ciIv),
                                host.index(tileElems)));
      Value bh = switchBrgemmContext(RV, CV, k0Iv);
      makeOp(b, loc, "host_brgemm_acc_call",
             {bh, aSub, bSub, cSub, brgScratchVal});
    }
    host.enter(ptBb);
    {
      Block *ci2Bb = host.loop(z0, cbCur, c1);
      host.enter(ci2Bb);
      Value ciIv = ci2Bb->getArgument(0);
      Value cV = host.mul(host.add(host.mul(cmV, host.index(cb)), ciIv), nr_v);
      Value CV = host.min(host.sub(N_v, cV), nr_v);
      Block *ri2Bb = host.loop(z0, rbCur, c1);
      host.enter(ri2Bb);
      Value riIv = ri2Bb->getArgument(0);
      emitGuardNotThrOk();
      Value rV = host.mul(host.add(host.mul(rmV, host.index(rb)), riIv), mr_v);
      Value RV = host.min(host.sub(M_v, rV), mr_v);
      HostCoordEnv env{gV, cV, rV, rV, rV, RV, CV, z0, z0, z0, {}, {}, {}, {}, {}};
      Value bh = switchBrgemmContext(RV, CV);
      SmallVector<Value> pVals;
      for (size_t i = 0; i < views.size(); ++i)
        pVals.push_back(emitViewPtrVal(
            i, env,
            i == 0 ? kLastV
                   : (i == 1 ? host.index(kLastStatic * ldb) : Value{})));
      Value cSub =
          host.address(f32Ty, false, cMacroBuf,
                       host.mul(host.add(host.mul(riIv, host.index(cb)), ciIv),
                                host.index(tileElems)));
      emitCallPanel(pVals, RV, CV, bh, brgScratchVal, cSub);
    }
  } else {
    Block *ptBb = makeHostOmpFor(z0, jobs_v, c1, true, false);
    host.enter(ptBb);
    Value jobIv = ptBb->getArgument(0);
    if (usesBrgemm)
      emitGuardNotThrOk();
    int64_t colGroup =
        domain.getAttrOfType<IntegerAttr>("cpu.column_group").getInt();
    SmallVector<Type, 7> tcTypes(7, b.getIndexType());
    Operation *tcOp =
        makeOp(b, loc, "host_tile_coords", {jobIv}, tcTypes,
               {b.getNamedAttr("windowed", b.getBoolAttr(windowed)),
                b.getNamedAttr("grouped", b.getBoolAttr(grouped)),
                b.getNamedAttr("head_extent", b.getI64IntegerAttr(headExt)),
                b.getNamedAttr("chunk_extent", b.getI64IntegerAttr(chunkExt)),
                b.getNamedAttr("col_group", b.getI64IntegerAttr(colGroup))});
    Value gV = tcOp->getResult(0), cV = tcOp->getResult(1),
          rV = tcOp->getResult(2), endV = tcOp->getResult(3),
          batchV = tcOp->getResult(4), chunkV = tcOp->getResult(5),
          headV = tcOp->getResult(6);
    if (routed) {
      auto offsets = hostArgs[offsetsSlot], stride = host.index(offsetsStride);
      auto lo = host.loadIndex(offsets, host.mul(gV, stride), i32Ty);
      auto hi = host.loadIndex(offsets, host.mul(host.add(gV, c1), stride), i32Ty);
      std::tie(rV, endV) = intentdsl::cpu::routedPanel(host, lo, hi, rV, M_v);
    } else if (grouped) {
      Operation *gbOp = makeOp(
          b, loc, "host_grouped_bounds", {rV, gV, hostArgs[offsetsSlot]},
          {b.getIndexType(), b.getIndexType()},
          {b.getNamedAttr("offsets_stride",
                          b.getI64IntegerAttr(offsetsStride))});
      rV = gbOp->getResult(0);
      endV = gbOp->getResult(1);
      makeOp(b, loc, "host_guard_continue",
             {host.cmp(arith::CmpIPredicate::sge, rV, endV)});
    }
    SmallVector<Value, 4> rcOps{rV, endV, cV};
    if (routed)
      rcOps.push_back(hostArgs[routesSlot]);
    SmallVector<Type, 4> rcTypes(4, b.getIndexType());
    Operation *rcOp =
        makeOp(b, loc, "host_route_coords", rcOps, rcTypes,
               {b.getNamedAttr("routed", b.getBoolAttr(routed)),
                b.getNamedAttr("routes_stride", b.getI64IntegerAttr(routesStride)),
                b.getNamedAttr("multiplicity", b.getI64IntegerAttr(multiplicity))});
    Value destV = rcOp->getResult(0), srcV = rcOp->getResult(1),
          RV = rcOp->getResult(2), CV = rcOp->getResult(3);
    Value bhVal;
    if (usesBrgemm)
      bhVal = switchBrgemmContext(RV, CV);

    HostCoordEnv env{gV, cV, rV, destV, srcV, RV, CV, batchV, chunkV, headV,
                     {}, {}, {}, {}, {}};
    SmallVector<Value> pVals;
    for (size_t i = 0; i < views.size(); ++i)
      pVals.push_back(emitViewPtrVal(i, env));

    emitCallPanel(pVals, RV, CV, bhVal, brgScratchVal);
    routedPostScope = b.getInsertionBlock();
    routedEnv = env;
  }

  if (routed && routedPostScope) {
    host.enter(routedPostScope);
    int64_t dstBytes =
        cast<MemRefType>(dstArg.getType()).getElementTypeBitWidth() / 8;
    Block *sBb = host.loop(z0, routedEnv.R, c1);
    host.enter(sBb);
    Value iIv = sBb->getArgument(0);
    Value di = host.loadIndex(
        hostArgs[routesSlot],
        host.mul(host.add(routedEnv.r, iIv), host.index(routesStride)), i32Ty);
    host.enter(host.guard(host.inRange(di, argShape(slotOf(dstArg))[0] * multiplicity)));
    Value outOff = host.mul(
        host.add(host.add(host.mul(host.div(di, host.index(multiplicity)),
                                   host.index(origDstStrides[0])),
                          host.mul(host.rem(di, host.index(multiplicity)),
                                   host.index(origDstStrides[1]))),
                 host.mul(routedEnv.c, host.index(origDstStrides[2]))),
        host.index(dstBytes));
    Value outPtr = host.address(u8Ty, false, hostArgs[slotOf(dstArg)], outOff);
    Value fromPtr = host.address(u8Ty, true, routedEnv.routedOutBuf,
                                 host.mul(iIv, host.index(nr * dstBytes)));
    if (origDstStrides[2] == 1) {
      host.span("memcpy", {outPtr, fromPtr, routedEnv.C}, dstBytes);
    } else {
      Block *jBb = host.loop(z0, routedEnv.C, c1);
      host.enter(jBb);
      Value jIv = jBb->getArgument(0);
      host.copyElement(
          host.address(u8Ty, false, outPtr,
                       host.mul(jIv, host.index(origDstStrides[2] * dstBytes))),
          host.address(u8Ty, true, fromPtr,
                       host.mul(jIv, host.index(dstBytes))),
          dstBytes);
    }
  }

  if (usesBrgemm) {
    host.enter(parBb);
    makeOp(b, loc, "host_brgemm_ctx_release");
    makeOp(b, loc, "host_thread_scratch_free", {brgScratchVal}, {},
           {b.getNamedAttr("stack_bytes", b.getI64IntegerAttr(8192))});
  }

  host.enter(&hBb);
  for (Operation *rop : buffers.releases) {
    auto it = hostBufs.find(rop->getOperand(0));
    if (it == hostBufs.end())
      continue;
    makeOp(b, loc, "host_free", {it->second.first}, {},
           {b.getNamedAttr("ws_slot", b.getI64IntegerAttr(it->second.second))});
  }

  // Erase old cpu@buffers ops (keep prog and func.return)
  SmallVector<Operation *> toErase;
  for (auto &op : fn.front()) {
    if (&op != prog && op.getName().getStringRef() != "func.return")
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
         fn.front().front().getName().getStringRef() ==
             "mojo_row.matrix_program";
}

LogicalResult verifyMojoMatrix(ModuleOp m, const TargetProfile &p,
                               bool callable) {
  auto fn = *m.getOps<func::FuncOp>().begin();
  auto &prog = fn.front().front();
  if (prog.getNumRegions() != 2 || prog.getRegion(0).empty() ||
      prog.getRegion(1).empty())
    return prog.emitError("incomplete mojo_row.matrix_program regions");

  bool usesBrgemm = prog.getAttrOfType<BoolAttr>("uses_brgemm").getValue();
  bool sawBrgemmCall = false;

  bool badWalk =
      m.walk([&](Operation *op) {
         auto name = op->getName().getStringRef();
         if (name == "mojo_row.address") {
           auto bits = op->getAttrOfType<IntegerAttr>("index_bits");
           if (!bits || (bits.getInt() != 32 && bits.getInt() != 64)) {
             op->emitError("mojo_row.address requires i32 or i64 index_bits");
             return WalkResult::interrupt();
           }
           if (bits.getInt() == 32 &&
               !intentdsl::cpu::canNarrowLinearAddress(*op)) {
             op->emitError(
                 "32-bit matrix address lacks a proven signed i32 range");
             return WalkResult::interrupt();
           }
         } else if (name == "mojo_row.brgemm_call") {
           sawBrgemmCall = true;
           auto ftz = op->getAttrOfType<BoolAttr>("allow_subnormal_ftz");
           auto impl = op->getAttrOfType<StringAttr>("ci.implementation");
           if (!ftz || !impl) {
             op->emitError(
                 "brgemm_call requires allow_subnormal_ftz and ci.implementation");
             return WalkResult::interrupt();
           }
           bool isBf16 = impl.getValue() == "exits/mojo::onednn-brgemm-bf16";
           if (ftz.getValue() != isBf16) {
             op->emitError(
                 "brgemm_call allow_subnormal_ftz disagrees with implementation contract");
             return WalkResult::interrupt();
           }
           Operation *next = op->getNextNode();
           if (!next || next->getName().getStringRef() != "mojo_row.check_status" ||
               next->getOperand(0) != op->getResult(0)) {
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
    prog.getRegion(1).walk([&](Operation *op) {
      auto n = op->getName().getStringRef();
      if (n == "mojo_row.host_thread_scratch_alloc") {
        auto sb = op->getAttrOfType<IntegerAttr>("stack_bytes");
        auto al = op->getAttrOfType<IntegerAttr>("alignment");
        sawScratchAlloc = sb && sb.getInt() > 0 && al && al.getInt() == 64;
      } else if (n == "mojo_row.host_thread_scratch_free") {
        sawScratchFree = true;
      } else if (n == "mojo_row.host_call_panel") {
        calls.push_back(op);
      } else if (n == "mojo_row.host_omp_thread_info") {
        grids.insert(op->getBlock());
      } else if (n == "mojo_row.host_brgemm_ctx_switch") {
        sawCtxSwitch = true;
      } else if (n == "mojo_row.host_brgemm_ctx_release") {
        sawCtxRelease = true;
      }
    });
    // Validate compute worksharing at each panel call. The preceding packing
    // loop can require an OpenMP barrier even with a static compute grid.
    auto scheduled = [&](Operation *call) {
      for (auto *op = call; op != &prog; op = op->getParentOp()) {
        if (op->getName().getStringRef() == "mojo_row.host_omp_for")
          return op->getAttrOfType<BoolAttr>("nowait").getValue();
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
