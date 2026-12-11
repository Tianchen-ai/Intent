#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "NaturalExp.h"
#include "intentdsl/levels/execution/cpu/ir/HostPackingPatterns.h"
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

struct LowerFullPanel : OpConversionPattern<scf::IfOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(scf::IfOp op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    auto shape = op->getAttrOfType<DenseI64ArrayAttr>("cpu.panel_full_tile");
    if (!shape || shape.size() != 2 || op.getNumResults() ||
        !op.getElseRegion().empty())
      return failure();
    Value condition = args.getCondition();
    auto both = condition.getDefiningOp<arith::AndIOp>();
    auto bound = [](Value value, int64_t extent) -> arith::CmpIOp {
      auto equal = value.getDefiningOp<arith::CmpIOp>();
      if (!equal || equal.getPredicate() != arith::CmpIPredicate::eq)
        return {};
      auto constant = equal.getRhs().getDefiningOp<arith::ConstantIntOp>();
      return constant && constant.value() == extent ? equal : arith::CmpIOp{};
    };
    auto rows = bound(both ? both.getLhs() : condition, shape[0]);
    auto columns = both ? bound(both.getRhs(), shape[1]) : arith::CmpIOp{};
    if (!rows || (both && !columns))
      return failure();
    auto lowered = rw.create<MojoIfFullTile>(
        op.getLoc(), rows.getLhs(), columns ? columns.getLhs() : rows.getLhs(),
        shape[0], shape[1], bool(columns));
    intentdsl::cpu::detail::movePackingBody<MojoEnd>(rw, op.getThenRegion(),
                                                     lowered.getBody());
    auto eraseComparison = [&](arith::CmpIOp compare) {
      if (compare && compare->hasOneUse()) {
        Operation *constant = compare.getRhs().getDefiningOp();
        bool eraseConstant = constant->hasOneUse();
        rw.eraseOp(compare);
        if (eraseConstant)
          rw.eraseOp(constant);
      }
    };
    if (!both || both->hasOneUse()) {
      if (both)
        rw.eraseOp(both);
      eraseComparison(rows);
      eraseComparison(columns);
    }
    rw.eraseOp(op);
    return success();
  }
};

struct LowerPanelTail : OpConversionPattern<scf::ForOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(scf::ForOp op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    auto fullStep = op->getAttrOfType<BoolAttr>("cpu.panel_tail");
    if (!fullStep || op.getNumResults())
      return failure();
    Value limit = args.getUpperBound();
    arith::SubIOp peeled;
    if (fullStep.getValue()) {
      peeled = limit.getDefiningOp<arith::SubIOp>();
      auto step = args.getStep().getDefiningOp<arith::ConstantIndexOp>();
      auto excluded = peeled ? peeled.getRhs().getDefiningOp<arith::ConstantIndexOp>()
                             : arith::ConstantIndexOp{};
      if (!step || !excluded || excluded.value() + 1 != step.value())
        return failure();
      limit = peeled.getLhs();
    }
    auto lowered = rw.create<MojoWhileLt>(op.getLoc(), args.getLowerBound(),
                                           limit, args.getStep(), fullStep);
    intentdsl::cpu::detail::movePackingBody<MojoEnd>(rw, op.getRegion(),
                                                     lowered.getBody());
    if (peeled && peeled->hasOneUse()) {
      Operation *excluded = peeled.getRhs().getDefiningOp();
      bool eraseExcluded = excluded->hasOneUse();
      rw.eraseOp(peeled);
      if (eraseExcluded)
        rw.eraseOp(excluded);
    }
    rw.eraseOp(op);
    return success();
  }
};

struct LowerPanelReduction : OpConversionPattern<scf::ForOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(scf::ForOp op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    if (!op->hasAttr("cpu.panel_reduction"))
      return failure();
    auto yield = cast<scf::YieldOp>(op.getBody()->getTerminator());
    for (auto [carried, next] : llvm::zip_equal(op.getRegionIterArgs(),
                                               yield.getResults())) {
      if (next == carried)
        continue;
      auto update = next.getDefiningOp<intentdsl::cpu::PanelAccumulatorUpdate>();
      if (update && update.getAccumulator() == carried)
        continue;
      auto inner = next.getDefiningOp<scf::ForOp>();
      if (!inner || !inner->hasAttr("cpu.panel_reduction") ||
          inner.getInitArgs()[cast<OpResult>(next).getResultNumber()] != carried)
        return rw.notifyMatchFailure(op, "panel reduction must update its own carry");
    }
    Location loc = op.getLoc();
    auto loop = rw.create<MojoForRange>(
        loc, args.getLowerBound(), args.getUpperBound(), args.getStep());
    auto *body = rw.createBlock(&loop.getBody(), {}, {rw.getIndexType()}, {loc});
    SmallVector<Value> blockArgs{body->getArgument(0)};
    llvm::append_range(blockArgs, args.getInitArgs());
    rw.inlineBlockBefore(op.getBody(), body, body->end(), blockArgs);
    rw.setInsertionPoint(body->getTerminator());
    rw.replaceOpWithNewOp<MojoEnd>(body->getTerminator());
    rw.replaceOp(op, args.getInitArgs());
    return success();
  }
};

struct LowerPanelAccumulatorUpdate
    : OpConversionPattern<intentdsl::cpu::PanelAccumulatorUpdate> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelAccumulatorUpdate op,
                                OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.create<MojoAccWrite>(op.getLoc(), args.getAccumulator(), args.getValue());
    rw.replaceOp(op, args.getAccumulator());
    return success();
  }
};

template <typename Access>
Value lowerPanelOffset(Access op, typename Access::Adaptor args,
                       ConversionPatternRewriter &rw) {
  auto layout = op.getLanesAttr();
  return rw.create<MojoAddress>(
      op.getLoc(), rw.getIndexType(), args.getView(), args.getCoordinates(),
      layout.getStrides(), rw.getI32IntegerAttr(64), layout.getExtents(),
      layout.getTileAxes(), layout.getTileSizes());
}

template <typename Access>
struct LowerPanelAccess : OpConversionPattern<Access> {
  using OpConversionPattern<Access>::OpConversionPattern;
  LogicalResult matchAndRewrite(Access op, typename Access::Adaptor args,
                                ConversionPatternRewriter &rw) const override {
    using namespace intentdsl::cpu;
    if constexpr (std::is_same_v<Access, PanelRead> ||
                  std::is_same_v<Access, PanelWrite>) {
      if (!op.getLanesAttr())
        return rw.notifyMatchFailure(op, "expected a lane access");
    }
    Value offset = lowerPanelOffset(op, args, rw);
    if constexpr (std::is_same_v<Access, PanelWrite>) {
      auto width = cast<VectorType>(op.getValue().getType()).getNumElements();
      rw.replaceOpWithNewOp<MojoStoreVec>(op, args.getView(), offset,
          args.getValue(), width, op.getLanesAttr().getLaneStride());
    } else if constexpr (std::is_same_v<Access, PanelRead>) {
      auto width = cast<VectorType>(op.getType()).getNumElements();
      rw.replaceOpWithNewOp<MojoLoadVec>(op, op.getType(), args.getView(),
          offset, width, op.getLanesAttr().getLaneStride());
    } else if constexpr (std::is_same_v<Access, PanelLoadBitcast>) {
      auto width = cast<VectorType>(op.getType()).getNumElements();
      rw.replaceOpWithNewOp<MojoLoadBitcastVec>(
          op, op.getType(), args.getView(), offset, op.getScalarType(), width);
    } else {
      rw.replaceOpWithNewOp<MojoLoadI32Xor>(op, op.getType(), args.getView(),
                                           offset);
    }
    return success();
  }
};
} // namespace

void registerMatrixEpiloguePatterns(Unit &unit, DialectGate &gate) {
  using namespace intentdsl::cpu;
  for (StringRef op : {PanelAccumulatorBuffer::getOperationName(),
                       PanelAccumulatorInit::getOperationName(),
                       PanelAccumulatorRead::getOperationName(),
                       PanelAccumulatorUpdate::getOperationName(),
                       PanelRead::getOperationName(), PanelWrite::getOperationName(),
                       PanelLoadDot4Lhs::getOperationName(), PanelLoadBitcast::getOperationName(),
                       PanelVectorCast::getOperationName(), PanelBroadcastLane::getOperationName(),
                       PanelFma::getOperationName(), PanelDot4::getOperationName(),
                       PanelReturn::getOperationName()})
    gate.illegalOps.insert(op.str());
  PatternContribution panel;
  panel.name = "panel-computation";
  panel.at = "mojo@realized";
  panel.kind = PatternKind::Conversion;
  panel.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                      const TargetProfile &) {
    using intentdsl::cpu::detail::LowerPackingPrimitive;
    patterns.add<
        LowerPanelReduction, LowerPanelAccumulatorUpdate,
        LowerPackingPrimitive<PanelAccumulatorBuffer, MojoStackAlloc>,
        LowerPackingPrimitive<PanelAccumulatorInit, MojoAccDecl>,
        LowerPackingPrimitive<PanelAccumulatorRead, MojoAccRead>,
        LowerPanelAccess<PanelRead>, LowerPanelAccess<PanelWrite>,
        LowerPanelAccess<PanelLoadDot4Lhs>, LowerPanelAccess<PanelLoadBitcast>,
        LowerPackingPrimitive<PanelVectorCast, MojoSplatCast>,
        LowerPackingPrimitive<PanelBroadcastLane, MojoSplatLane>,
        LowerPackingPrimitive<PanelFma, MojoSimdFma>,
        LowerPackingPrimitive<PanelDot4, MojoVnniDot4>,
        LowerPackingPrimitive<PanelReturn, MojoPanelReturn>>(
        *types, patterns.getContext());
    patterns.add<LowerFullPanel, LowerPanelTail>(*types, patterns.getContext(),
                                               PatternBenefit(2));
  };
  unit.patterns.push_back({std::move(panel), COMPILERINFRA_SOURCE});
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

llvm::Expected<std::string> panelPackageABI(MojoMatrixProgram prog) {
  auto fn = prog->getParentOfType<func::FuncOp>();
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi)
    return abi.takeError();
  auto tile = prog.getTile();
  llvm::json::Value package(llvm::json::Object{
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
  return llvm::formatv("{0}", package).str();
}

namespace {
struct LowerMatrixExecutable
    : OpConversionPattern<intentdsl::cpu::MatrixExecutable> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::MatrixExecutable executable,
                                OpAdaptor,
                                ConversionPatternRewriter &b) const override {
    using intentdsl::cpu::MatrixEngine;
    auto fn = executable->getParentOfType<func::FuncOp>();
    auto extents = executable.getExtentsAttr();
    auto tile = executable.getTileAttr();
    auto engine = static_cast<MatrixEngine>(executable.getEngine());
    bool usesBrgemm = engine == MatrixEngine::Brgemm;
    auto views = executable.getSlots().front().getOps<intentdsl::cpu::PanelView>();
    Location loc = fn.getLoc();
    auto prog = b.create<MojoMatrixProgram>(
        loc, tile, extents, executable.getImplementationAttr(),
        b.getBoolAttr(usesBrgemm));
    prog->setAttr("denormal-fp-math",
                  b.getStringAttr(executable.getDenormalMode()));

    // ---------------- Region 0: Panel ("row.mojo") ----------------
    Block &panelTop = prog.getPanel().emplaceBlock();
    b.setInsertionPointToEnd(&panelTop);
    SmallVector<Attribute> paramDtypes;
    for (auto view : views)
      paramDtypes.push_back(view.getElementTypeAttr());
    bool usesVnni = engine == MatrixEngine::VnniDot4;
    bool usesBf16Dot = engine == MatrixEngine::Bf16Dot;
    bool useKcMacro = executable.getSplitReduction();
    bool usesStack = usesBrgemm && !useKcMacro;

    auto pfnOp = b.create<MojoPanelFn>(
        loc, b.getArrayAttr(paramDtypes), b.getBoolAttr(usesBrgemm),
        b.getBoolAttr(executable.getRoundsBf16()),
        b.getBoolAttr(usesVnni || usesBf16Dot), b.getBoolAttr(usesStack),
        b.getDenseI64ArrayAttr(tile.asArrayRef().take_front(2)), b.getBoolAttr(useKcMacro));
    b.create<MojoEnd>(loc);

    Block &pfnBb = pfnOp.getBody().emplaceBlock();
    SmallVector<Value> parameters;
    for (auto arg : executable.getPanel().front().getArguments()) {
      Type type = arg.getType();
      parameters.push_back(
          pfnBb.addArgument(isa<MemRefType>(type) ? Type(b.getIndexType()) : type, loc));
    }
    b.setInsertionPointToEnd(&pfnBb);
    intentdsl::cpu::bindMatrixBody(b, executable.getPanel(), parameters);
    b.create<MojoEnd>(loc);

    // ---------------- Region 1: Host ("entry.c") ----------------
    Block &hostTop = prog.getHost().emplaceBlock();
    b.setInsertionPointToEnd(&hostTop);

    OperationState hfnState(loc, MojoHostFn::getOperationName());
    hfnState.addAttribute("extents", extents);
    hfnState.addAttribute("tile", tile);
    hfnState.addAttribute("uses_brgemm", b.getBoolAttr(usesBrgemm));
    intentdsl::cpu::addMatrixHostRequirements(hfnState, executable);
    hfnState.addAttribute("panel_arity", b.getI64IntegerAttr(paramDtypes.size()));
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
    hostArgs.push_back(workersVal);
    intentdsl::cpu::bindMatrixBody(b, executable.getHost(), hostArgs);
    bindNaturalExp(*prog, b);
    b.eraseOp(executable);
    return success();
  }
};
} // namespace

void registerMatrixExecutablePattern(Unit &unit, DialectGate &gate) {
  gate.illegalOps.insert(intentdsl::cpu::MatrixExecutable::getOperationName().str());
  PatternContribution pattern;
  pattern.name = "matrix-containers";
  pattern.at = "mojo@realized";
  pattern.kind = PatternKind::Conversion;
  pattern.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                        const TargetProfile &) {
    patterns.add<LowerMatrixExecutable>(*types, patterns.getContext());
  };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}

LogicalResult verifyMojoMatrix(MojoMatrixProgram prog, const TargetProfile &p,
                               bool callable) {
  auto fn = prog->getParentOfType<func::FuncOp>();
  auto m = fn->getParentOfType<ModuleOp>();
  if (prog.getPanel().empty() || prog.getHost().empty())
    return prog.emitError("incomplete mojo_row.matrix_program regions");

  bool usesBrgemm = prog.getUsesBrgemm();
  bool sawBrgemmCall = false;

  bool badWalk =
      prog.walk([&](Operation *op) {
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
    auto expected = panelPackageABI(prog);
    if (!expected)
      return fn.emitError() << llvm::toString(expected.takeError()), failure();
    auto pkg = m->getAttrOfType<StringAttr>("mojo_row.package");
    if (!pkg || pkg.getValue() != *expected)
      return fn.emitError("mojo_row.package disagrees with verified matrix ABI"),
             failure();
  }
  return success();
}
} // namespace CI_UNIT_NAMESPACE
