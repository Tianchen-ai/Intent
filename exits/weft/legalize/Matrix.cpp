#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/HostBuilder.h"
#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerChoice.h"
#include "Matrix.h"
#include "../ir/WeftTypes.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Matrix.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include <algorithm>
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
using intentdsl::wefthost::formatWeftAbiDtype;
using intentdsl::wefthost::formatWeftCarrier;
using intentdsl::wefthost::makeWeftConstAttr;
using intentdsl::wefthost::MatrixProgramOp;
using intentdsl::wefthost::parseWeftScalar;
using intentdsl::wefthost::TaskAssumeOp;
using intentdsl::wefthost::TaskBinaryOp;
using intentdsl::wefthost::TaskCastOp;
using intentdsl::wefthost::TaskCommitOp;
using intentdsl::wefthost::TaskCompareOp;
using intentdsl::wefthost::TaskConstOp;
using intentdsl::wefthost::TaskNewOp;
using intentdsl::wefthost::TaskSliceOp;
using intentdsl::wefthost::TaskSource;
using intentdsl::wefthost::WeftType;
using intentdsl::wefthost::WeftTypeKind;

TerminalPrinter weftTerminalPrinter();

namespace {
struct WeftTypeSpec {
  Type elemTy;
  SmallVector<int64_t> dims, axes;

  WeftType viewType(MLIRContext *ctx) const {
    return WeftType::getView(ctx, elemTy, dims, axes);
  }
  WeftType sliceType(MLIRContext *ctx) const {
    return WeftType::getSlice(ctx, elemTy, dims, axes);
  }
  Type valueType(MLIRContext *ctx) const {
    if (dims.empty())
      return elemTy;
    return WeftType::getValue(ctx, elemTy, dims, axes);
  }
};

Value slicePanel(OpBuilder &b, Location loc, Value viewArgument,
                 ArrayRef<std::optional<Value>> coords, bool admit) {
  auto view = cast<WeftType>(viewArgument.getType());
  WeftTypeSpec sub{view.getElementType(), {}, {}};
  SmallVector<Attribute> selectors;
  SmallVector<Value> operands{viewArgument};
  for (auto [axis, coordinate] : llvm::enumerate(coords)) {
    if (coordinate) {
      selectors.push_back(b.getStringAttr("index"));
      operands.push_back(*coordinate);
    } else {
      selectors.push_back(b.getStringAttr("all"));
      sub.dims.push_back(view.getDims()[axis]);
      sub.axes.push_back(view.getAxes()[axis]);
    }
  }
  auto *ctx = b.getContext();
  Type slice = sub.sliceType(ctx);
  Type result = admit ? sub.valueType(ctx) : slice;
  return b.create<TaskSliceOp>(loc, result, operands, b.getArrayAttr(selectors),
                               TypeAttr::get(slice), b.getBoolAttr(admit));
}

Type lowerPanelCarrier(Type type) {
  if (auto vector = dyn_cast<VectorType>(type))
    return WeftType::getValue(type.getContext(), vector.getElementType(),
                              vector.getShape(), {2});
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor)
    return type;
  auto encoding = cast<intentdsl::cpu::PanelEncodingAttr>(tensor.getEncoding());
  auto axes = encoding.getAxes().asArrayRef();
  SmallVector<int64_t> dims(tensor.getShape());
  for (auto [dim, axis] : llvm::zip(dims, axes))
    if (ShapedType::isDynamic(dim))
      dim = axis == 2 ? -2 : -1;
  WeftTypeSpec spec{tensor.getElementType(), std::move(dims), SmallVector<int64_t>(axes)};
  return encoding.getSlice() ? spec.sliceType(type.getContext())
                              : spec.valueType(type.getContext());
}

struct LowerPanelAdd : OpConversionPattern<intentdsl::cpu::PanelAdd> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelAdd op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<intentdsl::wefthost::TaskBinaryOp>(
        op, op.getType(), args.getLhs(), args.getRhs(),
        rw.getStringAttr("add"), arith::FastMathFlagsAttr{});
    return success();
  }
};

struct LowerPanelConvert : OpConversionPattern<intentdsl::cpu::PanelConvert> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelConvert op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    if (args.getInput().getType() == op.getType()) {
      rw.replaceOp(op, args.getInput());
      return success();
    }
    rw.replaceOpWithNewOp<intentdsl::wefthost::TaskCastOp>(
        op, op.getType(), args.getInput(), rw.getStringAttr("cast"));
    return success();
  }
};

struct LowerPanelRead : OpConversionPattern<intentdsl::cpu::PanelRead> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelRead op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    auto view = dyn_cast<WeftType>(args.getView().getType());
    if (!view || view.getKind() != WeftTypeKind::View ||
        args.getCoordinates().size() > view.getDims().size())
      return rw.notifyMatchFailure(op, "expected a bound panel view and coordinates");
    SmallVector<std::optional<Value>> coords(args.getCoordinates().begin(),
                                            args.getCoordinates().end());
    coords.resize(view.getDims().size());
    rw.replaceOp(op, slicePanel(rw, op.getLoc(), args.getView(), coords, true));
    return success();
  }
};

struct LowerPanelSplat : OpConversionPattern<intentdsl::cpu::PanelSplat> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelSplat op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<TaskNewOp>(op, op.getType(), args.getScalar());
    return success();
  }
};

struct LowerPanelScale : OpConversionPattern<intentdsl::cpu::PanelScale> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelScale op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<intentdsl::wefthost::TaskBinaryOp>(
        op, op.getType(), args.getScalar(), args.getPanel(),
        rw.getStringAttr("mul"), arith::FastMathFlagsAttr{});
    return success();
  }
};

struct LowerPanelMultiply : OpConversionPattern<intentdsl::cpu::PanelMultiply> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelMultiply op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<TaskBinaryOp>(op, op.getType(), args.getLhs(),
                                         args.getRhs(), rw.getStringAttr("mul"),
                                         arith::FastMathFlagsAttr{});
    return success();
  }
};

struct LowerPanelWrite : OpConversionPattern<intentdsl::cpu::PanelWrite> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelWrite op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    auto view = dyn_cast<WeftType>(args.getView().getType());
    if (!view || args.getCoordinates().size() > view.getDims().size())
      return rw.notifyMatchFailure(op, "expected a bound writable panel view");
    if (view.getKind() == WeftTypeKind::Slice) {
      if (!args.getCoordinates().empty())
        return rw.notifyMatchFailure(op, "a bound slice takes no extra coordinates");
      rw.replaceOpWithNewOp<TaskCommitOp>(op, args.getValue(), args.getView());
      return success();
    }
    SmallVector<std::optional<Value>> coords(args.getCoordinates().begin(),
                                            args.getCoordinates().end());
    coords.resize(view.getDims().size());
    rw.replaceOpWithNewOp<TaskCommitOp>(
        op, args.getValue(), slicePanel(rw, op.getLoc(), args.getView(), coords, false));
    return success();
  }
};
struct LowerPanelConstant : OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(arith::ConstantOp op, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!op->hasAttr("cpu.register_tile"))
      return failure();
    rw.replaceOpWithNewOp<TaskConstOp>(op, op.getType(), op.getValue());
    return success();
  }
};

struct LowerPanelSlice : OpConversionPattern<intentdsl::cpu::PanelSlice> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelSlice op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    auto view = dyn_cast<WeftType>(args.getView().getType());
    if (!view || view.getKind() != WeftTypeKind::View ||
        args.getCoordinates().size() > view.getDims().size())
      return rw.notifyMatchFailure(op, "expected a bound panel subview");
    SmallVector<std::optional<Value>> coords(args.getCoordinates().begin(),
                                            args.getCoordinates().end());
    coords.resize(view.getDims().size());
    rw.replaceOp(op, slicePanel(rw, op.getLoc(), args.getView(), coords, false));
    return success();
  }
};

struct LowerPanelAssume : OpConversionPattern<intentdsl::cpu::PanelAssume> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelAssume op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    Value condition = rw.create<TaskCompareOp>(
        op.getLoc(), rw.getI1Type(), args.getValue(), args.getBound(),
        rw.getStringAttr(op.getUpper() ? "le" : "gt"));
    rw.replaceOpWithNewOp<TaskAssumeOp>(op, condition);
    return success();
  }
};
struct LowerPanelContract : OpConversionPattern<intentdsl::cpu::PanelContract> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelContract op,
                                OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    using intentdsl::cpu::MatrixEngine;
    auto engine = static_cast<MatrixEngine>(op.getEngine());
    StringRef implementation = op.getImplementation();
    StringRef mode = "auto";
    if (engine == MatrixEngine::Brgemm) {
      mode = implementation.rsplit("::").second;
      if (mode.empty())
        mode = implementation;
    } else if (cast<WeftType>(args.getLhs().getType()).getElementType().isBF16() &&
               engine != MatrixEngine::MatrixBFloat) {
      mode = "vector";
    }
    auto result = rw.create<intentdsl::wefthost::TaskContractOp>(
        op.getLoc(), op.getType(), ValueRange{args.getLhs(), args.getRhs()},
        rw.getStringAttr("outer_contract"), op.getReductionAxesAttr(),
        op.getAccumulatorTypeAttr(), rw.getStringAttr(mode),
        op.getAllowSubnormalFtzAttr());
    result->setAttr("ci.implementation", rw.getStringAttr(implementation));
    rw.replaceOp(op, result.getResult());
    return success();
  }
};

} // namespace

void registerMatrixEpiloguePatterns(Unit &unit, DialectGate &gate) {
  gate.illegalOps.insert(intentdsl::cpu::PanelAdd::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::PanelConvert::getOperationName().str());
  PatternContribution pattern;
  pattern.name = "matrix-epilogue";
  pattern.at = "weft@realized";
  pattern.kind = PatternKind::Conversion;
  pattern.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                        const TargetProfile &) {
    patterns.add<LowerPanelAdd, LowerPanelConvert>(*types, patterns.getContext());
  };
  pattern.dependentDialects = [](DialectRegistry &r) {
    r.insert<intentdsl::cpu::CpuDialect, intentdsl::wefthost::WeftHostDialect>();
  };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}

void registerRegisterTilePatterns(Unit &unit, DialectGate &gate) {
  gate.illegalOps.insert(intentdsl::cpu::PanelContract::getOperationName().str());
  PatternContribution matrixEngine;
  matrixEngine.name = "matrix-engines";
  matrixEngine.at = "weft@realized";
  matrixEngine.kind = PatternKind::Conversion;
  matrixEngine.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                              const TargetProfile &) {
    patterns.add<LowerPanelContract>(*types, patterns.getContext());
  };
  unit.patterns.push_back({std::move(matrixEngine), COMPILERINFRA_SOURCE});
  gate.illegalOps.insert(intentdsl::cpu::PanelRead::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::PanelSplat::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::PanelScale::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::PanelMultiply::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::PanelWrite::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::PanelSlice::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::PanelAssume::getOperationName().str());
  PatternContribution pattern;
  pattern.name = "register-tile";
  pattern.at = "weft@realized";
  pattern.kind = PatternKind::Conversion;
  pattern.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                        const TargetProfile &) {
    patterns.add<LowerPanelRead, LowerPanelSplat, LowerPanelScale,
                 LowerPanelMultiply, LowerPanelWrite, LowerPanelSlice,
                 LowerPanelAssume, LowerPanelConstant>(
        *types, patterns.getContext());
  };
  pattern.dynamicOps = {{arith::ConstantOp::getOperationName().str(),
                         [](Operation *op, const TargetProfile &) {
                           return !op->hasAttr("cpu.register_tile");
                         }}};
  pattern.dependentDialects = [](DialectRegistry &r) {
    r.insert<intentdsl::cpu::CpuDialect, intentdsl::wefthost::WeftHostDialect,
             arith::ArithDialect>();
  };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}

static llvm::Expected<std::string> taskPackageABI(MatrixProgramOp prog) {
  auto fn = prog->getParentOfType<func::FuncOp>();
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi)
    return abi.takeError();
  auto tile = prog.getTile();

  llvm::json::Array slots, ranks, compact;
  for (auto [tyA, wrA] : llvm::zip(prog.getSlotTypes(), prog.getSlotWrites())) {
    auto wt = cast<WeftType>(cast<TypeAttr>(tyA).getValue());
    std::string dt = formatWeftAbiDtype(wt.getElementType());
    bool wr = cast<BoolAttr>(wrA).getValue();
    slots.push_back(llvm::json::Object{{"dtype", dt},
                                       {"direction", wr ? "Out" : "In"},
                                       {"encoding", "dense." + dt}});
  }
  for (int64_t r : prog.getTaskRanks())
    ranks.push_back(r);
  for (int64_t c : prog.getContiguousSlots())
    compact.push_back(c);

  llvm::json::Object pkg{
      {"version", 3},
      {"task", ""},
      {"host", ""},
      {"native_symbol", "matrix_panel_instance"},
      {"task_slots", std::move(slots)},
      {"task_ranks", std::move(ranks)},
      {"contiguous_slots", std::move(compact)},
      {"shape_parameters", llvm::json::Array{"R", "C"}},
      {"domain", intentdsl::publishDomain(fn)},
      {"abi", std::move(*abi)},
      {"rows", llvm::json::Array{llvm::json::Object{{"grain", tile[0]},
                                                    {"columns", tile[1]}}}}};
  if (prog.getImplementation() == "exits/weft::weft-amx-bf16")
    pkg["native_worker_check"] = true;
  return llvm::formatv("{0}", llvm::json::Value(std::move(pkg))).str();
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
    auto *ctx = b.getContext();
    Location loc = fn.getLoc();

    SmallVector<Attribute> viewTypes, argWrites;
    SmallVector<int64_t> taskRanks, contigSlots, stridedSlots;
    auto views = executable.getSlots().front().getOps<intentdsl::cpu::PanelView>();
    for (auto [i, view] : llvm::enumerate(views)) {
      SmallVector<int64_t> dims(view.getExtents()), axes(view.getAxes());
      for (auto [dim, axis] : llvm::zip(dims, axes))
        if (axis == 2 && dim < 0)
          dim = -2;
      taskRanks.push_back(dims.size());
      (view.getStrides().empty() ? contigSlots : stridedSlots).push_back(i);
      viewTypes.push_back(TypeAttr::get(
          WeftType::getView(ctx, view.getElementType(), dims, axes)));
      argWrites.push_back(view.getWritesAttr());
    }

    OperationState progState(
        loc, intentdsl::wefthost::MatrixProgramOp::getOperationName());
    progState.addAttribute("tile", tile);
    progState.addAttribute("extents", extents);
    progState.addAttribute("implementation", executable.getImplementationAttr());
    progState.addAttribute("uses_brgemm", b.getBoolAttr(usesBrgemm));
    progState.addAttribute("denormal-fp-math",
                           b.getStringAttr(executable.getDenormalMode()));
    progState.addAttribute("slot_types", b.getArrayAttr(viewTypes));
    progState.addAttribute("slot_writes", b.getArrayAttr(argWrites));
    progState.addAttribute("task_ranks", b.getDenseI64ArrayAttr(taskRanks));
    progState.addAttribute("contiguous_slots",
                           b.getDenseI64ArrayAttr(contigSlots));
    progState.addRegion();
    progState.addRegion();
    Operation *prog = b.create(progState);


    // ---------------- Region 0: Task ("task.weftir") ----------------
    Block &taskTop = prog->getRegion(0).emplaceBlock();
    b.setInsertionPointToEnd(&taskTop);

    OperationState tkState(loc,
                           intentdsl::wefthost::TaskKernelOp::getOperationName());
    tkState.addAttribute("sym", FlatSymbolRefAttr::get(ctx, "matrix_panel"));
    tkState.addAttribute(
        "source_kind",
        b.getI32IntegerAttr(static_cast<int32_t>(TaskSource::MatrixPanel)));
    tkState.addAttribute("view_types", b.getArrayAttr(viewTypes));
    SmallVector<Attribute> access;
    for (Attribute writes : argWrites)
      access.push_back(b.getStringAttr(cast<BoolAttr>(writes).getValue()
                                           ? "write" : "read"));
    tkState.addAttribute("arg_access", b.getArrayAttr(access));
    tkState.addAttribute("arg_aliases",
                         b.getDenseI64ArrayAttr(SmallVector<int64_t>(viewTypes.size(), 0)));
    tkState.addAttribute("shape_symbols", b.getArrayAttr({
        FlatSymbolRefAttr::get(ctx, "R"), FlatSymbolRefAttr::get(ctx, "C")}));
    tkState.addAttribute("strided_slots", b.getDenseI64ArrayAttr(stridedSlots));
    Block &tkBb = tkState.addRegion()->emplaceBlock();
    SmallVector<Value> viewArgs;
    for (Attribute type : viewTypes)
      viewArgs.push_back(tkBb.addArgument(cast<TypeAttr>(type).getValue(), loc));
    Value symR = tkBb.addArgument(b.getIndexType(), loc);
    Value symC = tkBb.addArgument(b.getIndexType(), loc);
    tkBb.addArgument(WeftType::getRootDomain(ctx), loc);
    b.create(tkState);
    b.create<intentdsl::wefthost::EndOp>(loc);

    b.setInsertionPointToEnd(&tkBb);
    viewArgs.append({symR, symC});
    intentdsl::cpu::bindMatrixBody(b, executable.getPanel(), viewArgs, lowerPanelCarrier);
    b.create<intentdsl::wefthost::EndOp>(loc);

    // ---------------- Region 1: Host ("host.c") ----------------
    Block &hostTop = prog->getRegion(1).emplaceBlock();
    b.setInsertionPointToEnd(&hostTop);

    SmallVector<Attribute> hostArgTypeAttrs;
    for (auto arg : fn.getArguments())
      hostArgTypeAttrs.push_back(TypeAttr::get(arg.getType()));

    OperationState hfnState(loc,
                            intentdsl::wefthost::HostFnOp::getOperationName());
    hfnState.addAttribute("arg_types", b.getArrayAttr(hostArgTypeAttrs));
    hfnState.addAttribute("extents", extents);
    hfnState.addAttribute("tile", tile);
    intentdsl::cpu::addMatrixHostRequirements(hfnState, executable);
    Block &hBb = hfnState.addRegion()->emplaceBlock();
    b.create(hfnState);
    b.create<intentdsl::wefthost::EndOp>(loc);

    SmallVector<Value> hostArgs;
    for (auto arg : fn.getArguments()) {
      hostArgs.push_back(hBb.addArgument(arg.getType(), loc));
      if (auto mt = dyn_cast<MemRefType>(arg.getType())) {
        int rank = mt.getRank();
        if (rank > 2)
          for (int j = 0; j < rank - 1; ++j)
            hBb.addArgument(b.getIndexType(), loc);
        for (int j = 0; j < rank; ++j)
          hBb.addArgument(b.getIndexType(), loc);
      }
    }
    for (int j = 0; j < 4; ++j)
      hBb.addArgument(b.getIndexType(), loc); // rows, columns, grain, panel
    Value workersVal = hBb.addArgument(b.getIndexType(), loc);

    b.setInsertionPointToEnd(&hBb);
    b.create<intentdsl::wefthost::EndOp>(loc);

    b.setInsertionPoint(hBb.getTerminator());
    hostArgs.push_back(workersVal);
    intentdsl::cpu::bindMatrixBody(b, executable.getHost(), hostArgs);
    b.eraseOp(executable);
    return success();
  }
};
} // namespace

void registerMatrixExecutablePattern(Unit &unit, DialectGate &gate) {
  gate.illegalOps.insert(intentdsl::cpu::MatrixExecutable::getOperationName().str());
  PatternContribution pattern;
  pattern.name = "matrix-containers";
  pattern.at = "weft@realized";
  pattern.kind = PatternKind::Conversion;
  pattern.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                        const TargetProfile &) {
    patterns.add<LowerMatrixExecutable>(*types, patterns.getContext());
  };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}

namespace {
struct PublishWeftMatrixABI
    : PassWrapper<PublishWeftMatrixABI, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PublishWeftMatrixABI)
  void runOnOperation() final {
    ModuleOp m = getOperation();
    auto fn = *m.getOps<func::FuncOp>().begin();
    auto programs = fn.getOps<MatrixProgramOp>();
    if (programs.empty())
      return;
    intentdsl::cpu::narrowMaterializedAddresses(m);
    auto prog = *programs.begin();
    OpBuilder b(m.getContext());
    fn->setAttr("weft_host.entry", b.getStringAttr("intent_entry"));
    auto abi = taskPackageABI(prog);
    if (!abi) {
      prog.emitError() << llvm::toString(abi.takeError());
      signalPassFailure();
      return;
    }
    m->setAttr("weft_host.package", b.getStringAttr(*abi));
  }
};
} // namespace

void publishWeftMatrixABI(OpPassManager &pm) {
  pm.addPass(std::make_unique<PublishWeftMatrixABI>());
}

LogicalResult verifyWeftMatrix(MatrixProgramOp prog, const TargetProfile &p,
                               bool callable) {
  using namespace intentdsl::wefthost;
  auto fn = prog->getParentOfType<func::FuncOp>();
  auto m = fn->getParentOfType<ModuleOp>();
  if (prog.getTask().empty() || prog.getHost().empty())
    return prog.emitError("incomplete weft_host.matrix_program regions");

  StringRef progImpl = prog.getImplementation();
  bool usesBrg = prog.getUsesBrgemm();
  auto extents = prog.getExtents();
  if (extents.size() != 4)
    return prog.emitError("missing matrix_program implementation or extents");
  if (auto err = p.checkImplementation(progImpl))
    return prog.emitError() << llvm::toString(std::move(err)), failure();
  if (usesBrg != progImpl.starts_with("exits/weft::onednn-brgemm-"))
    return prog.emitError(
        "matrix_program uses_brgemm disagrees with bound implementation");

  bool sawContract = false, sawReductionLoop = false;
  bool badWalk =
      prog.walk([&](Operation *op) {
         if (auto address = dyn_cast<AddressOp>(op)) {
           auto bits = address.getIndexBits();
           if (bits != 32 && bits != 64) {
             op->emitError("weft_host.address requires i32 or i64 index_bits");
             return WalkResult::interrupt();
           }
           if (bits == 32 &&
               !intentdsl::cpu::canNarrowLinearAddress(*op)) {
             op->emitError(
                 "32-bit Weft matrix address lacks a proven signed i32 range");
             return WalkResult::interrupt();
           }
         } else if (isa<TaskContractOp>(op)) {
           sawContract = true;
           auto ciImpl = op->getAttrOfType<StringAttr>("ci.implementation");
           if (ciImpl != progImpl) {
             op->emitError(
                 "task_contract ci.implementation disagrees with matrix_program");
             return WalkResult::interrupt();
           }
         } else if (auto loop = dyn_cast<TaskForOp>(op)) {
           sawReductionLoop |= !loop.getInits().empty();
         } else if (isa<HostOmpParallelOp, HostOmpForOp, HostForOp, HostIfOp>(op)) {
           if (op->getNumRegions() != 1 || op->getRegion(0).empty() ||
               op->getRegion(0).front().empty() ||
               !isa<EndOp>(op->getRegion(0).front().back())) {
             op->emitError("incomplete Weft host control-flow region");
             return WalkResult::interrupt();
           }
         }
         return WalkResult::advance();
       }).wasInterrupted();
  if (badWalk)
    return failure();
  if (extents[2] > 0 && !sawContract && (usesBrg || !sawReductionLoop))
    return prog.emitError(
        "non-empty matrix reduction requires a bound contraction or native reduction loop");

  if (failed(weftTerminalPrinter().verify(m, p)))
    return failure();

  if (callable) {
    if (fn->getAttrOfType<StringAttr>("weft_host.entry") != "intent_entry")
      return fn.emitError("missing synchronous Weft matrix host entry");
    auto expected = taskPackageABI(prog);
    if (!expected)
      return fn.emitError() << llvm::toString(expected.takeError()), failure();
    auto pkg = m->getAttrOfType<StringAttr>("weft_host.package");
    if (!pkg || pkg.getValue() != *expected)
      return fn.emitError("weft_host.package disagrees with verified matrix ABI"),
             failure();
  }
  return success();
}
} // namespace CI_UNIT_NAMESPACE
