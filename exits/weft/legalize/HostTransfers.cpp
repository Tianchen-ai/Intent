#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/cpu/ir/HostPackingPatterns.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/StringSwitch.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace intentdsl::wefthost;

namespace {
struct MatrixPackingTarget {
  using End = EndOp;
  using If = HostIfOp;
  using Address = HostPtrOffsetOp;
  using Load = HostLoadScalarOp;
  using Span = HostSpanOp;
  using Dialect = WeftHostDialect;

  static void addPackingPrimitives(RewritePatternSet &patterns, TypeConverter &types) {
    using intentdsl::cpu::detail::LowerPackingPrimitive;
    patterns.add<LowerPackingPrimitive<intentdsl::cpu::Mx8Scale, HostMx8ScaleOp>,
                 LowerPackingPrimitive<intentdsl::cpu::Mx8StoreScale, HostMx8ScaleElementOp>,
                 LowerPackingPrimitive<intentdsl::cpu::Mx8StoreProduct, HostMx8MulElementOp>>(
        types, patterns.getContext());
  }

  static void replaceThreadInfo(ConversionPatternRewriter &rw,
                                intentdsl::cpu::HostThreadInfo op) {
    Location loc = op.getLoc();
    Value id = rw.create<HostOmpTidOp>(loc, rw.getIndexType());
    Value count = rw.create<HostOmpNthOp>(loc, rw.getIndexType());
    rw.replaceOp(op, {id, count});
  }
  static Region &createTeam(ConversionPatternRewriter &rw,
                            intentdsl::cpu::HostTeam op,
                            intentdsl::cpu::HostTeam::Adaptor args) {
    auto check = op.getCheckWorker() ? rw.getUnitAttr() : UnitAttr{};
    return rw.create<HostOmpParallelOp>(
                 op.getLoc(), ValueRange{args.getWorkers(), args.getCondition()},
                 rw.getBoolAttr(true), rw.getBoolAttr(true),
                 op.getReleaseHardwareAttr(), check)
        .getBody();
  }
  static Region *createWorksharingLoop(
      ConversionPatternRewriter &rw, scf::ForOp loop,
      intentdsl::cpu::HostWorksharingAttr attrs, Value workers, Value condition) {
    SmallVector<Value, 2> controls;
    if (workers)
      controls.append({workers, condition});
    auto combined = rw.getBoolAttr(bool(workers));
    auto nowait = attrs.getNowait().getValue() ? attrs.getNowait() : BoolAttr{};
    return &rw.create<HostOmpForOp>(
                  loop.getLoc(), loop.getLowerBound(), loop.getUpperBound(),
                  loop.getStep(), controls, combined, attrs.getSimd(),
                  attrs.getX86Simd(), attrs.getSchedule(), attrs.getChunk(),
                  combined, combined, rw.getBoolAttr(false), nowait,
                  DenseI64ArrayAttr{})
        .getBody();
  }
  static void replaceAllocation(ConversionPatternRewriter &rw,
                                intentdsl::cpu::AllocBuffer op, Value count,
                                ValueRange cleanup) {
    rw.replaceOpWithNewOp<HostAllocOp>(
        op, op.getBuffer().getType(), count, cleanup, op.getStorageTypeAttr(),
        op.getWorkspaceSlotAttr(), op.getPlacementAttr(), op.getElementBytesAttr(),
        op.getElementsAttr(), op.getCleanupSlotsAttr());
  }
  static void replaceMapStore(ConversionPatternRewriter &rw,
                               intentdsl::cpu::PanelMapStore op,
                               intentdsl::cpu::PanelMapStore::Adaptor args) {
    rw.replaceOpWithNewOp<HostPanelYieldOp>(
        op, args.getValue(), args.getDestination(), args.getOffset(),
        op.getElementTypeAttr(), op.getWidenBf16Attr());
  }
  static void replaceScratch(ConversionPatternRewriter &rw,
                             intentdsl::cpu::PanelScratch op, Value count) {
    rw.replaceOpWithNewOp<HostStackBufferOp>(
        op, op.getType(), count, TypeAttr::get(rw.getF32Type()),
        rw.getI64IntegerAttr(64), op.getStaticCountAttr());
  }
  static void replaceRelease(ConversionPatternRewriter &rw,
                             intentdsl::cpu::ReleaseBuffer op, Value ptr) {
    rw.replaceOpWithNewOp<HostFreeOp>(op, ptr, op.getWorkspaceSlotAttr(), UnitAttr{});
  }

  static Region &createLoop(ConversionPatternRewriter &rw, scf::ForOp op,
                            scf::ForOp::Adaptor args) {
    auto loc = op.getLoc();
    auto lo = args.getLowerBound(), hi = args.getUpperBound(), step = args.getStep();
    if (op->hasAttr("cpu.vectorize")) {
      auto off = rw.getBoolAttr(false), on = rw.getBoolAttr(true);
      return rw.create<HostOmpForOp>(loc, lo, hi, step, ValueRange{}, off, on, on,
                                     rw.getStringAttr("static"), IntegerAttr{},
                                     off, off, off, BoolAttr{},
                                     DenseI64ArrayAttr{}).getBody();
    }
    return rw.create<HostForOp>(loc, lo, hi, step).getBody();
  }

  static void replaceElement(ConversionPatternRewriter &rw,
                             intentdsl::cpu::PanelElement op,
                             intentdsl::cpu::PanelElement::Adaptor args) {
    rw.replaceOpWithNewOp<HostElemOp>(
        op, args.getOperands(), op.getOpAttr(), op.getElemBytesAttr(),
        op.getDstTypeAttr(), op.getSrcTypeAttr(), IntegerAttr{});
  }
};

struct LowerPanelOffset : OpConversionPattern<intentdsl::cpu::PanelOffset> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelOffset op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<AddressOp>(op, op.getType(), args.getIndices(),
                                     op.getStridesAttr(), op.getIndexBitsAttr());
    return success();
  }
};

struct LowerPanelInvoke : OpConversionPattern<intentdsl::cpu::PanelInvoke> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelInvoke op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<HostCallTaskOp>(op, args.getArguments(), op.getStridesAttr());
    return success();
  }
};

struct LowerHostIndexVar : OpConversionPattern<intentdsl::cpu::HostIndexVar> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::HostIndexVar op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<HostDefI64Op>(
        op, op.getType(), args.getInput(), op.getIsMutableAttr(), op.getMaxBoundAttr());
    return success();
  }
};

struct LowerPanelWorkspaceAcquire
    : OpConversionPattern<intentdsl::cpu::PanelWorkspaceAcquire> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelWorkspaceAcquire op,
                                OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<HostAllocOp>(
        op, op.getType(), args.getCount(), args.getCleanup(), op.getElementAttr(),
        op.getSlotAttr(), op.getPlacementAttr(), op.getElementBytesAttr(),
        op.getStaticCountAttr(), op.getCleanupSlotsAttr());
    return success();
  }
};

struct LowerPanelWorkspaceRelease
    : OpConversionPattern<intentdsl::cpu::PanelWorkspaceRelease> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelWorkspaceRelease op,
                                OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<HostFreeOp>(op, args.getPointer(), op.getSlotAttr(), UnitAttr{});
    return success();
  }
};
struct LowerPanelViewPointer
    : OpConversionPattern<intentdsl::cpu::PanelViewPointer> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelViewPointer op,
                                OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<HostViewPtrOp>(
        op, op.getType(), args.getInputs(), op.getElementTypeAttr(),
        op.getIsConstAttr(), op.getPrivateBytesAttr(),
        op.getPrivateBytes() ? rw.getUnitAttr() : UnitAttr{});
    return success();
  }
};

struct LowerHostSpan : OpConversionPattern<HostSpanOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(HostSpanOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rw) const override {
    StringRef instruction = llvm::StringSwitch<StringRef>(op.getOp())
        .Case("memcpy", HostCopySpanOp::getOperationName())
        .Case("zero", HostZeroSpanOp::getOperationName())
        .Case("widen_bf16", HostWidenBf16SpanOp::getOperationName())
        .Case("widen_f16", HostWidenF16SpanOp::getOperationName())
        .Case("widen_transpose_bf16", HostWidenTransposeBf16SpanOp::getOperationName())
        .Case("widen_transpose_f16", HostWidenTransposeF16SpanOp::getOperationName())
        .Case("pack_transpose_u16", HostPackTransposeU16SpanOp::getOperationName())
        .Case("decode_quant_block_lhs", HostDecodeLhsSpanOp::getOperationName())
        .Case("decode_quant_block_rhs", HostDecodeRhsSpanOp::getOperationName())
        .Default({});
    if (instruction.empty())
      return rw.notifyMatchFailure(op, "unknown host span operation");
    OperationState state(op.getLoc(), instruction);
    state.addOperands(operands.getArgs());
    if (instruction == HostDecodeLhsSpanOp::getOperationName() ||
        instruction == HostDecodeRhsSpanOp::getOperationName()) {
      if (!op.getParamsAttr() || !op.getFormatAttr())
        return rw.notifyMatchFailure(op, "quantized span requires format and panel parameters");
      state.addAttribute("params", op.getParamsAttr());
      state.addAttribute("format", op.getFormatAttr());
    } else if (instruction == HostCopySpanOp::getOperationName() ||
               instruction == HostZeroSpanOp::getOperationName()) {
      state.addAttribute("elem_bytes", op.getElemBytesAttr());
    }
    rw.create(state);
    rw.eraseOp(op);
    return success();
  }
};
struct LowerHostElement : OpConversionPattern<HostElemOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(HostElemOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rw) const override {
    StringRef kind = op.getOp();
    if (kind == "assign" && operands.getArgs().size() == 3)
      kind = "store";
    StringRef instruction = llvm::StringSwitch<StringRef>(kind)
        .Case("assign", HostCopyElementOp::getOperationName())
        .Case("store", HostStoreElementOp::getOperationName())
        .Case("expand_bf", HostExpandBf16ElementOp::getOperationName())
        .Case("expand_f16", HostExpandF16ElementOp::getOperationName())
        .Case("memcpy", HostCopyBytesOp::getOperationName())
        .Case("mx8_scale", HostMx8ScaleElementOp::getOperationName())
        .Case("mx8_mul", HostMx8MulElementOp::getOperationName())
        .Case("or_nonfinite", HostOrNonfiniteOp::getOperationName())
        .Default({});
    if (instruction.empty())
      return rw.notifyMatchFailure(op, "unknown host element operation");

    OperationState state(op.getLoc(), instruction);
    state.addOperands(operands.getArgs());
    for (StringRef name : {"dst_type", "src_type"})
      if (auto attr = op->getAttr(name))
        state.addAttribute(name, attr);
    if (kind == "memcpy")
      state.addAttribute("elem_bytes", op.getElemBytesAttr());
    if (kind == "or_nonfinite")
      state.addAttribute("exponent_mask", op->getAttr("exponent_mask"));
    rw.create(state);
    rw.eraseOp(op);
    return success();
  }
};
struct LowerHostAllocation : OpConversionPattern<HostAllocOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(HostAllocOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rw) const override {
    auto place = op.getPlacement();
    auto loc = op.getLoc();
    auto type = op.getBuf().getType();
    auto elem = op.getElemTypeAttr();
    if (place == "stack") {
      rw.replaceOpWithNewOp<HostStackBufferOp>(
          op, type, operands.getCount(), elem, rw.getI64IntegerAttr(64),
          op.getStaticCountAttr());
      return success();
    }
    if (place == "invocation") {
      rw.replaceOpWithNewOp<HostInvocationBufferOp>(
          op, type, operands.getCount(), operands.getCleanup(), elem);
      return success();
    }
    if (place != "heap")
      return rw.notifyMatchFailure(op, "unknown host allocation placement");
    auto cleanup = operands.getCleanup();
    auto slots = op.getCleanupSlotsAttr();
    if (!slots)
      slots = rw.getDenseI64ArrayAttr(SmallVector<int64_t>(cleanup.size(), 3));
    rw.replaceOpWithNewOp<HostWorkspaceBufferOp>(
        op, type, operands.getCount(), cleanup, elem, op.getWsSlotAttr(), slots);
    return success();
  }
};
} // namespace

void registerHostTransferPatterns(compilerinfra::Unit &unit,
                                  compilerinfra::DialectGate &gate) {
  using namespace intentdsl::cpu;
  gate.illegalOps.insert(HostThreadId::getOperationName().str());
  gate.illegalOps.insert(HostErrorPending::getOperationName().str());
  gate.illegalOps.insert(HostContinueIf::getOperationName().str());
  gate.illegalOps.insert(HostIndexVar::getOperationName().str());
  gate.illegalOps.insert(HostIndexAssign::getOperationName().str());
  gate.illegalOps.insert(PanelWorkspaceAcquire::getOperationName().str());
  gate.illegalOps.insert(PanelWorkspaceRelease::getOperationName().str());
  compilerinfra::PatternContribution hostSchedule;
  hostSchedule.name = "host-schedule";
  hostSchedule.at = "weft@realized";
  hostSchedule.kind = compilerinfra::PatternKind::Conversion;
  hostSchedule.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                              const compilerinfra::TargetProfile &) {
    using intentdsl::cpu::detail::LowerPackingPrimitive;
    patterns.add<LowerHostIndexVar, LowerPanelWorkspaceAcquire,
                 LowerPanelWorkspaceRelease,
                 LowerPackingPrimitive<HostIndexAssign, HostAssignOp>,
                 LowerPackingPrimitive<HostContinueIf, HostGuardContinueOp>,
                 LowerPackingPrimitive<HostErrorPending, HostStatusNonzeroOp>,
                 LowerPackingPrimitive<HostThreadId, HostOmpTidOp>>(
        *types, patterns.getContext());
  };
  unit.patterns.push_back({std::move(hostSchedule), COMPILERINFRA_SOURCE});
  gate.illegalOps.insert(intentdsl::cpu::Mx8Scale::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::Mx8StoreScale::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::Mx8StoreProduct::getOperationName().str());
  intentdsl::cpu::registerHostWorksharing<MatrixPackingTarget>(unit, gate,
                                                               "weft@realized");
  gate.illegalOps.insert(intentdsl::cpu::PanelOffset::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::PanelViewPointer::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::PanelInvoke::getOperationName().str());
  compilerinfra::PatternContribution panelAddresses;
  panelAddresses.name = "panel-addresses";
  panelAddresses.at = "weft@realized";
  panelAddresses.kind = compilerinfra::PatternKind::Conversion;
  panelAddresses.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                                const compilerinfra::TargetProfile &) {
    patterns.add<LowerPanelOffset, LowerPanelViewPointer, LowerPanelInvoke>(*types,
                                                          patterns.getContext());
  };
  unit.patterns.push_back({std::move(panelAddresses), COMPILERINFRA_SOURCE});
  intentdsl::cpu::registerHostPacking<MatrixPackingTarget>(unit, gate, "weft@realized");
  intentdsl::cpu::registerHostWorkspace<MatrixPackingTarget>(unit, gate,
                                                             "weft@realized");
  gate.illegalOps.insert(HostSpanOp::getOperationName().str());
  gate.illegalOps.insert(HostElemOp::getOperationName().str());
  compilerinfra::PatternContribution pattern;
  pattern.name = "host-transfers";
  pattern.at = "weft@realized";
  pattern.kind = compilerinfra::PatternKind::Conversion;
  pattern.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                        const compilerinfra::TargetProfile &) {
    patterns.add<LowerHostSpan, LowerHostElement, LowerHostAllocation>(
        *types, patterns.getContext());
  };
  pattern.dynamicOps = {
      {HostAllocOp::getOperationName().str(),
       [](Operation *operation, const compilerinfra::TargetProfile &) {
         return cast<HostAllocOp>(operation).getPlacement() == "tls";
       }}};
  pattern.dependentDialects = [](DialectRegistry &r) {
    r.insert<WeftHostDialect>();
  };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
