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
  using Host = HostFnOp;
  static void linearOffset(ConversionPatternRewriter &rw, affine::AffineApplyOp op,
                           ValueRange coords, ArrayRef<int64_t> strides) {
    rw.replaceOpWithNewOp<AddressOp>(op, rw.getIndexType(), coords, rw.getDenseI64ArrayAttr(strides),
                                    rw.getI32IntegerAttr(64));
  }
  static void view(ConversionPatternRewriter &rw, memref::ReinterpretCastOp op, Value base,
                   Value offset, TypeAttr type) {
    SmallVector<Value> inputs{base};
    if (offset) {
      if (!offset.getDefiningOp<AddressOp>())
        offset = rw.create<AddressOp>(op.getLoc(), rw.getIndexType(), ValueRange{offset},
                                      rw.getDenseI64ArrayAttr({1}), rw.getI32IntegerAttr(64));
      inputs.push_back(offset);
    }
    rw.replaceOpWithNewOp<HostViewPtrOp>(op, rw.getIndexType(), inputs, type,
        rw.getBoolAttr(op->hasAttr("cpu.readonly")));
  }
  using End = EndOp;
  using If = HostIfOp;
  using Address = HostPtrOffsetOp;
  using Load = HostLoadScalarOp;
  using Store = HostStoreElementOp;
  using Dialect = WeftHostDialect;

  static void addPackingPrimitives(RewritePatternSet &patterns, TypeConverter &types) {
    using intentdsl::cpu::detail::LowerPackingPrimitive;
    patterns.add<LowerPackingPrimitive<intentdsl::cpu::Mx8Scale, HostMx8ScaleOp>,
                 LowerPackingPrimitive<intentdsl::cpu::Mx8StoreScale, HostMx8ScaleElementOp>,
                 LowerPackingPrimitive<intentdsl::cpu::Mx8StoreProduct, HostMx8MulElementOp>>(
        patterns.getContext());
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
      ConversionPatternRewriter &rw, scf::ForallOp loop,
      intentdsl::cpu::HostWorksharingAttr attrs, Value workers, Value condition) {
    SmallVector<Value, 2> controls;
    if (workers)
      controls.append({workers, condition});
    auto combined = rw.getBoolAttr(bool(workers));
    auto nowait = attrs.getNowait().getValue() ? attrs.getNowait() : BoolAttr{};
    return &rw.create<HostOmpForOp>(
                  loop.getLoc(), loop.getLowerBound(rw).front(), loop.getUpperBound(rw).front(),
                  loop.getStep(rw).front(), controls, combined, attrs.getSimd(),
                  attrs.getX86Simd(), attrs.getSchedule(), attrs.getChunk(),
                  combined, combined, rw.getBoolAttr(false), nowait,
                  DenseI64ArrayAttr{})
        .getBody();
  }
  static void replaceAllocation(ConversionPatternRewriter &rw,
                                intentdsl::cpu::AllocBuffer op, Value count,
                                ValueRange cleanup) {
    rw.replaceOpWithNewOp<HostAllocOp>(
        op, rw.getIndexType(), count, cleanup, op.getStorageTypeAttr(),
        op.getWorkspaceSlotAttr(), op.getPlacementAttr(), op.getElementBytesAttr(),
        op.getElementsAttr(), op.getCleanupSlotsAttr());
  }
  static void scratch(ConversionPatternRewriter &rw, memref::AllocaOp op,
                      Value count, IntegerAttr extent) {
    rw.replaceOpWithNewOp<HostStackBufferOp>(
        op, rw.getIndexType(), count, TypeAttr::get(op.getType().getElementType()),
        op.getAlignmentAttr(), extent);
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

};

struct LowerPanelInvoke : OpConversionPattern<intentdsl::cpu::PanelInvoke> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelInvoke op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<HostCallTaskOp>(op, args.getArguments(), op.getStridesAttr());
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
        op, rw.getIndexType(), args.getCount(), args.getCleanup(), op.getElementAttr(),
        op.getSlotAttr(), op.getPlacementAttr(), op.getElementBytesAttr(),
        op.getStaticCountAttr(), op.getCleanupSlotsAttr());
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
  gate.illegalOps.insert(PanelWorkspaceAcquire::getOperationName().str());
  compilerinfra::PatternContribution hostSchedule;
  hostSchedule.name = "host-schedule";
  hostSchedule.at = "weft@realized";
  hostSchedule.kind = compilerinfra::PatternKind::Conversion;
  hostSchedule.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                              const compilerinfra::TargetProfile &) {
    using intentdsl::cpu::detail::LowerPackingPrimitive;
    patterns.add<LowerPanelWorkspaceAcquire,
                 LowerPackingPrimitive<HostContinueIf, HostGuardContinueOp>,
                 LowerPackingPrimitive<HostErrorPending, HostStatusNonzeroOp>,
                 LowerPackingPrimitive<HostThreadId, HostOmpTidOp>>(
        patterns.getContext());
  };
  unit.patterns.push_back({std::move(hostSchedule), COMPILERINFRA_SOURCE});
  gate.illegalOps.insert(intentdsl::cpu::Mx8Scale::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::Mx8StoreScale::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::Mx8StoreProduct::getOperationName().str());
  intentdsl::cpu::registerHostWorksharing<MatrixPackingTarget>(unit, gate,
                                                               "weft@realized");
  gate.illegalOps.insert(intentdsl::cpu::PanelInvoke::getOperationName().str());
  compilerinfra::PatternContribution panelAddresses;
  panelAddresses.name = "panel-addresses";
  panelAddresses.at = "weft@realized";
  panelAddresses.kind = compilerinfra::PatternKind::Conversion;
  panelAddresses.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                                const compilerinfra::TargetProfile &) {
    patterns.add<LowerPanelInvoke>(patterns.getContext());
  };
  unit.patterns.push_back({std::move(panelAddresses), COMPILERINFRA_SOURCE});
  intentdsl::cpu::registerHostPacking<MatrixPackingTarget>(unit, gate, "weft@realized");
  intentdsl::cpu::registerHostWorkspace<MatrixPackingTarget>(unit, gate,
                                                             "weft@realized");
  compilerinfra::PatternContribution pattern;
  pattern.name = "host-transfers";
  pattern.at = "weft@realized";
  pattern.kind = compilerinfra::PatternKind::Conversion;
  pattern.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                        const compilerinfra::TargetProfile &) {
    patterns.add<LowerHostAllocation>(
        patterns.getContext());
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
