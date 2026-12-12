#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/cpu/ir/HostPackingPatterns.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace intentdsl::wefthost;

namespace {
struct MatrixPackingTarget {
  using Host = HostFnOp;
  static void linearOffset(RewriterBase &rw, affine::AffineApplyOp op,
                           ValueRange coords, ArrayRef<int64_t> strides) {
    rw.replaceOpWithNewOp<AddressOp>(
        op, rw.getIndexType(), coords, rw.getDenseI64ArrayAttr(strides), rw.getI32IntegerAttr(64));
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
  using Workspace = HostWorkspaceBufferOp;
  static void scratch(ConversionPatternRewriter &rw, Operation *op,
                      Value count, TypeAttr elem, IntegerAttr alignment, IntegerAttr extent) {
    rw.replaceOpWithNewOp<HostStackBufferOp>(
        op, rw.getIndexType(), count, elem, alignment, extent);
  }
  template <typename Op>
  static void threadLocal(ConversionPatternRewriter &rw, Op op, Value count,
                          ValueRange cleanup, TypeAttr elem, IntegerAttr slot, IntegerAttr extent) {
    rw.replaceOpWithNewOp<HostAllocOp>(
        op, rw.getIndexType(), count, cleanup, elem, slot, op.getPlacementAttr(),
        op.getElementBytesAttr(), extent, op.getCleanupSlotsAttr());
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

} // namespace

// Run range analysis while the complete SCF schedule is still available.
LogicalResult lowerHostOrigins(func::FuncOp fn) {
  if (!fn->hasAttr("cpu.narrow_address"))
    return success();
  auto executable = cast<intentdsl::cpu::MatrixExecutable>(fn.front().front());
  IRRewriter rw(fn.getContext());
  using Origin = intentdsl::cpu::detail::HostOrigin<MatrixPackingTarget>;
  auto walk = executable.getHost().walk([&](affine::AffineApplyOp op) {
    rw.setInsertionPoint(op);
    if (failed(Origin::lower(rw, op, op.getMapOperands()))) {
      op.emitOpError("expected a linear host panel origin");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return failure();
  intentdsl::cpu::narrowMaterializedAddresses(fn->getParentOfType<ModuleOp>(), false);
  return success();
}

void registerHostTransferPatterns(compilerinfra::Unit &unit,
                                  compilerinfra::DialectGate &gate) {
  using namespace intentdsl::cpu;
  gate.illegalOps.insert(HostThreadId::getOperationName().str());
  gate.illegalOps.insert(HostErrorPending::getOperationName().str());
  gate.illegalOps.insert(HostContinueIf::getOperationName().str());
  compilerinfra::PatternContribution hostSchedule;
  hostSchedule.name = "host-schedule";
  hostSchedule.at = "weft@realized";
  hostSchedule.kind = compilerinfra::PatternKind::Conversion;
  hostSchedule.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                              const compilerinfra::TargetProfile &) {
    using intentdsl::cpu::detail::LowerPackingPrimitive;
    patterns.add<LowerPackingPrimitive<HostContinueIf, HostGuardContinueOp>,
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
}
} // namespace CI_UNIT_NAMESPACE
