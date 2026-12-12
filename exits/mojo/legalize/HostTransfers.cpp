#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/cpu/ir/HostPackingPatterns.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "mlir/Transforms/DialectConversion.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace intentdsl::rowmojo;

namespace {

struct LowerPanelInvoke : OpConversionPattern<intentdsl::cpu::PanelInvoke> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelInvoke op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<MojoHostCallPanel>(
        op, args.getArguments(), op.getArityAttr(), op.getUsesBrgemmAttr());
    return success();
  }
};

struct LowerBrgemmLookup : OpConversionPattern<intentdsl::cpu::BrgemmLookup> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::BrgemmLookup op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    Type type = op.getInputType();
    int64_t encoded = type.isF32() ? 0 : type.isBF16() ? 1 : type.isF16() ? 2
                                        : type.isInteger(8) ? 3 : 4;
    rw.replaceOpWithNewOp<MojoHostBrgemmLookup>(
        op, args.getRows(), args.getColumnClass(), args.getColumns(),
        args.getDepth(), args.getCleanup(), rw.getI64IntegerAttr(encoded),
        rw.getI64IntegerAttr(encoded), rw.getI64IntegerAttr(encoded == 3 ? 5 : 0),
        op.getLhsStrideAttr(), op.getRhsStrideAttr(), op.getCleanupSlotsAttr());
    return success();
  }
};

struct LowerBrgemmSelect : OpConversionPattern<intentdsl::cpu::BrgemmSelect> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::BrgemmSelect op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<MojoHostBrgemmCtxSwitch>(
        op, op.getType(), args.getRows(), args.getColumns(),
        op.getEnterOnce() ? op.getEnterOnceAttr() : BoolAttr{});
    return success();
  }
};

struct MatrixPackingTarget {
  using Host = MojoHostFn;
  static void linearOffset(ConversionPatternRewriter &rw, affine::AffineApplyOp op,
                           ValueRange coords, ArrayRef<int64_t> strides) {
    intentdsl::cpu::HostBuilder index(rw, op.getLoc());
    Value sum = index.index(0);
    for (auto [coord, stride] : llvm::zip_equal(coords, strides))
      if (stride)
        sum = index.add(sum, index.mul(coord, index.index(stride)));
    rw.replaceOp(op, sum);
  }
  static void view(ConversionPatternRewriter &rw, memref::ReinterpretCastOp op, Value base,
                   Value offset, TypeAttr type) {
    if (!offset)
      return rw.replaceOp(op, base);
    rw.replaceOpWithNewOp<MojoHostPtrOffset>(op, rw.getIndexType(), base, offset, type, rw.getBoolAttr(false));
  }
  using End = MojoEnd;
  using If = MojoHostIf;
  using Address = MojoHostPtrOffset;
  using Load = MojoHostLoadScalar;
  using Store = MojoHostStoreElementOp;
  using Dialect = RowMojoDialect;

  static void addPackingPrimitives(RewritePatternSet &patterns, TypeConverter &types) {
    using intentdsl::cpu::detail::LowerPackingPrimitive;
    patterns.add<LowerPackingPrimitive<intentdsl::cpu::PackDot4Quad, MojoHostPackDot4QuadOp>,
                 LowerPackingPrimitive<intentdsl::cpu::Mx8DecodeElement, MojoHostDecodeMx8ElementOp>>(
        patterns.getContext());
  }

  static void replaceThreadInfo(ConversionPatternRewriter &rw,
                                intentdsl::cpu::HostThreadInfo op) {
    rw.replaceOpWithNewOp<MojoHostOmpThreadInfo>(op, rw.getIndexType(),
                                                rw.getIndexType());
  }
  static Region &createTeam(ConversionPatternRewriter &rw,
                            intentdsl::cpu::HostTeam op,
                            intentdsl::cpu::HostTeam::Adaptor args) {
    return rw.create<MojoHostOmpParallel>(op.getLoc(), args.getWorkers(),
                                          args.getCondition(),
                                          op.getReduceStatusAttr()).getBody();
  }
  static Region *createWorksharingLoop(
      ConversionPatternRewriter &rw, scf::ForallOp loop,
      intentdsl::cpu::HostWorksharingAttr attrs, Value workers, Value) {
    if (workers)
      return nullptr;
    return &rw.create<MojoHostOmpFor>(
                  loop.getLoc(), loop.getLowerBound(rw).front(), loop.getUpperBound(rw).front(),
                  loop.getStep(rw).front(), attrs.getNowait(), attrs.getSimd(),
                  attrs.getSchedule(), attrs.getChunk()).getBody();
  }
  using Workspace = MojoHostWorkspaceBufferOp;
  static void scratch(ConversionPatternRewriter &rw, Operation *op,
                      Value count, TypeAttr elem, IntegerAttr alignment, IntegerAttr extent) {
    rw.replaceOpWithNewOp<MojoHostStackBufferOp>(
        op, rw.getIndexType(), count, elem, alignment);
  }
  template <typename Op>
  static void threadLocal(ConversionPatternRewriter &rw, Op op, Value count,
                          ValueRange cleanup, TypeAttr elem, IntegerAttr slot, IntegerAttr extent) {
    rw.replaceOpWithNewOp<MojoHostAlloc>(
        op, rw.getIndexType(), count, cleanup, elem, slot, op.getPlacementAttr(),
        op.getElementBytesAttr(), op.getCleanupSlotsAttr());
  }
  static void replaceRelease(ConversionPatternRewriter &rw,
                             intentdsl::cpu::ReleaseBuffer op, Value ptr) {
    rw.replaceOpWithNewOp<MojoHostFree>(op, ptr, op.getWorkspaceSlotAttr());
  }

  static Region &createLoop(ConversionPatternRewriter &rw, scf::ForOp op,
                            scf::ForOp::Adaptor args) {
    auto loc = op.getLoc();
    auto lo = args.getLowerBound(), hi = args.getUpperBound(), step = args.getStep();
    if (op->hasAttr("cpu.vectorize"))
      return rw.create<MojoHostOmpFor>(loc, lo, hi, step, rw.getBoolAttr(false),
                                       rw.getBoolAttr(true), rw.getStringAttr("static"),
                                       IntegerAttr{}).getBody();
    return rw.create<MojoHostFor>(loc, lo, hi, step).getBody();
  }

};

} // namespace

void registerHostTransferPatterns(compilerinfra::Unit &unit,
                                  compilerinfra::DialectGate &gate) {
  using namespace intentdsl::cpu;
  for (StringRef op : {HostWorkerOk::getOperationName(),
                       HostPointerValid::getOperationName(),
                       HostContinueIf::getOperationName(),
                       BrgemmScratchAcquire::getOperationName(),
                       BrgemmScratchRelease::getOperationName(),
                       BrgemmContextBegin::getOperationName(),
                       BrgemmContextEnd::getOperationName()})
    gate.illegalOps.insert(op.str());
  compilerinfra::PatternContribution hostSchedule;
  hostSchedule.name = "host-schedule";
  hostSchedule.at = "mojo@realized";
  hostSchedule.kind = compilerinfra::PatternKind::Conversion;
  hostSchedule.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                              const compilerinfra::TargetProfile &) {
    using intentdsl::cpu::detail::LowerPackingPrimitive;
    patterns.add<LowerPackingPrimitive<HostWorkerOk, MojoHostThrOk>,
                 LowerPackingPrimitive<HostPointerValid, MojoHostPtrValid>,
                 LowerPackingPrimitive<HostContinueIf, MojoHostGuardContinue>,
                 LowerPackingPrimitive<BrgemmScratchAcquire, MojoHostThreadScratchAlloc>,
                 LowerPackingPrimitive<BrgemmScratchRelease, MojoHostThreadScratchFree>,
                 LowerPackingPrimitive<BrgemmContextBegin, MojoHostBrgemmCtxDecl>,
                 LowerPackingPrimitive<BrgemmContextEnd, MojoHostBrgemmCtxRelease>>(
        patterns.getContext());
  };
  unit.patterns.push_back({std::move(hostSchedule), COMPILERINFRA_SOURCE});
  gate.illegalOps.insert(PanelInvoke::getOperationName().str());
  gate.illegalOps.insert(BrgemmPlanDecl::getOperationName().str());
  gate.illegalOps.insert(BrgemmLookup::getOperationName().str());
  gate.illegalOps.insert(BrgemmMarkRows::getOperationName().str());
  gate.illegalOps.insert(BrgemmSelect::getOperationName().str());
  compilerinfra::PatternContribution calls;
  calls.name = "panel-calls";
  calls.at = "mojo@realized";
  calls.kind = compilerinfra::PatternKind::Conversion;
  calls.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                      const compilerinfra::TargetProfile &) {
    patterns.add<LowerPanelInvoke, LowerBrgemmLookup,
                 intentdsl::cpu::detail::LowerPackingPrimitive<BrgemmPlanDecl, MojoHostBrgemmPlanDecl>,
                 LowerBrgemmSelect,
                 intentdsl::cpu::detail::LowerPackingPrimitive<BrgemmMarkRows,
                                                               MojoHostBrgemmMarkRows>>(
        patterns.getContext());
  };
  unit.patterns.push_back({std::move(calls), COMPILERINFRA_SOURCE});
  gate.illegalOps.insert(intentdsl::cpu::Mx8DecodeElement::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::PackDot4Quad::getOperationName().str());
  intentdsl::cpu::registerHostWorksharing<MatrixPackingTarget>(unit, gate,
                                                               "mojo@realized");
  intentdsl::cpu::registerHostPacking<MatrixPackingTarget>(unit, gate, "mojo@realized");
  intentdsl::cpu::registerHostWorkspace<MatrixPackingTarget>(unit, gate,
                                                             "mojo@realized");
}
} // namespace CI_UNIT_NAMESPACE
