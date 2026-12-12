#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/cpu/ir/HostPackingPatterns.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/StringSwitch.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace intentdsl::rowmojo;

namespace {
struct LowerPanelBind : OpConversionPattern<intentdsl::cpu::BindPanel> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::BindPanel op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    using intentdsl::cpu::HostBuilder;
    using Mode = intentdsl::cpu::PanelAddressMode;
    Location loc = op.getLoc();
    HostBuilder index(rw, loc);
    Value base = args.getBase();
    auto coordinates = args.getCoordinates();
    auto strides = op.getStrides();
    Type u8 = rw.getIntegerType(8, false);
    auto offset = [&](Type element, Value displacement) {
      rw.replaceOpWithNewOp<MojoHostPtrOffset>(
          op, op.getType(), base, displacement, element, false);
    };
    auto linear = [&] {
      Value result = args.getZero();
      for (auto [coordinate, stride] : llvm::zip_equal(coordinates, strides)) {
        if (stride) {
          if (auto scale = coordinate.getDefiningOp<arith::MulIOp>();
              scale && scale->hasAttr("cpu.panel_origin_scale") &&
              scale->hasOneUse()) {
            coordinate = index.mul(scale.getLhs(), scale.getRhs());
            rw.eraseOp(scale);
          }
          result = index.add(result, index.mul(coordinate, index.index(stride)));
        }
      }
      return result;
    };
    switch (static_cast<Mode>(op.getLayout())) {
    case Mode::SourceBytes:
      offset(u8, index.mul(linear(), index.index(op.getElementBytes())));
      return success();
    case Mode::FloatElements:
      offset(rw.getF32Type(), linear());
      return success();
    case Mode::WordElements:
      offset(rw.getIntegerType(16, false), linear());
      return success();
    case Mode::WholeRows:
    case Mode::ColumnPanels: {
      bool rows = static_cast<Mode>(op.getLayout()) == Mode::WholeRows;
      Value panel = coordinates.back();
      arith::DivSIOp tileIndex;
      if (!rows)
        tileIndex = panel.getDefiningOp<arith::DivSIOp>();
      if (tileIndex && args.getPanelWidth())
        panel = index.div(tileIndex.getLhs(), args.getPanelWidth());
      if (coordinates.size() == 2)
        panel = index.add(index.mul(coordinates.front(), args.getGroupExtent()),
                          panel);
      offset(rows ? Type(rw.getF32Type()) : u8,
             index.mul(panel, index.index(op.getAddressScale())));
      if (tileIndex && args.getPanelWidth() && tileIndex->hasOneUse()) {
        Operation *tileWidth = tileIndex.getRhs().getDefiningOp();
        bool dropWidth = tileWidth && tileWidth->hasOneUse();
        rw.eraseOp(tileIndex);
        if (dropWidth)
          rw.eraseOp(tileWidth);
      }
      return success();
    }
    case Mode::Members:
      offset(u8, index.mul(coordinates.front(), index.index(op.getAddressScale())));
      return success();
    case Mode::PrivateOutput:
      rw.replaceOpWithNewOp<MojoHostAlloc>(
          op, op.getType(), index.index(op.getPrivateBytes()), ValueRange{},
          TypeAttr::get(u8), rw.getI64IntegerAttr(3), rw.getStringAttr("stack"),
          rw.getI64IntegerAttr(1), DenseI64ArrayAttr{});
      return success();
    case Mode::StreamLeft:
      rw.replaceOp(op, base);
      return success();
    case Mode::StreamRight:
      offset(rw.getF32Type(), index.mul(coordinates.front(), index.index(strides.front())));
      return success();
    }
    return rw.notifyMatchFailure(op, "unknown panel storage layout");
  }
};

struct LowerPanelInvoke : OpConversionPattern<intentdsl::cpu::PanelInvoke> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelInvoke op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<MojoHostCallPanel>(
        op, args.getArguments(), op.getArityAttr(), op.getUsesBrgemmAttr(),
        op.getHasExternalAccumulatorAttr());
    return success();
  }
};

struct LowerBrgemmPlanDecl : OpConversionPattern<intentdsl::cpu::BrgemmPlanDecl> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::BrgemmPlanDecl op, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<MojoHostBrgemmPlanDecl>(op, op.getSplitReductionAttr());
    return success();
  }
};

struct LowerBrgemmLookup : OpConversionPattern<intentdsl::cpu::BrgemmLookup> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::BrgemmLookup op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    using intentdsl::cpu::BrgemmSegment;
    auto segment = static_cast<BrgemmSegment>(op.getSegment());
    StringRef name = segment == BrgemmSegment::First ? "brg_kc0" :
                     segment == BrgemmSegment::Middle ? "brg_kc1" : "brg_plan";
    Type type = op.getInputType();
    int64_t encoded = type.isF32() ? 0 : type.isBF16() ? 1 : type.isF16() ? 2
                                        : type.isInteger(8) ? 3 : 4;
    rw.replaceOpWithNewOp<MojoHostBrgemmLookup>(
        op, args.getRows(), args.getColumnClass(), args.getColumns(),
        args.getDepth(), args.getCleanup(), rw.getI64IntegerAttr(encoded),
        rw.getI64IntegerAttr(encoded), rw.getI64IntegerAttr(encoded == 3 ? 5 : 0),
        op.getLhsStrideAttr(), op.getRhsStrideAttr(), op.getCleanupSlotsAttr(),
        rw.getStringAttr(name), rw.getI64IntegerAttr(op.getAccumulate()));
    return success();
  }
};

struct LowerBrgemmSelect : OpConversionPattern<intentdsl::cpu::BrgemmSelect> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::BrgemmSelect op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    bool split = bool(args.getReductionOffset());
    rw.replaceOpWithNewOp<MojoHostBrgemmCtxSwitch>(
        op, op.getType(), args.getRows(), args.getColumns(), args.getReductionOffset(),
        rw.getStringAttr(split ? "brg_kc0" : "brg_plan"),
        split ? rw.getStringAttr("brg_kc1") : StringAttr{},
        op.getEnterOnce() ? op.getEnterOnceAttr() : BoolAttr{});
    return success();
  }
};

struct LowerPanelWorkspaceAcquire
    : OpConversionPattern<intentdsl::cpu::PanelWorkspaceAcquire> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelWorkspaceAcquire op,
                                OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<MojoHostAlloc>(
        op, op.getType(), args.getCount(), args.getCleanup(), op.getElementAttr(),
        op.getSlotAttr(), op.getPlacementAttr(), op.getElementBytesAttr(),
        op.getCleanupSlotsAttr());
    return success();
  }
};

struct LowerPanelWorkspaceRelease
    : OpConversionPattern<intentdsl::cpu::PanelWorkspaceRelease> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PanelWorkspaceRelease op,
                                OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<MojoHostFree>(op, args.getPointer(), op.getSlotAttr());
    return success();
  }
};

struct LowerDot4Quad : OpConversionPattern<intentdsl::cpu::PackDot4Quad> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(intentdsl::cpu::PackDot4Quad op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<MojoHostPackDot4QuadOp>(
        op, args.getDestination(), args.getSource(), args.getCorrection(),
        args.getColumn(), op.getStridesAttr());
    return success();
  }
};

struct MatrixPackingTarget {
  using End = MojoEnd;
  using If = MojoHostIf;
  using Address = MojoHostPtrOffset;
  using Load = MojoHostLoadScalar;
  using Span = MojoHostSpanOp;
  using Dialect = RowMojoDialect;

  static void addPackingPrimitives(RewritePatternSet &patterns, TypeConverter &types) {
    using intentdsl::cpu::detail::LowerPackingPrimitive;
    patterns.add<LowerDot4Quad,
                 LowerPackingPrimitive<intentdsl::cpu::Mx8DecodeElement, MojoHostDecodeMx8ElementOp>>(
        types, patterns.getContext());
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
  static void replaceAllocation(ConversionPatternRewriter &rw,
                                intentdsl::cpu::AllocBuffer op, Value count,
                                ValueRange cleanup) {
    rw.replaceOpWithNewOp<MojoHostAlloc>(
        op, op.getBuffer().getType(), count, cleanup, op.getStorageTypeAttr(),
        op.getWorkspaceSlotAttr(), op.getPlacementAttr(), op.getElementBytesAttr(),
        op.getCleanupSlotsAttr());
  }
  static void replaceMapStore(ConversionPatternRewriter &rw,
                               intentdsl::cpu::PanelMapStore op,
                               intentdsl::cpu::PanelMapStore::Adaptor args) {
    rw.replaceOpWithNewOp<MojoHostPanelYield>(
        op, args.getDestination(), args.getOffset(), args.getValue(),
        op.getElementTypeAttr(), op.getWidenBf16Attr());
  }
  static void replaceScratch(ConversionPatternRewriter &rw,
                             intentdsl::cpu::PanelScratch op, Value count) {
    rw.replaceOpWithNewOp<MojoHostStackBufferOp>(
        op, op.getType(), count, TypeAttr::get(rw.getF32Type()),
        rw.getI64IntegerAttr(64));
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

  static void replaceElement(ConversionPatternRewriter &rw,
                             intentdsl::cpu::PanelElement op,
                             intentdsl::cpu::PanelElement::Adaptor args) {
    rw.replaceOpWithNewOp<MojoHostElemOp>(
        op, args.getOperands(), op.getOpAttr(), op.getElemBytesAttr(),
        op.getDstTypeAttr(), op.getSrcTypeAttr(), DenseI64ArrayAttr{});
  }
};

struct LowerHostSpan : OpConversionPattern<MojoHostSpanOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(MojoHostSpanOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rw) const override {
    StringRef instruction = llvm::StringSwitch<StringRef>(op.getOp())
        .Case("memcpy", MojoHostCopySpanOp::getOperationName())
        .Case("zero", MojoHostZeroSpanOp::getOperationName())
        .Case("widen_bf16", MojoHostWidenBf16SpanOp::getOperationName())
        .Case("widen_f16", MojoHostWidenF16SpanOp::getOperationName())
        .Case("widen_transpose_bf16", MojoHostWidenTransposeBf16SpanOp::getOperationName())
        .Case("widen_transpose_f16", MojoHostWidenTransposeF16SpanOp::getOperationName())
        .Case("pack_transpose_u16", MojoHostPackTransposeU16SpanOp::getOperationName())
        .Case("decode_quant_block_lhs", MojoHostDecodeLhsSpanOp::getOperationName())
        .Case("decode_quant_block_rhs", MojoHostDecodeRhsSpanOp::getOperationName())
        .Default({});
    if (instruction.empty())
      return rw.notifyMatchFailure(op, "unknown host span operation");
    OperationState state(op.getLoc(), instruction);
    state.addOperands(operands.getArgs());
    if (instruction == MojoHostDecodeLhsSpanOp::getOperationName() ||
        instruction == MojoHostDecodeRhsSpanOp::getOperationName()) {
      if (!op.getParamsAttr() || !op.getFormatAttr())
        return rw.notifyMatchFailure(op, "quantized span requires format and panel parameters");
      state.addAttribute("params", op.getParamsAttr());
      state.addAttribute("format", op.getFormatAttr());
    } else if (instruction == MojoHostCopySpanOp::getOperationName() ||
               instruction == MojoHostZeroSpanOp::getOperationName()) {
      state.addAttribute("elem_bytes", op.getElemBytesAttr());
    }
    rw.create(state);
    rw.eraseOp(op);
    return success();
  }
};
struct LowerHostElement : OpConversionPattern<MojoHostElemOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(MojoHostElemOp op, OpAdaptor operands,
                                ConversionPatternRewriter &rw) const override {
    StringRef kind = op.getOp();
    if (kind == "assign" && operands.getArgs().size() == 3)
      kind = "store";
    StringRef instruction = llvm::StringSwitch<StringRef>(kind)
        .Case("assign", MojoHostCopyElementOp::getOperationName())
        .Case("store", MojoHostStoreElementOp::getOperationName())
        .Case("expand_bf", MojoHostExpandBf16ElementOp::getOperationName())
        .Case("expand_f16", MojoHostExpandF16ElementOp::getOperationName())
        .Case("memcpy", MojoHostCopyBytesOp::getOperationName())
        .Case("decode_mx8", MojoHostDecodeMx8ElementOp::getOperationName())
        .Case("dot4_quad", MojoHostPackDot4QuadOp::getOperationName())
        .Default({});
    if (instruction.empty())
      return rw.notifyMatchFailure(op, "unknown host element operation");

    OperationState state(op.getLoc(), instruction);
    state.addOperands(operands.getArgs());
    for (StringRef name : {"dst_type", "src_type", "strides"})
      if (auto attr = op->getAttr(name))
        state.addAttribute(name, attr);
    if (kind == "memcpy")
      state.addAttribute("elem_bytes", op.getElemBytesAttr());
    rw.create(state);
    rw.eraseOp(op);
    return success();
  }
};
struct LowerHostAllocation : OpConversionPattern<MojoHostAlloc> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(MojoHostAlloc op, OpAdaptor operands,
                                ConversionPatternRewriter &rw) const override {
    auto place = op.getPlacement();
    auto loc = op.getLoc();
    auto type = op.getBuf().getType();
    auto elem = op.getElemTypeAttr();
    if (place == "stack") {
      rw.replaceOpWithNewOp<MojoHostStackBufferOp>(
          op, type, operands.getCount(), elem, rw.getI64IntegerAttr(64));
      return success();
    }
    if (place != "heap")
      return rw.notifyMatchFailure(op, "unknown host allocation placement");
    auto cleanup = operands.getCleanupPtrs();
    auto slots = op.getCleanupSlotsAttr();
    if (!slots)
      slots = rw.getDenseI64ArrayAttr({});
    rw.replaceOpWithNewOp<MojoHostWorkspaceBufferOp>(
        op, type, operands.getCount(), cleanup, elem, op.getWsSlotAttr(), slots);
    return success();
  }
};
} // namespace

void registerHostTransferPatterns(compilerinfra::Unit &unit,
                                  compilerinfra::DialectGate &gate) {
  using namespace intentdsl::cpu;
  for (StringRef op : {HostWorkerOk::getOperationName(),
                       HostPointerValid::getOperationName(),
                       HostContinueIf::getOperationName(),
                       HostTileCoordinates::getOperationName(),
                       HostGroupedBounds::getOperationName(),
                       HostRouteCoordinates::getOperationName(),
                       BrgemmScratchAcquire::getOperationName(),
                       BrgemmScratchRelease::getOperationName(),
                       BrgemmContextBegin::getOperationName(),
                       BrgemmContextEnd::getOperationName(),
                       BrgemmAccumulate::getOperationName(),
                       PanelWorkspaceAcquire::getOperationName(),
                       PanelWorkspaceRelease::getOperationName()})
    gate.illegalOps.insert(op.str());
  compilerinfra::PatternContribution hostSchedule;
  hostSchedule.name = "host-schedule";
  hostSchedule.at = "mojo@realized";
  hostSchedule.kind = compilerinfra::PatternKind::Conversion;
  hostSchedule.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                              const compilerinfra::TargetProfile &) {
    using intentdsl::cpu::detail::LowerPackingPrimitive;
    patterns.add<LowerPanelWorkspaceAcquire, LowerPanelWorkspaceRelease,
                 LowerPackingPrimitive<HostWorkerOk, MojoHostThrOk>,
                 LowerPackingPrimitive<HostPointerValid, MojoHostPtrValid>,
                 LowerPackingPrimitive<HostContinueIf, MojoHostGuardContinue>,
                 LowerPackingPrimitive<HostTileCoordinates, MojoHostTileCoords>,
                 LowerPackingPrimitive<HostGroupedBounds, MojoHostGroupedBounds>,
                 LowerPackingPrimitive<HostRouteCoordinates, MojoHostRouteCoords>,
                 LowerPackingPrimitive<BrgemmScratchAcquire, MojoHostThreadScratchAlloc>,
                 LowerPackingPrimitive<BrgemmScratchRelease, MojoHostThreadScratchFree>,
                 LowerPackingPrimitive<BrgemmContextBegin, MojoHostBrgemmCtxDecl>,
                 LowerPackingPrimitive<BrgemmContextEnd, MojoHostBrgemmCtxRelease>,
                 LowerPackingPrimitive<BrgemmAccumulate, MojoHostBrgemmAccCall>>(
        *types, patterns.getContext());
  };
  unit.patterns.push_back({std::move(hostSchedule), COMPILERINFRA_SOURCE});
  gate.illegalOps.insert(PanelInvoke::getOperationName().str());
  gate.illegalOps.insert(BindPanel::getOperationName().str());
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
    patterns.add<LowerPanelBind, LowerPanelInvoke, LowerBrgemmPlanDecl, LowerBrgemmLookup,
                 LowerBrgemmSelect,
                 intentdsl::cpu::detail::LowerPackingPrimitive<BrgemmMarkRows,
                                                               MojoHostBrgemmMarkRows>>(
        *types, patterns.getContext());
  };
  unit.patterns.push_back({std::move(calls), COMPILERINFRA_SOURCE});
  gate.illegalOps.insert(intentdsl::cpu::Mx8DecodeElement::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::PackDot4Quad::getOperationName().str());
  intentdsl::cpu::registerHostWorksharing<MatrixPackingTarget>(unit, gate,
                                                               "mojo@realized");
  intentdsl::cpu::registerHostPacking<MatrixPackingTarget>(unit, gate, "mojo@realized");
  intentdsl::cpu::registerHostWorkspace<MatrixPackingTarget>(unit, gate,
                                                             "mojo@realized");
  gate.illegalOps.insert(MojoHostSpanOp::getOperationName().str());
  gate.illegalOps.insert(MojoHostElemOp::getOperationName().str());
  compilerinfra::PatternContribution pattern;
  pattern.name = "host-transfers";
  pattern.at = "mojo@realized";
  pattern.kind = compilerinfra::PatternKind::Conversion;
  pattern.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                        const compilerinfra::TargetProfile &) {
    patterns.add<LowerHostSpan, LowerHostElement, LowerHostAllocation>(
        *types, patterns.getContext());
  };
  pattern.dynamicOps = {
      {MojoHostAlloc::getOperationName().str(),
       [](Operation *operation, const compilerinfra::TargetProfile &) {
         return cast<MojoHostAlloc>(operation).getPlacement() == "tls";
       }}};
  pattern.dependentDialects = [](DialectRegistry &r) {
    r.insert<RowMojoDialect>();
  };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
