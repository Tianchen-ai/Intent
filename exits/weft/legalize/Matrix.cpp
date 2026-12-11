#include "../ir/Worksharing.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/HostBuilder.h"
#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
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
using intentdsl::wefthost::HostDefI64Op;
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

using intentdsl::cpu::OriginTerm;
using intentdsl::cpu::PanelCoord;

enum class BaseKind {
  ArgSlot,
  Left,
  Rhs,
  Members,
  RoutedOut,
};

struct SlotSpec {
  WeftTypeSpec t;
  BaseKind baseKind = BaseKind::ArgSlot;
  unsigned argSlot = 0;
  int64_t byteOffset = 0;
  SmallVector<OriginTerm> addrTerms;
  SmallVector<int64_t> panelStrides;
  bool writes = false;
  bool isRoutedTempOut = false;
  int64_t routedTempBytes = 0;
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

SmallVector<Value> bindRegisterTile(OpBuilder &b, intentdsl::cpu::RegisterTile tile,
                                    Value lhs, Value rhs) {
  auto &body = tile.getBody().front();
  IRMapping mapping;
  mapping.map(body.getArgument(0), lhs);
  mapping.map(body.getArgument(1), rhs);
  auto bindType = [&](Value value) {
    if (auto vec = dyn_cast<VectorType>(value.getType()))
      value.setType(WeftType::getValue(b.getContext(), vec.getElementType(),
                                       vec.getShape(), {2}));
  };
  for (auto &op : body.without_terminator()) {
    auto *copy = b.clone(op, mapping);
    copy->walk([&](Operation *nested) {
      for (Value result : nested->getResults())
        bindType(result);
      for (Region &region : nested->getRegions())
        for (Block &block : region)
          for (BlockArgument arg : block.getArguments())
            bindType(arg);
      if (isa<arith::ConstantOp>(nested))
        nested->setAttr("cpu.register_tile", b.getUnitAttr());
    });
  }
  SmallVector<Value> results;
  for (Value v : body.getTerminator()->getOperands())
    results.push_back(mapping.lookup(v));
  return results;
}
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
  gate.illegalOps.insert(intentdsl::cpu::PanelRead::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::PanelSplat::getOperationName().str());
  gate.illegalOps.insert(intentdsl::cpu::PanelScale::getOperationName().str());
  PatternContribution pattern;
  pattern.name = "register-tile";
  pattern.at = "weft@realized";
  pattern.kind = PatternKind::Conversion;
  pattern.populate = [](RewritePatternSet &patterns, TypeConverter *types,
                        const TargetProfile &) {
    patterns.add<LowerPanelRead, LowerPanelSplat, LowerPanelScale,
                 LowerPanelConstant>(*types, patterns.getContext());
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

llvm::Error describeWeftMatrixPackage(func::FuncOp fn, MatrixProgramOp prog,
                                      llvm::raw_pwrite_stream &out) {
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
  out << llvm::json::Value(std::move(pkg));
  return llvm::Error::success();
}

LogicalResult lowerWeftMatrix(func::FuncOp fn, const RecordFields &record) {
  MLIRContext *ctx = fn.getContext();
  auto *task = intentdsl::cpu::findMatrixTask(fn);
  if (!task)
    return failure();
  auto &domain = task->getRegion(0).front().front();
  // Rehydrate the CPU schedule when resuming a checkpoint from before it
  // was materialized at cpu@vectorized.
  intentdsl::cpu::materializeRegisterTile(fn);
  auto &dot = intentdsl::cpu::calculation(domain);
  StringRef kind = dot.getName().stripDialect();
  auto extents = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  auto implAttr = domain.getAttrOfType<StringAttr>("cpu.implementation");
  if (!implAttr)
    return domain.emitError("missing cpu.implementation at weft@realized");
  StringRef implId = implAttr.getValue();
  StringRef shortImpl = implId.rsplit("::").second;
  if (shortImpl.empty())
    shortImpl = implId;

  auto packingAttr = domain.getAttrOfType<StringAttr>("cpu.packing");
  StringRef packing = packingAttr ? packingAttr.getValue() : StringRef();
  bool routed = domain.hasAttr("cpu.route_storage");
  using intentdsl::cpu::MatrixEngine;
  auto engine = intentdsl::cpu::matrixEngine(domain);
  bool usesBrgemm = engine == MatrixEngine::Brgemm;
  bool matrixBF16 = engine == MatrixEngine::MatrixBFloat;
  Type brgemmType = intentdsl::cpu::brgemmElementType(domain);
  if (usesBrgemm && !brgemmType)
    return domain.emitError("BRGeMM requires a bound element type");
  bool padRoutedRows = routed && matrixBF16;
  bool allowSubnormalFtz = intentdsl::kir::permitsBf16Dot(&dot);

  int64_t M = extents[0], N = extents[1], K = extents[2], G = extents[3];
  int64_t mr = tile[0], nr = tile[1];
  auto geometry = intentdsl::cpu::readPackedPanelGeometry(domain);
  bool emptyRed = (K == 0);

  auto abiJson =
      llvm::cantFail(llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi")));
  auto slotOf = [](Value v) { return cast<BlockArgument>(v).getArgNumber(); };
  auto argDtype = [&](unsigned s) {
    return (*abiJson.getAsArray())[s].getAsObject()->getString("dtype")->str();
  };
  auto argStrides = [&](unsigned s) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(s, "cpu.strides");
  };
  auto argShape = [&](unsigned s) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(s, "cpu.shape");
  };

  intentdsl::cpu::MatrixBuffers buffers(fn);

  Value dstArg = domain.getOperand(0);
  int dstRank = cast<MemRefType>(dstArg.getType()).getRank();
  auto [offsetsSlot, offsetsStride, routesSlot, routesStride, multiplicity] =
      intentdsl::cpu::matrixRouting(domain);
  bool grouped = offsetsSlot >= 0;

  auto shape = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.panel_extents");
  int64_t rowsDim = shape[0], cols = shape[1] < 0 ? -2 : shape[1];
  bool isPack32 = packing == "vnni-pack32-panels";

  Type f32Ty = Float32Type::get(ctx);

  SmallVector<SlotSpec, 8> slots;
  auto addArgSlot = [&](Value v, Type overrideElem, SmallVector<int64_t> dims,
                        SmallVector<int64_t> axes,
                        ArrayRef<PanelCoord> coordTags, ArrayRef<int> panelAxes,
                        bool isWrite = false) {
    unsigned s = slotOf(v);
    auto st = argStrides(s);
    SmallVector<OriginTerm> terms;
    for (auto [ax, tag] : llvm::enumerate(coordTags))
      if (tag != PanelCoord::Zero)
        terms.push_back({tag, st[ax]});
    SmallVector<int64_t> pSt;
    for (int ax : panelAxes)
      pSt.push_back(st[ax]);
    Type elem = overrideElem ? overrideElem : parseWeftScalar(ctx, argDtype(s));
    slots.push_back({{elem, std::move(dims), std::move(axes)},
                     BaseKind::ArgSlot,
                     s,
                     0,
                     std::move(terms),
                     std::move(pSt),
                     isWrite,
                     false,
                     0});
  };

  if (!emptyRed) {
    if (kind == "contract") {
      int ab = dot.getAttrOfType<IntegerAttr>("lhs_batch").getInt();
      int bb = dot.getAttrOfType<IntegerAttr>("rhs_batch").getInt();
      for (unsigned i = 0; i < 2; ++i) {
        auto layout = intentdsl::cpu::readContractLayout(domain, i);
        if (failed(layout))
          return failure();
        addArgSlot(dot.getOperand(i), {},
                   i ? SmallVector<int64_t>{K, cols}
                     : SmallVector<int64_t>{rowsDim, K},
                   i ? SmallVector<int64_t>{3, 2} : SmallVector<int64_t>{1, 3},
                   layout->origin, layout->axes);
      }
      int64_t ncCount = nr > 0 ? (N + nr - 1) / nr : 0;
      if (routed) {
        slots[0].baseKind = BaseKind::Members;
        slots[0].addrTerms = {{PanelCoord::Row, K}};
        slots[0].panelStrides = {K, 1};
        if (packing == "f32-panels-per-call")
          slots[0].t.elemTy = f32Ty;
      } else if (packing == "f32-panels-per-call") {
        int64_t lhsStride = geometry.lhsRowStride;
        slots[0].t.elemTy = f32Ty;
        slots[0].baseKind = BaseKind::Left;
        slots[0].addrTerms =
            ab < 0 ? SmallVector<OriginTerm>{{PanelCoord::Src, lhsStride}}
                   : SmallVector<OriginTerm>{{PanelCoord::Group, M * lhsStride},
                                             {PanelCoord::Src, lhsStride}};
        slots[0].panelStrides = {lhsStride, 1};
      }

      if (packing == "rhs-panels-per-call" || packing == "f32-panels-per-call") {
        if (packing == "f32-panels-per-call")
          slots[1].t.elemTy = f32Ty;
        slots[1].baseKind = BaseKind::Rhs;
        slots[1].addrTerms.clear();
        if (bb >= 0)
          slots[1].addrTerms.push_back({PanelCoord::Group, ncCount * K * nr});
        slots[1].addrTerms.push_back({PanelCoord::ColumnTile, K * nr});
        slots[1].panelStrides = {nr, 1};
      } else if (isPack32) {
        int64_t kBlk = geometry.rhsReductionGroup;
        int64_t kb = K / kBlk;
        int64_t kPad = geometry.rhsStorageDepth;
        int64_t lhsRowSt = slots[0].panelStrides[0];
        slots[0].t.dims = {rowsDim, kb, kBlk};
        slots[0].t.axes = {1, 3, 4};
        slots[0].panelStrides = {lhsRowSt, kBlk, 1};

        slots[1].t.dims = {kb, cols, kBlk};
        slots[1].t.axes = {3, 2, 4};
        slots[1].baseKind = BaseKind::Rhs;
        slots[1].addrTerms.clear();
        if (bb >= 0)
          slots[1].addrTerms.push_back(
              {PanelCoord::Group, ncCount * kPad * nr});
        slots[1].addrTerms.push_back({PanelCoord::ColumnTile, kPad * nr});
        slots[1].panelStrides = {nr * kBlk, kBlk, 1};
      }
    } else if (kind == "window_contract") {
      addArgSlot(dot.getOperand(0), {}, {rowsDim, K}, {1, 3},
                 {PanelCoord::Batch, PanelCoord::ChunkTimesK, PanelCoord::Head,
                  PanelCoord::Src},
                 {3, 1});
      Type element = dot.getRegion(0).front().back().getOperand(0).getType();
      slots.push_back({{element, {K, cols}, {3, 2}},
                       BaseKind::Rhs,
                       0,
                       0,
                       {{PanelCoord::Group, K * N}, {PanelCoord::Col, 1}},
                       {N, 1},
                       false,
                       false,
                       0});
      if (packing == "mapped-f32-panels") {
        slots[0].t.elemTy = slots[1].t.elemTy = f32Ty;
        slots[0].baseKind = BaseKind::Left;
        slots[0].addrTerms = {{PanelCoord::Group, M * K}, {PanelCoord::Src, K}};
        slots[0].panelStrides = {K, 1};
      }
    } else if (kind == "quant_contract" && packing == "decoded-f32-panels") {
      auto fmtAttr = dot.getAttrOfType<StringAttr>("format");
      if (!fmtAttr || fmtAttr.getValue() != "mxfp4")
        return dot.emitError("unsupported software quantization in exits/weft");
      slots.push_back({{f32Ty, {rowsDim, K}, {1, 3}},
                       BaseKind::Left,
                       0,
                       0,
                       {{PanelCoord::Src, K}},
                       {K, 1},
                       false,
                       false,
                       0});
      slots.push_back({{f32Ty, {K, cols}, {3, 2}},
                       BaseKind::Rhs,
                       0,
                       0,
                       {{PanelCoord::ColumnTile, K * nr}},
                       {nr, 1},
                       false,
                       false,
                       0});
    } else if (kind == "scaled_contract") {
      slots.push_back({{f32Ty, {rowsDim, K}, {1, 3}},
                       BaseKind::Left,
                       0,
                       0,
                       {{PanelCoord::Src, K}},
                       {K, 1},
                       false,
                       false,
                       0});
      slots.push_back({{f32Ty, {K, cols}, {3, 2}},
                       BaseKind::Rhs,
                       0,
                       0,
                       {{PanelCoord::Col, 1}},
                       {N, 1},
                       false,
                       false,
                       0});
    } else {
      return dot.emitError("unsupported contraction kind in exits/weft: ")
             << kind;
    }
  }

  intentdsl::cpu::MatrixEpilogue epilogue(domain);
  unsigned firstBias = slots.size();
  for (Value bias : epilogue.biases()) {
    if (dstRank == 1)
      addArgSlot(bias, {}, {rowsDim}, {1}, {PanelCoord::Dest}, {0});
    else
      addArgSlot(bias, {}, {cols}, {2}, {PanelCoord::Col}, {0});
  }

  if (kind == "window_contract") {
    addArgSlot(dstArg, {}, {rowsDim, cols}, {1, 2},
               {PanelCoord::Batch, PanelCoord::Chunk, PanelCoord::Head,
                PanelCoord::Dest, PanelCoord::Col},
               {3, 4}, true);
  } else if (routed) {
    int64_t dstBytes =
        cast<MemRefType>(dstArg.getType()).getElementTypeBitWidth() / 8;
    Type dstElem = parseWeftScalar(ctx, argDtype(slotOf(dstArg)));
    slots.push_back({{dstElem, {rowsDim, cols}, {1, 2}},
                     BaseKind::RoutedOut,
                     0,
                     0,
                     {},
                     {nr, 1},
                     true,
                     true,
                     mr * nr * dstBytes});
  } else if (dstRank == 1) {
    addArgSlot(dstArg, {}, {rowsDim}, {1}, {PanelCoord::Dest}, {0}, true);
  } else if (dstRank == 2) {
    addArgSlot(dstArg, {}, {rowsDim, cols}, {1, 2},
               {PanelCoord::Dest, PanelCoord::Col}, {0, 1}, true);
  } else {
    addArgSlot(dstArg, {}, {rowsDim, cols}, {1, 2},
               {PanelCoord::Group, PanelCoord::Dest, PanelCoord::Col}, {1, 2},
               true);
  }

  SmallVector<int64_t> origDstStrides(
      argStrides(slotOf(dstArg)).asArrayRef().begin(),
      argStrides(slotOf(dstArg)).asArrayRef().end());

  Location loc = fn.getLoc();
  OpBuilder b(&fn.front().front());

  SmallVector<Attribute> viewTypes, argWrites;
  SmallVector<int64_t> taskRanks, contigSlots, stridedSlots, flatStrides;
  for (auto [i, sl] : llvm::enumerate(slots)) {
    taskRanks.push_back(int64_t(sl.t.dims.size()));
    if (sl.panelStrides.empty())
      contigSlots.push_back(int64_t(i));
    else
      stridedSlots.push_back(int64_t(i));
    for (int64_t pst : sl.panelStrides)
      flatStrides.push_back(pst);
    viewTypes.push_back(TypeAttr::get(sl.t.viewType(ctx)));
    argWrites.push_back(b.getBoolAttr(sl.writes));
  }

  OperationState progState(
      loc, intentdsl::wefthost::MatrixProgramOp::getOperationName());
  progState.addAttribute("tile", tile);
  progState.addAttribute("extents", extents);
  progState.addAttribute("implementation", FlatSymbolRefAttr::get(ctx, implId));
  progState.addAttribute("uses_brgemm", b.getBoolAttr(usesBrgemm));
  progState.addAttribute("denormal-fp-math",
                         b.getStringAttr(intentdsl::kir::getDenormalFpMath(&dot)));
  progState.addAttribute("slot_types", b.getArrayAttr(viewTypes));
  progState.addAttribute("slot_writes", b.getArrayAttr(argWrites));
  progState.addAttribute("task_ranks", b.getDenseI64ArrayAttr(taskRanks));
  progState.addAttribute("contiguous_slots",
                         b.getDenseI64ArrayAttr(contigSlots));
  progState.addRegion();
  progState.addRegion();
  Operation *prog = b.create(progState);

  NamedAttribute implNamedAttr = b.getNamedAttr("ci.implementation", implAttr);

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
                       b.getDenseI64ArrayAttr(SmallVector<int64_t>(slots.size(), 0)));
  tkState.addAttribute("shape_symbols", b.getArrayAttr({
      FlatSymbolRefAttr::get(ctx, "R"), FlatSymbolRefAttr::get(ctx, "C")}));
  tkState.addAttribute("strided_slots", b.getDenseI64ArrayAttr(stridedSlots));
  Block &tkBb = tkState.addRegion()->emplaceBlock();
  SmallVector<Value> viewArgs;
  for (size_t i = 0; i < slots.size(); ++i)
    viewArgs.push_back(tkBb.addArgument(slots[i].t.viewType(ctx), loc));
  Value symR = tkBb.addArgument(b.getIndexType(), loc);
  Value symC = tkBb.addArgument(b.getIndexType(), loc);
  tkBb.addArgument(WeftType::getRootDomain(ctx), loc);
  b.create(tkState);
  b.create<intentdsl::wefthost::EndOp>(loc);

  b.setInsertionPointToEnd(&tkBb);
  auto index = [&](int64_t n) -> Value {
    return b.create<TaskConstOp>(loc, b.getIndexType(), b.getIndexAttr(n));
  };
  auto zeroScalar = [&](Type type) -> Value {
    auto value = makeWeftConstAttr(ctx, type.isInteger() ? "0" : "0.0", type);
    return b.create<TaskConstOp>(loc, type, value);
  };
  auto castTo = [&](Value value, Type type) -> Value {
    if (type == value.getType())
      return value;
    return b.create<TaskCastOp>(loc, type, value, b.getStringAttr("cast"));
  };
  auto admit = [&](unsigned slot, ArrayRef<std::optional<Value>> coordinates) {
    return slicePanel(b, loc, viewArgs[slot], coordinates, true);
  };
  auto commit = [&](Value value, ArrayRef<std::optional<Value>> coordinates) {
    Value slice = slicePanel(b, loc, viewArgs.back(), coordinates, false);
    b.create<TaskCommitOp>(loc, value, slice);
  };
  Type i1Ty = b.getI1Type();
  Type i32Ty = b.getI32Type();
  auto emitDimAssume = [&](Value sym, StringRef pred, int64_t boundVal) {
    Value cst = index(boundVal);
    Value cond =
        b.create<TaskCompareOp>(loc, i1Ty, sym, cst, b.getStringAttr(pred));
    b.create<TaskAssumeOp>(loc, cond);
  };
  if (mr > 0) {
    emitDimAssume(symR, "gt", 0);
    emitDimAssume(symR, "le", mr);
  }
  if (nr > 0) {
    emitDimAssume(symC, "gt", 0);
    emitDimAssume(symC, "le", nr);
  }

  auto applyEpilogue = [&](Value acc, Type accElem, ArrayRef<int64_t> outDims,
                           ArrayRef<int64_t> outAxes,
                           std::optional<Value> biasCoord) {
    WeftTypeSpec curSpec{
        accElem, SmallVector<int64_t>(outDims.begin(), outDims.end()),
        SmallVector<int64_t>(outAxes.begin(), outAxes.end())};
    return epilogue.apply(
        b, loc, acc,
        [&](unsigned i) {
          unsigned slot = firstBias + i;
          return admit(slot, {biasCoord});
        },
        [&](Type element) {
          curSpec.elemTy = element;
          return curSpec.valueType(ctx);
        });
  };

  if (emptyRed) {
    bool isInt =
        kind == "contract" && argDtype(slotOf(dot.getOperand(0))) == "i8";
    Type accElem = isInt ? i32Ty : f32Ty;
    Value z = index(0), one = index(1);
    OperationState rFor(loc,
                        intentdsl::wefthost::TaskForOp::getOperationName());
    rFor.addOperands({z, symR, one});
    Block &rBb = rFor.addRegion()->emplaceBlock();
    Value rIv = rBb.addArgument(b.getIndexType(), loc);
    b.create(rFor);
    b.setInsertionPointToEnd(&rBb);
    Value initVal = zeroScalar(accElem);
    if (slots.back().t.dims.size() == 2) {
      OperationState cFor(loc,
                          intentdsl::wefthost::TaskForOp::getOperationName());
      cFor.addOperands({z, symC, one});
      Block &cBb = cFor.addRegion()->emplaceBlock();
      Value cIv = cBb.addArgument(b.getIndexType(), loc);
      b.create(cFor);
      b.setInsertionPointToEnd(&cBb);
      Value outVal = applyEpilogue(initVal, accElem, {}, {}, cIv);
      commit(outVal, {rIv, cIv});
      b.create<intentdsl::wefthost::TaskYieldOp>(loc, ValueRange{});
      b.setInsertionPointToEnd(&rBb);
    } else {
      Value outVal = applyEpilogue(initVal, accElem, {}, {}, rIv);
      commit(outVal, {rIv});
    }
    b.create<intentdsl::wefthost::TaskYieldOp>(loc, ValueRange{});
    b.setInsertionPointToEnd(&tkBb);
  } else {
    bool isInt = slots[0].t.elemTy.isInteger(8);
    Type accElem = isInt ? i32Ty : f32Ty;
    if (auto tile = dyn_cast<intentdsl::cpu::RegisterTile>(domain.getNextNode())) {
      auto results = bindRegisterTile(b, tile, viewArgs[0], viewArgs[1]);
      auto rowIndices = ArrayRef<Value>(results).take_front(rowsDim);
      auto accumulators = ArrayRef<Value>(results).drop_front(rowsDim);
      for (auto [row, acc] : llvm::zip_equal(rowIndices, accumulators)) {
        Value destination =
            slicePanel(b, loc, viewArgs.back(), {row, std::nullopt}, false);
        Value converted = applyEpilogue(acc, accElem, {cols}, {2}, std::nullopt);
        b.create<TaskCommitOp>(loc, converted, destination);
      }
    } else if (domain.hasAttr("cpu.tile_product")) {
      SmallVector<std::optional<Value>> aSel(slots[0].t.dims.size(),
                                             std::nullopt);
      SmallVector<std::optional<Value>> bSel(slots[1].t.dims.size(),
                                             std::nullopt);
      Value va = admit(0, aSel);
      Value vb = admit(1, bSel);
      if (!usesBrgemm && !isPack32 && slots[0].t.elemTy.isInteger(8)) {
        va = castTo(va, WeftTypeSpec{accElem, slots[0].t.dims, slots[0].t.axes}
                            .valueType(ctx));
        vb = castTo(vb, WeftTypeSpec{accElem, slots[1].t.dims, slots[1].t.axes}
                            .valueType(ctx));
      }
      SmallVector<int64_t> overAxes = isPack32 ? SmallVector<int64_t>{3, 4}
                                               : SmallVector<int64_t>{3};
      int64_t outRowDim = slots.back().t.dims[0];
      int64_t outColDim = slots.back().t.dims[1];
      Type accValTy =
          WeftTypeSpec{accElem, {outRowDim, outColDim}, {1, 2}}.valueType(ctx);
      // Keep BF16 operands narrow through the snapshot. The SIMD contraction
      // widens the lanes used by each FP32 multiply-accumulate.
      StringRef reqEngine = usesBrgemm ? shortImpl :
                            slots[0].t.elemTy.isBF16() && !matrixBF16 ? "vector" : "auto";
      bool vendorFtz = usesBrgemm && brgemmType.isBF16();
      if (vendorFtz && !allowSubnormalFtz)
        return dot.emitError(
            "BF16 BRGeMM requires input and output FTZ permission");
      bool emitFtz = (vendorFtz || matrixBF16) && allowSubnormalFtz;
      Value accVal =
          b.create<intentdsl::wefthost::TaskContractOp>(
               loc, TypeRange{accValTy}, ValueRange{va, vb},
               ArrayRef<NamedAttribute>{
                   b.getNamedAttr("kind", b.getStringAttr("outer_contract")),
                   b.getNamedAttr("over", b.getDenseI64ArrayAttr(overAxes)),
                   b.getNamedAttr("acc_type", TypeAttr::get(accElem)),
                   b.getNamedAttr("engine", b.getStringAttr(reqEngine)),
                   b.getNamedAttr("allow_subnormal_ftz",
                                  b.getBoolAttr(emitFtz)),
                   implNamedAttr})
              ->getResult(0);
      Value outVal = applyEpilogue(accVal, accElem, {outRowDim, outColDim},
                                   {1, 2}, std::nullopt);
      commit(outVal, {std::nullopt, std::nullopt});
    } else {
      // RVV register-bounded 1D vector FMA/MAC loop for bf16/f16/i8
      Value z = index(0), one = index(1), endK = index(K);
      int64_t outColDim = slots.back().t.dims[1];
      Type vecTy = WeftTypeSpec{accElem, {outColDim}, {2}}.valueType(ctx);
      int64_t regRows =
          ((slots[0].t.elemTy.isF32() || slots[0].t.elemTy.isInteger(8)) &&
           !grouped && M % 2 == 0 && outColDim > 0)
              ? std::min<int64_t>(mr, 2)
              : 1;
      Value stepR = index(regRows);

      OperationState rFor(loc,
                          intentdsl::wefthost::TaskForOp::getOperationName());
      rFor.addOperands({z, symR, stepR});
      Block &rBb = rFor.addRegion()->emplaceBlock();
      Value rIv = rBb.addArgument(b.getIndexType(), loc);
      b.create(rFor);
      b.setInsertionPointToEnd(&rBb);

      Value initVec = b.create<TaskNewOp>(loc, vecTy, zeroScalar(accElem));
      SmallVector<Value> rowCoords{rIv}, initArgs;
      for (int64_t m = 0; m < regRows; ++m) {
        if (m > 0)
          rowCoords.push_back(b.create<TaskBinaryOp>(
              loc, b.getIndexType(), rIv, index(m), b.getStringAttr("add"),
              arith::FastMathFlagsAttr{}));
        initArgs.push_back(initVec);
      }

      OperationState kFor(loc,
                          intentdsl::wefthost::TaskForOp::getOperationName());
      SmallVector<Value> kForOps{z, endK, one};
      kForOps.append(initArgs.begin(), initArgs.end());
      kFor.addOperands(kForOps);
      SmallVector<Type> kResTys(regRows, vecTy);
      kFor.addTypes(kResTys);
      Block &kBb = kFor.addRegion()->emplaceBlock();
      Value kIv = kBb.addArgument(b.getIndexType(), loc);
      SmallVector<Value> pCarries;
      for (int64_t m = 0; m < regRows; ++m)
        pCarries.push_back(kBb.addArgument(vecTy, loc));
      Operation *kLoopOp = b.create(kFor);
      b.setInsertionPointToEnd(&kBb);

      Value bSlice = admit(1, {kIv, std::nullopt});
      Value bWide = castTo(bSlice, vecTy);
      SmallVector<Value> yielded;
      for (int64_t m = 0; m < regRows; ++m) {
        Value aSlice = admit(0, {rowCoords[m], kIv});
        Value aWide = castTo(aSlice, accElem);
        Value product = b.create<TaskBinaryOp>(loc, vecTy, bWide, aWide,
                                               b.getStringAttr("mul"),
                                               arith::FastMathFlagsAttr{});
        yielded.push_back(b.create<TaskBinaryOp>(
            loc, vecTy, pCarries[m], product, b.getStringAttr("add"),
            arith::FastMathFlagsAttr{}));
      }
      b.create<intentdsl::wefthost::TaskYieldOp>(loc, yielded);

      b.setInsertionPointToEnd(&rBb);
      for (int64_t m = 0; m < regRows; ++m) {
        Value rowOut = applyEpilogue(kLoopOp->getResult(m), accElem,
                                     {outColDim}, {2}, std::nullopt);
        commit(rowOut, {rowCoords[m], std::nullopt});
      }
      b.create<intentdsl::wefthost::TaskYieldOp>(loc, ValueRange{});
      b.setInsertionPointToEnd(&tkBb);
    }
  }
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
  buffers.addHostRequirements(hfnState, dot, packing);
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

  intentdsl::cpu::HostBuilder host(b, loc, "weft_host");

  Type u8Ty = IntegerType::get(ctx, 8, IntegerType::Unsigned);
  Type u16Ty = IntegerType::get(ctx, 16, IntegerType::Unsigned);

  auto makeHostOmpParallel = [&](Value numThreads, Value ifCond,
                                 bool releaseHwCtx) -> Block * {
    SmallVector<Value, 2> ops;
    if (numThreads)
      ops.push_back(numThreads);
    if (ifCond)
      ops.push_back(ifCond);
    SmallVector<NamedAttribute> attrs{
        b.getNamedAttr("has_num_threads", b.getBoolAttr(bool(numThreads))),
        b.getNamedAttr("has_if_cond", b.getBoolAttr(bool(ifCond))),
        b.getNamedAttr("release_hw_ctx", b.getBoolAttr(releaseHwCtx))};
    if (matrixBF16)
      attrs.push_back(b.getNamedAttr("check_worker", b.getUnitAttr()));
    return host.region("host_omp_parallel", ops, attrs, false);
  };
  auto emitDef = [&](Value inVal, int64_t maxBound,
                     bool isMut = false) -> Value {
    if (!isMut) {
      Operation *def = inVal.getDefiningOp();
      auto mutAttr = isa_and_nonnull<HostDefI64Op>(def)
                         ? def->getAttrOfType<BoolAttr>("is_mut")
                         : BoolAttr{};
      if (!mutAttr || !mutAttr.getValue())
        return inVal;
    }
    SmallVector<NamedAttribute, 2> attrs{
        b.getNamedAttr("is_mut", b.getBoolAttr(isMut))};
    if (maxBound >= 0)
      attrs.push_back(
          b.getNamedAttr("max_bound", b.getI64IntegerAttr(maxBound)));
    return b
        .create<intentdsl::wefthost::HostDefI64Op>(
            loc, TypeRange{b.getIndexType()}, ValueRange{inVal}, attrs)
        ->getResult(0);
  };
  auto emitAssign = [&](Value dst, Value val) {
    b.create<intentdsl::wefthost::HostAssignOp>(loc, TypeRange{},
                                                ValueRange{dst, val});
  };
  auto emitGuardContinue = [&](Value cond) {
    b.create<intentdsl::wefthost::HostGuardContinueOp>(loc, TypeRange{},
                                                       ValueRange{cond});
  };
  auto emitGuardStatus = [&]() {
    Value bad = b.create<intentdsl::wefthost::HostStatusNonzeroOp>(
                     loc, TypeRange{i1Ty}, ValueRange{})
                    ->getResult(0);
    emitGuardContinue(bad);
  };

  auto *tlsLhsPrep = buffers.streamLeft, *tlsRhsPrep = buffers.streamRight;
  int64_t mbStatic = mr > 0 ? (M + mr - 1) / mr : 0;
  int64_t ncStatic = nr > 0 ? (N + nr - 1) / nr : 0;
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
                      count, activeHeapPtrs, activeHeapSlots);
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
  Value routedTailBuffer;
  constexpr int64_t tailSlot = 3;
  if (padRoutedRows)
    routedTailBuffer = host.allocate(host.mul(workersVal, host.index(mr * K)),
                                     u16Ty, tailSlot, "heap", 2, std::nullopt,
                                     activeHeapPtrs, activeHeapSlots);

  bool fuseHostParallel =
      !useTlsPanelStream && !buffers.preparations.empty() &&
      llvm::all_of(buffers.preparations, [](Operation *pop) {
        StringRef pk = pop->getAttrOfType<StringAttr>("kind").getValue();
        return pk == "widen-lhs-f32" || pk == "widen-pack-rhs-f32" ||
               pk == "pack-rhs-panels" || pk == "pack-vnni" ||
               pk == "decode-quant-block-lhs" ||
               pk == "decode-quant-block-rhs";
      });
  Block *teamRootBb = &hBb;
  if (fuseHostParallel) {
    host.enter(&hBb);
    int64_t effG = G > 0 ? G : 1;
    bool workEnough = jobsStatic > 1 || effG * M * K >= 8192 ||
                      effG * ncStatic * K * nr >= 8192;
    Value parIf = workEnough
                      ? host.cmp(arith::CmpIPredicate::sgt, workersVal, c1)
                      : Value{};
    if (!workEnough)
      parIf = b.create<arith::ConstantIntOp>(loc, 0, 1);
    teamRootBb = makeHostOmpParallel(workersVal, parIf, usesBrgemm);
  }

  if (!useTlsPanelStream &&
      failed(buffers.prepare(
          b, teamRootBb, [&](Operation *pop, bool more) -> LogicalResult {
            bool hasNextPrep = more && fuseHostParallel;
            StringRef pk = pop->getAttrOfType<StringAttr>("kind").getValue();
            Value dstBuf = hostBufs.lookup(pop->getOperands().back()).first;
            SmallVector<int64_t> opSlots;
            for (Value v : pop->getOperands().drop_back())
              opSlots.push_back(slotOf(v));

            intentdsl::cpu::PanelHost panel{host, b,    *pop, hostArgs, dstBuf,
                                            z0,   c1,   M_v,  N_v,      K_v,
                                            nr_v, nc_v, K,    nr};
            if (pk.starts_with("map-window-rhs-")) {
              Value gIf =
                  G > 1 ? host.cmp(arith::CmpIPredicate::sgt, workersVal, c1)
                        : b.create<arith::ConstantIntOp>(loc, 0, 1);
              Block *gBb = intentdsl::wefthost::combinedWorkshare(
                  host, b, z0, G_v, c1, true, false, false, gIf, "static",
                  workersVal);
              panel.mappedWindow(
                  gBb, argShape(slotOf(dstArg)),
                  [&](Value lo, Value hi, Value step) {
                    return intentdsl::wefthost::combinedWorkshare(
                        host, b, lo, hi, step, false, true, false, Value{});
                  },
                  [&]() { return host.allocate(K_v, f32Ty, 3, "stack", 4, K); },
                  [&](Value value, Value buffer, Value offset, Type type,
                      bool widen) {
                    b.create<intentdsl::wefthost::HostPanelYieldOp>(
                        loc, TypeRange{}, ValueRange{value, buffer, offset},
                        ArrayRef<NamedAttribute>{
                            b.getNamedAttr("dst_type", TypeAttr::get(type)),
                            b.getNamedAttr("widen_bf16",
                                           b.getBoolAttr(widen))});
                  });
            } else if (pk == "widen-window-lhs") {
              auto outSh = argShape(slotOf(dstArg));
              int64_t H = std::max<int64_t>(1, outSh[2]);
              int64_t chunks = std::max<int64_t>(1, outSh[1]);
              auto st = argStrides(opSlots[0]);
              Value gIf = host.cmp(arith::CmpIPredicate::sgt, G_v, c1);
              Block *gBb = intentdsl::wefthost::combinedWorkshare(
                  host, b, z0, G_v, c1, true, false, false, gIf, "static",
                  workersVal);
              host.enter(gBb);
              Value gIv = gBb->getArgument(0);
              Value batchV =
                  host.div(host.div(gIv, host.index(H)), host.index(chunks));
              Value chunkV =
                  host.rem(host.div(gIv, host.index(H)), host.index(chunks));
              Value headV = host.rem(gIv, host.index(H));
              Block *mBb = host.loop(z0, M_v, c1);
              host.enter(mBb);
              Value mIv = mBb->getArgument(0);
              Block *kBb = host.loop(z0, K_v, c1);
              host.enter(kBb);
              Value kIv = kBb->getArgument(0);
              Value dstIdx = host.add(
                  host.mul(host.add(host.mul(gIv, M_v), mIv), K_v), kIv);
              Value srcIdx = host.add(
                  host.add(
                      host.add(host.mul(batchV, host.index(st[0])),
                               host.mul(host.add(host.mul(chunkV, K_v), kIv),
                                        host.index(st[1]))),
                      host.mul(headV, host.index(st[2]))),
                  host.mul(mIv, host.index(st[3])));
              panel.widenInput(dstIdx, hostArgs[opSlots[0]], srcIdx);
            } else if (intentdsl::cpu::hasPanelLoop(pk)) {
              if (failed(panel.pack(
                      [&](int64_t count, bool vnni) {
                        auto guard =
                            fuseHostParallel
                                ? Value{}
                                : b.create<arith::ConstantIntOp>(
                                       loc, pop->hasAttr("cpu.parallel_pack"),
                                       1)
                                      .getResult();
                        return intentdsl::wefthost::combinedWorkshare(
                            host, b, z0, host.index(count), c1,
                            !fuseHostParallel, false, false, guard, "static",
                            workersVal, hasNextPrep);
                      })))
                return failure();
            } else if (pk == "decode-mx8-lhs") {
              auto mx = intentdsl::kir::MX8Type::get(ctx).getLayout();
              auto stA = argStrides(opSlots[0]);
              auto stS = argStrides(opSlots[1]);
              Value rIf =
                  M * K > 16384
                      ? host.cmp(arith::CmpIPredicate::sgt, workersVal, c1)
                      : b.create<arith::ConstantIntOp>(loc, 0, 1);
              Block *rBb = intentdsl::wefthost::combinedWorkshare(
                  host, b, z0, M_v, c1, true, false, false, rIf, "static",
                  workersVal);
              host.enter(rBb);
              Value rIv = rBb->getArgument(0);
              Value srcR = host.address(u8Ty, true, hostArgs[opSlots[0]],
                                        host.mul(rIv, host.index(stA[0])));
              Value scR = host.address(u8Ty, true, hostArgs[opSlots[1]],
                                       host.mul(rIv, host.index(stS[0])));
              Value dstR =
                  host.address(f32Ty, false, dstBuf, host.mul(rIv, K_v));
              Block *gBb = host.loop(z0, host.index(K / mx.group), c1);
              host.enter(gBb);
              Value gIv = gBb->getArgument(0);
              Value factor =
                  b.create<intentdsl::wefthost::HostMx8ScaleOp>(
                       loc, TypeRange{f32Ty},
                       ValueRange{scR, host.mul(gIv, host.index(stS[1]))})
                      ->getResult(0);
              Value srcG = host.address(u8Ty, true, srcR,
                                        host.mul(gIv, host.index(stA[1])));
              Value dstG = host.address(f32Ty, false, dstR,
                                        host.mul(gIv, host.index(mx.group)));
              Block *tBb = intentdsl::wefthost::combinedWorkshare(
                  host, b, z0, host.index(mx.group), c1, false, true, true,
                  Value{});
              host.enter(tBb);
              Value tIv = tBb->getArgument(0);
              b.create<intentdsl::wefthost::HostElemOp>(
                  loc, TypeRange{},
                  ValueRange{dstG, tIv, srcG, host.mul(tIv, host.index(stA[2])),
                             factor},
                  ArrayRef<NamedAttribute>{
                      b.getNamedAttr("op", b.getStringAttr("mx8_mul")),
                      b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(4))});
            } else if (pk == "decode-mx8-rhs") {
              auto mx = intentdsl::kir::MX8Type::get(ctx).getLayout();
              auto stB = argStrides(opSlots[0]);
              auto stS = argStrides(opSlots[1]);
              int64_t colAx =
                  pop->getAttrOfType<IntegerAttr>("scale_column_axis").getInt();
              Value gIf =
                  N * K > 16384
                      ? host.cmp(arith::CmpIPredicate::sgt, workersVal, c1)
                      : b.create<arith::ConstantIntOp>(loc, 0, 1);
              Block *gBb = intentdsl::wefthost::combinedWorkshare(
                  host, b, z0, host.index(K / mx.group), c1, true, false, false,
                  gIf, "static", workersVal);
              host.enter(gBb);
              Value gIv = gBb->getArgument(0);
              Block *c0Bb = host.loop(z0, N_v, host.index(64));
              host.enter(c0Bb);
              Value c0Iv = c0Bb->getArgument(0);
              Value blkV = host.min(host.sub(N_v, c0Iv), host.index(64));
              Value scBlk =
                  host.allocate(host.index(64), f32Ty, 3, "stack", 4, 64);
              Value scBase = host.address(u8Ty, true, hostArgs[opSlots[1]], z0);
              {
                Block *jcBb = host.loop(z0, blkV, c1);
                host.enter(jcBb);
                Value jcIv = jcBb->getArgument(0);
                Value scIdx = colAx == 0
                                  ? host.add(host.mul(host.add(c0Iv, jcIv),
                                                      host.index(stS[0])),
                                             host.mul(gIv, host.index(stS[1])))
                                  : host.add(host.mul(gIv, host.index(stS[0])),
                                             host.mul(host.add(c0Iv, jcIv),
                                                      host.index(stS[1])));
                b.create<intentdsl::wefthost::HostElemOp>(
                    loc, TypeRange{}, ValueRange{scBlk, jcIv, scBase, scIdx},
                    ArrayRef<NamedAttribute>{
                        b.getNamedAttr("op", b.getStringAttr("mx8_scale")),
                        b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(4))});
              }
              host.enter(c0Bb);
              Block *tBb = host.loop(z0, host.index(mx.group), c1);
              host.enter(tBb);
              Value tIv = tBb->getArgument(0);
              Value srcGt = host.address(
                  u8Ty, true, hostArgs[opSlots[0]],
                  host.add(host.add(host.mul(gIv, host.index(stB[0])),
                                    host.mul(tIv, host.index(stB[1]))),
                           host.mul(c0Iv, host.index(stB[2]))));
              Value dstGt = host.address(
                  f32Ty, false, dstBuf,
                  host.add(
                      host.mul(
                          host.add(host.mul(gIv, host.index(mx.group)), tIv),
                          N_v),
                      c0Iv));
              Block *jc2Bb = intentdsl::wefthost::combinedWorkshare(
                  host, b, z0, blkV, c1, false, true, true, Value{});
              host.enter(jc2Bb);
              Value jc2Iv = jc2Bb->getArgument(0);
              Value scaleJc = host.load(scBlk, jc2Iv, f32Ty);
              b.create<intentdsl::wefthost::HostElemOp>(
                  loc, TypeRange{},
                  ValueRange{dstGt, jc2Iv, srcGt,
                             host.mul(jc2Iv, host.index(stB[2])), scaleJc},
                  ArrayRef<NamedAttribute>{
                      b.getNamedAttr("op", b.getStringAttr("mx8_mul")),
                      b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(4))});
            } else if (pk == "decode-quant-block-lhs") {
              Value rIf = fuseHostParallel ? Value{}
                                           : b.create<arith::ConstantIntOp>(
                                                 loc, M * K > 16384 ? 1 : 0, 1);
              Block *rBb = intentdsl::wefthost::combinedWorkshare(
                  host, b, z0, M_v, c1, !fuseHostParallel, false, false, rIf,
                  "static", workersVal, hasNextPrep);
              panel.decodeBlock(rBb, true);
            } else if (pk == "decode-quant-block-rhs") {
              Value pIf = fuseHostParallel ? Value{}
                                           : b.create<arith::ConstantIntOp>(
                                                 loc, ncStatic > 1 ? 1 : 0, 1);
              Block *pBb = intentdsl::wefthost::combinedWorkshare(
                  host, b, z0, nc_v, c1, !fuseHostParallel, false, false, pIf,
                  "static", workersVal, hasNextPrep);
              panel.decodeBlock(pBb, false);
            } else if (pk == "gather-routed-lhs" ||
                       pk == "gather-widen-routed-lhs-f32") {
              Value rIf = host.cmp(arith::CmpIPredicate::sgt, M_v, c1);
              Block *rBb = intentdsl::wefthost::combinedWorkshare(
                  host, b, z0, M_v, c1, true, false, false, rIf,
                  "static", workersVal);
              panel.gatherRows(
                  rBb,
                  pop->getAttrOfType<IntegerAttr>("multiplicity").getInt());
            } else {
              return pop->emitError("unsupported Weft host preparation kind ")
                     << pk;
            }
            return success();
          })))
    return failure();

  bool windowed = (kind == "window_contract");
  int64_t headExt = 1, chunkExt = 1;
  if (windowed) {
    auto outSh = argShape(slotOf(dstArg));
    headExt = std::max<int64_t>(1, outSh[2]);
    chunkExt = std::max<int64_t>(1, outSh[1]);
  }

  host.enter(teamRootBb);
  auto extentHi = [](int64_t e) -> int64_t {
    return e < 0 ? -1 : (e == 0 ? 0 : e - 1);
  };
  Block *jobsIfBb = host.guard(host.cmp(arith::CmpIPredicate::sgt, jobs_v, z0));
  host.enter(jobsIfBb);
  bool use2DGrid = domain.hasAttr("cpu.grid_2d");
  Block *tlsParBb = nullptr;
  Value tlsATileBuf, tlsBGrpBuf;
  Value vG, vC, vR, vCiLocal, vEnd;
  if (useTlsPanelStream) {
    int64_t ldaPad = geometry.lhsRowStride;
    Value ntVal = host.min(nc_v, workersVal);
    tlsParBb = makeHostOmpParallel(
        ntVal, host.cmp(arith::CmpIPredicate::sgt, ntVal, c1), usesBrgemm);
    host.enter(tlsParBb);
    Value tid =
        b.create<intentdsl::wefthost::HostOmpTidOp>(loc, b.getIndexType())
            ->getResult(0);
    Value nth =
        b.create<intentdsl::wefthost::HostOmpNthOp>(loc, b.getIndexType())
            ->getResult(0);
    Value c0_t = host.div(host.mul(nc_v, tid), nth);
    Value c1_t = host.div(host.mul(nc_v, host.add(tid, c1)), nth);
    tlsBGrpBuf = host.allocate(host.index(tlsCg * K * nr), f32Ty, 1, "tls", 4,
                               tlsCg * K * nr);
    tlsATileBuf =
        host.allocate(host.index(mr * ldaPad), f32Ty, 0, "tls", 4, mr * ldaPad);
    Block *okIf = host.guard(
        host.bitAnd(host.cmp(arith::CmpIPredicate::ne, tlsBGrpBuf, z0),
                    host.cmp(arith::CmpIPredicate::ne, tlsATileBuf, z0)));
    host.enter(okIf);
    Block *cbBb = host.loop(c0_t, c1_t, host.index(tlsCg));
    host.enter(cbBb);
    Value cbIv = cbBb->getArgument(0);
    Value ceVal = host.min(host.add(cbIv, host.index(tlsCg)), c1_t);
    {
      unsigned rhsSlot = slotOf(tlsRhsPrep->getOperand(0));
      auto stB = argStrides(rhsSlot);
      std::string dtB = argDtype(rhsSlot);
      int64_t bk = tlsRhsPrep->getAttrOfType<IntegerAttr>("rhs_k").getInt();
      int64_t bb = tlsRhsPrep->getAttrOfType<IntegerAttr>("rhs_batch").getInt();
      int64_t bn =
          tlsRhsPrep->getAttrOfType<IntegerAttr>("cpu.free_axis").getInt();
      Block *pbBb = host.loop(cbIv, ceVal, c1);
      host.enter(pbBb);
      Value ciIv = pbBb->getArgument(0);
      Value cVal = host.mul(ciIv, nr_v);
      Value validVal = host.min(host.sub(N_v, cVal), nr_v);
      if (tlsRhsPrep->hasAttr("cpu.transpose_panel")) {
        Value srcPtr = host.address(u16Ty, true, hostArgs[rhsSlot],
                                    host.mul(cVal, host.index(stB[bn])));
        Value outPtr =
            host.address(f32Ty, false, tlsBGrpBuf,
                         host.mul(host.sub(ciIv, cbIv), host.index(K * nr)));
        host.span(
            dtB == "bf16" ? "widen_transpose_bf16" : "widen_transpose_f16",
            {outPtr, srcPtr, K_v, validVal, nr_v, host.index(stB[bn])}, 4);
      } else {
        Block *kBb = host.loop(z0, K_v, c1);
        host.enter(kBb);
        Value kIv = kBb->getArgument(0);
        Value srcPtr =
            host.address(u16Ty, true, hostArgs[rhsSlot],
                         host.add(host.mul(kIv, host.index(stB[bk])),
                                  host.mul(cVal, host.index(stB[bn]))));
        Value outPtr = host.address(
            f32Ty, false, tlsBGrpBuf,
            host.mul(host.add(host.mul(host.sub(ciIv, cbIv), K_v), kIv), nr_v));
        if (stB[bn] == 1) {
          host.span(dtB == "bf16" ? "widen_bf16" : "widen_f16",
                    {outPtr, srcPtr, validVal}, 4);
        } else {
          Block *jBb = host.loop(z0, validVal, c1);
          host.enter(jBb);
          Value jIv = jBb->getArgument(0);
          host.element(dtB == "bf16" ? "expand_bf" : "expand_f16", outPtr, jIv,
                       f32Ty, srcPtr, host.mul(jIv, host.index(stB[bn])), u16Ty,
                       4);
          host.enter(kBb);
        }
        Block *zBb = host.loop(validVal, nr_v, c1);
        host.enter(zBb);
        Value jIv = zBb->getArgument(0);
        host.storeElement(outPtr, jIv, f32Ty, host.zeroF32(), 4);
      }
    }
    host.enter(cbBb);
    Block *riBb = host.loop(z0, mb_v, c1);
    host.enter(riBb);
    Value riIv = riBb->getArgument(0);
    emitGuardStatus();
    Value rW = host.mul(riIv, mr_v);
    Value RW = host.min(host.sub(M_v, rW), mr_v);
    {
      unsigned lhsSlot = slotOf(tlsLhsPrep->getOperand(0));
      auto stA = argStrides(lhsSlot);
      std::string dtA = argDtype(lhsSlot);
      int64_t ak = tlsLhsPrep->getAttrOfType<IntegerAttr>("lhs_k").getInt();
      int64_t ab = tlsLhsPrep->getAttrOfType<IntegerAttr>("lhs_batch").getInt();
      int64_t am =
          tlsLhsPrep->getAttrOfType<IntegerAttr>("cpu.free_axis").getInt();
      Block *rwBb = host.loop(z0, RW, c1);
      host.enter(rwBb);
      Value rwIv = rwBb->getArgument(0);
      Value aIn =
          host.address(u16Ty, true, hostArgs[lhsSlot],
                       host.mul(host.add(rW, rwIv), host.index(stA[am])));
      Value aOut = host.address(f32Ty, false, tlsATileBuf,
                                host.mul(rwIv, host.index(ldaPad)));
      host.span(dtA == "bf16" ? "widen_bf16" : "widen_f16", {aOut, aIn, K_v},
                4);
    }
    host.enter(riBb);
    Block *ciBb = host.loop(cbIv, ceVal, c1);
    host.enter(ciBb);
    Value ciIv = ciBb->getArgument(0);
    emitGuardStatus();
    vG = emitDef(z0, 0);
    vC = emitDef(host.mul(ciIv, nr_v), extentHi(N));
    vR = emitDef(host.mul(riIv, mr_v), extentHi(M));
    vCiLocal = emitDef(host.sub(ciIv, cbIv), tlsCg - 1);
    vEnd = M_v;
  } else if (use2DGrid) {
    if (!fuseHostParallel) {
      Value ntVal = host.min(jobs_v, workersVal);
      Block *parBb = makeHostOmpParallel(
          ntVal, host.cmp(arith::CmpIPredicate::sgt, ntVal, c1), usesBrgemm);
      host.enter(parBb);
    }
    Value tid =
        b.create<intentdsl::wefthost::HostOmpTidOp>(loc, b.getIndexType())
            ->getResult(0);
    Value nth =
        b.create<intentdsl::wefthost::HostOmpNthOp>(loc, b.getIndexType())
            ->getResult(0);
    Value can4 = host.bitAnd(
        host.cmp(arith::CmpIPredicate::eq, host.rem(nth, host.index(4)), z0),
        host.cmp(arith::CmpIPredicate::sge, nc_v, host.index(4)));
    Value can2 = host.bitAnd(
        host.cmp(arith::CmpIPredicate::eq, host.rem(nth, host.index(2)), z0),
        host.cmp(arith::CmpIPredicate::sge, nc_v, host.index(2)));
    Value tn =
        host.select(can4, host.index(4), host.select(can2, host.index(2), c1));
    Value tm = host.div(nth, tn);
    Value tx = host.rem(tid, tn);
    Value ty = host.div(tid, tn);
    Value c0_t = host.div(host.mul(nc_v, tx), tn);
    Value c1_t = host.div(host.mul(nc_v, host.add(tx, c1)), tn);
    Value r0_t = host.div(host.mul(mb_v, ty), tm);
    Value r1_t = host.div(host.mul(mb_v, host.add(ty, c1)), tm);
    Block *ciBb = host.loop(c0_t, c1_t, c1);
    host.enter(ciBb);
    Value ciIv = ciBb->getArgument(0);
    Block *riBb = host.loop(r0_t, r1_t, c1);
    host.enter(riBb);
    Value riIv = riBb->getArgument(0);
    emitGuardStatus();
    vG = emitDef(z0, 0);
    vC = emitDef(host.mul(ciIv, nr_v), extentHi(N));
    vR = emitDef(host.mul(riIv, mr_v), extentHi(M));
    vEnd = M_v;
  } else {
    Block *ptBb = nullptr;
    if (fuseHostParallel) {
      ptBb = intentdsl::wefthost::combinedWorkshare(
          host, b, z0, jobs_v, c1, /*parallel=*/false,
          /*simd=*/false, /*x86Simd=*/false, Value{}, "static", Value{},
          /*nowait=*/true);
    } else {
      Value ntVal = host.min(jobs_v, workersVal);
      Block *parBb = makeHostOmpParallel(
          ntVal, host.cmp(arith::CmpIPredicate::sgt, ntVal, c1), usesBrgemm);
      host.enter(parBb);
      ptBb = intentdsl::wefthost::combinedWorkshare(
          host, b, z0, jobs_v, c1, /*parallel=*/false,
          /*simd=*/false, /*x86Simd=*/false, Value{}, "static", Value{},
          /*nowait=*/true);
    }
    host.enter(ptBb);
    Value jobIv = ptBb->getArgument(0);
    emitGuardStatus();
    Value perBatch = host.mul(nc_v, mb_v);
    vG = emitDef(perBatch ? host.div(jobIv, perBatch) : z0, extentHi(G));
    Value rem = host.rem(jobIv, perBatch);
    vC = emitDef(host.mul(host.div(rem, mb_v), nr_v), extentHi(N));
    vR = emitDef(host.mul(host.rem(rem, mb_v), mr_v),
                 grouped ? -1 : extentHi(M), grouped);
    vEnd = grouped ? emitDef(M_v, -1, true) : M_v;
  }

  Value vBatch, vChunk, vHead;
  if (windowed) {
    Value hCst = host.index(std::max<int64_t>(1, headExt));
    Value chCst = host.index(std::max<int64_t>(1, chunkExt));
    vHead = host.rem(vG, hCst);
    Value vGDivH = host.div(vG, hCst);
    vChunk = host.rem(vGDivH, chCst);
    vBatch = host.div(vGDivH, chCst);
  } else {
    vBatch = vChunk = vHead = z0;
  }
  if (grouped) {
    Value offLo = host.loadIndex(
        hostArgs[offsetsSlot], host.mul(vG, host.index(offsetsStride)), i32Ty);
    Value offHi = host.loadIndex(
        hostArgs[offsetsSlot],
        host.mul(host.add(vG, c1), host.index(offsetsStride)), i32Ty);
    if (routed) {
      std::tie(vR, vEnd) = intentdsl::cpu::routedPanel(host, offLo, offHi, vR, M_v);
    } else {
      emitAssign(vR, host.add(vR, offLo));
      emitAssign(vEnd, offHi);
      emitGuardContinue(host.cmp(arith::CmpIPredicate::sge, vR, vEnd));
    }
  }
  Value vDest = vR, vSrc = vR;
  if (routed) {
    int64_t multBound = std::max<int64_t>(1, multiplicity);
    vDest =
        emitDef(host.loadIndex(hostArgs[routesSlot],
                               host.mul(vR, host.index(routesStride)), i32Ty),
                -1);
    vSrc = host.div(vDest, host.index(multBound));
  }
  Value vRows =
      emitDef(host.min(host.sub(vEnd, vR), mr_v), std::max<int64_t>(0, mr));
  Value vCols =
      emitDef(host.min(host.sub(N_v, vC), nr_v), std::max<int64_t>(0, nr));

  intentdsl::cpu::PanelOrigin origin{z0,
                                     vG,
                                     vC,
                                     vR,
                                     vSrc,
                                     vDest,
                                     vBatch,
                                     vChunk,
                                     vHead,
                                     K_v,
                                     std::max<int64_t>(1, nr),
                                     std::max<int64_t>(1, multiplicity)};

  auto resolveBase = [&](const SlotSpec &sl) -> Value {
    switch (sl.baseKind) {
    case BaseKind::ArgSlot:
      return hostArgs[sl.argSlot];
    case BaseKind::Left:
      return leftBuf;
    case BaseKind::Rhs:
      return rhsBuf;
    case BaseKind::Members:
      return membersBuf;
    case BaseKind::RoutedOut:
      return {};
    }
    return {};
  };

  SmallVector<Value> slotPtrs;
  for (auto [i, sl] : llvm::enumerate(slots)) {
    NamedAttribute elemAttr =
        b.getNamedAttr("elem_type", TypeAttr::get(sl.t.elemTy));
    NamedAttribute constAttr =
        b.getNamedAttr("is_const", b.getBoolAttr(!sl.writes));
    if (sl.isRoutedTempOut) {
      slotPtrs.push_back(
          b.create<intentdsl::wefthost::HostViewPtrOp>(
               loc, TypeRange{b.getIndexType()}, ValueRange{},
               ArrayRef<NamedAttribute>{
                   elemAttr, constAttr,
                   b.getNamedAttr("byte_offset",
                                  b.getI64IntegerAttr(sl.routedTempBytes)),
                   b.getNamedAttr("routed_temp", b.getUnitAttr())})
              ->getResult(0));
      continue;
    }
    if (useTlsPanelStream && i == 0) {
      slotPtrs.push_back(
          b.create<intentdsl::wefthost::HostViewPtrOp>(
               loc, TypeRange{b.getIndexType()}, ValueRange{tlsATileBuf},
               ArrayRef<NamedAttribute>{
                   elemAttr, constAttr,
                   b.getNamedAttr("byte_offset", b.getI64IntegerAttr(0))})
              ->getResult(0));
      continue;
    }
    if (useTlsPanelStream && i == 1) {
      Value offVal =
          b.create<intentdsl::wefthost::AddressOp>(
               loc, TypeRange{b.getIndexType()}, ValueRange{vCiLocal},
               ArrayRef<NamedAttribute>{
                   b.getNamedAttr("strides", b.getDenseI64ArrayAttr({K * nr})),
                   b.getNamedAttr("index_bits", b.getI32IntegerAttr(64))})
              ->getResult(0);
      slotPtrs.push_back(
          b.create<intentdsl::wefthost::HostViewPtrOp>(
               loc, TypeRange{b.getIndexType()}, ValueRange{tlsBGrpBuf, offVal},
               ArrayRef<NamedAttribute>{
                   elemAttr, constAttr,
                   b.getNamedAttr("byte_offset", b.getI64IntegerAttr(0))})
              ->getResult(0));
      continue;
    }
    SmallVector<Value> addrCoords;
    SmallVector<int64_t> addrStrides;
    for (auto &term : sl.addrTerms) {
      addrCoords.push_back(origin.coordinate(host, term.coord));
      addrStrides.push_back(term.stride);
    }
    SmallVector<Value, 2> ptrOps{resolveBase(sl)};
    if (!addrCoords.empty()) {
      Value offVal =
          b.create<intentdsl::wefthost::AddressOp>(
               loc, TypeRange{b.getIndexType()}, addrCoords,
               ArrayRef<NamedAttribute>{
                   b.getNamedAttr("strides",
                                  b.getDenseI64ArrayAttr(addrStrides)),
                   b.getNamedAttr("index_bits", b.getI32IntegerAttr(64))})
              ->getResult(0);
      ptrOps.push_back(offVal);
    }
    slotPtrs.push_back(
        b.create<intentdsl::wefthost::HostViewPtrOp>(
             loc, TypeRange{b.getIndexType()}, ptrOps,
             ArrayRef<NamedAttribute>{
                 elemAttr, constAttr,
                 b.getNamedAttr("byte_offset",
                                b.getI64IntegerAttr(sl.byteOffset))})
            ->getResult(0));
  }

  auto callPanel = [&](Value lhs, Value rows) {
    SmallVector<Value> args(slotPtrs.begin(), slotPtrs.end());
    if (lhs)
      args[0] = lhs;
    args.push_back(rows);
    args.push_back(vCols);
    b.create<intentdsl::wefthost::HostCallTaskOp>(
        loc, TypeRange{}, args,
        ArrayRef<NamedAttribute>{
            b.getNamedAttr("strides", b.getDenseI64ArrayAttr(flatStrides))});
  };
  if (padRoutedRows) {
    Block *dispatch = b.getInsertionBlock();
    Value full = host.cmp(arith::CmpIPredicate::eq, vRows, mr_v);
    host.enter(host.guard(full));
    callPanel({}, mr_v);
    host.enter(dispatch);
    host.enter(host.guard(host.logicalNot(full)));
    Value worker =
        b.create<intentdsl::wefthost::HostOmpTidOp>(loc, b.getIndexType())
            ->getResult(0);
    Value scratch = host.address(u16Ty, false, routedTailBuffer,
                                 host.mul(worker, host.index(mr * K)));
    Value live = host.mul(vRows, K_v);
    host.span("memcpy", {scratch, slotPtrs[0], live}, 2);
    Value padding = host.address(u16Ty, false, scratch, live);
    host.span("zero", {padding, host.mul(host.sub(mr_v, vRows), K_v)}, 2);
    callPanel(scratch, mr_v);
    host.enter(dispatch);
  } else {
    callPanel({}, vRows);
  }

  if (routed) {
    int64_t dstBytes =
        cast<MemRefType>(dstArg.getType()).getElementTypeBitWidth() / 8;
    int64_t dstSlotIdx = slotOf(dstArg);
    Block *siBb = host.loop(z0, vRows, c1);
    host.enter(siBb);
    Value iIv = siBb->getArgument(0);
    Value dI = host.loadIndex(
        hostArgs[routesSlot],
        host.mul(host.add(vR, iIv), host.index(routesStride)), i32Ty);
    host.enter(host.guard(host.inRange(dI, argShape(dstSlotIdx)[0] * multiplicity)));
    Value outOff = host.mul(
        host.add(host.add(host.mul(host.div(dI, host.index(multiplicity)),
                                   host.index(origDstStrides[0])),
                          host.mul(host.rem(dI, host.index(multiplicity)),
                                   host.index(origDstStrides[1]))),
                 host.mul(vC, host.index(origDstStrides[2]))),
        host.index(dstBytes));
    Value outPtr = host.address(u8Ty, false, hostArgs[dstSlotIdx], outOff);
    Value fromPtr = host.address(u8Ty, true, slotPtrs.back(),
                                 host.mul(iIv, host.index(nr * dstBytes)));
    if (origDstStrides[2] == 1) {
      host.span("memcpy", {outPtr, fromPtr, vCols}, dstBytes);
    } else {
      Block *sjBb = host.loop(z0, vCols, c1);
      host.enter(sjBb);
      Value jIv = sjBb->getArgument(0);
      host.copyElement(
          host.address(u8Ty, false, outPtr,
                       host.mul(jIv, host.index(origDstStrides[2] * dstBytes))),
          host.address(u8Ty, true, fromPtr,
                       host.mul(jIv, host.index(dstBytes))),
          dstBytes);
    }
  }

  if (useTlsPanelStream && tlsParBb) {
    host.enter(tlsParBb);
    b.create<intentdsl::wefthost::HostFreeOp>(
        loc, TypeRange{}, ValueRange{tlsATileBuf},
        ArrayRef<NamedAttribute>{
            b.getNamedAttr("ws_slot", b.getI64IntegerAttr(0))});
    b.create<intentdsl::wefthost::HostFreeOp>(
        loc, TypeRange{}, ValueRange{tlsBGrpBuf},
        ArrayRef<NamedAttribute>{
            b.getNamedAttr("ws_slot", b.getI64IntegerAttr(1))});
  }

  host.enter(&hBb);
  if (routedTailBuffer)
    b.create<intentdsl::wefthost::HostFreeOp>(
        loc, TypeRange{}, ValueRange{routedTailBuffer},
        ArrayRef<NamedAttribute>{
            b.getNamedAttr("ws_slot", b.getI64IntegerAttr(tailSlot))});
  for (Operation *rop : buffers.releases) {
    auto it = hostBufs.find(rop->getOperand(0));
    if (it == hostBufs.end())
      continue;
    b.create<intentdsl::wefthost::HostFreeOp>(
        loc, TypeRange{}, ValueRange{it->second.first},
        ArrayRef<NamedAttribute>{
            b.getNamedAttr("ws_slot", b.getI64IntegerAttr(it->second.second))});
  }

  SmallVector<Operation *> toErase;
  for (auto &op : fn.front())
    if (&op != prog && !isa<func::ReturnOp>(op))
      toErase.push_back(&op);
  for (Operation *op : llvm::reverse(toErase))
    op->erase();

  return success();
}

bool hasWeftMatrixProgram(ModuleOp m) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return false;
  auto fn = *funcs.begin();
  return !fn.empty() && !fn.front().empty() &&
         isa<MatrixProgramOp>(fn.front().front());
}

namespace {
struct PublishWeftMatrixABI
    : PassWrapper<PublishWeftMatrixABI, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PublishWeftMatrixABI)
  void runOnOperation() final {
    ModuleOp m = getOperation();
    if (!hasWeftMatrixProgram(m))
      return;
    auto fn = *m.getOps<func::FuncOp>().begin();
    auto prog = cast<MatrixProgramOp>(fn.front().front());
    OpBuilder b(m.getContext());
    fn->setAttr("weft_host.entry", b.getStringAttr("intent_entry"));
    llvm::SmallVector<char> buf;
    llvm::raw_svector_ostream os(buf);
    if (auto err = describeWeftMatrixPackage(fn, prog, os)) {
      m.emitError() << llvm::toString(std::move(err));
      signalPassFailure();
      return;
    }
    m->setAttr("weft_host.package",
               b.getStringAttr(StringRef(buf.data(), buf.size())));
  }
};
} // namespace

void publishWeftMatrixABI(OpPassManager &pm) {
  pm.addPass(std::make_unique<PublishWeftMatrixABI>());
}

LogicalResult verifyWeftMatrix(ModuleOp m, const TargetProfile &p,
                               bool callable) {
  using namespace intentdsl::wefthost;
  auto fn = *m.getOps<func::FuncOp>().begin();
  auto prog = cast<MatrixProgramOp>(fn.front().front());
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
      m.walk([&](Operation *op) {
         if (isa<AddressOp>(op)) {
           auto bits = op->getAttrOfType<IntegerAttr>("index_bits");
           if (!bits || (bits.getInt() != 32 && bits.getInt() != 64)) {
             op->emitError("weft_host.address requires i32 or i64 index_bits");
             return WalkResult::interrupt();
           }
           if (bits.getInt() == 32 &&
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
    llvm::SmallVector<char> expected;
    llvm::raw_svector_ostream os(expected);
    if (auto err = describeWeftMatrixPackage(fn, prog, os))
      return fn.emitError() << llvm::toString(std::move(err)), failure();
    auto pkg = m->getAttrOfType<StringAttr>("weft_host.package");
    if (!pkg || pkg.getValue() != StringRef(expected.data(), expected.size()))
      return fn.emitError("weft_host.package disagrees with verified matrix ABI"),
             failure();
  }
  return success();
}
} // namespace CI_UNIT_NAMESPACE
