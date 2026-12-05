#include "intentdsl/levels/execution/cpu/ir/HostBuilder.h"
#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"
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
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include <algorithm>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
using intentdsl::wefthost::formatWeftAbiDtype;
using intentdsl::wefthost::formatWeftCarrier;
using intentdsl::wefthost::makeWeftConstAttr;
using intentdsl::wefthost::parseWeftScalar;
using intentdsl::wefthost::WeftType;
using intentdsl::wefthost::WeftTypeKind;

TerminalPrinter weftMatrixPrinter();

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

enum class CoordTag {
  Zero,
  G,
  C,
  CTile,
  R,
  Src,
  Dest,
  DestDivMult,
  DestModMult,
  Batch,
  Chunk,
  ChunkTimesK,
  Head,
};

struct AddrTerm {
  CoordTag coord;
  int64_t stride;
};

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
  SmallVector<AddrTerm> addrTerms;
  SmallVector<int64_t> panelStrides;
  bool writes = false;
  bool isRoutedTempOut = false;
  int64_t routedTempBytes = 0;
};

struct EpilogueItem {
  enum Kind { Bias, Convert } kind;
  unsigned biasSlot = 0;
  Type targetType;
};

Type elemScalarType(MLIRContext *ctx, Type t) {
  if (auto sh = dyn_cast<ShapedType>(t))
    t = sh.getElementType();
  if (t.isBF16() || t.isF16() || t.isF32() || t.isF64())
    return t;
  if (t.isInteger(8))
    return IntegerType::get(ctx, 8);
  return IntegerType::get(ctx, 32);
}

Operation *makeOp(OpBuilder &b, Location loc, StringRef name,
                  ValueRange operands = {}, TypeRange types = {},
                  ArrayRef<NamedAttribute> attrs = {}) {
  OperationState s(loc, ("weft_host." + name).str());
  s.addOperands(operands);
  s.addTypes(types);
  s.addAttributes(attrs);
  return b.create(s);
}

struct TaskBuilder {
  OpBuilder &b;
  Location loc;

  Value idx(int64_t n) {
    Type ty = b.getIndexType();
    return makeOp(b, loc, "task_const", {}, {ty},
                  {b.getNamedAttr("value", IntegerAttr::get(ty, n))})
        ->getResult(0);
  }

  Value lit(StringRef n, Type ty) {
    return makeOp(
               b, loc, "task_const", {}, {ty},
               {b.getNamedAttr("value",
                               makeWeftConstAttr(b.getContext(), n, ty))})
        ->getResult(0);
  }

  Value newVal(Value scalar, Type valType) {
    return makeOp(b, loc, "task_new", {scalar}, {valType})->getResult(0);
  }

  Value bin(StringRef kind, Value lhs, Value rhs, Type resType) {
    return makeOp(b, loc, "task_binary", {lhs, rhs}, {resType},
                  {b.getNamedAttr("kind", b.getStringAttr(kind))})
        ->getResult(0);
  }

  Value cmp(StringRef pred, Value lhs, Value rhs, Type resType) {
    return makeOp(b, loc, "task_compare", {lhs, rhs}, {resType},
                  {b.getNamedAttr("predicate", b.getStringAttr(pred))})
        ->getResult(0);
  }

  Value castOp(StringRef opKind, Value in, Type dstType) {
    if (opKind == "cast" && in.getType() == dstType)
      return in;
    return makeOp(b, loc, "task_cast", {in}, {dstType},
                  {b.getNamedAttr("op_kind", b.getStringAttr(opKind))})
        ->getResult(0);
  }

  Value sliceSlot(Value viewArg, const WeftTypeSpec &spec,
                  ArrayRef<std::optional<Value>> coords, bool admit) {
    MLIRContext *ctx = b.getContext();
    WeftTypeSpec sub{spec.elemTy, {}, {}};
    SmallVector<Attribute> selAttrs;
    SmallVector<Value> args{viewArg};
    for (auto [dimIdx, c] : llvm::enumerate(coords)) {
      if (!c.has_value()) {
        selAttrs.push_back(b.getStringAttr("all"));
        sub.dims.push_back(spec.dims[dimIdx]);
        sub.axes.push_back(spec.axes[dimIdx]);
      } else {
        selAttrs.push_back(b.getStringAttr("index"));
        args.push_back(*c);
      }
    }
    WeftType slTy = sub.sliceType(ctx);
    Type vlTy = sub.valueType(ctx);
    Type resTy = admit ? vlTy : Type(slTy);
    return makeOp(b, loc, "task_slice", args, {resTy},
                  {b.getNamedAttr("selectors", b.getArrayAttr(selAttrs)),
                   b.getNamedAttr("slice_type", TypeAttr::get(slTy)),
                   b.getNamedAttr("admit", b.getBoolAttr(admit))})
        ->getResult(0);
  }

  void commit(Value val, Value slice) {
    makeOp(b, loc, "task_commit", {val, slice});
  }
};
} // namespace

llvm::Error describeWeftMatrixPackage(func::FuncOp fn, Operation &prog,
                                      llvm::raw_pwrite_stream &out) {
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi)
    return abi.takeError();
  auto tile = prog.getAttrOfType<DenseI64ArrayAttr>("tile");
  auto slotTypes = prog.getAttrOfType<ArrayAttr>("slot_types");
  auto slotWrites = prog.getAttrOfType<ArrayAttr>("slot_writes");
  auto ranksAttr = prog.getAttrOfType<DenseI64ArrayAttr>("task_ranks");
  auto contigAttr = prog.getAttrOfType<DenseI64ArrayAttr>("contiguous_slots");

  llvm::json::Array slots, ranks, compact;
  for (auto [tyA, wrA] : llvm::zip(slotTypes, slotWrites)) {
    auto wt = cast<WeftType>(cast<TypeAttr>(tyA).getValue());
    std::string dt = formatWeftAbiDtype(wt.getElementType());
    bool wr = cast<BoolAttr>(wrA).getValue();
    slots.push_back(llvm::json::Object{{"dtype", dt},
                                       {"direction", wr ? "Out" : "In"},
                                       {"encoding", "dense." + dt}});
  }
  for (int64_t r : ranksAttr.asArrayRef())
    ranks.push_back(r);
  for (int64_t c : contigAttr.asArrayRef())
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
  out << llvm::json::Value(std::move(pkg));
  return llvm::Error::success();
}

LogicalResult lowerWeftMatrix(func::FuncOp fn, const RecordFields &record) {
  MLIRContext *ctx = fn.getContext();
  auto *task = intentdsl::cpu::findMatrixTask(fn);
  if (!task)
    return failure();
  auto &domain = task->getRegion(0).front().front();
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
  bool usesBrgemm = domain.hasAttr("cpu.brgemm");
  bool allowSubnormalFtz = intentdsl::kir::permitsBf16Dot(&dot);

  int64_t M = extents[0], N = extents[1], K = extents[2], G = extents[3];
  int64_t mr = tile[0], nr = tile[1];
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

  SmallVector<Operation *> allocOps, prepOps, releaseOps;
  for (auto &op : fn.front()) {
    auto n = op.getName().getStringRef();
    if (n == "cpu.alloc_buffer")
      allocOps.push_back(&op);
    else if (n == "cpu.prepare_panels")
      prepOps.push_back(&op);
    else if (n == "cpu.release_buffer")
      releaseOps.push_back(&op);
  }

  Value dstArg = domain.getOperand(0);
  int dstRank = cast<MemRefType>(dstArg.getType()).getRank();
  int64_t offsetsSlot = -1, offsetsStride = 0;
  int64_t routesSlot = -1, routesStride = 0, multiplicity = 1;
  bool grouped = false;
  if (Value offsets = intentdsl::kir::contractOffsets(dot)) {
    grouped = true;
    offsetsSlot = slotOf(offsets);
    offsetsStride = argStrides(offsetsSlot)[0];
  }
  if (Value routes = intentdsl::kir::contractRoutes(dot)) {
    routesSlot = slotOf(routes);
    routesStride = argStrides(routesSlot)[0];
    multiplicity = argShape(slotOf(dstArg))[1];
  }

  auto shape = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.panel_extents");
  int64_t rowsDim = shape[0], cols = shape[1] < 0 ? -2 : shape[1];
  bool isPack32 = packing == "vnni-pack32-panels";

  Type f32Ty = Float32Type::get(ctx);

  SmallVector<SlotSpec, 8> slots;
  auto addArgSlot = [&](Value v, Type overrideElem, SmallVector<int64_t> dims,
                        SmallVector<int64_t> axes, ArrayRef<CoordTag> coordTags,
                        ArrayRef<int> panelAxes, bool isWrite = false) {
    unsigned s = slotOf(v);
    auto st = argStrides(s);
    SmallVector<AddrTerm> terms;
    for (auto [ax, tag] : llvm::enumerate(coordTags))
      if (tag != CoordTag::Zero)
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
      int ak = dot.getAttrOfType<IntegerAttr>("lhs_k").getInt();
      int bk = dot.getAttrOfType<IntegerAttr>("rhs_k").getInt();
      int ab = dot.getAttrOfType<IntegerAttr>("lhs_batch").getInt();
      int bb = dot.getAttrOfType<IntegerAttr>("rhs_batch").getInt();

      auto buildContractInput = [&](Value v, int kAx, int bAx, bool isLhs) {
        int rank = cast<MemRefType>(v.getType()).getRank();
        SmallVector<CoordTag> tags(rank, CoordTag::Zero);
        int freeAx = 0;
        while (freeAx == kAx || freeAx == bAx)
          ++freeAx;
        tags[freeAx] = isLhs ? CoordTag::Src : CoordTag::C;
        if (bAx >= 0)
          tags[bAx] = CoordTag::G;
        addArgSlot(v, {},
                   isLhs ? SmallVector<int64_t>{rowsDim, K}
                         : SmallVector<int64_t>{K, cols},
                   isLhs ? SmallVector<int64_t>{1, 3}
                         : SmallVector<int64_t>{3, 2},
                   tags,
                   isLhs ? ArrayRef<int>{freeAx, kAx}
                         : ArrayRef<int>{kAx, freeAx});
      };
      buildContractInput(dot.getOperand(0), ak, ab, true);
      buildContractInput(dot.getOperand(1), bk, bb, false);

      int64_t ncCount = nr > 0 ? (N + nr - 1) / nr : 0;
      if (routed) {
        slots[0].baseKind = BaseKind::Members;
        slots[0].addrTerms = {{CoordTag::R, K}};
        slots[0].panelStrides = {K, 1};
        if (packing == "f32-panels-per-call")
          slots[0].t.elemTy = f32Ty;
      } else if (packing == "f32-panels-per-call") {
        int64_t lhsStride = intentdsl::cpu::paddedLhsPanelStride(K);
        slots[0].t.elemTy = f32Ty;
        slots[0].baseKind = BaseKind::Left;
        slots[0].addrTerms =
            ab < 0 ? SmallVector<AddrTerm>{{CoordTag::Src, lhsStride}}
                   : SmallVector<AddrTerm>{{CoordTag::G, M * lhsStride},
                                           {CoordTag::Src, lhsStride}};
        slots[0].panelStrides = {lhsStride, 1};
      }

      if (packing == "rhs-panels-per-call" || packing == "f32-panels-per-call") {
        if (packing == "f32-panels-per-call")
          slots[1].t.elemTy = f32Ty;
        slots[1].baseKind = BaseKind::Rhs;
        slots[1].addrTerms.clear();
        if (bb >= 0)
          slots[1].addrTerms.push_back({CoordTag::G, ncCount * K * nr});
        slots[1].addrTerms.push_back({CoordTag::CTile, K * nr});
        slots[1].panelStrides = {nr, 1};
      } else if (isPack32) {
        int64_t kBlk = slots[0].t.elemTy.isInteger(8) ? 4 : 2;
        int64_t kb = K / kBlk;
        int64_t kPad = kb * kBlk;
        int64_t lhsRowSt = slots[0].panelStrides[0];
        slots[0].t.dims = {rowsDim, kb, kBlk};
        slots[0].t.axes = {1, 3, 4};
        slots[0].panelStrides = {lhsRowSt, kBlk, 1};

        slots[1].t.dims = {kb, cols, kBlk};
        slots[1].t.axes = {3, 2, 4};
        slots[1].baseKind = BaseKind::Rhs;
        slots[1].addrTerms.clear();
        if (bb >= 0)
          slots[1].addrTerms.push_back({CoordTag::G, ncCount * kPad * nr});
        slots[1].addrTerms.push_back({CoordTag::CTile, kPad * nr});
        slots[1].panelStrides = {nr * kBlk, kBlk, 1};
      }
    } else if (kind == "window_contract") {
      addArgSlot(dot.getOperand(0), {}, {rowsDim, K}, {1, 3},
                 {CoordTag::Batch, CoordTag::ChunkTimesK, CoordTag::Head,
                  CoordTag::Src},
                 {3, 1});
      Type element = dot.getRegion(0).front().back().getOperand(0).getType();
      slots.push_back({{element, {K, cols}, {3, 2}},
                       BaseKind::Rhs,
                       0,
                       0,
                       {{CoordTag::G, K * N}, {CoordTag::C, 1}},
                       {N, 1},
                       false,
                       false,
                       0});
      if (packing == "mapped-f32-panels") {
        slots[0].t.elemTy = slots[1].t.elemTy = f32Ty;
        slots[0].baseKind = BaseKind::Left;
        slots[0].addrTerms = {{CoordTag::G, M * K}, {CoordTag::Src, K}};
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
                       {{CoordTag::Src, K}},
                       {K, 1},
                       false,
                       false,
                       0});
      slots.push_back({{f32Ty, {K, cols}, {3, 2}},
                       BaseKind::Rhs,
                       0,
                       0,
                       {{CoordTag::CTile, K * nr}},
                       {nr, 1},
                       false,
                       false,
                       0});
    } else if (kind == "scaled_contract") {
      slots.push_back({{f32Ty, {rowsDim, K}, {1, 3}},
                       BaseKind::Left,
                       0,
                       0,
                       {{CoordTag::Src, K}},
                       {K, 1},
                       false,
                       false,
                       0});
      slots.push_back({{f32Ty, {K, cols}, {3, 2}},
                       BaseKind::Rhs,
                       0,
                       0,
                       {{CoordTag::C, 1}},
                       {N, 1},
                       false,
                       false,
                       0});
    } else {
      return dot.emitError("unsupported contraction kind in exits/weft: ")
             << kind;
    }
  }

  SmallVector<EpilogueItem> epilogue;
  for (auto &op : domain.getRegion(0).front()) {
    auto n = op.getName().stripDialect();
    if (n == "add_columns") {
      unsigned bIdx = slots.size();
      if (dstRank == 1)
        addArgSlot(op.getOperand(1), {}, {rowsDim}, {1}, {CoordTag::Dest}, {0});
      else
        addArgSlot(op.getOperand(1), {}, {cols}, {2}, {CoordTag::C}, {0});
      epilogue.push_back({EpilogueItem::Bias, bIdx, {}});
    } else if (n == "convert_matrix") {
      Type toT = elemScalarType(
          ctx, cast<ShapedType>(op.getResult(0).getType()).getElementType());
      epilogue.push_back({EpilogueItem::Convert, 0, toT});
    }
  }

  if (kind == "window_contract") {
    addArgSlot(dstArg, {}, {rowsDim, cols}, {1, 2},
               {CoordTag::Batch, CoordTag::Chunk, CoordTag::Head,
                CoordTag::Dest, CoordTag::C},
               {3, 4}, true);
  } else if (routed) {
    int64_t dstBytes =
        cast<MemRefType>(dstArg.getType()).getElementTypeBitWidth() / 8;
    Type dstElem = parseWeftScalar(ctx, argDtype(slotOf(dstArg)));
    slots.push_back({{dstElem, {-1, cols}, {1, 2}},
                     BaseKind::RoutedOut,
                     0,
                     0,
                     {},
                     {nr, 1},
                     true,
                     true,
                     mr * nr * dstBytes});
  } else if (dstRank == 1) {
    addArgSlot(dstArg, {}, {rowsDim}, {1}, {CoordTag::Dest}, {0}, true);
  } else if (dstRank == 2) {
    addArgSlot(dstArg, {}, {rowsDim, cols}, {1, 2}, {CoordTag::Dest, CoordTag::C},
               {0, 1}, true);
  } else {
    addArgSlot(dstArg, {}, {rowsDim, cols}, {1, 2},
               {CoordTag::G, CoordTag::Dest, CoordTag::C}, {1, 2}, true);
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

  OperationState progState(loc, "weft_host.matrix_program");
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

  OperationState tkState(loc, "weft_host.task_kernel");
  tkState.addAttribute("sym", FlatSymbolRefAttr::get(ctx, "matrix_panel"));
  tkState.addAttribute("view_types", b.getArrayAttr(viewTypes));
  tkState.addAttribute("arg_writes", b.getArrayAttr(argWrites));
  tkState.addAttribute("strided_slots", b.getDenseI64ArrayAttr(stridedSlots));
  Block &tkBb = tkState.addRegion()->emplaceBlock();
  SmallVector<Value> viewArgs;
  for (size_t i = 0; i < slots.size(); ++i)
    viewArgs.push_back(tkBb.addArgument(slots[i].t.viewType(ctx), loc));
  Value symR = tkBb.addArgument(b.getIndexType(), loc);
  Value symC = tkBb.addArgument(b.getIndexType(), loc);
  tkBb.addArgument(WeftType::getRootDomain(ctx), loc);
  b.create(tkState);
  makeOp(b, loc, "end");

  b.setInsertionPointToEnd(&tkBb);
  TaskBuilder tb{b, loc};
  Type i1Ty = b.getI1Type();
  Type i32Ty = b.getI32Type();
  auto emitDimAssume = [&](Value sym, StringRef pred, int64_t boundVal) {
    Value cst = tb.idx(boundVal);
    Value cond = tb.cmp(pred, sym, cst, i1Ty);
    makeOp(b, loc, "task_assume", {cond});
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
                           std::optional<Value> biasCoord) -> Value {
    WeftTypeSpec curSpec{
        accElem, SmallVector<int64_t>(outDims.begin(), outDims.end()),
        SmallVector<int64_t>(outAxes.begin(), outAxes.end())};
    Value cur = acc;
    for (auto &step : epilogue) {
      if (step.kind == EpilogueItem::Bias) {
        SmallVector<std::optional<Value>> bCoords;
        if (biasCoord.has_value())
          bCoords.push_back(biasCoord);
        else
          bCoords.push_back(std::nullopt);
        Value bv = tb.sliceSlot(viewArgs[step.biasSlot],
                                slots[step.biasSlot].t, bCoords, true);
        cur = tb.bin("add", cur, bv, cur.getType());
      } else {
        curSpec.elemTy = step.targetType;
        cur = tb.castOp("cast", cur, curSpec.valueType(ctx));
      }
    }
    return cur;
  };

  if (emptyRed) {
    bool isInt =
        kind == "contract" && argDtype(slotOf(dot.getOperand(0))) == "i8";
    Type accElem = isInt ? i32Ty : f32Ty;
    Value z = tb.idx(0), one = tb.idx(1);
    OperationState rFor(loc, "weft_host.task_for");
    rFor.addOperands({z, symR, one});
    Block &rBb = rFor.addRegion()->emplaceBlock();
    Value rIv = rBb.addArgument(b.getIndexType(), loc);
    b.create(rFor);
    b.setInsertionPointToEnd(&rBb);
    Value initVal = tb.lit(isInt ? "0" : "0.0", accElem);
    if (slots.back().t.dims.size() == 2) {
      OperationState cFor(loc, "weft_host.task_for");
      cFor.addOperands({z, symC, one});
      Block &cBb = cFor.addRegion()->emplaceBlock();
      Value cIv = cBb.addArgument(b.getIndexType(), loc);
      b.create(cFor);
      b.setInsertionPointToEnd(&cBb);
      Value outVal = applyEpilogue(initVal, accElem, {}, {}, cIv);
      tb.commit(outVal, tb.sliceSlot(viewArgs.back(), slots.back().t,
                                     {rIv, cIv}, false));
      makeOp(b, loc, "task_yield");
      b.setInsertionPointToEnd(&rBb);
    } else {
      Value outVal = applyEpilogue(initVal, accElem, {}, {}, rIv);
      tb.commit(outVal,
                tb.sliceSlot(viewArgs.back(), slots.back().t, {rIv}, false));
    }
    makeOp(b, loc, "task_yield");
    b.setInsertionPointToEnd(&tkBb);
  } else {
    bool isInt = slots[0].t.elemTy.isInteger(8);
    Type accElem = isInt ? i32Ty : f32Ty;
    if (domain.hasAttr("cpu.tile_product")) {
      SmallVector<std::optional<Value>> aSel(slots[0].t.dims.size(),
                                             std::nullopt);
      SmallVector<std::optional<Value>> bSel(slots[1].t.dims.size(),
                                             std::nullopt);
      Value va = tb.sliceSlot(viewArgs[0], slots[0].t, aSel, true);
      Value vb = tb.sliceSlot(viewArgs[1], slots[1].t, bSel, true);
      if (!usesBrgemm && !isPack32 &&
          (slots[0].t.elemTy.isBF16() || slots[0].t.elemTy.isInteger(8))) {
        va = tb.castOp(
            "cast", va,
            WeftTypeSpec{accElem, slots[0].t.dims, slots[0].t.axes}.valueType(
                ctx));
        vb = tb.castOp(
            "cast", vb,
            WeftTypeSpec{accElem, slots[1].t.dims, slots[1].t.axes}.valueType(
                ctx));
      }
      SmallVector<int64_t> overAxes = isPack32 ? SmallVector<int64_t>{3, 4}
                                               : SmallVector<int64_t>{3};
      int64_t outRowDim = slots.back().t.dims[0];
      int64_t outColDim = slots.back().t.dims[1];
      Type accValTy =
          WeftTypeSpec{accElem, {outRowDim, outColDim}, {1, 2}}.valueType(ctx);
      std::string reqEngine = usesBrgemm ? shortImpl.str() : "auto";
      bool emitFtz = shortImpl == "onednn-brgemm-bf16";
      if (emitFtz && !allowSubnormalFtz)
        return dot.emitError(
            "BF16 BRGeMM requires input and output FTZ permission");
      Value accVal =
          makeOp(b, loc, "task_contract", {va, vb}, {accValTy},
                 {b.getNamedAttr("kind", b.getStringAttr("outer_contract")),
                  b.getNamedAttr("over", b.getDenseI64ArrayAttr(overAxes)),
                  b.getNamedAttr("acc_type", TypeAttr::get(accElem)),
                  b.getNamedAttr("engine", b.getStringAttr(reqEngine)),
                  b.getNamedAttr("allow_subnormal_ftz", b.getBoolAttr(emitFtz)),
                  implNamedAttr})
              ->getResult(0);
      Value outVal = applyEpilogue(accVal, accElem, {outRowDim, outColDim},
                                   {1, 2}, std::nullopt);
      tb.commit(outVal, tb.sliceSlot(viewArgs.back(), slots.back().t,
                                     {std::nullopt, std::nullopt}, false));
    } else {
      // RVV register-bounded 1D vector FMA/MAC loop for bf16/f16/i8
      Value z = tb.idx(0), one = tb.idx(1), endK = tb.idx(K);
      int64_t outColDim = slots.back().t.dims[1];
      Type vecTy = WeftTypeSpec{accElem, {outColDim}, {2}}.valueType(ctx);
      int64_t regRows =
          ((slots[0].t.elemTy.isF32() || slots[0].t.elemTy.isInteger(8)) &&
           !grouped && M % 2 == 0 && outColDim > 0)
              ? std::min<int64_t>(mr, 2)
              : 1;
      Value stepR = tb.idx(regRows);

      OperationState rFor(loc, "weft_host.task_for");
      rFor.addOperands({z, symR, stepR});
      Block &rBb = rFor.addRegion()->emplaceBlock();
      Value rIv = rBb.addArgument(b.getIndexType(), loc);
      b.create(rFor);
      b.setInsertionPointToEnd(&rBb);

      Value initVec = tb.newVal(tb.lit(isInt ? "0" : "0.0", accElem), vecTy);
      SmallVector<Value> rowCoords{rIv}, initArgs;
      for (int64_t m = 0; m < regRows; ++m) {
        if (m > 0)
          rowCoords.push_back(tb.bin("add", rIv, tb.idx(m), b.getIndexType()));
        initArgs.push_back(initVec);
      }

      OperationState kFor(loc, "weft_host.task_for");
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

      Value bSlice =
          tb.sliceSlot(viewArgs[1], slots[1].t, {kIv, std::nullopt}, true);
      Value bWide = tb.castOp("cast", bSlice, vecTy);
      SmallVector<Value> yielded;
      for (int64_t m = 0; m < regRows; ++m) {
        Value aSlice =
            tb.sliceSlot(viewArgs[0], slots[0].t, {rowCoords[m], kIv}, true);
        Value aWide = tb.castOp("cast", aSlice, accElem);
        Value nextP =
            makeOp(b, loc, "task_contract", {pCarries[m], bWide, aWide},
                   {vecTy},
                   {b.getNamedAttr("kind", b.getStringAttr("fma")),
                    b.getNamedAttr("over", b.getDenseI64ArrayAttr({})),
                    b.getNamedAttr("acc_type", TypeAttr::get(accElem)),
                    b.getNamedAttr("engine", b.getStringAttr("auto")),
                    b.getNamedAttr("allow_subnormal_ftz", b.getBoolAttr(false)),
                    implNamedAttr})
                ->getResult(0);
        yielded.push_back(nextP);
      }
      makeOp(b, loc, "task_yield", yielded);

      b.setInsertionPointToEnd(&rBb);
      for (int64_t m = 0; m < regRows; ++m) {
        Value rowOut = applyEpilogue(kLoopOp->getResult(m), accElem,
                                     {outColDim}, {2}, std::nullopt);
        tb.commit(rowOut,
                  tb.sliceSlot(viewArgs.back(), slots.back().t,
                               {rowCoords[m], std::nullopt}, false));
      }
      makeOp(b, loc, "task_yield");
      b.setInsertionPointToEnd(&tkBb);
    }
  }
  makeOp(b, loc, "end");

  // ---------------- Region 1: Host ("host.c") ----------------
  Block &hostTop = prog->getRegion(1).emplaceBlock();
  b.setInsertionPointToEnd(&hostTop);

  bool needsWidening = packing == "mapped-right-per-call" || packing == "mapped-f32-panels" ||
                       packing == "f32-panels-per-call";
  bool usesBf16Math = needsWidening && argDtype(slotOf(dot.getOperand(0))) == "bf16";
  bool usesF16Math = needsWidening && argDtype(slotOf(dot.getOperand(0))) == "f16";
  bool usesMx8Math = (packing == "decoded-f32-per-call");
  bool usesU16PackTranspose = false;
  SmallVector<Attribute, 4> quantFormatAttrs;
  for (Operation *pop : prepOps) {
    StringRef pk = pop->getAttrOfType<StringAttr>("kind").getValue();
    if (pk == "widen-lhs-f32") {
      std::string dt = argDtype(slotOf(pop->getOperand(0)));
      if (dt == "bf16")
        usesBf16Math = true;
      else if (dt == "f16")
        usesF16Math = true;
    } else if (pk == "pack-rhs-panels" && pop->hasAttr("cpu.transpose_panel")) {
      usesU16PackTranspose |= cast<MemRefType>(pop->getOperand(0).getType())
                                  .getElementTypeBitWidth() == 16;
    }
    if (auto fmt = pop->getAttrOfType<StringAttr>("format")) {
      if (!llvm::is_contained(quantFormatAttrs, Attribute(fmt)))
        quantFormatAttrs.push_back(fmt);
    }
  }

  SmallVector<Attribute> hostArgTypeAttrs;
  for (auto arg : fn.getArguments())
    hostArgTypeAttrs.push_back(TypeAttr::get(arg.getType()));

  OperationState hfnState(loc, "weft_host.host_fn");
  hfnState.addAttribute("arg_types", b.getArrayAttr(hostArgTypeAttrs));
  hfnState.addAttribute("extents", extents);
  hfnState.addAttribute("tile", tile);
  hfnState.addAttribute("uses_bf16_math", b.getBoolAttr(usesBf16Math));
  if (dot.walk([](arith::MinimumFOp) { return WalkResult::interrupt(); }).wasInterrupted())
    hfnState.addAttribute("uses_minimumf", b.getUnitAttr());
  hfnState.addAttribute("uses_f16_math", b.getBoolAttr(usesF16Math));
  hfnState.addAttribute("uses_mx8_math", b.getBoolAttr(usesMx8Math));
  hfnState.addAttribute("uses_u16_pack_transpose",
                        b.getBoolAttr(usesU16PackTranspose));
  if (!quantFormatAttrs.empty())
    hfnState.addAttribute("quant_formats", b.getArrayAttr(quantFormatAttrs));
  Block &hBb = hfnState.addRegion()->emplaceBlock();
  b.create(hfnState);
  makeOp(b, loc, "end");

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
  makeOp(b, loc, "end");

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
    return host.region(
        "host_omp_parallel", ops,
        {b.getNamedAttr("has_num_threads", b.getBoolAttr(bool(numThreads))),
         b.getNamedAttr("has_if_cond", b.getBoolAttr(bool(ifCond))),
         b.getNamedAttr("release_hw_ctx", b.getBoolAttr(releaseHwCtx))},
        false);
  };
  auto makeHostOmpFor = [&](Value lb, Value ub, Value step, bool parallel,
                            bool simd, bool x86Simd, Value ifCond,
                            StringRef schedule = "static",
                            Value numThreads = {},
                            bool nowait = false) -> Block * {
    SmallVector<Value, 5> ops{lb, ub, step};
    bool hasNt = parallel && bool(numThreads);
    bool hasIc = bool(ifCond);
    if (hasNt)
      ops.push_back(numThreads);
    if (hasIc)
      ops.push_back(ifCond);
    SmallVector<NamedAttribute, 10> attrs{
        b.getNamedAttr("parallel", b.getBoolAttr(parallel)),
        b.getNamedAttr("x86_simd", b.getBoolAttr(x86Simd)),
        b.getNamedAttr("has_num_threads", b.getBoolAttr(hasNt)),
        b.getNamedAttr("has_if_cond", b.getBoolAttr(hasIc)),
        b.getNamedAttr("has_or_reduction", b.getBoolAttr(false))};
    return host.workshare(ops, simd, nowait && !parallel && !simd, schedule, attrs);
  };
  auto emitDef = [&](Value inVal, int64_t maxBound,
                     bool isMut = false) -> Value {
    if (!isMut) {
      Operation *def = inVal.getDefiningOp();
      auto mutAttr =
          def && def->getName().getStringRef() == "weft_host.host_def_i64"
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
    return makeOp(b, loc, "host_def_i64", {inVal}, {b.getIndexType()}, attrs)
        ->getResult(0);
  };
  auto emitAssign = [&](Value dst, Value val) {
    makeOp(b, loc, "host_assign", {dst, val});
  };
  auto emitGuardContinue = [&](Value cond) {
    makeOp(b, loc, "host_guard_continue", {cond});
  };
  auto emitGuardStatus = [&]() {
    Value bad =
        makeOp(b, loc, "host_status_nonzero", {}, {i1Ty})->getResult(0);
    emitGuardContinue(bad);
  };

  Operation *tlsLhsPrep = nullptr, *tlsRhsPrep = nullptr;
  for (Operation *pop : prepOps) {
    StringRef pk = pop->getAttrOfType<StringAttr>("kind").getValue();
    if (pk == "widen-lhs-f32")
      tlsLhsPrep = pop;
    else if (pk == "widen-pack-rhs-f32")
      tlsRhsPrep = pop;
  }
  int64_t mbStatic = mr > 0 ? (M + mr - 1) / mr : 0;
  int64_t ncStatic = nr > 0 ? (N + nr - 1) / nr : 0;
  int64_t jobsStatic = G * mbStatic * ncStatic;
  auto stream = domain.getAttrOfType<IntegerAttr>("cpu.stream_panel_group");
  bool useTlsPanelStream = bool(stream);
  int64_t tlsCg = stream ? stream.getInt() : 0;

  host.enter(&hBb);
  Value z0 = host.index(0), c1 = host.index(1);
  Value M_v = host.index(M), N_v = host.index(N), K_v = host.index(K), G_v = host.index(G);
  Value mr_v = host.index(mr), nr_v = host.index(nr);
  Value mb_v = host.index(mbStatic), nc_v = host.index(ncStatic),
        jobs_v = host.index(jobsStatic);

  llvm::DenseMap<Value, std::pair<Value, int64_t>> hostBufs;
  Value leftBuf, rhsBuf, membersBuf;
  SmallVector<Value> activeHeapPtrs;
  SmallVector<int64_t> activeHeapSlots;
  for (Operation *aop : allocOps) {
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
        host.allocate(host.index(count), elemTy, wsSlot, place, elemBytes, count,
                  activeHeapPtrs, activeHeapSlots);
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

  bool fuseHostParallel =
      !useTlsPanelStream && !prepOps.empty() &&
      llvm::all_of(prepOps, [](Operation *pop) {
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
    Value parIf =
        workEnough ? host.cmp(arith::CmpIPredicate::sgt, workersVal, c1) : Value{};
    if (!workEnough)
      parIf = b.create<arith::ConstantIntOp>(loc, 0, 1);
    teamRootBb = makeHostOmpParallel(workersVal, parIf, usesBrgemm);
  }

  for (auto [popIdx, pop] : llvm::enumerate(prepOps)) {
    if (useTlsPanelStream)
      continue;
    bool hasNextPrep = fuseHostParallel && (popIdx + 1 < prepOps.size());
    OpBuilder::InsertionGuard prepGuard(b);
    host.enter(teamRootBb);
    StringRef pk = pop->getAttrOfType<StringAttr>("kind").getValue();
    Value dstBuf = hostBufs.lookup(pop->getOperands().back()).first;
    SmallVector<int64_t> opSlots;
    for (Value v : pop->getOperands().drop_back())
      opSlots.push_back(slotOf(v));

    if (pk.starts_with("map-window-rhs-")) {
      auto outSh = argShape(slotOf(dstArg));
      int64_t H = std::max<int64_t>(1, outSh[2]);
      int64_t chunks = std::max<int64_t>(1, outSh[1]);
      int64_t hg = pop->getAttrOfType<IntegerAttr>("head_group").getInt();
      auto idxVal = [&](unsigned idx, ArrayRef<Value> coords) -> Value {
        auto st = argStrides(opSlots[idx]);
        Value acc = z0;
        for (auto [ax, cv] : llvm::enumerate(coords))
          if (st[ax] != 0)
            acc = host.add(acc, host.mul(cv, host.index(st[ax])));
        return acc;
      };
      Value gIf = G > 1 ? host.cmp(arith::CmpIPredicate::sgt, workersVal, c1)
                        : b.create<arith::ConstantIntOp>(loc, 0, 1);
      Block *gBb =
          makeHostOmpFor(z0, G_v, c1, true, false, false, gIf, "static",
                         workersVal);
      host.enter(gBb);
      Value gIv = gBb->getArgument(0);
      Value headV = host.rem(gIv, host.index(H));
      Value chunkV = host.rem(host.div(gIv, host.index(H)), host.index(chunks));
      Value batchV = host.div(host.div(gIv, host.index(H)), host.index(chunks));
      Value groupV = host.div(headV, host.index(hg));

      auto &srcBb = pop->getRegion(0).front();
      Type inputElement = srcBb.getArgument(0).getType();
      Operation *term = srcBb.getTerminator();
      auto kCut = intentdsl::cpu::panelMapCut(*pop);
      bool canFissionK = !kCut.empty();

      Value ld3 = host.load(
          hostArgs[opSlots[2]],
          idxVal(2, {batchV, headV, chunkV, host.index(K - 1)}), f32Ty,
          srcBb.getArgument(3).getType());
      Type dstElemTy = pk == "map-window-rhs-f32" ? f32Ty : term->getOperand(0).getType();
      auto projected = [&](Value v) -> Value {
        if (dstElemTy.isF32() && v.getType().isF16())
          return b.create<arith::ExtFOp>(loc, dstElemTy, v);
        return v;
      };
      if (canFissionK) {
        SmallVector<Value, 4> wkBufs;
        for (size_t ci = 0; ci < kCut.size(); ++ci)
          wkBufs.push_back(host.allocate(K_v, f32Ty, 3, "stack", 4, K));
        {
          Block *k1Bb = host.loop(z0, K_v, c1);
          host.enter(k1Bb);
          Value kIv = k1Bb->getArgument(0);
          IRMapping map1;
          Value ld1 = host.load(hostArgs[opSlots[1]],
                                   idxVal(1, {batchV, headV, chunkV, kIv}),
                                   f32Ty, srcBb.getArgument(1).getType());
          Value ld2 = host.load(hostArgs[opSlots[2]],
                                   idxVal(2, {batchV, headV, chunkV, kIv}),
                                   f32Ty, srcBb.getArgument(2).getType());
          map1.map(srcBb.getArgument(1), ld1);
          map1.map(srcBb.getArgument(2), ld2);
          map1.map(srcBb.getArgument(3), ld3);
          for (auto &mop : srcBb.without_terminator())
            if (!mop.hasAttr("cpu.panel_column"))
              b.clone(mop, map1);
          for (size_t ci = 0; ci < kCut.size(); ++ci) {
            makeOp(b, loc, "host_panel_yield",
                   {map1.lookup(kCut[ci]), wkBufs[ci], kIv}, {},
                   {b.getNamedAttr("dst_type", TypeAttr::get(f32Ty)),
                    b.getNamedAttr("widen_bf16", b.getBoolAttr(false))});
          }
        }
        host.enter(gBb);
        Block *k2Bb = host.loop(z0, K_v, c1);
        host.enter(k2Bb);
        Value kIv = k2Bb->getArgument(0);
        IRMapping map2;
        map2.map(srcBb.getArgument(3), ld3);
        for (size_t ci = 0; ci < kCut.size(); ++ci) {
          Value wkVal = host.load(wkBufs[ci], kIv, f32Ty, kCut[ci].getType());
          map2.map(kCut[ci], wkVal);
        }
        Block *nBb = makeHostOmpFor(z0, N_v, c1, false, true, false, Value{});
        host.enter(nBb);
        Value nIv = nBb->getArgument(0);
        Value ld0 = host.load(
            hostArgs[opSlots[0]],
            idxVal(0, {batchV, host.add(host.mul(chunkV, K_v), kIv), groupV, nIv}),
            inputElement, inputElement);
        map2.map(srcBb.getArgument(0), ld0);
        for (auto &mop : srcBb.without_terminator())
          if (mop.hasAttr("cpu.panel_column"))
            b.clone(mop, map2);
        Value outIdx = host.add(host.mul(host.add(host.mul(gIv, K_v), kIv), N_v), nIv);
        makeOp(b, loc, "host_panel_yield",
               {projected(map2.lookup(term->getOperand(0))), dstBuf, outIdx}, {},
               {b.getNamedAttr("dst_type", TypeAttr::get(dstElemTy)),
                b.getNamedAttr("widen_bf16",
                               b.getBoolAttr(dstElemTy.isF32() && term->getOperand(0).getType().isBF16()))});
      } else {
        Block *kBb = host.loop(z0, K_v, c1);
        host.enter(kBb);
        Value kIv = kBb->getArgument(0);
        IRMapping mapping;
        Value ld1 = host.load(hostArgs[opSlots[1]],
                                 idxVal(1, {batchV, headV, chunkV, kIv}),
                                 f32Ty, srcBb.getArgument(1).getType());
        Value ld2 = host.load(hostArgs[opSlots[2]],
                                 idxVal(2, {batchV, headV, chunkV, kIv}),
                                 f32Ty, srcBb.getArgument(2).getType());
        mapping.map(srcBb.getArgument(1), ld1);
        mapping.map(srcBb.getArgument(2), ld2);
        mapping.map(srcBb.getArgument(3), ld3);
        for (auto &mop : srcBb.without_terminator())
          if (!mop.hasAttr("cpu.panel_column"))
            b.clone(mop, mapping);
        Block *nBb = makeHostOmpFor(z0, N_v, c1, false, true, false, Value{});
        host.enter(nBb);
        Value nIv = nBb->getArgument(0);
        Value ld0 = host.load(
            hostArgs[opSlots[0]],
            idxVal(0, {batchV, host.add(host.mul(chunkV, K_v), kIv), groupV, nIv}),
            inputElement, inputElement);
        mapping.map(srcBb.getArgument(0), ld0);
        for (auto &mop : srcBb.without_terminator())
          if (mop.hasAttr("cpu.panel_column"))
            b.clone(mop, mapping);
        Value outIdx = host.add(host.mul(host.add(host.mul(gIv, K_v), kIv), N_v), nIv);
        makeOp(b, loc, "host_panel_yield",
               {projected(mapping.lookup(term->getOperand(0))), dstBuf, outIdx}, {},
               {b.getNamedAttr("dst_type", TypeAttr::get(dstElemTy)),
                b.getNamedAttr("widen_bf16",
                               b.getBoolAttr(dstElemTy.isF32() && term->getOperand(0).getType().isBF16()))});
      }
    } else if (pk == "widen-window-lhs") {
      auto outSh = argShape(slotOf(dstArg));
      int64_t H = std::max<int64_t>(1, outSh[2]);
      int64_t chunks = std::max<int64_t>(1, outSh[1]);
      auto st = argStrides(opSlots[0]);
      Value gIf = host.cmp(arith::CmpIPredicate::sgt, G_v, c1);
      Block *gBb = makeHostOmpFor(z0, G_v, c1, true, false, false, gIf,
                                  "static", workersVal);
      host.enter(gBb);
      Value gIv = gBb->getArgument(0);
      Value batchV = host.div(host.div(gIv, host.index(H)), host.index(chunks));
      Value chunkV = host.rem(host.div(gIv, host.index(H)), host.index(chunks));
      Value headV = host.rem(gIv, host.index(H));
      Block *mBb = host.loop(z0, M_v, c1);
      host.enter(mBb);
      Value mIv = mBb->getArgument(0);
      Block *kBb = host.loop(z0, K_v, c1);
      host.enter(kBb);
      Value kIv = kBb->getArgument(0);
      Value dstIdx = host.add(host.mul(host.add(host.mul(gIv, M_v), mIv), K_v), kIv);
      Value srcIdx =
          host.add(host.add(host.add(host.mul(batchV, host.index(st[0])),
                         host.mul(host.add(host.mul(chunkV, K_v), kIv), host.index(st[1]))),
                    host.mul(headV, host.index(st[2]))),
               host.mul(mIv, host.index(st[3])));
      auto dt = argDtype(opSlots[0]);
      host.element(dt == "bf16" ? "expand_bf" : dt == "f16" ? "expand_f16" : "assign",
                     dstBuf, dstIdx, f32Ty, hostArgs[opSlots[0]], srcIdx, dt == "f32" ? f32Ty : u16Ty, 4);
    } else if (intentdsl::cpu::hasPanelLoop(pk)) {
      bool vnni = pk == "pack-vnni";
      SmallVector<Value> bounds = {Value{}, z0, c1, M_v, N_v, K_v, nr_v, nc_v};
      if (vnni) {
        int64_t word = pop->getAttrOfType<IntegerAttr>("k_block").getInt();
        bounds.push_back(host.index(llvm::alignTo(K, word)));
        bounds.push_back(host.index(K / word * word));
        bounds.push_back(host.index(word));
      }
      int64_t count =
          pop->getAttrOfType<IntegerAttr>("cpu.pack_iterations").getInt();
      auto guard = fuseHostParallel
                       ? Value{}
                       : b.create<arith::ConstantIntOp>(
                              loc, pop->hasAttr("cpu.parallel_pack"), 1)
                             .getResult();
      Block *outer =
          makeHostOmpFor(z0, host.index(count), c1, !fuseHostParallel, false, false,
                         guard, "static", workersVal, hasNextPrep);
      host.enter(outer);
      bounds[0] = outer->getArgument(0);
      auto loop = [&](Value lo, Value hi, Value step, bool simd) {
        return simd ? makeHostOmpFor(lo, hi, step, false, true, true, Value{})
                    : host.loop(lo, hi, step);
      };
      auto transfer = [&](bool span, ValueRange operands,
                          ArrayRef<NamedAttribute> attrs) {
        makeOp(b, loc, span ? "host_span_op" : "host_elem_op", operands, {},
               attrs);
      };
      if (failed(intentdsl::cpu::lowerPanelLoop(
              b, *pop, hostArgs[opSlots[0]], dstBuf, bounds,
              {loop, [&](Value c) { return host.guard(c); },
               [&](Type t, bool ro, Value base, Value off) { return host.address(t, ro, base, off); }, transfer})))
        return failure();
    } else if (pk == "decode-mx8-lhs") {
      auto mx = intentdsl::kir::MX8Type::get(ctx).getLayout();
      auto stA = argStrides(opSlots[0]);
      auto stS = argStrides(opSlots[1]);
      Value rIf = M * K > 16384
                      ? host.cmp(arith::CmpIPredicate::sgt, workersVal, c1)
                      : b.create<arith::ConstantIntOp>(loc, 0, 1);
      Block *rBb = makeHostOmpFor(z0, M_v, c1, true, false, false, rIf,
                                  "static", workersVal);
      host.enter(rBb);
      Value rIv = rBb->getArgument(0);
      Value srcR =
          host.address(u8Ty, true, hostArgs[opSlots[0]], host.mul(rIv, host.index(stA[0])));
      Value scR =
          host.address(u8Ty, true, hostArgs[opSlots[1]], host.mul(rIv, host.index(stS[0])));
      Value dstR = host.address(f32Ty, false, dstBuf, host.mul(rIv, K_v));
      Block *gBb = host.loop(z0, host.index(K / mx.group), c1);
      host.enter(gBb);
      Value gIv = gBb->getArgument(0);
      Value factor =
          makeOp(b, loc, "host_mx8_scale", {scR, host.mul(gIv, host.index(stS[1]))},
                 {f32Ty})
              ->getResult(0);
      Value srcG = host.address(u8Ty, true, srcR, host.mul(gIv, host.index(stA[1])));
      Value dstG = host.address(f32Ty, false, dstR, host.mul(gIv, host.index(mx.group)));
      Block *tBb =
          makeHostOmpFor(z0, host.index(mx.group), c1, false, true, true, Value{});
      host.enter(tBb);
      Value tIv = tBb->getArgument(0);
      makeOp(b, loc, "host_elem_op",
             {dstG, tIv, srcG, host.mul(tIv, host.index(stA[2])), factor}, {},
             {b.getNamedAttr("op", b.getStringAttr("mx8_mul")),
              b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(4))});
    } else if (pk == "decode-mx8-rhs") {
      auto mx = intentdsl::kir::MX8Type::get(ctx).getLayout();
      auto stB = argStrides(opSlots[0]);
      auto stS = argStrides(opSlots[1]);
      int64_t colAx =
          pop->getAttrOfType<IntegerAttr>("scale_column_axis").getInt();
      Value gIf = N * K > 16384
                      ? host.cmp(arith::CmpIPredicate::sgt, workersVal, c1)
                      : b.create<arith::ConstantIntOp>(loc, 0, 1);
      Block *gBb = makeHostOmpFor(z0, host.index(K / mx.group), c1, true, false,
                                  false, gIf, "static", workersVal);
      host.enter(gBb);
      Value gIv = gBb->getArgument(0);
      Block *c0Bb = host.loop(z0, N_v, host.index(64));
      host.enter(c0Bb);
      Value c0Iv = c0Bb->getArgument(0);
      Value blkV = host.min(host.sub(N_v, c0Iv), host.index(64));
      Value scBlk = host.allocate(host.index(64), f32Ty, 3, "stack", 4, 64);
      Value scBase = host.address(u8Ty, true, hostArgs[opSlots[1]], z0);
      {
        Block *jcBb = host.loop(z0, blkV, c1);
        host.enter(jcBb);
        Value jcIv = jcBb->getArgument(0);
        Value scIdx =
            colAx == 0 ? host.add(host.mul(host.add(c0Iv, jcIv), host.index(stS[0])),
                              host.mul(gIv, host.index(stS[1])))
                       : host.add(host.mul(gIv, host.index(stS[0])),
                              host.mul(host.add(c0Iv, jcIv), host.index(stS[1])));
        makeOp(b, loc, "host_elem_op", {scBlk, jcIv, scBase, scIdx}, {},
               {b.getNamedAttr("op", b.getStringAttr("mx8_scale")),
                b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(4))});
      }
      host.enter(c0Bb);
      Block *tBb = host.loop(z0, host.index(mx.group), c1);
      host.enter(tBb);
      Value tIv = tBb->getArgument(0);
      Value srcGt = host.address(
          u8Ty, true, hostArgs[opSlots[0]],
          host.add(host.add(host.mul(gIv, host.index(stB[0])), host.mul(tIv, host.index(stB[1]))),
               host.mul(c0Iv, host.index(stB[2]))));
      Value dstGt = host.address(
          f32Ty, false, dstBuf,
          host.add(host.mul(host.add(host.mul(gIv, host.index(mx.group)), tIv), N_v), c0Iv));
      Block *jc2Bb = makeHostOmpFor(z0, blkV, c1, false, true, true, Value{});
      host.enter(jc2Bb);
      Value jc2Iv = jc2Bb->getArgument(0);
      Value scaleJc = host.load(scBlk, jc2Iv, f32Ty);
      makeOp(b, loc, "host_elem_op",
             {dstGt, jc2Iv, srcGt, host.mul(jc2Iv, host.index(stB[2])), scaleJc}, {},
             {b.getNamedAttr("op", b.getStringAttr("mx8_mul")),
              b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(4))});
    } else if (pk == "decode-quant-block-lhs") {
      auto stA = argStrides(opSlots[0]);
      auto stS = argStrides(opSlots[1]);
      std::string scDt = argDtype(opSlots[1]);
      int64_t scCode = scDt == "f16" ? 1 : (scDt == "bf16" ? 2 : 0);
      int64_t scBytes =
          scDt == "f32" ? 4 : (scDt == "f16" || scDt == "bf16" ? 2 : 1);
      Value rIf = fuseHostParallel
                      ? Value{}
                      : b.create<arith::ConstantIntOp>(
                            loc, M * K > 16384 ? 1 : 0, 1);
      Block *rBb = makeHostOmpFor(z0, M_v, c1, !fuseHostParallel, false, false,
                                  rIf, "static", workersVal, hasNextPrep);
      host.enter(rBb);
      Value rIv = rBb->getArgument(0);
      Value dstPtr = host.address(f32Ty, false, dstBuf, host.mul(rIv, K_v));
      Value srcPtr =
          host.address(u8Ty, true, hostArgs[opSlots[0]], host.mul(rIv, host.index(stA[0])));
      Value scPtr = host.address(u8Ty, true, hostArgs[opSlots[1]],
                            host.mul(rIv, host.index(stS[0] * scBytes)));
      host.span("decode_quant_block_lhs", {dstPtr, srcPtr, scPtr, K_v}, 4,
               {stA[1], stA[2], stS[1], scCode}, pop->getAttr("format"));
    } else if (pk == "decode-quant-block-rhs") {
      auto stB = argStrides(opSlots[0]);
      auto stS = argStrides(opSlots[1]);
      std::string scDt = argDtype(opSlots[1]);
      int64_t scCode = scDt == "f16" ? 1 : (scDt == "bf16" ? 2 : 0);
      int64_t colAx =
          pop->getAttrOfType<IntegerAttr>("scale_column_axis").getInt();
      Value pIf = fuseHostParallel
                      ? Value{}
                      : b.create<arith::ConstantIntOp>(
                            loc, ncStatic > 1 ? 1 : 0, 1);
      Block *pBb = makeHostOmpFor(z0, nc_v, c1, !fuseHostParallel, false, false,
                                  pIf, "static", workersVal, hasNextPrep);
      host.enter(pBb);
      Value pIv = pBb->getArgument(0);
      Value cV = host.mul(pIv, nr_v);
      Value validV = host.min(host.sub(N_v, cV), nr_v);
      Value dstPtr = host.address(f32Ty, false, dstBuf, host.mul(pIv, host.index(K * nr)));
      host.span("decode_quant_block_rhs",
               {dstPtr, hostArgs[opSlots[0]], hostArgs[opSlots[1]], cV, validV,
                nr_v, K_v},
               4, {stB[0], stB[1], stB[2], stS[0], stS[1], scCode, colAx},
               pop->getAttr("format"));
    } else if (pk == "gather-routed-lhs" ||
               pk == "gather-widen-routed-lhs-f32") {
      auto stA = argStrides(opSlots[0]);
      auto stO = argStrides(opSlots[1]);
      auto stR = argStrides(opSlots[2]);
      std::string dt = argDtype(opSlots[0]);
      int64_t ak = pop->getAttrOfType<IntegerAttr>("lhs_k").getInt();
      int64_t mult = pop->getAttrOfType<IntegerAttr>("multiplicity").getInt();
      bool wide = pk == "gather-widen-routed-lhs-f32";
      Value activeBegin = host.loadIndex(hostArgs[opSlots[1]], z0, i32Ty);
      Value activeEnd =
          host.loadIndex(hostArgs[opSlots[1]], host.index(G * stO[0]), i32Ty);
      Value rIf = host.cmp(arith::CmpIPredicate::sgt, activeEnd,
                       host.add(activeBegin, c1));
      Block *rBb = makeHostOmpFor(activeBegin, activeEnd, c1, true, false,
                                  false, rIf, "static", workersVal);
      host.enter(rBb);
      Value rIv = rBb->getArgument(0);
      Value routeDest =
          host.loadIndex(hostArgs[opSlots[2]], host.mul(rIv, host.index(stR[0])), i32Ty);
      Value srcV = host.div(routeDest, host.index(mult));
      if (wide) {
        Value fromPtr = host.address(u16Ty, true, hostArgs[opSlots[0]],
                                host.mul(srcV, host.index(stA[1 - ak])));
        Value toPtr = host.address(f32Ty, false, dstBuf, host.mul(rIv, K_v));
        Block *kBb = host.loop(z0, K_v, c1);
        host.enter(kBb);
        Value kIv = kBb->getArgument(0);
        host.element(dt == "bf16" ? "expand_bf" : "expand_f16", toPtr, kIv,
                       f32Ty, fromPtr, host.mul(kIv, host.index(stA[ak])), u16Ty, 4);
      } else {
        int64_t bytes =
            dt == "f32" || dt == "i32" ? 4 : dt == "i8" || dt == "u8" ? 1 : 2;
        Value fromPtr = host.address(u8Ty, true, hostArgs[opSlots[0]],
                                host.mul(srcV, host.index(stA[1 - ak] * bytes)));
        Value toPtr =
            host.address(u8Ty, false, dstBuf, host.mul(rIv, host.index(K * bytes)));
        if (stA[ak] == 1) {
          host.span("memcpy", {toPtr, fromPtr, K_v}, bytes);
        } else {
          Block *kBb = host.loop(z0, K_v, c1);
          host.enter(kBb);
          Value kIv = kBb->getArgument(0);
          host.copyElement(host.address(u8Ty, false, toPtr, host.mul(kIv, host.index(bytes))),
                         host.address(u8Ty, true, fromPtr,
                                 host.mul(kIv, host.index(stA[ak] * bytes))),
                         bytes);
        }
      }
    } else {
      return pop->emitError("unsupported Weft host preparation kind ") << pk;
    }
  }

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
    int64_t ldaPad = intentdsl::cpu::paddedLhsPanelStride(K);
    Value ntVal = host.min(nc_v, workersVal);
    tlsParBb = makeHostOmpParallel(
        ntVal, host.cmp(arith::CmpIPredicate::sgt, ntVal, c1), usesBrgemm);
    host.enter(tlsParBb);
    Value tid =
        makeOp(b, loc, "host_omp_tid", {}, {b.getIndexType()})->getResult(0);
    Value nth =
        makeOp(b, loc, "host_omp_nth", {}, {b.getIndexType()})->getResult(0);
    Value c0_t = host.div(host.mul(nc_v, tid), nth);
    Value c1_t = host.div(host.mul(nc_v, host.add(tid, c1)), nth);
    tlsBGrpBuf =
        host.allocate(host.index(tlsCg * K * nr), f32Ty, 1, "tls", 4, tlsCg * K * nr);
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
        Value outPtr = host.address(f32Ty, false, tlsBGrpBuf,
                               host.mul(host.sub(ciIv, cbIv), host.index(K * nr)));
        host.span(dtB == "bf16" ? "widen_transpose_bf16" : "widen_transpose_f16",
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
          host.element(dtB == "bf16" ? "expand_bf" : "expand_f16", outPtr,
                         jIv, f32Ty, srcPtr, host.mul(jIv, host.index(stB[bn])), u16Ty,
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
      Value aIn = host.address(u16Ty, true, hostArgs[lhsSlot],
                          host.mul(host.add(rW, rwIv), host.index(stA[am])));
      Value aOut = host.address(f32Ty, false, tlsATileBuf, host.mul(rwIv, host.index(ldaPad)));
      host.span(dtA == "bf16" ? "widen_bf16" : "widen_f16", {aOut, aIn, K_v}, 4);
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
        makeOp(b, loc, "host_omp_tid", {}, {b.getIndexType()})->getResult(0);
    Value nth =
        makeOp(b, loc, "host_omp_nth", {}, {b.getIndexType()})->getResult(0);
    Value can4 =
        host.bitAnd(host.cmp(arith::CmpIPredicate::eq, host.rem(nth, host.index(4)), z0),
             host.cmp(arith::CmpIPredicate::sge, nc_v, host.index(4)));
    Value can2 =
        host.bitAnd(host.cmp(arith::CmpIPredicate::eq, host.rem(nth, host.index(2)), z0),
             host.cmp(arith::CmpIPredicate::sge, nc_v, host.index(2)));
    Value tn = host.select(can4, host.index(4), host.select(can2, host.index(2), c1));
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
      ptBb = makeHostOmpFor(z0, jobs_v, c1, /*parallel=*/false,
                            /*simd=*/false, /*x86Simd=*/false, Value{},
                            "static", Value{}, /*nowait=*/true);
    } else {
      Value ntVal = host.min(jobs_v, workersVal);
      Block *parBb = makeHostOmpParallel(
          ntVal, host.cmp(arith::CmpIPredicate::sgt, ntVal, c1), usesBrgemm);
      host.enter(parBb);
      ptBb = makeHostOmpFor(z0, jobs_v, c1, /*parallel=*/false,
                            /*simd=*/false, /*x86Simd=*/false, Value{},
                            "static", Value{}, /*nowait=*/true);
    }
    host.enter(ptBb);
    Value jobIv = ptBb->getArgument(0);
    emitGuardStatus();
    Value perBatch = host.mul(nc_v, mb_v);
    vG = emitDef(perBatch ? host.div(jobIv, perBatch) : z0, extentHi(G));
    Value rem = host.rem(jobIv, perBatch);
    vC = emitDef(host.mul(host.div(rem, mb_v), nr_v), extentHi(N));
    vR = emitDef(host.mul(host.rem(rem, mb_v), mr_v), grouped ? -1 : extentHi(M),
                 grouped);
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
    Value offLo = host.loadIndex(hostArgs[offsetsSlot],
                                  host.mul(vG, host.index(offsetsStride)), i32Ty);
    emitAssign(vR, host.add(vR, offLo));
    Value offHi =
        host.loadIndex(hostArgs[offsetsSlot],
                        host.mul(host.add(vG, c1), host.index(offsetsStride)), i32Ty);
    emitAssign(vEnd, offHi);
    emitGuardContinue(host.cmp(arith::CmpIPredicate::sge, vR, vEnd));
  }
  Value vDest = vR, vSrc = vR;
  if (routed) {
    int64_t multBound = std::max<int64_t>(1, multiplicity);
    vDest = emitDef(host.loadIndex(hostArgs[routesSlot],
                                    host.mul(vR, host.index(routesStride)), i32Ty),
                    -1);
    vSrc = host.div(vDest, host.index(multBound));
  }
  Value vRows =
      emitDef(host.min(host.sub(vEnd, vR), mr_v), std::max<int64_t>(0, mr));
  Value vCols =
      emitDef(host.min(host.sub(N_v, vC), nr_v), std::max<int64_t>(0, nr));

  auto resolveCoord = [&](CoordTag tag) -> Value {
    switch (tag) {
    case CoordTag::Zero:
      return z0;
    case CoordTag::G:
      return vG;
    case CoordTag::C:
      return vC;
    case CoordTag::CTile:
      return host.div(vC, host.index(std::max<int64_t>(1, nr)));
    case CoordTag::R:
      return vR;
    case CoordTag::Src:
      return vSrc;
    case CoordTag::Dest:
      return vDest;
    case CoordTag::DestDivMult:
      return host.div(vDest, host.index(std::max<int64_t>(1, multiplicity)));
    case CoordTag::DestModMult:
      return host.rem(vDest, host.index(std::max<int64_t>(1, multiplicity)));
    case CoordTag::Batch:
      return vBatch;
    case CoordTag::Chunk:
      return vChunk;
    case CoordTag::ChunkTimesK:
      return host.mul(vChunk, K_v);
    case CoordTag::Head:
      return vHead;
    }
    return z0;
  };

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
          makeOp(b, loc, "host_view_ptr", {}, {b.getIndexType()},
                 {elemAttr, constAttr,
                  b.getNamedAttr("byte_offset",
                                 b.getI64IntegerAttr(sl.routedTempBytes)),
                  b.getNamedAttr("routed_temp", b.getUnitAttr())})
              ->getResult(0));
      continue;
    }
    if (useTlsPanelStream && i == 0) {
      slotPtrs.push_back(
          makeOp(b, loc, "host_view_ptr", {tlsATileBuf}, {b.getIndexType()},
                 {elemAttr, constAttr,
                  b.getNamedAttr("byte_offset", b.getI64IntegerAttr(0))})
              ->getResult(0));
      continue;
    }
    if (useTlsPanelStream && i == 1) {
      Value offVal =
          makeOp(b, loc, "address", {vCiLocal}, {b.getIndexType()},
                 {b.getNamedAttr("strides", b.getDenseI64ArrayAttr({K * nr})),
                  b.getNamedAttr("index_bits", b.getI32IntegerAttr(64))})
              ->getResult(0);
      slotPtrs.push_back(
          makeOp(b, loc, "host_view_ptr", {tlsBGrpBuf, offVal},
                 {b.getIndexType()},
                 {elemAttr, constAttr,
                  b.getNamedAttr("byte_offset", b.getI64IntegerAttr(0))})
              ->getResult(0));
      continue;
    }
    SmallVector<Value> addrCoords;
    SmallVector<int64_t> addrStrides;
    for (auto &term : sl.addrTerms) {
      addrCoords.push_back(resolveCoord(term.coord));
      addrStrides.push_back(term.stride);
    }
    SmallVector<Value, 2> ptrOps{resolveBase(sl)};
    if (!addrCoords.empty()) {
      Value offVal =
          makeOp(b, loc, "address", addrCoords, {b.getIndexType()},
                 {b.getNamedAttr("strides", b.getDenseI64ArrayAttr(addrStrides)),
                  b.getNamedAttr("index_bits", b.getI32IntegerAttr(64))})
              ->getResult(0);
      ptrOps.push_back(offVal);
    }
    slotPtrs.push_back(
        makeOp(b, loc, "host_view_ptr", ptrOps, {b.getIndexType()},
               {elemAttr, constAttr,
                b.getNamedAttr("byte_offset",
                               b.getI64IntegerAttr(sl.byteOffset))})
            ->getResult(0));
  }

  SmallVector<Value> callOps(slotPtrs.begin(), slotPtrs.end());
  callOps.push_back(vRows);
  callOps.push_back(vCols);
  makeOp(b, loc, "host_call_task", callOps, {},
         {b.getNamedAttr("strides", b.getDenseI64ArrayAttr(flatStrides))});

  if (routed) {
    int64_t dstBytes =
        cast<MemRefType>(dstArg.getType()).getElementTypeBitWidth() / 8;
    int64_t dstSlotIdx = slotOf(dstArg);
    Block *siBb = host.loop(z0, vRows, c1);
    host.enter(siBb);
    Value iIv = siBb->getArgument(0);
    Value dI = host.loadIndex(hostArgs[routesSlot],
                               host.mul(host.add(vR, iIv), host.index(routesStride)), i32Ty);
    Value outOff = host.mul(
        host.add(host.add(host.mul(host.div(dI, host.index(multiplicity)),
                       host.index(origDstStrides[0])),
                  host.mul(host.rem(dI, host.index(multiplicity)),
                       host.index(origDstStrides[1]))),
             host.mul(vC, host.index(origDstStrides[2]))),
        host.index(dstBytes));
    Value outPtr = host.address(u8Ty, false, hostArgs[dstSlotIdx], outOff);
    Value fromPtr =
        host.address(u8Ty, true, slotPtrs.back(), host.mul(iIv, host.index(nr * dstBytes)));
    if (origDstStrides[2] == 1) {
      host.span("memcpy", {outPtr, fromPtr, vCols}, dstBytes);
    } else {
      Block *sjBb = host.loop(z0, vCols, c1);
      host.enter(sjBb);
      Value jIv = sjBb->getArgument(0);
      host.copyElement(
          host.address(u8Ty, false, outPtr,
                  host.mul(jIv, host.index(origDstStrides[2] * dstBytes))),
          host.address(u8Ty, true, fromPtr, host.mul(jIv, host.index(dstBytes))), dstBytes);
    }
  }

  if (useTlsPanelStream && tlsParBb) {
    host.enter(tlsParBb);
    makeOp(b, loc, "host_free", {tlsATileBuf}, {},
           {b.getNamedAttr("ws_slot", b.getI64IntegerAttr(0))});
    makeOp(b, loc, "host_free", {tlsBGrpBuf}, {},
           {b.getNamedAttr("ws_slot", b.getI64IntegerAttr(1))});
  }

  host.enter(&hBb);
  for (Operation *rop : releaseOps) {
    auto it = hostBufs.find(rop->getOperand(0));
    if (it == hostBufs.end())
      continue;
    makeOp(b, loc, "host_free", {it->second.first}, {},
           {b.getNamedAttr("ws_slot", b.getI64IntegerAttr(it->second.second))});
  }

  SmallVector<Operation *> toErase;
  for (auto &op : fn.front())
    if (&op != prog && op.getName().getStringRef() != "func.return")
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
         fn.front().front().getName().getStringRef() ==
             "weft_host.matrix_program";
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
    auto &prog = fn.front().front();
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
  auto fn = *m.getOps<func::FuncOp>().begin();
  auto &prog = fn.front().front();
  if (prog.getNumRegions() != 2 || prog.getRegion(0).empty() ||
      prog.getRegion(1).empty())
    return prog.emitError("incomplete weft_host.matrix_program regions");

  auto progImpl = prog.getAttrOfType<FlatSymbolRefAttr>("implementation");
  auto usesBrg = prog.getAttrOfType<BoolAttr>("uses_brgemm");
  auto extents = prog.getAttrOfType<DenseI64ArrayAttr>("extents");
  if (!progImpl || !usesBrg || !extents || extents.size() != 4)
    return prog.emitError("missing matrix_program implementation or extents");
  if (auto err = p.checkImplementation(progImpl.getValue()))
    return prog.emitError() << llvm::toString(std::move(err)), failure();
  if (usesBrg.getValue() !=
      progImpl.getValue().starts_with("exits/weft::onednn-brgemm-"))
    return prog.emitError(
        "matrix_program uses_brgemm disagrees with bound implementation");

  bool sawContract = false;
  bool badWalk =
      m.walk([&](Operation *op) {
         auto name = op->getName().getStringRef();
         if (name == "weft_host.address") {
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
         } else if (name == "weft_host.task_contract") {
           sawContract = true;
           auto ciImpl = op->getAttrOfType<StringAttr>("ci.implementation");
           if (!ciImpl || ciImpl.getValue() != progImpl.getValue()) {
             op->emitError(
                 "task_contract ci.implementation disagrees with matrix_program");
             return WalkResult::interrupt();
           }
         } else if (name == "weft_host.host_omp_parallel" ||
                    name == "weft_host.host_omp_for" ||
                    name == "weft_host.host_for" ||
                    name == "weft_host.host_if") {
           if (op->getNumRegions() != 1 || op->getRegion(0).empty() ||
               op->getRegion(0).front().empty() ||
               op->getRegion(0).front().back().getName().getStringRef() !=
                   "weft_host.end") {
             op->emitError("incomplete Weft host control-flow region");
             return WalkResult::interrupt();
           }
         }
         return WalkResult::advance();
       }).wasInterrupted();
  if (badWalk)
    return failure();
  if (extents[2] > 0 && !sawContract)
    return prog.emitError(
        "non-empty matrix reduction requires a bound weft_host.task_contract");

  if (failed(weftMatrixPrinter().verify(m, p)))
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
