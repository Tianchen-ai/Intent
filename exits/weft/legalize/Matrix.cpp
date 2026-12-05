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
  bool boundWidening = record.grouped;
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
  bool usesBrgemm = shortImpl.starts_with("onednn-brgemm");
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

  int64_t rowsDim =
      (!grouped && !routed && M > 0 && mr > 0)
          ? (M <= mr ? M : (M % mr == 0 ? mr : -1))
          : -1;
  int64_t cols = N <= nr ? N : (N % nr == 0 ? nr : -2);
  bool isPack32 = (packing == "vnni-pack32-panels");
  if (isPack32 && (cols < 0 || cols % 16 != 0))
    cols = -2;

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
    int64_t staticCols = slots.back().t.dims[1];
    int64_t vecLanes = std::max<int64_t>(1, tile[3]);
    int64_t colGroups =
        staticCols > 0 ? (staticCols + vecLanes - 1) / vecLanes : 99;
    bool canUseOuterContract =
        (!boundWidening && (!isInt || usesBrgemm || isPack32)) ||
        (slots[0].t.elemTy.isF32() && slots.back().t.elemTy.isF32() &&
         staticCols > 0 && mr * colGroups <= 16);

    if (canUseOuterContract) {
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
    } else if (pk == "pack-rhs-panels") {
      unsigned s0 = slotOf(pop->getOperand(0));
      std::string dt = argDtype(s0);
      int64_t bytes =
          dt == "f32" || dt == "i32" ? 4 : dt == "i8" || dt == "u8" ? 1 : 2;
      auto st = argStrides(s0);
      int64_t bk = pop->getAttrOfType<IntegerAttr>("rhs_k").getInt();
      int64_t bb = pop->getAttrOfType<IntegerAttr>("rhs_batch").getInt();
      int64_t bn = 0;
      while (bn == bk || bn == bb)
        ++bn;
      if (bytes == 2 && st[bn] != 1 && st[bk] == 1)
        usesU16PackTranspose = true;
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

  auto enterBlock = [&](Block *bb) { b.setInsertionPoint(bb->getTerminator()); };
  auto hConst = [&](int64_t v) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, v);
  };
  auto hZeroF32 = [&]() -> Value {
    return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.0f));
  };
  auto hAdd = [&](Value x, Value y) -> Value {
    return b.create<arith::AddIOp>(loc, x, y);
  };
  auto hSub = [&](Value x, Value y) -> Value {
    return b.create<arith::SubIOp>(loc, x, y);
  };
  auto hMul = [&](Value x, Value y) -> Value {
    return b.create<arith::MulIOp>(loc, x, y);
  };
  auto hDiv = [&](Value x, Value y) -> Value {
    return b.create<arith::DivSIOp>(loc, x, y);
  };
  auto hRem = [&](Value x, Value y) -> Value {
    return b.create<arith::RemSIOp>(loc, x, y);
  };
  auto hMin = [&](Value x, Value y) -> Value {
    return b.create<arith::MinSIOp>(loc, x, y);
  };
  auto hCmp = [&](arith::CmpIPredicate p, Value x, Value y) -> Value {
    return b.create<arith::CmpIOp>(loc, p, x, y);
  };
  auto hSel = [&](Value c, Value t, Value f) -> Value {
    return b.create<arith::SelectOp>(loc, c, t, f);
  };
  auto hAnd = [&](Value x, Value y) -> Value {
    return b.create<arith::AndIOp>(loc, x, y);
  };
  auto hOr = [&](Value x, Value y) -> Value {
    return b.create<arith::OrIOp>(loc, x, y);
  };

  Type u8Ty = IntegerType::get(ctx, 8, IntegerType::Unsigned);
  Type u16Ty = IntegerType::get(ctx, 16, IntegerType::Unsigned);

  auto openHostRegion = [&](StringRef opName, ValueRange operands,
                            ArrayRef<NamedAttribute> attrs,
                            bool withIv) -> Block * {
    OperationState s(loc, ("weft_host." + opName).str());
    s.addOperands(operands);
    s.addAttributes(attrs);
    Block &bb = s.addRegion()->emplaceBlock();
    if (withIv)
      bb.addArgument(b.getIndexType(), loc);
    b.create(s);
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToEnd(&bb);
    makeOp(b, loc, "end");
    return &bb;
  };
  auto makeHostIf = [&](Value cond) -> Block * {
    return openHostRegion("host_if", {cond}, {}, false);
  };
  auto makeHostFor = [&](Value lb, Value ub, Value step) -> Block * {
    return openHostRegion("host_for", {lb, ub, step}, {}, true);
  };
  auto makeHostOmpParallel = [&](Value numThreads, Value ifCond,
                                 bool releaseHwCtx) -> Block * {
    SmallVector<Value, 2> ops;
    if (numThreads)
      ops.push_back(numThreads);
    if (ifCond)
      ops.push_back(ifCond);
    return openHostRegion(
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
        b.getNamedAttr("simd", b.getBoolAttr(simd)),
        b.getNamedAttr("x86_simd", b.getBoolAttr(x86Simd)),
        b.getNamedAttr("schedule", b.getStringAttr(schedule)),
        b.getNamedAttr("has_num_threads", b.getBoolAttr(hasNt)),
        b.getNamedAttr("has_if_cond", b.getBoolAttr(hasIc)),
        b.getNamedAttr("has_or_reduction", b.getBoolAttr(false))};
    if (nowait && !parallel && !simd)
      attrs.push_back(b.getNamedAttr("nowait", b.getBoolAttr(true)));
    return openHostRegion("host_omp_for", ops, attrs, true);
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
  auto emitPtr = [&](Type elemTy, bool isConst, Value base,
                     Value off) -> Value {
    return makeOp(b, loc, "host_ptr_offset", {base, off}, {b.getIndexType()},
                  {b.getNamedAttr("elem_type", TypeAttr::get(elemTy)),
                   b.getNamedAttr("is_const", b.getBoolAttr(isConst))})
        ->getResult(0);
  };
  auto emitHostLoad = [&](Value basePtr, Value idx, Type elemTy,
                          Type resTy = {}) -> Value {
    return makeOp(b, loc, "host_load_scalar", {basePtr, idx},
                  {resTy ? resTy : elemTy},
                  {b.getNamedAttr("elem_type", TypeAttr::get(elemTy))})
        ->getResult(0);
  };
  auto emitHostLoadIdx = [&](Value basePtr, Value idx, Type elemTy) -> Value {
    return emitHostLoad(basePtr, idx, elemTy, b.getIndexType());
  };
  auto emitSpan = [&](StringRef opKind, ValueRange args, int64_t eb,
                      ArrayRef<int64_t> params = {},
                      Attribute fmtAttr = {}) {
    SmallVector<NamedAttribute, 4> attrs{
        b.getNamedAttr("op", b.getStringAttr(opKind)),
        b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(eb))};
    if (!params.empty())
      attrs.push_back(
          b.getNamedAttr("params", b.getDenseI64ArrayAttr(params)));
    if (fmtAttr)
      attrs.push_back(b.getNamedAttr("format", fmtAttr));
    makeOp(b, loc, "host_span_op", args, {}, attrs);
  };
  auto emitElemAssign = [&](StringRef opKind, Value dstPtr, Value dstIdx,
                            Type dstTy, Value srcPtr, Value srcIdx, Type srcTy,
                            int64_t eb) {
    makeOp(b, loc, "host_elem_op", {dstPtr, dstIdx, srcPtr, srcIdx}, {},
           {b.getNamedAttr("op", b.getStringAttr(opKind)),
            b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(eb)),
            b.getNamedAttr("dst_type", TypeAttr::get(dstTy)),
            b.getNamedAttr("src_type", TypeAttr::get(srcTy))});
  };
  auto emitElemStoreVal = [&](Value dstPtr, Value dstIdx, Type dstTy,
                              Value val, int64_t eb) {
    makeOp(b, loc, "host_elem_op", {dstPtr, dstIdx, val}, {},
           {b.getNamedAttr("op", b.getStringAttr("assign")),
            b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(eb)),
            b.getNamedAttr("dst_type", TypeAttr::get(dstTy))});
  };
  auto emitElemMemcpy = [&](Value dstPtr, Value srcPtr, int64_t eb) {
    makeOp(b, loc, "host_elem_op", {dstPtr, srcPtr}, {},
           {b.getNamedAttr("op", b.getStringAttr("memcpy")),
            b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(eb))});
  };
  auto emitAlloc = [&](Value count, Type elemTy, int64_t wsSlot,
                       StringRef place, int64_t elemBytes,
                       std::optional<int64_t> staticCnt = std::nullopt,
                       ArrayRef<Value> cleanPtrs = {},
                       ArrayRef<int64_t> cleanSlots = {}) -> Value {
    SmallVector<NamedAttribute, 6> attrs{
        b.getNamedAttr("elem_type", TypeAttr::get(elemTy)),
        b.getNamedAttr("ws_slot", b.getI64IntegerAttr(wsSlot)),
        b.getNamedAttr("placement", b.getStringAttr(place)),
        b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(elemBytes))};
    if (staticCnt)
      attrs.push_back(
          b.getNamedAttr("static_count", b.getI64IntegerAttr(*staticCnt)));
    if (!cleanSlots.empty())
      attrs.push_back(
          b.getNamedAttr("cleanup_slots", b.getDenseI64ArrayAttr(cleanSlots)));
    SmallVector<Value> ops{count};
    ops.append(cleanPtrs.begin(), cleanPtrs.end());
    return makeOp(b, loc, "host_alloc", ops, {b.getIndexType()}, attrs)
        ->getResult(0);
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
  bool useTlsPanelStream = false;
  if (usesBrgemm && shortImpl == "onednn-brgemm-f32" &&
      packing == "f32-panels-per-call" && G == 1 && !grouped && !routed &&
      kind != "window_contract" && prepOps.size() == 2 && tlsLhsPrep &&
      tlsRhsPrep && ncStatic >= 8 && M * K >= 262144) {
    auto stA = argStrides(slotOf(tlsLhsPrep->getOperand(0)));
    int64_t ak = tlsLhsPrep->getAttrOfType<IntegerAttr>("lhs_k").getInt();
    std::string dtA = argDtype(slotOf(tlsLhsPrep->getOperand(0)));
    if (stA[ak] == 1 && (dtA == "f16" || dtA == "bf16"))
      useTlsPanelStream = true;
  }
  int64_t tlsCg =
      std::clamp<int64_t>(1310720 / std::max<int64_t>(1, K * nr * 4), 1, 4);

  enterBlock(&hBb);
  Value z0 = hConst(0), c1 = hConst(1);
  Value M_v = hConst(M), N_v = hConst(N), K_v = hConst(K), G_v = hConst(G);
  Value mr_v = hConst(mr), nr_v = hConst(nr);
  Value mb_v = hConst(mbStatic), nc_v = hConst(ncStatic),
        jobs_v = hConst(jobsStatic);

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
        emitAlloc(hConst(count), elemTy, wsSlot, place, elemBytes, count,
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
    enterBlock(&hBb);
    int64_t effG = G > 0 ? G : 1;
    bool workEnough = jobsStatic > 1 || effG * M * K >= 8192 ||
                      effG * ncStatic * K * nr >= 8192;
    Value parIf =
        workEnough ? hCmp(arith::CmpIPredicate::sgt, workersVal, c1) : Value{};
    if (!workEnough)
      parIf = b.create<arith::ConstantIntOp>(loc, 0, 1);
    teamRootBb = makeHostOmpParallel(workersVal, parIf, usesBrgemm);
  }

  for (auto [popIdx, pop] : llvm::enumerate(prepOps)) {
    if (useTlsPanelStream)
      continue;
    bool hasNextPrep = fuseHostParallel && (popIdx + 1 < prepOps.size());
    OpBuilder::InsertionGuard prepGuard(b);
    enterBlock(teamRootBb);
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
            acc = hAdd(acc, hMul(cv, hConst(st[ax])));
        return acc;
      };
      Value gIf = G > 1 ? hCmp(arith::CmpIPredicate::sgt, workersVal, c1)
                        : b.create<arith::ConstantIntOp>(loc, 0, 1);
      Block *gBb =
          makeHostOmpFor(z0, G_v, c1, true, false, false, gIf, "static",
                         workersVal);
      enterBlock(gBb);
      Value gIv = gBb->getArgument(0);
      Value headV = hRem(gIv, hConst(H));
      Value chunkV = hRem(hDiv(gIv, hConst(H)), hConst(chunks));
      Value batchV = hDiv(hDiv(gIv, hConst(H)), hConst(chunks));
      Value groupV = hDiv(headV, hConst(hg));

      auto &srcBb = pop->getRegion(0).front();
      Type inputElement = srcBb.getArgument(0).getType();
      Operation *term = srcBb.getTerminator();
      llvm::DenseSet<Value> dependsOnCol{srcBb.getArgument(0)};
      bool hasStage1Transcendental = false;
      for (auto &mop : srcBb.without_terminator()) {
        if (llvm::any_of(mop.getOperands(),
                         [&](Value v) { return dependsOnCol.contains(v); })) {
          dependsOnCol.insert(mop.getResult(0));
        } else {
          auto mn = mop.getName().getStringRef();
          if (mn == "math.exp" || mn == "math.exp2" || mn == "math.log")
            hasStage1Transcendental = true;
        }
      }
      SmallVector<Value, 4> kCut;
      bool canFissionK = hasStage1Transcendental && K > 0 && K <= 512;
      if (canFissionK) {
        auto maybeAddCut = [&](Value v) {
          bool usedInStage2 =
              (!dependsOnCol.contains(term->getOperand(0)) &&
               term->getOperand(0) == v) ||
              llvm::any_of(v.getUsers(), [&](Operation *u) {
                return u == term ||
                       (u->getNumResults() == 1 &&
                        dependsOnCol.contains(u->getResult(0)));
              });
          if (!usedInStage2)
            return;
          if (!v.getType().isF32()) {
            canFissionK = false;
            return;
          }
          if (!llvm::is_contained(kCut, v))
            kCut.push_back(v);
        };
        maybeAddCut(srcBb.getArgument(1));
        maybeAddCut(srcBb.getArgument(2));
        for (auto &mop : srcBb.without_terminator())
          if (!dependsOnCol.contains(mop.getResult(0)))
            maybeAddCut(mop.getResult(0));
        if (kCut.empty() || kCut.size() > 4)
          canFissionK = false;
      }

      Value ld3 = emitHostLoad(
          hostArgs[opSlots[2]],
          idxVal(2, {batchV, headV, chunkV, hConst(K - 1)}), f32Ty,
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
          wkBufs.push_back(emitAlloc(K_v, f32Ty, 3, "stack", 4, K));
        {
          Block *k1Bb = makeHostFor(z0, K_v, c1);
          enterBlock(k1Bb);
          Value kIv = k1Bb->getArgument(0);
          IRMapping map1;
          Value ld1 = emitHostLoad(hostArgs[opSlots[1]],
                                   idxVal(1, {batchV, headV, chunkV, kIv}),
                                   f32Ty, srcBb.getArgument(1).getType());
          Value ld2 = emitHostLoad(hostArgs[opSlots[2]],
                                   idxVal(2, {batchV, headV, chunkV, kIv}),
                                   f32Ty, srcBb.getArgument(2).getType());
          map1.map(srcBb.getArgument(1), ld1);
          map1.map(srcBb.getArgument(2), ld2);
          map1.map(srcBb.getArgument(3), ld3);
          for (auto &mop : srcBb.without_terminator())
            if (!dependsOnCol.contains(mop.getResult(0)))
              b.clone(mop, map1);
          for (size_t ci = 0; ci < kCut.size(); ++ci) {
            makeOp(b, loc, "host_panel_yield",
                   {map1.lookup(kCut[ci]), wkBufs[ci], kIv}, {},
                   {b.getNamedAttr("dst_type", TypeAttr::get(f32Ty)),
                    b.getNamedAttr("widen_bf16", b.getBoolAttr(false))});
          }
        }
        enterBlock(gBb);
        Block *k2Bb = makeHostFor(z0, K_v, c1);
        enterBlock(k2Bb);
        Value kIv = k2Bb->getArgument(0);
        IRMapping map2;
        map2.map(srcBb.getArgument(3), ld3);
        for (size_t ci = 0; ci < kCut.size(); ++ci) {
          Value wkVal = emitHostLoad(wkBufs[ci], kIv, f32Ty, kCut[ci].getType());
          map2.map(kCut[ci], wkVal);
        }
        Block *nBb = makeHostOmpFor(z0, N_v, c1, false, true, false, Value{});
        enterBlock(nBb);
        Value nIv = nBb->getArgument(0);
        Value ld0 = emitHostLoad(
            hostArgs[opSlots[0]],
            idxVal(0, {batchV, hAdd(hMul(chunkV, K_v), kIv), groupV, nIv}),
            inputElement, inputElement);
        map2.map(srcBb.getArgument(0), ld0);
        for (auto &mop : srcBb.without_terminator())
          if (dependsOnCol.contains(mop.getResult(0)))
            b.clone(mop, map2);
        Value outIdx = hAdd(hMul(hAdd(hMul(gIv, K_v), kIv), N_v), nIv);
        makeOp(b, loc, "host_panel_yield",
               {projected(map2.lookup(term->getOperand(0))), dstBuf, outIdx}, {},
               {b.getNamedAttr("dst_type", TypeAttr::get(dstElemTy)),
                b.getNamedAttr("widen_bf16",
                               b.getBoolAttr(dstElemTy.isF32() && term->getOperand(0).getType().isBF16()))});
      } else {
        Block *kBb = makeHostFor(z0, K_v, c1);
        enterBlock(kBb);
        Value kIv = kBb->getArgument(0);
        IRMapping mapping;
        Value ld1 = emitHostLoad(hostArgs[opSlots[1]],
                                 idxVal(1, {batchV, headV, chunkV, kIv}),
                                 f32Ty, srcBb.getArgument(1).getType());
        Value ld2 = emitHostLoad(hostArgs[opSlots[2]],
                                 idxVal(2, {batchV, headV, chunkV, kIv}),
                                 f32Ty, srcBb.getArgument(2).getType());
        mapping.map(srcBb.getArgument(1), ld1);
        mapping.map(srcBb.getArgument(2), ld2);
        mapping.map(srcBb.getArgument(3), ld3);
        for (auto &mop : srcBb.without_terminator())
          if (!dependsOnCol.contains(mop.getResult(0)))
            b.clone(mop, mapping);
        Block *nBb = makeHostOmpFor(z0, N_v, c1, false, true, false, Value{});
        enterBlock(nBb);
        Value nIv = nBb->getArgument(0);
        Value ld0 = emitHostLoad(
            hostArgs[opSlots[0]],
            idxVal(0, {batchV, hAdd(hMul(chunkV, K_v), kIv), groupV, nIv}),
            inputElement, inputElement);
        mapping.map(srcBb.getArgument(0), ld0);
        for (auto &mop : srcBb.without_terminator())
          if (dependsOnCol.contains(mop.getResult(0)))
            b.clone(mop, mapping);
        Value outIdx = hAdd(hMul(hAdd(hMul(gIv, K_v), kIv), N_v), nIv);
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
      Value gIf = hCmp(arith::CmpIPredicate::sgt, G_v, c1);
      Block *gBb = makeHostOmpFor(z0, G_v, c1, true, false, false, gIf,
                                  "static", workersVal);
      enterBlock(gBb);
      Value gIv = gBb->getArgument(0);
      Value batchV = hDiv(hDiv(gIv, hConst(H)), hConst(chunks));
      Value chunkV = hRem(hDiv(gIv, hConst(H)), hConst(chunks));
      Value headV = hRem(gIv, hConst(H));
      Block *mBb = makeHostFor(z0, M_v, c1);
      enterBlock(mBb);
      Value mIv = mBb->getArgument(0);
      Block *kBb = makeHostFor(z0, K_v, c1);
      enterBlock(kBb);
      Value kIv = kBb->getArgument(0);
      Value dstIdx = hAdd(hMul(hAdd(hMul(gIv, M_v), mIv), K_v), kIv);
      Value srcIdx =
          hAdd(hAdd(hAdd(hMul(batchV, hConst(st[0])),
                         hMul(hAdd(hMul(chunkV, K_v), kIv), hConst(st[1]))),
                    hMul(headV, hConst(st[2]))),
               hMul(mIv, hConst(st[3])));
      auto dt = argDtype(opSlots[0]);
      emitElemAssign(dt == "bf16" ? "expand_bf" : dt == "f16" ? "expand_f16" : "assign",
                     dstBuf, dstIdx, f32Ty, hostArgs[opSlots[0]], srcIdx, dt == "f32" ? f32Ty : u16Ty, 4);
    } else if (pk == "widen-lhs-f32") {
      auto st = argStrides(opSlots[0]);
      std::string dt = argDtype(opSlots[0]);
      int64_t ak = pop->getAttrOfType<IntegerAttr>("lhs_k").getInt();
      int64_t ab = pop->getAttrOfType<IntegerAttr>("lhs_batch").getInt();
      int64_t am = 0;
      while (am == ak || am == ab)
        ++am;
      int64_t banks = ab < 0 ? 1 : G;
      Value rIf = fuseHostParallel
                      ? Value{}
                      : b.create<arith::ConstantIntOp>(
                            loc, (banks * M * K >= 16384 && banks * M >= 2) ? 1 : 0,
                            1);
      Block *rBb = makeHostOmpFor(z0, hConst(banks * M), c1, !fuseHostParallel,
                                  false, false, rIf, "static", workersVal,
                                  hasNextPrep);
      enterBlock(rBb);
      Value rowIv = rBb->getArgument(0);
      Value gV = M ? hDiv(rowIv, M_v) : z0;
      Value mV = M ? hRem(rowIv, M_v) : z0;
      int64_t rowStride = K;
      if (auto rs = pop->getAttrOfType<IntegerAttr>("row_stride"))
        rowStride = rs.getInt();
      Value outPtr =
          emitPtr(f32Ty, false, dstBuf, hMul(rowIv, hConst(rowStride)));
      Value baseOff = hAdd(hMul(gV, hConst(ab < 0 ? 0 : st[ab])),
                           hMul(mV, hConst(st[am])));
      if (dt == "f32") {
        Value srcPtr = emitPtr(f32Ty, true, hostArgs[opSlots[0]], baseOff);
        if (st[ak] == 1) {
          emitSpan("memcpy", {outPtr, srcPtr, K_v}, 4);
        } else {
          Block *kBb = makeHostFor(z0, K_v, c1);
          enterBlock(kBb);
          Value kIv = kBb->getArgument(0);
          emitElemAssign("assign", outPtr, kIv, f32Ty, srcPtr,
                         hMul(kIv, hConst(st[ak])), f32Ty, 4);
        }
      } else {
        Value srcPtr = emitPtr(u16Ty, true, hostArgs[opSlots[0]], baseOff);
        if (st[ak] == 1) {
          emitSpan(dt == "bf16" ? "widen_bf16" : "widen_f16",
                   {outPtr, srcPtr, K_v}, 4);
        } else {
          Block *kBb = makeHostFor(z0, K_v, c1);
          enterBlock(kBb);
          Value kIv = kBb->getArgument(0);
          emitElemAssign(dt == "bf16" ? "expand_bf" : "expand_f16", outPtr, kIv,
                         f32Ty, srcPtr, hMul(kIv, hConst(st[ak])), u16Ty, 4);
        }
      }
    } else if (pk == "widen-pack-rhs-f32") {
      auto st = argStrides(opSlots[0]);
      std::string dt = argDtype(opSlots[0]);
      int64_t bk = pop->getAttrOfType<IntegerAttr>("rhs_k").getInt();
      int64_t bb = pop->getAttrOfType<IntegerAttr>("rhs_batch").getInt();
      int64_t bn = 0;
      while (bn == bk || bn == bb)
        ++bn;
      int64_t banks = bb < 0 ? 1 : G;
      Value pIf = fuseHostParallel
                      ? Value{}
                      : b.create<arith::ConstantIntOp>(
                            loc,
                            (banks * ncStatic * K * nr >= 16384 &&
                             banks * ncStatic >= 2)
                                ? 1
                                : 0,
                            1);
      Block *pBb = makeHostOmpFor(z0, hConst(banks * ncStatic), c1,
                                  !fuseHostParallel, false, false, pIf,
                                  "static", workersVal, hasNextPrep);
      enterBlock(pBb);
      Value pIv = pBb->getArgument(0);
      Value gV = ncStatic ? hDiv(pIv, nc_v) : z0;
      Value cV = ncStatic ? hMul(hRem(pIv, nc_v), nr_v) : z0;
      Value validV = hMin(hSub(N_v, cV), nr_v);
      if (st[bn] != 1 && st[bk] == 1) {
        Value srcPtr = emitPtr(
            u16Ty, true, hostArgs[opSlots[0]],
            hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])),
                 hMul(cV, hConst(st[bn]))));
        Value outPtr = emitPtr(f32Ty, false, dstBuf, hMul(pIv, hConst(K * nr)));
        emitSpan(dt == "bf16" ? "widen_transpose_bf16" : "widen_transpose_f16",
                 {outPtr, srcPtr, K_v, validV, nr_v, hConst(st[bn])}, 4);
      } else {
        Block *kBb = makeHostFor(z0, K_v, c1);
        enterBlock(kBb);
        Value kIv = kBb->getArgument(0);
        Value srcPtr = emitPtr(
            u16Ty, true, hostArgs[opSlots[0]],
            hAdd(hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])),
                      hMul(kIv, hConst(st[bk]))),
                 hMul(cV, hConst(st[bn]))));
        Value outPtr = emitPtr(f32Ty, false, dstBuf,
                               hMul(hAdd(hMul(pIv, K_v), kIv), nr_v));
        if (st[bn] == 1) {
          emitSpan(dt == "bf16" ? "widen_bf16" : "widen_f16",
                   {outPtr, srcPtr, validV}, 4);
        } else {
          Block *jBb = makeHostFor(z0, validV, c1);
          enterBlock(jBb);
          Value jIv = jBb->getArgument(0);
          emitElemAssign(dt == "bf16" ? "expand_bf" : "expand_f16", outPtr, jIv,
                         f32Ty, srcPtr, hMul(jIv, hConst(st[bn])), u16Ty, 4);
          enterBlock(kBb);
        }
        Block *zBb = makeHostFor(validV, nr_v, c1);
        enterBlock(zBb);
        Value jIv = zBb->getArgument(0);
        emitElemStoreVal(outPtr, jIv, f32Ty, hZeroF32(), 4);
      }
    } else if (pk == "pack-rhs-panels") {
      auto st = argStrides(opSlots[0]);
      std::string dt = argDtype(opSlots[0]);
      int64_t bytes =
          dt == "f32" || dt == "i32" ? 4 : dt == "i8" || dt == "u8" ? 1 : 2;
      int64_t bk = pop->getAttrOfType<IntegerAttr>("rhs_k").getInt();
      int64_t bb = pop->getAttrOfType<IntegerAttr>("rhs_batch").getInt();
      int64_t bn = 0;
      while (bn == bk || bn == bb)
        ++bn;
      int64_t banks = bb < 0 ? 1 : G;
      Value pIf = fuseHostParallel
                      ? Value{}
                      : b.create<arith::ConstantIntOp>(
                            loc,
                            (banks * ncStatic * K * nr >= 16384 &&
                             banks * ncStatic >= 2)
                                ? 1
                                : 0,
                            1);
      Block *pBb = makeHostOmpFor(z0, hConst(banks * ncStatic), c1,
                                  !fuseHostParallel, false, false, pIf,
                                  "static", workersVal, hasNextPrep);
      enterBlock(pBb);
      Value pIv = pBb->getArgument(0);
      Value gV = ncStatic ? hDiv(pIv, nc_v) : z0;
      Value cV = ncStatic ? hMul(hRem(pIv, nc_v), nr_v) : z0;
      Value validV = hMin(hSub(N_v, cV), nr_v);
      if (bytes == 2 && st[bn] != 1 && st[bk] == 1) {
        Value srcPtr = emitPtr(
            u16Ty, true, hostArgs[opSlots[0]],
            hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])),
                 hMul(cV, hConst(st[bn]))));
        Value outPtr = emitPtr(u16Ty, false, dstBuf, hMul(pIv, hConst(K * nr)));
        emitSpan("pack_transpose_u16",
                 {outPtr, srcPtr, K_v, validV, nr_v, hConst(st[bn])}, 2);
      } else {
        Block *kBb = makeHostFor(z0, K_v, c1);
        enterBlock(kBb);
        Value kIv = kBb->getArgument(0);
        Value outPtr = emitPtr(
            u8Ty, false, dstBuf,
            hMul(hAdd(hMul(pIv, K_v), kIv), hConst(nr * bytes)));
        Value srcPtr = emitPtr(
            u8Ty, true, hostArgs[opSlots[0]],
            hMul(hAdd(hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])),
                           hMul(kIv, hConst(st[bk]))),
                      hMul(cV, hConst(st[bn]))),
                 hConst(bytes)));
        if (st[bn] == 1) {
          emitSpan("memcpy", {outPtr, srcPtr, validV}, bytes);
        } else {
          Block *jBb = makeHostFor(z0, validV, c1);
          enterBlock(jBb);
          Value jIv = jBb->getArgument(0);
          emitElemMemcpy(emitPtr(u8Ty, false, outPtr, hMul(jIv, hConst(bytes))),
                         emitPtr(u8Ty, true, srcPtr,
                                 hMul(jIv, hConst(st[bn] * bytes))),
                         bytes);
          enterBlock(kBb);
        }
        Block *padIf = makeHostIf(hCmp(arith::CmpIPredicate::slt, validV, nr_v));
        enterBlock(padIf);
        emitSpan("zero",
                 {emitPtr(u8Ty, false, outPtr, hMul(validV, hConst(bytes))),
                  hSub(nr_v, validV)},
                 bytes);
      }
    } else if (pk == "pack-vnni") {
      auto st = argStrides(opSlots[0]);
      int64_t kBlk = pop->getAttrOfType<IntegerAttr>("k_block").getInt();
      int64_t bytes = kBlk == 4 ? 1 : 2;
      Type packElemTy = bytes == 1 ? u8Ty : u16Ty;
      int64_t bk = pop->getAttrOfType<IntegerAttr>("rhs_k").getInt();
      int64_t bb = pop->getAttrOfType<IntegerAttr>("rhs_batch").getInt();
      int64_t bn = 0;
      while (bn == bk || bn == bb)
        ++bn;
      int64_t banks = bb < 0 ? 1 : G;
      int64_t kPad = ((K + kBlk - 1) / kBlk) * kBlk;
      int64_t kFull = (K / kBlk) * kBlk;
      Value kPadV = hConst(kPad), kFullV = hConst(kFull), kBlkV = hConst(kBlk);
      Value pIf = fuseHostParallel
                      ? Value{}
                      : b.create<arith::ConstantIntOp>(
                            loc,
                            (banks * ncStatic * K * nr >= 16384 &&
                             banks * ncStatic >= 2)
                                ? 1
                                : 0,
                            1);
      Block *pBb = makeHostOmpFor(z0, hConst(banks * ncStatic), c1,
                                  !fuseHostParallel, false, false, pIf,
                                  "static", workersVal, hasNextPrep);
      enterBlock(pBb);
      Value pIv = pBb->getArgument(0);
      Value gV = ncStatic ? hDiv(pIv, nc_v) : z0;
      Value cV = ncStatic ? hMul(hRem(pIv, nc_v), nr_v) : z0;
      Value validV = hMin(hSub(N_v, cV), nr_v);
      Value outPtr =
          emitPtr(packElemTy, false, dstBuf, hMul(pIv, hConst(kPad * nr)));
      {
        Block *zIf = makeHostIf(
            hOr(hCmp(arith::CmpIPredicate::slt, validV, nr_v),
                hCmp(arith::CmpIPredicate::sgt, kPadV, K_v)));
        enterBlock(zIf);
        emitSpan("zero", {outPtr, hConst(kPad * nr)}, bytes);
      }
      enterBlock(pBb);
      if (auto srcTile = pop->getAttrOfType<IntegerAttr>("source_k_tile");
          srcTile && srcTile.getInt() > 0) {
        int64_t tWidth = srcTile.getInt();
        Value srcPtr = emitPtr(
            packElemTy, true, hostArgs[opSlots[0]],
            hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])),
                 hMul(cV, hConst(st[bn]))));
        Block *ktBb = makeHostFor(z0, kFullV, hConst(tWidth));
        enterBlock(ktBb);
        Value ktIv = ktBb->getArgument(0);
        Block *jBb = makeHostFor(z0, validV, c1);
        enterBlock(jBb);
        Value jIv = jBb->getArgument(0);
        Block *kBb = makeHostFor(
            ktIv, hMin(kFullV, hAdd(ktIv, hConst(tWidth))), kBlkV);
        enterBlock(kBb);
        Value kIv = kBb->getArgument(0);
        Value dstOff = hMul(hAdd(hMul(hDiv(kIv, kBlkV), nr_v), jIv), kBlkV);
        Value srcOff = hAdd(hMul(jIv, hConst(st[bn])), kIv);
        emitElemMemcpy(emitPtr(packElemTy, false, outPtr, dstOff),
                       emitPtr(packElemTy, true, srcPtr, srcOff), 4);
      } else {
        Block *kbBb = makeHostFor(z0, kFullV, kBlkV);
        enterBlock(kbBb);
        Value kbIv = kbBb->getArgument(0);
        Value basePtr = emitPtr(
            packElemTy, true, hostArgs[opSlots[0]],
            hAdd(hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])),
                      hMul(cV, hConst(st[bn]))),
                 hMul(kbIv, hConst(st[bk]))));
        Value dstKPtr = emitPtr(
            packElemTy, false, outPtr,
            hMul(hDiv(kbIv, kBlkV), hConst(nr * kBlk)));
        Block *jBb = makeHostOmpFor(z0, validV, c1, false, true, true, Value{});
        enterBlock(jBb);
        Value jIv = jBb->getArgument(0);
        Block *lnBb = makeHostFor(z0, kBlkV, c1);
        enterBlock(lnBb);
        Value laneIv = lnBb->getArgument(0);
        emitElemAssign("assign", dstKPtr, hAdd(hMul(jIv, kBlkV), laneIv),
                       packElemTy, basePtr,
                       hAdd(hMul(jIv, hConst(st[bn])),
                            hMul(laneIv, hConst(st[bk]))),
                       packElemTy, bytes);
      }
      enterBlock(pBb);
      {
        Block *kbTail = makeHostFor(kFullV, K_v, kBlkV);
        enterBlock(kbTail);
        Value kbIv = kbTail->getArgument(0);
        Value basePtr = emitPtr(
            packElemTy, true, hostArgs[opSlots[0]],
            hAdd(hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])),
                      hMul(cV, hConst(st[bn]))),
                 hMul(kbIv, hConst(st[bk]))));
        Block *jBb = makeHostFor(z0, validV, c1);
        enterBlock(jBb);
        Value jIv = jBb->getArgument(0);
        Block *lnBb = makeHostFor(z0, kBlkV, c1);
        enterBlock(lnBb);
        Value laneIv = lnBb->getArgument(0);
        Block *inK = makeHostIf(
            hCmp(arith::CmpIPredicate::slt, hAdd(kbIv, laneIv), K_v));
        enterBlock(inK);
        Value dstIdx = hAdd(hAdd(hMul(hDiv(kbIv, kBlkV), hConst(nr * kBlk)),
                                 hMul(jIv, kBlkV)),
                            laneIv);
        emitElemAssign("assign", outPtr, dstIdx, packElemTy, basePtr,
                       hAdd(hMul(jIv, hConst(st[bn])),
                            hMul(laneIv, hConst(st[bk]))),
                       packElemTy, bytes);
      }
    } else if (pk == "decode-mx8-lhs") {
      auto mx = intentdsl::kir::MX8Type::get(ctx).getLayout();
      auto stA = argStrides(opSlots[0]);
      auto stS = argStrides(opSlots[1]);
      Value rIf = M * K > 16384
                      ? hCmp(arith::CmpIPredicate::sgt, workersVal, c1)
                      : b.create<arith::ConstantIntOp>(loc, 0, 1);
      Block *rBb = makeHostOmpFor(z0, M_v, c1, true, false, false, rIf,
                                  "static", workersVal);
      enterBlock(rBb);
      Value rIv = rBb->getArgument(0);
      Value srcR =
          emitPtr(u8Ty, true, hostArgs[opSlots[0]], hMul(rIv, hConst(stA[0])));
      Value scR =
          emitPtr(u8Ty, true, hostArgs[opSlots[1]], hMul(rIv, hConst(stS[0])));
      Value dstR = emitPtr(f32Ty, false, dstBuf, hMul(rIv, K_v));
      Block *gBb = makeHostFor(z0, hConst(K / mx.group), c1);
      enterBlock(gBb);
      Value gIv = gBb->getArgument(0);
      Value factor =
          makeOp(b, loc, "host_mx8_scale", {scR, hMul(gIv, hConst(stS[1]))},
                 {f32Ty})
              ->getResult(0);
      Value srcG = emitPtr(u8Ty, true, srcR, hMul(gIv, hConst(stA[1])));
      Value dstG = emitPtr(f32Ty, false, dstR, hMul(gIv, hConst(mx.group)));
      Block *tBb =
          makeHostOmpFor(z0, hConst(mx.group), c1, false, true, true, Value{});
      enterBlock(tBb);
      Value tIv = tBb->getArgument(0);
      makeOp(b, loc, "host_elem_op",
             {dstG, tIv, srcG, hMul(tIv, hConst(stA[2])), factor}, {},
             {b.getNamedAttr("op", b.getStringAttr("mx8_mul")),
              b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(4))});
    } else if (pk == "decode-mx8-rhs") {
      auto mx = intentdsl::kir::MX8Type::get(ctx).getLayout();
      auto stB = argStrides(opSlots[0]);
      auto stS = argStrides(opSlots[1]);
      int64_t colAx =
          pop->getAttrOfType<IntegerAttr>("scale_column_axis").getInt();
      Value gIf = N * K > 16384
                      ? hCmp(arith::CmpIPredicate::sgt, workersVal, c1)
                      : b.create<arith::ConstantIntOp>(loc, 0, 1);
      Block *gBb = makeHostOmpFor(z0, hConst(K / mx.group), c1, true, false,
                                  false, gIf, "static", workersVal);
      enterBlock(gBb);
      Value gIv = gBb->getArgument(0);
      Block *c0Bb = makeHostFor(z0, N_v, hConst(64));
      enterBlock(c0Bb);
      Value c0Iv = c0Bb->getArgument(0);
      Value blkV = hMin(hSub(N_v, c0Iv), hConst(64));
      Value scBlk = emitAlloc(hConst(64), f32Ty, 3, "stack", 4, 64);
      Value scBase = emitPtr(u8Ty, true, hostArgs[opSlots[1]], z0);
      {
        Block *jcBb = makeHostFor(z0, blkV, c1);
        enterBlock(jcBb);
        Value jcIv = jcBb->getArgument(0);
        Value scIdx =
            colAx == 0 ? hAdd(hMul(hAdd(c0Iv, jcIv), hConst(stS[0])),
                              hMul(gIv, hConst(stS[1])))
                       : hAdd(hMul(gIv, hConst(stS[0])),
                              hMul(hAdd(c0Iv, jcIv), hConst(stS[1])));
        makeOp(b, loc, "host_elem_op", {scBlk, jcIv, scBase, scIdx}, {},
               {b.getNamedAttr("op", b.getStringAttr("mx8_scale")),
                b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(4))});
      }
      enterBlock(c0Bb);
      Block *tBb = makeHostFor(z0, hConst(mx.group), c1);
      enterBlock(tBb);
      Value tIv = tBb->getArgument(0);
      Value srcGt = emitPtr(
          u8Ty, true, hostArgs[opSlots[0]],
          hAdd(hAdd(hMul(gIv, hConst(stB[0])), hMul(tIv, hConst(stB[1]))),
               hMul(c0Iv, hConst(stB[2]))));
      Value dstGt = emitPtr(
          f32Ty, false, dstBuf,
          hAdd(hMul(hAdd(hMul(gIv, hConst(mx.group)), tIv), N_v), c0Iv));
      Block *jc2Bb = makeHostOmpFor(z0, blkV, c1, false, true, true, Value{});
      enterBlock(jc2Bb);
      Value jc2Iv = jc2Bb->getArgument(0);
      Value scaleJc = emitHostLoad(scBlk, jc2Iv, f32Ty);
      makeOp(b, loc, "host_elem_op",
             {dstGt, jc2Iv, srcGt, hMul(jc2Iv, hConst(stB[2])), scaleJc}, {},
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
      enterBlock(rBb);
      Value rIv = rBb->getArgument(0);
      Value dstPtr = emitPtr(f32Ty, false, dstBuf, hMul(rIv, K_v));
      Value srcPtr =
          emitPtr(u8Ty, true, hostArgs[opSlots[0]], hMul(rIv, hConst(stA[0])));
      Value scPtr = emitPtr(u8Ty, true, hostArgs[opSlots[1]],
                            hMul(rIv, hConst(stS[0] * scBytes)));
      emitSpan("decode_quant_block_lhs", {dstPtr, srcPtr, scPtr, K_v}, 4,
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
      enterBlock(pBb);
      Value pIv = pBb->getArgument(0);
      Value cV = hMul(pIv, nr_v);
      Value validV = hMin(hSub(N_v, cV), nr_v);
      Value dstPtr = emitPtr(f32Ty, false, dstBuf, hMul(pIv, hConst(K * nr)));
      emitSpan("decode_quant_block_rhs",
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
      Value activeBegin = emitHostLoadIdx(hostArgs[opSlots[1]], z0, i32Ty);
      Value activeEnd =
          emitHostLoadIdx(hostArgs[opSlots[1]], hConst(G * stO[0]), i32Ty);
      Value rIf = hCmp(arith::CmpIPredicate::sgt, activeEnd,
                       hAdd(activeBegin, c1));
      Block *rBb = makeHostOmpFor(activeBegin, activeEnd, c1, true, false,
                                  false, rIf, "static", workersVal);
      enterBlock(rBb);
      Value rIv = rBb->getArgument(0);
      Value routeDest =
          emitHostLoadIdx(hostArgs[opSlots[2]], hMul(rIv, hConst(stR[0])), i32Ty);
      Value srcV = hDiv(routeDest, hConst(mult));
      if (wide) {
        Value fromPtr = emitPtr(u16Ty, true, hostArgs[opSlots[0]],
                                hMul(srcV, hConst(stA[1 - ak])));
        Value toPtr = emitPtr(f32Ty, false, dstBuf, hMul(rIv, K_v));
        Block *kBb = makeHostFor(z0, K_v, c1);
        enterBlock(kBb);
        Value kIv = kBb->getArgument(0);
        emitElemAssign(dt == "bf16" ? "expand_bf" : "expand_f16", toPtr, kIv,
                       f32Ty, fromPtr, hMul(kIv, hConst(stA[ak])), u16Ty, 4);
      } else {
        int64_t bytes =
            dt == "f32" || dt == "i32" ? 4 : dt == "i8" || dt == "u8" ? 1 : 2;
        Value fromPtr = emitPtr(u8Ty, true, hostArgs[opSlots[0]],
                                hMul(srcV, hConst(stA[1 - ak] * bytes)));
        Value toPtr =
            emitPtr(u8Ty, false, dstBuf, hMul(rIv, hConst(K * bytes)));
        if (stA[ak] == 1) {
          emitSpan("memcpy", {toPtr, fromPtr, K_v}, bytes);
        } else {
          Block *kBb = makeHostFor(z0, K_v, c1);
          enterBlock(kBb);
          Value kIv = kBb->getArgument(0);
          emitElemMemcpy(emitPtr(u8Ty, false, toPtr, hMul(kIv, hConst(bytes))),
                         emitPtr(u8Ty, true, fromPtr,
                                 hMul(kIv, hConst(stA[ak] * bytes))),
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

  enterBlock(teamRootBb);
  auto extentHi = [](int64_t e) -> int64_t {
    return e < 0 ? -1 : (e == 0 ? 0 : e - 1);
  };
  Block *jobsIfBb = makeHostIf(hCmp(arith::CmpIPredicate::sgt, jobs_v, z0));
  enterBlock(jobsIfBb);
  bool use2DGrid = usesBrgemm && G == 1 && !grouped && !routed && !windowed &&
                   mbStatic >= 8 && ncStatic >= 8;
  Block *tlsParBb = nullptr;
  Value tlsATileBuf, tlsBGrpBuf;
  Value vG, vC, vR, vCiLocal, vEnd;
  if (useTlsPanelStream) {
    int64_t ldaPad = intentdsl::cpu::paddedLhsPanelStride(K);
    Value ntVal = hMin(nc_v, workersVal);
    tlsParBb = makeHostOmpParallel(
        ntVal, hCmp(arith::CmpIPredicate::sgt, ntVal, c1), usesBrgemm);
    enterBlock(tlsParBb);
    Value tid =
        makeOp(b, loc, "host_omp_tid", {}, {b.getIndexType()})->getResult(0);
    Value nth =
        makeOp(b, loc, "host_omp_nth", {}, {b.getIndexType()})->getResult(0);
    Value c0_t = hDiv(hMul(nc_v, tid), nth);
    Value c1_t = hDiv(hMul(nc_v, hAdd(tid, c1)), nth);
    tlsBGrpBuf =
        emitAlloc(hConst(tlsCg * K * nr), f32Ty, 1, "tls", 4, tlsCg * K * nr);
    tlsATileBuf =
        emitAlloc(hConst(mr * ldaPad), f32Ty, 0, "tls", 4, mr * ldaPad);
    Block *okIf = makeHostIf(
        hAnd(hCmp(arith::CmpIPredicate::ne, tlsBGrpBuf, z0),
             hCmp(arith::CmpIPredicate::ne, tlsATileBuf, z0)));
    enterBlock(okIf);
    Block *cbBb = makeHostFor(c0_t, c1_t, hConst(tlsCg));
    enterBlock(cbBb);
    Value cbIv = cbBb->getArgument(0);
    Value ceVal = hMin(hAdd(cbIv, hConst(tlsCg)), c1_t);
    {
      unsigned rhsSlot = slotOf(tlsRhsPrep->getOperand(0));
      auto stB = argStrides(rhsSlot);
      std::string dtB = argDtype(rhsSlot);
      int64_t bk = tlsRhsPrep->getAttrOfType<IntegerAttr>("rhs_k").getInt();
      int64_t bb = tlsRhsPrep->getAttrOfType<IntegerAttr>("rhs_batch").getInt();
      int64_t bn = 0;
      while (bn == bk || bn == bb)
        ++bn;
      Block *pbBb = makeHostFor(cbIv, ceVal, c1);
      enterBlock(pbBb);
      Value ciIv = pbBb->getArgument(0);
      Value cVal = hMul(ciIv, nr_v);
      Value validVal = hMin(hSub(N_v, cVal), nr_v);
      if (stB[bn] != 1 && stB[bk] == 1) {
        Value srcPtr = emitPtr(u16Ty, true, hostArgs[rhsSlot],
                               hMul(cVal, hConst(stB[bn])));
        Value outPtr = emitPtr(f32Ty, false, tlsBGrpBuf,
                               hMul(hSub(ciIv, cbIv), hConst(K * nr)));
        emitSpan(dtB == "bf16" ? "widen_transpose_bf16" : "widen_transpose_f16",
                 {outPtr, srcPtr, K_v, validVal, nr_v, hConst(stB[bn])}, 4);
      } else {
        Block *kBb = makeHostFor(z0, K_v, c1);
        enterBlock(kBb);
        Value kIv = kBb->getArgument(0);
        Value srcPtr =
            emitPtr(u16Ty, true, hostArgs[rhsSlot],
                    hAdd(hMul(kIv, hConst(stB[bk])),
                         hMul(cVal, hConst(stB[bn]))));
        Value outPtr = emitPtr(
            f32Ty, false, tlsBGrpBuf,
            hMul(hAdd(hMul(hSub(ciIv, cbIv), K_v), kIv), nr_v));
        if (stB[bn] == 1) {
          emitSpan(dtB == "bf16" ? "widen_bf16" : "widen_f16",
                   {outPtr, srcPtr, validVal}, 4);
        } else {
          Block *jBb = makeHostFor(z0, validVal, c1);
          enterBlock(jBb);
          Value jIv = jBb->getArgument(0);
          emitElemAssign(dtB == "bf16" ? "expand_bf" : "expand_f16", outPtr,
                         jIv, f32Ty, srcPtr, hMul(jIv, hConst(stB[bn])), u16Ty,
                         4);
          enterBlock(kBb);
        }
        Block *zBb = makeHostFor(validVal, nr_v, c1);
        enterBlock(zBb);
        Value jIv = zBb->getArgument(0);
        emitElemStoreVal(outPtr, jIv, f32Ty, hZeroF32(), 4);
      }
    }
    enterBlock(cbBb);
    Block *riBb = makeHostFor(z0, mb_v, c1);
    enterBlock(riBb);
    Value riIv = riBb->getArgument(0);
    emitGuardStatus();
    Value rW = hMul(riIv, mr_v);
    Value RW = hMin(hSub(M_v, rW), mr_v);
    {
      unsigned lhsSlot = slotOf(tlsLhsPrep->getOperand(0));
      auto stA = argStrides(lhsSlot);
      std::string dtA = argDtype(lhsSlot);
      int64_t ak = tlsLhsPrep->getAttrOfType<IntegerAttr>("lhs_k").getInt();
      int64_t ab = tlsLhsPrep->getAttrOfType<IntegerAttr>("lhs_batch").getInt();
      int64_t am = 0;
      while (am == ak || am == ab)
        ++am;
      Block *rwBb = makeHostFor(z0, RW, c1);
      enterBlock(rwBb);
      Value rwIv = rwBb->getArgument(0);
      Value aIn = emitPtr(u16Ty, true, hostArgs[lhsSlot],
                          hMul(hAdd(rW, rwIv), hConst(stA[am])));
      Value aOut = emitPtr(f32Ty, false, tlsATileBuf, hMul(rwIv, hConst(ldaPad)));
      emitSpan(dtA == "bf16" ? "widen_bf16" : "widen_f16", {aOut, aIn, K_v}, 4);
    }
    enterBlock(riBb);
    Block *ciBb = makeHostFor(cbIv, ceVal, c1);
    enterBlock(ciBb);
    Value ciIv = ciBb->getArgument(0);
    emitGuardStatus();
    vG = emitDef(z0, 0);
    vC = emitDef(hMul(ciIv, nr_v), extentHi(N));
    vR = emitDef(hMul(riIv, mr_v), extentHi(M));
    vCiLocal = emitDef(hSub(ciIv, cbIv), tlsCg - 1);
    vEnd = M_v;
  } else if (use2DGrid) {
    if (!fuseHostParallel) {
      Value ntVal = hMin(jobs_v, workersVal);
      Block *parBb = makeHostOmpParallel(
          ntVal, hCmp(arith::CmpIPredicate::sgt, ntVal, c1), usesBrgemm);
      enterBlock(parBb);
    }
    Value tid =
        makeOp(b, loc, "host_omp_tid", {}, {b.getIndexType()})->getResult(0);
    Value nth =
        makeOp(b, loc, "host_omp_nth", {}, {b.getIndexType()})->getResult(0);
    Value can4 =
        hAnd(hCmp(arith::CmpIPredicate::eq, hRem(nth, hConst(4)), z0),
             hCmp(arith::CmpIPredicate::sge, nc_v, hConst(4)));
    Value can2 =
        hAnd(hCmp(arith::CmpIPredicate::eq, hRem(nth, hConst(2)), z0),
             hCmp(arith::CmpIPredicate::sge, nc_v, hConst(2)));
    Value tn = hSel(can4, hConst(4), hSel(can2, hConst(2), c1));
    Value tm = hDiv(nth, tn);
    Value tx = hRem(tid, tn);
    Value ty = hDiv(tid, tn);
    Value c0_t = hDiv(hMul(nc_v, tx), tn);
    Value c1_t = hDiv(hMul(nc_v, hAdd(tx, c1)), tn);
    Value r0_t = hDiv(hMul(mb_v, ty), tm);
    Value r1_t = hDiv(hMul(mb_v, hAdd(ty, c1)), tm);
    Block *ciBb = makeHostFor(c0_t, c1_t, c1);
    enterBlock(ciBb);
    Value ciIv = ciBb->getArgument(0);
    Block *riBb = makeHostFor(r0_t, r1_t, c1);
    enterBlock(riBb);
    Value riIv = riBb->getArgument(0);
    emitGuardStatus();
    vG = emitDef(z0, 0);
    vC = emitDef(hMul(ciIv, nr_v), extentHi(N));
    vR = emitDef(hMul(riIv, mr_v), extentHi(M));
    vEnd = M_v;
  } else {
    Block *ptBb = nullptr;
    if (fuseHostParallel) {
      ptBb = makeHostOmpFor(z0, jobs_v, c1, /*parallel=*/false,
                            /*simd=*/false, /*x86Simd=*/false, Value{},
                            "static", Value{}, /*nowait=*/true);
    } else {
      Value ntVal = hMin(jobs_v, workersVal);
      Block *parBb = makeHostOmpParallel(
          ntVal, hCmp(arith::CmpIPredicate::sgt, ntVal, c1), usesBrgemm);
      enterBlock(parBb);
      ptBb = makeHostOmpFor(z0, jobs_v, c1, /*parallel=*/false,
                            /*simd=*/false, /*x86Simd=*/false, Value{},
                            "static", Value{}, /*nowait=*/true);
    }
    enterBlock(ptBb);
    Value jobIv = ptBb->getArgument(0);
    emitGuardStatus();
    Value perBatch = hMul(nc_v, mb_v);
    vG = emitDef(perBatch ? hDiv(jobIv, perBatch) : z0, extentHi(G));
    Value rem = hRem(jobIv, perBatch);
    vC = emitDef(hMul(hDiv(rem, mb_v), nr_v), extentHi(N));
    vR = emitDef(hMul(hRem(rem, mb_v), mr_v), grouped ? -1 : extentHi(M),
                 grouped);
    vEnd = grouped ? emitDef(M_v, -1, true) : M_v;
  }

  Value vBatch, vChunk, vHead;
  if (windowed) {
    Value hCst = hConst(std::max<int64_t>(1, headExt));
    Value chCst = hConst(std::max<int64_t>(1, chunkExt));
    vHead = hRem(vG, hCst);
    Value vGDivH = hDiv(vG, hCst);
    vChunk = hRem(vGDivH, chCst);
    vBatch = hDiv(vGDivH, chCst);
  } else {
    vBatch = vChunk = vHead = z0;
  }
  if (grouped) {
    Value offLo = emitHostLoadIdx(hostArgs[offsetsSlot],
                                  hMul(vG, hConst(offsetsStride)), i32Ty);
    emitAssign(vR, hAdd(vR, offLo));
    Value offHi =
        emitHostLoadIdx(hostArgs[offsetsSlot],
                        hMul(hAdd(vG, c1), hConst(offsetsStride)), i32Ty);
    emitAssign(vEnd, offHi);
    emitGuardContinue(hCmp(arith::CmpIPredicate::sge, vR, vEnd));
  }
  Value vDest = vR, vSrc = vR;
  if (routed) {
    int64_t multBound = std::max<int64_t>(1, multiplicity);
    vDest = emitDef(emitHostLoadIdx(hostArgs[routesSlot],
                                    hMul(vR, hConst(routesStride)), i32Ty),
                    -1);
    vSrc = hDiv(vDest, hConst(multBound));
  }
  Value vRows =
      emitDef(hMin(hSub(vEnd, vR), mr_v), std::max<int64_t>(0, mr));
  Value vCols =
      emitDef(hMin(hSub(N_v, vC), nr_v), std::max<int64_t>(0, nr));

  auto resolveCoord = [&](CoordTag tag) -> Value {
    switch (tag) {
    case CoordTag::Zero:
      return z0;
    case CoordTag::G:
      return vG;
    case CoordTag::C:
      return vC;
    case CoordTag::CTile:
      return hDiv(vC, hConst(std::max<int64_t>(1, nr)));
    case CoordTag::R:
      return vR;
    case CoordTag::Src:
      return vSrc;
    case CoordTag::Dest:
      return vDest;
    case CoordTag::DestDivMult:
      return hDiv(vDest, hConst(std::max<int64_t>(1, multiplicity)));
    case CoordTag::DestModMult:
      return hRem(vDest, hConst(std::max<int64_t>(1, multiplicity)));
    case CoordTag::Batch:
      return vBatch;
    case CoordTag::Chunk:
      return vChunk;
    case CoordTag::ChunkTimesK:
      return hMul(vChunk, K_v);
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
    Block *siBb = makeHostFor(z0, vRows, c1);
    enterBlock(siBb);
    Value iIv = siBb->getArgument(0);
    Value dI = emitHostLoadIdx(hostArgs[routesSlot],
                               hMul(hAdd(vR, iIv), hConst(routesStride)), i32Ty);
    Value outOff = hMul(
        hAdd(hAdd(hMul(hDiv(dI, hConst(multiplicity)),
                       hConst(origDstStrides[0])),
                  hMul(hRem(dI, hConst(multiplicity)),
                       hConst(origDstStrides[1]))),
             hMul(vC, hConst(origDstStrides[2]))),
        hConst(dstBytes));
    Value outPtr = emitPtr(u8Ty, false, hostArgs[dstSlotIdx], outOff);
    Value fromPtr =
        emitPtr(u8Ty, true, slotPtrs.back(), hMul(iIv, hConst(nr * dstBytes)));
    if (origDstStrides[2] == 1) {
      emitSpan("memcpy", {outPtr, fromPtr, vCols}, dstBytes);
    } else {
      Block *sjBb = makeHostFor(z0, vCols, c1);
      enterBlock(sjBb);
      Value jIv = sjBb->getArgument(0);
      emitElemMemcpy(
          emitPtr(u8Ty, false, outPtr,
                  hMul(jIv, hConst(origDstStrides[2] * dstBytes))),
          emitPtr(u8Ty, true, fromPtr, hMul(jIv, hConst(dstBytes))), dstBytes);
    }
  }

  if (useTlsPanelStream && tlsParBb) {
    enterBlock(tlsParBb);
    makeOp(b, loc, "host_free", {tlsATileBuf}, {},
           {b.getNamedAttr("ws_slot", b.getI64IntegerAttr(0))});
    makeOp(b, loc, "host_free", {tlsBGrpBuf}, {},
           {b.getNamedAttr("ws_slot", b.getI64IntegerAttr(1))});
  }

  enterBlock(&hBb);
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
