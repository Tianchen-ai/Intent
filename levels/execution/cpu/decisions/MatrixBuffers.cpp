#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;
using namespace compilerinfra;

namespace intentdsl::cpu {
namespace {
int64_t clampCount(int64_t a, int64_t b, int64_t c = 1, int64_t d = 1) {
  __int128 prod = __int128(std::max<int64_t>(0, a)) *
                  std::max<int64_t>(0, b) * std::max<int64_t>(0, c) *
                  std::max<int64_t>(0, d);
  if (prod > INT64_MAX)
    return INT64_MAX;
  return int64_t(prod);
}
} // namespace

// Partition the mapped RHS scalar DAG at column dependence. Values on the
// cut are the only storage needed to reuse a costly K-only producer.
void schedulePanelMaps(func::FuncOp fn) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return;
  auto &domain = task->getRegion(0).front().front();
  auto k = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents")[2];
  Builder b(fn.getContext());
  for (auto &prep : fn.front()) {
    if (prep.getName().getStringRef() != "cpu.prepare_panels" ||
        !prep.getAttrOfType<StringAttr>("kind").getValue().starts_with(
            "map-window-rhs-"))
      continue;
    auto &body = prep.getRegion(0).front();
    auto *yield = body.getTerminator();
    DenseSet<Value> columns{body.getArgument(0)};
    SmallVector<Value> invariant(body.getArguments().slice(1, 2));
    bool expensive = false;
    for (auto &op : body.without_terminator()) {
      if (llvm::any_of(op.getOperands(),
                       [&](Value v) { return columns.contains(v); })) {
        columns.insert(op.getResult(0));
        op.setAttr("cpu.panel_column", b.getUnitAttr());
      } else {
        invariant.push_back(op.getResult(0));
        auto name = op.getName().getStringRef();
        expensive |=
            name == "math.exp" || name == "math.exp2" || name == "math.log";
      }
    }
    if (!expensive || k <= 0 || k > 512)
      continue;
    SmallVector<Value> cut;
    for (Value value : invariant)
      if (llvm::any_of(value.getUsers(), [&](Operation *user) {
            return user == yield || user->hasAttr("cpu.panel_column");
          }))
        cut.push_back(value);
    if (cut.size() > 4 ||
        !llvm::all_of(cut, [](Value v) { return v.getType().isF32(); }))
      continue;
    SmallVector<int64_t> args;
    for (Value value : cut) {
      if (auto arg = dyn_cast<BlockArgument>(value))
        args.push_back(arg.getArgNumber());
      else
        value.getDefiningOp()->setAttr("cpu.panel_retained", b.getUnitAttr());
    }
    prep.setAttr("cpu.panel_cut_args", b.getDenseI64ArrayAttr(args));
  }
}

SmallVector<Value> panelMapCut(Operation &prep) {
  SmallVector<Value> cut;
  auto &body = prep.getRegion(0).front();
  if (auto args = prep.getAttrOfType<DenseI64ArrayAttr>("cpu.panel_cut_args"))
    for (auto index : args.asArrayRef())
      cut.push_back(body.getArgument(index));
  for (auto &op : body.without_terminator())
    if (op.hasAttr("cpu.panel_retained"))
      cut.push_back(op.getResult(0));
  return cut;
}

namespace {
struct PanelPacking {
  func::FuncOp fn;
  Operation &domain;
  RewriterBase &rw;
  Operation &dot = calculation(domain);
  Location loc = domain.getParentOp()->getLoc();
  DenseI64ArrayAttr extents = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  int64_t M = extents[0], N = extents[1], K = extents[2], G = extents[3];
  int64_t nr = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile")[1];
  int64_t tiles = nr > 0 ? llvm::divideCeil(N, nr) : 0;
  PackedPanelGeometry geometry = readPackedPanelGeometry(domain);
  StringAttr selected = domain.getAttrOfType<StringAttr>("cpu.packing");
  StringRef packing = selected ? selected.getValue() : StringRef{};
  bool routed = domain.hasAttr("cpu.route_storage");
  SmallVector<Value> buffers;

  Value allocBuf(StringRef placement, int64_t elements, int64_t bytes,
                 StringRef role, Type element) {
    auto type = MemRefType::get({ShapedType::kDynamic}, element);
    auto buf = rw.create<AllocBuffer>(
        loc, type, ValueRange{}, placement, std::max<int64_t>(1, elements), bytes,
        64, role, IntegerAttr{}, TypeAttr{}, DenseI64ArrayAttr{}, UnitAttr{});
    buffers.push_back(buf.getBuffer());
    return buf;
  }
  void emitPrep(ValueRange operands, StringRef kind,
                ArrayRef<NamedAttribute> attrs = {}, Region *map = nullptr);
  void dense();
  void window();
  llvm::Error decoded();
  void records();
  void gather();
};

void PanelPacking::emitPrep(ValueRange operands, StringRef prepKind,
                            ArrayRef<NamedAttribute> attrs, Region *map) {
  unsigned regions = unsigned(bool(map)) + hasPanelLoop(prepKind) +
                     (prepKind == "widen-lhs-f32" || prepKind == "widen-pack-rhs-f32");
  auto prep = rw.create<PreparePanels>(loc, operands, prepKind, IntegerAttr{}, regions);
  for (auto attr : attrs)
    prep->setAttr(attr.getName(), attr.getValue());
  if (map) {
    IRMapping mapping;
    map->cloneInto(&prep->getRegion(0), mapping);
  }
  bool lhs = prep->hasAttr("lhs_batch");
  auto batch =
      prep->getAttrOfType<IntegerAttr>(lhs ? "lhs_batch" : "rhs_batch");
  if (batch) {
    auto arg = cast<BlockArgument>(prep->getOperand(0));
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),
                                                          "cpu.strides");
    int64_t kAxis =
        prep->getAttrOfType<IntegerAttr>(lhs ? "lhs_k" : "rhs_k").getInt();
    int64_t free = 0;
    while (free == kAxis || free == batch.getInt())
      ++free;
    prep->setAttr("cpu.free_axis", rw.getI64IntegerAttr(free));
    prep->setAttr("cpu.banks",
                  rw.getI64IntegerAttr(batch.getInt() < 0 ? 1 : G));
    if (!lhs && strides[free] != 1 && strides[kAxis] == 1)
      prep->setAttr("cpu.transpose_panel", rw.getUnitAttr());
    if (lhs && strides[kAxis] == 1 && packing == "f32-panels-per-call" &&
        domain.getAttr("cpu.brgemm") == rw.getStringAttr("f32") && G == 1 &&
        !routed && !kir::contractOffsets(dot) && isa<MatrixContract>(dot) &&
        tiles >= 8 && clampCount(M, K) >= 262144) {
      Type elem = cast<MemRefType>(arg.getType()).getElementType();
      if (elem.isF16() || elem.isBF16())
        domain.setAttr(
            "cpu.stream_panel_group",
            rw.getI64IntegerAttr(std::clamp<int64_t>(
                1310720 / std::max<int64_t>(1, clampCount(K, nr, 4)), 1, 4)));
    }
  }
  if (hasPanelLoop(prepKind))
    buildPanelLoop(prep, M, K, nr, tiles);
  rw.create<join>(loc, prep.getCompletion());
}

void PanelPacking::dense() {
  Value rhs = dot.getOperand(1);
  auto source = cast<MemRefType>(rhs.getType()).getElementType();
  bool wide = packing == "f32-panels-per-call";
  bool vnni = packing == "vnni-pack32-panels";
  bool dot4 = packing == "signed-dot4-panels";
  Type element = wide ? Type(rw.getF32Type()) : dot4 ? Type(rw.getI8Type()) : source;
  int64_t bytes = element.getIntOrFloatBitWidth() / 8;
  int64_t depth = vnni || dot4 ? geometry.rhsStorageDepth : K;
  int64_t batch = dot.getAttrOfType<IntegerAttr>("rhs_batch").getInt();
  auto panel = allocBuf("heap", clampCount(batch < 0 ? 1 : G, tiles, depth, nr),
                        bytes, "rhs-panels", element);
  SmallVector<NamedAttribute> attrs{
      rw.getNamedAttr("rhs_k", dot.getAttr("rhs_k")),
      rw.getNamedAttr("rhs_batch", dot.getAttr("rhs_batch")),
      rw.getNamedAttr("panel_cols", rw.getI64IntegerAttr(nr))};
  if (vnni) {
    auto arg = cast<BlockArgument>(rhs);
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "cpu.strides");
    int64_t kAxis = dot.getAttrOfType<IntegerAttr>("rhs_k").getInt();
    int64_t col = 0;
    while (col == kAxis || col == batch)
      ++col;
    bool transpose = strides && strides[kAxis] == 1 && strides[col] != 1;
    attrs.push_back(rw.getNamedAttr("source_k_tile", rw.getI64IntegerAttr(transpose ? 64 / bytes : 0)));
    attrs.push_back(rw.getNamedAttr("k_block", rw.getI64IntegerAttr(geometry.rhsReductionGroup)));
  }
  StringRef kind = wide ? "widen-pack-rhs-f32" : vnni ? "pack-vnni"
                   : dot4 ? "pack-signed-dot4" : "pack-rhs-panels";
  emitPrep({rhs, panel}, kind, attrs);
  if (!wide || routed)
    return;
  int64_t ab = dot.getAttrOfType<IntegerAttr>("lhs_batch").getInt();
  int64_t stride = geometry.lhsRowStride;
  auto lhs = allocBuf("heap", clampCount(ab < 0 ? 1 : G, M, stride), 4,
                      "lhs-panels", rw.getF32Type());
  emitPrep({dot.getOperand(0), lhs}, "widen-lhs-f32",
           {rw.getNamedAttr("lhs_k", dot.getAttr("lhs_k")),
            rw.getNamedAttr("lhs_batch", dot.getAttr("lhs_batch")),
            rw.getNamedAttr("row_stride", rw.getI64IntegerAttr(stride))});
}

void PanelPacking::window() {
  auto f32Ty = rw.getF32Type();
  bool wide = packing == "mapped-f32-panels";
  if (wide) {
    Value left =
        allocBuf("heap", clampCount(G, M, K), 4, "lhs-panels", f32Ty);
    emitPrep({dot.getOperand(0), left}, "widen-window-lhs");
  }
  Type element = dot.getRegion(0).front().back().getOperand(0).getType();
  Type storage = wide ? Type(f32Ty) : element;
  Value right = allocBuf("heap", clampCount(G, K, N), storage.getIntOrFloatBitWidth() / 8,
                         "rhs-panels", storage);
  emitPrep({dot.getOperand(1), dot.getOperand(2), dot.getOperand(3), right},
           wide || storage.isF32() ? "map-window-rhs-f32" :
           storage.isBF16() ? "map-window-rhs-bf16" : "map-window-rhs-f16",
           {rw.getNamedAttr("head_group", dot.getAttr("head_group"))},
           &dot.getRegion(0));
}

llvm::Error PanelPacking::decoded() {
  auto f32Ty = rw.getF32Type();
  if (packing == "decoded-f32-per-call") {
    auto mxAttr =
        rw.getNamedAttr("kir.storage", TypeAttr::get(kir::MX8Type::get(fn.getContext())));
    Value left = allocBuf("heap", clampCount(M, K), 4, "lhs-panels", f32Ty);
    emitPrep({dot.getOperand(0), dot.getOperand(1), left}, "decode-mx8-lhs",
             {mxAttr});
    kir::RightScale rs(dot);
    Value right = allocBuf("heap", clampCount(K, N), 4, "rhs-panels", f32Ty);
    emitPrep({dot.getOperand(2), rs.view, right}, "decode-mx8-rhs",
             {mxAttr,
              rw.getNamedAttr("scale_column_axis",
                              rw.getI64IntegerAttr(rs.column)),
              rw.getNamedAttr("scale_group_axis",
                              rw.getI64IntegerAttr(rs.group))});
  } else if (packing == "decoded-f32-panels") {
    auto fmtStr = dot.getAttrOfType<StringAttr>("format");
    const auto *spec =
        fmtStr ? kir::lookupQuantFormat(fmtStr.getValue()) : nullptr;
    if (!spec)
      return llvm::createStringError("unknown quantized contraction format");
    auto fmtAttr = rw.getNamedAttr("format", fmtStr);
    Value left = allocBuf("heap", clampCount(M, K), 4, "lhs-panels", f32Ty);
    Value right =
        allocBuf("heap", clampCount(tiles, K, nr), 4, "rhs-panels", f32Ty);
    if (spec->roleLayout == kir::QuantRoleLayout::BlockScaledPair) {
      emitPrep({dot.getOperand(0), dot.getOperand(1), left},
               "decode-quant-block-lhs", {fmtAttr});
      kir::RightScale rs(dot);
      emitPrep({dot.getOperand(2), rs.view, right}, "decode-quant-block-rhs",
               {fmtAttr,
                rw.getNamedAttr("scale_column_axis",
                                rw.getI64IntegerAttr(rs.column)),
                rw.getNamedAttr("scale_group_axis",
                                rw.getI64IntegerAttr(rs.group)),
                rw.getNamedAttr("panel_cols", rw.getI64IntegerAttr(nr))});
    } else {
      emitPrep({dot.getOperand(0), left}, "widen-lhs-f32",
               {rw.getNamedAttr("lhs_k", rw.getI64IntegerAttr(1)),
                rw.getNamedAttr("lhs_batch", rw.getI64IntegerAttr(-1)),
                rw.getNamedAttr("row_stride", rw.getI64IntegerAttr(K))});
      SmallVector<Value, 4> rhsOps{dot.getOperand(1), dot.getOperand(2)};
      if (spec->hasZeroView)
        rhsOps.push_back(dot.getOperand(3));
      rhsOps.push_back(right);
      emitPrep(rhsOps, "decode-quant-grouped-rhs",
               {fmtAttr,
                rw.getNamedAttr("panel_cols", rw.getI64IntegerAttr(nr))});
    }
  }
  return llvm::Error::success();
}

void PanelPacking::records() {
  auto i8Ty = rw.getI8Type();
  auto placement =
      domain.getAttrOfType<StringAttr>("cpu.record_storage").getValue();
  auto q8Attr =
      rw.getNamedAttr("kir.storage", TypeAttr::get(kir::Q8KType::get(fn.getContext())));
  Value x = dot.getOperand(1).getDefiningOp()->getOperand(0);
  Value packed = allocBuf(placement, std::max<int64_t>(1, K / 256),
                          kir::Q8KRecord::bytes, "q8k-records", i8Ty);
  emitPrep({x, packed}, "encode-q8k", {q8Attr});
}

void PanelPacking::gather() {
  auto f32Ty = rw.getF32Type();
  auto a = dot.getOperand(0);
  auto aTy = cast<MemRefType>(a.getType()).getElementType();
  bool wide = packing == "f32-panels-per-call";
  int64_t bytes = wide ? 4 : (aTy.getIntOrFloatBitWidth() / 8);
  auto outSlot = cast<BlockArgument>(domain.getOperand(0)).getArgNumber();
  int64_t mult = fn.getArgAttrOfType<DenseI64ArrayAttr>(outSlot, "cpu.shape")[1];
  Value members = allocBuf("heap", clampCount(M, K), bytes, "routed-lhs",
                           wide ? Type(f32Ty) : aTy);
  emitPrep({a, kir::contractOffsets(dot), kir::contractRoutes(dot), members},
           wide ? "gather-widen-routed-lhs-f32" : "gather-routed-lhs",
           {rw.getNamedAttr("lhs_k", dot.getAttr("lhs_k")),
            rw.getNamedAttr("multiplicity", rw.getI64IntegerAttr(mult))});
}
} // namespace

llvm::Error materializeMatrixBuffers(func::FuncOp fn, RewriterBase &rw,
                                     StringRef realization) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return llvm::createStringError("missing cpu.matrix_task");
  auto completion = dyn_cast_or_null<join>(task->getNextNode());
  if (!completion || completion.getCompletion() != task->getResult(0))
    return llvm::createStringError("missing join after cpu.matrix_task");

  OpBuilder::InsertionGuard guard(rw);
  rw.setInsertionPoint(task);
  auto &domain = task->getRegion(0).front().front();
  PanelPacking plan{fn, domain, rw};
  auto kind = plan.packing;
  if (kind == "mapped-right-per-call" || kind == "mapped-f32-panels")
    plan.window();
  if (kind == "rhs-panels-per-call" || kind == "f32-panels-per-call" ||
      kind == "signed-dot4-panels" || kind == "vnni-pack32-panels")
    plan.dense();
  if (kind == "decoded-f32-per-call" || kind == "decoded-f32-panels")
    if (auto error = plan.decoded())
      return error;
  if (kind == "shared-q8k-per-call")
    plan.records();
  if (plan.routed)
    plan.gather();

  SmallVector<Value> captures(fn.getArguments().begin(), fn.getArguments().end());
  llvm::append_range(captures, plan.buffers);
  rw.modifyOpInPlace(task, [&] {
    task->setOperands(captures);
    task->removeAttr("cpu.storage");
    task->setAttr("cpu.realization", rw.getStringAttr(realization));
  });
  rw.setInsertionPointAfter(completion);
  for (auto value : llvm::reverse(plan.buffers)) {
    auto alloc = value.getDefiningOp<AllocBuffer>();
    if (alloc.getPlacement() == "heap")
      rw.create<ReleaseBuffer>(task->getLoc(), value, alloc.getPlacementAttr(), IntegerAttr{});
  }
  bindWorkspaceLifetime(fn, domain.hasAttr("cpu.stream_panel_group"));
  return llvm::Error::success();
}

LogicalResult verifyMatrixBuffers(func::FuncOp fn, const TargetProfile &p,
                                  StringRef realization) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return fn.emitError("missing cpu.matrix_task at cpu@buffers");
  if (!llvm::hasSingleElement(task->getRegion(0)))
    return task->emitError("expected a matrix region and task completion");
  auto &body = task->getRegion(0).front();
  if (body.empty() || &body.front() == &body.back())
    return task->emitError("expected a matrix region and task completion");
  auto &region = body.front();
  if (!isa<MatrixDomain>(region) ||
      failed(kir::verifyMatrixBody(fn, region, "cpu", true)) ||
      failed(verifyMatrixPartition(fn, region, p)))
    return failure();
  auto *next = region.getNextNode();
  if (auto tile = dyn_cast<RegisterTile>(next)) {
    next = next->getNextNode();
    auto shape = region.getAttrOfType<DenseI64ArrayAttr>("cpu.panel_extents");
    if (!region.hasAttr("cpu.register_fma") ||
        !shape || shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 ||
        !llvm::hasSingleElement(tile.getBody()))
      return tile.emitError("register tile requires a complete output panel");
    auto &block = tile.getBody().front();
    auto yield = block.empty() ? RegisterTileYield{}
                               : dyn_cast<RegisterTileYield>(block.back());
    if (block.getNumArguments() != 2 || !yield ||
        yield->getNumOperands() != 2 * static_cast<unsigned>(shape[0]))
      return tile.emitError("register tile requires two views and one result per row");
  }
  for (; next != &body.back(); next = next->getNextNode())
    if (!isa<PanelView, HostThreadPartition, BoundPanel, RoutedScatter,
             BrgemmPlan, HostSchedule>(next))
      return next->emitError("unexpected operation in the matrix task");
  if (task->getAttrOfType<StringAttr>("cpu.realization") != realization ||
      task->hasAttr("cpu.storage"))
    return task->emitError("invalid matrix buffer realization state");

  SmallVector<Value> allocs;
  llvm::DenseMap<Value, StringRef> placements;
  bool seenTask = false, seenTaskJoin = false;
  llvm::DenseSet<Value> released;

  for (auto &op : fn.front()) {
    auto name = op.getName().getStringRef();
    if (name == "func.return")
      break;
    if (!seenTask) {
      if (name == "cpu.alloc_buffer") {
        auto place = op.getAttrOfType<StringAttr>("placement");
        if (!place || (place != "heap" && place != "stack") ||
            op.getAttrOfType<IntegerAttr>("elements").getInt() < 1 ||
            op.getAttrOfType<IntegerAttr>("element_bytes").getInt() < 1)
          return op.emitError("invalid matrix buffer allocation");
        allocs.push_back(op.getResult(0));
        placements[op.getResult(0)] = place.getValue();
        continue;
      }
      if (name == "cpu.prepare_panels") {
        auto *next = op.getNextNode();
        if (!next || next->getName().getStringRef() != "cpu.join" ||
            next->getOperand(0) != op.getResult(0))
          return op.emitError(
              "panel preparation must complete before matrix_task");
        auto k = op.getAttrOfType<StringAttr>("kind").getValue();
        if ((k == "decode-mx8-lhs" || k == "decode-mx8-rhs") &&
            op.getAttr("kir.storage") !=
                TypeAttr::get(kir::MX8Type::get(fn.getContext())))
          return op.emitError("MX8 panel decode missing kir.storage");
        if (k == "encode-q8k" &&
            op.getAttr("kir.storage") !=
                TypeAttr::get(kir::Q8KType::get(fn.getContext())))
          return op.emitError("Q8_K panel encode missing kir.storage");
        if (k.starts_with("decode-quant-")) {
          auto fmt = op.getAttrOfType<StringAttr>("format");
          if (!fmt || !kir::lookupQuantFormat(fmt.getValue()))
            return op.emitError("quantized panel decode missing format spec");
        }
        continue;
      }
      if (name == "cpu.join") {
        auto *def = op.getOperand(0).getDefiningOp();
        if (!def || def->getName().getStringRef() != "cpu.prepare_panels")
          return op.emitError("unexpected pre-task join");
        continue;
      }
      if (&op == task) {
        seenTask = true;
        continue;
      }
      return op.emitError("unexpected operation before cpu.matrix_task");
    }
    if (!seenTaskJoin) {
      if (name != "cpu.join" || op.getOperand(0) != task->getResult(0))
        return op.emitError("cpu.matrix_task must be immediately joined");
      seenTaskJoin = true;
      continue;
    }
    if (name == "cpu.release_buffer") {
      Value buf = op.getOperand(0);
      if (!placements.count(buf) || placements[buf] != "heap" ||
          !released.insert(buf).second)
        return op.emitError("invalid or duplicate buffer release");
      continue;
    }
    return op.emitError("unexpected operation after matrix task completion");
  }

  if (!seenTask || !seenTaskJoin)
    return fn.emitError("incomplete matrix task synchronization");
  for (auto &[buf, place] : placements)
    if (place == "heap" && !released.count(buf))
      return fn.emitError("leaked heap matrix workspace buffer");

  SmallVector<Value> expected(fn.getArguments().begin(),
                              fn.getArguments().end());
  expected.append(allocs.begin(), allocs.end());
  if (task->getOperands() != ValueRange(expected))
    return task->emitError(
        "cpu.matrix_task must capture host arguments and prepared buffers");
  return success();
}
} // namespace intentdsl::cpu
