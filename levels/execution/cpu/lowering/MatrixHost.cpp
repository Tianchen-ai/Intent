#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/StringSwitch.h"

namespace intentdsl::cpu {
using namespace mlir;

Value PanelOrigin::coordinate(HostBuilder &b, PanelCoord c) const {
  switch (c) {
  case PanelCoord::Zero:
    return zero;
  case PanelCoord::Group:
    return group;
  case PanelCoord::Col:
    return column;
  case PanelCoord::ColumnTile:
    return b.div(column, b.index(tileWidth));
  case PanelCoord::Row:
    return row;
  case PanelCoord::Src:
    return src;
  case PanelCoord::Dest:
    return dest;
  case PanelCoord::DestDivMult:
    return b.div(dest, b.index(multiplicity));
  case PanelCoord::DestModMult:
    return b.rem(dest, b.index(multiplicity));
  case PanelCoord::Batch:
    return batch;
  case PanelCoord::Chunk:
    return chunk;
  case PanelCoord::ChunkTimesK:
    return b.mul(chunk, depth);
  case PanelCoord::Head:
    return head;
  }
  llvm_unreachable("invalid panel coordinate");
}

// (group, row, col, k) -> physical view coordinates. K contributes to
// the panel strides but is zero at its origin.
void bindContractLayouts(Operation &domain, Operation &dot, Builder &b) {
  SmallVector<Attribute> maps;
  for (bool left : {true, false}) {
    int64_t reduction =
        dot.getAttrOfType<IntegerAttr>(left ? "lhs_k" : "rhs_k").getInt();
    int64_t group =
        dot.getAttrOfType<IntegerAttr>(left ? "lhs_batch" : "rhs_batch")
            .getInt();
    int64_t rank =
        cast<MemRefType>(dot.getOperand(left ? 0 : 1).getType()).getRank();
    SmallVector<AffineExpr> axes(rank, b.getAffineConstantExpr(0));
    int64_t member = 0;
    while (member == group || member == reduction)
      ++member;
    axes[member] = b.getAffineDimExpr(left ? 1 : 2);
    axes[reduction] = b.getAffineDimExpr(3);
    if (group >= 0)
      axes[group] = b.getAffineDimExpr(0);
    maps.push_back(
        AffineMapAttr::get(AffineMap::get(4, 0, axes, b.getContext())));
  }
  domain.setAttr("cpu.operand_maps", b.getArrayAttr(maps));
}
FailureOr<PanelLayout> readContractLayout(Operation &domain, unsigned operand) {
  auto maps = domain.getAttrOfType<ArrayAttr>("cpu.operand_maps");
  if (!maps || operand >= maps.size())
    return domain.emitError("missing CPU contract operand map");
  auto attr = dyn_cast<AffineMapAttr>(maps[operand]);
  if (!attr || attr.getValue().getNumDims() != 4 ||
      !attr.getValue().isProjectedPermutation(/*allowZeroInResults=*/true))
    return domain.emitError("invalid panel indexing map");
  PanelLayout layout;
  static constexpr PanelCoord coords[] = {PanelCoord::Group, PanelCoord::Src,
                                          PanelCoord::Col, PanelCoord::Zero};
  auto map = attr.getValue();
  layout.axes.assign(2, -1);
  for (auto [i, expr] : llvm::enumerate(map.getResults())) {
    if (isa<AffineConstantExpr>(expr)) {
      layout.origin.push_back(PanelCoord::Zero);
      continue;
    }
    auto d = cast<AffineDimExpr>(expr).getPosition();
    if (d >= 4 || d == (operand ? 1u : 2u))
      return domain.emitError("unexpected panel axis");
    layout.origin.push_back(coords[d]);
    if (d)
      layout.axes[operand ? d != 3 : d == 3] = i;
  }
  if (llvm::is_contained(layout.axes, -1))
    return domain.emitError("missing matrix panel axis");
  return layout;
}

namespace {
PackedPanelGeometry planPackedPanelGeometry(Operation &domain, Operation &dot) {
  int64_t depth = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents")[2];
  auto attr = domain.getAttrOfType<StringAttr>("cpu.packing");
  StringRef packing = attr ? attr.getValue() : StringRef{};
  PackedPanelGeometry geometry{depth, depth, 1};
  if (packing == "f32-panels-per-call" && !domain.hasAttr("cpu.route_storage"))
    geometry.lhsRowStride = paddedLhsPanelStride(depth);
  if (packing == "signed-dot4-panels") {
    // A packed RHS tile ends with one 32-bit correction per output column.
    geometry.rhsStorageDepth += 4;
    geometry.rhsReductionGroup = 4;
  } else if (packing == "vnni-pack32-panels") {
    auto elem = cast<MemRefType>(dot.getOperand(1).getType()).getElementType();
    geometry.rhsReductionGroup = elem.isInteger(8) ? 4 : 2;
    geometry.rhsStorageDepth =
        llvm::alignTo(depth, geometry.rhsReductionGroup);
  }
  return geometry;
}
} // namespace

void bindPackedPanelGeometry(Operation &domain, Operation &dot, Builder &b) {
  auto geometry = planPackedPanelGeometry(domain, dot);
  domain.setAttr("cpu.lhs_panel_row_stride",
                 b.getI64IntegerAttr(geometry.lhsRowStride));
  domain.setAttr("cpu.rhs_panel_storage_depth",
                 b.getI64IntegerAttr(geometry.rhsStorageDepth));
  domain.setAttr("cpu.rhs_panel_reduction_group",
                 b.getI64IntegerAttr(geometry.rhsReductionGroup));
}

PackedPanelGeometry readPackedPanelGeometry(Operation &domain) {
  auto row = domain.getAttrOfType<IntegerAttr>("cpu.lhs_panel_row_stride");
  auto depth = domain.getAttrOfType<IntegerAttr>("cpu.rhs_panel_storage_depth");
  auto group = domain.getAttrOfType<IntegerAttr>("cpu.rhs_panel_reduction_group");
  if (row && depth && group)
    return {row.getInt(), depth.getInt(), group.getInt()};
  // CPU checkpoints produced before these attributes used the same packing
  // contract with implicit geometry.
  return planPackedPanelGeometry(domain, calculation(domain));
}

namespace {
bool roundsToBf16(MatrixConvertMatrix op) {
  return op.getInput().getType().getElementType().isF32() &&
         op.getResult().getType().getElementType().isBF16();
}
} // namespace

MatrixEpilogue::MatrixEpilogue(Operation &domain) {
  auto &body = cast<MatrixDomain>(domain).getBody().front();
  auto publish = cast<MatrixPublish>(body.getTerminator()->getPrevNode());
  Value value = publish.getValues();
  while (Operation *op = value.getDefiningOp()) {
    if (!isa<MatrixAddColumns, MatrixConvertMatrix>(op))
      break;
    steps.push_back(op);
    value = op->getOperand(0);
  }
  std::reverse(steps.begin(), steps.end());
}

SmallVector<Value> MatrixEpilogue::biases() const {
  SmallVector<Value> values;
  for (Operation *op : steps)
    if (auto add = dyn_cast<MatrixAddColumns>(op))
      values.push_back(add.getBias());
  return values;
}

bool MatrixEpilogue::roundsBf16() const {
  return llvm::any_of(steps, [](Operation *op) {
    auto convert = dyn_cast<MatrixConvertMatrix>(op);
    return convert && roundsToBf16(convert);
  });
}

Value MatrixEpilogue::apply(
    OpBuilder &b, Location loc, Value value,
    llvm::function_ref<Value(unsigned)> loadBias,
    llvm::function_ref<Type(Type)> carrier) const {
  unsigned bias = 0;
  for (Operation *op : steps) {
    if (isa<MatrixAddColumns>(op)) {
      value = b.create<PanelAdd>(loc, value.getType(), value, loadBias(bias++));
    } else {
      auto convert = cast<MatrixConvertMatrix>(op);
      Type result = carrier(convert.getResult().getType().getElementType());
      value = b.create<PanelConvert>(loc, result, value, roundsToBf16(convert));
    }
  }
  return value;
}

void materializeRegisterTile(func::FuncOp fn) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return;
  Block &taskBody = task->getRegion(0).front();
  Operation &domain = taskBody.front();
  if (matrixEngine(domain) != MatrixEngine::RegisterFma ||
      isa<RegisterTile>(domain.getNextNode()))
    return;
  auto extents = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.panel_extents");
  int64_t rows = tile[0], columns = tile[1], depth = extents[2];

  OpBuilder b(taskBody.getTerminator());
  Location loc = fn.getLoc();
  auto panel = b.create<RegisterTile>(loc);
  Block &body = panel.getBody().emplaceBlock();
  Type element = b.getF32Type();
  Value lhs = body.addArgument(MemRefType::get({rows, depth}, element), loc);
  Value rhs = body.addArgument(MemRefType::get({depth, columns}, element), loc);
  auto vector = VectorType::get({columns}, element);
  b.setInsertionPointToEnd(&body);
  auto index = [&](int64_t n) { return b.create<arith::ConstantIndexOp>(loc, n); };
  Value zero = index(0), step = index(1);
  Value scalar = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.0));
  Value init = b.create<PanelSplat>(loc, vector, scalar);
  Value limit = index(depth);
  SmallVector<Value> rowCoordinates, initialValues(rows, init);
  for (int64_t row = 0; row < rows; ++row)
    rowCoordinates.push_back(index(row));
  auto loop = b.create<scf::ForOp>(
      loc, zero, limit, step, initialValues,
      [&](OpBuilder &b, Location loc, Value k, ValueRange accumulators) {
        Value right = b.create<PanelRead>(loc, vector, rhs, ValueRange{k});
        SmallVector<Value> next;
        for (auto [row, acc] : llvm::zip_equal(rowCoordinates, accumulators)) {
          Value left = b.create<PanelRead>(loc, element, lhs, ValueRange{row, k});
          Value product = b.create<PanelScale>(loc, vector, left, right);
          next.push_back(b.create<PanelAdd>(loc, vector, acc, product));
        }
        b.create<scf::YieldOp>(loc, next);
      });
  rowCoordinates.append(loop.getResults().begin(), loop.getResults().end());
  b.create<RegisterTileYield>(loc, rowCoordinates);
}

MatrixRouting matrixRouting(Operation &domain) {
  MatrixRouting result;
  auto fn = domain.getParentOfType<func::FuncOp>();
  auto &dot = calculation(domain);
  auto slot = [](Value v) { return cast<BlockArgument>(v).getArgNumber(); };
  if (Value offsets = kir::contractOffsets(dot)) {
    result.offsetsSlot = slot(offsets);
    result.offsetsStride =
        fn.getArgAttrOfType<DenseI64ArrayAttr>(slot(offsets), "cpu.strides")[0];
  }
  if (Value routes = kir::contractRoutes(dot)) {
    result.routesSlot = slot(routes);
    result.routesStride =
        fn.getArgAttrOfType<DenseI64ArrayAttr>(slot(routes), "cpu.strides")[0];
    result.multiplicity = fn.getArgAttrOfType<DenseI64ArrayAttr>(
        slot(domain.getOperand(0)), "cpu.shape")[1];
  }
  return result;
}

std::pair<Value, Value> routedPanel(HostBuilder &host, Value lo, Value hi,
                                   Value tileOffset, Value routeCount) {
  auto zero = host.index(0), one = host.index(1);
  auto neg = [&](Value v) { return host.cmp(arith::CmpIPredicate::slt, v, zero); };
  Block *parts = host.loop(host.select(neg(lo), zero, one),
                           host.select(neg(hi), one, host.index(2)), one);
  host.enter(parts);
  Value wrapped = host.cmp(arith::CmpIPredicate::eq, parts->getArgument(0), zero);
  Value start = host.select(wrapped, host.add(routeCount, lo),
                            host.select(neg(lo), zero, lo));
  Value end = host.select(wrapped, host.add(routeCount, host.min(hi, zero)), hi);
  Value row = host.add(start, tileOffset);
  host.enter(host.guard(host.cmp(arith::CmpIPredicate::slt, row, end)));
  return {row, end};
}

MatrixBuffers::MatrixBuffers(func::FuncOp fn) {
  for (auto &op : fn.front()) {
    if (isa<AllocBuffer>(op))
      allocations.push_back(&op);
    else if (isa<ReleaseBuffer>(op))
      releases.push_back(&op);
    else if (auto prep = dyn_cast<PreparePanels>(op)) {
      preparations.push_back(&op);
      auto kind = prep.getKind();
      if (kind == "widen-lhs-f32")
        streamLeft = &op;
      if (kind == "widen-pack-rhs-f32")
        streamRight = &op;
    }
  }
}

void bindWorkspaceLifetime(func::FuncOp fn, bool stream) {
  Builder b(fn.getContext());
  SmallVector<Value> cleanup;
  SmallVector<int64_t> cleanupSlots;
  for (auto &op : fn.front()) {
    if (auto alloc = dyn_cast<AllocBuffer>(op)) {
      int64_t slot = llvm::StringSwitch<int64_t>(alloc.getRole())
                         .Case("lhs-panels", 0)
                         .Case("rhs-panels", 1)
                         .Case("routed-lhs", 2)
                         .Default(3);
      alloc.setWorkspaceSlotAttr(b.getI64IntegerAttr(slot));
      Type storage = b.getIntegerType(alloc.getElementBytes() == 2 ? 16 : 8,
                                      /*isSigned=*/false);
      if (alloc.getElementBytes() == 4)
        storage = b.getF32Type();
      alloc.setStorageTypeAttr(TypeAttr::get(storage));
      if (stream && slot < 2) {
        alloc.setStreamLocalAttr(b.getUnitAttr());
        continue;
      }
      alloc.getCleanupMutable().assign(cleanup);
      if (!cleanupSlots.empty())
        alloc.setCleanupSlotsAttr(b.getDenseI64ArrayAttr(cleanupSlots));
      if (alloc.getPlacement() == "heap") {
        cleanup.push_back(alloc.getBuffer());
        cleanupSlots.push_back(slot);
      }
    } else if (auto release = dyn_cast<ReleaseBuffer>(op)) {
      auto alloc = release.getBuffer().getDefiningOp<AllocBuffer>();
      release.setWorkspaceSlotAttr(alloc.getWorkspaceSlotAttr());
    }
  }
}

MatrixWorkspace MatrixBuffers::bindWorkspace(OpBuilder &b) const {
  MatrixWorkspace workspace;
  for (auto *op : allocations) {
    auto alloc = cast<AllocBuffer>(op);
    if (alloc.getStreamLocal())
      continue;
    auto bound = cast<AllocBuffer>(b.clone(*op, workspace.binding));
    Value ptr = bound.getBuffer();
    ptr.setType(b.getIndexType());
    int64_t slot = *alloc.getWorkspaceSlot();
    workspace.slots[slot] = ptr;
    if (alloc.getPlacement() == "heap") {
      workspace.heapBuffers.push_back(ptr);
      workspace.heapSlots.push_back(slot);
    }
  }
  return workspace;
}

void MatrixBuffers::releaseWorkspace(OpBuilder &b,
                                     MatrixWorkspace &workspace) const {
  for (auto *op : releases)
    if (workspace.binding.contains(cast<ReleaseBuffer>(op).getBuffer()))
      b.clone(*op, workspace.binding);
}

void MatrixBuffers::addHostRequirements(OperationState &hfnState,
                                        Operation &dot,
                                        StringRef packing) const {
  Builder b(dot.getContext());
  auto inputType = [](Value v) {
    return cast<ShapedType>(v.getType()).getElementType();
  };
  bool needsWidening = packing == "mapped-right-per-call" ||
                       packing == "mapped-f32-panels" ||
                       packing == "f32-panels-per-call";
  bool usesBf16Math = needsWidening && inputType(dot.getOperand(0)).isBF16();
  bool usesF16Math = needsWidening && inputType(dot.getOperand(0)).isF16();
  bool usesMx8Math = (packing == "decoded-f32-per-call");
  bool usesU16PackTranspose = false;
  SmallVector<Attribute, 4> quantFormatAttrs;
  for (Operation *pop : preparations) {
    StringRef pk = pop->getAttrOfType<StringAttr>("kind").getValue();
    if (pk == "widen-lhs-f32") {
      Type dt = inputType(pop->getOperand(0));
      if (dt.isBF16())
        usesBf16Math = true;
      else if (dt.isF16())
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

  hfnState.addAttribute("uses_bf16_math", b.getBoolAttr(usesBf16Math));
  if (dot.walk([](arith::MinimumFOp) { return WalkResult::interrupt(); })
          .wasInterrupted())
    hfnState.addAttribute("uses_minimumf", b.getUnitAttr());
  hfnState.addAttribute("uses_f16_math", b.getBoolAttr(usesF16Math));
  hfnState.addAttribute("uses_mx8_math", b.getBoolAttr(usesMx8Math));
  hfnState.addAttribute("uses_u16_pack_transpose",
                        b.getBoolAttr(usesU16PackTranspose));
  if (!quantFormatAttrs.empty())
    hfnState.addAttribute("quant_formats", b.getArrayAttr(quantFormatAttrs));
}

LogicalResult MatrixBuffers::prepare(
    OpBuilder &b, Block *team,
    llvm::function_ref<LogicalResult(Operation *, bool)> emit) const {
  for (auto [i, prep] : llvm::enumerate(preparations)) {
    OpBuilder::InsertionGuard save(b);
    b.setInsertionPoint(team->getTerminator());
    if (failed(emit(prep, i + 1 < preparations.size())))
      return failure();
  }
  return success();
}
Value PanelHost::input(unsigned i) const {
  return arguments[cast<BlockArgument>(prep.getOperand(i)).getArgNumber()];
}
DenseI64ArrayAttr PanelHost::strides(unsigned i) const {
  return prep.getParentOfType<func::FuncOp>()
      .getArgAttrOfType<DenseI64ArrayAttr>(
          cast<BlockArgument>(prep.getOperand(i)).getArgNumber(),
          "cpu.strides");
}
Type PanelHost::element(unsigned i) const {
  return cast<MemRefType>(prep.getOperand(i).getType()).getElementType();
}
Type PanelHost::inputStorage() const {
  return element(0).isF32() ? Type(b.getF32Type())
                            : Type(b.getIntegerType(16, false));
}
void PanelHost::widenInput(Value destIndex, Value source, Value sourceIndex) {
  auto type = element(0);
  host.element(type.isBF16()  ? "expand_bf"
               : type.isF16() ? "expand_f16"
                              : "assign",
               dest, destIndex, b.getF32Type(), source, sourceIndex,
               inputStorage(), 4);
}
void PanelHost::mappedWindow(Block *group, DenseI64ArrayAttr outputShape,
                             Loop simd, llvm::function_ref<Value()> scratch,
                             Store store) {
  Location loc = prep.getLoc();
  Type f32Ty = b.getF32Type();
  auto pk = prep.getAttrOfType<StringAttr>("kind");

  int64_t H = std::max<int64_t>(1, outputShape[2]);
  int64_t chunks = std::max<int64_t>(1, outputShape[1]);
  int64_t hg = prep.getAttrOfType<IntegerAttr>("head_group").getInt();
  auto idxVal = [&](unsigned idx, ArrayRef<Value> coords) -> Value {
    auto st = strides(idx);
    Value acc = zero;
    for (auto [ax, cv] : llvm::enumerate(coords))
      if (st[ax] != 0)
        acc = host.add(acc, host.mul(cv, host.index(st[ax])));
    return acc;
  };
  host.enter(group);
  Value gIv = group->getArgument(0);
  Value headV = host.rem(gIv, host.index(H));
  Value chunkV = host.rem(host.div(gIv, host.index(H)), host.index(chunks));
  Value batchV = host.div(host.div(gIv, host.index(H)), host.index(chunks));
  Value groupV = host.div(headV, host.index(hg));

  auto &srcBb = prep.getRegion(0).front();
  Type inputElement = srcBb.getArgument(0).getType();
  Operation *term = srcBb.getTerminator();
  auto kCut = intentdsl::cpu::panelMapCut(prep);
  bool canFissionK = !kCut.empty();

  Value ld3 =
      host.load(input(2), idxVal(2, {batchV, headV, chunkV, host.index(k - 1)}),
                f32Ty, srcBb.getArgument(3).getType());
  Type dstElemTy =
      pk == "map-window-rhs-f32" ? f32Ty : term->getOperand(0).getType();
  auto projected = [&](Value v) -> Value {
    if (dstElemTy.isF32() && v.getType().isF16())
      return b.create<arith::ExtFOp>(loc, dstElemTy, v);
    return v;
  };
  auto loadInvariants = [&](IRMapping &mapping, Value row) {
    for (unsigned arg : {1u, 2u}) {
      auto value =
          host.load(input(arg), idxVal(arg, {batchV, headV, chunkV, row}),
                    f32Ty, srcBb.getArgument(arg).getType());
      mapping.map(srcBb.getArgument(arg), value);
    }
    mapping.map(srcBb.getArgument(3), ld3);
    for (auto &op : srcBb.without_terminator())
      if (!op.hasAttr("cpu.panel_column"))
        b.clone(op, mapping);
  };
  SmallVector<Value> buffers;
  if (canFissionK) {
    for (size_t i = 0; i < kCut.size(); ++i)
      buffers.push_back(scratch());
    auto *loop = host.loop(zero, depth, one);
    host.enter(loop);
    IRMapping first;
    auto row = loop->getArgument(0);
    loadInvariants(first, row);
    for (auto [v, buf] : llvm::zip_equal(kCut, buffers))
      store(first.lookup(v), buf, row, f32Ty, false);
    host.enter(group);
  }
  Block *loop = host.loop(zero, depth, one);
  host.enter(loop);
  Value row = loop->getArgument(0);
  IRMapping mapping;
  if (canFissionK) {
    mapping.map(srcBb.getArgument(3), ld3);
    for (auto [v, buf] : llvm::zip_equal(kCut, buffers))
      mapping.map(v, host.load(buf, row, f32Ty, v.getType()));
  } else {
    loadInvariants(mapping, row);
  }
  Block *lanes = simd(zero, columns, one);
  host.enter(lanes);
  Value col = lanes->getArgument(0);
  Value addr =
      idxVal(0, {batchV, host.add(host.mul(chunkV, depth), row), groupV, col});
  mapping.map(srcBb.getArgument(0),
              host.load(input(0), addr, inputElement, inputElement));
  for (auto &op : srcBb.without_terminator())
    if (op.hasAttr("cpu.panel_column"))
      b.clone(op, mapping);
  Value offset =
      host.add(host.mul(host.add(host.mul(gIv, depth), row), columns), col);
  auto result = term->getOperand(0);
  store(projected(mapping.lookup(result)), dest, offset, dstElemTy,
        dstElemTy.isF32() && result.getType().isBF16());
}
LogicalResult PanelHost::pack(
    llvm::function_ref<Block *(llvm::function_ref<Value()>, bool, bool)> outer) {
  auto kind = prep.getAttrOfType<StringAttr>("kind").getValue();
  bool vnni = kind == "pack-vnni";
  SmallVector<Value> bounds = {Value{}, zero,  one,         rows,
                               columns, depth, tileColumns, columnTiles};
  if (vnni) {
    auto word = prep.getAttrOfType<IntegerAttr>("k_block").getInt();
    bounds.push_back(host.index(llvm::alignTo(k, word)));
    bounds.push_back(host.index(k / word * word));
    bounds.push_back(host.index(word));
  }
  bool separateTeam = prep.hasAttr("cpu.pack_separate_team");
  auto count = [&]() {
    if (kind == "decode-quant-block-rhs")
      return columnTiles;
    if (kind == "decode-quant-block-lhs" || separateTeam)
      return rows;
    return host.index(
        prep.getAttrOfType<IntegerAttr>("cpu.pack_iterations").getInt());
  };
  auto *block = outer(count, vnni, separateTeam);
  host.enter(block);
  bounds[0] = block->getArgument(0);
  SmallVector<Value> sources;
  for (unsigned i = 0; i + 1 < prep.getNumOperands(); ++i)
    sources.push_back(input(i));
  return inlinePanelLoop(b, prep, sources, dest, bounds);
}
} // namespace intentdsl::cpu
