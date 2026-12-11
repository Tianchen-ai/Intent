#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"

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
    auto name = op.getName().getStringRef();
    if (name == "cpu.alloc_buffer")
      allocations.push_back(&op);
    else if (name == "cpu.release_buffer")
      releases.push_back(&op);
    else if (name == "cpu.prepare_panels") {
      preparations.push_back(&op);
      auto kind = op.getAttrOfType<StringAttr>("kind");
      if (kind == "widen-lhs-f32")
        streamLeft = &op;
      if (kind == "widen-pack-rhs-f32")
        streamRight = &op;
    }
  }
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
void PanelHost::decodeBlock(Block *work, bool left) {
  Type f32Ty = b.getF32Type(), u8Ty = b.getIntegerType(8, false);
  if (left) {
    auto stA = strides(0);
    auto stS = strides(1);
    auto scaleType = element(1);
    int64_t scCode = scaleType.isF16() ? 1 : (scaleType.isBF16() ? 2 : 0);
    int64_t scBytes = scaleType.isF32()
                          ? 4
                          : (scaleType.isF16() || scaleType.isBF16() ? 2 : 1);

    host.enter(work);
    Value rIv = work->getArgument(0);
    Value dstPtr = host.address(f32Ty, false, dest, host.mul(rIv, depth));
    Value srcPtr =
        host.address(u8Ty, true, input(0), host.mul(rIv, host.index(stA[0])));
    Value scPtr = host.address(u8Ty, true, input(1),
                               host.mul(rIv, host.index(stS[0] * scBytes)));
    host.span("decode_quant_block_lhs", {dstPtr, srcPtr, scPtr, depth}, 4,
              {stA[1], stA[2], stS[1], scCode}, prep.getAttr("format"));
  } else {
    auto stB = strides(0);
    auto stS = strides(1);
    auto scaleType = element(1);
    int64_t scCode = scaleType.isF16() ? 1 : (scaleType.isBF16() ? 2 : 0);
    int64_t colAx =
        prep.getAttrOfType<IntegerAttr>("scale_column_axis").getInt();

    host.enter(work);
    Value pIv = work->getArgument(0);
    Value cV = host.mul(pIv, tileColumns);
    Value validV = host.min(host.sub(columns, cV), tileColumns);
    Value dstPtr =
        host.address(f32Ty, false, dest, host.mul(pIv, host.index(k * nr)));
    host.span("decode_quant_block_rhs",
              {dstPtr, input(0), input(1), cV, validV, tileColumns, depth}, 4,
              {stB[0], stB[1], stB[2], stS[0], stS[1], scCode, colAx},
              prep.getAttr("format"));
  }
}
void PanelHost::gatherRows(Block *work, int64_t mult) {
  auto stA = strides(0), stR = strides(2);
  Type type = element(0), f32Ty = b.getF32Type(), i32Ty = b.getI32Type();
  Type u16Ty = b.getIntegerType(16, false), u8Ty = b.getIntegerType(8, false);
  bool wide =
      prep.getAttrOfType<StringAttr>("kind") == "gather-widen-routed-lhs-f32";
  int64_t ak = prep.getAttrOfType<IntegerAttr>("lhs_k").getInt();
  host.enter(work);
  Value rIv = work->getArgument(0);
  Value routeDest =
      host.loadIndex(input(2), host.mul(rIv, host.index(stR[0])), i32Ty);
  auto shape = prep.getParentOfType<func::FuncOp>().getArgAttrOfType<DenseI64ArrayAttr>(
      cast<BlockArgument>(prep.getOperand(0)).getArgNumber(), "cpu.shape");
  auto live = host.inRange(routeDest, shape[1 - ak] * mult);
  Value srcV = host.div(host.select(live, routeDest, zero), host.index(mult));
  if (wide) {
    Value fromPtr = host.address(u16Ty, true, input(0),
                                 host.mul(srcV, host.index(stA[1 - ak])));
    Value toPtr = host.address(f32Ty, false, dest, host.mul(rIv, depth));
    Block *kBb = host.loop(zero, depth, one);
    host.enter(kBb);
    Value kIv = kBb->getArgument(0);
    host.element(type.isBF16() ? "expand_bf" : "expand_f16", toPtr, kIv, f32Ty,
                 fromPtr, host.mul(kIv, host.index(stA[ak])), u16Ty, 4);
  } else {
    int64_t bytes = type.getIntOrFloatBitWidth() / 8;
    Value fromPtr = host.address(
        u8Ty, true, input(0), host.mul(srcV, host.index(stA[1 - ak] * bytes)));
    Value toPtr =
        host.address(u8Ty, false, dest, host.mul(rIv, host.index(k * bytes)));
    if (stA[ak] == 1) {
      host.span("memcpy", {toPtr, fromPtr, depth}, bytes);
    } else {
      Block *kBb = host.loop(zero, depth, one);
      host.enter(kBb);
      Value kIv = kBb->getArgument(0);
      host.copyElement(
          host.address(u8Ty, false, toPtr, host.mul(kIv, host.index(bytes))),
          host.address(u8Ty, true, fromPtr,
                       host.mul(kIv, host.index(stA[ak] * bytes))),
          bytes);
    }
  }
}
LogicalResult PanelHost::pack(llvm::function_ref<Block *(int64_t, bool)> outer) {
  bool vnni = prep.getAttrOfType<StringAttr>("kind") == "pack-vnni";
  SmallVector<Value> bounds = {Value{}, zero,  one,         rows,
                               columns, depth, tileColumns, columnTiles};
  if (vnni) {
    auto word = prep.getAttrOfType<IntegerAttr>("k_block").getInt();
    bounds.push_back(host.index(llvm::alignTo(k, word)));
    bounds.push_back(host.index(k / word * word));
    bounds.push_back(host.index(word));
  }
  auto *block = outer(
      prep.getAttrOfType<IntegerAttr>("cpu.pack_iterations").getInt(), vnni);
  host.enter(block);
  bounds[0] = block->getArgument(0);
  return inlinePanelLoop(b, prep, input(0), dest, bounds);
}
} // namespace intentdsl::cpu
