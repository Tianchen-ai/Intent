#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerChoice.h"
#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/Support/JSON.h"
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
enum class PanelAddressMode {
  View, SourceBytes, FloatElements, WordElements, WholeRows,
  ColumnPanels, Members, PrivateOutput,
};

struct PanelParameter {
  Value source;
  Type element;
  SmallVector<int64_t> extents, axes, strides;
  SmallVector<OriginTerm> origin;
  PanelStorage storage = PanelStorage::Argument;
  bool writes = false;
  int64_t privateBytes = 0;
  PanelAddressMode addressMode = PanelAddressMode::SourceBytes;
  int64_t addressScale = 1;
};

Type panelArgumentElement(func::FuncOp fn, Value source) {
  Type element = cast<MemRefType>(source.getType()).getElementType();
  auto abi = llvm::cantFail(
      llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi")));
  auto slot = cast<BlockArgument>(source).getArgNumber();
  StringRef dtype = *(*abi.getAsArray())[slot].getAsObject()->getString("dtype");
  if (auto integer = dyn_cast<IntegerType>(element);
      integer && dtype.starts_with("u"))
    return IntegerType::get(fn.getContext(), integer.getWidth(),
                            IntegerType::Unsigned);
  return element;
}

RankedTensorType panelCarrier(PanelView view, Type element) {
  return RankedTensorType::get(view.getView().getType().getShape(), element,
                               PanelEncodingAttr::get(element.getContext(),
                                                      view.getAxesAttr(), false));
}

SmallVector<OriginTerm> panelOriginTerms(PanelView view) {
  SmallVector<OriginTerm> terms;
  ArrayRef<int64_t> origin = view.getOrigin();
  for (size_t i = 0; i < origin.size(); i += 2)
    terms.push_back({static_cast<PanelCoord>(origin[i]), origin[i + 1]});
  return terms;
}
} // namespace

LogicalResult materializeMatrixPanelViews(func::FuncOp fn, bool blockedViews) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return success();
  Block &body = task->getRegion(0).front();
  if (!body.getOps<PanelView>().empty())
    return success();
  Operation &domain = body.front();
  Operation &dot = calculation(domain);
  if (!domain.hasAttr("cpu.implementation"))
    return success();

  OpBuilder b(body.getTerminator());
  auto extents = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  auto shape = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.panel_extents");
  auto packing = domain.getAttrOfType<StringAttr>("cpu.packing");
  StringRef pack = packing ? packing.getValue() : StringRef{};
  int64_t m = extents[0], n = extents[1], k = extents[2];
  int64_t mr = tile[0], nr = tile[1];
  int64_t rows = shape[0], cols = shape[1];
  bool routed = domain.hasAttr("cpu.route_storage");
  auto geometry = readPackedPanelGeometry(domain);
  auto slot = [](Value v) { return cast<BlockArgument>(v).getArgNumber(); };
  auto elementType = [&](Value source) { return panelArgumentElement(fn, source); };
  auto argument = [&](Value source, ArrayRef<int64_t> ext,
                      ArrayRef<int64_t> axes, ArrayRef<PanelCoord> coordinate,
                      ArrayRef<int> panelAxes) {
    PanelParameter param{source, elementType(source)};
    param.extents.assign(ext.begin(), ext.end());
    param.axes.assign(axes.begin(), axes.end());
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot(source),
                                                         "cpu.strides");
    for (auto [axis, coord] : llvm::enumerate(coordinate))
      if (coord != PanelCoord::Zero && (blockedViews || strides[axis] != 0))
        param.origin.push_back({coord, strides[axis]});
    for (int axis : panelAxes)
      param.strides.push_back(strides[axis]);
    return param;
  };

  SmallVector<PanelParameter, 4> params;
  if (k != 0 || !blockedViews) {
    if (auto contract = dyn_cast<MatrixContract>(dot)) {
      auto lhs = readContractLayout(domain, 0);
      auto rhs = readContractLayout(domain, 1);
      if (failed(lhs) || failed(rhs))
        return failure();
      auto a = argument(contract.getLhs(), {rows, k}, {1, 3}, lhs->origin,
                        lhs->axes);
      auto c = argument(contract.getRhs(), {k, cols}, {3, 2}, rhs->origin,
                        rhs->axes);
      bool widen = pack == "f32-panels-per-call";
      bool pack32 = pack == "vnni-pack32-panels";
      if (routed) {
        a.storage = PanelStorage::Members;
        a.origin = {{PanelCoord::Row, k}};
        a.strides = {k, 1};
        a.addressMode = PanelAddressMode::Members;
      } else if (widen) {
        a.storage = PanelStorage::Left;
        a.origin.clear();
        if (contract.getLhsBatchAttr().getInt() >= 0)
          a.origin.push_back({PanelCoord::Group, m * geometry.lhsRowStride});
        a.origin.push_back({PanelCoord::Src, geometry.lhsRowStride});
        a.strides = {geometry.lhsRowStride, 1};
        a.addressMode = PanelAddressMode::WholeRows;
      }
      if (widen)
        a.element = c.element = b.getF32Type();
      if (!pack.empty()) {
        int64_t packedDepth = pack32 || pack == "signed-dot4-panels"
                                  ? geometry.rhsStorageDepth
                                  : k;
        c.storage = PanelStorage::Right;
        c.origin.clear();
        if (contract.getRhsBatchAttr().getInt() >= 0)
          c.origin.push_back({PanelCoord::Group,
                              static_cast<int64_t>(llvm::divideCeil(n, nr)) *
                                  packedDepth * nr});
        c.origin.push_back({PanelCoord::ColumnTile, packedDepth * nr});
        c.strides = {nr, 1};
        c.addressMode = PanelAddressMode::ColumnPanels;
        c.addressScale = packedDepth * nr;
        if (pack != "signed-dot4-panels")
          c.addressScale *= cast<MemRefType>(contract.getRhs().getType())
                                .getElementTypeBitWidth() / 8;
        if (widen)
          c.addressScale = packedDepth * nr * 4;
      }
      if (pack32 && blockedViews) {
        int64_t group = geometry.rhsReductionGroup;
        a.extents = {rows, k / group, group};
        a.axes = {1, 3, 4};
        a.strides = {a.strides[0], group, 1};
        c.extents = {k / group, cols, group};
        c.axes = {3, 2, 4};
        c.strides = {nr * group, group, 1};
      }
      params.push_back(std::move(a));
      params.push_back(std::move(c));
    } else if (auto window = dyn_cast<MatrixWindowContract>(dot)) {
      auto a = argument(window.getLhs(), {rows, k}, {1, 3},
                        {PanelCoord::Batch, PanelCoord::ChunkTimesK,
                         PanelCoord::Head, PanelCoord::Src},
                        {3, 1});
      PanelParameter c{window.getRhs(),
                       blockedViews
                           ? window.getMap().front().back().getOperand(0).getType()
                           : elementType(window.getRhs()),
                       {k, cols}, {3, 2}, {n, 1},
                       {{PanelCoord::Group, k * n}, {PanelCoord::Col, 1}},
                       PanelStorage::Right};
      if (pack == "mapped-right-per-call")
        c.addressMode = c.element.isF32() ? PanelAddressMode::FloatElements
                                         : PanelAddressMode::WordElements;
      if (pack == "mapped-f32-panels") {
        a.element = c.element = b.getF32Type();
        a.storage = PanelStorage::Left;
        a.origin = {{PanelCoord::Group, m * k}, {PanelCoord::Src, k}};
        a.strides = {k, 1};
        a.addressMode = c.addressMode = PanelAddressMode::FloatElements;
      }
      params.push_back(std::move(a));
      params.push_back(std::move(c));
    } else if (isa<MatrixScaledContract>(dot) ||
               (isa<MatrixQuantContract>(dot) && pack == "decoded-f32-panels")) {
      bool quant = isa<MatrixQuantContract>(dot);
      if (quant) {
        StringRef format = cast<MatrixQuantContract>(dot).getFormat();
        const auto *spec = kir::lookupQuantFormat(format);
        if (!spec || spec->roleLayout != kir::QuantRoleLayout::BlockScaledPair ||
            (blockedViews && format != "mxfp4"))
          return dot.emitError("unsupported software-quantized CPU contraction");
      }
      params.push_back({dot.getOperand(0), b.getF32Type(), {rows, k}, {1, 3},
                        {k, 1}, {{PanelCoord::Src, k}}, PanelStorage::Left,
                        false, 0, PanelAddressMode::FloatElements});
      int64_t rhsStride = quant ? nr : n;
      OriginTerm rhsOrigin = quant && blockedViews
                                 ? OriginTerm{PanelCoord::ColumnTile, k * nr}
                                 : OriginTerm{PanelCoord::Col, 1};
      params.push_back({dot.getOperand(2), b.getF32Type(), {k, cols}, {3, 2},
                        {rhsStride, 1}, {rhsOrigin}, PanelStorage::Right, false, 0,
                        quant ? PanelAddressMode::ColumnPanels
                              : PanelAddressMode::FloatElements,
                        k * nr * 4});
    } else {
      return dot.emitError("unsupported CPU panel contraction");
    }
  }

  Value dst = domain.getOperand(0);
  auto dstType = cast<MemRefType>(dst.getType());
  int rank = dstType.getRank();
  for (Value bias : MatrixEpilogue(domain).biases())
    params.push_back(
        rank == 1 ? argument(bias, {rows}, {1}, {PanelCoord::Dest}, {0})
                  : argument(bias, {cols}, {2}, {PanelCoord::Col}, {0}));

  PanelParameter output;
  if (isa<MatrixWindowContract>(dot))
    output = argument(dst, {rows, cols}, {1, 2},
                      {PanelCoord::Batch, PanelCoord::Chunk, PanelCoord::Head,
                       PanelCoord::Dest, PanelCoord::Col}, {3, 4});
  else if (routed)
    output = {dst, elementType(dst), {rows, cols}, {1, 2}, {nr, 1}, {},
              PanelStorage::PrivateOutput, true,
              mr * nr * dstType.getElementTypeBitWidth() / 8,
              PanelAddressMode::PrivateOutput};
  else if (rank == 1)
    output = argument(dst, {rows}, {1}, {PanelCoord::Dest}, {0});
  else if (rank == 2)
    output = argument(dst, {rows, cols}, {1, 2}, {PanelCoord::Dest, PanelCoord::Col},
                      {0, 1});
  else
    output = argument(dst, {rows, cols}, {1, 2},
                      {PanelCoord::Group, PanelCoord::Dest, PanelCoord::Col},
                      {1, 2});
  output.writes = true;
  params.push_back(std::move(output));

  for (const auto &param : params) {
    SmallVector<int64_t> dims, origin;
    for (int64_t extent : param.extents)
      dims.push_back(extent < 0 ? ShapedType::kDynamic : extent);
    for (auto [coord, stride] : param.origin)
      origin.append({static_cast<int64_t>(coord), stride});
    b.create<PanelView>(
        domain.getLoc(), MemRefType::get(dims, param.element), param.source,
        TypeAttr::get(param.element), b.getI32IntegerAttr(static_cast<int32_t>(param.storage)),
        b.getDenseI64ArrayAttr(param.extents), b.getDenseI64ArrayAttr(param.axes),
        b.getDenseI64ArrayAttr(param.strides), b.getDenseI64ArrayAttr(origin),
        b.getBoolAttr(param.writes), b.getI64IntegerAttr(param.privateBytes),
        b.getI32IntegerAttr(static_cast<int32_t>(
            blockedViews ? PanelAddressMode::View : param.addressMode)),
        b.getI64IntegerAttr(param.addressScale));
  }
  return success();
}

namespace {
void assumePanelShape(OpBuilder &b, Location loc, Operation &domain,
                      Value rows, Value columns) {
  auto tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  std::array<Value, 2> dimensions{rows, columns};
  for (auto [value, bound] : llvm::zip_equal(
           dimensions, tile.asArrayRef().take_front(2))) {
    if (bound <= 0)
      continue;
    for (int64_t limit : {int64_t(0), bound}) {
      auto constant = b.create<arith::ConstantIndexOp>(loc, limit);
      constant->setAttr("cpu.register_tile", b.getUnitAttr());
      b.create<PanelAssume>(loc, value, constant, limit != 0);
    }
  }
}

void materializeSoftwarePanel(OpBuilder &b, Location loc, Block &body,
                              MutableArrayRef<PanelView> views, Operation &domain) {
  SmallVector<Value> panels;
  for (PanelView view : views)
    panels.push_back(body.addArgument(view.getView().getType(), loc));
  Value rows = body.addArgument(b.getIndexType(), loc);
  Value columns = body.addArgument(b.getIndexType(), loc);
  assumePanelShape(b, loc, domain, rows, columns);
  auto extents = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  int64_t depth = extents[2];
  unsigned firstBias = depth == 0 ? 0 : 2;
  Type accumulator = b.getF32Type();
  if (depth != 0) {
    if (views[0].getElementType().isInteger(8))
      accumulator = b.getI32Type();
  } else if (auto contract = dyn_cast<MatrixContract>(calculation(domain))) {
    auto fn = domain.getParentOfType<func::FuncOp>();
    if (panelArgumentElement(fn, contract.getLhs()).isSignlessInteger(8))
      accumulator = b.getI32Type();
  }
  auto index = [&](int64_t n) {
    auto constant = b.create<arith::ConstantIndexOp>(loc, n);
    constant->setAttr("cpu.register_tile", b.getUnitAttr());
    return constant;
  };
  auto zeroAccumulator = [&]() {
    auto zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(accumulator));
    zero->setAttr("cpu.register_tile", b.getUnitAttr());
    return zero;
  };
  bool columnAxis = views.back().getAxes().size() == 2;
  int64_t n = columnAxis ? views.back().getView().getType().getDimSize(1) : 1;
  auto rowCarrier = [&](Type element) {
    return RankedTensorType::get(
        {n}, element,
        PanelEncodingAttr::get(b.getContext(), b.getDenseI64ArrayAttr({2}), false));
  };
  MatrixEpilogue epilogue(domain);
  auto write = [&](Value acc, Value row, Value column) {
    Value biasIndex = columnAxis ? column : row;
    bool scalar = bool(biasIndex);
    Value updated = epilogue.apply(
        b, loc, acc,
        [&](unsigned i) -> Value {
          unsigned slot = firstBias + i;
          Type element = views[slot].getElementType();
          Type carrier = scalar ? element : Type(rowCarrier(element));
          ValueRange coordinates = scalar ? ValueRange(biasIndex) : ValueRange{};
          return b.create<PanelRead>(loc, carrier, panels[slot], coordinates);
        },
        [&](Type element) -> Type { return scalar ? element : rowCarrier(element); });
    SmallVector<Value, 2> coordinates{row};
    if (column)
      coordinates.push_back(column);
    b.create<PanelWrite>(loc, panels.back(), updated, coordinates);
  };

  Value zero = index(0), one = index(1);
  if (depth == 0) {
    auto rowLoop = b.create<scf::ForOp>(loc, zero, rows, one);
    b.setInsertionPoint(rowLoop.getBody()->getTerminator());
    Value initial = zeroAccumulator();
    Value row = rowLoop.getInductionVar();
    if (columnAxis) {
      auto colLoop = b.create<scf::ForOp>(loc, zero, columns, one);
      b.setInsertionPoint(colLoop.getBody()->getTerminator());
      write(initial, row, colLoop.getInductionVar());
    } else {
      write(initial, row, {});
    }
    b.setInsertionPointAfter(rowLoop);
    b.create<BoundPanelYield>(loc, ValueRange{});
    return;
  }

  Value endK = index(depth);
  Type lhs = views[0].getElementType(), rhs = views[1].getElementType();
  Type vector = rowCarrier(accumulator);
  bool pairRows = (lhs.isF32() || lhs.isInteger(8)) &&
                  matrixRouting(domain).offsetsSlot < 0 && extents[0] % 2 == 0 &&
                  n > 0;
  int64_t rowGroup = pairRows ? std::min<int64_t>(tile[0], 2) : 1;
  auto rowLoop = b.create<scf::ForOp>(loc, zero, rows, index(rowGroup));
  b.setInsertionPoint(rowLoop.getBody()->getTerminator());
  Value initial = b.create<PanelSplat>(loc, vector, zeroAccumulator());
  Value row = rowLoop.getInductionVar();
  SmallVector<Value, 2> rowCoordinates{row};
  if (rowGroup == 2)
    rowCoordinates.push_back(b.create<PanelAdd>(loc, b.getIndexType(), row, index(1)));
  SmallVector<Value, 2> init(rowGroup, initial);
  auto loop = b.create<scf::ForOp>(
      loc, zero, endK, one, init,
      [&](OpBuilder &b, Location loc, Value k, ValueRange accumulators) {
        Value right = b.create<PanelRead>(loc, rowCarrier(rhs), panels[1],
                                          ValueRange{k});
        Value bWide = b.create<PanelConvert>(loc, vector, right, false);
        SmallVector<Value, 2> next;
        for (auto [r, acc] : llvm::zip_equal(rowCoordinates, accumulators)) {
          Value left = b.create<PanelRead>(loc, lhs, panels[0], ValueRange{r, k});
          Value aWide = b.create<PanelConvert>(loc, accumulator, left, false);
          Value product = b.create<PanelMultiply>(loc, vector, bWide, aWide);
          next.push_back(b.create<PanelAdd>(loc, vector, acc, product));
        }
        b.create<scf::YieldOp>(loc, next);
      });
  for (auto [r, acc] : llvm::zip_equal(rowCoordinates, loop.getResults()))
    write(acc, r, {});
  b.setInsertionPointAfter(rowLoop);
  b.create<BoundPanelYield>(loc, ValueRange{});
}
} // namespace

LogicalResult materializeMatrixPanelEngines(func::FuncOp fn, bool valuePanels) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return success();
  Block &taskBody = task->getRegion(0).front();
  if (!taskBody.getOps<BoundPanel>().empty())
    return success();
  Operation &domain = taskBody.front();
  auto implementation = domain.getAttrOfType<StringAttr>("cpu.implementation");
  if (!implementation)
    return success();
  auto engine = matrixEngine(domain);
  bool brgemm = engine == MatrixEngine::Brgemm;
  Type brgemmType = brgemmElementType(domain);
  if (brgemm && !brgemmType)
    return domain.emitError("BRGeMM requires a bound element type");
  auto extents = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  Operation &dot = calculation(domain);
  bool valueProduct = valuePanels && extents[2] && domain.hasAttr("cpu.tile_product");
  auto registerTile = dyn_cast<RegisterTile>(domain.getNextNode());
  bool vendorFtz = brgemm && brgemmType.isBF16();
  bool allowFtz = kir::permitsBf16Dot(&dot);
  if (vendorFtz && !allowFtz && (!valuePanels || valueProduct)) {
    if (valuePanels)
      return dot.emitError("BF16 BRGeMM requires input and output FTZ permission");
    auto contract = fn->getAttrOfType<StringAttr>("kir.bf16_dot");
    return dot.emitError("exits/mojo::onednn-brgemm-bf16 requires the native "
                         "BF16 dot contract (exits/mojo::bf16-dot-denormal -> "
                         "kir.bf16_dot=\"native\", got \"")
           << (contract ? contract.getValue() : StringRef("unset"))
           << "\") or subnormal flush permission; authorize with default BF16 "
              "dot semantics, denormal_fp_math=\"preserve-sign\", or "
              "allow_subnormal_ftz=True";
  }

  Location loc = fn.getLoc();
  OpBuilder b(taskBody.getTerminator());
  auto implementationRef = FlatSymbolRefAttr::get(implementation);
  auto panel = b.create<BoundPanel>(loc);
  Block &body = panel.getBody().emplaceBlock();
  b.setInsertionPointToStart(&body);
  if (!valuePanels) {
    buildPointerPanel(b, fn, domain, taskBody, body);
    return success();
  }

  SmallVector<PanelView> views;
  llvm::append_range(views, taskBody.getOps<PanelView>());
  if (!extents[2] || (!valueProduct && !registerTile)) {
    materializeSoftwarePanel(b, loc, body, views, domain);
    if (registerTile)
      registerTile.erase();
    return success();
  }
  PanelView left = views.front(), right = views[1], output = views.back();
  SmallVector<Value> parameters;
  for (PanelView view : views)
    parameters.push_back(body.addArgument(view.getView().getType(), loc));
  Value rowsParam = body.addArgument(b.getIndexType(), loc);
  Value columnsParam = body.addArgument(b.getIndexType(), loc);
  assumePanelShape(b, loc, domain, rowsParam, columnsParam);
  MatrixEpilogue epilogue(domain);
  auto epilogueValue = [&](Value accumulator, auto carrier) {
    return epilogue.apply(
        b, loc, accumulator,
        [&](unsigned i) -> Value {
          unsigned slot = i + 2;
          auto view = views[slot];
          return b.create<PanelRead>(loc, panelCarrier(view, view.getElementType()),
                                     parameters[slot], ValueRange{});
        },
        carrier);
  };
  if (registerTile) {
    auto &registerBody = registerTile.getBody().front();
    IRMapping mapping;
    mapping.map(registerBody.getArgument(0), parameters[0]);
    mapping.map(registerBody.getArgument(1), parameters[1]);
    for (Operation &op : registerBody.without_terminator()) {
      auto *copy = b.clone(op, mapping);
      copy->walk([&](arith::ConstantOp value) {
        value->setAttr("cpu.register_tile", b.getUnitAttr());
      });
    }
    auto results = registerBody.getTerminator()->getOperands();
    size_t rows = results.size() / 2;
    int64_t columns = output.getExtents()[1];
    auto sliceLayout = PanelEncodingAttr::get(b.getContext(),
                                               b.getDenseI64ArrayAttr({2}), true);
    auto sliceType = RankedTensorType::get({columns}, output.getElementType(),
                                            sliceLayout);
    for (auto [row, acc] : llvm::zip_equal(results.take_front(rows),
                                           results.drop_front(rows))) {
      Value slice = b.create<PanelSlice>(loc, sliceType, parameters.back(),
                                         ValueRange{mapping.lookup(row)});
      Value converted = epilogueValue(mapping.lookup(acc), [&](Type element) {
        return VectorType::get({columns}, element);
      });
      b.create<PanelWrite>(loc, slice, converted, ValueRange{});
    }
    registerTile.erase();
    b.create<BoundPanelYield>(loc, ValueRange{});
    return success();
  }

  Value a = b.create<PanelRead>(loc, panelCarrier(left, left.getElementType()),
                                parameters[0], ValueRange{});
  Value c = b.create<PanelRead>(loc, panelCarrier(right, right.getElementType()),
                                parameters[1], ValueRange{});
  bool packedReduction = llvm::is_contained(left.getAxes(), 4);
  Type element = left.getElementType().isInteger(8) ? Type(b.getI32Type())
                                                     : Type(b.getF32Type());
  if (!brgemm && !packedReduction && left.getElementType().isInteger(8)) {
    a = b.create<PanelConvert>(loc, panelCarrier(left, element), a, false);
    c = b.create<PanelConvert>(loc, panelCarrier(right, element), c, false);
  }
  auto reductionAxes = packedReduction ? b.getDenseI64ArrayAttr({3, 4})
                                        : b.getDenseI64ArrayAttr({3});
  auto result = b.create<PanelContract>(
      loc, panelCarrier(output, element), a, c, reductionAxes, TypeAttr::get(element),
      b.getI32IntegerAttr(static_cast<int32_t>(engine)), implementationRef,
      b.getBoolAttr((vendorFtz || engine == MatrixEngine::MatrixBFloat) && allowFtz));
  Value converted = epilogueValue(result, [&](Type element) {
    return panelCarrier(output, element);
  });
  b.create<PanelWrite>(loc, parameters.back(), converted, ValueRange{});
  b.create<BoundPanelYield>(loc, ValueRange{});
  return success();
}

void bindMatrixBody(
    OpBuilder &b, Region &region, ValueRange arguments,
    llvm::function_ref<Type(Type)> convertType) {
  Block &body = region.front();
  IRMapping mapping;
  for (auto [parameter, actual] : llvm::zip_equal(body.getArguments(), arguments))
    mapping.map(parameter, actual);
  for (Operation &op : body.without_terminator()) {
    auto *bound = b.clone(op, mapping);
    if (convertType)
      bound->walk([&](Operation *nested) {
        for (Value result : nested->getResults())
          result.setType(convertType(result.getType()));
        for (Region &region : nested->getRegions())
          for (Block &block : region)
            for (Value argument : block.getArguments())
              argument.setType(convertType(argument.getType()));
      });
  }
}

LogicalResult materializeMatrixSchedule(func::FuncOp fn, const MatrixMachine *matrix) {
  if (!findMatrixTask(fn))
    return success();
  bool valuePanels = matrix && matrix->blockedPanelViews;
  materializeRegisterTile(fn);
  materializePanelPreparations(fn, matrix && matrix->useStreamTailSpan);
  materializeHostPreparations(fn, valuePanels);
  if (failed(materializeMatrixPanelViews(fn, valuePanels)) ||
      failed(materializeMatrixPanelEngines(fn, valuePanels)))
    return failure();
  materializeHostThreadPartition(fn, matrix && matrix->testGridColumnCount);
  materializeRoutedScatter(fn);
  if (valuePanels)
    return materializeValuePanelHost(fn);
  materializeBrgemmPlan(fn);
  return materializePointerPanelHost(fn);
}

LogicalResult bindMatrixExecutable(func::FuncOp fn, const MatrixMachine *matrix) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return fn.emitError("expected a CPU matrix task");
  if (failed(materializeMatrixSchedule(fn, matrix)))
    return failure();
  Block &body = task->getRegion(0).front();
  auto domain = cast<MatrixDomain>(body.front());
  auto implementation = domain->getAttrOfType<StringAttr>("cpu.implementation");
  if (!implementation)
    return domain.emitError("missing bound CPU matrix implementation");
  auto panel = *body.getOps<BoundPanel>().begin();
  auto host = *body.getOps<HostSchedule>().begin();
  Operation &dot = calculation(*domain);
  auto packing = domain->getAttrOfType<StringAttr>("cpu.packing");
  OpBuilder b(&fn.front().front());
  Location loc = fn.getLoc();
  OperationState state(loc, MatrixExecutable::getOperationName());
  state.addAttribute("extents", domain->getAttr("cpu.extents"));
  state.addAttribute("tile", domain->getAttr("cpu.output_tile"));
  state.addAttribute("implementation", FlatSymbolRefAttr::get(implementation));
  state.addAttribute("engine", b.getI32IntegerAttr(static_cast<int32_t>(matrixEngine(*domain))));
  state.addAttribute("denormal_mode", b.getStringAttr(kir::getDenormalFpMath(&dot)));
  state.addAttribute("split_reduction", b.getBoolAttr(domain->hasAttr("cpu.k_block")));
  state.addAttribute("rounds_bf16", b.getBoolAttr(MatrixEpilogue(*domain).roundsBf16()));
  MatrixBuffers(fn).addHostRequirements(state, dot,
                                         packing ? packing.getValue() : StringRef{});
  Block &slots = state.addRegion()->emplaceBlock();
  state.addRegion()->takeBody(panel.getBody());
  state.addRegion()->takeBody(host.getBody());
  auto executable = cast<MatrixExecutable>(b.create(state));
  b.setInsertionPointToStart(&slots);
  for (auto view : body.getOps<PanelView>())
    b.clone(*view);
  b.create<end>(loc);

  SmallVector<Operation *> old;
  for (Operation &op : fn.front())
    if (&op != executable.getOperation() && !isa<func::ReturnOp>(op))
      old.push_back(&op);
  for (Operation *op : llvm::reverse(old))
    op->erase();
  return success();
}

void addMatrixHostRequirements(OperationState &state, MatrixExecutable executable) {
  for (StringRef name : {"uses_bf16_math", "uses_f16_math", "uses_mx8_math",
                         "uses_u16_pack_transpose", "uses_minimumf", "quant_formats"})
    if (Attribute attr = executable->getAttr(name))
      state.addAttribute(name, attr);
}

void materializeHostThreadPartition(func::FuncOp fn, bool testColumnCount) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return;
  Block &taskBody = task->getRegion(0).front();
  if (!taskBody.getOps<HostThreadPartition>().empty())
    return;
  Operation &domain = taskBody.front();
  bool stream = domain.hasAttr("cpu.stream_panel_group");
  bool grid = domain.hasAttr("cpu.grid_2d") &&
              (testColumnCount || domain.hasAttr("cpu.k_block"));
  if (!stream && !grid)
    return;

  Location loc = fn.getLoc();
  OpBuilder b(taskBody.getTerminator());
  auto partition = b.create<HostThreadPartition>(loc);
  Block &body = partition.getBody().emplaceBlock();
  Value rowTiles = body.addArgument(b.getIndexType(), loc);
  Value columnTiles = body.addArgument(b.getIndexType(), loc);
  Value zero = body.addArgument(b.getIndexType(), loc);
  Value one = body.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToStart(&body);
  HostBuilder host(b, loc);
  auto info = b.create<HostThreadInfo>(loc, b.getIndexType(), b.getIndexType());
  Value id = info.getId(), count = info.getCount();
  auto interval = [&](Value tiles, Value thread, Value threads) {
    Value begin = host.div(host.mul(tiles, thread), threads);
    Value end = host.div(host.mul(tiles, host.add(thread, one)), threads);
    return std::pair{begin, end};
  };
  if (stream) {
    auto [lo, hi] = interval(columnTiles, id, count);
    b.create<ThreadPartitionYield>(loc, ValueRange{lo, hi});
    return;
  }

  Value columnThreads;
  auto divisible = [&](int64_t divisor) {
    return host.cmp(arith::CmpIPredicate::eq,
                    host.rem(count, host.index(divisor)), zero);
  };
  if (testColumnCount) {
    auto canSplit = [&](int64_t divisor) {
      Value enough = host.cmp(arith::CmpIPredicate::sge, columnTiles,
                              host.index(divisor));
      return host.bitAnd(divisible(divisor), enough);
    };
    Value can4 = canSplit(4), can2 = canSplit(2);
    columnThreads = host.select(can4, host.index(4),
                                host.select(can2, host.index(2), one));
  } else {
    auto extents = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
    auto tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
    auto columns = llvm::divideCeil(extents[1], tile[1]);
    Value can4 = divisible(4), can2 = divisible(2);
    columnThreads =
        columns >= 4 ? host.select(can4, host.index(4),
                                   host.select(can2, host.index(2), one))
                     : columns >= 2 ? host.select(can2, host.index(2), one) : one;
  }
  Value rowThreads = host.div(count, columnThreads);
  Value column = host.rem(id, columnThreads);
  Value row = host.div(id, columnThreads);
  auto [c0, c1] = interval(columnTiles, column, columnThreads);
  auto [r0, r1] = interval(rowTiles, row, rowThreads);
  b.create<ThreadPartitionYield>(loc, ValueRange{c0, c1, r0, r1});
}

std::array<Value, 4> bindHostThreadPartition(OpBuilder &b, Operation *task,
                                             Value rowTiles, Value columnTiles,
                                             Value zero, Value one) {
  auto partitions = task->getRegion(0).front().getOps<HostThreadPartition>();
  auto &body = (*partitions.begin()).getBody().front();
  IRMapping values;
  std::array<Value, 4> arguments{rowTiles, columnTiles, zero, one};
  for (auto [parameter, arg] : llvm::zip_equal(body.getArguments(), arguments))
    values.map(parameter, arg);
  for (auto &op : body.without_terminator())
    b.clone(op, values);
  std::array<Value, 4> bounds{};
  for (auto [i, value] : llvm::enumerate(body.getTerminator()->getOperands()))
    bounds[i] = values.lookup(value);
  return bounds;
}

void materializeBrgemmPlan(func::FuncOp fn) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return;
  Block &taskBody = task->getRegion(0).front();
  Operation &domain = taskBody.front();
  if (matrixEngine(domain) != MatrixEngine::Brgemm ||
      !taskBody.getOps<BrgemmPlan>().empty())
    return;
  auto rowsAndColumns = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  auto extents = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto split = domain.getAttrOfType<IntegerAttr>("cpu.k_block");
  auto routing = matrixRouting(domain);
  Type inputType = brgemmElementType(domain);
  SmallVector<PanelView> views;
  llvm::append_range(views, taskBody.getOps<PanelView>());

  Location loc = fn.getLoc();
  OpBuilder b(taskBody.getTerminator());
  auto plan = b.create<BrgemmPlan>(loc);
  Block &body = plan.getBody().emplaceBlock();
  b.setInsertionPointToStart(&body);
  auto arg = [&] { return body.addArgument(b.getIndexType(), loc); };
  Value zero = arg(), one = arg(), m = arg(), n = arg(), k = arg(), groups = arg();
  Value panelWidth = arg(), jobs = arg();
  Value offsets;
  if (routing.offsetsSlot >= 0)
    offsets = body.addArgument(fn.getArgument(routing.offsetsSlot).getType(), loc);
  SmallVector<Value> cleanup;
  SmallVector<int64_t> slots;
  for (AllocBuffer buffer : fn.getOps<AllocBuffer>())
    if (buffer.getPlacement() == "heap" && !buffer.getStreamLocal()) {
      cleanup.push_back(arg());
      slots.push_back(*buffer.getWorkspaceSlot());
    }
  b.create<BrgemmPlanDecl>(loc, bool(split));
  auto endOp = b.create<end>(loc);
  b.setInsertionPoint(endOp);
  HostBuilder host(b, loc);
  Block *ifWork = host.guard(host.bitAnd(host.cmp(arith::CmpIPredicate::sgt, jobs, zero),
                                          host.cmp(arith::CmpIPredicate::sgt, k, zero)));
  host.enter(ifWork);
  if (offsets) {
    Block *groupLoop = host.loop(zero, groups, one);
    host.enter(groupLoop);
    Value group = groupLoop->getArgument(0);
    Value hi = host.loadIndex(
        offsets, host.mul(host.add(group, one), host.index(routing.offsetsStride)),
        b.getI32Type());
    Value lo = host.loadIndex(offsets, host.mul(group, host.index(routing.offsetsStride)),
                               b.getI32Type());
    b.create<BrgemmMarkRows>(loc, host.sub(hi, lo));
    host.enter(ifWork);
  } else {
    b.create<BrgemmMarkRows>(loc, m);
  }
  Block *columns = host.loop(zero, host.index(2), one);
  host.enter(columns);
  Value columnClass = columns->getArgument(0);
  Value full = host.select(host.cmp(arith::CmpIPredicate::sge, n, panelWidth),
                           panelWidth, zero);
  Value remaining = host.rem(n, panelWidth);
  Value width = host.select(host.cmp(arith::CmpIPredicate::eq, columnClass, zero),
                            full, remaining);
  host.enter(host.guard(host.cmp(arith::CmpIPredicate::sgt, width, zero)));
  Block *rows = host.loop(one, host.index(rowsAndColumns[0] + 1), one);
  host.enter(rows);
  auto lookup = [&](BrgemmSegment segment, Value depth, bool accumulate) {
    b.create<BrgemmLookup>(
        loc, rows->getArgument(0), columnClass, width, depth, cleanup,
        TypeAttr::get(inputType), b.getI64IntegerAttr(views[0].getStrides()[0]),
        b.getI64IntegerAttr(views[1].getStrides()[0]), b.getDenseI64ArrayAttr(slots),
        b.getI32IntegerAttr(static_cast<int32_t>(segment)), b.getBoolAttr(accumulate));
  };
  if (split) {
    int64_t depth = split.getInt();
    int64_t tail = extents[2] - ((extents[2] - 1) / depth) * depth;
    lookup(BrgemmSegment::First, host.index(depth), false);
    lookup(BrgemmSegment::Middle, host.index(depth), true);
    lookup(BrgemmSegment::WholeOrTail, host.index(tail), true);
  } else {
    lookup(BrgemmSegment::WholeOrTail, k, false);
  }
}

void bindBrgemmPlan(OpBuilder &b, Operation *task, ValueRange arguments,
                    Value offsets, ValueRange cleanup) {
  auto plan = *task->getRegion(0).front().getOps<BrgemmPlan>().begin();
  auto &body = plan.getBody().front();
  SmallVector<Value> values(arguments);
  if (offsets)
    values.push_back(offsets);
  llvm::append_range(values, cleanup);
  IRMapping mapping;
  mapping.map(body.getArguments(), values);
  for (auto &op : body.without_terminator())
    b.clone(op, mapping);
}

void invokePanel(OpBuilder &b, Location loc, ValueRange views, Value rows,
                 Value columns, ArrayRef<int64_t> strides, Value brgemm,
                 Value scratch, Value externalAccumulator) {
  SmallVector<Value> args(views);
  args.append({rows, columns});
  if (brgemm)
    args.append({brgemm, scratch});
  if (externalAccumulator)
    args.push_back(externalAccumulator);
  b.create<PanelInvoke>(loc, args, b.getI64IntegerAttr(views.size()),
                         b.getDenseI64ArrayAttr(strides), b.getBoolAttr(bool(brgemm)),
                         b.getBoolAttr(bool(externalAccumulator)));
}

Value PanelAddressBindings::bind(OpBuilder &b, PanelView view, unsigned slot,
                                 Value reductionOffset) const {
  Location loc = view.getLoc();
  HostBuilder arithmetic(b, loc);
  Type f32 = b.getF32Type();
  Type u8 = IntegerType::get(b.getContext(), 8, IntegerType::Unsigned);
  auto source = cast<BlockArgument>(view.getSource());
  int64_t sourceBytes = cast<MemRefType>(source.getType()).getElementTypeBitWidth() / 8;
  auto storage = static_cast<PanelStorage>(view.getStorage());
  Value base;
  switch (storage) {
  case PanelStorage::Argument:
    base = arguments[source.getArgNumber()];
    break;
  case PanelStorage::Left:
    base = workspace[0];
    break;
  case PanelStorage::Right:
    base = workspace[1];
    break;
  case PanelStorage::Members:
    base = workspace[2];
    break;
  case PanelStorage::PrivateOutput:
    break;
  }
  auto terms = panelOriginTerms(view);
  bool stream = streamLeft && slot < 2;
  auto mode = static_cast<PanelAddressMode>(view.getAddressMode());
  if (mode == PanelAddressMode::View) {
    SmallVector<Value, 4> coordinates, inputs;
    SmallVector<int64_t, 4> strides;
    if (stream) {
      base = slot == 0 ? streamLeft : streamRight;
      if (slot == 1) {
        coordinates.push_back(streamColumn);
        strides.push_back(view.getExtents()[0] * origin.tileWidth);
      }
    } else {
      for (auto [coord, stride] : terms) {
        coordinates.push_back(origin.coordinate(arithmetic, coord));
        strides.push_back(stride);
      }
    }
    if (base)
      inputs.push_back(base);
    if (!coordinates.empty())
      inputs.push_back(b.create<PanelOffset>(loc, b.getIndexType(), coordinates,
                                             b.getDenseI64ArrayAttr(strides),
                                             b.getI32IntegerAttr(64)));
    return b.create<PanelViewPointer>(
        loc, b.getIndexType(), inputs, view.getElementTypeAttr(),
        b.getBoolAttr(!view.getWrites()), view.getPrivateBytesAttr());
  }

  auto address = [&](Type element, Value ptr, Value offset, bool readOnly = false) {
    return b.create<PanelAddress>(loc, b.getIndexType(), ptr, offset,
                                  b.getBoolAttr(readOnly), TypeAttr::get(element))
        .getPointer();
  };
  auto originOffset = [&]() {
    Value offset = origin.zero;
    for (auto [coord, stride] : terms) {
      Value coordinate = origin.coordinate(arithmetic, coord);
      offset = arithmetic.add(
          offset, arithmetic.mul(coordinate, arithmetic.index(stride)));
    }
    return offset;
  };
  bool batched = llvm::any_of(terms, [](OriginTerm term) {
    return term.coord == PanelCoord::Group;
  });
  Value pointer;
  if (stream) {
    pointer = slot == 0
                  ? streamLeft
                  : address(f32, streamRight,
                            arithmetic.mul(arithmetic.sub(streamColumn, streamBegin),
                                           arithmetic.index(view.getExtents()[0] *
                                                            origin.tileWidth)));
  } else {
    switch (mode) {
    case PanelAddressMode::View:
      llvm_unreachable("view address handled above");
    case PanelAddressMode::SourceBytes:
      pointer = address(u8, arguments[source.getArgNumber()],
                        arithmetic.mul(originOffset(), arithmetic.index(sourceBytes)));
      break;
    case PanelAddressMode::FloatElements:
      pointer = address(f32, base, originOffset());
      break;
    case PanelAddressMode::WordElements:
      pointer = address(IntegerType::get(b.getContext(), 16, IntegerType::Unsigned),
                        base, originOffset());
      break;
    case PanelAddressMode::WholeRows: {
      Value row = batched ? arithmetic.add(arithmetic.mul(origin.group, rows),
                                            origin.src)
                          : origin.src;
      pointer = address(f32, base,
                        arithmetic.mul(row, arithmetic.index(view.getStrides()[0])));
      break;
    }
    case PanelAddressMode::ColumnPanels: {
      Value column = arithmetic.div(origin.column, columnsPerTile);
      Value groupOffset =
          batched ? arithmetic.mul(origin.group, columnTiles) : Value{};
      Value panel = batched ? arithmetic.add(groupOffset, column) : column;
      pointer = address(u8, base,
                        arithmetic.mul(panel, arithmetic.index(view.getAddressScale())));
      break;
    }
    case PanelAddressMode::Members:
      pointer = address(u8, base,
                        arithmetic.mul(origin.row, arithmetic.index(
                            view.getExtents()[1] * view.getElementType().getIntOrFloatBitWidth() / 8)));
      break;
    case PanelAddressMode::PrivateOutput:
      pointer = b.create<AllocBuffer>(
          loc, b.getIndexType(), ValueRange{}, b.getStringAttr("stack"),
          view.getPrivateBytesAttr(), b.getI64IntegerAttr(1),
          b.getI64IntegerAttr(64), b.getStringAttr("routed-output"),
          b.getI64IntegerAttr(3), TypeAttr::get(u8), DenseI64ArrayAttr{},
          UnitAttr{}).getBuffer();
      break;
    }
  }
  return reductionOffset ? address(f32, pointer, reductionOffset, true) : pointer;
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
      isa<RegisterTile>(domain.getNextNode()) ||
      !taskBody.getOps<BoundPanel>().empty())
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
