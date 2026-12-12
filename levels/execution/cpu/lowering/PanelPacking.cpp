#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "intentdsl/levels/execution/cpu/ir/QuantDecode.h"
#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/RegionUtils.h"

namespace intentdsl::cpu {
using namespace mlir;

bool hasPanelLoop(StringRef kind) {
  return kind == "widen-lhs-f32" || kind == "widen-pack-rhs-f32" ||
         kind == "pack-rhs-panels" || kind == "pack-vnni" ||
         kind == "decode-quant-block-lhs" || kind == "decode-quant-block-rhs" ||
         kind == "gather-routed-lhs" || kind == "gather-widen-routed-lhs-f32";
}

namespace {
// Each preparation gives one ordinal a disjoint part of the packed buffer.
// The host later places this region in its worksharing loop.
struct PackingLoop {
  Operation *pop;
  int64_t M, K, nr, ncStatic;
  bool stream, zeroTailSpan;
  OpBuilder b{pop};
  Location loc = pop->getLoc();
  HostBuilder host{b, loc};
  StringRef kind = cast<PreparePanels>(pop).getKind();
  bool lhs = kind == "widen-lhs-f32";
  bool gather = kind.starts_with("gather-");
  bool decodeLeft = kind == "decode-quant-block-lhs";
  bool decodeRight = kind == "decode-quant-block-rhs";
  bool indexed = gather || decodeLeft || decodeRight;
  BlockArgument source = cast<BlockArgument>(pop->getOperand(0));
  Value dstBuf = pop->getOperands().back();
  func::FuncOp fn = pop->getParentOfType<func::FuncOp>();
  DenseI64ArrayAttr st = strides(0);
  Type elem = cast<MemRefType>(source.getType()).getElementType();
  int64_t bytes = elem.getIntOrFloatBitWidth() / 8;
  Type u8Ty = b.getIntegerType(8, false), u16Ty = b.getIntegerType(16, false);
  Type f32Ty = b.getF32Type();
  Block &body = pop->getRegion(stream ? 1 : 0).emplaceBlock();
  Value ordinal, z0, c1, M_v, N_v, K_v, nr_v, nc_v;
  int64_t kAxis = -1, batchAxis = -1, freeAxis = -1;

  DenseI64ArrayAttr strides(unsigned operand) {
    auto arg = cast<BlockArgument>(pop->getOperand(operand));
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "cpu.strides");
  }

  LogicalResult build();
  void decode();
  void gatherRows();
  void copyLine(Value dst, Value src, Value count, int64_t stride, Type output);
  void widenRows();
  void packColumns();
  LogicalResult interleaveColumns();
};

LogicalResult PackingLoop::build() {
  auto width = pop->getAttrOfType<IntegerAttr>("panel_cols");
  bool subpanels = width && width.getInt() != nr;
  if (subpanels) {
    if (width.getInt() <= 0 || nr % width.getInt() || stream)
      return pop->emitOpError("expected whole, resident RHS panels per output tile");
    ncStatic *= nr / width.getInt();
    nr = width.getInt();
  }
  if (!stream) {
    auto banks = pop->getAttrOfType<IntegerAttr>("cpu.banks");
    int64_t iterations = indexed ? (decodeRight ? ncStatic : M)
                                 : banks.getInt() * (lhs ? M : ncStatic);
    pop->setAttr("cpu.pack_iterations", b.getI64IntegerAttr(iterations));
    if (gather)
      pop->setAttr("cpu.pack_separate_team", b.getUnitAttr());
    bool parallel = decodeLeft ? __int128(M) * K > 16384
                    : decodeRight ? ncStatic > 1
                                  : iterations > 1 &&
                                        __int128(iterations) * K *
                                                (lhs ? 1 : nr) >= 16384;
    if (parallel)
      pop->setAttr("cpu.parallel_pack", b.getUnitAttr());
  }
  // The caller supplies invariant bounds and its worksharing ordinal.
  for (unsigned i = 0; i < 8; ++i)
    body.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToEnd(&body);
  b.create<end>(loc);
  host.enter(&body);
  ordinal = body.getArgument(0);
  z0 = body.getArgument(1);
  c1 = body.getArgument(2);
  M_v = body.getArgument(3);
  N_v = body.getArgument(4);
  K_v = body.getArgument(5);
  nr_v = subpanels ? host.index(nr) : body.getArgument(6);
  nc_v = subpanels ? host.index(ncStatic) : body.getArgument(7);
  if (gather) {
    gatherRows();
    return success();
  }
  if (decodeLeft || decodeRight) {
    decode();
    return success();
  }
  kAxis = pop->getAttrOfType<IntegerAttr>(lhs ? "lhs_k" : "rhs_k").getInt();
  batchAxis = pop->getAttrOfType<IntegerAttr>(lhs ? "lhs_batch" : "rhs_batch").getInt();
  freeAxis = pop->getAttrOfType<IntegerAttr>("cpu.free_axis").getInt();
  if (kind == "pack-vnni")
    return interleaveColumns();
  if (lhs)
    widenRows();
  else
    packColumns();
  return success();
}

void PackingLoop::decode() {
  auto scales = pop->getOperand(1);
  auto scaleStrides = strides(1);
  Type scale = cast<MemRefType>(scales.getType()).getElementType();
  int64_t scaleCode = scale.isF16() ? 1 : scale.isBF16() ? 2 : 0;
  auto format = pop->getAttrOfType<StringAttr>("format");
  std::string suffix = sanitizeQuantIdent(format.getValue());
  if (decodeLeft) {
    int64_t scaleBytes = scale.getIntOrFloatBitWidth() / 8;
    Value dst = host.address(f32Ty, false, dstBuf, host.mul(ordinal, K_v));
    Value src = host.address(u8Ty, true, source, host.mul(ordinal, host.index(st[0])));
    Value sc = host.address(u8Ty, true, scales,
                       host.mul(ordinal, host.index(scaleStrides[0] * scaleBytes)));
    host.call("intent_decode_block_lhs_row_" + suffix,
              {host.cPointer(dst), host.cPointer(src), host.index(st[1]), host.index(st[2]),
               host.cPointer(sc), host.index(scaleStrides[1]), host.index(scaleCode), K_v});
  } else {
    int64_t columnAxis =
        pop->getAttrOfType<IntegerAttr>("scale_column_axis").getInt();
    Value column = host.mul(ordinal, nr_v);
    Value valid = host.min(host.sub(N_v, column), nr_v);
    Value dst = host.address(f32Ty, false, dstBuf, host.mul(ordinal, host.index(K * nr)));
    host.call("intent_decode_block_rhs_panel_" + suffix,
              {host.cPointer(dst), host.cPointer(source), host.index(st[0]), host.index(st[1]),
               host.index(st[2]), host.cPointer(scales), host.index(scaleStrides[0]),
               host.index(scaleStrides[1]), host.index(scaleCode), host.index(columnAxis),
               column, valid, nr_v, K_v});
  }
}

void PackingLoop::gatherRows() {
  using Pred = arith::CmpIPredicate;
  bool wide = kind == "gather-widen-routed-lhs-f32";
  auto routes = pop->getOperand(2);
  int64_t ak = pop->getAttrOfType<IntegerAttr>("lhs_k").getInt();
  int64_t mult = pop->getAttrOfType<IntegerAttr>("multiplicity").getInt();
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(source.getArgNumber(),
                                                     "cpu.shape");
  Value offset = host.mul(ordinal, host.index(strides(2)[0]));
  Value route = host.loadIndex(routes, offset, b.getI32Type());
  Value inBounds = host.cmp(Pred::slt, route, host.index(shape[1 - ak] * mult));
  Value nonnegative = host.cmp(Pred::sge, route, host.index(0));
  Value live = b.create<arith::AndIOp>(loc, nonnegative, inBounds);
  Value multiplicity = host.index(mult);
  Value safe = b.create<arith::SelectOp>(loc, live, route, z0);
  Value row = host.div(safe, multiplicity);
  if (wide) {
    Value src = host.address(u16Ty, true, source, host.mul(row, host.index(st[1 - ak])));
    Value stride = K_v;
    if (auto attr = pop->getAttrOfType<IntegerAttr>("row_stride"); attr && attr.getInt() != K)
      stride = host.index(attr.getInt());
    Value dst = host.address(f32Ty, false, dstBuf, host.mul(ordinal, stride));
    auto *loop = host.loop(z0, K_v, c1);
    host.enter(loop);
    Value k = loop->getArgument(0);
    host.element(f32Ty, dst, k,
                 elem, src, host.mul(k, host.index(st[ak])));
  } else {
    Value src = host.address(u8Ty, true, source,
                        host.mul(row, host.index(st[1 - ak] * bytes)));
    Value dst = host.address(u8Ty, false, dstBuf,
                        host.mul(ordinal, host.index(K * bytes)));
    if (st[ak] == 1) {
      host.span("memcpy", {dst, src, K_v}, bytes);
    } else {
      auto *loop = host.loop(z0, K_v, c1);
      host.enter(loop);
      Value k = loop->getArgument(0);
      host.call("memcpy", {host.cPointer(host.address(u8Ty, false, dst, host.mul(k, host.index(bytes)))),
                         host.cPointer(host.address(u8Ty, true, src, host.mul(k, host.index(st[ak] * bytes)))), host.index(bytes)});
    }
  }
}

// Copy a logical input line, widening into the engine's accumulator type
// when required. Contiguous lines use the host runtime's vectorized primitive.
void PackingLoop::copyLine(Value dst, Value src, Value count, int64_t stride, Type output) {
  if (stride == 1) {
    StringRef operation = output == elem ? "memcpy"
        : elem.isBF16() ? "widen_bf16_span" : "widen_f16_span";
    host.span(operation, {dst, src, count}, output.getIntOrFloatBitWidth() / 8);
    return;
  }
  OpBuilder::InsertionGuard guard(b);
  auto *loop = host.loop(z0, count, c1);
  host.enter(loop);
  Value lane = loop->getArgument(0);
  host.element(output, dst, lane, elem, src, host.mul(lane, host.index(stride)));
}

void PackingLoop::widenRows() {
  Value row, out, batch = z0;
  if (stream) {
    // The stream covers [ordinal, ordinal + M_v) in the source.
    auto *loop = host.loop(z0, M_v, c1);
    host.enter(loop);
    out = loop->getArgument(0);
    row = host.add(ordinal, out);
  } else {
    out = ordinal;
    row = M ? host.rem(ordinal, M_v) : z0;
    if (batchAxis >= 0 && M)
      batch = host.mul(host.div(ordinal, M_v), host.index(st[batchAxis]));
  }
  auto pitch = pop->getAttrOfType<IntegerAttr>("row_stride");
  Value dst = host.address(f32Ty, false, dstBuf, host.mul(out, host.index(pitch ? pitch.getInt() : K)));
  Value src = host.address(elem, true, source, host.add(batch, host.mul(row, host.index(st[freeAxis]))));
  copyLine(dst, src, K_v, st[kAxis], f32Ty);
}

void PackingLoop::packColumns() {
  Value local = ordinal, tile = z0;
  Value batch = z0;
  if (stream) {
    auto *loop = host.loop(ordinal, M_v, c1);
    host.enter(loop);
    tile = loop->getArgument(0);
    local = host.sub(tile, ordinal);
  } else if (ncStatic) {
    tile = host.rem(ordinal, nc_v);
    if (batchAxis >= 0)
      batch = host.mul(host.div(ordinal, nc_v), host.index(st[batchAxis]));
  }
  Value column = host.mul(tile, nr_v);
  Value valid = host.min(host.sub(N_v, column), nr_v);
  int64_t columnStride = st[freeAxis], depthStride = st[kAxis];
  Value origin = host.add(batch, host.mul(column, host.index(columnStride)));
  bool widen = stream || kind == "widen-pack-rhs-f32";
  Type output = widen ? f32Ty : elem;
  Value dst = host.address(output, false, dstBuf, host.mul(local, host.index(K * nr)));
  bool transpose = stream ? pop->hasAttr("cpu.transpose_panel")
      : (widen && columnStride != 1 && depthStride == 1) ||
        (!widen && bytes == 2 && pop->hasAttr("cpu.transpose_panel"));
  if (transpose) {
    StringRef callee = !widen ? "pack_transpose_u16_panel"
        : elem.isBF16() ? "widen_transpose_bf16_panel" : "widen_transpose_f16_panel";
    Value src = host.address(elem, true, source, origin);
    host.span(callee, {dst, src, K_v, valid, nr_v, host.index(columnStride)}, bytes);
    return;
  }
  auto *depth = host.loop(z0, K_v, c1);
  host.enter(depth);
  Value k = depth->getArgument(0);
  Value src = host.address(elem, true, source, host.add(origin, host.mul(k, host.index(depthStride))));
  Value row = host.address(output, false, dst, host.mul(k, nr_v));
  copyLine(row, src, valid, columnStride, output);
  if (stream && !zeroTailSpan) {
    auto *padding = host.loop(valid, nr_v, c1);
    host.enter(padding);
    Value at = host.address(output, false, row, padding->getArgument(0));
    b.create<LLVM::StoreOp>(loc, host.zeroF32(), at);
  } else {
    host.enter(host.guard(host.cmp(arith::CmpIPredicate::slt, valid, nr_v)));
    Value tail = host.address(output, false, row, valid);
    host.span("memset", {tail, host.sub(nr_v, valid)}, output.getIntOrFloatBitWidth() / 8);
  }
}

LogicalResult PackingLoop::interleaveColumns() {
  auto groupSize = pop->getAttrOfType<IntegerAttr>("k_block");
  if (!groupSize || groupSize.getInt() <= 0 || groupSize.getInt() * bytes != 4)
    return pop->emitOpError("expected a four-byte VNNI reduction group");
  int64_t word = groupSize.getInt();
  int64_t groups = llvm::divideCeil(K, word), pitch = groups * word * nr;
  Type storage = bytes == 1 ? u8Ty : u16Ty;
  Value bank = ncStatic ? host.div(ordinal, nc_v) : z0;
  Value first = ncStatic ? host.mul(host.rem(ordinal, nc_v), nr_v) : z0;
  Value columns = host.min(host.sub(N_v, first), nr_v);
  Value srcOffset = host.add(host.mul(bank, host.index(batchAxis < 0 ? 0 : st[batchAxis])),
                             host.mul(first, host.index(st[freeAxis])));
  // Capture the input base once. A store through the packed view may
  // otherwise alias the pointer to the shared OpenMP argument.
  Value srcBase = host.address(storage, true, source, srcOffset);
  Value dst = host.address(storage, false, dstBuf, host.mul(ordinal, host.index(pitch)));
  Value pad = K % word ? host.boolean(true) : host.cmp(arith::CmpIPredicate::slt, columns, nr_v);
  host.enter(host.guard(pad));
  host.span("memset", {dst, host.index(pitch)}, bytes);
  host.enter(&body);

  // Pack [K, live columns] into [K group, live columns, word]. The
  // allocated destination has a full panel pitch even at the last column.
  auto sourceView = b.create<memref::ReinterpretCastOp>(
      loc, source, OpFoldResult(srcOffset), ArrayRef<OpFoldResult>{b.getIndexAttr(K), columns},
      ArrayRef<OpFoldResult>{b.getIndexAttr(st[kAxis]), b.getIndexAttr(st[freeAxis])});
  auto sourceType = RankedTensorType::get({K, ShapedType::kDynamic}, elem);
  auto tensor = b.create<bufferization::ToTensorOp>(loc, sourceType, sourceView);
  auto layout = tensor::PackOp::createDestinationTensor(b, loc, tensor, {b.getIndexAttr(word)}, {0}, {});
  Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(elem));
  auto pack = b.create<tensor::PackOp>(loc, tensor, layout, ArrayRef<int64_t>{0},
                                       ArrayRef<OpFoldResult>{b.getIndexAttr(word)}, zero);
  auto interface = cast<TilingInterface>(pack.getOperation());
  auto point = [&](Value group, Value col, bool contiguous, bool partial) -> LogicalResult {
    auto tile = interface.getTiledImplementation(b, {group, col},
                                                 {b.getIndexAttr(1), b.getIndexAttr(1)});
    if (failed(tile))
      return pack.emitOpError("cannot project a packed reduction group");
    auto slice = cast<tensor::PackOp>(tile->tiledOps.front());
    auto in = slice.getSource().getDefiningOp<tensor::ExtractSliceOp>();
    auto out = slice.getDest().getDefiningOp<tensor::ExtractSliceOp>();
    auto index = [&](OpFoldResult v) { return getValueOrCreateConstantIndexOp(b, loc, v); };
    auto x = in.getMixedOffsets(), y = out.getMixedOffsets();
    Value srcIndex = host.add(host.mul(index(x[0]), host.index(st[kAxis])),
                              host.mul(index(x[1]), host.index(st[freeAxis])));
    Value dstIndex = host.mul(host.add(host.mul(index(y[0]), nr_v), index(y[1])), host.index(word));
    Value src = host.address(storage, true, srcBase, srcIndex);
    Value target = host.address(storage, false, dst, dstIndex);
    if (contiguous) {
      host.span("memcpy", {target, src, host.index(word)}, bytes);
    } else {
      Value count = partial ? index(in.getMixedSizes()[0]) : host.index(word);
      host.enter(host.loop(z0, count, c1));
      Value lane = b.getInsertionBlock()->getArgument(0);
      host.element(storage, target, lane, storage, src, host.mul(lane, host.index(st[kAxis])));
    }
    return success();
  };
  Value groupCount = host.index(K / word);
  if (auto selected = pop->getAttrOfType<IntegerAttr>("source_k_tile");
      selected && selected.getInt() > 0) {
    if (st[kAxis] != 1 || selected.getInt() % word)
      return pop->emitOpError("a source tile must contain whole contiguous reduction groups");
    Value block = host.index(selected.getInt()), step = host.index(word);
    Value end = host.index(K - K % word);
    host.enter(host.loop(z0, end, block));
    Value start = b.getInsertionBlock()->getArgument(0);
    host.enter(host.loop(z0, columns, c1));
    Value col = b.getInsertionBlock()->getArgument(0);
    host.enter(host.loop(start, host.min(end, host.add(start, block)), step));
    Value group = host.div(b.getInsertionBlock()->getArgument(0), step);
    if (failed(point(group, col, true, false)))
      return failure();
  } else {
    host.enter(host.loop(z0, groupCount, c1));
    Value group = b.getInsertionBlock()->getArgument(0);
    Block *loop = host.loop(z0, columns, c1);
    loop->getParentOp()->setAttr("cpu.vectorize", b.getUnitAttr());
    host.enter(loop);
    if (failed(point(group, b.getInsertionBlock()->getArgument(0), false, false)))
      return failure();
  }
  if (K % word) {
    host.enter(&body);
    host.enter(host.loop(z0, columns, c1));
    if (failed(point(groupCount, b.getInsertionBlock()->getArgument(0), false, true)))
      return failure();
  }
  // This region captures source buffers. Keep newly materialized constants
  // inside it when lowering the affine offsets returned by tensor.pack.
  RewritePatternSet patterns(b.getContext());
  populateAffineToStdConversionPatterns(patterns);
  tensor::DimOp::getCanonicalizationPatterns(patterns, b.getContext());
  GreedyRewriteConfig config;
  config.cseConstants = false;
  config.fold = false;
  SmallVector<Operation *> ops;
  body.walk([&](Operation *op) { ops.push_back(op); });
  return applyOpPatternsGreedily(ops, std::move(patterns), config);
}
} // namespace

LogicalResult materializePanelPreparations(func::FuncOp fn, bool zeroTailSpan) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return success();
  auto &domain = task->getRegion(0).front().front();
  bool streamed = domain.hasAttr("cpu.stream_panel_group");
  if (llvm::any_of(fn.getOps<AllocBuffer>(),
                   [](AllocBuffer op) { return !op.getWorkspaceSlotAttr(); }))
    bindWorkspaceLifetime(fn, streamed);
  auto extents = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto tile = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  int64_t n = extents[1], nr = tile[1], columnPanels = nr > 0 ? (n + nr - 1) / nr : 0;
  for (auto prep : llvm::make_early_inc_range(fn.getOps<PreparePanels>())) {
    if (!hasPanelLoop(prep.getKind()))
      continue;
    bool stream = streamed && (prep.getKind() == "widen-lhs-f32" ||
                               prep.getKind() == "widen-pack-rhs-f32");
    unsigned requiredRegions = stream ? 2 : 1;
    if (prep.getNumRegions() < requiredRegions) {
      // Checkpoints prior to explicit preparation can omit these regions.
      OpBuilder b(prep);
      auto prepared = b.create<PreparePanels>(
          prep.getLoc(), prep->getResultTypes(), prep.getOperands(),
          prep->getAttrs(), requiredRegions);
      for (auto [from, to] : llvm::zip(prep.getMap(), prepared.getMap()))
        to.takeBody(from);
      prep.getCompletion().replaceAllUsesWith(prepared.getCompletion());
      prep.erase();
      prep = prepared;
    }
    for (unsigned i = 0; i < requiredRegions; ++i) {
      if (prep->getRegion(i).empty() &&
          failed(PackingLoop{prep, extents[0], extents[2], nr, columnPanels,
                             i == 1, zeroTailSpan}.build()))
        return failure();
    }
  }
  return success();
}

void PanelHost::decodeMx8(bool standaloneTeam, bool more, Value workers,
                          int64_t m, int64_t n) {
  Location loc = prep.getLoc();
  Type byte = IntegerType::get(b.getContext(), 8, IntegerType::Unsigned);
  Type f32 = b.getF32Type();
  int64_t groupSize = kir::MX8Type::get(b.getContext()).getLayout().group;
  auto packed = strides(0);
  auto scales = strides(1);
  bool lhs = cast<PreparePanels>(prep).getKind() == "decode-mx8-lhs";
  bool parallel = (lhs ? m : n) * k > 16384;
  Value predicate;
  if (standaloneTeam)
    predicate = parallel ? host.cmp(arith::CmpIPredicate::sgt, workers, one)
                         : b.create<arith::ConstantIntOp>(loc, 0, 1).getResult();
  Value outerEnd = lhs ? rows : host.index(k / groupSize);
  Block *outer = host.distributedLoop(
      zero, outerEnd, one, !standaloneTeam && lhs && more, false,
      "static", 0, false, standaloneTeam ? workers : Value{}, predicate);
  host.enter(outer);
  if (lhs) {
    Value row = outer->getArgument(0);
    Value sourceRow, scalesRow, dstRow;
    if (standaloneTeam) {
      sourceRow = host.address(byte, true, input(0),
                               host.mul(row, host.index(packed[0])));
      scalesRow = host.address(byte, true, input(1),
                               host.mul(row, host.index(scales[0])));
      dstRow = host.address(f32, false, dest, host.mul(row, depth));
    }
    Block *groups = host.loop(zero, host.index(k / groupSize), one);
    host.enter(groups);
    Value group = groups->getArgument(0);
    if (standaloneTeam) {
      Value scale = b.create<Mx8Scale>(
          loc, f32, scalesRow, host.mul(group, host.index(scales[1])));
      Value src = host.address(byte, true, sourceRow,
                               host.mul(group, host.index(packed[1])));
      Value out = host.address(f32, false, dstRow,
                               host.mul(group, host.index(groupSize)));
      Block *lanes = host.distributedLoop(zero, host.index(groupSize), one,
                                          false, true, "static", 0, true);
      host.enter(lanes);
      Value lane = lanes->getArgument(0);
      b.create<Mx8StoreProduct>(loc, out, lane, src,
                                host.mul(lane, host.index(packed[2])), scale);
    } else {
      Value scale = host.loadIndex(
          input(1), host.add(host.mul(row, host.index(scales[0])),
                             host.mul(group, host.index(scales[1]))), byte);
      Block *lanes = host.loop(zero, host.index(groupSize), one);
      host.enter(lanes);
      Value lane = lanes->getArgument(0);
      Value raw = host.loadIndex(
          input(0), host.add(host.add(host.mul(row, host.index(packed[0])),
                                      host.mul(group, host.index(packed[1]))),
                             host.mul(lane, host.index(packed[2]))), byte);
      Value index = host.add(
          host.add(host.mul(row, depth), host.mul(group, host.index(groupSize))), lane);
      b.create<Mx8DecodeElement>(loc, dest, index, raw, scale);
    }
    return;
  }

  Value group = outer->getArgument(0);
  bool columnFirst = prep.getAttrOfType<IntegerAttr>("scale_column_axis").getInt() == 0;
  if (!standaloneTeam) {
    Block *lanes = host.loop(zero, host.index(groupSize), one);
    host.enter(lanes);
    Value lane = lanes->getArgument(0);
    Block *colLoop = host.loop(zero, columns, one);
    host.enter(colLoop);
    Value col = colLoop->getArgument(0);
    Value raw = host.loadIndex(
        input(0), host.add(host.add(host.mul(group, host.index(packed[0])),
                                    host.mul(lane, host.index(packed[1]))),
                           host.mul(col, host.index(packed[2]))), byte);
    Value scaleIndex = columnFirst
                           ? host.add(host.mul(col, host.index(scales[0])),
                                      host.mul(group, host.index(scales[1])))
                           : host.add(host.mul(group, host.index(scales[0])),
                                      host.mul(col, host.index(scales[1])));
    Value scale = host.loadIndex(input(1), scaleIndex, byte);
    Value index = host.add(
        host.mul(host.add(host.mul(group, host.index(groupSize)), lane), columns),
        col);
    b.create<Mx8DecodeElement>(loc, dest, index, raw, scale);
    return;
  }

  Block *columnTiles = host.loop(zero, columns, host.index(64));
  host.enter(columnTiles);
  Value column = columnTiles->getArgument(0);
  Value width = host.min(host.sub(columns, column), host.index(64));
  Value scratch = b.create<memref::AllocaOp>(loc, MemRefType::get({64}, f32),
                                             b.getI64IntegerAttr(64));
  Value scaleBase = host.address(byte, true, input(1), zero);
  Block *scaleLoop = host.loop(zero, width, one);
  host.enter(scaleLoop);
  Value j = scaleLoop->getArgument(0);
  Value scaleIndex = columnFirst
                         ? host.add(host.mul(host.add(column, j), host.index(scales[0])),
                                    host.mul(group, host.index(scales[1])))
                         : host.add(host.mul(group, host.index(scales[0])),
                                    host.mul(host.add(column, j), host.index(scales[1])));
  b.create<Mx8StoreScale>(loc, scratch, j, scaleBase, scaleIndex);

  host.enter(columnTiles);
  Block *lanes = host.loop(zero, host.index(groupSize), one);
  host.enter(lanes);
  Value lane = lanes->getArgument(0);
  Value src = host.address(
      byte, true, input(0),
      host.add(host.add(host.mul(group, host.index(packed[0])),
                        host.mul(lane, host.index(packed[1]))),
               host.mul(column, host.index(packed[2]))));
  Value out = host.address(
      f32, false, dest,
      host.add(host.mul(host.add(host.mul(group, host.index(groupSize)), lane),
                         columns), column));
  Block *simd = host.distributedLoop(zero, width, one, false, true, "static", 0, true);
  host.enter(simd);
  Value jSimd = simd->getArgument(0);
  Value scale = host.load(scratch, jSimd, f32);
  b.create<Mx8StoreProduct>(loc, out, jSimd, src,
                            host.mul(jSimd, host.index(packed[2])), scale);
}

void PanelHost::packSignedDot4(Operation &domain) {
  Location loc = prep.getLoc();
  Type byte = IntegerType::get(b.getContext(), 8, IntegerType::Unsigned);
  Type word = IntegerType::get(b.getContext(), 32, IntegerType::Unsigned);
  auto st = strides(0);
  int64_t bk = prep.getAttrOfType<IntegerAttr>("rhs_k").getInt();
  int64_t bb = prep.getAttrOfType<IntegerAttr>("rhs_batch").getInt();
  int64_t bn = prep.getAttrOfType<IntegerAttr>("cpu.free_axis").getInt();
  int64_t banks = prep.getAttrOfType<IntegerAttr>("cpu.banks").getInt();
  int64_t n = domain.getAttrOfType<DenseI64ArrayAttr>("cpu.extents")[1];
  int64_t nc = (n + nr - 1) / nr;
  auto geometry = readPackedPanelGeometry(domain);
  Block *panels = host.distributedLoop(zero, host.index(banks * nc), one);
  host.enter(panels);
  Value p = panels->getArgument(0);
  Value group = nc ? host.div(p, columnTiles) : zero;
  Value column = nc ? host.mul(host.rem(p, columnTiles), tileColumns) : zero;
  Value out = host.address(
      byte, false, dest, host.mul(p, host.index(nr * geometry.rhsStorageDepth)));
  Value correction = host.address(
      word, false, host.address(byte, false, out, host.index(k * nr)), zero);
  host.span("memset", {correction, tileColumns}, 4);
  Block *depthLoop = host.loop(zero, depth, host.index(4));
  host.enter(depthLoop);
  Value i = depthLoop->getArgument(0);
  Value baseOffset = host.add(
      host.add(host.mul(group, host.index(bb < 0 ? 0 : st[bb])),
               host.mul(column, host.index(st[bn]))),
      host.mul(i, host.index(st[bk])));
  Value base = host.address(b.getI8Type(), true, input(0), baseOffset);
  Value dst = host.address(byte, false, out, host.mul(i, tileColumns));
  Block *cols = host.distributedLoop(zero, tileColumns, one, false, true);
  host.enter(cols);
  b.create<PackDot4Quad>(loc, dst, base, correction, cols->getArgument(0),
                         b.getDenseI64ArrayAttr({st[bn], st[bk]}));
}

void materializeHostPreparations(func::FuncOp fn, bool standaloneTeam) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return;
  auto domain = cast<MatrixDomain>(task->getRegion(0).front().front());
  auto dst = cast<BlockArgument>(domain.getOutput());
  auto outputShape = fn.getArgAttrOfType<DenseI64ArrayAttr>(dst.getArgNumber(),
                                                            "cpu.shape");
  auto extents = domain->getAttrOfType<DenseI64ArrayAttr>("cpu.extents");
  auto tile = domain->getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile");
  int64_t k = extents[2], g = extents[3];
  for (auto prep : llvm::make_early_inc_range(fn.getOps<PreparePanels>())) {
    auto kind = prep.getKind();
    bool mapRight = kind.starts_with("map-window-rhs-");
    bool mx8 = kind.starts_with("decode-mx8-"), dot4 = kind == "pack-signed-dot4";
    if ((!mapRight && !mx8 && !dot4 && kind != "widen-window-lhs") ||
        prep.getHostRegionAttr())
      continue;
    OpBuilder b(prep);
    Location loc = prep.getLoc();
    unsigned region = prep.getNumRegions();
    auto prepared = b.create<PreparePanels>(
        loc, prep->getResultTypes(), prep->getOperands(), prep->getAttrs(),
        region + 1);
    for (auto [from, to] : llvm::zip(prep.getMap(), prepared.getMap()))
      to.takeBody(from);
    auto next = std::next(prep->getIterator());
    bool more = llvm::any_of(llvm::make_range(next, fn.front().end()),
                            [](Operation &op) { return isa<PreparePanels>(op); });
    prep.getCompletion().replaceAllUsesWith(prepared.getCompletion());
    prep.erase();
    prepared.setHostRegionAttr(b.getI64IntegerAttr(region));
    Block &body = prepared->getRegion(region).emplaceBlock();
    auto arg = [&] { return body.addArgument(b.getIndexType(), loc); };
    Value zero = arg(), one = arg(), rows = arg(), columns = arg(), depth = arg();
    Value tileColumns = arg(), columnTiles = arg(), groups = arg(), workers = arg();
    b.setInsertionPointToStart(&body);
    auto endOp = b.create<end>(loc);
    b.setInsertionPoint(endOp);
    HostBuilder host(b, loc);
    PanelHost panel{host, b, *prepared, fn.getArguments(),
                    prepared->getOperands().back(), zero, one, rows, columns,
                    depth, tileColumns, columnTiles, k, tile[1]};
    if (mx8) {
      panel.decodeMx8(standaloneTeam, more, workers, extents[0], extents[1]);
      continue;
    }
    if (dot4) {
      panel.packSignedDot4(*domain);
      continue;
    }
    if (mapRight) {
      Value predicate;
      if (standaloneTeam)
        predicate = g > 1 ? host.cmp(arith::CmpIPredicate::sgt, workers, one)
                          : b.create<arith::ConstantIntOp>(loc, 0, 1).getResult();
      Block *team = host.distributedLoop(
          zero, groups, one, false, false, "static", 0, false,
          standaloneTeam ? workers : Value{}, predicate);
      panel.mappedWindow(team, outputShape, standaloneTeam);
      continue;
    }

    Value source = prepared->getOperand(0);
    auto sourceSlot = cast<BlockArgument>(source).getArgNumber();
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(sourceSlot, "cpu.strides");
    int64_t heads = std::max<int64_t>(1, outputShape[2]);
    int64_t chunks = std::max<int64_t>(1, outputShape[1]);
    Value group, depthBegin = zero, depthEnd = depth;
    if (standaloneTeam) {
      Value predicate = host.cmp(arith::CmpIPredicate::sgt, groups, one);
      Block *loop = host.distributedLoop(zero, groups, one, false, false, "static",
                                         0, false, workers, predicate);
      host.enter(loop);
      group = loop->getArgument(0);
    } else {
      int64_t kTiles = (k + 7) / 8;
      Block *loop = host.distributedLoop(zero, host.index(g * kTiles), one, more);
      host.enter(loop);
      Value tile = loop->getArgument(0);
      group = kTiles ? host.div(tile, host.index(kTiles)) : zero;
      depthBegin = kTiles ? host.mul(host.rem(tile, host.index(kTiles)), host.index(8))
                         : zero;
      depthEnd = host.min(host.add(depthBegin, host.index(8)), depth);
    }
    Value batch = host.div(host.div(group, host.index(heads)), host.index(chunks));
    Value chunk = host.rem(host.div(group, host.index(heads)), host.index(chunks));
    Value head = host.rem(group, host.index(heads));
    if (standaloneTeam) {
      Block *rowLoop = host.loop(zero, rows, one);
      host.enter(rowLoop);
      Value row = rowLoop->getArgument(0);
      Block *kLoop = host.loop(zero, depth, one);
      host.enter(kLoop);
      Value i = kLoop->getArgument(0);
      Value dstIndex = host.add(host.mul(host.add(host.mul(group, rows), row), depth), i);
      Value srcIndex = host.add(
          host.add(host.add(host.mul(batch, host.index(strides[0])),
                            host.mul(host.add(host.mul(chunk, depth), i),
                                     host.index(strides[1]))),
                   host.mul(head, host.index(strides[2]))),
          host.mul(row, host.index(strides[3])));
      panel.widenInput(dstIndex, source, srcIndex);
      continue;
    }
    Block *rowTiles = host.loop(zero, rows, host.index(8));
    host.enter(rowTiles);
    Value rowBegin = rowTiles->getArgument(0);
    Value rowEnd = host.min(host.add(rowBegin, host.index(8)), rows);
    Block *kLoop = host.loop(depthBegin, depthEnd, one);
    host.enter(kLoop);
    Value i = kLoop->getArgument(0);
    Value srcIndex = host.add(
        host.add(host.mul(batch, host.index(strides[0])),
                 host.mul(host.add(host.mul(chunk, depth), i), host.index(strides[1]))),
        host.mul(head, host.index(strides[2])));
    Value srcRow = host.address(panel.inputStorage(), true, source, srcIndex);
    Block *rowLoop = host.distributedLoop(rowBegin, rowEnd, one, false, true);
    host.enter(rowLoop);
    Value row = rowLoop->getArgument(0);
    Value dstIndex = host.add(host.mul(host.add(host.mul(group, rows), row), depth), i);
    panel.widenInput(dstIndex, srcRow, host.mul(row, host.index(strides[3])));
  }
}

LogicalResult inlinePanelLoop(OpBuilder &b, Operation &prep, ValueRange sources,
                              Value dest, ValueRange indices, unsigned regionId) {
  if (prep.getNumRegions() <= regionId ||
      !llvm::hasSingleElement(prep.getRegion(regionId)) ||
      prep.getRegion(regionId).front().getNumArguments() != indices.size())
    return prep.emitError("missing CPU packing loop or invalid bounds");
  IRMapping map;
  map.map(prep.getOperands().drop_back(), sources);
  map.map(prep.getOperands().back(), dest);
  Region &region = prep.getRegion(regionId);
  llvm::SetVector<Value> captures;
  getUsedValuesDefinedAbove(region, region, captures);
  if (llvm::any_of(captures, [&](Value v) { return !map.contains(v); }))
    return prep.emitError("capture is outside the CPU panel inputs");
  Block &body = region.front();
  map.map(body.getArguments(), indices);
  for (auto &op : body.without_terminator())
    b.clone(op, map);
  return success();
}
} // namespace intentdsl::cpu
