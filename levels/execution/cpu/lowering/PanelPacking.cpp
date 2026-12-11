#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/RegionUtils.h"

namespace intentdsl::cpu {
using namespace mlir;

void materializeRoutedScatter(func::FuncOp fn) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return;
  auto &taskBody = task->getRegion(0).front();
  auto domain = cast<MatrixDomain>(taskBody.front());
  if (!domain->hasAttr("cpu.route_storage") ||
      !taskBody.getOps<RoutedScatter>().empty())
    return;
  auto routing = matrixRouting(*domain);
  auto output = cast<BlockArgument>(domain.getOutput());
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(output.getArgNumber(),
                                                        "cpu.strides");
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(output.getArgNumber(),
                                                      "cpu.shape");
  int64_t nr = domain->getAttrOfType<DenseI64ArrayAttr>("cpu.output_tile")[1];
  int64_t bytes = cast<MemRefType>(output.getType()).getElementTypeBitWidth() / 8;
  int64_t multiplicity = routing.multiplicity;
  Location loc = fn.getLoc();
  OpBuilder b(taskBody.getTerminator());
  auto scatter = b.create<RoutedScatter>(loc);
  Block &body = scatter.getBody().emplaceBlock();
  Value routes = body.addArgument(fn.getArgument(routing.routesSlot).getType(), loc);
  Value dst = body.addArgument(output.getType(), loc);
  Value temporary = body.addArgument(b.getIndexType(), loc);
  auto arg = [&] { return body.addArgument(b.getIndexType(), loc); };
  Value rowOrigin = arg(), colOrigin = arg(), rows = arg(), cols = arg();
  Value zero = arg(), one = arg();
  b.setInsertionPointToStart(&body);
  auto endOp = b.create<end>(loc);
  b.setInsertionPoint(endOp);
  HostBuilder host(b, loc);
  Type byte = IntegerType::get(b.getContext(), 8, IntegerType::Unsigned);

  Block *rowLoop = host.loop(zero, rows, one);
  host.enter(rowLoop);
  Value i = rowLoop->getArgument(0);
  Value destinationRow = host.loadIndex(
      routes, host.mul(host.add(rowOrigin, i), host.index(routing.routesStride)),
      b.getI32Type());
  host.enter(host.guard(host.inRange(destinationRow, shape[0] * multiplicity)));
  Value dstOffset = host.mul(
      host.add(host.add(host.mul(host.div(destinationRow, host.index(multiplicity)),
                                 host.index(strides[0])),
                        host.mul(host.rem(destinationRow, host.index(multiplicity)),
                                 host.index(strides[1]))),
               host.mul(colOrigin, host.index(strides[2]))),
      host.index(bytes));
  Value out = host.address(byte, false, dst, dstOffset);
  Value from = host.address(byte, true, temporary, host.mul(i, host.index(nr * bytes)));
  if (strides[2] == 1) {
    host.span("memcpy", {out, from, cols}, bytes);
    return;
  }
  Block *columnLoop = host.loop(zero, cols, one);
  host.enter(columnLoop);
  Value j = columnLoop->getArgument(0);
  host.copyElement(
      host.address(byte, false, out, host.mul(j, host.index(strides[2] * bytes))),
      host.address(byte, true, from, host.mul(j, host.index(bytes))), bytes);
}

void bindRoutedScatter(OpBuilder &b, Operation *task, ValueRange arguments) {
  auto scatter = *task->getRegion(0).front().getOps<RoutedScatter>().begin();
  Block &body = scatter.getBody().front();
  IRMapping mapping;
  mapping.map(body.getArguments(), arguments);
  for (auto &op : body.without_terminator())
    b.clone(op, mapping);
}

bool hasPanelLoop(StringRef kind) {
  return kind == "widen-lhs-f32" || kind == "widen-pack-rhs-f32" ||
         kind == "pack-rhs-panels" || kind == "pack-vnni" ||
         kind == "decode-quant-block-lhs" || kind == "decode-quant-block-rhs" ||
         kind == "gather-routed-lhs" || kind == "gather-widen-routed-lhs-f32";
}

static void buildPanelRegion(Operation *pop, int64_t M, int64_t N, int64_t K,
                             int64_t nr, int64_t ncStatic, bool stream,
                             bool zeroTailSpan) {
  OpBuilder b(pop);
  Location loc = pop->getLoc();
  StringRef kind = pop->getAttrOfType<StringAttr>("kind").getValue();
  bool lhs = kind == "widen-lhs-f32";
  bool gather = kind.starts_with("gather-");
  bool decodeLeft = kind == "decode-quant-block-lhs";
  bool decodeRight = kind == "decode-quant-block-rhs";
  bool indexed = gather || decodeLeft || decodeRight;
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
  auto source = cast<BlockArgument>(pop->getOperand(0));
  Value dstBuf = pop->getOperands().back();
  auto fn = pop->getParentOfType<func::FuncOp>();
  auto strides = [&](unsigned operand) {
    auto arg = cast<BlockArgument>(pop->getOperand(operand));
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),
                                                 "cpu.strides");
  };
  auto st = strides(0);
  Type elem = cast<MemRefType>(source.getType()).getElementType();
  int64_t bytes = elem.getIntOrFloatBitWidth() / 8;
  Block &body = pop->getRegion(stream ? 1 : 0).emplaceBlock();
  // The host worksharing loop supplies its ordinal and invariant bounds.
  for (unsigned i = 0; i < (kind == "pack-vnni" ? 11u : 8u); ++i)
    body.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToEnd(&body);
  b.create<end>(loc);
  auto enterBlock = [&](Block *bb) {
    b.setInsertionPoint(bb->getTerminator());
  };
  enterBlock(&body);
  Value ordinal = body.getArgument(0), z0 = body.getArgument(1),
        c1 = body.getArgument(2), M_v = body.getArgument(3),
        N_v = body.getArgument(4), K_v = body.getArgument(5),
        nr_v = body.getArgument(6), nc_v = body.getArgument(7);
  Type u8Ty = b.getIntegerType(8, false), u16Ty = b.getIntegerType(16, false),
       f32Ty = b.getF32Type();
  auto makeFor = [&](Value lo, Value hi, Value step, bool simd = false) {
    auto loop = b.create<scf::ForOp>(loc, lo, hi, step);
    if (simd)
      loop->setAttr("cpu.vectorize", b.getUnitAttr());
    return loop.getBody();
  };
  auto makeIf = [&](Value cond) {
    return &b.create<scf::IfOp>(loc, cond, false).getThenRegion().front();
  };
  auto hConst = [&](int64_t v) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, v);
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
  auto hOr = [&](Value x, Value y) -> Value {
    return b.create<arith::OrIOp>(loc, x, y);
  };

  auto emitPtr = [&](Type type, bool isConst, Value base, Value offset) {
    return b.create<PanelAddress>(loc, b.getIndexType(), base, offset,
                                      b.getBoolAttr(isConst), TypeAttr::get(type))
        .getPointer();
  };
  auto emitSpan = [&](StringRef op, ValueRange operands, int64_t width) {
    b.create<PanelSpan>(loc, operands, b.getStringAttr(op),
                       b.getI64IntegerAttr(width), DenseI64ArrayAttr{},
                       StringAttr{});
  };
  auto emitElemAssign = [&](StringRef op, Value dst, Value di, Type dt,
                            Value src, Value si, Type st, int64_t width) {
    b.create<PanelElement>(loc, ValueRange{dst, di, src, si},
                               b.getStringAttr(op), b.getI64IntegerAttr(width),
                               TypeAttr::get(dt), TypeAttr::get(st));
  };
  auto emitElemMemcpy = [&](Value dst, Value src, int64_t width) {
    b.create<PanelElement>(loc, ValueRange{dst, src},
                               b.getStringAttr("memcpy"), b.getI64IntegerAttr(width),
                               TypeAttr{}, TypeAttr{});
  };
  if (decodeLeft || decodeRight) {
    auto scales = pop->getOperand(1);
    auto scaleStrides = strides(1);
    Type scale = cast<MemRefType>(scales.getType()).getElementType();
    int64_t scaleCode = scale.isF16() ? 1 : scale.isBF16() ? 2 : 0;
    auto decode = [&](StringRef instruction, ValueRange operands,
                      ArrayRef<int64_t> parameters) {
      b.create<PanelSpan>(loc, operands, b.getStringAttr(instruction),
                          b.getI64IntegerAttr(4),
                          b.getDenseI64ArrayAttr(parameters),
                          pop->getAttrOfType<StringAttr>("format"));
    };
    if (decodeLeft) {
      int64_t scaleBytes = scale.getIntOrFloatBitWidth() / 8;
      Value dst = emitPtr(f32Ty, false, dstBuf, hMul(ordinal, K_v));
      Value src = emitPtr(u8Ty, true, source, hMul(ordinal, hConst(st[0])));
      Value sc = emitPtr(u8Ty, true, scales,
                         hMul(ordinal, hConst(scaleStrides[0] * scaleBytes)));
      decode("decode_quant_block_lhs", {dst, src, sc, K_v},
             {st[1], st[2], scaleStrides[1], scaleCode});
    } else {
      int64_t columnAxis =
          pop->getAttrOfType<IntegerAttr>("scale_column_axis").getInt();
      Value column = hMul(ordinal, nr_v);
      Value valid = hMin(hSub(N_v, column), nr_v);
      Value dst = emitPtr(f32Ty, false, dstBuf, hMul(ordinal, hConst(K * nr)));
      decode("decode_quant_block_rhs",
             {dst, source, scales, column, valid, nr_v, K_v},
             {st[0], st[1], st[2], scaleStrides[0], scaleStrides[1], scaleCode,
              columnAxis});
    }
    return;
  }
  if (gather) {
    using Pred = arith::CmpIPredicate;
    bool wide = kind == "gather-widen-routed-lhs-f32";
    auto routes = pop->getOperand(2);
    int64_t ak = pop->getAttrOfType<IntegerAttr>("lhs_k").getInt();
    int64_t mult = pop->getAttrOfType<IntegerAttr>("multiplicity").getInt();
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(source.getArgNumber(),
                                                       "cpu.shape");
    Value offset = hMul(ordinal, hConst(strides(2)[0]));
    Value route = b.create<PanelLoadScalar>(
        loc, b.getIndexType(), routes, offset, TypeAttr::get(b.getI32Type()));
    Value inBounds = hCmp(Pred::slt, route, hConst(shape[1 - ak] * mult));
    Value nonnegative = hCmp(Pred::sge, route, hConst(0));
    Value live = b.create<arith::AndIOp>(loc, nonnegative, inBounds);
    Value multiplicity = hConst(mult);
    Value safe = b.create<arith::SelectOp>(loc, live, route, z0);
    Value row = b.create<PanelRow>(loc, b.getIndexType(), safe, multiplicity);
    if (wide) {
      Value src = emitPtr(u16Ty, true, source, hMul(row, hConst(st[1 - ak])));
      Value dst = emitPtr(f32Ty, false, dstBuf, hMul(ordinal, K_v));
      auto *loop = makeFor(z0, K_v, c1);
      enterBlock(loop);
      Value k = loop->getArgument(0);
      emitElemAssign(elem.isBF16() ? "expand_bf" : "expand_f16", dst, k, f32Ty,
                     src, hMul(k, hConst(st[ak])), u16Ty, 4);
    } else {
      Value src = emitPtr(u8Ty, true, source,
                          hMul(row, hConst(st[1 - ak] * bytes)));
      Value dst = emitPtr(u8Ty, false, dstBuf,
                          hMul(ordinal, hConst(K * bytes)));
      if (st[ak] == 1) {
        emitSpan("memcpy", {dst, src, K_v}, bytes);
      } else {
        auto *loop = makeFor(z0, K_v, c1);
        enterBlock(loop);
        Value k = loop->getArgument(0);
        emitElemMemcpy(emitPtr(u8Ty, false, dst, hMul(k, hConst(bytes))),
                       emitPtr(u8Ty, true, src, hMul(k, hConst(st[ak] * bytes))),
                       bytes);
      }
    }
    return;
  }

  int64_t kAxis =
      pop->getAttrOfType<IntegerAttr>(lhs ? "lhs_k" : "rhs_k").getInt();
  int64_t batchAxis =
      pop->getAttrOfType<IntegerAttr>(lhs ? "lhs_batch" : "rhs_batch").getInt();
  int64_t freeAxis = pop->getAttrOfType<IntegerAttr>("cpu.free_axis").getInt();
  if (stream) {
    StringRef widen = elem.isBF16() ? "widen_bf16" : "widen_f16";
    if (lhs) {
      // ordinal is the first row, M_v is the active row count.
      int64_t rowStride = pop->getAttrOfType<IntegerAttr>("row_stride").getInt();
      auto *loop = makeFor(z0, M_v, c1);
      enterBlock(loop);
      Value row = loop->getArgument(0);
      Value sourceStride = hConst(st[freeAxis]);
      Value sourceRow = hAdd(ordinal, row);
      Value src = emitPtr(u16Ty, true, source, hMul(sourceRow, sourceStride));
      Value dst = emitPtr(f32Ty, false, dstBuf, hMul(row, hConst(rowStride)));
      emitSpan(widen, {dst, src, K_v}, 4);
      return;
    }
    // ordinal and M_v bound a contiguous group of column tiles.
    auto *panels = makeFor(ordinal, M_v, c1);
    enterBlock(panels);
    Value tile = panels->getArgument(0);
    Value column = hMul(tile, nr_v);
    Value valid = hMin(hSub(N_v, column), nr_v);
    if (pop->hasAttr("cpu.transpose_panel")) {
      Value src = emitPtr(u16Ty, true, source, hMul(column, hConst(st[freeAxis])));
      Value panelSize = hConst(K * nr);
      Value local = hSub(tile, ordinal);
      Value dst = emitPtr(f32Ty, false, dstBuf, hMul(local, panelSize));
      emitSpan(elem.isBF16() ? "widen_transpose_bf16" : "widen_transpose_f16",
               {dst, src, K_v, valid, nr_v, hConst(st[freeAxis])}, 4);
      return;
    }
    auto *depth = makeFor(z0, K_v, c1);
    enterBlock(depth);
    Value k = depth->getArgument(0);
    Value columnOffset = zeroTailSpan && st[freeAxis] == 1
                             ? column
                             : hMul(column, hConst(st[freeAxis]));
    Value sourceOffset = hAdd(hMul(k, hConst(st[kAxis])), columnOffset);
    Value src = emitPtr(u16Ty, true, source, sourceOffset);
    Value panelRow = hAdd(hMul(hSub(tile, ordinal), K_v), k);
    Value dst = emitPtr(f32Ty, false, dstBuf, hMul(panelRow, nr_v));
    if (st[freeAxis] == 1) {
      emitSpan(widen, {dst, src, valid}, 4);
    } else {
      auto *lanes = makeFor(z0, valid, c1);
      enterBlock(lanes);
      Value lane = lanes->getArgument(0);
      emitElemAssign(elem.isBF16() ? "expand_bf" : "expand_f16", dst, lane,
                     f32Ty, src, hMul(lane, hConst(st[freeAxis])), u16Ty, 4);
      enterBlock(depth);
    }
    if (zeroTailSpan) {
      enterBlock(makeIf(hCmp(arith::CmpIPredicate::slt, valid, nr_v)));
      Value tail = emitPtr(f32Ty, false, dst, valid);
      emitSpan("zero", {tail, hSub(nr_v, valid)}, 4);
    } else {
      auto *tail = makeFor(valid, nr_v, c1);
      enterBlock(tail);
      Value zero = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.0));
      b.create<PanelElement>(
          loc, ValueRange{dst, tail->getArgument(0), zero}, b.getStringAttr("assign"),
          b.getI64IntegerAttr(4), TypeAttr::get(f32Ty), TypeAttr{});
    }
    return;
  }
  if (kind == "widen-lhs-f32") {
    int64_t ak = kAxis, am = freeAxis, ab = batchAxis;
    Value rowIv = ordinal;
    Value gV = M ? hDiv(rowIv, M_v) : z0;
    Value mV = M ? hRem(rowIv, M_v) : z0;
    int64_t rowStride = K;
    if (auto rs = pop->getAttrOfType<IntegerAttr>("row_stride"))
      rowStride = rs.getInt();
    Value outPtr =
        emitPtr(f32Ty, false, dstBuf, hMul(rowIv, hConst(rowStride)));
    Value baseOff =
        hAdd(hMul(gV, hConst(ab < 0 ? 0 : st[ab])), hMul(mV, hConst(st[am])));
    if (elem.isF32()) {
      Value srcPtr = emitPtr(f32Ty, true, source, baseOff);
      if (st[ak] == 1) {
        emitSpan("memcpy", {outPtr, srcPtr, K_v}, 4);
      } else {
        Block *kBb = makeFor(z0, K_v, c1);
        enterBlock(kBb);
        Value kIv = kBb->getArgument(0);
        emitElemAssign("assign", outPtr, kIv, f32Ty, srcPtr,
                       hMul(kIv, hConst(st[ak])), f32Ty, 4);
      }
    } else {
      Value srcPtr = emitPtr(u16Ty, true, source, baseOff);
      if (st[ak] == 1) {
        emitSpan(elem.isBF16() ? "widen_bf16" : "widen_f16",
                 {outPtr, srcPtr, K_v}, 4);
      } else {
        Block *kBb = makeFor(z0, K_v, c1);
        enterBlock(kBb);
        Value kIv = kBb->getArgument(0);
        emitElemAssign(elem.isBF16() ? "expand_bf" : "expand_f16", outPtr, kIv,
                       f32Ty, srcPtr, hMul(kIv, hConst(st[ak])), u16Ty, 4);
      }
    }
  } else if (kind == "widen-pack-rhs-f32") {
    int64_t bk = kAxis, bn = freeAxis, bb = batchAxis;
    Value pIv = ordinal;
    Value gV = ncStatic ? hDiv(pIv, nc_v) : z0;
    Value cV = ncStatic ? hMul(hRem(pIv, nc_v), nr_v) : z0;
    Value validV = hMin(hSub(N_v, cV), nr_v);
    if (st[bn] == 1) {
      Block *kBb = makeFor(z0, K_v, c1);
      enterBlock(kBb);
      Value kIv = kBb->getArgument(0);
      Value srcOff = hAdd(hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])),
                               hMul(kIv, hConst(st[bk]))),
                          cV);
      Value srcPtr = emitPtr(u16Ty, true, source, srcOff);
      Value outPtr =
          emitPtr(f32Ty, false, dstBuf, hMul(hAdd(hMul(pIv, K_v), kIv), nr_v));
      emitSpan(elem.isBF16() ? "widen_bf16" : "widen_f16",
               {outPtr, srcPtr, validV}, 4);
      Block *zIf = makeIf(hCmp(arith::CmpIPredicate::slt, validV, nr_v));
      enterBlock(zIf);
      emitSpan("zero",
               {emitPtr(f32Ty, false, outPtr, validV), hSub(nr_v, validV)}, 4);
    } else if (st[bk] == 1) {
      Value srcOff =
          hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])), hMul(cV, hConst(st[bn])));
      Value srcPtr = emitPtr(u16Ty, true, source, srcOff);
      Value outPtr = emitPtr(f32Ty, false, dstBuf, hMul(pIv, hConst(K * nr)));
      emitSpan(elem.isBF16() ? "widen_transpose_bf16" : "widen_transpose_f16",
               {outPtr, srcPtr, K_v, validV, nr_v, hConst(st[bn])}, 4);
    } else {
      Block *kBb = makeFor(z0, K_v, c1);
      enterBlock(kBb);
      Value kIv = kBb->getArgument(0);
      Value srcOff = hAdd(hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])),
                               hMul(kIv, hConst(st[bk]))),
                          hMul(cV, hConst(st[bn])));
      Value srcPtr = emitPtr(u16Ty, true, source, srcOff);
      Value outPtr =
          emitPtr(f32Ty, false, dstBuf, hMul(hAdd(hMul(pIv, K_v), kIv), nr_v));
      Block *jBb = makeFor(z0, validV, c1);
      enterBlock(jBb);
      Value jIv = jBb->getArgument(0);
      emitElemAssign(elem.isBF16() ? "expand_bf" : "expand_f16", outPtr, jIv,
                     f32Ty, srcPtr, hMul(jIv, hConst(st[bn])), u16Ty, 4);
      enterBlock(kBb);
      Block *zIf = makeIf(hCmp(arith::CmpIPredicate::slt, validV, nr_v));
      enterBlock(zIf);
      emitSpan("zero",
               {emitPtr(f32Ty, false, outPtr, validV), hSub(nr_v, validV)}, 4);
    }
  } else if (kind == "pack-rhs-panels") {
    int64_t bk = kAxis, bn = freeAxis, bb = batchAxis;
    Value pIv = ordinal;
    Value gV = ncStatic ? hDiv(pIv, nc_v) : z0;
    Value cV = ncStatic ? hMul(hRem(pIv, nc_v), nr_v) : z0;
    Value validV = hMin(hSub(N_v, cV), nr_v);
    if (bytes == 2 && pop->hasAttr("cpu.transpose_panel")) {
      Value srcOff =
          hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])), hMul(cV, hConst(st[bn])));
      Value srcPtr = emitPtr(u16Ty, true, source, srcOff);
      Value outPtr = emitPtr(u16Ty, false, dstBuf, hMul(pIv, hConst(K * nr)));
      emitSpan("pack_transpose_u16",
               {outPtr, srcPtr, K_v, validV, nr_v, hConst(st[bn])}, 2);
    } else {
      Block *kBb = makeFor(z0, K_v, c1);
      enterBlock(kBb);
      Value kIv = kBb->getArgument(0);
      Value outPtr =
          emitPtr(u8Ty, false, dstBuf,
                  hMul(hAdd(hMul(pIv, K_v), kIv), hConst(nr * bytes)));
      if (st[bn] == 1) {
        Value srcOff = hMul(hAdd(hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])),
                                      hMul(kIv, hConst(st[bk]))),
                                 cV),
                            hConst(bytes));
        Value srcPtr = emitPtr(u8Ty, true, source, srcOff);
        emitSpan("memcpy", {outPtr, srcPtr, validV}, bytes);
      } else {
        Value srcOff = hMul(hAdd(hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])),
                                      hMul(kIv, hConst(st[bk]))),
                                 hMul(cV, hConst(st[bn]))),
                            hConst(bytes));
        Value srcPtr = emitPtr(u8Ty, true, source, srcOff);
        Block *jBb = makeFor(z0, validV, c1);
        enterBlock(jBb);
        Value jIv = jBb->getArgument(0);
        emitElemMemcpy(
            emitPtr(u8Ty, false, outPtr, hMul(jIv, hConst(bytes))),
            emitPtr(u8Ty, true, srcPtr, hMul(jIv, hConst(st[bn] * bytes))),
            bytes);
        enterBlock(kBb);
      }
      Block *zIf = makeIf(hCmp(arith::CmpIPredicate::slt, validV, nr_v));
      enterBlock(zIf);
      emitSpan("zero",
               {emitPtr(u8Ty, false, outPtr, hMul(validV, hConst(bytes))),
                hSub(nr_v, validV)},
               bytes);
    }
  } else if (kind == "pack-vnni") {
    int64_t bk = kAxis, bn = freeAxis, bb = batchAxis;
    Type packElemTy = bytes == 1 ? u8Ty : u16Ty;
    int64_t kBlk = pop->getAttrOfType<IntegerAttr>("k_block").getInt();
    int64_t kPad = llvm::alignTo(K, kBlk);
    Value kPadV = body.getArgument(8), kFullV = body.getArgument(9),
          kBlkV = body.getArgument(10);
    Value pIv = ordinal;
    Value gV = ncStatic ? hDiv(pIv, nc_v) : z0;
    Value cV = ncStatic ? hMul(hRem(pIv, nc_v), nr_v) : z0;
    Value validV = hMin(hSub(N_v, cV), nr_v);
    Value outPtr =
        emitPtr(packElemTy, false, dstBuf, hMul(pIv, hConst(kPad * nr)));
    {
      Block *zIf = makeIf(hOr(hCmp(arith::CmpIPredicate::slt, validV, nr_v),
                              hCmp(arith::CmpIPredicate::sgt, kPadV, K_v)));
      enterBlock(zIf);
      emitSpan("zero", {outPtr, hConst(kPad * nr)}, bytes);
    }
    enterBlock(&body);
    if (auto srcTile = pop->getAttrOfType<IntegerAttr>("source_k_tile");
        srcTile && srcTile.getInt() > 0) {
      int64_t tWidth = srcTile.getInt();
      Value srcPtr = emitPtr(packElemTy, true, source,
                             hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])),
                                  hMul(cV, hConst(st[bn]))));
      Block *ktBb = makeFor(z0, kFullV, hConst(tWidth));
      enterBlock(ktBb);
      Value ktIv = ktBb->getArgument(0);
      Block *jBb = makeFor(z0, validV, c1);
      enterBlock(jBb);
      Value jIv = jBb->getArgument(0);
      Block *kBb =
          makeFor(ktIv, hMin(kFullV, hAdd(ktIv, hConst(tWidth))), kBlkV);
      enterBlock(kBb);
      Value kIv = kBb->getArgument(0);
      Value dstOff = hMul(hAdd(hMul(hDiv(kIv, kBlkV), nr_v), jIv), kBlkV);
      Value srcOff = hAdd(hMul(jIv, hConst(st[bn])), kIv);
      emitElemMemcpy(emitPtr(packElemTy, false, outPtr, dstOff),
                     emitPtr(packElemTy, true, srcPtr, srcOff), 4);
    } else {
      Block *kbBb = makeFor(z0, kFullV, kBlkV);
      enterBlock(kbBb);
      Value kbIv = kbBb->getArgument(0);
      Value basePtr = emitPtr(packElemTy, true, source,
                              hAdd(hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])),
                                        hMul(cV, hConst(st[bn]))),
                                   hMul(kbIv, hConst(st[bk]))));
      Value dstKPtr = emitPtr(packElemTy, false, outPtr,
                              hMul(hDiv(kbIv, kBlkV), hConst(nr * kBlk)));
      Block *jBb = makeFor(z0, validV, c1, true);
      enterBlock(jBb);
      Value jIv = jBb->getArgument(0);
      Block *lBb = makeFor(z0, kBlkV, c1);
      enterBlock(lBb);
      Value laneIv = lBb->getArgument(0);
      emitElemAssign(
          "assign", dstKPtr, hAdd(hMul(jIv, kBlkV), laneIv), packElemTy,
          basePtr,
          hAdd(hMul(jIv, hConst(st[bn])), hMul(laneIv, hConst(st[bk]))),
          packElemTy, bytes);
    }
    enterBlock(&body);
    {
      Block *kbTail = makeFor(kFullV, K_v, kBlkV);
      enterBlock(kbTail);
      Value kbIv = kbTail->getArgument(0);
      Value basePtr = emitPtr(packElemTy, true, source,
                              hAdd(hAdd(hMul(gV, hConst(bb < 0 ? 0 : st[bb])),
                                        hMul(cV, hConst(st[bn]))),
                                   hMul(kbIv, hConst(st[bk]))));
      Block *jBb = makeFor(z0, validV, c1);
      enterBlock(jBb);
      Value jIv = jBb->getArgument(0);
      Block *lBb = makeFor(z0, kBlkV, c1);
      enterBlock(lBb);
      Value laneIv = lBb->getArgument(0);
      Block *inIf =
          makeIf(hCmp(arith::CmpIPredicate::slt, hAdd(kbIv, laneIv), K_v));
      enterBlock(inIf);
      Value dstIdx = hAdd(
          hAdd(hMul(hDiv(kbIv, kBlkV), hConst(nr * kBlk)), hMul(jIv, kBlkV)),
          laneIv);
      emitElemAssign(
          "assign", outPtr, dstIdx, packElemTy, basePtr,
          hAdd(hMul(jIv, hConst(st[bn])), hMul(laneIv, hConst(st[bk]))),
          packElemTy, bytes);
    }
  }
}

void buildPanelLoop(Operation *prep, int64_t m, int64_t n, int64_t k, int64_t nr,
                    int64_t columnPanels) {
  buildPanelRegion(prep, m, n, k, nr, columnPanels, false, false);
}

void materializePanelPreparations(func::FuncOp fn, bool zeroTailSpan) {
  auto *task = findMatrixTask(fn);
  if (!task)
    return;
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
    if (prep->getRegion(0).empty())
      buildPanelLoop(prep, extents[0], n, extents[2], nr, columnPanels);
    if (stream && prep->getRegion(1).empty())
      buildPanelRegion(prep, extents[0], n, extents[2], nr, columnPanels,
                       true, zeroTailSpan);
  }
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
  Value scratch = b.create<PanelScratch>(loc, b.getIndexType(), host.index(64),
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
  host.span("zero", {correction, tileColumns}, 4);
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
      panel.mappedWindow(
          team, outputShape,
          [&](Value lo, Value hi, Value step) {
            return host.distributedLoop(lo, hi, step, false, true);
          },
          [&]() -> Value {
            return b.create<PanelScratch>(loc, b.getIndexType(), depth,
                  standaloneTeam ? b.getI64IntegerAttr(k) : IntegerAttr{});
          },
          [&](Value value, Value buffer, Value offset, Type type, bool widen) {
            b.create<PanelMapStore>(loc, value, buffer, offset, TypeAttr::get(type),
                                    b.getBoolAttr(widen));
          });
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
  for (auto &op : body.without_terminator()) {
    auto *copy = b.clone(op, map);
    copy->walk([&](Operation *nested) {
      if (isa<scf::ForOp, scf::IfOp>(nested) &&
          !nested->hasAttr("cpu.host_worksharing"))
        nested->setAttr("cpu.host_packing", b.getUnitAttr());
      // Earlier CPU checkpoints represented addresses with a memref carrier.
      if (auto addr = dyn_cast<PanelAddress>(nested))
        if (auto memref = dyn_cast<MemRefType>(addr.getPointer().getType())) {
          addr.setElementTypeAttr(TypeAttr::get(memref.getElementType()));
          addr.getPointer().setType(b.getIndexType());
        }
    });
  }
  return success();
}
} // namespace intentdsl::cpu
