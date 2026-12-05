#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"

namespace intentdsl::cpu {
using namespace mlir;

bool hasPanelLoop(StringRef kind) {
  return kind == "widen-lhs-f32" || kind == "widen-pack-rhs-f32" ||
         kind == "pack-rhs-panels" || kind == "pack-vnni";
}

void buildPanelLoop(Operation *pop, int64_t M, int64_t N, int64_t K, int64_t nr,
                    int64_t ncStatic) {
  OpBuilder b(pop);
  Location loc = pop->getLoc();
  StringRef kind = pop->getAttrOfType<StringAttr>("kind").getValue();
  bool lhs = kind == "widen-lhs-f32";
  int64_t banks = pop->getAttrOfType<IntegerAttr>("cpu.banks").getInt();
  int64_t iterations = banks * (lhs ? M : ncStatic);
  pop->setAttr("cpu.pack_iterations", b.getI64IntegerAttr(iterations));
  if (iterations > 1 && __int128(iterations) * K * (lhs ? 1 : nr) >= 16384)
    pop->setAttr("cpu.parallel_pack", b.getUnitAttr());
  auto source = cast<BlockArgument>(pop->getOperand(0));
  Value dstBuf = pop->getOperand(1);
  auto fn = pop->getParentOfType<func::FuncOp>();
  auto st = fn.getArgAttrOfType<DenseI64ArrayAttr>(source.getArgNumber(),
                                                   "cpu.strides");
  Type elem = cast<MemRefType>(source.getType()).getElementType();
  int64_t bytes = elem.getIntOrFloatBitWidth() / 8;
  int64_t kAxis =
      pop->getAttrOfType<IntegerAttr>(lhs ? "lhs_k" : "rhs_k").getInt();
  int64_t batchAxis =
      pop->getAttrOfType<IntegerAttr>(lhs ? "lhs_batch" : "rhs_batch").getInt();
  int64_t freeAxis = pop->getAttrOfType<IntegerAttr>("cpu.free_axis").getInt();
  Block &body = pop->getRegion(0).emplaceBlock();
  // The host worksharing loop supplies its ordinal and invariant bounds.
  for (unsigned i = 0; i < (kind == "pack-vnni" ? 11u : 8u); ++i)
    body.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToEnd(&body);
  b.create(OperationState(loc, "cpu.end"));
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
    OperationState addr(loc, "cpu.panel_address");
    addr.addOperands({base, offset});
    addr.addTypes(MemRefType::get({ShapedType::kDynamic}, type));
    addr.addAttribute("is_const", b.getBoolAttr(isConst));
    return b.create(addr)->getResult(0);
  };
  auto transfer = [&](StringRef name, StringRef op, ValueRange operands,
                      int64_t width, Type dstType = {}, Type srcType = {}) {
    OperationState state(loc, name);
    state.addOperands(operands);
    state.addAttribute("op", b.getStringAttr(op));
    state.addAttribute("elem_bytes", b.getI64IntegerAttr(width));
    if (dstType)
      state.addAttribute("dst_type", TypeAttr::get(dstType));
    if (srcType)
      state.addAttribute("src_type", TypeAttr::get(srcType));
    b.create(state);
  };
  auto emitSpan = [&](StringRef op, ValueRange operands, int64_t width) {
    transfer("cpu.panel_span", op, operands, width);
  };
  auto emitElemAssign = [&](StringRef op, Value dst, Value di, Type dt,
                            Value src, Value si, Type st, int64_t width) {
    transfer("cpu.panel_element", op, {dst, di, src, si}, width, dt, st);
  };
  auto emitElemMemcpy = [&](Value dst, Value src, int64_t width) {
    transfer("cpu.panel_element", "memcpy", {dst, src}, width);
  };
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

namespace {
LogicalResult lowerBlock(Block &body, OpBuilder &b, IRMapping &map,
                         PanelPrimitives target) {
  for (auto &op : body.without_terminator()) {
    SmallVector<Value> args;
    for (Value v : op.getOperands()) {
      if (!map.contains(v))
        return op.emitError("capture is outside the CPU panel inputs");
      args.push_back(map.lookup(v));
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (loop.getNumResults() || !loop.getInitArgs().empty())
        return loop.emitError("packing loop cannot carry a reduction");
      Block *inner =
          target.loop(args[0], args[1], args[2], op.hasAttr("cpu.vectorize"));
      map.map(loop.getInductionVar(), inner->getArgument(0));
      OpBuilder::InsertionGuard save(b);
      b.setInsertionPoint(inner->getTerminator());
      if (failed(lowerBlock(*loop.getBody(), b, map, target)))
        return failure();
    } else if (auto guard = dyn_cast<scf::IfOp>(op)) {
      if (!guard.getElseRegion().empty() || guard.getNumResults())
        return guard.emitError("packing guard must only protect transfers");
      Block *inner = target.guard(args[0]);
      OpBuilder::InsertionGuard save(b);
      b.setInsertionPoint(inner->getTerminator());
      if (failed(lowerBlock(guard.getThenRegion().front(), b, map, target)))
        return failure();
    } else if (op.getName().getStringRef() == "cpu.panel_address") {
      auto result = op.getResult(0);
      auto elem = cast<MemRefType>(result.getType()).getElementType();
      map.map(result,
              target.address(elem,
                             op.getAttrOfType<BoolAttr>("is_const").getValue(),
                             args[0], args[1]));
    } else if (op.getName().getStringRef() == "cpu.panel_element" ||
               op.getName().getStringRef() == "cpu.panel_span") {
      target.transfer(op.getName().getStringRef() == "cpu.panel_span", args,
                      op.getAttrs());
    } else if (op.getName().getDialectNamespace() == "arith") {
      b.clone(op, map);
    } else {
      return op.emitError("unsupported CPU panel instruction");
    }
  }
  return success();
}
} // namespace

LogicalResult lowerPanelLoop(OpBuilder &b, Operation &prep, Value source,
                             Value dest, ValueRange indices,
                             PanelPrimitives target) {
  if (prep.getNumRegions() != 1 || !llvm::hasSingleElement(prep.getRegion(0)) ||
      prep.getRegion(0).front().getNumArguments() != indices.size())
    return prep.emitError("missing CPU packing loop or invalid bounds");
  IRMapping map;
  map.map(prep.getOperand(0), source);
  map.map(prep.getOperand(1), dest);
  Block &body = prep.getRegion(0).front();
  map.map(body.getArguments(), indices);
  return lowerBlock(body, b, map, target);
}
} // namespace intentdsl::cpu
