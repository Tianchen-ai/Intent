#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/PanelPacking.h"
#include "mlir/IR/IRMapping.h"

namespace intentdsl::cpu {
using namespace mlir;

MatrixRouting matrixRouting(Operation &domain) {
  MatrixRouting result;
  auto fn = domain.getParentOfType<func::FuncOp>();
  auto &dot = calculation(domain);
  auto slot = [](Value v) { return cast<BlockArgument>(v).getArgNumber(); };
  if (Value offsets = kir::contractOffsets(dot)) {
    result.offsetsSlot = slot(offsets);
    result.offsetsStride = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot(offsets), "cpu.strides")[0];
  }
  if (Value routes = kir::contractRoutes(dot)) {
    result.routesSlot = slot(routes);
    result.routesStride = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot(routes), "cpu.strides")[0];
    result.multiplicity = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot(domain.getOperand(0)), "cpu.shape")[1];
  }
  return result;
}

MatrixBuffers::MatrixBuffers(func::FuncOp fn) {
  for (auto &op : fn.front()) {
    auto name = op.getName().getStringRef();
    if (name == "cpu.alloc_buffer") allocations.push_back(&op);
    else if (name == "cpu.release_buffer") releases.push_back(&op);
    else if (name == "cpu.prepare_panels") {
      preparations.push_back(&op);
      auto kind = op.getAttrOfType<StringAttr>("kind");
      if (kind == "widen-lhs-f32") streamLeft = &op;
      if (kind == "widen-pack-rhs-f32") streamRight = &op;
    }
  }
}
void MatrixBuffers::addHostRequirements(OperationState &hfnState, Operation &dot, StringRef packing) const {
  Builder b(dot.getContext());
  auto inputType = [](Value v) { return cast<ShapedType>(v.getType()).getElementType(); };
  bool needsWidening = packing == "mapped-right-per-call" || packing == "mapped-f32-panels" ||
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
  if (dot.walk([](arith::MinimumFOp) { return WalkResult::interrupt(); }).wasInterrupted())
    hfnState.addAttribute("uses_minimumf", b.getUnitAttr());
  hfnState.addAttribute("uses_f16_math", b.getBoolAttr(usesF16Math));
  hfnState.addAttribute("uses_mx8_math", b.getBoolAttr(usesMx8Math));
  hfnState.addAttribute("uses_u16_pack_transpose",
                        b.getBoolAttr(usesU16PackTranspose));
  if (!quantFormatAttrs.empty())
    hfnState.addAttribute("quant_formats", b.getArrayAttr(quantFormatAttrs));
}

LogicalResult MatrixBuffers::prepare(OpBuilder &b, Block *team,
    llvm::function_ref<LogicalResult(Operation *, bool)> emit) const {
  for (auto [i, prep] : llvm::enumerate(preparations)) {
    OpBuilder::InsertionGuard save(b);
    b.setInsertionPoint(team->getTerminator());
    if (failed(emit(prep, i + 1 < preparations.size()))) return failure();
  }
  return success();
}
Value PanelHost::input(unsigned i) const {
  return arguments[cast<BlockArgument>(prep.getOperand(i)).getArgNumber()];
}
DenseI64ArrayAttr PanelHost::strides(unsigned i) const {
  return prep.getParentOfType<func::FuncOp>().getArgAttrOfType<DenseI64ArrayAttr>(
      cast<BlockArgument>(prep.getOperand(i)).getArgNumber(), "cpu.strides");
}
Type PanelHost::element(unsigned i) const {
  return cast<MemRefType>(prep.getOperand(i).getType()).getElementType();
}
void PanelHost::mappedWindow(Block *group, DenseI64ArrayAttr outputShape, Loop simd,
     llvm::function_ref<Value()> scratch, Store store) {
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

      Value ld3 = host.load(
          input(2),
          idxVal(2, {batchV, headV, chunkV, host.index(k - 1)}), f32Ty,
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
          wkBufs.push_back(scratch());
        {
          Block *k1Bb = host.loop(zero, depth, one);
          host.enter(k1Bb);
          Value kIv = k1Bb->getArgument(0);
          IRMapping map1;
          Value ld1 = host.load(input(1),
                                   idxVal(1, {batchV, headV, chunkV, kIv}),
                                   f32Ty, srcBb.getArgument(1).getType());
          Value ld2 = host.load(input(2),
                                   idxVal(2, {batchV, headV, chunkV, kIv}),
                                   f32Ty, srcBb.getArgument(2).getType());
          map1.map(srcBb.getArgument(1), ld1);
          map1.map(srcBb.getArgument(2), ld2);
          map1.map(srcBb.getArgument(3), ld3);
          for (auto &mop : srcBb.without_terminator())
            if (!mop.hasAttr("cpu.panel_column"))
              b.clone(mop, map1);
          for (size_t ci = 0; ci < kCut.size(); ++ci) {
            store(map1.lookup(kCut[ci]), wkBufs[ci], kIv, f32Ty, false);
          }
        }
        host.enter(group);
        Block *k2Bb = host.loop(zero, depth, one);
        host.enter(k2Bb);
        Value kIv = k2Bb->getArgument(0);
        IRMapping map2;
        map2.map(srcBb.getArgument(3), ld3);
        for (size_t ci = 0; ci < kCut.size(); ++ci) {
          Value wkVal = host.load(wkBufs[ci], kIv, f32Ty, kCut[ci].getType());
          map2.map(kCut[ci], wkVal);
        }
        Block *nBb = simd(zero, columns, one);
        host.enter(nBb);
        Value nIv = nBb->getArgument(0);
        Value ld0 = host.load(
            input(0),
            idxVal(0, {batchV, host.add(host.mul(chunkV, depth), kIv), groupV, nIv}),
            inputElement, inputElement);
        map2.map(srcBb.getArgument(0), ld0);
        for (auto &mop : srcBb.without_terminator())
          if (mop.hasAttr("cpu.panel_column"))
            b.clone(mop, map2);
        Value outIdx = host.add(host.mul(host.add(host.mul(gIv, depth), kIv), columns), nIv);
        store(projected(map2.lookup(term->getOperand(0))), dest, outIdx, dstElemTy, dstElemTy.isF32() && term->getOperand(0).getType().isBF16());
      } else {
        Block *kBb = host.loop(zero, depth, one);
        host.enter(kBb);
        Value kIv = kBb->getArgument(0);
        IRMapping mapping;
        Value ld1 = host.load(input(1),
                                 idxVal(1, {batchV, headV, chunkV, kIv}),
                                 f32Ty, srcBb.getArgument(1).getType());
        Value ld2 = host.load(input(2),
                                 idxVal(2, {batchV, headV, chunkV, kIv}),
                                 f32Ty, srcBb.getArgument(2).getType());
        mapping.map(srcBb.getArgument(1), ld1);
        mapping.map(srcBb.getArgument(2), ld2);
        mapping.map(srcBb.getArgument(3), ld3);
        for (auto &mop : srcBb.without_terminator())
          if (!mop.hasAttr("cpu.panel_column"))
            b.clone(mop, mapping);
        Block *nBb = simd(zero, columns, one);
        host.enter(nBb);
        Value nIv = nBb->getArgument(0);
        Value ld0 = host.load(
            input(0),
            idxVal(0, {batchV, host.add(host.mul(chunkV, depth), kIv), groupV, nIv}),
            inputElement, inputElement);
        mapping.map(srcBb.getArgument(0), ld0);
        for (auto &mop : srcBb.without_terminator())
          if (mop.hasAttr("cpu.panel_column"))
            b.clone(mop, mapping);
        Value outIdx = host.add(host.mul(host.add(host.mul(gIv, depth), kIv), columns), nIv);
        store(projected(mapping.lookup(term->getOperand(0))), dest, outIdx, dstElemTy, dstElemTy.isF32() && term->getOperand(0).getType().isBF16());
      }
}
void PanelHost::decodeBlock(Block *work, bool left) {
  Type f32Ty = b.getF32Type(), u8Ty = b.getIntegerType(8, false);
  if (left) {
      auto stA = strides(0);
      auto stS = strides(1);
      auto scaleType = element(1);
      int64_t scCode = scaleType.isF16() ? 1 : (scaleType.isBF16() ? 2 : 0);
      int64_t scBytes =
          scaleType.isF32() ? 4 : (scaleType.isF16() || scaleType.isBF16() ? 2 : 1);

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
      Value dstPtr = host.address(f32Ty, false, dest, host.mul(pIv, host.index(k * nr)));
      host.span("decode_quant_block_rhs",
               {dstPtr, input(0), input(1), cV, validV,
                tileColumns, depth},
               4, {stB[0], stB[1], stB[2], stS[0], stS[1], scCode, colAx},
               prep.getAttr("format"));
  }
}
void PanelHost::gatherRows(Block *work, int64_t mult) {
  auto stA = strides(0), stR = strides(2);
  Type type = element(0), f32Ty = b.getF32Type(), i32Ty = b.getI32Type();
  Type u16Ty = b.getIntegerType(16, false), u8Ty = b.getIntegerType(8, false);
  bool wide = prep.getAttrOfType<StringAttr>("kind") == "gather-widen-routed-lhs-f32";
  int64_t ak = prep.getAttrOfType<IntegerAttr>("lhs_k").getInt();
      host.enter(work);
      Value rIv = work->getArgument(0);
      Value routeDest = host.loadIndex(input(2),
                                        host.mul(rIv, host.index(stR[0])), i32Ty);
      Value srcV = host.div(routeDest, host.index(mult));
      if (wide) {
        Value fromPtr = host.address(u16Ty, true, input(0),
                                host.mul(srcV, host.index(stA[1 - ak])));
        Value toPtr = host.address(f32Ty, false, dest, host.mul(rIv, depth));
        Block *kBb = host.loop(zero, depth, one);
        host.enter(kBb);
        Value kIv = kBb->getArgument(0);
        host.element(type.isBF16() ? "expand_bf" : "expand_f16", toPtr, kIv,
                       f32Ty, fromPtr, host.mul(kIv, host.index(stA[ak])), u16Ty, 4);
      } else {
        int64_t bytes =
            type.getIntOrFloatBitWidth() / 8;
        Value fromPtr = host.address(u8Ty, true, input(0),
                                host.mul(srcV, host.index(stA[1 - ak] * bytes)));
        Value toPtr =
            host.address(u8Ty, false, dest, host.mul(rIv, host.index(k * bytes)));
        if (stA[ak] == 1) {
          host.span("memcpy", {toPtr, fromPtr, depth}, bytes);
        } else {
          Block *kBb = host.loop(zero, depth, one);
          host.enter(kBb);
          Value kIv = kBb->getArgument(0);
          host.copyElement(host.address(u8Ty, false, toPtr, host.mul(kIv, host.index(bytes))),
                         host.address(u8Ty, true, fromPtr,
                                 host.mul(kIv, host.index(stA[ak] * bytes))),
                         bytes);
        }
      }
}
LogicalResult PanelHost::pack(llvm::function_ref<Block *(int64_t, bool)> outer, Loop simd) {
  bool vnni = prep.getAttrOfType<StringAttr>("kind") == "pack-vnni";
  SmallVector<Value> bounds = {Value{}, zero, one, rows, columns, depth, tileColumns, columnTiles};
  if (vnni) {
    auto word = prep.getAttrOfType<IntegerAttr>("k_block").getInt();
    bounds.push_back(host.index(llvm::alignTo(k, word)));
    bounds.push_back(host.index(k / word * word));
    bounds.push_back(host.index(word));
  }
  auto *block = outer(prep.getAttrOfType<IntegerAttr>("cpu.pack_iterations").getInt(), vnni);
  host.enter(block);
  bounds[0] = block->getArgument(0);
  return lowerPanelLoop(b, prep, input(0), dest, bounds, {
      [&](Value lo, Value hi, Value step, bool vector) { return vector ? simd(lo, hi, step) : host.loop(lo, hi, step); },
      [&](Value cond) { return host.guard(cond); },
      [&](Type t, bool ro, Value base, Value offset) { return host.address(t, ro, base, offset); },
      [&](bool span, ValueRange args, ArrayRef<NamedAttribute> attrs) { host.transfer(span, args, attrs); }});
}
} // namespace intentdsl::cpu
