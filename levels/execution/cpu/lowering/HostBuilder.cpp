#include "intentdsl/levels/execution/cpu/ir/HostBuilder.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerChoice.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::cpu {
using namespace mlir;

Operation *HostBuilder::op(StringRef name, ValueRange inputs, TypeRange types,
                           ArrayRef<NamedAttribute> attrs) {
  OperationState s(loc, (dialect + "." + name).str());
  s.addOperands(inputs);
  s.addTypes(types);
  s.addAttributes(attrs);
  return b.create(s);
}
Block *HostBuilder::workshare(ValueRange boundsAndControls, bool simd,
                              bool nowait, StringRef schedule,
                              ArrayRef<NamedAttribute> clauses) {
  NamedAttrList attrs(clauses);
  attrs.set("schedule", b.getStringAttr(schedule));
  attrs.set("simd", b.getBoolAttr(simd));
  if (nowait)
    attrs.set("nowait", b.getBoolAttr(true));
  return region("host_omp_for", boundsAndControls, attrs.getAttrs(), true);
}
Value HostBuilder::index(int64_t v) {
  return b.create<arith::ConstantIndexOp>(loc, v);
}

Value HostBuilder::boolean(bool v) {
  return b.create<arith::ConstantIntOp>(loc, v ? 1 : 0, 1);
}

Value HostBuilder::zeroF32() {
  return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.0f));
}

Value HostBuilder::add(Value x, Value y) {
  return b.create<arith::AddIOp>(loc, x, y);
}

Value HostBuilder::sub(Value x, Value y) {
  return b.create<arith::SubIOp>(loc, x, y);
}

Value HostBuilder::mul(Value x, Value y) {
  return b.create<arith::MulIOp>(loc, x, y);
}

Value HostBuilder::div(Value x, Value y) {
  return b.create<arith::DivSIOp>(loc, x, y);
}

Value HostBuilder::rem(Value x, Value y) {
  return b.create<arith::RemSIOp>(loc, x, y);
}

Value HostBuilder::min(Value x, Value y) {
  return b.create<arith::MinSIOp>(loc, x, y);
}

Value HostBuilder::cmp(arith::CmpIPredicate p, Value x, Value y) {
  return b.create<arith::CmpIOp>(loc, p, x, y);
}
Value HostBuilder::inRange(Value x, int64_t extent) {
  return bitAnd(cmp(arith::CmpIPredicate::sge, x, index(0)),
                cmp(arith::CmpIPredicate::slt, x, index(extent)));
}

Value HostBuilder::select(Value c, Value t, Value f) {
  return b.create<arith::SelectOp>(loc, c, t, f);
}

Value HostBuilder::bitAnd(Value x, Value y) {
  return b.create<arith::AndIOp>(loc, x, y);
}

Value HostBuilder::bitOr(Value x, Value y) {
  return b.create<arith::OrIOp>(loc, x, y);
}

Value HostBuilder::logicalNot(Value x) {
  return b.create<arith::XOrIOp>(loc, x, boolean(true));
}

void HostBuilder::enter(Block *bb) { b.setInsertionPoint(bb->getTerminator()); }

Block *HostBuilder::region(StringRef opName, ValueRange operands,
                           ArrayRef<NamedAttribute> attrs, bool withIv) {
  OperationState s(loc, (dialect + "." + opName).str());
  s.addOperands(operands);
  s.addAttributes(attrs);
  Block &bb = s.addRegion()->emplaceBlock();
  if (withIv)
    bb.addArgument(b.getIndexType(), loc);
  b.create(s);
  OpBuilder::InsertionGuard g(b);
  b.setInsertionPointToEnd(&bb);
  op("end");
  return &bb;
}

Block *HostBuilder::guard(Value cond) {
  if (dialect.empty()) {
    auto branch = b.create<scf::IfOp>(loc, cond, /*withElseRegion=*/false);
    branch->setAttr("cpu.host_packing", b.getUnitAttr());
    return &branch.getThenRegion().front();
  }
  return region("host_if", {cond}, {}, false);
}

Block *HostBuilder::loop(Value lb, Value ub, Value step) {
  if (dialect.empty()) {
    auto loop = b.create<scf::ForOp>(loc, lb, ub, step);
    loop->setAttr("cpu.host_packing", b.getUnitAttr());
    return loop.getBody();
  }
  return region("host_for", {lb, ub, step}, {}, true);
}

Block *HostBuilder::team(Value workers, Value condition, bool releaseHardware,
                         bool checkWorker, bool reduceStatus, bool combined) {
  auto launch = b.create<HostTeam>(loc, workers, condition, combined,
                                   releaseHardware, checkWorker, reduceStatus);
  Block &body = launch.getBody().emplaceBlock();
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(&body);
  b.create<end>(loc);
  return &body;
}

Block *HostBuilder::distributedLoop(Value lb, Value ub, Value step,
                                    bool nowait, bool simd, StringRef schedule,
                                    int64_t chunkSize, bool x86Simd,
                                    Value workers, Value parallelIf) {
  OpBuilder::InsertionGuard guard(b);
  if (workers)
    enter(team(workers, parallelIf, false, false, false, true));
  auto loop = b.create<scf::ForallOp>(loc, ArrayRef<OpFoldResult>{lb},
      ArrayRef<OpFoldResult>{ub}, ArrayRef<OpFoldResult>{step}, ValueRange{}, std::nullopt);
  loop->setAttr(
      "cpu.host_worksharing",
      HostWorksharingAttr::get(
          b.getContext(), b.getBoolAttr(nowait), b.getBoolAttr(simd),
          b.getBoolAttr(x86Simd), b.getStringAttr(schedule),
          chunkSize ? b.getI64IntegerAttr(chunkSize) : IntegerAttr{}));
  return loop.getBody();
}

Value HostBuilder::address(Type elemTy, bool isConst, Value base, Value off) {
  if (dialect.empty())
    return b.create<PanelAddress>(loc, b.getIndexType(), base, off,
                                  b.getBoolAttr(isConst), TypeAttr::get(elemTy));
  return op("host_ptr_offset", {base, off}, {b.getIndexType()},
            {b.getNamedAttr("elem_type", TypeAttr::get(elemTy)),
             b.getNamedAttr("is_const", b.getBoolAttr(isConst))})
      ->getResult(0);
}

Value HostBuilder::load(Value basePtr, Value idx, Type elemTy, Type resTy) {
  if (dialect.empty())
    return b.create<PanelLoadScalar>(loc, resTy ? resTy : elemTy, basePtr, idx,
                                     TypeAttr::get(elemTy));
  return op("host_load_scalar", {basePtr, idx}, {resTy ? resTy : elemTy},
            {b.getNamedAttr("elem_type", TypeAttr::get(elemTy))})
      ->getResult(0);
}

Value HostBuilder::loadIndex(Value basePtr, Value idx, Type elemTy) {
  return load(basePtr, idx, elemTy, b.getIndexType());
}

void HostBuilder::span(StringRef opKind, ValueRange args, int64_t eb,
                       ArrayRef<int64_t> params, Attribute fmtAttr) {
  if (dialect.empty()) {
    b.create<PanelSpan>(loc, args, b.getStringAttr(opKind), b.getI64IntegerAttr(eb),
                        params.empty() ? DenseI64ArrayAttr{} : b.getDenseI64ArrayAttr(params),
                        dyn_cast_or_null<StringAttr>(fmtAttr));
    return;
  }
  SmallVector<NamedAttribute, 4> attrs{
      b.getNamedAttr("op", b.getStringAttr(opKind)),
      b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(eb))};
  if (!params.empty())
    attrs.push_back(b.getNamedAttr("params", b.getDenseI64ArrayAttr(params)));
  if (fmtAttr)
    attrs.push_back(b.getNamedAttr("format", fmtAttr));
  op("host_span_op", args, {}, attrs);
}

void HostBuilder::element(StringRef opKind, Value dstPtr, Value dstIdx,
                          Type dstTy, Value srcPtr, Value srcIdx, Type srcTy,
                          int64_t eb) {
  if (dialect.empty()) {
    b.create<PanelElement>(loc, ValueRange{dstPtr, dstIdx, srcPtr, srcIdx},
                            b.getStringAttr(opKind), b.getI64IntegerAttr(eb),
                            TypeAttr::get(dstTy), TypeAttr::get(srcTy));
    return;
  }
  op("host_elem_op", {dstPtr, dstIdx, srcPtr, srcIdx}, {},
     {b.getNamedAttr("op", b.getStringAttr(opKind)),
      b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(eb)),
      b.getNamedAttr("dst_type", TypeAttr::get(dstTy)),
      b.getNamedAttr("src_type", TypeAttr::get(srcTy))});
}

void HostBuilder::copyElement(Value dstPtr, Value srcPtr, int64_t eb) {
  if (dialect.empty()) {
    b.create<PanelElement>(loc, ValueRange{dstPtr, srcPtr}, b.getStringAttr("memcpy"),
                            b.getI64IntegerAttr(eb), TypeAttr{}, TypeAttr{});
    return;
  }
  op("host_elem_op", {dstPtr, srcPtr}, {},
     {b.getNamedAttr("op", b.getStringAttr("memcpy")),
      b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(eb))});
}

void HostBuilder::storeElement(Value dstPtr, Value dstIdx, Type dstTy,
                               Value val, int64_t eb) {
  op("host_elem_op", {dstPtr, dstIdx, val}, {},
     {b.getNamedAttr("op", b.getStringAttr("assign")),
      b.getNamedAttr("elem_bytes", b.getI64IntegerAttr(eb)),
      b.getNamedAttr("dst_type", TypeAttr::get(dstTy))});
}

Value HostBuilder::allocate(Value count, Type elemTy, int64_t wsSlot,
                            StringRef place, int64_t elemBytes,
                            std::optional<int64_t> staticCnt,
                            ArrayRef<Value> cleanPtrs,
                            ArrayRef<int64_t> cleanSlots) {
  if (dialect.empty())
    return b.create<PanelWorkspaceAcquire>(
        loc, b.getIndexType(), count, cleanPtrs, TypeAttr::get(elemTy),
        b.getI64IntegerAttr(wsSlot), b.getStringAttr(place),
        b.getI64IntegerAttr(elemBytes),
        staticCnt ? b.getI64IntegerAttr(*staticCnt) : IntegerAttr{},
        cleanSlots.empty() ? DenseI64ArrayAttr{} : b.getDenseI64ArrayAttr(cleanSlots));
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
  return op("host_alloc", ops, {b.getIndexType()}, attrs)->getResult(0);
}
} // namespace intentdsl::cpu
