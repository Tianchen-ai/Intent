#include "intentdsl/levels/execution/cpu/ir/HostBuilder.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerChoice.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"

namespace intentdsl::cpu {
using namespace mlir;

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

Block *HostBuilder::guard(Value cond) {
  auto branch = b.create<scf::IfOp>(loc, cond, /*withElseRegion=*/false);
  branch->setAttr("cpu.host_packing", b.getUnitAttr());
  return &branch.getThenRegion().front();
}

Block *HostBuilder::loop(Value lb, Value ub, Value step) {
  auto loop = b.create<scf::ForOp>(loc, lb, ub, step);
  loop->setAttr("cpu.host_packing", b.getUnitAttr());
  return loop.getBody();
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
  auto ptr = LLVM::LLVMPointerType::get(b.getContext());
  if (!isa<LLVM::LLVMPointerType>(base.getType())) {
    if (isa<MemRefType>(base.getType()))
      base = b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, base);
    auto bits = b.create<arith::IndexCastUIOp>(loc, b.getI64Type(), base);
    base = b.create<LLVM::IntToPtrOp>(loc, ptr, bits);
  }
  Value displacement = b.create<arith::IndexCastUIOp>(loc, b.getI64Type(), off);
  auto gep = b.create<LLVM::GEPOp>(loc, ptr, elemTy, base,
                                    ArrayRef<LLVM::GEPArg>{displacement});
  if (isConst)
    gep->setAttr("cpu.readonly", b.getUnitAttr());
  return gep;
}

Value HostBuilder::load(Value basePtr, Value idx, Type elemTy, Type resTy) {
  auto at = b.create<memref::ReinterpretCastOp>(
      loc, basePtr, OpFoldResult(idx), ArrayRef<OpFoldResult>{}, ArrayRef<OpFoldResult>{});
  Value value = b.create<memref::LoadOp>(loc, at.getResult(), ValueRange{});
  if (resTy && resTy.isIndex()) {
    auto bits = b.getIntegerType(elemTy.getIntOrFloatBitWidth());
    if (value.getType() != bits)
      value = b.create<arith::BitcastOp>(loc, bits, value);
    if (elemTy.isUnsignedInteger())
      return b.create<arith::IndexCastUIOp>(loc, resTy, value);
    return b.create<arith::IndexCastOp>(loc, resTy, value);
  }
  return convertMatrixElement(b, loc, value, resTy ? resTy : elemTy);
}

Value HostBuilder::loadIndex(Value basePtr, Value idx, Type elemTy) {
  return load(basePtr, idx, elemTy, b.getIndexType());
}

void HostBuilder::span(StringRef opKind, ValueRange args, int64_t eb,
                       ArrayRef<int64_t> params, Attribute fmtAttr) {
  b.create<PanelSpan>(loc, args, b.getStringAttr(opKind), b.getI64IntegerAttr(eb),
                      params.empty() ? DenseI64ArrayAttr{} : b.getDenseI64ArrayAttr(params),
                      dyn_cast_or_null<StringAttr>(fmtAttr));
}

void HostBuilder::element(StringRef opKind, Value dstPtr, Value dstIdx,
                          Type dstTy, Value srcPtr, Value srcIdx, Type srcTy,
                          int64_t eb) {
  b.create<PanelElement>(loc, ValueRange{dstPtr, dstIdx, srcPtr, srcIdx},
                         b.getStringAttr(opKind), b.getI64IntegerAttr(eb),
                         TypeAttr::get(dstTy), TypeAttr::get(srcTy));
}

void HostBuilder::copyElement(Value dstPtr, Value srcPtr, int64_t eb) {
  b.create<PanelElement>(loc, ValueRange{dstPtr, srcPtr}, b.getStringAttr("memcpy"),
                         b.getI64IntegerAttr(eb), TypeAttr{}, TypeAttr{});
}

Value HostBuilder::allocate(Value count, Type elemTy, int64_t wsSlot,
                            StringRef place, int64_t elemBytes,
                            std::optional<int64_t> staticCnt,
                            ArrayRef<Value> cleanPtrs,
                            ArrayRef<int64_t> cleanSlots) {
  return b.create<PanelWorkspaceAcquire>(
        loc, MemRefType::get({ShapedType::kDynamic}, elemTy), count, cleanPtrs, TypeAttr::get(elemTy),
        b.getI64IntegerAttr(wsSlot), b.getStringAttr(place),
        b.getI64IntegerAttr(elemBytes),
        staticCnt ? b.getI64IntegerAttr(*staticCnt) : IntegerAttr{},
        cleanSlots.empty() ? DenseI64ArrayAttr{} : b.getDenseI64ArrayAttr(cleanSlots));
}
} // namespace intentdsl::cpu
