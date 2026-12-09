#include "Buffers.h"
#include "../capabilities/VectorMath.h"
#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/block/ir/FoldPanel.h"
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/storage/dsa/Dialect.h.inc"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/JSON.h"
#include <cmath>
#include <limits>
#include <set>
#include <tuple>

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/storage/dsa/Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using intentdsl::bangc_src::VecBinaryOp;
using intentdsl::bangc_src::VecScalarOp;
using intentdsl::bangc_src::VecCastOp;
using intentdsl::bangc_src::VecBinaryOpcode;
using intentdsl::bangc_src::symbolizeVecBinaryOpcode;
using intentdsl::bangc_src::VecScalarOpcode;
using intentdsl::bangc_src::symbolizeVecScalarOpcode;
using intentdsl::bangc_src::VecCastKind;
using namespace compilerinfra;
using intentdsl::dsa::CacheAccess;
using intentdsl::dsa::CacheAccessAttr;
using intentdsl::dsa::MemberMode;
using intentdsl::dsa::MemberModeAttr;
using intentdsl::dsa::OwnerSupplyMode;
using intentdsl::dsa::OwnerSupplyModeAttr;
using intentdsl::dsa::StreamAccessAttr;
using intentdsl::dsa::StreamTileAttr;
using intentdsl::iblock::OrderedLaneSum;
using intentdsl::iblock::OrderedSliceRead;
using intentdsl::iblock::OrderedSliceWrite;

namespace {
MemRefType memSpacePtr(MLIRContext *ctx, Type elem, int64_t space) {
  return MemRefType::get({ShapedType::kDynamic}, elem, AffineMap{},
                         IntegerAttr::get(IntegerType::get(ctx, 32), space));
}

struct OrderedLowerer {
  func::FuncOp fn;
  const TargetProfile &profile;
  Operation &space;
  OpBuilder b;
  Location loc;
  Buffers buffer{fn, b};
  Operation *constAnchor = nullptr;
  llvm::DenseMap<int64_t, Value> constI64Map;
  Value symGrid, symTaskId, symTaskDim;
  OrderedLowerer(func::FuncOp f, const TargetProfile &prof)
      : fn(f), profile(prof), space(f.front().front()), b(f.getContext()),
        loc(f.getLoc()) {}

  int64_t dimAttr(Value v, StringRef key, unsigned axis) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(
        cast<BlockArgument>(v).getArgNumber(), key)[axis];
  }

  int64_t memberExtent(Value v) {
    return intentdsl::kir::memberExtent(fn, v, "block.shape");
  }

  Value cI64(int64_t v) {
    if (!constAnchor)
      return b.create<arith::ConstantIntOp>(loc, v, 64);
    if (auto it = constI64Map.find(v); it != constI64Map.end())
      return it->second;
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPointAfter(constAnchor);
    Value res = b.create<arith::ConstantIntOp>(loc, v, 64);
    constAnchor = res.getDefiningOp();
    constI64Map[v] = res;
    return res;
  }

  Value cI32(int32_t v) {
    return b.create<arith::ConstantIntOp>(loc, v, 32);
  }

  Value cI1(bool v) {
    return b.create<arith::ConstantIntOp>(loc, v ? 1 : 0, 1);
  }

  Value cF32(float v) {
    return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(v));
  }

  Value toIdx(Value v) {
    return v.getType().isIndex()
               ? v
               : b.create<arith::IndexCastOp>(loc, b.getIndexType(), v)
                     .getResult();
  }

  Value toI64(Value v) {
    if (v.getType().isSignlessInteger(64))
      return v;
    if (v.getType().isIndex())
      return b.create<arith::IndexCastOp>(loc, b.getI64Type(), v).getResult();
    if (v.getType().isInteger(1))
      return b.create<arith::ExtUIOp>(loc, b.getI64Type(), v).getResult();
    return b.create<arith::ExtSIOp>(loc, b.getI64Type(), v).getResult();
  }

  Value floorDivSI(Value lhs, Value rhs) {
    return emitSignedFloorDiv(b, loc, lhs, rhs);
  }

  Operation *makeOp(StringRef name, ValueRange operands, TypeRange results = {},
                    ArrayRef<NamedAttribute> attrs = {},
                    StringRef contract = {}) {
    OperationState st(loc, ("bangc_src." + name).str());
    st.addOperands(operands);
    st.addTypes(results);
    st.addAttributes(attrs);
    if (!contract.empty()) {
      st.addAttribute("ci.implementation",
                      b.getStringAttr(("exits/bangc::" + contract).str()));
    }
    return b.create(st);
  }

  Value makeSym(StringRef s) {
    return makeOp("symbol", {}, {b.getI64Type()},
                  {b.getNamedAttr("name", b.getStringAttr(s))})
        ->getResult(0);
  }

  Value nramPtr(Value storageBuf, Value byteOff, Type elemTy) {
    return makeOp("nram_ptr", {storageBuf, byteOff},
                  {memSpacePtr(b.getContext(), elemTy, 1)})
        ->getResult(0);
  }

  Value makeAddr(Value base, ArrayRef<Value> coords, ArrayRef<Value> strides,
                 int64_t spaceId, Type elemOverride = {}) {
    Type elemTy = elemOverride ? elemOverride
                               : cast<MemRefType>(base.getType()).getElementType();
    SmallVector<Value> ops{base};
    ops.append(coords.begin(), coords.end());
    ops.append(strides.begin(), strides.end());
    int32_t n = static_cast<int32_t>(coords.size());
    return makeOp("address", ops, {memSpacePtr(b.getContext(), elemTy, spaceId)},
                  {b.getNamedAttr("index_bits", b.getI32IntegerAttr(64)),
                   b.getNamedAttr("operandSegmentSizes",
                                  b.getDenseI32ArrayAttr({1, n, n}))})
        ->getResult(0);
  }

  Value loadAt(Value ptr, Value idx, Type resTy = {}) {
    if (!resTy)
      resTy = cast<MemRefType>(ptr.getType()).getElementType();
    return makeOp("load_scalar", {ptr, idx}, {resTy})->getResult(0);
  }

  void storeAt(Value ptr, Value idx, Value val) {
    makeOp("store_scalar", {ptr, idx, val});
  }

  void memcpy1D(Value dst, Value src, Value elems, StringRef dir,
                bool isAsync = false) {
    makeOp("memcpy_1d", {dst, src, elems}, {},
           {b.getNamedAttr("direction", b.getStringAttr(dir)),
            b.getNamedAttr("async", b.getBoolAttr(isAsync))});
  }

  void memcpy2D(Value dst, Value src, Value width, Value dstStride,
                Value srcStride, Value segNum, StringRef dir) {
    makeOp("memcpy_2d", {dst, src, width, dstStride, srcStride, segNum}, {},
           {b.getNamedAttr("direction", b.getStringAttr(dir)),
            b.getNamedAttr("async", b.getBoolAttr(false))});
  }

  void sync(StringRef dom) {
    makeOp("sync", {}, {}, {b.getNamedAttr("domain", b.getStringAttr(dom))});
  }

  void fillVec(Value dst, Value lanes, Value val) {
    makeOp("fill", {dst, lanes, val});
  }

  scf::ForOp forLoop(Value lb, Value ub, Value step,
                     llvm::function_ref<void(Value)> bodyFn) {
    return b.create<scf::ForOp>(
        loc, toIdx(lb), toIdx(ub), toIdx(step), ValueRange{},
        [&](OpBuilder &nb, Location l, Value iv, ValueRange) {
          OpBuilder::InsertionGuard g(b);
          b.restoreInsertionPoint(nb.saveInsertionPoint());
          bodyFn(toI64(iv));
          b.create<scf::YieldOp>(l);
        });
  }

  scf::ForOp
  forLoopCarry(Value lb, Value ub, Value step, ValueRange inits,
               llvm::function_ref<void(Value, ValueRange)> bodyFn) {
    return b.create<scf::ForOp>(
        loc, toIdx(lb), toIdx(ub), toIdx(step), inits,
        [&](OpBuilder &nb, Location, Value iv, ValueRange args) {
          OpBuilder::InsertionGuard g(b);
          b.restoreInsertionPoint(nb.saveInsertionPoint());
          bodyFn(toI64(iv), args);
        });
  }

  scf::IfOp ifThen(Value cond, llvm::function_ref<void()> thenFn) {
    return b.create<scf::IfOp>(loc, cond, [&](OpBuilder &nb, Location l) {
      OpBuilder::InsertionGuard g(b);
      b.restoreInsertionPoint(nb.saveInsertionPoint());
      thenFn();
      b.create<scf::YieldOp>(l);
    });
  }

  scf::IfOp ifThenElse(Value cond, TypeRange resultTypes,
                       llvm::function_ref<void()> thenFn,
                       llvm::function_ref<void()> elseFn,
                       bool autoYield = true) {
    auto ifOp = b.create<scf::IfOp>(loc, resultTypes, cond, true);
    {
      OpBuilder::InsertionGuard g(b);
      if (!ifOp.thenBlock()->empty() &&
          isa<scf::YieldOp>(ifOp.thenBlock()->back()))
        ifOp.thenBlock()->back().erase();
      if (!ifOp.elseBlock()->empty() &&
          isa<scf::YieldOp>(ifOp.elseBlock()->back()))
        ifOp.elseBlock()->back().erase();
      b.setInsertionPointToEnd(ifOp.thenBlock());
      thenFn();
      if (autoYield)
        b.create<scf::YieldOp>(loc);
      b.setInsertionPointToEnd(ifOp.elseBlock());
      elseFn();
      if (autoYield)
        b.create<scf::YieldOp>(loc);
    }
    return ifOp;
  }

  Value lowerScalarExpr(Operation &op, llvm::DenseMap<Value, Value> &env) {
    StringRef n = op.getName().getStringRef();
    StringRef kind = op.getName().stripDialect();
    auto a = [&](unsigned i) { return env.lookup(op.getOperand(i)); };
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      SmallVector<Value> cs, ss;
      for (auto [i, v] : llvm::enumerate(ld.getIndices())) {
        cs.push_back(env.lookup(v));
        ss.push_back(cI64(dimAttr(ld.getMemref(), "block.strides", i)));
      }
      return loadAt(makeAddr(ld.getMemref(), cs, ss, 0), cI64(0));
    }
    if (auto d = dyn_cast<memref::DimOp>(op))
      return cI64(dimAttr(d.getSource(), "block.shape", *d.getConstantIndex()));
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      if (auto fa = dyn_cast<FloatAttr>(c.getValue()))
        return b.create<arith::ConstantOp>(loc, fa);
      auto ia = cast<IntegerAttr>(c.getValue());
      if (c.getType().isIndex() || c.getType().isSignlessInteger(64))
        return cI64(ia.getInt());
      if (c.getType().isInteger(1))
        return cI1(!ia.getValue().isZero());
      return b.create<arith::ConstantOp>(loc, ia);
    }
    if (n == "arith.index_cast") {
      if (op.getResult(0).getType().isIndex())
        return toI64(a(0));
      Value v64 = toI64(a(0));
      if (op.getResult(0).getType().isSignlessInteger(64))
        return v64;
      return b.create<arith::TruncIOp>(loc, op.getResult(0).getType(), v64);
    }
    if (n == "arith.index_castui") {
      Value u64 = a(0).getType().isSignlessInteger(64)
                      ? a(0)
                      : a(0).getType().isIndex()
                            ? b.create<arith::IndexCastUIOp>(loc, b.getI64Type(),
                                                             a(0))
                                  .getResult()
                            : b.create<arith::ExtUIOp>(loc, b.getI64Type(), a(0))
                                  .getResult();
      if (op.getResult(0).getType().isIndex() ||
          op.getResult(0).getType().isSignlessInteger(64))
        return u64;
      return b.create<arith::TruncIOp>(loc, op.getResult(0).getType(), u64);
    }
    if (n == "arith.extsi")
      return b.create<arith::ExtSIOp>(loc, op.getResult(0).getType(), a(0));
    if (n == "arith.extui")
      return b.create<arith::ExtUIOp>(loc, op.getResult(0).getType(), a(0));
    if (n == "arith.trunci")
      return b.create<arith::TruncIOp>(loc, op.getResult(0).getType(), a(0));
    if (n == "arith.sitofp" || n == "arith.uitofp") {
      Type to = op.getResult(0).getType();
      Type mid = to.isBF16() ? Type(b.getF32Type()) : to;
      Value fp = n == "arith.sitofp"
                     ? b.create<arith::SIToFPOp>(loc, mid, a(0)).getResult()
                     : b.create<arith::UIToFPOp>(loc, mid, a(0)).getResult();
      if (to.isBF16())
        return makeOp("bf16_scalar", {fp}, {b.getBF16Type()},
                      {b.getNamedAttr("mode", b.getStringAttr("narrow"))},
                      "bf16-scalar-convert")
            ->getResult(0);
      return fp;
    }
    if (n == "arith.fptosi" || n == "arith.fptoui") {
      Value src = a(0);
      if (src.getType().isBF16())
        src = makeOp("bf16_scalar", {src}, {b.getF32Type()},
                     {b.getNamedAttr("mode", b.getStringAttr("widen"))},
                     "bf16-scalar-convert")
                  ->getResult(0);
      Type to = op.getResult(0).getType().isIndex() ? Type(b.getI64Type())
                                                    : op.getResult(0).getType();
      return n == "arith.fptosi"
                 ? b.create<arith::FPToSIOp>(loc, to, src).getResult()
                 : b.create<arith::FPToUIOp>(loc, to, src).getResult();
    }
    if (n == "arith.extf") {
      Type from = op.getOperand(0).getType();
      if (from.isBF16())
        return makeOp("bf16_scalar", {a(0)}, {b.getF32Type()},
                      {b.getNamedAttr("mode", b.getStringAttr("widen"))},
                      "bf16-scalar-convert")
            ->getResult(0);
      return b.create<arith::ExtFOp>(loc, op.getResult(0).getType(), a(0));
    }
    if (n == "arith.truncf") {
      Type to = op.getResult(0).getType();
      if (to.isBF16())
        return makeOp("bf16_scalar", {a(0)}, {b.getBF16Type()},
                      {b.getNamedAttr("mode", b.getStringAttr("narrow"))},
                      "bf16-scalar-convert")
            ->getResult(0);
      return b.create<arith::TruncFOp>(loc, to, a(0));
    }
    if (n == "arith.maxnumf")
      return makeOp("scalar_math", {a(0), a(1)}, {b.getF32Type()},
                    {b.getNamedAttr("op", b.getStringAttr("max_num"))})
          ->getResult(0);
    if (n == "arith.minnumf")
      return b.create<arith::MinNumFOp>(loc, a(0), a(1));
    if (n == "math.sqrt" || n == "math.exp" || n == "math.exp2" ||
        n == "math.log" || n == "math.absf" || n == "math.floor") {
      StringRef mOp = kind == "absf" ? "fabs" : kind;
      return makeOp("scalar_math", {a(0)}, {b.getF32Type()},
                    {b.getNamedAttr("op", b.getStringAttr(mOp))})
          ->getResult(0);
    }
    auto constI64 = [](Value v) -> std::optional<int64_t> {
      if (!v || !v.getType().isSignlessInteger(64))
        return std::nullopt;
      if (auto cst = v.getDefiningOp<arith::ConstantOp>())
        if (auto ia = dyn_cast<IntegerAttr>(cst.getValue()))
          return ia.getInt();
      return std::nullopt;
    };
    if (n == "arith.addi") {
      if (auto c0 = constI64(a(0)), c1 = constI64(a(1)); c0 && c1)
        return cI64(int64_t(uint64_t(*c0) + uint64_t(*c1)));
      return b.create<arith::AddIOp>(loc, a(0), a(1));
    }
    if (n == "arith.subi") {
      if (auto c0 = constI64(a(0)), c1 = constI64(a(1)); c0 && c1)
        return cI64(int64_t(uint64_t(*c0) - uint64_t(*c1)));
      return b.create<arith::SubIOp>(loc, a(0), a(1));
    }
    if (n == "arith.muli") {
      if (auto c0 = constI64(a(0)), c1 = constI64(a(1)); c0 && c1)
        return cI64(int64_t(uint64_t(*c0) * uint64_t(*c1)));
      return b.create<arith::MulIOp>(loc, a(0), a(1));
    }
    if (n == "arith.divsi") {
      if (auto c0 = constI64(a(0)), c1 = constI64(a(1)); c0 && c1 && *c1 > 0)
        return cI64(*c0 / *c1);
      return b.create<arith::DivSIOp>(loc, a(0), a(1));
    }
    if (n == "arith.divui")
      return b.create<arith::DivUIOp>(loc, a(0), a(1));
    if (n == "arith.floordivsi") {
      if (auto c0 = constI64(a(0)), c1 = constI64(a(1)); c0 && c1 && *c1 > 0) {
        int64_t q = *c0 / *c1, r = *c0 % *c1;
        return cI64(r < 0 ? q - 1 : q);
      }
      return floorDivSI(a(0), a(1));
    }
    if (n == "arith.remsi") {
      if (auto c0 = constI64(a(0)), c1 = constI64(a(1)); c0 && c1 && *c1 > 0)
        return cI64(*c0 % *c1);
      return b.create<arith::RemSIOp>(loc, a(0), a(1));
    }
    if (n == "arith.remui")
      return b.create<arith::RemUIOp>(loc, a(0), a(1));
    if (n == "arith.minsi")
      return b.create<arith::MinSIOp>(loc, a(0), a(1));
    if (n == "arith.maxsi")
      return b.create<arith::MaxSIOp>(loc, a(0), a(1));
    if (n == "arith.minui")
      return b.create<arith::MinUIOp>(loc, a(0), a(1));
    if (n == "arith.maxui")
      return b.create<arith::MaxUIOp>(loc, a(0), a(1));
    if (n == "arith.andi")
      return b.create<arith::AndIOp>(loc, a(0), a(1));
    if (n == "arith.ori")
      return b.create<arith::OrIOp>(loc, a(0), a(1));
    if (n == "arith.xori")
      return b.create<arith::XOrIOp>(loc, a(0), a(1));
    if (n == "arith.shli")
      return b.create<arith::ShLIOp>(loc, a(0), a(1));
    if (n == "arith.shrsi")
      return b.create<arith::ShRSIOp>(loc, a(0), a(1));
    if (n == "arith.shrui")
      return b.create<arith::ShRUIOp>(loc, a(0), a(1));
    if (n == "arith.addf")
      return b.create<arith::AddFOp>(loc, a(0), a(1));
    if (n == "arith.subf")
      return b.create<arith::SubFOp>(loc, a(0), a(1));
    if (n == "arith.mulf")
      return b.create<arith::MulFOp>(loc, a(0), a(1));
    if (n == "arith.divf")
      return b.create<arith::DivFOp>(loc, a(0), a(1));
    if (n == "arith.negf")
      return b.create<arith::NegFOp>(loc, a(0));
    if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
      auto predicate = cmp.getPredicate();
      Value lhs = a(0), rhs = a(1);
      auto globalLoad = [](Value v) -> intentdsl::bangc_src::LoadScalarOp {
        auto load = v.getDefiningOp<intentdsl::bangc_src::LoadScalarOp>();
        if (!load)
          return {};
        auto ptr = cast<MemRefType>(load.getPtr().getType());
        auto addressSpace = dyn_cast_or_null<IntegerAttr>(ptr.getMemorySpace());
        if (!ptr.getElementType().isInteger(64) ||
            (addressSpace && addressSpace.getInt() != 0))
          return {};
        return load;
      };
      if (lhs.getType().isInteger(64) && rhs.getType().isInteger(64) &&
          (predicate == arith::CmpIPredicate::eq ||
           predicate == arith::CmpIPredicate::ne) &&
          (globalLoad(lhs) || globalLoad(rhs))) {
        // On mtp_372, a scalar GDRAM load followed by CNCC's eq.gpr.s64
        // aliases values that differ in bits 48–63. Compare the two
        // little-endian words from memory before using the scalar ALU.
        auto words = [&](Value v) -> std::pair<Value, Value> {
          if (auto load = globalLoad(v)) {
            OpBuilder::InsertionGuard guard(b);
            b.setInsertionPoint(load);
            Value ptr = makeAddr(load.getPtr(), {}, {}, 0, b.getI32Type());
            Value low = b.create<arith::MulIOp>(loc, load.getIndex(), cI64(2));
            Value high = b.create<arith::AddIOp>(loc, low, cI64(1));
            return {loadAt(ptr, low), loadAt(ptr, high)};
          }
          Value high = b.create<arith::ShRUIOp>(loc, v, cI64(32));
          return {b.create<arith::TruncIOp>(loc, b.getI32Type(), v),
                  b.create<arith::TruncIOp>(loc, b.getI32Type(), high)};
        };
        auto [lhsLow, lhsHigh] = words(lhs);
        auto [rhsLow, rhsHigh] = words(rhs);
        Value lo = b.create<arith::CmpIOp>(loc, predicate, lhsLow, rhsLow);
        Value hi = b.create<arith::CmpIOp>(loc, predicate, lhsHigh, rhsHigh);
        if (predicate == arith::CmpIPredicate::eq)
          return b.create<arith::AndIOp>(loc, lo, hi);
        return b.create<arith::OrIOp>(loc, lo, hi);
      }
      return b.create<arith::CmpIOp>(loc, predicate, lhs, rhs);
    }
    if (auto cmpf = dyn_cast<arith::CmpFOp>(op)) {
      Value lhs = a(0), rhs = a(1);
      if (lhs.getType().isBF16()) {
        lhs = makeOp("bf16_scalar", {lhs}, {b.getF32Type()},
                     {b.getNamedAttr("mode", b.getStringAttr("widen"))},
                     "bf16-scalar-convert")
                  ->getResult(0);
        rhs = makeOp("bf16_scalar", {rhs}, {b.getF32Type()},
                     {b.getNamedAttr("mode", b.getStringAttr("widen"))},
                     "bf16-scalar-convert")
                  ->getResult(0);
      }
      return b.create<arith::CmpFOp>(loc, cmpf.getPredicate(), lhs, rhs);
    }
    if (auto sel = dyn_cast<arith::SelectOp>(op))
      return b.create<arith::SelectOp>(loc, a(0), a(1), a(2));
    if ((op.getName().getDialectNamespace() == "math" ||
         n == "bangc_src.erfc" || n == "arith.maximumf" || n == "arith.minimumf" ||
         n == "arith.bitcast") && !isa<ShapedType>(op.getResult(0).getType())) {
      IRMapping mapping;
      for (Value operand : op.getOperands()) {
        auto value = env.lookup(operand);
        if (!value || value.getType() != operand.getType()) return {};
        mapping.map(operand, value);
      }
      return b.clone(op, mapping)->getResult(0);
    }
    if (op.getNumResults() == 1 && !op.getNumRegions() &&
        op.getResult(0).getType().isIntOrIndexOrFloat() &&
        isMemoryEffectFree(&op)) {
      IRMapping mapping;
      for (Value operand : op.getOperands()) {
        Value value = env.lookup(operand);
        if (!value)
          return {};
        if (operand.getType().isIndex())
          value = toIdx(value);
        if (value.getType() != operand.getType())
          return {};
        mapping.map(operand, value);
      }
      Value scalar = b.clone(op, mapping)->getResult(0);
      return scalar.getType().isIndex() ? toI64(scalar) : scalar;
    }
    return Value{};
  }

  // General single-owner lowering (direct, stage-slab, or 1-owner streams).
  struct GeneralState {
    Value storage, streambuf, deferred, slabLocal, poolScratch, scalarOut,
        vecPool;
    llvm::DenseMap<Value, Value> privateRows;
    Value scanOut, scanScratch, selectVals, selectIdx, selectScratch;
    Operation *windowFold = nullptr;
    Value foldedColumn, windowLane;
    Value matchingIndices, matches;
    const intentdsl::dsa::OwnerTicketBatch *tickets = nullptr;
    Value ticketKeys, ticketValues, ticketBase;
    int64_t selectWidth = 0;
    Value rowCacheView, rowCacheRaw, rowCacheF32;
    int64_t rowCacheLen = 0;
    SmallVector<Value, 4> rowCacheOuter;
    llvm::DenseMap<Value, Value> env;
    llvm::DenseMap<Operation *, Value> streams;
    llvm::DenseMap<Value, Value> batchRows;
  };

  bool tryEmitVectorStreamLoop(scf::ForOp loop, GeneralState &st) {
    if (!st.vecPool || !loop->hasAttr("dsa.vector_stream"))
      return false;

    auto tile = loop->getAttrOfType<StreamTileAttr>("dsa.stream_tile");
    int64_t N = tile.getExtent(), chunk = tile.getChunk();
    Value lower = cI64(0), upper = cI64(N);
    if (auto panel = dyn_cast<scf::ForOp>(loop->getParentOp());
        panel && panel->hasAttr("block.stream_panel_width")) {
      lower = st.env.lookup(loop.getLowerBound());
      upper = st.env.lookup(loop.getUpperBound());
    }
    bool isRed = loop.getNumResults() == 1;
    Block &body = *loop.getBody();
    auto momentTerms = intentdsl::block::momentTerms(loop);
    auto *yieldOp = body.getTerminator();
    Operation *redComb =
        isRed ? yieldOp->getOperand(0).getDefiningOp() : nullptr;

    auto localChunk = [&](Value view, Value start) -> Value {
      if (Value base = st.batchRows.lookup(view))
        return makeAddr(base, {start}, {cI64(1)}, 1);
      return {};
    };
    llvm::DenseSet<Operation *> placedStores;
    Value chunkStart;
    auto workSlot = [&](Operation &site, Type elem, bool mask = false) {
      if (!mask && chunkStart && site.getNumResults() == 1 &&
          site.getResult(0).getType() == elem && site.getResult(0).hasOneUse())
        if (auto store = dyn_cast<memref::StoreOp>(*site.getResult(0).user_begin()))
          if (Value dest = localChunk(store.getMemref(), chunkStart)) {
            placedStores.insert(store);
            return dest;
          }
      auto offsets = site.getAttrOfType<DenseI64ArrayAttr>("dsa.stream_offsets")
                         .asArrayRef();
      return nramPtr(st.vecPool, cI64(mask ? offsets.front() : offsets.back()),
                     elem);
    };
    Value expRedScratch =
        nramPtr(st.vecPool, cI64(buffer.extent("vector_scratch_offset")),
                b.getF32Type());
    Value narrowScratch =
        nramPtr(st.vecPool, cI64(buffer.extent("vector_scratch_offset")),
                b.getBF16Type());
    Value redScalarOut =
        nramPtr(st.vecPool, cI64(buffer.extent("vector_scalar_offset")),
                b.getF32Type());

    auto streamChunkGlobalPtr = [&](Value view, ValueRange indices, Value c0) {
      SmallVector<Value> addrC, addrS;
      for (auto [ax, cv] : llvm::enumerate(indices.drop_back())) {
        addrC.push_back(st.env.lookup(cv));
        addrS.push_back(cI64(dimAttr(view, "block.strides", ax)));
      }
      addrC.push_back(c0);
      addrS.push_back(cI64(1));
      return makeAddr(st.env.lookup(view), addrC, addrS, 0);
    };

    if (loop->getAttr("dsa.cached_access") ==
        CacheAccessAttr::get(b.getContext(), CacheAccess::ReduceRow)) {
      Value initVal = st.env.lookup(loop.getInitArgs()[0]);
      bool isMax = isa<arith::MaxNumFOp>(redComb);
      makeOp("row_reduce",
             {redScalarOut, expRedScratch, st.rowCacheF32, cI64(1), cI64(N),
              cI64(N)},
             {},
             {b.getNamedAttr("algebra",
                             b.getStringAttr(isMax ? "max_num" : "sum"))},
             "row-reduce");
      Value blk = loadAt(redScalarOut, cI64(0));
      st.env[loop.getResult(0)] =
          isMax ? makeOp("scalar_math", {initVal, blk}, {b.getF32Type()},
                         {b.getNamedAttr("op", b.getStringAttr("max_num"))})
                      ->getResult(0)
                : b.create<arith::AddFOp>(loc, initVal, blk).getResult();
      return true;
    }
    auto emitChunkBody = [&](Value c0, Value curLanes,
                             llvm::DenseMap<Value, Value> &vecEnv) {
      chunkStart = c0;
      llvm::DenseMap<Value, Value> scEnv = st.env;
      llvm::DenseMap<Value, Value> maskEnv;
      llvm::DenseMap<Value, Value> preWidened;

      auto emitBitSelect = [&](Operation &bop, Value mask, Value tV,
                               Value fV) -> Value {
        Value dst = workSlot(bop, b.getF32Type());
        bool tv = vecEnv.contains(tV), fv = vecEnv.contains(fV);
        if (tv && fv) {
          makeOp("vec_bitselect",
                 {dst, expRedScratch, mask, vecEnv.lookup(tV),
                  vecEnv.lookup(fV), curLanes},
                 {}, {b.getNamedAttr("mode", b.getStringAttr("vv"))},
                 "ieee-vec-bitselect");
        } else if (tv) {
          makeOp("vec_bitselect",
                 {dst, expRedScratch, mask, vecEnv.lookup(tV),
                  scEnv.lookup(fV), curLanes},
                 {}, {b.getNamedAttr("mode", b.getStringAttr("vs"))},
                 "ieee-vec-bitselect");
        } else {
          makeOp("vec_bitselect",
                 {dst, expRedScratch, mask, scEnv.lookup(tV),
                  vecEnv.lookup(fV), curLanes},
                 {}, {b.getNamedAttr("mode", b.getStringAttr("sv"))},
                 "ieee-vec-bitselect");
        }
        return dst;
      };

      auto atSelectedLane = [&](arith::CmpIOp cmp,
                                llvm::function_ref<void(Value)> emit) {
        Value index = cmp.getLhs() == loop.getInductionVar()
                          ? scEnv.lookup(cmp.getRhs())
                          : scEnv.lookup(cmp.getLhs());
        Value relative = b.create<arith::SubIOp>(loc, toI64(index), c0);
        auto inChunk = b.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::ult, relative, curLanes);
        ifThen(inChunk, [&] {
          sync("all");
          emit(relative);
          sync("all");
        });
      };

      std::function<void(Operation &, Value)> emitPureOp =
          [&](Operation &bop, Value activeMask) {
        if (auto cst = dyn_cast<arith::ConstantOp>(bop)) {
          scEnv[cst.getResult()] = lowerScalarExpr(bop, scEnv);
          return;
        }
        StringRef fnName = bop.getName().getStringRef();
        if (fnName == "arith.extf") {
          Value inV = bop.getOperand(0);
          if (preWidened.contains(inV)) {
            vecEnv[bop.getResult(0)] = preWidened.lookup(inV);
            return;
          }
          Type fromTy = inV.getType();
          Value dst = workSlot(bop, b.getF32Type());
          Value src = vecEnv.lookup(inV);
          if (fromTy.isBF16())
            makeOp("bf16_tile", {dst, src, curLanes, curLanes}, {},
                   {b.getNamedAttr("mode", b.getStringAttr("widen"))},
                   "bf16-tile-convert");
          else
            b.create<VecCastOp>(loc, dst, src, curLanes, VecCastKind::F16ToF32);
          vecEnv[bop.getResult(0)] = dst;
          return;
        }
        if (fnName == "arith.truncf") {
          Type toTy = bop.getResult(0).getType();
          Value dst = workSlot(bop, toTy);
          Value src = vecEnv.lookup(bop.getOperand(0));
          if (toTy.isBF16())
            makeOp("bf16_tile",
                   {dst, src, narrowScratch, curLanes, curLanes}, {},
                   {b.getNamedAttr("mode", b.getStringAttr("narrow"))},
                   "bf16-tile-convert");
          else
            b.create<VecCastOp>(loc, dst, src, curLanes, VecCastKind::F32ToF16);
          vecEnv[bop.getResult(0)] = dst;
          return;
        }
        if (bop.getAttr("dsa.cached_access") == CacheAccessAttr::get(b.getContext(), CacheAccess::ReuseShift))
          return;
        if (bop.getAttr("dsa.cached_access") == CacheAccessAttr::get(b.getContext(), CacheAccess::ReuseExp)) {
          vecEnv[bop.getResult(0)] =
              makeAddr(st.rowCacheF32, {c0}, {cI64(1)}, 1);
          return;
        }
        if (fnName == "math.exp" || fnName == "math.exp2") {
          bool isExp2 = fnName == "math.exp2";
          bool afn = compilerinfra::hasFastMath(&bop, arith::FastMathFlags::afn,
                                                profile.numerical);
          Value dst =
              bop.getAttr("dsa.cached_access") == CacheAccessAttr::get(b.getContext(), CacheAccess::WriteExp)
                  ? makeAddr(st.rowCacheF32, {c0}, {cI64(1)}, 1)
                  : workSlot(bop, b.getF32Type());
          Value src = vecEnv.lookup(bop.getOperand(0));
          SmallVector<NamedAttribute> expAttrs;
          if (afn)
            expAttrs.push_back(b.getNamedAttr(
                "fastmath",
                arith::FastMathFlagsAttr::get(
                    b.getContext(),
                    compilerinfra::effectiveFastMath(
                        &bop, profile.numerical.defaultFastMath))));
          makeOp(afn ? (isExp2 ? "row_exp2_afn" : "row_exp_afn")
                     : (isExp2 ? "row_exp2" : "row_exp"),
                 {dst, expRedScratch, src, curLanes, curLanes}, {}, expAttrs,
                 afn ? (isExp2 ? "approximate-exp2" : "approximate-exp")
                     : (isExp2 ? "exp2-u10" : "exp-u10"));
          vecEnv[bop.getResult(0)] = dst;
          return;
        }
        if (fnName == "math.log") {
          Value src = vecEnv.lookup(bop.getOperand(0));
          if (activeMask) {
            Value safeSrc = workSlot(bop, b.getF32Type(), true);
            makeOp("vec_bitselect",
                   {safeSrc, expRedScratch, activeMask, src, cF32(1.0f),
                    curLanes},
                   {}, {b.getNamedAttr("mode", b.getStringAttr("vs"))},
                   "ieee-vec-bitselect");
            src = safeSrc;
          }
          Value dst = workSlot(bop, b.getF32Type());
          makeOp("row_log", {dst, expRedScratch, src, curLanes, curLanes}, {},
                 {}, "validated-log");
          vecEnv[bop.getResult(0)] = dst;
          return;
        }
        if (auto cmpf = dyn_cast<arith::CmpFOp>(bop)) {
          Value u0 = cmpf.getLhs(), u1 = cmpf.getRhs();
          bool v0 = vecEnv.contains(u0), v1 = vecEnv.contains(u1);
          bool swapped = (!v0 && v1);
          int32_t pc = streamCmpfPredCode(cmpf.getPredicate(), swapped);
          Value lhsVec = vecEnv.lookup(swapped ? u1 : u0);
          bool rhsIsVec = (v0 && v1);
          Value rhsOp = rhsIsVec ? vecEnv.lookup(u1)
                                 : scEnv.lookup(swapped ? u0 : u1);
          Value mDst = workSlot(bop, b.getI32Type());
          makeOp("vec_cmpf_mask",
                 {mDst, expRedScratch, lhsVec, rhsOp, curLanes}, {},
                 {b.getNamedAttr("pred_code", b.getI32IntegerAttr(pc)),
                  b.getNamedAttr("rhs_is_vec", b.getBoolAttr(rhsIsVec))},
                 "ieee-vec-cmpf");
          maskEnv[cmpf.getResult()] = mDst;
          return;
        }
        if (auto sel = dyn_cast<arith::SelectOp>(bop)) {
          if (auto mask = maskEnv.lookup(sel.getCondition())) {
            vecEnv[sel.getResult()] = emitBitSelect(
                bop, mask, sel.getTrueValue(), sel.getFalseValue());
          } else {
            Value dst = workSlot(bop, b.getF32Type());
            b.create<intentdsl::bangc_src::FillOp>(
                loc, dst, curLanes, scEnv.lookup(sel.getFalseValue()));
            atSelectedLane(sel.getCondition().getDefiningOp<arith::CmpIOp>(),
                           [&](Value lane) {
                             storeAt(dst, lane, scEnv.lookup(sel.getTrueValue()));
                           });
            vecEnv[sel.getResult()] = dst;
          }
          return;
        }
        if (auto div = dyn_cast<arith::DivFOp>(bop)) {
          Value dst = workSlot(bop, b.getF32Type());
          auto native = b.create<intentdsl::bangc_src::VecDivRnOp>(
              loc, dst, vecEnv.lookup(div.getLhs()), scEnv.lookup(div.getRhs()),
              expRedScratch, curLanes, curLanes, b.getStringAttr("vs"));
          native->setAttr("ci.implementation",
                          b.getStringAttr("exits/bangc::ieee-div-rn-vs"));
          vecEnv[div.getResult()] = dst;
          return;
        }
        StringRef opKind = fnName == "arith.addf"   ? "add"
                           : fnName == "arith.subf" ? "sub"
                                                    : "mul";
        Value u0 = bop.getOperand(0), u1 = bop.getOperand(1);
        bool v0 = vecEnv.contains(u0), v1 = vecEnv.contains(u1);
        Value dst = workSlot(bop, b.getF32Type());
        if (v0 && v1) {
          b.create<VecBinaryOp>(loc, dst, vecEnv.lookup(u0), vecEnv.lookup(u1), curLanes,
                                     *symbolizeVecBinaryOpcode(opKind));
        } else if (v0) {
          b.create<VecScalarOp>(loc, dst, vecEnv.lookup(u0), scEnv.lookup(u1), curLanes,
                                     *symbolizeVecScalarOpcode(opKind));
        } else if (opKind == "sub") {
          b.create<VecScalarOp>(loc, dst, vecEnv.lookup(u1), cF32(-1.0f), curLanes,
                                     VecScalarOpcode::Mul);
          b.create<VecScalarOp>(loc, dst, dst, scEnv.lookup(u0), curLanes, VecScalarOpcode::Add);
        } else {
          b.create<VecScalarOp>(loc, dst, vecEnv.lookup(u1), scEnv.lookup(u0), curLanes,
                                     *symbolizeVecScalarOpcode(opKind));
        }
        vecEnv[bop.getResult(0)] = dst;
      };

      for (Operation &bop : body.without_terminator()) {
        if (!momentTerms.empty() && !llvm::is_contained(momentTerms, &bop))
          continue;
        if (&bop == redComb || isa<arith::CmpIOp>(bop))
          continue;
        if (auto ld = dyn_cast<memref::LoadOp>(bop)) {
          if (ld->getAttr("dsa.cached_access") ==
              CacheAccessAttr::get(b.getContext(), CacheAccess::ReadRow)) {
            if (ld.getType().isF32()) {
              vecEnv[ld.getResult()] =
                  makeAddr(st.rowCacheF32, {c0}, {cI64(1)}, 1);
            } else {
              if (st.rowCacheRaw)
                vecEnv[ld.getResult()] =
                    makeAddr(st.rowCacheRaw, {c0}, {cI64(1)}, 1);
              preWidened[ld.getResult()] =
                  makeAddr(st.rowCacheF32, {c0}, {cI64(1)}, 1);
            }
            continue;
          }
          if (Value local = localChunk(ld.getMemref(), c0)) {
            vecEnv[ld.getResult()] = local;
            continue;
          }
          Value dst = workSlot(bop, ld.getType());
          memcpy1D(dst,
                   streamChunkGlobalPtr(ld.getMemref(), ld.getIndices(), c0),
                   curLanes, "GDRAM2NRAM");
          sync("io");
          vecEnv[ld.getResult()] = dst;
          continue;
        }
        if (auto stOp = dyn_cast<memref::StoreOp>(bop)) {
          if (placedStores.contains(stOp))
            continue;
          Value src = vecEnv.lookup(stOp.getValue());
          sync("compute");
          if (Value local = localChunk(stOp.getMemref(), c0))
            memcpy1D(local, src, curLanes, "NRAM2NRAM");
          else
            memcpy1D(
                streamChunkGlobalPtr(stOp.getMemref(), stOp.getIndices(), c0),
                src, curLanes, "NRAM2GDRAM");
          sync("io");
          continue;
        }
        if (auto iff = dyn_cast<scf::IfOp>(bop)) {
          if (maskEnv.contains(iff.getCondition())) {
            Value mVal = maskEnv.lookup(iff.getCondition());
            for (Operation &tOp : iff.thenBlock()->without_terminator())
              emitPureOp(tOp, mVal);
            for (Operation &eOp : iff.elseBlock()->without_terminator())
              emitPureOp(eOp, Value{});
            Value tY = iff.thenBlock()->getTerminator()->getOperand(0);
            Value eY = iff.elseBlock()->getTerminator()->getOperand(0);
            vecEnv[iff.getResult(0)] = emitBitSelect(bop, mVal, tY, eY);
            continue;
          }
          auto cmp = iff.getCondition().getDefiningOp<arith::CmpIOp>();
          Value targetIdx = cmp.getLhs() == loop.getInductionVar()
                                ? scEnv.lookup(cmp.getRhs())
                                : scEnv.lookup(cmp.getLhs());
          Value baseV = iff.elseBlock()->getTerminator()->getOperand(0);
          bool canInPlace = !bop.hasAttr("dsa.stream_offsets");
          Value dst =
              canInPlace ? vecEnv.lookup(baseV) : workSlot(bop, b.getF32Type());
          if (!canInPlace) {
            sync("compute");
            memcpy1D(dst, vecEnv.lookup(baseV), curLanes, "NRAM2NRAM");
            sync("io");
          }
          Operation *adjOp = nullptr;
          for (Operation &tOp : iff.thenBlock()->without_terminator()) {
            if (isa<arith::ConstantOp>(tOp))
              scEnv[tOp.getResult(0)] = lowerScalarExpr(tOp, scEnv);
            else
              adjOp = &tOp;
          }
          Value deltaV = adjOp->getOperand(0) == baseV
                             ? scEnv.lookup(adjOp->getOperand(1))
                             : scEnv.lookup(adjOp->getOperand(0));
          Value t64 = toI64(targetIdx);
          Value hi32 = b.create<arith::TruncIOp>(
              loc, b.getI32Type(),
              b.create<arith::ShRUIOp>(loc, t64, cI64(32)));
          Value t32 = b.create<arith::TruncIOp>(loc, b.getI32Type(), t64);
          Value c0_32 = b.create<arith::TruncIOp>(loc, b.getI32Type(), c0);
          Value lanes32 =
              b.create<arith::TruncIOp>(loc, b.getI32Type(), curLanes);
          Value cEnd32 = b.create<arith::AddIOp>(loc, c0_32, lanes32);
          Value inChunk = b.create<arith::AndIOp>(
              loc,
              b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, hi32,
                                      cI32(0)),
              b.create<arith::AndIOp>(
                  loc,
                  b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, t32,
                                          c0_32),
                  b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, t32,
                                          cEnd32)));
          ifThen(inChunk, [&]() {
            Value rel32 = b.create<arith::SubIOp>(loc, t32, c0_32);
            Value rel64 = b.create<arith::ExtUIOp>(loc, b.getI64Type(), rel32);
            sync("all");
            Value cur = loadAt(dst, rel64, b.getF32Type());
            Value upd = isa<arith::SubFOp>(adjOp)
                            ? b.create<arith::SubFOp>(loc, cur, deltaV)
                                  .getResult()
                            : b.create<arith::AddFOp>(loc, cur, deltaV)
                                  .getResult();
            storeAt(dst, rel64, upd);
            sync("all");
          });
          vecEnv[iff.getResult(0)] = dst;
          continue;
        }
        emitPureOp(bop, Value{});
      }
    };

    if (!momentTerms.empty()) {
      using namespace intentdsl::bangc_src;
      Value sample = intentdsl::block::momentSample(body);
      auto moment = b.getTupleType({b.getI32Type(), b.getF32Type(), b.getF32Type()});
      Value zero = b.create<SummaryZeroOp>(loc, moment);
      auto carry = forLoopCarry(lower, upper, cI64(chunk), zero,
          [&](Value start, ValueRange init) {
            Value lanes = b.create<arith::MinSIOp>(
                loc, b.create<arith::SubIOp>(loc, upper, start), cI64(chunk));
            llvm::DenseMap<Value, Value> local;
            emitChunkBody(start, lanes, local);
            auto part = b.create<SummaryReduceOp>(
                loc, moment, local.lookup(sample), expRedScratch, lanes);
            part->setAttr("ci.implementation", b.getStringAttr("exits/bangc::moments-reduce"));
            auto merged = b.create<SummaryMergeOp>(loc, moment, init.front(), part);
            merged->setAttr("ci.implementation", b.getStringAttr("exits/bangc::moments-merge"));
            b.create<scf::YieldOp>(loc, merged.getResult());
          });
      for (auto [i, result] : llvm::enumerate(loop.getResults()))
        st.env[result] = b.create<SummaryFieldOp>(
            loc, result.getType(), carry.getResult(0), b.getI64IntegerAttr(i));
    } else if (isRed) {
      Value initVal = st.env.lookup(loop.getInitArgs()[0]);
      bool isMax = isa<arith::MaxNumFOp>(redComb);
      Value iterV = loop.getRegionIterArgs()[0];
      Value rhs = redComb->getOperand(0) == iterV ? redComb->getOperand(1)
                                                  : redComb->getOperand(0);
      auto cLoop = forLoopCarry(
          lower, upper, cI64(chunk), ValueRange{initVal},
          [&](Value c0, ValueRange cIter) {
            Value curLanes = b.create<arith::MinSIOp>(
                loc, b.create<arith::SubIOp>(loc, upper, c0), cI64(chunk));
            llvm::DenseMap<Value, Value> vecEnv;
            emitChunkBody(c0, curLanes, vecEnv);
            makeOp("row_reduce",
                   {redScalarOut, expRedScratch, vecEnv.lookup(rhs), cI64(1),
                    curLanes, curLanes},
                   {},
                   {b.getNamedAttr("algebra",
                                   b.getStringAttr(isMax ? "max_num" : "sum"))},
                   "row-reduce");
            Value blk = loadAt(redScalarOut, cI64(0));
            Value nxt =
                isMax
                    ? makeOp("scalar_math", {cIter[0], blk}, {b.getF32Type()},
                             {b.getNamedAttr("op", b.getStringAttr("max_num"))})
                          ->getResult(0)
                    : b.create<arith::AddFOp>(loc, cIter[0], blk).getResult();
            b.create<scf::YieldOp>(loc, ValueRange{nxt});
          });
      st.env[loop.getResult(0)] = cLoop.getResult(0);
    } else {
      forLoop(cI64(0), cI64(N), cI64(chunk), [&](Value c0) {
        Value curLanes = b.create<arith::MinSIOp>(
            loc, b.create<arith::SubIOp>(loc, cI64(N), c0), cI64(chunk));
        llvm::DenseMap<Value, Value> vecEnv;
        emitChunkBody(c0, curLanes, vecEnv);
      });
    }
    if (loop->getAttr("dsa.cached_access") == CacheAccessAttr::get(b.getContext(), CacheAccess::PublishExp))
      sync("compute");
    return true;
  }

  void emitGeneralStreamTransfers(scf::ForOp loop, bool publish,
                                  GeneralState &st) {
    for (auto &access : *loop.getBody()) {
      auto d = access.getAttrOfType<StreamAccessAttr>("dsa.stream");
      if (!d)
        continue;
      auto l = dyn_cast<memref::LoadOp>(access);
      auto w = dyn_cast<memref::StoreOp>(access);
      bool sliced = access.getName().stripDialect() == "slice_read";
      Value view =
          l ? l.getMemref() : w ? w.getMemref() : access.getOperand(0);
      SmallVector<Value> coords;
      if (sliced) {
        llvm::append_range(coords, access.getOperands().drop_front());
        coords.insert(coords.begin() +
                          access.getAttrOfType<IntegerAttr>("axis").getInt(),
                      Value{});
      } else {
        llvm::append_range(coords, l ? l.getIndices() : w.getIndices());
      }
      Type elemTy = cast<MemRefType>(view.getType()).getElementType();
      if (!publish) {
        Value local = nramPtr(st.streambuf, cI64(d.getOffset()), elemTy);
        st.streams[&access] = local;
      }
      if (bool(w) != publish)
        continue;
      Value local = st.streams.lookup(&access);
      auto accTag = access.getAttrOfType<MemberModeAttr>("dsa.vector_mode");
      if (w && accTag && accTag.getValue() == MemberMode::DeferredReduction) {
        int64_t k = memberExtent(w.getValue().getDefiningOp()->getOperand(0));
        Value transDst = makeAddr(st.deferred, {cI64(d.getSteps() * k)}, {cI64(1)}, 1);
        sync("compute");
        makeOp("tile_transpose", {transDst, st.deferred, cI64(d.getSteps()), cI64(k)},
               {}, {}, "nram-transpose");
        makeOp("sumpool", {local, transDst, cI64(d.getSteps()), cI64(k)}, {}, {},
               "nram-sumpool");
        sync("compute");
      }
      SmallVector<Value> addrC, addrS;
      for (auto [ax, cv] : llvm::enumerate(coords)) {
        if (cv && int64_t(ax) != d.getAxis()) {
          addrC.push_back(st.env.lookup(cv));
          addrS.push_back(cI64(dimAttr(view, "block.strides", ax)));
        }
      }
      Value gPtr = makeAddr(view, addrC, addrS, 0);
      int64_t width = d.getWidth();
      int64_t stepStride = dimAttr(view, "block.strides", d.getAxis());
      if (auto binding =
              access.getAttrOfType<DictionaryAttr>("dsa.access_binding");
          binding && binding.contains("linear_stream")) {
        memcpy1D(publish ? gPtr : local, publish ? local : gPtr,
                 cI64(d.getSteps() * width), publish ? "NRAM2GDRAM" : "GDRAM2NRAM");
      } else {
        memcpy2D(publish ? gPtr : local, publish ? local : gPtr, cI64(width),
                 cI64(publish ? stepStride : width),
                 cI64(publish ? width : stepStride), cI64(d.getSteps() - 1),
                 publish ? "NRAM2GDRAM" : "GDRAM2NRAM");
      }
      if (!publish)
        sync("io");
    }
  }

  std::pair<Value, Value> generalScalarPtr(Operation &op, Value view,
                                           ValueRange at, GeneralState &st) {
    if (Value cache = st.privateRows.lookup(view))
      return {cache, st.env.lookup(at.back())};
    if (auto d = op.getAttrOfType<StreamAccessAttr>("dsa.stream"))
      return {st.streams.lookup(&op), st.env.lookup(at[d.getAxis()])};
    SmallVector<Value> coords, strides;
    for (auto [a, idxV] : llvm::enumerate(at)) {
      if (!st.slabLocal || a != 0) {
        coords.push_back(st.env.lookup(idxV));
        strides.push_back(cI64(dimAttr(view, "block.strides", a)));
      }
    }
    Value base = st.slabLocal ? st.slabLocal : st.env.lookup(view);
    int64_t sp = 0;
    if (auto mt = dyn_cast<MemRefType>(base.getType()))
      if (auto ms = dyn_cast_or_null<IntegerAttr>(mt.getMemorySpace()))
        sp = ms.getInt();
    return {makeAddr(base, coords, strides, sp), cI64(0)};
  }

  LogicalResult emitGeneralBlock(Block &blk, GeneralState &st,
                                 Operation *stop = nullptr) {
    for (auto &op : blk) {
      if (&op == stop)
        break;
      if (&op == st.windowFold) {
        st.env[op.getResult(0)] = loadAt(st.foldedColumn, st.windowLane);
        continue;
      }
      if (st.tickets && (&op == st.tickets->read || &op == st.tickets->fetch)) {
        Value lane = b.create<arith::AddIOp>(
            loc, st.ticketBase, st.env.lookup(st.tickets->member));
        st.env[op.getResult(0)] = loadAt(
            &op == st.tickets->read ? st.ticketKeys : st.ticketValues, lane);
        continue;
      }
      StringRef n = op.getName().getStringRef();
      StringRef kind = op.getName().stripDialect();
      if (kind == "end" || n == "scf.yield")
        continue;
      auto arg = [&](unsigned i) { return st.env.lookup(op.getOperand(i)); };
      if(auto w=dyn_cast<scf::WhileOp>(op)){
        SmallVector<Value> init;for(unsigned i=0;i<op.getNumOperands();++i)init.push_back(arg(i));
        SmallVector<Type> types(ValueRange(init).getTypes());SmallVector<Location> locs(types.size(),loc);
        auto loop=b.create<scf::WhileOp>(loc,types,init);
        {OpBuilder::InsertionGuard g(b);
          auto *test=b.createBlock(&loop.getBefore(),{},types,locs);
          b.create<scf::ConditionOp>(loc,test->getArgument(0),test->getArguments());
          auto *body=b.createBlock(&loop.getAfter(),{},types,locs);auto &source=w.getAfter().front();
          GeneralState next=st;
          for(auto [x,y]:llvm::zip_equal(source.getArguments(),body->getArguments()))next.env[x]=y;
          if(failed(emitGeneralBlock(source,next)))return failure();
          SmallVector<Value> ys;for(Value v:source.back().getOperands())ys.push_back(next.env.at(v));
          b.create<scf::YieldOp>(loc,ys);
        }
        for(auto [x,y]:llvm::zip_equal(w.getResults(),loop.getResults()))st.env[x]=y;
        continue;
      }
      if (auto atomic = dyn_cast<intentdsl::iblock::OrderedOwnerAtomic>(op)) {
        auto order = atomic.getOrdering();
        if (order == "seq_cst")
          return op.emitError("MLU370 has no cross-address sequential-consistency primitive");
        auto update = intentdsl::dsa::symbolizeAtomicUpdateKind(atomic.getKind());
        if (!update)
          return atomic.emitOpError("unsupported atomic update");
        auto view = atomic.getBase();
        auto rank = cast<MemRefType>(view.getType()).getRank();
        SmallVector<Value> coords, strides, data;
        for (int i = 0; i < rank; ++i) {
          coords.push_back(arg(i + 1));
          strides.push_back(cI64(dimAttr(view, "block.strides", i)));
        }
        for (unsigned i = rank + 1; i < op.getNumOperands(); ++i)
          data.push_back(arg(i));
        Value address = makeAddr(arg(0), coords, strides, 0);
        // CNCC uses a core fence before publishing GDRAM data in its shared
        // printf FIFO (bang_device_functions.h, __printf_core_fence).
        if (order == "release" || order == "acq_rel")
          sync("all");
        auto rmw = b.create<intentdsl::dsa::AtomicUpdateOp>(
            loc, b.getI32Type(), address, data, *update);
        if (order == "acquire" || order == "acq_rel")
          sync("all");
        st.env[atomic.getOld()] = rmw.getOld();
        continue;
      }
      auto implAttr = op.getAttrOfType<MemberModeAttr>("dsa.vector_mode");
      std::optional<MemberMode> impl = implAttr ? std::optional(implAttr.getValue()) : std::nullopt;

      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        intentdsl::block::OrderedSelectionInfo sel;
        if (st.selectScratch &&
            loop->getBlock() == &space.getRegion(0).front() &&
            intentdsl::block::matchOrderedSelectionChain(loop, &sel)) {
          auto ld = sel.candidateVal.getDefiningOp<memref::LoadOp>();
          if (ld && ld.getIndices().back() == loop.getInductionVar() &&
              st.privateRows.count(ld.getMemref())) {
            makeOp("ordered_select",
                   {st.selectVals, st.selectIdx,
                    st.privateRows.lookup(ld.getMemref()), st.selectScratch,
                    arg(1), cI64(sel.k), cI64(st.selectWidth)},
                   {}, {}, "ordered-selection");
            for (unsigned i = 0; i < sel.k; ++i) {
              st.env[loop.getResult(i)] = loadAt(st.selectVals, cI64(i));
              st.env[loop.getResult(i + sel.k)] = loadAt(st.selectIdx, cI64(i));
            }
            continue;
          }
        }
        intentdsl::block::ExclusiveScanLoopInfo scan;
        if (st.scanScratch && loop->getBlock() == &space.getRegion(0).front() &&
            intentdsl::block::matchExclusiveScanLoop(loop, fn, nullptr,
                                                     &scan) &&
            loop.getResult(0).getType().isInteger(32)) {
          auto n = scan.extent;
          Value src = st.privateRows.lookup(scan.srcLoad.getMemref());
          makeOp("scan_sum",
                 {st.scanOut, src, st.scanScratch, cI64(n), cI64(n)}, {}, {},
                 "inclusive-scan");
          auto seed = st.env.lookup(loop.getInitArgs()[0]);
          b.create<VecScalarOp>(loc, st.scanOut, st.scanOut, seed, cI64(n), VecScalarOpcode::Add);
          for (auto [store, inclusive] : scan.stores) {
            Value dst = st.privateRows.lookup(store.getMemref());
            if (inclusive)
              memcpy1D(dst, st.scanOut, cI64(n), "NRAM2NRAM");
            else {
              storeAt(dst, cI64(0), seed);
              memcpy1D(makeAddr(dst, {cI64(1)}, {cI64(1)}, 1), st.scanOut,
                       cI64(n - 1), "NRAM2NRAM");
            }
          }
          st.env[loop.getResult(0)] = loadAt(st.scanOut, cI64(n - 1));
          continue;
        }
        if (st.privateRows.empty() && tryEmitVectorStreamLoop(loop, st))
          continue;
        emitGeneralStreamTransfers(loop, false, st);
        unsigned pos = 0;
        auto offsets = op.getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets");
        SmallVector<Value> scalarInits;
        SmallVector<unsigned> scalarResIdx;
        SmallVector<std::pair<Value, Value>> tensorSlots; // {dst, tmp}
        SmallVector<int64_t> tensorLanes;

        for (auto [idx, tup] : llvm::enumerate(
                 llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs(),
                           loop.getResults()))) {
          auto [initV, iterA, resV] = tup;
          if (isa<RankedTensorType>(resV.getType())) {
            Type et = cast<RankedTensorType>(resV.getType()).getElementType();
            int64_t lanes = memberExtent(resV);
            Value dst = nramPtr(st.storage, cI64(offsets[pos++]), et);
            Value tmp = nramPtr(st.storage, cI64(offsets[pos++]), et);
            auto seeds = op.getAttrOfType<DenseI64ArrayAttr>("dsa.carry_seed_lanes");
            int64_t seedLanes = seeds && seeds[idx] ? seeds[idx] : lanes;
            memcpy1D(dst, st.env.lookup(initV), cI64(seedLanes), "NRAM2NRAM");
            st.env[resV] = dst;
            st.env[iterA] = dst;
            tensorSlots.push_back({dst, tmp});
            tensorLanes.push_back(lanes);
          } else {
            Value initVal = st.env.lookup(initV);
            if (resV.getType().isIndex())
              initVal = toI64(initVal);
            scalarInits.push_back(initVal);
            scalarResIdx.push_back(idx);
          }
        }

        LogicalResult bodySt = success();
        bool filtered = op.hasAttr("dsa.key_iteration");
        auto termLoop = forLoopCarry(
            arg(0), filtered ? st.matches : arg(1), arg(2), scalarInits,
            [&](Value iv, ValueRange scIter) {
              st.env[loop.getInductionVar()] =
                  filtered ? toI64(loadAt(st.matchingIndices, iv)) : iv;
              for (auto [si, iterVal] : llvm::zip(scalarResIdx, scIter))
                st.env[loop.getRegionIterArgs()[si]] = iterVal;
              if (failed(emitGeneralBlock(*loop.getBody(), st))) {
                bodySt = failure();
                return;
              }
              auto yieldOps = loop.getBody()->getTerminator()->getOperands();
              if (impl == MemberMode::SingleCarry) {
                Value yv = yieldOps[0];
                memcpy1D(st.env.lookup(loop.getResult(0)), st.env.lookup(yv),
                         cI64(memberExtent(yv)), "NRAM2NRAM");
              } else {
                unsigned tIdx = 0;
                for (Value yv : yieldOps) {
                  if (isa<RankedTensorType>(yv.getType())) {
                    memcpy1D(tensorSlots[tIdx].second, st.env.lookup(yv),
                             cI64(tensorLanes[tIdx]), "NRAM2NRAM");
                    ++tIdx;
                  }
                }
                for (unsigned k = 0; k < tensorSlots.size(); ++k)
                  memcpy1D(tensorSlots[k].first, tensorSlots[k].second,
                           cI64(tensorLanes[k]), "NRAM2NRAM");
              }
              SmallVector<Value> scYields;
              for (unsigned si : scalarResIdx) {
                Value yv = st.env.lookup(yieldOps[si]);
                if (loop.getResult(si).getType().isIndex())
                  yv = toI64(yv);
                scYields.push_back(yv);
              }
              b.create<scf::YieldOp>(loc, scYields);
            });
        if (failed(bodySt))
          return failure();
        for (auto [si, resVal] : llvm::zip(scalarResIdx, termLoop.getResults()))
          st.env[loop.getResult(si)] = resVal;
        emitGeneralStreamTransfers(loop, true, st);
        continue;
      }

      if (auto iff = dyn_cast<scf::IfOp>(op)) {
        SmallVector<Type> scTypes;
        SmallVector<unsigned> scIdx;
        for (auto [idx, r] : llvm::enumerate(op.getResults())) {
          if (isa<RankedTensorType>(r.getType()))
            return op.emitError("unexpected tensor scf.if in ordered block");
          scTypes.push_back(r.getType().isIndex() ? Type(b.getI64Type())
                                                  : r.getType());
          scIdx.push_back(idx);
        }
        LogicalResult brSt = success();
        if (iff.getElseRegion().empty()) {
          ifThen(arg(0), [&]() {
            if (failed(emitGeneralBlock(*iff.thenBlock(), st)))
              brSt = failure();
          });
        } else {
          auto termIf = ifThenElse(
              arg(0), scTypes,
              [&]() {
                if (failed(emitGeneralBlock(*iff.thenBlock(), st))) {
                  brSt = failure();
                  return;
                }
                SmallVector<Value> ys;
                for (unsigned si : scIdx) {
                  Value yv =
                      st.env.lookup(iff.thenBlock()->getTerminator()->getOperand(si));
                  if (op.getResult(si).getType().isIndex())
                    yv = toI64(yv);
                  ys.push_back(yv);
                }
                b.create<scf::YieldOp>(loc, ys);
              },
              [&]() {
                if (failed(emitGeneralBlock(*iff.elseBlock(), st))) {
                  brSt = failure();
                  return;
                }
                SmallVector<Value> ys;
                for (unsigned si : scIdx) {
                  Value yv =
                      st.env.lookup(iff.elseBlock()->getTerminator()->getOperand(si));
                  if (op.getResult(si).getType().isIndex())
                    yv = toI64(yv);
                  ys.push_back(yv);
                }
                b.create<scf::YieldOp>(loc, ys);
              },
              false);
          for (auto [si, rv] : llvm::zip(scIdx, termIf.getResults()))
            st.env[op.getResult(si)] = rv;
        }
        if (failed(brSt))
          return failure();
        continue;
      }

      if (auto store = dyn_cast<memref::StoreOp>(op)) {
        if (impl != MemberMode::DeferredReduction) {
          auto [ptr, idx] = generalScalarPtr(op, store.getMemref(),
                                             store.getIndices(), st);
          storeAt(ptr, idx, arg(0));
        }
        continue;
      }

      if (kind == "slice_write" ||
          (op.getNumResults() &&
           isa<RankedTensorType>(op.getResult(0).getType()))) {
        bool write = kind == "slice_write";
        Value v = write ? op.getOperand(0) : op.getResult(0);
        int64_t lanes = memberExtent(v);
        auto padded = op.getAttrOfType<IntegerAttr>("dsa.padded_lanes");
        if (padded && kind != "slice_read")
          lanes = padded.getInt();
        Type elemTy = cast<ShapedType>(v.getType()).getElementType();
        if (impl == MemberMode::BroadcastMultiplier) {
          st.env[v] = arg(0);
          continue;
        }
        if (impl == MemberMode::StreamView) {
          Value iv =
              st.env.lookup(cast<scf::ForOp>(op.getParentOp()).getInductionVar());
          st.env[v] = makeAddr(st.streams.lookup(&op), {iv}, {cI64(lanes)}, 1);
          continue;
        }
        Value local;
        if (write) {
          local = arg(0);
        } else if (impl == MemberMode::DeferredReduction) {
          Value iv =
              st.env.lookup(cast<scf::ForOp>(op.getParentOp()).getInductionVar());
          local = makeAddr(st.deferred, {iv}, {cI64(lanes)}, 1);
        } else {
          int64_t off =
              op.getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets")[0];
          local = nramPtr(st.storage, cI64(off), elemTy);
        }
        if (!write)
          st.env[v] = local;

        if (kind == "slice_read" || write) {
          if (padded && !write) {
            // Initialize only the suffix in the private slot. The DMA below
            // reads exactly the logical row, even at the end of a view.
            forLoop(cI64(lanes), cI64(padded.getInt()), cI64(1), [&](Value j) {
              storeAt(local, j,
                      b.create<arith::ConstantOp>(loc, b.getZeroAttr(elemTy)));
            });
          }
          Value base = op.getOperand(write ? 1 : 0);
          int64_t axis = op.getAttrOfType<IntegerAttr>("axis").getInt();
          if (op.getAttr("dsa.cached_access") ==
              CacheAccessAttr::get(b.getContext(), CacheAccess::ReadRow)) {
            st.env[v] = st.rowCacheF32;
            continue;
          }
          SmallVector<Value> addrC, addrS;
          for (auto [i, c] :
               llvm::enumerate(op.getOperands().drop_front(write ? 2 : 1))) {
            int64_t realAx = i + (int64_t(i) >= axis);
            addrC.push_back(st.env.lookup(c));
            addrS.push_back(cI64(dimAttr(base, "block.strides", realAx)));
          }
          Value gPtr = makeAddr(st.env.lookup(base), addrC, addrS, 0);
          int64_t step = dimAttr(base, "block.strides", axis);
          if (op.hasAttr("dsa.stream")) {
            Value iv = st.env.lookup(
                cast<scf::ForOp>(op.getParentOp()).getInductionVar());
            memcpy1D(local, makeAddr(st.streams.lookup(&op), {iv}, {cI64(lanes)}, 1),
                     cI64(lanes), "NRAM2NRAM");
          } else if (auto binding =
                         op.getAttrOfType<DictionaryAttr>("dsa.access_binding");
                     binding && binding.contains("linear_slice")) {
            if (write)
              sync("compute");
            memcpy1D(write ? gPtr : local, write ? local : gPtr, cI64(lanes),
                     write ? "NRAM2GDRAM" : "GDRAM2NRAM");
            if (!write)
              sync("io");
          } else {
            if (write)
              sync("compute");
            forLoop(cI64(0), cI64(lanes), cI64(1), [&](Value j) {
              Value elemG = makeAddr(gPtr, {j}, {cI64(step)}, 0);
              if (write)
                storeAt(elemG, cI64(0), loadAt(local, j));
              else
                storeAt(local, j, loadAt(elemG, cI64(0)));
            });
          }
        } else if (kind == "lane_splat") {
          fillVec(local, cI64(lanes), arg(0));
        } else if (impl == MemberMode::WidenBits) {
          makeOp("bf16_tile", {local, arg(0), cI64(lanes), cI64(lanes)}, {},
                 {b.getNamedAttr("mode", b.getStringAttr("widen"))},
                 "bf16-tile-convert");
        } else if (impl == MemberMode::WidenHalf || impl == MemberMode::NarrowHalf) {
          b.create<VecCastOp>(loc, local, arg(0), cI64(lanes),
                                   impl == MemberMode::WidenHalf ? VecCastKind::F16ToF32 : VecCastKind::F32ToF16);
        } else if (isa<intentdsl::iblock::PhiloxUniform>(op)) {
          sync("all");
          emitLocalApply(b, op, local, cI64(lanes), true, {arg(0), arg(1)});
        } else if (isa<arith::AddIOp, arith::SIToFPOp>(op)) {
          SmallVector<Value> inputs;
          for (Value operand : op.getOperands())
            inputs.push_back(st.env.lookup(operand));
          emitLocalApply(b, op, local, cI64(lanes), true, inputs);
        } else if (n == "arith.extf" || n == "arith.truncf") {
          Type from = cast<ShapedType>(op.getOperand(0).getType()).getElementType();
          if (from.isBF16() && elemTy.isF32() && lanes % 32 == 0) {
            makeOp("bf16_tile", {local, arg(0), cI64(lanes), cI64(lanes)}, {},
                   {b.getNamedAttr("mode", b.getStringAttr("widen"))},
                   "bf16-tile-convert");
          } else if (from.isF32() && elemTy.isBF16() && lanes % 32 == 0) {
            makeOp("bf16_tile", {local, arg(0), cI64(lanes), cI64(lanes)}, {},
                   {b.getNamedAttr("mode", b.getStringAttr("narrow"))},
                   "bf16-tile-convert");
          } else {
            sync("compute");
            forLoop(cI64(0), cI64(lanes), cI64(1), [&](Value j) {
              Value vIn = loadAt(arg(0), j);
              Value vOut;
              if (from.isBF16() && elemTy.isF32())
                vOut = makeOp("bf16_scalar", {vIn}, {b.getF32Type()},
                              {b.getNamedAttr("mode", b.getStringAttr("widen"))},
                              "bf16-scalar-convert")
                           ->getResult(0);
              else if (from.isF32() && elemTy.isBF16())
                vOut = makeOp("bf16_scalar", {vIn}, {b.getBF16Type()},
                              {b.getNamedAttr("mode", b.getStringAttr("narrow"))},
                              "bf16-scalar-convert")
                           ->getResult(0);
              else if (n == "arith.extf")
                vOut = b.create<arith::ExtFOp>(loc, elemTy, vIn);
              else
                vOut = b.create<arith::TruncFOp>(loc, elemTy, vIn);
              storeAt(local, j, vOut);
            });
          }
        } else {
          StringRef vOp = n == "arith.addf"   ? "add"
                          : n == "arith.subf" ? "sub"
                          : n == "arith.mulf" ? "mul"
                          : n == "arith.divf" ? "div"
                                              : "";
          if (vOp.empty())
            return op.emitError("unsupported lane instruction ") << n;
          auto isSplat = [&](unsigned idx) {
            auto *def = op.getOperand(idx).getDefiningOp();
            auto tag = def ? def->getAttrOfType<MemberModeAttr>("dsa.vector_mode")
                           : MemberModeAttr();
            return tag && tag.getValue() == MemberMode::BroadcastMultiplier;
          };
          if (vOp == "mul" && isSplat(0) && isSplat(1)) {
            fillVec(local, cI64(lanes),
                    b.create<arith::MulFOp>(loc, arg(0), arg(1)));
          } else if (vOp == "mul" && (isSplat(0) || isSplat(1)) &&
                     elemTy.isF32() && lanes % 32 == 0) {
            b.create<VecScalarOp>(loc, local, arg(isSplat(0) ? 1 : 0), arg(isSplat(0) ? 0 : 1),
                                       cI64(lanes), VecScalarOpcode::Mul);
          } else if (elemTy.isF32() && lanes % 32 == 0 && vOp != "div") {
            b.create<VecBinaryOp>(loc, local, arg(0), arg(1), cI64(lanes),
                                       *symbolizeVecBinaryOpcode(vOp));
          } else {
            sync("compute");
            forLoop(cI64(0), cI64(lanes), cI64(1), [&](Value j) {
              Value l = loadAt(arg(0), j), r = loadAt(arg(1), j);
              Value res = vOp == "add"
                              ? b.create<arith::AddFOp>(loc, l, r).getResult()
                          : vOp == "sub"
                              ? b.create<arith::SubFOp>(loc, l, r).getResult()
                          : vOp == "mul"
                              ? b.create<arith::MulFOp>(loc, l, r).getResult()
                              : b.create<arith::DivFOp>(loc, l, r).getResult();
              storeAt(local, j, res);
            });
          }
        }
        continue;
      }

      if (kind == "lane_sum") {
        if (impl == MemberMode::DeferredReduction)
          continue;
        int64_t lanes = memberExtent(op.getOperand(0));
        if (auto padded = op.getAttrOfType<IntegerAttr>("dsa.padded_lanes"))
          lanes = padded.getInt();
        if (impl == MemberMode::ReduceProduct) {
          st.env[op.getResult(0)] =
              makeOp("reduce32_sum", {arg(0)}, {b.getF32Type()}, {},
                     "reduce32-sum")
                  ->getResult(0);
        } else {
          sync("compute");
          makeOp("row_reduce",
                 {st.scalarOut, st.poolScratch, arg(0), cI64(1), cI64(lanes),
                  cI64(lanes)},
                 {}, {b.getNamedAttr("algebra", b.getStringAttr("sum"))},
                 "row-reduce");
          st.env[op.getResult(0)] = loadAt(st.scalarOut, cI64(0));
        }
        continue;
      }

      if (auto extract = dyn_cast<tensor::ExtractOp>(op)) {
        auto local = st.env.lookup(extract.getTensor());
        if (!local || extract.getIndices().size() != 1)
          return extract.emitOpError("requires a placed rank-one fragment");
        sync("compute");
        st.env[extract.getResult()] =
            loadAt(local, toI64(st.env.lookup(extract.getIndices().front())));
        continue;
      }
      if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        auto [ptr, idx] =
            generalScalarPtr(op, ld.getMemref(), ld.getIndices(), st);
        st.env[op.getResult(0)] = loadAt(ptr, idx, op.getResult(0).getType());
        continue;
      }

      Value sv = lowerScalarExpr(op, st.env);
      if (!sv)
        return op.emitError("unhandled ordered BANG instruction ") << n;
      st.env[op.getResult(0)] = sv;
    }
    return success();
  }

  void emitPointwise(const intentdsl::dsa::PrivateRows &plan, GeneralState &st,
                     llvm::DenseMap<Value, Value> &buffers, Value scratch) {
    Value lanes = cI64(plan.lanes);
    for (Operation *op = plan.pointwise;
         op && !op->hasTrait<OpTrait::IsTerminator>(); op = op->getNextNode()) {
      if (auto store = dyn_cast<memref::StoreOp>(op)) {
        sync("compute");
        memcpy1D(st.privateRows.lookup(store.getMemref()),
                 buffers.lookup(store.getValue()), lanes, "NRAM2NRAM");
        continue;
      }
      auto out = buffers.lookup(op->getResult(0));
      auto input = [&](unsigned i) {
        return buffers.lookup(op->getOperand(i));
      };
      auto k = op->getName().getStringRef();
      if (k == "math.exp" || k == "math.exp2") {
        bool isExp2 = k == "math.exp2";
        bool afn = compilerinfra::hasFastMath(op, arith::FastMathFlags::afn,
                                              profile.numerical);
        SmallVector<NamedAttribute> expAttrs;
        if (afn)
          expAttrs.push_back(b.getNamedAttr(
              "fastmath",
              arith::FastMathFlagsAttr::get(
                  b.getContext(),
                  compilerinfra::effectiveFastMath(
                      op, profile.numerical.defaultFastMath))));
        makeOp(afn ? (isExp2 ? "row_exp2_afn" : "row_exp_afn")
                   : (isExp2 ? "row_exp2" : "row_exp"),
               {out, scratch, input(0), lanes, lanes}, {}, expAttrs,
               afn ? (isExp2 ? "approximate-exp2" : "approximate-exp")
                   : (isExp2 ? "exp2-u10" : "exp-u10"));
      } else if (k == "arith.divf") {
        if (!compilerinfra::hasFastMath(op, arith::FastMathFlags::arcp,
                                        profile.numerical)) {
          makeOp("vec_div_rn", {out, input(0), input(1), scratch, lanes, lanes},
                 {}, {b.getNamedAttr("mode", b.getStringAttr("vv"))},
                 "ieee-div-rn-vv");
          continue;
        }
        SmallVector<NamedAttribute> attrs{
            b.getNamedAttr("fastmath",
                           arith::FastMathFlagsAttr::get(
                               b.getContext(),
                               compilerinfra::effectiveFastMath(
                                   op, profile.numerical.defaultFastMath))),
            b.getNamedAttr(
                "denormal-fp-math",
                b.getStringAttr(intentdsl::kir::getDenormalFpMath(op)))};
        if (compilerinfra::allowsSubnormalFlush(op, profile.numerical))
          makeOp("vec_div_approx", {out, input(0), input(1), scratch, lanes},
                 {}, attrs, "reciprocal-product");
        else
          makeOp("vec_guarded_div",
                 {out, input(0), input(1), scratch, lanes, lanes}, {}, attrs,
                 "guarded-reciprocal-product");
      } else if (k == "arith.truncf")
        makeOp("vec_half_rn", {out, input(0), lanes}, {}, {}, "ieee-half-rn");
      else if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        fillVec(out, lanes,
                b.create<arith::ConstantOp>(loc, constant.getValue()));
      } else {
        sync("compute");
        forLoop(cI64(0), lanes, cI64(1), [&](Value lane) {
          llvm::DenseMap<Value, Value> env;
          for (auto [i, v] : llvm::enumerate(op->getOperands()))
            env[v] = loadAt(input(i), lane);
          storeAt(out, lane, lowerScalarExpr(*op, env));
        });
      }
    }
    sync("compute");
  }

  LogicalResult
  lowerGeneral(int64_t tile,
               const std::optional<intentdsl::dsa::PrivateRows> &privatePlan,
               const std::optional<intentdsl::dsa::OwnerTicketBatch> &tickets) {
    auto &bb = space.getRegion(0).front();
    int64_t owners = space.getAttrOfType<IntegerAttr>("block.owners").getInt();
    GeneralState st;
    if (tickets) {
      st.tickets = &*tickets;
      st.ticketKeys = buffer("ticket_keys");
      st.ticketValues = buffer("ticket_values");
    }
    if (auto group = space.getAttrOfType<DenseI64ArrayAttr>("dsa.key_group")) {
      auto &module = fn->getParentOp()->getRegion(0).front();
      auto filters = intentdsl::dsa::keyFilters(module);
      if (filters.size() != 1) return space.emitError("expected one key compaction region");
      Operation *plan = filters.front();
      Block &filter = plan->getRegion(0).front();
      if (filter.getNumArguments() != 6 || filter.back().getNumOperands() != 1)
        return plan->emitError("invalid key compaction signature");
      Value keys = buffer("keys");
      st.matchingIndices = buffer("matching_indices");
      for (Value arg : fn.getArguments())
        st.env[arg] = arg;
      memcpy1D(keys, fn.getArgument(group[0]), cI64(group[1]), "GDRAM2NRAM");
      sync("io");
      LogicalResult emitted = success();
      forLoop(symTaskId, symGrid, symTaskDim, [&](Value bucket) {
        IRMapping map;
        SmallVector<Value> inputs{keys, st.matchingIndices, bucket, cI64(group[1]), cI64(0), cI64(1)};
        map.map(filter.getArguments(), inputs);
        for (auto &op : filter.without_terminator()) {
          auto *copy = b.clone(op, map);
          copy->walk([&](Operation *access) {
            OpBuilder::InsertionGuard guard(b);
            b.setInsertionPoint(access);
            if (auto read = dyn_cast<memref::LoadOp>(access)) {
              read.replaceAllUsesWith(loadAt(read.getMemref(), toI64(read.getIndices()[0])));
              read.erase();
            } else if (auto write = dyn_cast<memref::StoreOp>(access)) {
              storeAt(write.getMemref(), toI64(write.getIndices()[0]), write.getValue());
              write.erase();
            }
          });
        }
        st.matches = map.lookup(filter.back().getOperand(0));
        st.env[bb.getArgument(0)] = bucket;
        forLoop(cI64(0), cI64(group[2]), cI64(1), [&](Value col) {
          st.env[bb.getArgument(1)] = col;
          if (failed(emitGeneralBlock(bb, st)))
            emitted = failure();
        });
      });
      plan->erase();
      return emitted;
    }
    llvm::DenseMap<Value, Value> rowValues;
    Value rowScratch, paddedSamples, products;
    if (privatePlan && privatePlan->windowFold) {
      auto window = *privatePlan->windowFold;
      st.windowFold = window.loop;
      st.foldedColumn = buffer("folded");
      paddedSamples = buffer("samples");
      products = buffer("products");
    }
    if (privatePlan && privatePlan->pointwise) {
      for (auto [i, v] : llvm::enumerate(privatePlan->inputs))
        rowValues[v] = buffer("input_" + std::to_string(i));
      for (auto [i, v] : llvm::enumerate(privatePlan->temporaries))
        rowValues[v] = buffer("temporary_" + std::to_string(i));
      rowScratch = buffer("row_scratch");
    }
    if (privatePlan) {
      for (Value v : privatePlan->views)
        st.privateRows[v] = buffer(
            "row_" + std::to_string(cast<BlockArgument>(v).getArgNumber()));
      if (privatePlan->scanWidth) {
        st.scanOut = buffer("scan");
        st.scanScratch = buffer("scan");
      }
      if (privatePlan->k) {
        st.selectVals = buffer("selected_values");
        st.selectIdx = buffer("selected_indices");
        st.selectWidth = privatePlan->selectionWidth;
        st.selectScratch = buffer("select_scratch");
      }
    }
    if (space.hasAttr("dsa.reduce_scratch")) {
      st.poolScratch = buffer("pool_scratch");
      st.scalarOut = buffer("pool_scratch");
    }
    st.storage = buffer("members");
    st.streambuf = buffer("streams");
    st.deferred = buffer("deferred");
    st.slabLocal = buffer("slab");
    if (auto cache = space.getAttrOfType<DenseI64ArrayAttr>("dsa.cached_row")) {
      st.rowCacheView = fn.getArgument(cache[0]);
      st.rowCacheLen = cache[1];
      for (auto i : cache.asArrayRef().drop_front(3))
        st.rowCacheOuter.push_back(bb.getArgument(i));
      if (cache[2])
        st.rowCacheRaw = buffer("cached_raw");
      st.rowCacheF32 = buffer("cached_f32");
    }
    st.vecPool = buffer("vector_pool");
    auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
    LogicalResult status = success();
    auto setOwnerCoords = [&](Value owner) {
      st.env.clear();
      st.streams.clear();
      for (Value arg : fn.getArguments())
        st.env[arg] = arg;
      int64_t pitch = 1;
      for (int i = axes.size() - 1; i >= 0; --i) {
        int64_t ext = std::max<int64_t>(
            1, dimAttr(space.getOperand(i), "block.shape", axes[i]));
        Value divVal =
            pitch == 1 ? owner
            : llvm::isPowerOf2_64(uint64_t(pitch))
                ? b.create<arith::ShRUIOp>(
                       loc, owner, cI64(llvm::Log2_64(uint64_t(pitch))))
                      .getResult()
                : b.create<arith::DivSIOp>(loc, owner, cI64(pitch))
                      .getResult();
        Value coord =
            ext == 1 ? cI64(0)
            : llvm::isPowerOf2_64(uint64_t(ext))
                ? b.create<arith::AndIOp>(loc, divVal, cI64(ext - 1))
                      .getResult()
                : b.create<arith::RemSIOp>(loc, divVal, cI64(ext))
                      .getResult();
        st.env[bb.getArgument(i)] = coord;
        pitch *= ext;
      }
    };
    auto emitSingleOwner = [&](Value owner) {
      setOwnerCoords(owner);
      if (st.rowCacheView) {
        SmallVector<Value, 4> rcC, rcS;
        for (auto [ax, cv] : llvm::enumerate(st.rowCacheOuter)) {
          rcC.push_back(st.env.lookup(cv));
          rcS.push_back(cI64(dimAttr(st.rowCacheView, "block.strides", ax)));
        }
        Value gPtr = makeAddr(st.rowCacheView, rcC, rcS, 0);
        Type et =
            cast<MemRefType>(st.rowCacheView.getType()).getElementType();
        if (et.isF32()) {
          memcpy1D(st.rowCacheF32, gPtr, cI64(st.rowCacheLen), "GDRAM2NRAM");
          sync("io");
        } else {
          Value rawStaging = st.batchRows.lookup(st.rowCacheView);
          if (rawStaging) {
            st.rowCacheRaw = rawStaging;
          } else {
            rawStaging = st.rowCacheRaw ? st.rowCacheRaw
                                       : nramPtr(st.vecPool, cI64(0), et);
            memcpy1D(rawStaging, gPtr, cI64(st.rowCacheLen), "GDRAM2NRAM");
            sync("io");
          }
          if (et.isBF16())
            makeOp("bf16_tile",
                   {st.rowCacheF32, rawStaging, cI64(st.rowCacheLen),
                    cI64(st.rowCacheLen)},
                   {}, {b.getNamedAttr("mode", b.getStringAttr("widen"))},
                   "bf16-tile-convert");
          else
            b.create<VecCastOp>(loc, st.rowCacheF32, rawStaging, cI64(st.rowCacheLen),
                                     VecCastKind::F16ToF32);
          sync("compute");
        }
      }
      Value slabGlobal;
      int64_t slabElems = 0;
      if (st.slabLocal) {
        Value a0 = fn.getArgument(0);
        slabElems = buffer.size("slab");
        slabGlobal = makeAddr(
            a0, {owner}, {cI64(dimAttr(a0, "block.strides", 0))}, 0);
        memcpy1D(st.slabLocal, slabGlobal, cI64(slabElems), "GDRAM2NRAM");
        sync("io");
      }
      auto moveRow = [&](Value v, bool store) {
        auto global =
            makeAddr(v, {owner}, {cI64(dimAttr(v, "block.strides", 0))}, 0);
        auto nr = st.privateRows.lookup(v);
        memcpy1D(store ? global : nr, store ? nr : global,
                 cI64(dimAttr(v, "block.shape", 1)),
                 store ? "NRAM2GDRAM" : "GDRAM2NRAM");
      };
      if (privatePlan && privatePlan->lanes == 1)
        for (auto v : privatePlan->views)
          moveRow(v, false);
      if (failed(emitGeneralBlock(bb, st)))
        status = failure();
      if (privatePlan && privatePlan->lanes == 1)
        for (auto v : privatePlan->views)
          if (privatePlan->writes.contains(v))
            moveRow(v, true);
      if (st.slabLocal) {
        sync("compute");
        memcpy1D(slabGlobal, st.slabLocal, cI64(slabElems), "NRAM2GDRAM");
      }
    };
    if (auto plan = intentdsl::dsa::readOwnerBatch(space)) {
      llvm::DenseMap<Value, Value> staging;
      for (auto view : plan->views) {
        auto arg = cast<BlockArgument>(view.value);
        staging[view.value] =
            buffer("owner_batch_" + std::to_string(arg.getArgNumber()));
      }
      bool pipelined = plan->depth == 2;
      auto add = [&](Value x, Value y) -> Value {
        return b.create<arith::AddIOp>(loc, x, y);
      };
      auto mul = [&](Value x, int64_t scale) -> Value {
        return b.create<arith::MulIOp>(loc, x, cI64(scale));
      };
      auto beforeEnd = [&](Value job) -> Value {
        return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, job,
                                       symGrid);
      };
      auto batchLive = [&](Value first) -> Value {
        Value remaining = b.create<arith::SubIOp>(loc, cI64(owners), first);
        return b.create<arith::MinSIOp>(loc, remaining, cI64(tile));
      };
      auto slot = [&](intentdsl::dsa::OwnerBatch::View view, Value bank,
                      Value row) -> Value {
        Value base = staging.lookup(view.value);
        if (view.invariant && plan->shared)
          return base;
        if (view.invariant)
          return makeAddr(base, {bank}, {cI64(view.width)}, 1);
        return makeAddr(base, {bank, row},
                        {cI64(tile * view.width), cI64(view.width)}, 1);
      };
      auto transfer = [&](Value job, Value bank, bool output) {
        Value first = mul(job, tile), rows = batchLive(first);
        for (auto view : plan->views) {
          if (view.output != output || (view.invariant && plan->shared))
            continue;
          Value local = slot(view, bank, cI64(0));
          Value global = view.invariant
                             ? view.value
                             : makeAddr(view.value, {first}, {cI64(view.width)}, 0);
          Value count = view.invariant ? cI64(view.width) : mul(rows, view.width);
          memcpy1D(output ? global : local, output ? local : global, count,
                   output ? "NRAM2GDRAM" : "GDRAM2NRAM", pipelined);
        }
      };
      ifThen(beforeEnd(symTaskId), [&]() {
        for (auto view : plan->views)
          if (view.invariant && plan->shared)
            memcpy1D(staging.lookup(view.value), view.value, cI64(view.width),
                     "GDRAM2NRAM", pipelined);
        if (pipelined)
          transfer(symTaskId, cI64(0), false);
        forLoop(symTaskId, symGrid, symTaskDim, [&](Value job) {
          Value bank = cI64(0);
          if (pipelined) {
            Value iteration = b.create<arith::SubIOp>(loc, job, symTaskId);
            Value step = b.create<arith::DivSIOp>(loc, iteration, symTaskDim);
            bank = b.create<arith::AndIOp>(loc, step, cI64(1));
            sync("io");
            Value next = add(job, symTaskDim);
            ifThen(beforeEnd(next), [&]() {
              Value other = b.create<arith::XOrIOp>(loc, bank, cI64(1));
              transfer(next, other, false);
            });
          } else {
            transfer(job, bank, false);
            sync("io");
          }
          Value first = mul(job, tile);
          forLoop(cI64(0), batchLive(first), cI64(1), [&](Value row) {
            for (auto view : plan->views)
              st.batchRows[view.value] = slot(view, bank, row);
            emitSingleOwner(add(first, row));
          });
          sync("compute");
          transfer(job, bank, true);
        });
        sync("io");
      });
      return status;
    }
    forLoop(symTaskId, symGrid, symTaskDim, [&](Value job) {
      if (privatePlan && privatePlan->lanes > 1) {
        Value first = b.create<arith::MulIOp>(loc, job, cI64(tile));
        setOwnerCoords(first);
        auto transfer = [&](Value v, bool store) {
          SmallVector<Value> cs, ss;
          for (auto [i, c] : llvm::enumerate(privatePlan->prefixes.lookup(v))) {
            cs.push_back(st.env.lookup(c));
            ss.push_back(cI64(dimAttr(v, "block.strides", i)));
          }
          auto g = cs.empty() ? v : makeAddr(v, cs, ss, 0),
               cache = st.privateRows.lookup(v);
          auto len = cI64(dimAttr(v, "block.shape",
                                  cast<MemRefType>(v.getType()).getRank() - 1));
          memcpy1D(store ? g : cache, store ? cache : g, len,
                   store ? "NRAM2GDRAM" : "GDRAM2NRAM");
        };
        for (auto v : privatePlan->views)
          if (!privatePlan->writes.contains(v))
            transfer(v, false);
        if (privatePlan->windowFold) {
          const auto &window = *privatePlan->windowFold;
          if (window.taps > 1)
            fillVec(paddedSamples, cI64(window.taps - 1),
                    b.create<arith::ConstantOp>(
                        loc, b.getFloatAttr(b.getF16Type(), 0.)));
          sync("compute");
          memcpy1D(
              makeAddr(paddedSamples, {cI64(window.taps - 1)}, {cI64(1)}, 1),
              st.privateRows.lookup(window.samples), cI64(tile), "NRAM2NRAM");
          fillVec(st.foldedColumn, cI64(tile), cF32(0));
          forLoop(cI64(0), cI64(window.taps), cI64(1), [&](Value tap) {
            auto row = makeAddr(paddedSamples, {tap}, {cI64(1)}, 1);
            b.create<VecCastOp>(loc, products, row, cI64(tile), VecCastKind::F16ToF32);
            Value weight = b.create<arith::ExtFOp>(
                loc, b.getF32Type(),
                loadAt(st.privateRows.lookup(window.weights), tap));
            b.create<VecScalarOp>(loc, products, products, weight, cI64(tile),
                                       VecScalarOpcode::Mul);
            b.create<VecBinaryOp>(loc, st.foldedColumn, st.foldedColumn, products, cI64(tile),
                                       VecBinaryOpcode::Add);
          });
          sync("compute");
        }
        forLoop(cI64(0), cI64(tile), cI64(1), [&](Value lane) {
          st.windowLane = lane;
          st.env[bb.getArguments().back()] = lane;
          if (failed(emitGeneralBlock(bb, st, privatePlan->pointwise))) {
            status = failure();
            return;
          }
          for (Value v : privatePlan->inputs)
            storeAt(rowValues.lookup(v), lane, st.env.lookup(v));
        });
        if (privatePlan->pointwise && succeeded(status))
          emitPointwise(*privatePlan, st, rowValues, rowScratch);
        for (auto v : privatePlan->views)
          if (privatePlan->writes.contains(v))
            transfer(v, true);
      } else if (tile <= 1) {
        emitSingleOwner(job);
      } else {
        Value baseOwner = b.create<arith::MulIOp>(loc, job, cI64(tile));
        Value endOwner = b.create<arith::MinSIOp>(
            loc, cI64(owners),
            b.create<arith::AddIOp>(loc, baseOwner, cI64(tile)));
        if (!tickets) {
          forLoop(baseOwner, endOwner, cI64(1), emitSingleOwner);
          return;
        }
        Value rows = b.create<arith::SubIOp>(loc, endOwner, baseOwner);
        Value width = cI64(tickets->width);
        Value lanes = b.create<arith::MulIOp>(loc, rows, width);
        Value src = makeAddr(tickets->keys, {baseOwner}, {width}, 0);
        memcpy1D(st.ticketKeys, src, lanes, "GDRAM2NRAM");
        sync("io");
        b.create<intentdsl::dsa::ReserveTicketBatchOp>(
            loc, tickets->counters, st.ticketKeys, buffer("ticket_counts"),
            buffer("ticket_bases"), st.ticketValues, rows, width, width,
            cI64(tickets->bins), b.create<arith::ConstantIntOp>(loc, 1, 1));
        forLoop(baseOwner, endOwner, cI64(1), [&](Value owner) {
          Value lane = b.create<arith::SubIOp>(loc, owner, baseOwner);
          st.ticketBase = b.create<arith::MulIOp>(loc, lane, width);
          emitSingleOwner(owner);
        });
      }
    });
    return status;
  }

  LogicalResult lowerProductTile(DenseI64ArrayAttr plan) {
    Value x = fn.getArgument(plan[0]), out = fn.getArgument(plan[1]);
    int64_t M = plan[2], N = plan[3], K = plan[4], bm = plan[5], bn = plan[6],
            bk = plan[7];
    Operation *element = nullptr;
    space.walk([&](Operation *op) {
      if (op->hasAttr("dsa.filter_element"))
        element = op;
    });
    if (!element)
      return space.emitError("missing supplied filter expression");
    auto fold = element->getParentOfType<scf::ForOp>();
    Value owner = space.getRegion(0).front().getArgument(1);
    Value lhs = buffer("activation"), src = buffer("filter_source"),
          flt = buffer("filter");
    Value acc = buffer("accumulator"), dst = buffer("output");
    Value fragments = buffer("filter_fragments");
    struct Window {
      DenseI64ArrayAttr spec;
      Value data;
    };
    llvm::MapVector<Operation *, Window> windows;
    space.walk([&](memref::LoadOp rd) {
      if (auto w = rd->getAttrOfType<DenseI64ArrayAttr>("dsa.filter_cache"))
        windows.insert(
            {rd, {w, buffer("filter_input_" + std::to_string(w[0]))}});
    });
    auto add = [&](Value x, Value y) -> Value {
      return b.create<arith::AddIOp>(loc, x, y);
    };
    auto mul = [&](Value x, Value y) -> Value {
      return b.create<arith::MulIOp>(loc, x, y);
    };
    auto bounds = space.getAttrOfType<DictionaryAttr>("dsa.product_bounds");
    bool rowTail=bounds.contains("rows"), colTail=bounds.contains("columns"),
         kTail=bounds.contains("reduction");
    auto live = [&](int64_t end, Value start, int64_t tile, bool tail) -> Value {
      if (!tail)
        return cI64(tile);
      return b.create<arith::MinSIOp>(
          loc, cI64(tile), b.create<arith::SubIOp>(loc, cI64(end), start));
    };
    auto strideX = cI64(dimAttr(x, "block.strides", 0)),
         strideC = cI64(dimAttr(out, "block.strides", 0));
    auto elementType = [](Value buffer) {
      return cast<MemRefType>(buffer.getType()).getElementType();
    };
    auto spelling = [](Type type) {
      std::string name;
      llvm::raw_string_ostream(name) << type;
      return name;
    };
    std::string mode = spelling(elementType(lhs));
    Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(elementType(lhs)));
    forLoop(symTaskId, symGrid, symTaskDim, [&](Value job) {
      Value cols = cI64(bounds.getAs<IntegerAttr>("column_tiles").getInt());
      Value row = mul(b.create<arith::DivSIOp>(loc, job, cols), cI64(bm));
      Value col = mul(b.create<arith::RemSIOp>(loc, job, cols), cI64(bn));
      Value rows = live(M, row, bm, rowTail), ns = live(N, col, bn, colTail);
      forLoop(cI64(0), cI64(K), cI64(bk), [&](Value start) {
        Value ks = live(K, start, bk, kTail);
        if (rowTail || kTail)
          fillVec(lhs, cI64(bm * bk), zero);
        if (colTail || kTail)
          fillVec(src, cI64(bn * bk), zero);
        sync("all");
        auto addr = makeAddr(x, {row, start}, {strideX, cI64(1)}, 0);
        memcpy2D(lhs, addr, ks, cI64(bk), strideX,
                 b.create<arith::SubIOp>(loc, rows, cI64(1)), "GDRAM2NRAM");
        auto quotient = [&](Value v, int64_t d) -> Value {
          return d == 1 ? v
                        : b.create<arith::DivSIOp>(loc, v, cI64(d)).getResult();
        };
        for (auto &[op, w] : windows) {
          auto view = cast<memref::LoadOp>(op).getMemref();
          Value pitch = cI64(dimAttr(view, "block.strides", 0));
          auto base = makeAddr(
              view, {quotient(start, w.spec[1]), quotient(col, w.spec[2])},
              {pitch, cI64(1)}, 0);
          auto count = [&](Value size, int64_t d, int64_t max) {
            return max == 1 ? cI64(1) : quotient(add(size, cI64(d - 1)), d);
          };
          memcpy2D(w.data, base, count(ns, w.spec[2], w.spec[4]),
                   cI64(w.spec[4]), pitch,
                   b.create<arith::SubIOp>(loc, count(ks, w.spec[1], w.spec[3]),
                                           cI64(1)),
                   "GDRAM2NRAM");
        }
        sync("io");
        auto stageFilter = [&](Value count, bool full) {
          forLoop(cI64(0), ns, cI64(1), [&](Value n) {
            llvm::DenseMap<Value, Value> mapped;
            mapped[owner] = add(col, n);
            auto fragment = [&](int64_t offset, Type type) {
              return nramPtr(fragments, cI64(offset),
                             type.isIndex() ? Type(b.getI64Type()) : type);
            };
            auto emit = [&](auto &self, Value v) -> Value {
              if (auto value = mapped.lookup(v))
                return value;
              if (v == fold.getInductionVar()) {
                auto offset = space.getAttrOfType<IntegerAttr>(
                    "dsa.filter_induction_offset");
                Value dst = fragment(offset.getInt(), v.getType());
                forLoop(cI64(0), count, cI64(1), [&](Value k) {
                  storeAt(dst, k, add(start, k));
                });
                return mapped[v] = dst;
              }
              Operation *op = v.getDefiningOp();
              if (!op)
                return mapped[v] = v;
              auto offset = op->getAttrOfType<IntegerAttr>("dsa.filter_offset");
              if (auto it = windows.find(op); it != windows.end()) {
                const Window &w = it->second;
                Value base = makeAddr(w.data, {quotient(n, w.spec[2])},
                                      {cI64(1)}, 1);
                if (w.spec[3] == 1)
                  return mapped[v] = loadAt(base, cI64(0));
                if (!offset)
                  return mapped[v] = base;
                Value dst = fragment(offset.getInt(), v.getType());
                if (w.spec[1] == 1) {
                  auto gather = [&] {
                    memcpy2D(dst, base, cI64(1), cI64(1), cI64(w.spec[4]),
                             b.create<arith::SubIOp>(loc, count, cI64(1)),
                             "NRAM2NRAM");
                    sync("io");
                  };
                  if (w.spec[2] != 1) {
                    Value lane =
                        b.create<arith::RemSIOp>(loc, n, cI64(w.spec[2]));
                    ifThen(b.create<arith::CmpIOp>(
                               loc, arith::CmpIPredicate::eq, lane, cI64(0)),
                           gather);
                  } else
                    gather();
                } else {
                  forLoop(cI64(0), count, cI64(1), [&](Value k) {
                    Value i = mul(quotient(k, w.spec[1]), cI64(w.spec[4]));
                    storeAt(dst, k, loadAt(base, i));
                  });
                }
                return mapped[v] = dst;
              }

              SmallVector<Value> inputs;
              for (Value operand : op->getOperands())
                inputs.push_back(self(self, operand));
              if (!offset && op != element)
                return mapped[v] = lowerScalarExpr(*op, mapped);
              Value dst = op == element ? makeAddr(src, {n}, {cI64(bk)}, 1)
                                        : fragment(offset.getInt(), v.getType());
              if (auto read = dyn_cast<memref::LoadOp>(op)) {
                sync("all");
                forLoop(cI64(0), count, cI64(1), [&](Value k) {
                  auto scalar = mapped;
                  for (Value index : read.getIndices())
                    if (auto ptr = mapped.lookup(index);
                        isa<MemRefType>(ptr.getType()))
                      scalar[index] = loadAt(ptr, k);
                  storeAt(dst, k, lowerScalarExpr(*op, scalar));
                });
              } else
                emitLocalApply(b, *op, dst, count, full, inputs);
              return mapped[v] = dst;
            };
            emit(emit, element->getResult(0));
            sync("compute");
          });
        };
        const auto *caps = profile.services.get<intentdsl::dsa::LocalSupply>();
        bool aligned = bk * 2 % caps->alignment == 0;
        if (aligned && kTail)
          ifThenElse(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                             ks, cI64(bk)),
                     {}, [&] { stageFilter(cI64(bk), true); },
                     [&] { stageFilter(ks, false); });
        else
          stageFilter(ks, aligned);
        sync("all");
        memcpy1D(flt, src, cI64(bk * bn), "NRAM2WRAM");
        sync("io");
        Value carry = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                              start, cI64(0));
        makeOp("wram_conv", {acc, lhs, flt, carry}, {},
               {b.getNamedAttr("bm", b.getI64IntegerAttr(bm)),
                b.getNamedAttr("bn", b.getI64IntegerAttr(bn)),
                b.getNamedAttr("bk", b.getI64IntegerAttr(bk))},
               "wram-conv-" + mode);
        sync("compute");
      });
      b.create<VecCastOp>(loc, dst, acc, cI64(bm * bn), VecCastKind::F32ToF16);
      sync("compute");
      auto addr = makeAddr(out, {row, col}, {strideC, cI64(1)}, 0);
      memcpy2D(addr, dst, ns, strideC, cI64(bn),
               b.create<arith::SubIOp>(loc, rows, cI64(1)), "NRAM2GDRAM");
      sync("io");
    });
    return success();
  }

  LogicalResult run(ModuleOp m) {
    auto supplied = dyn_cast<intentdsl::dsa::OwnerScheduleOp>(space);
    auto schedule = space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch");
    if (!supplied && (!schedule || schedule.size() != 2))
      return space.emitError("missing owner launch layout");
    int64_t owners = supplied ? supplied.getOwners() : schedule[0];
    int64_t launchTile = supplied ? supplied.getTile() : schedule[1];
    int64_t slabBytes = supplied
        ? supplied.getOwnerBytes()
        : space.getAttrOfType<IntegerAttr>("dsa.owner_bytes").getInt();
    int64_t workers =
        profile.services.get<intentdsl::dsa::LocalSupply>()->consumers;
    auto transfers = supplied ? OwnerSupplyModeAttr{}
                              : space.getAttrOfType<OwnerSupplyModeAttr>("dsa.owner_supply");
    auto privatePlan = transfers && transfers.getValue() == OwnerSupplyMode::PrivateRows
                           ? intentdsl::dsa::readPrivateRows(fn)
                           : std::nullopt;
    if (transfers && transfers.getValue() == OwnerSupplyMode::PrivateRows && !privatePlan)
      return failure();
    auto tickets = transfers && transfers.getValue() == OwnerSupplyMode::Tickets
                       ? intentdsl::dsa::ownerTicketBatch(fn, profile)
                       : std::nullopt;
    if (transfers && transfers.getValue() == OwnerSupplyMode::Tickets && !tickets)
      return space.emitError("missing verified owner ticket batch");
    b.setInsertionPointToStart(&fn.front());
    OperationState progState(loc, "bangc_src.ordered_program");
    progState.addAttribute("owner_tile", b.getI64IntegerAttr(launchTile));
    progState.addAttribute("owners", b.getI64IntegerAttr(owners));
    progState.addAttribute("participants", b.getI64IntegerAttr(workers));
    progState.addAttribute("owner_bytes", b.getI64IntegerAttr(slabBytes));
    progState.addRegion();
    progState.addRegion();
    progState.addRegion();
    Operation *prog = b.create(progState);
    Block *sourcesBlk = b.createBlock(&prog->getRegion(0));
    Block *deviceBlk = b.createBlock(&prog->getRegion(1));
    Block *hostBlk = b.createBlock(&prog->getRegion(2));

    b.setInsertionPointToStart(deviceBlk);
    OperationState dkState(loc, "bangc_src.device_kernel");
    auto dispatch = space.getAttrOfType<IntegerAttr>("dsa.dispatch_span");
    int64_t span = supplied ? supplied.getDispatchSpan() : dispatch ? dispatch.getInt() : 0;
    if (span)
      dkState.addAttribute("dispatch_span", b.getI64IntegerAttr(span));
    dkState.addOperands(fn.getArguments());
    dkState.addRegion();
    Operation *dk = b.create(dkState);
    if (supplied) {
      dk->getRegion(0).takeBody(supplied.getBody());
    } else {
      Block *kBody = b.createBlock(&dk->getRegion(0));
      b.setInsertionPointToStart(kBody);

      symGrid = makeSym(span ? "dispatch_end" : "grid");
      symTaskId = makeSym("taskId");
      if (span)
        symTaskId = b.create<arith::AddIOp>(loc, symTaskId, makeSym("dispatch_begin"));
      symTaskDim = makeSym("taskDim");
      constAnchor = symTaskDim.getDefiningOp();

      auto productTile = space.getAttrOfType<DenseI64ArrayAttr>("dsa.product_tile");
      LogicalResult st = productTile ? lowerProductTile(productTile)
                                         : lowerGeneral(launchTile, privatePlan,
                                                      tickets);
      if (failed(st))
        return failure();
    }

    b.setInsertionPointToStart(hostBlk);
    auto *enqueue = makeOp("host_enqueue", fn.getArguments());
    if (span)
      enqueue->setAttr("dispatch_span", b.getI64IntegerAttr(span));

    std::set<std::string> seenResources;
    SmallVector<std::string> neededImpls;
    prog->walk([&](Operation *op) {
      if (auto attr = op->getAttrOfType<StringAttr>("ci.implementation")) {
        auto key = attr.getValue().str();
        auto it = profile.implementations.find(key);
        if (it != profile.implementations.end() &&
            it->second.source == ImplementationSource::Runtime &&
            seenResources.insert(it->second.resource).second)
          neededImpls.push_back(key);
      }
    });
    b.setInsertionPointToStart(sourcesBlk);
    for (auto &impl : neededImpls)
      makeOp("runtime_source", {}, {},
             {b.getNamedAttr("implementation",
                             FlatSymbolRefAttr::get(b.getContext(), impl))});

    auto abiJson =
        llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").getValue());
    if (!abiJson)
      return llvm::consumeError(abiJson.takeError()), failure();

    space.erase();

    llvm::SmallVector<char> metadata;
    llvm::raw_svector_ostream os(metadata);
    os << llvm::json::Value(llvm::json::Object{
        {"version", 2},
        {"source", ""},
        {"abi", std::move(*abiJson)},
        {"domain", intentdsl::publishDomain(fn)},
        {"grid",
         llvm::json::Array{int64_t(llvm::divideCeil(owners, launchTile)), 1,
                           1}},
        {"guard", llvm::json::Object{{"min_width", 0}, {"max_width", nullptr}}},
        {"rows", llvm::json::Array{llvm::json::Object{{"id", 0},
                                                      {"rows", 1},
                                                      {"width", 1},
                                                      {"pitch", 1},
                                                      {"bytes", slabBytes},
                                                      {"tasks", workers}}}}});
    m->setAttr("bangc_src.package",
               b.getStringAttr(StringRef(metadata.data(), metadata.size())));
    return success();
  }
};
} // namespace

LogicalResult lowerOrderedToCallable(ModuleOp m, const TargetProfile &profile) {
  auto *ctx = m.getContext();
  auto fn = *m.getOps<func::FuncOp>().begin();
  auto supply = profile.services.get<intentdsl::dsa::LocalSupply>();
  if (!supply)
    return failure();
  auto &space = fn.front().front();
  fn->setAttr("bangc.entry", Builder(ctx).getStringAttr("intent_enqueue"));
  OrderedLowerer lowerer(fn, profile);
  if (failed(lowerer.run(m)))
    return failure();
  stampScfCarryIds(m);
  return success();
}
} // namespace CI_UNIT_NAMESPACE
