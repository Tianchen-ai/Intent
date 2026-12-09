#include "Buffers.h"
#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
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
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/storage/dsa/Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using intentdsl::bangc_src::VecBinaryOp;
using intentdsl::bangc_src::VecScalarOp;
using intentdsl::bangc_src::VecCastOp;
using intentdsl::bangc_src::VecBinaryOpcode;
using intentdsl::bangc_src::VecScalarOpcode;
using intentdsl::bangc_src::VecCastKind;
using namespace compilerinfra;

namespace {
MemRefType memSpacePtr(MLIRContext *ctx, Type elem, int64_t space) {
  return MemRefType::get({ShapedType::kDynamic}, elem, AffineMap{},
                         IntegerAttr::get(IntegerType::get(ctx, 32), space));
}

struct ProductTileLowerer {
  func::FuncOp fn;
  const TargetProfile &profile;
  Operation &space;
  OpBuilder b;
  Location loc;
  Buffers buffer{fn, b};
  Operation *constAnchor = nullptr;
  llvm::DenseMap<int64_t, Value> constI64Map;
  Value symGrid, symTaskId, symTaskDim;
  ProductTileLowerer(func::FuncOp f, const TargetProfile &prof)
      : fn(f), profile(prof), space(f.front().front()), b(f.getContext()),
        loc(f.getLoc()) {}

  int64_t dimAttr(Value v, StringRef key, unsigned axis) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(
        cast<BlockArgument>(v).getArgNumber(), key)[axis];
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

  Value cI1(bool v) {
    return b.create<arith::ConstantIntOp>(loc, v ? 1 : 0, 1);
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

  LogicalResult run() {
    auto schedule = space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch");
    if (!schedule || schedule.size() != 2)
      return space.emitError("missing owner launch layout");
    int64_t owners = schedule[0], launchTile = schedule[1];
    int64_t slabBytes = space.getAttrOfType<IntegerAttr>("dsa.owner_bytes").getInt();
    int64_t workers = profile.services.get<intentdsl::dsa::LocalSupply>()->consumers;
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
    int64_t span = dispatch ? dispatch.getInt() : 0;
    if (span)
      dkState.addAttribute("dispatch_span", b.getI64IntegerAttr(span));
    dkState.addOperands(fn.getArguments());
    dkState.addRegion();
    Operation *dk = b.create(dkState);
    Block *kBody = b.createBlock(&dk->getRegion(0));
    b.setInsertionPointToStart(kBody);

    symGrid = makeSym(span ? "dispatch_end" : "grid");
    symTaskId = makeSym("taskId");
    if (span)
      symTaskId = b.create<arith::AddIOp>(loc, symTaskId, makeSym("dispatch_begin"));
    symTaskDim = makeSym("taskDim");
    constAnchor = symTaskDim.getDefiningOp();

    auto productTile = space.getAttrOfType<DenseI64ArrayAttr>("dsa.product_tile");
    if (!productTile)
      return space.emitError("missing supplied product tile");
    if (failed(lowerProductTile(productTile)))
      return failure();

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

    auto metadata = orderedPackage(fn, owners, launchTile, workers, slabBytes);
    if (failed(metadata))
      return failure();
    fn->getParentOfType<ModuleOp>()->setAttr("bangc_src.package", *metadata);
    fn->setAttr("bangc.entry", b.getStringAttr("intent_enqueue"));
    space.erase();
    return success();
  }
};
} // namespace

LogicalResult lowerProductTileToCallable(ModuleOp m, const TargetProfile &profile) {
  auto fn = *m.getOps<func::FuncOp>().begin();
  auto supply = profile.services.get<intentdsl::dsa::LocalSupply>();
  if (!supply)
    return failure();
  ProductTileLowerer lowerer(fn, profile);
  if (failed(lowerer.run()))
    return failure();
  stampScfCarryIds(m);
  return success();
}
} // namespace CI_UNIT_NAMESPACE
