#include "Buffers.h"
#include "../capabilities/VectorMath.h"
#include "intentdsl/levels/storage/dsa/ir/PlaneStencil.h"
#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/block/ir/FoldPanel.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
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

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace compilerinfra;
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
  struct PendingOrderedTailGuard {
    Operation *guardIf;
    Operation *accessOp;
  };
  SmallVector<PendingOrderedTailGuard, 8> orderedTailGuards;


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
    if (auto cmp = dyn_cast<arith::CmpIOp>(op))
      return b.create<arith::CmpIOp>(loc, cmp.getPredicate(), a(0), a(1));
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

  // Lower cooperative panel fold ("panel-fold") op-by-op from DSA-assigned
  // per-value roles and live-interval NRAM offsets (no whole-algorithm matching).
  LogicalResult lowerPanelFold() {
    auto &bb = space.getRegion(0).front();
    int64_t tile = space.getAttrOfType<IntegerAttr>("block.owner_tile").getInt();
    int64_t owners = space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch")[0];
    int64_t M = space.getAttrOfType<IntegerAttr>("dsa.panel_rows").getInt();
    int64_t S = space.getAttrOfType<IntegerAttr>("dsa.panel_span").getInt();
    auto scratchOffs =
        space.getAttrOfType<DenseI64ArrayAttr>("dsa.panel_scratch");

    auto element = space.getAttrOfType<TypeAttr>("dsa.panel_element");
    Type halfTy = element ? element.getValue() : Type{};
    if (!halfTy || !scratchOffs || scratchOffs.size() < 3)
      return space.emitError("missing DSA panel-fold element type or scratch");

    Value storage = buffer("members");
    Value filter = buffer("filter");

    auto slotAt = [&](Operation *op, unsigned idx, Type elemTy) {
      int64_t off =
          op->getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets")[idx];
      return nramPtr(storage, cI64(off), elemTy);
    };

    Value magScratch = nramPtr(storage, cI64(scratchOffs[0]), b.getBF16Type());
    Value flagScratch = nramPtr(storage, cI64(scratchOffs[1]), b.getBF16Type());
    Value scalarOutBuf = nramPtr(storage, cI64(scratchOffs[2]), b.getF32Type());
    Value reduceScratch = nramPtr(
        storage, cI64(buffer.extent("reduction_offset")), b.getF32Type());
    Value loBuf = nramPtr(storage, cI64(buffer.extent("lower_bound_offset")),
                          b.getI64Type());
    Value hiBuf = nramPtr(storage, cI64(buffer.extent("upper_bound_offset")),
                          b.getI64Type());
    Value convTmp = nramPtr(storage, cI64(buffer.extent("conversion_offset")),
                            b.getF32Type());
    Value panelWork = buffer("panel_work");
    Value panelScratch2 = buffer("panel_work");
    Value panelRedOut = buffer("panel_reduction");
    Value iotaPanel = buffer("panel_iota");
    if (iotaPanel) {
      forLoop(cI64(0), cI64(S), cI64(1), [&](Value j) {
        Value jf = b.create<arith::SIToFPOp>(
            loc, b.getF32Type(),
            b.create<arith::TruncIOp>(loc, b.getI32Type(), j));
        storeAt(iotaPanel, j, jf);
      });
      sync("all");
      for (Attribute run : buffer.list("broadcast_runs")) {
        auto range = cast<DenseI64ArrayAttr>(run);
        auto d = range[0], copyRows = range[1];
        memcpy1D(makeAddr(iotaPanel, {cI64(d)}, {cI64(S)}, 1), iotaPanel,
                 cI64(copyRows * S), "NRAM2NRAM");
        sync("io");
      }
    }

    auto sliceBasePtr = [&](Value view, ValueRange prefixCoords, Value rowOrTok) {
      int64_t rank = cast<MemRefType>(view.getType()).getRank();
      SmallVector<Value> coords, strides;
      for (int64_t i = 0; i < rank - 2; ++i) {
        coords.push_back(prefixCoords[i]);
        strides.push_back(cI64(dimAttr(view, "block.strides", i)));
      }
      coords.push_back(rowOrTok);
      strides.push_back(cI64(dimAttr(view, "block.strides", rank - 2)));
      return makeAddr(view, coords, strides, 0);
    };
    auto panelPitch = [&](int64_t width) {
      auto pairs = space.getAttrOfType<DenseI64ArrayAttr>("dsa.panel_pitches");
      if (pairs)
        for (int i = 0; i < pairs.size(); i += 2)
          if (pairs[i] == width)
            return pairs[i + 1];
      return width;
    };

    auto stageRows = [&](Operation &site, Value dstNram, Value view, Value ptr,
                         Value nRows, int64_t maxRows, int64_t cols,
                         bool zeroTail) -> Operation * {
      int64_t rank = cast<MemRefType>(view.getType()).getRank();
      int64_t rowStride = dimAttr(view, "block.strides", rank - 2);
      Operation *tailIf = nullptr;
      if (panelPitch(cols) != cols) {
        fillVec(dstNram, cI64(maxRows * panelPitch(cols)),
                b.create<arith::ConstantOp>(loc, b.getZeroAttr(halfTy)));
        sync("compute");
        memcpy2D(dstNram, ptr, cI64(cols), cI64(panelPitch(cols)), cI64(rowStride),
                 b.create<arith::SubIOp>(loc, nRows, cI64(1)), "GDRAM2NRAM");
        return nullptr;
      }
      if (zeroTail) {
        tailIf = ifThen(
                     b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                             nRows, cI64(maxRows)),
                     [&]() {
                       fillVec(dstNram, cI64(maxRows * cols),
                               b.create<arith::ConstantOp>(
                                   loc, b.getZeroAttr(halfTy)));
                     })
                     .getOperation();
      }
      if (site.hasAttr("dsa.panel_contiguous")) {
        memcpy1D(dstNram, ptr, b.create<arith::MulIOp>(loc, nRows, cI64(cols)),
                 "GDRAM2NRAM");
      } else {
        ifThenElse(
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, nRows,
                                    cI64(1)),
            {}, [&]() { memcpy1D(dstNram, ptr, cI64(cols), "GDRAM2NRAM"); },
            [&]() {
              memcpy2D(dstNram, ptr, cI64(cols), cI64(cols), cI64(rowStride),
                       b.create<arith::SubIOp>(loc, nRows, cI64(1)),
                       "GDRAM2NRAM");
            });
      }
      return tailIf;
    };

    auto emitPanelProduct = [&](Value outF32, Value lhsHalf,
                                Value rhsFilterMajor, int64_t Kdim,
                                int64_t Cdim, bool accumulate) {
      auto runWram = [&](bool guardedWindow) {
        auto contract = [&](Value dst, Value rhs, bool carry) {
          emitPanelContract(b, loc, dst, lhsHalf, rhs, filter,
                            M, 64, Kdim, carry, guardedWindow);
        };
        if (Cdim == 64) {
          sync("compute");
          memcpy1D(filter, rhsFilterMajor, cI64(64 * Kdim), "NRAM2WRAM");
          contract(outF32, rhsFilterMajor, accumulate);
          sync("compute");
        } else if (Cdim == 32) {
          Value padNram = nramPtr(
              storage, cI64(buffer.extent("conversion_offset")), halfTy);
          fillVec(padNram, cI64(64 * Kdim),
                  b.create<arith::ConstantOp>(loc, b.getZeroAttr(halfTy)));
          memcpy1D(padNram, rhsFilterMajor, cI64(32 * Kdim), "NRAM2NRAM");
          sync("io");
          memcpy1D(filter, padNram, cI64(64 * Kdim), "NRAM2WRAM");
          contract(convTmp, padNram, false);
          sync("compute");
          forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
            Value dstRow = makeAddr(outF32, {r}, {cI64(32)}, 1);
            Value srcRow = makeAddr(convTmp, {r}, {cI64(64)}, 1);
            if (accumulate)
              makeOp("vec_binary", {dstRow, dstRow, srcRow, cI64(32)}, {},
                     {b.getNamedAttr("op", b.getStringAttr("add"))});
            else
              memcpy1D(dstRow, srcRow, cI64(32), "NRAM2NRAM");
          });
          sync("compute");
        } else {
          forLoop(cI64(0), cI64(Cdim), cI64(64), [&](Value fOff) {
            Value fltSrc = makeAddr(rhsFilterMajor, {fOff}, {cI64(Kdim)}, 1);
            sync("compute");
            memcpy1D(filter, fltSrc, cI64(64 * Kdim), "NRAM2WRAM");
            contract(convTmp, fltSrc, false);
            sync("compute");
            forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
              Value dstRow =
                  makeAddr(outF32, {r, fOff}, {cI64(Cdim), cI64(1)}, 1);
              Value srcRow = makeAddr(convTmp, {r}, {cI64(64)}, 1);
              if (accumulate)
                makeOp("vec_binary", {dstRow, dstRow, srcRow, cI64(64)}, {},
                       {b.getNamedAttr("op", b.getStringAttr("add"))});
              else
                memcpy1D(dstRow, srcRow, cI64(64), "NRAM2NRAM");
            });
          });
        }
      };

      if (halfTy.isBF16() &&
          !compilerinfra::allowsSubnormalFlush(fn, profile.numerical)) {
        sync("compute");
        Value okL =
            makeOp("bf16_panel_ok",
                   {lhsHalf, magScratch, flagScratch, cI64(M * Kdim)},
                   {b.getI1Type()},
                   {b.getNamedAttr(
                       "scratch_elements",
                       b.getI64IntegerAttr(buffer.extent("guard_elements")))},
                   "bf16-panel-guard")
                ->getResult(0);
        Value okR =
            makeOp("bf16_panel_ok",
                   {rhsFilterMajor, magScratch, flagScratch, cI64(Cdim * Kdim)},
                   {b.getI1Type()},
                   {b.getNamedAttr(
                       "scratch_elements",
                       b.getI64IntegerAttr(buffer.extent("guard_elements")))},
                   "bf16-panel-guard")
                ->getResult(0);
        Value bothOk = b.create<arith::AndIOp>(loc, okL, okR);
        ifThenElse(
            bothOk, {}, [&]() { runWram(/*guardedWindow=*/true); },
            [&]() {
              if (!accumulate)
                fillVec(outF32, cI64(M * Cdim), cF32(0.0f));
              sync("compute");
              makeOp("bf16_ieee_dot",
                     {outF32, lhsHalf, rhsFilterMajor, cI64(M), cI64(Cdim),
                      cI64(Kdim), cI64(Kdim), cI64(Cdim)},
                     {}, {}, "bf16-ieee-dot");
            });
      } else {
        runWram(/*guardedWindow=*/false);
      }
    };

    auto narrowPanel = [&](Value dstHalf, Value srcF32, int64_t count) {
      if (halfTy.isBF16())
        makeOp("bf16_tile",
               {dstHalf, srcF32, magScratch, cI64(count), cI64(count)}, {},
               {b.getNamedAttr("mode", b.getStringAttr("narrow"))},
               "bf16-tile-convert");
      else
        makeOp("vec_cast", {dstHalf, srcF32, cI64(count)}, {},
               {b.getNamedAttr("kind", b.getStringAttr("f32_to_f16"))});
    };

    auto widenPanel = [&](Value dstF32, Value srcHalf, int64_t count) {
      if (halfTy.isBF16())
        makeOp("bf16_tile", {dstF32, srcHalf, cI64(count), cI64(count)}, {},
               {b.getNamedAttr("mode", b.getStringAttr("widen"))},
               "bf16-tile-convert");
      else
        makeOp("vec_cast", {dstF32, srcHalf, cI64(count)}, {},
               {b.getNamedAttr("kind", b.getStringAttr("f16_to_f32"))});
    };

    unsigned rowAxis =
        space.getAttrOfType<IntegerAttr>("dsa.panel_axis").getInt();
    Value rowArg = bb.getArgument(rowAxis);
    int64_t stepTile =
        space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch")[1];
    auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");

    forLoop(symTaskId, symGrid, symTaskDim, [&](Value job) {
      forLoop(cI64(0), cI64(stepTile), cI64(M), [&](Value sub) {
        Value ownerBase = b.create<arith::AddIOp>(
            loc, b.create<arith::MulIOp>(loc, job, cI64(stepTile)), sub);
        ifThen(
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, ownerBase,
                                    cI64(owners)),
            [&]() {
              llvm::DenseMap<Value, Value> scalarEnv;
              llvm::DenseMap<Value, Value> slotEnv;
              llvm::DenseMap<Value, int64_t> panelFeat;
              llvm::DenseMap<Value, Value> transposed;
              llvm::DenseSet<Value> ownerScalars;
              llvm::DenseSet<Value> causalMaskedStrips;
              llvm::DenseSet<Value> windowZeroedStrips;
              bool curLoopHasWindow = false;
              Value curStripT0;
              Value curFullWinStrip;

              for (Value arg : fn.getArguments())
                scalarEnv[arg] = arg;
              int64_t pitch = 1;
              SmallVector<unsigned> ownerAxes{rowAxis};
              for (unsigned i = axes.size(); i-- > 0;)
                if (i != rowAxis)
                  ownerAxes.push_back(i);
              for (unsigned i : ownerAxes) {
                int64_t ext = std::max<int64_t>(
                    1, dimAttr(space.getOperand(i), "block.shape", axes[i]));
                if (i == rowAxis)
                  ext = llvm::divideCeil(ext, stepTile) * stepTile;
                Value coord = b.create<arith::RemSIOp>(
                    loc, b.create<arith::DivSIOp>(loc, ownerBase, cI64(pitch)),
                    cI64(ext));
                if (i != rowAxis)
                  scalarEnv[bb.getArgument(i)] = coord;
                else
                  scalarEnv[rowArg] = coord;
                pitch *= ext;
              }
              Value rowBase = scalarEnv.lookup(rowArg);
              int64_t rows = dimAttr(space.getOperand(rowAxis), "block.shape", axes[rowAxis]);
              bool rowTail = rows % stepTile != 0;
              auto activeRows = [&]() -> Value {
                if (!rowTail) return cI64(M);
                return b.create<arith::MinSIOp>(loc, cI64(M),
                    b.create<arith::MaxSIOp>(loc, cI64(0),
                      b.create<arith::SubIOp>(loc, cI64(rows), rowBase)));
              };
              scalarEnv.erase(rowArg);

              auto evalScalarBlockForRow =
                  [&](Block &subBlk, Value r,
                      const llvm::DenseMap<Value, Value> &baseScalars) -> Value {
                llvm::DenseMap<Value, Value> rowEnv = baseScalars;
                rowEnv[rowArg] = b.create<arith::AddIOp>(loc, rowBase, r);
                for (Value os : ownerScalars)
                  rowEnv[os] = loadAt(slotEnv.lookup(os), r);
                for (Operation &inOp : subBlk.without_terminator())
                  if (Value sv = lowerScalarExpr(inOp, rowEnv))
                    rowEnv[inOp.getResult(0)] = sv;
                return rowEnv.lookup(subBlk.getTerminator()->getOperand(0));
              };

              auto emitPanelApply = [&](Operation &op, Value dst,
                                        const llvm::DenseMap<Value, Value> &env,
                                        int64_t width, Value singleRow) {
                SmallVector<Value> operands;
                for (Value operand : op.getOperands()) {
                  if (isa<RankedTensorType>(operand.getType()) &&
                      !slotEnv.contains(operand))
                    operand = intentdsl::dsa::panelSource(operand);
                  operands.push_back(operand);
                }
                auto rowSlice = [&](Value panel, Value row) {
                  return row ? makeAddr(panel, {row}, {cI64(width)}, 1) : panel;
                };
                auto emit = [&](Value row) {
                  SmallVector<Value> inputs;
                  for (Value operand : operands) {
                    if (ownerScalars.contains(operand))
                      inputs.push_back(loadAt(slotEnv.lookup(operand), row));
                    else if (auto panel = slotEnv.lookup(operand))
                      inputs.push_back(rowSlice(panel, row));
                    else
                      inputs.push_back(env.lookup(operand));
                  }
                  emitLocalApply(b, op, rowSlice(dst, row),
                                 cI64(row ? width : M * width), true, inputs);
                };
                if (singleRow)
                  emit(singleRow);
                else if (llvm::any_of(operands, [&](Value operand) {
                           return ownerScalars.contains(operand);
                         }))
                  forLoop(cI64(0), cI64(M), cI64(1), emit);
                else
                  emit({});
              };

              auto emitStripElem = [&](Operation &eop, Value dstSlot,
                                       const llvm::DenseMap<Value, Value> &lEnv,
                                       Value singleRow, Value activeCount) {
                auto rowSlice = [&](Value panel, Value r) {
                  return makeAddr(panel, {r}, {cI64(S)}, 1);
                };
                if (isa<math::ExpOp, math::Exp2Op>(eop)) {
                  bool isExp2 = isa<math::Exp2Op>(eop);
                  bool afn = compilerinfra::hasFastMath(
                      &eop, arith::FastMathFlags::afn, profile.numerical);
                  StringRef expOp =
                      afn ? (isExp2 ? "row_exp2_afn" : "row_exp_afn")
                          : (isExp2 ? "row_exp2" : "row_exp");
                  StringRef expImpl =
                      afn ? (isExp2 ? "approximate-exp2" : "approximate-exp")
                          : (isExp2 ? "exp2-u10" : "exp-u10");
                  SmallVector<NamedAttribute> expAttrs;
                  if (afn)
                    expAttrs.push_back(b.getNamedAttr(
                        "fastmath",
                        arith::FastMathFlagsAttr::get(
                            b.getContext(),
                            compilerinfra::effectiveFastMath(
                                &eop, profile.numerical.defaultFastMath))));
                  Value srcSlot = slotEnv.lookup(eop.getOperand(0));
                  auto emitOne = [&](Value r, Value cnt) {
                    ifThen(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                                   cnt, cI64(0)),
                           [&]() {
                             Value dR = rowSlice(dstSlot, r);
                             Value sR = rowSlice(srcSlot, r);
                             makeOp(expOp,
                                    {dR, reduceScratch, sR, cnt, cI64(S)}, {},
                                    expAttrs, expImpl);
                           });
                  };
                  if (singleRow) {
                    emitOne(singleRow, activeCount);
                  } else if (curLoopHasWindow) {
                    Value negInf =
                        cF32(-std::numeric_limits<float>::infinity());
                    ifThenElse(
                        curFullWinStrip, {},
                        [&]() {
                          makeOp(expOp,
                                 {dstSlot, panelWork, srcSlot, cI64(M * S),
                                  cI64(M * S)},
                                 {}, expAttrs, expImpl);
                        },
                        [&]() {
                          memcpy1D(panelScratch2, srcSlot, cI64(M * S),
                                   "NRAM2NRAM");
                          sync("io");
                          forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                            Value rLo = b.create<arith::MinSIOp>(
                                loc, activeCount,
                                b.create<arith::MaxSIOp>(
                                    loc, cI64(0),
                                    b.create<arith::SubIOp>(
                                        loc, loadAt(loBuf, r), curStripT0)));
                            Value rHi = b.create<arith::MinSIOp>(
                                loc, activeCount,
                                b.create<arith::MaxSIOp>(
                                    loc, rLo,
                                    b.create<arith::SubIOp>(
                                        loc, loadAt(hiBuf, r), curStripT0)));
                            Value pRow =
                                makeAddr(panelScratch2, {r}, {cI64(S)}, 1);
                            forLoop(cI64(0), rLo, cI64(1), [&](Value j) {
                              storeAt(pRow, j, negInf);
                            });
                            forLoop(rHi, cI64(S), cI64(1), [&](Value j) {
                              storeAt(pRow, j, negInf);
                            });
                          });
                          sync("all");
                          makeOp(expOp,
                                 {dstSlot, panelWork, panelScratch2,
                                  cI64(M * S), cI64(M * S)},
                                 {}, expAttrs, expImpl);
                        });
                    windowZeroedStrips.insert(eop.getResult(0));
                  } else {
                    ifThenElse(
                        curFullWinStrip, {},
                        [&]() {
                          makeOp(expOp,
                                 {dstSlot, panelWork, srcSlot, cI64(M * S),
                                  cI64(M * S)},
                                 {}, expAttrs, expImpl);
                        },
                        [&]() {
                          forLoop(cI64(0), cI64(M), cI64(1),
                                  [&](Value r) { emitOne(r, activeCount); });
                        });
                  }
                  return;
                }

                emitPanelApply(eop, dstSlot, lEnv, S, singleRow);
              };

              // Materialize the owner body in SSA order using supplied slots.
              for (Operation &op : bb.without_terminator()) {
                if (auto width = op.getAttrOfType<IntegerAttr>("dsa.panel_width")) {
                  auto result = op.getResult(0);
                  Value dst = slotAt(&op, 0, b.getF32Type());
                  emitPanelApply(op, dst, scalarEnv, width.getInt(), {});
                  sync("compute");
                  slotEnv[result] = dst;
                  panelFeat[result] = width.getInt();
                  continue;
                }
                auto stripExtent = op.getAttrOfType<IntegerAttr>("dsa.strip_extent");
                bool hasSlot = op.hasAttr("dsa.member_offsets");
                bool tensorCast = hasSlot && isa<arith::ExtFOp, arith::TruncFOp>(op) &&
                                  isa<RankedTensorType>(op.getResult(0).getType());
                bool rowAccess = hasSlot && isa<memref::LoadOp, scf::IfOp>(op);
                if (!stripExtent && !op.hasAttr("dsa.owner_uniform") &&
                    !isa<memref::StoreOp, OrderedSliceRead, OrderedSliceWrite>(op) &&
                    !tensorCast && !rowAccess) {
                  if (hasSlot) {
                    SmallVector<Value> inputs;
                    SmallVector<int64_t> indexed;
                    for (auto [i, operand] : llvm::enumerate(op.getOperands())) {
                      if (operand == rowArg) {
                        indexed.push_back(i);
                        inputs.push_back(rowBase);
                      } else if (ownerScalars.contains(operand))
                        inputs.push_back(slotEnv.lookup(operand));
                      else
                        inputs.push_back(scalarEnv.lookup(operand));
                    }
                    Value result = op.getResult(0);
                    Type type = result.getType();
                    Value dst = slotAt(&op, 0, type.isIndex() ? Type(b.getI64Type())
                                                              : type);
                    emitLocalApply(b, op, dst, cI64(M), false, inputs, indexed);
                    sync("compute");
                    slotEnv[result] = dst;
                    ownerScalars.insert(result);
                    continue;
                  }
                  if (auto ld = dyn_cast<memref::LoadOp>(op)) {
                    if (llvm::all_of(ld.getOperands(),
                                     [&](Value u) { return scalarEnv.count(u); })) {
                      SmallVector<Value> coords, strides;
                      for (auto [ax, cv] : llvm::enumerate(ld.getIndices())) {
                        coords.push_back(scalarEnv.lookup(cv));
                        strides.push_back(
                            cI64(dimAttr(ld.getMemref(), "block.strides", ax)));
                      }
                      scalarEnv[ld.getResult()] = loadAt(
                          makeAddr(scalarEnv.lookup(ld.getMemref()), coords,
                                   strides, 0),
                          cI64(0), ld.getType());
                    }
                    continue;
                  }
                  if (!isa<scf::ForOp, scf::IfOp>(op) &&
                      op.getNumResults() == 1 &&
                      !isa<RankedTensorType>(op.getResult(0).getType()) &&
                      llvm::all_of(op.getOperands(),
                                   [&](Value u) { return scalarEnv.count(u); })) {
                    if (Value sv = lowerScalarExpr(op, scalarEnv))
                      scalarEnv[op.getResult(0)] = sv;
                  }
                  continue;
                }
                if (op.hasAttr("dsa.owner_uniform")) {
                  scalarEnv[op.getResult(0)] = b.create<arith::DivSIOp>(
                      loc, rowBase, scalarEnv.lookup(op.getOperand(1)));
                  continue;
                }
                if (isa<memref::StoreOp>(op)) {
                  auto st = cast<memref::StoreOp>(op);
                  forLoop(cI64(0), activeRows(), cI64(1), [&](Value r) {
                    SmallVector<Value> cs, ss;
                    for (auto [i, v] : llvm::enumerate(st.getIndices())) {
                      cs.push_back(v == rowArg ? Value(b.create<arith::AddIOp>(
                                                     loc, rowBase, r))
                                               : scalarEnv.lookup(v));
                      ss.push_back(
                          cI64(dimAttr(st.getMemref(), "block.strides", i)));
                    }
                    storeAt(makeAddr(st.getMemref(), cs, ss, 0), cI64(0),
                            loadAt(slotEnv.lookup(st.getValue()), r));
                  });
                  continue;
                }
                if (isa<OrderedSliceRead>(op)) {
                  Value qView = op.getOperand(0);
                  int64_t rank = cast<MemRefType>(qView.getType()).getRank();
                  int64_t D = dimAttr(qView, "block.shape", rank - 1);
                  SmallVector<Value> prefix;
                  for (Value c : op.getOperands().drop_front().drop_back())
                    prefix.push_back(scalarEnv.lookup(c));
                  Value dst = slotAt(&op, 0, halfTy);
                  stageRows(op, dst, qView,
                            sliceBasePtr(qView, prefix, rowBase), activeRows(), M, D,
                            rowTail);
                  sync("io");
                  slotEnv[op.getResult(0)] = dst;
                  panelFeat[op.getResult(0)] = panelPitch(D);
                  continue;
                }

                if (tensorCast && isa<arith::ExtFOp>(op)) {
                  Value src = slotEnv.lookup(op.getOperand(0));
                  int64_t F = panelFeat.lookup(op.getOperand(0));
                  Value dst = slotAt(&op, 0, b.getF32Type());
                  widenPanel(dst, src, M * F);
                  sync("compute");
                  slotEnv[op.getResult(0)] = dst;
                  panelFeat[op.getResult(0)] = F;
                  continue;
                }

                if (rowAccess) {
                  Type resTy = op.getResult(0).getType();
                  Type slotTy = resTy.isIndex() ? Type(b.getI64Type()) : resTy;
                  Value dst = slotAt(&op, 0, slotTy);
                  forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                    if (auto sif = dyn_cast<scf::IfOp>(op)) {
                      Value condV = sif.getCondition();
                      Value cond = ownerScalars.contains(condV)
                                       ? loadAt(slotEnv.lookup(condV), r)
                                       : scalarEnv.lookup(condV);
                      ifThenElse(
                          cond, {},
                          [&]() {
                            storeAt(dst, r,
                                    evalScalarBlockForRow(*sif.thenBlock(), r,
                                                          scalarEnv));
                          },
                          [&]() {
                            storeAt(dst, r,
                                    evalScalarBlockForRow(*sif.elseBlock(), r,
                                                          scalarEnv));
                          });
                    } else {
                      llvm::DenseMap<Value, Value> rowEnv = scalarEnv;
                      rowEnv[rowArg] = b.create<arith::AddIOp>(loc, rowBase, r);
                      for (Value os : ownerScalars)
                        rowEnv[os] = loadAt(slotEnv.lookup(os), r);
                      storeAt(dst, r, lowerScalarExpr(op, rowEnv));
                    }
                  });
                  sync("compute");
                  slotEnv[op.getResult(0)] = dst;
                  ownerScalars.insert(op.getResult(0));
                  continue;
                }

                if (tensorCast && isa<arith::TruncFOp>(op)) {
                  Value src = slotEnv.lookup(op.getOperand(0));
                  int64_t F = panelFeat.lookup(op.getOperand(0));
                  Value dst = slotAt(&op, 0, halfTy);
                  narrowPanel(dst, src, M * F);
                  sync("compute");
                  slotEnv[op.getResult(0)] = dst;
                  panelFeat[op.getResult(0)] = F;
                  continue;
                }

                if (isa<OrderedSliceWrite>(op)) {
                  Value src = slotEnv.lookup(op.getOperand(0));
                  int64_t F = panelFeat.lookup(op.getOperand(0));
                  Value yView = op.getOperand(1);
                  SmallVector<Value> cs, ss;
                  int64_t yStride = 0;
                  for (auto [i, v] :
                       llvm::enumerate(op.getOperands().drop_front(2))) {
                    cs.push_back(v == rowArg ? rowBase : scalarEnv.lookup(v));
                    auto stride = dimAttr(yView, "block.strides", i);
                    ss.push_back(cI64(stride));
                    if (v == rowArg)
                      yStride = stride;
                  }
                  Value yPtr = makeAddr(yView, cs, ss, 0);
                  int64_t width = dimAttr(yView, "block.shape", cs.size());
                  if (width != F || rowTail)
                    memcpy2D(yPtr, src, cI64(width), cI64(yStride), cI64(F),
                             b.create<arith::SubIOp>(loc, activeRows(), cI64(1)), "NRAM2GDRAM");
                  else if (op.hasAttr("dsa.panel_contiguous"))
                    memcpy1D(yPtr, src, cI64(M * F), "NRAM2GDRAM");
                  else
                    memcpy2D(yPtr, src, cI64(F), cI64(yStride), cI64(F),
                             cI64(M - 1), "NRAM2GDRAM");
                  continue;
                }

                if (stripExtent) {
                  auto loop = cast<scf::ForOp>(op);
                  int64_t K = stripExtent.getInt();
                  bool hasWindow = op.hasAttr("dsa.window_bounds"),
                       paged = op.hasAttr("dsa.paged_bounds");
                  curLoopHasWindow = hasWindow;
                  windowZeroedStrips.clear();

                  // Initialize all loop-carried slots from initArgs.
                  auto *yieldOp = loop.getBody()->getTerminator();
                  for (unsigned k = 0; k < loop.getNumResults(); ++k) {
                    Value initV = loop.getInitArgs()[k];
                    Value iterV = loop.getRegionIterArgs()[k];
                    Value resV = loop.getResult(k);
                    Value cSlot = slotAt(&op, k, b.getF32Type());
                    if (!isa<RankedTensorType>(resV.getType())) {
                      if (ownerScalars.contains(initV))
                        memcpy1D(cSlot, slotEnv.lookup(initV), cI64(M),
                                 "NRAM2NRAM");
                      else
                        fillVec(cSlot, cI64(M), scalarEnv.lookup(initV));
                      ownerScalars.insert(resV);
                    } else {
                      int64_t F =
                          panelPitch(intentdsl::kir::memberExtent(fn, resV, "block.shape"));
                      if (slotEnv.contains(initV)) {
                        memcpy1D(cSlot, slotEnv.lookup(initV), cI64(M * F),
                                 "NRAM2NRAM");
                      } else {
                        Value sp = intentdsl::dsa::panelSource(initV);
                        if (ownerScalars.contains(sp)) {
                          forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                            fillVec(makeAddr(cSlot, {r}, {cI64(F)}, 1), cI64(F),
                                    loadAt(slotEnv.lookup(sp), r));
                          });
                        } else {
                          fillVec(cSlot, cI64(M * F), scalarEnv.lookup(sp));
                        }
                      }
                      panelFeat[iterV] = F;
                      panelFeat[resV] = F;
                    }
                    slotEnv[iterV] = cSlot;
                    slotEnv[resV] = cSlot;
                  }
                  sync("compute");

                  // Pre-evaluate owner/strip-invariant scalar ops in loop body.
                  llvm::DenseMap<Value, Value> loopScalars = scalarEnv;
                  for (Operation &bop : loop.getBody()->without_terminator()) {
                    if (bop.hasAttr("dsa.member_offsets") ||
                        isa<scf::ForOp, scf::IfOp>(bop))
                      continue;
                    if (bop.getNumResults() == 1 &&
                        !isa<RankedTensorType>(bop.getResult(0).getType()) &&
                        llvm::all_of(bop.getOperands(), [&](Value u) {
                          return loopScalars.count(u);
                        })) {
                      if (Value sv = lowerScalarExpr(bop, loopScalars))
                        loopScalars[bop.getResult(0)] = sv;
                    }
                  }

                  // Check whether every carry update in this loop is identity-padded
                  // past the causal diagonal so strips t0 >= rowBase + M are no-ops.
                  bool canTrimCausal = op.hasAttr("dsa.trim_causal");
                  Value tStart = cI64(0);
                  Value tokLimit =
                      canTrimCausal
                          ? b.create<arith::MinSIOp>(
                                 loc,
                                 b.create<arith::AddIOp>(loc, rowBase, cI64(M)),
                                 cI64(K))
                                .getResult()
                          : cI64(K);

                  Value winMaxLo = cI64(0), winMinHi = cI64(K);
                  if (hasWindow) {
                    auto evalBoundAtRow = [&](Value bnd, Value r) -> Value {
                      if (bnd == rowArg)
                        return b.create<arith::AddIOp>(loc, rowBase, r);
                      if (ownerScalars.contains(bnd))
                        return toI64(loadAt(slotEnv.lookup(bnd), r));
                      return toI64(scalarEnv.lookup(bnd));
                    };
                    auto winScan = forLoopCarry(
                        cI64(0), cI64(M), cI64(1),
                        ValueRange{cI64(K), cI64(0), cI64(0), cI64(K)},
                        [&](Value r, ValueRange wSt) {
                          Value rawLo = evalBoundAtRow(loop.getLowerBound(), r);
                          Value rawHi = evalBoundAtRow(loop.getUpperBound(), r);
                          Value cLo = b.create<arith::MinSIOp>(
                              loc, cI64(K),
                              b.create<arith::MaxSIOp>(loc, cI64(0), rawLo));
                          Value cHi = b.create<arith::MinSIOp>(
                              loc, cI64(K),
                              b.create<arith::MaxSIOp>(loc, cLo, rawHi));
                          storeAt(loBuf, r, cLo);
                          storeAt(hiBuf, r, cHi);
                          Value hasActive = b.create<arith::CmpIOp>(
                              loc, arith::CmpIPredicate::slt, cLo, cHi);
                          Value nMin = b.create<arith::SelectOp>(
                              loc, hasActive,
                              b.create<arith::MinSIOp>(loc, wSt[0], cLo),
                              wSt[0]);
                          Value nMax = b.create<arith::SelectOp>(
                              loc, hasActive,
                              b.create<arith::MaxSIOp>(loc, wSt[1], cHi),
                              wSt[1]);
                          Value nMaxLo =
                              b.create<arith::MaxSIOp>(loc, wSt[2], cLo);
                          Value nMinHi =
                              b.create<arith::MinSIOp>(loc, wSt[3], cHi);
                          b.create<scf::YieldOp>(
                              loc, ValueRange{nMin, nMax, nMaxLo, nMinHi});
                        });
                    sync("all");
                    tStart = b.create<arith::MulIOp>(
                        loc,
                        b.create<arith::DivSIOp>(loc, winScan.getResult(0),
                                                 cI64(S)),
                        cI64(S));
                    tokLimit = b.create<arith::MinSIOp>(
                        loc, tokLimit, winScan.getResult(1));
                    winMaxLo = winScan.getResult(2);
                    winMinHi = winScan.getResult(3);
                  }

                  if (paged) {
                    auto bound = [&](Value v) {
                      return ownerScalars.contains(v)
                                 ? toI64(loadAt(slotEnv.lookup(v), cI64(0)))
                                 : toI64(scalarEnv.lookup(v));
                    };
                    tStart = bound(loop.getLowerBound());
                    tokLimit = bound(loop.getUpperBound());
                  }
                  auto causalLive = [&](Value r, Value t0, Value nt) {
                    return b.create<arith::MinSIOp>(
                        loc,
                        b.create<arith::MaxSIOp>(
                            loc,
                            b.create<arith::SubIOp>(
                                loc,
                                b.create<arith::AddIOp>(
                                    loc,
                                    b.create<arith::AddIOp>(loc, rowBase, r),
                                    cI64(1)),
                                t0),
                            cI64(0)),
                        nt);
                  };

                  forLoop(tStart, tokLimit, cI64(S), [&](Value t0) {
                    curStripT0 = t0;
                    Value nt = b.create<arith::MinSIOp>(
                        loc,
                        b.create<arith::SubIOp>(loc, paged ? tokLimit : cI64(K),
                                                t0),
                        cI64(S));
                    Value fullNt = b.create<arith::CmpIOp>(
                        loc, arith::CmpIPredicate::eq, nt, cI64(S));
                    if (hasWindow) {
                      Value tEnd = b.create<arith::AddIOp>(loc, t0, cI64(S));
                      curFullWinStrip = b.create<arith::AndIOp>(
                          loc, fullNt,
                          b.create<arith::AndIOp>(
                              loc,
                              b.create<arith::CmpIOp>(
                                  loc, arith::CmpIPredicate::sge, t0, winMaxLo),
                              b.create<arith::CmpIOp>(
                                  loc, arith::CmpIPredicate::sle, tEnd,
                                  winMinHi)));
                    } else {
                      curFullWinStrip = fullNt;
                    }
                    Value fullCausalStrip = b.create<arith::AndIOp>(
                        loc, fullNt,
                        b.create<arith::CmpIOp>(
                            loc, arith::CmpIPredicate::sle,
                            b.create<arith::AddIOp>(loc, t0, cI64(S)),
                            b.create<arith::AddIOp>(loc, rowBase, cI64(1))));

                    auto elementAt = [&](Value input, Value row, Value token,
                                         Value member) -> Value {
                      llvm::DenseMap<Value, Value> values = loopScalars;
                      values[rowArg] = b.create<arith::AddIOp>(loc, rowBase, row);
                      values[loop.getInductionVar()] =
                          b.create<arith::AddIOp>(loc, t0, token);
                      auto emit = [&](auto &self, Value value) -> Value {
                        if (Value local = values.lookup(value))
                          return local;
                        if (Value slot = slotEnv.lookup(value)) {
                          Value offset = row;
                          if (int64_t width = panelFeat.lookup(value)) {
                            if (auto *def = value.getDefiningOp();
                                def && isa<OrderedSliceRead>(def) &&
                                def->getBlock() == loop.getBody())
                              offset = token;
                            offset = b.create<arith::AddIOp>(
                                loc, b.create<arith::MulIOp>(loc, offset, cI64(width)),
                                member);
                          } else if (!ownerScalars.contains(value)) {
                            offset = b.create<arith::AddIOp>(
                                loc, b.create<arith::MulIOp>(loc, row, cI64(S)), token);
                          }
                          return values[value] = loadAt(slot, offset);
                        }
                        Operation &producer = *value.getDefiningOp();
                        if (producer.getName().stripDialect() == "lane_splat")
                          return values[value] = self(self, producer.getOperand(0));
                        if (!isa<ShapedType>(value.getType())) {
                          for (Value operand : producer.getOperands())
                            self(self, operand);
                          return values[value] = lowerScalarExpr(producer, values);
                        }
                        IRMapping mapping;
                        for (Value operand : producer.getOperands()) {
                          Value scalar = self(self, operand);
                          if (operand.getType().isIndex())
                            scalar = toIdx(scalar);
                          mapping.map(operand, scalar);
                        }
                        Type element = getElementTypeOrSelf(value);
                        if (isa<arith::ExtFOp>(producer) &&
                            getElementTypeOrSelf(producer.getOperand(0)).isBF16())
                          return values[value] = makeOp(
                              "bf16_scalar", {mapping.lookup(producer.getOperand(0))},
                              {element}, {b.getNamedAttr("mode", b.getStringAttr("widen"))},
                              "bf16-scalar-convert")->getResult(0);
                        auto *scalar = b.clone(producer, mapping);
                        scalar->getResult(0).setType(element);
                        return values[value] = scalar->getResult(0);
                      };
                      return emit(emit, input);
                    };

                    for (Operation &bop : loop.getBody()->without_terminator()) {
                      auto offsets =
                          bop.getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets");
                      auto lowerOperand =
                          bop.getAttrOfType<IntegerAttr>("dsa.interval_lower_operand");
                      auto division = bop.getAttrOfType<IntegerAttr>("dsa.division_rows");
                      bool prefix = bop.hasAttr("dsa.prefix_restricted");
                      bool slice = isa<OrderedSliceRead>(bop);
                      bool transpose = slice && offsets && offsets.size() > 1;
                      bool scalarCompute = offsets && bop.getNumResults() == 1 &&
                                           !bop.getNumRegions() &&
                                           bop.getResult(0).getType().isF32() &&
                                           !isa<OrderedLaneSum>(bop) &&
                                           isMemoryEffectFree(&bop);
                      bool inputsReady = scalarCompute &&
                          llvm::all_of(bop.getOperands(), [&](Value v) {
                            return slotEnv.contains(v) || loopScalars.contains(v);
                          });
                      bool indexRamp = false;
                      if (auto toFloat = dyn_cast<arith::SIToFPOp>(bop);
                          toFloat && scalarCompute) {
                        Value index = toFloat.getIn();
                        if (auto *cast = index.getDefiningOp();
                            isa_and_nonnull<arith::IndexCastOp, arith::IndexCastUIOp>(cast))
                          index = cast->getOperand(0);
                        indexRamp = index == loop.getInductionVar();
                      }

                      if (lowerOperand || division) {
                        Value dst = slotAt(&bop, 0, b.getF32Type());
                        if (division && division.getInt() > 1) {
                          Value members = cI64(division.getInt());
                          forLoop(cI64(0), cI64(M), members, [&](Value r) {
                            auto panel = [&](Value slot) {
                              return makeAddr(slot, {r}, {cI64(S)}, 1);
                            };
                            Value rhs =
                                makeAddr(slotEnv.lookup(bop.getOperand(1)), {r},
                                         {cI64(1)}, 2);
                            makeOp(
                                "vec_div_rn",
                                {panel(dst),
                                 panel(slotEnv.lookup(bop.getOperand(0))), rhs,
                                 slotAt(&bop, 1, b.getF32Type()), members,
                                 cI64(S)},
                                {},
                                {b.getNamedAttr("mode", b.getStringAttr("vg"))},
                                "ieee-div-rn-vg");
                            sync("compute");
                          });
                          slotEnv[bop.getResult(0)] = dst;
                          continue;
                        }
                        forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                          auto ptr = [&](Value buf) {return makeAddr(buf,{r},{cI64(S)},1);};
                          auto scalar = [&](Value v)->Value {
                            if (v == rowArg) return b.create<arith::AddIOp>(loc,rowBase,r);
                            return ownerScalars.contains(v) ? loadAt(slotEnv.lookup(v),r) : loopScalars.lookup(v);
                          };
                          auto d = ptr(dst);
                          if (division) {
                            makeOp("vec_div_rn", {d,ptr(slotEnv.lookup(bop.getOperand(0))),
                                scalar(bop.getOperand(1)),slotAt(&bop,1,b.getF32Type()),cI64(S),cI64(S)},
                                {},{b.getNamedAttr("mode",b.getStringAttr("vs"))},"ieee-div-rn-vs");
                            sync("compute");
                            return;
                          }
                          auto mask = bop.getOperand(0).getDefiningOp<arith::AndIOp>();
                          // Clamp before subtracting: row bounds can be signed
                          // and need not fall inside this token strip.
                          auto endpoint = [&](unsigned side)->Value {
                            auto cmp = mask.getOperand(side).getDefiningOp<arith::CmpIOp>();
                            Value low=b.create<arith::SubIOp>(loc,t0,cI64(1));
                            Value high=b.create<arith::AddIOp>(loc,low,cI64(S));
                            Value end=b.create<arith::MinSIOp>(loc,high,
                                b.create<arith::MaxSIOp>(loc,low,toI64(scalar(cmp.getRhs()))));
                            return b.create<arith::SubIOp>(loc,end,low);
                          };
                          unsigned lower = lowerOperand.getInt();
                          auto begin=endpoint(lower),end=endpoint(1-lower);
                          fillVec(d,cI64(S),scalar(bop.getOperand(2)));
                          sync("compute");
                          ifThen(b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::sgt,end,begin),[&]{
                            auto at=[&](Value v){return makeAddr(v,{begin},{cI64(1)},1);};
                            memcpy1D(at(d),at(ptr(slotEnv.lookup(bop.getOperand(1)))),
                              b.create<arith::SubIOp>(loc,end,begin),"NRAM2NRAM");
                            sync("io");
                          });
                        });
                        slotEnv[bop.getResult(0)] = dst;
                        continue;
                      }
                      if (scalarCompute && !inputsReady && !indexRamp && !prefix) {
                        Value dst = slotAt(&bop, 0, b.getF32Type());
                        bool broadcast = !intentdsl::dsa::ownerValueDependsOn(
                            bop.getResult(0), loop.getInductionVar());
                        forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                          auto emitLane = [&](Value j) {
                            auto env = loopScalars;
                            env[rowArg] = b.create<arith::AddIOp>(loc, rowBase, r);
                            env[loop.getInductionVar()] = b.create<arith::AddIOp>(loc, t0, j);
                            Value idx = b.create<arith::AddIOp>(loc, j,
                                b.create<arith::MulIOp>(loc, r, cI64(S)));
                            auto scalar = [&](auto &self, Value x) -> Value {
                              if (auto val = env.lookup(x)) return val;
                              if (auto slot = slotEnv.lookup(x))
                                return env[x] = loadAt(slot, ownerScalars.contains(x) ? r : idx);
                              auto *producer = x.getDefiningOp();
                              for (Value arg : producer->getOperands()) self(self, arg);
                              return env[x] = lowerScalarExpr(*producer, env);
                            };
                            Value value = scalar(scalar, bop.getResult(0));
                            if (broadcast)
                              fillVec(makeAddr(dst,{idx},{cI64(1)},1),cI64(S),value);
                            else storeAt(dst,idx,value);
                          };
                          if (broadcast) emitLane(cI64(0));
                          else forLoop(cI64(0), cI64(S), cI64(1), emitLane);
                        });
                        sync("all");
                        slotEnv[bop.getResult(0)] = dst;
                        continue;
                      }
                      if (indexRamp) {
                        Value dst = slotAt(&bop, 0, b.getF32Type());
                        if (iotaPanel && K >= 0 && K <= 16777216) {
                          Value t0F = b.create<arith::SIToFPOp>(
                              loc, b.getF32Type(),
                              b.create<arith::TruncIOp>(loc, b.getI32Type(),
                                                        t0));
                          makeOp("vec_scalar",
                                 {dst, iotaPanel, t0F, cI64(M * S)}, {},
                                 {b.getNamedAttr("op",
                                                 b.getStringAttr("add"))});
                          sync("compute");
                        } else {
                          forLoop(cI64(0), cI64(S), cI64(1), [&](Value j) {
                            Value tj = b.create<arith::TruncIOp>(
                                loc, b.getI32Type(),
                                b.create<arith::AddIOp>(loc, t0, j));
                            storeAt(dst, j,
                                    b.create<arith::SIToFPOp>(loc, b.getF32Type(),
                                                              tj));
                          });
                          sync("all");
                          for (Attribute run : buffer.list("broadcast_runs")) {
                            auto range = cast<DenseI64ArrayAttr>(run);
                            auto d = range[0], copyRows = range[1];
                            memcpy1D(makeAddr(dst, {cI64(d)}, {cI64(S)}, 1),
                                     dst, cI64(copyRows * S), "NRAM2NRAM");
                            sync("io");
                          }
                        }
                        slotEnv[bop.getResult(0)] = dst;
                        continue;
                      }

                      if (bop.hasAttr("dsa.panel_paged")) {
                        Value view = bop.getOperand(0);
                        auto coords = bop.getOperands().drop_front();
                        int64_t width = dimAttr(view, "block.shape", 1);
                        int64_t f = dimAttr(view, "block.shape", coords.size());
                        Value dst = slotAt(&bop, 0, halfTy);
                        ifThen(b.create<arith::CmpIOp>(
                                   loc, arith::CmpIPredicate::slt, nt, cI64(S)),
                               [&] {
                                 fillVec(dst, cI64(S * f),
                                         b.create<arith::ConstantOp>(
                                             loc, b.getZeroAttr(halfTy)));
                               });
                        Value end = b.create<arith::AddIOp>(loc, t0, nt);
                        Value first =
                            b.create<arith::DivSIOp>(loc, t0, cI64(width));
                        Value last = b.create<arith::AddIOp>(
                            loc,
                            b.create<arith::DivSIOp>(
                                loc, b.create<arith::SubIOp>(loc, end, cI64(1)),
                                cI64(width)),
                            cI64(1));
                        forLoop(first, last, cI64(1), [&](Value pg) {
                          Value start =
                              b.create<arith::MulIOp>(loc, pg, cI64(width));
                          Value from = b.create<arith::MaxSIOp>(loc, t0, start);
                          Value to = b.create<arith::MinSIOp>(
                              loc, end,
                              b.create<arith::AddIOp>(loc, start, cI64(width)));
                          auto env = loopScalars;
                          env[loop.getInductionVar()] = from;
                          auto eval = [&](auto &self, Value v) -> Value {
                            if (auto found = env.lookup(v))
                              return found;
                            auto def = v.getDefiningOp();
                            for (auto operand : def->getOperands())
                              self(self, operand);
                            return env[v] = lowerScalarExpr(*def, env);
                          };
                          SmallVector<Value> cs, ss;
                          for (auto [i, v] : llvm::enumerate(coords)) {
                            cs.push_back(eval(eval, v));
                            ss.push_back(
                                cI64(dimAttr(view, "block.strides", i)));
                          }
                          auto src = makeAddr(view, cs, ss, 0);
                          auto out = makeAddr(
                              dst, {b.create<arith::SubIOp>(loc, from, t0)},
                              {cI64(f)}, 1);
                          Value len = b.create<arith::SubIOp>(loc, to, from);
                          int64_t stride = dimAttr(view, "block.strides", 1);
                          if (bop.hasAttr("dsa.panel_contiguous"))
                            memcpy1D(out, src,
                                     b.create<arith::MulIOp>(loc, len, cI64(f)),
                                     "GDRAM2NRAM");
                          else
                            memcpy2D(out, src, cI64(f), cI64(f), cI64(stride),
                                     b.create<arith::SubIOp>(loc, len, cI64(1)),
                                     "GDRAM2NRAM");
                        });
                        sync("io");
                        slotEnv[bop.getResult(0)] = dst;
                        panelFeat[bop.getResult(0)] = f;
                        if (transpose) {
                          auto tr = slotAt(&bop, 1, halfTy);
                          makeOp("tile_transpose", {tr, dst, cI64(S), cI64(f)},
                                 {}, {}, "nram-transpose");
                          sync("compute");
                          transposed[bop.getResult(0)] = tr;
                        }
                        continue;
                      }
                      if (slice && !transpose) {
                        Value kView = bop.getOperand(0);
                        int64_t kRank =
                            cast<MemRefType>(kView.getType()).getRank();
                        int64_t kFeat =
                            dimAttr(kView, "block.shape", kRank - 1);
                        SmallVector<Value> prefix;
                        for (Value c : bop.getOperands().drop_front().drop_back())
                          prefix.push_back(loopScalars.lookup(c));
                        Value kSlot = slotAt(&bop, 0, halfTy);
                        Value kPtr = sliceBasePtr(kView, prefix, t0);
                        if (Operation *tailIf = stageRows(
                                bop, kSlot, kView, kPtr, nt, S, kFeat, true)) {
                          if (Operation *addrOp = kPtr.getDefiningOp()) {
                            addrOp->setAttr(
                                "bangc.tile_axes",
                                b.getDenseI64ArrayAttr({kRank - 2}));
                            addrOp->setAttr("bangc.tile_sizes",
                                            b.getDenseI64ArrayAttr({S}));
                            orderedTailGuards.push_back(
                                PendingOrderedTailGuard{tailIf, addrOp});
                          }
                        }
                        sync("io");
                        slotEnv[bop.getResult(0)] = kSlot;
                        panelFeat[bop.getResult(0)] = panelPitch(kFeat);
                        continue;
                      }

                      if (offsets && isa<memref::LoadOp>(bop)) {
                        auto ld = cast<memref::LoadOp>(bop);
                        SmallVector<Value> cs, ss;
                        for (auto [i, v] : llvm::enumerate(ld.getIndices())) {
                          cs.push_back(v == loop.getInductionVar()
                                           ? t0
                                           : loopScalars.lookup(v));
                          ss.push_back(cI64(
                              dimAttr(ld.getMemref(), "block.strides", i)));
                        }
                        Value slot = slotAt(&bop, 0, b.getF32Type());
                        auto ptr = makeAddr(ld.getMemref(), cs, ss, 0);
                        fillVec(slot, cI64(S), cF32(0));
                        if (bop.hasAttr("dsa.panel_contiguous"))
                          memcpy1D(slot, ptr, nt, "GDRAM2NRAM");
                        else
                          memcpy2D(slot, ptr, cI64(1), cI64(1), ss.back(),
                                   b.create<arith::SubIOp>(loc, nt, cI64(1)),
                                   "GDRAM2NRAM");
                        forLoop(cI64(1), cI64(M), cI64(1), [&](Value r) {
                          memcpy1D(makeAddr(slot, {r}, {cI64(S)}, 1), slot,
                                   cI64(S), "NRAM2NRAM");
                        });
                        slotEnv[ld.getResult()] = slot;
                        continue;
                      }
                      if (transpose) {
                        Value vView = bop.getOperand(0);
                        int64_t vRank =
                            cast<MemRefType>(vView.getType()).getRank();
                        int64_t vFeat =
                            dimAttr(vView, "block.shape", vRank - 1);
                        SmallVector<Value> prefix;
                        for (Value c : bop.getOperands().drop_front().drop_back())
                          prefix.push_back(loopScalars.lookup(c));
                        Value vSlot = slotAt(&bop, 0, halfTy);
                        Value vtSlot = slotAt(&bop, 1, halfTy);
                        stageRows(bop, vSlot, vView,
                                  sliceBasePtr(vView, prefix, t0), nt, S, vFeat,
                                  true);
                        sync("io");
                        makeOp("tile_transpose",
                               {vtSlot, vSlot, cI64(S), cI64(panelPitch(vFeat))}, {}, {},
                               "nram-transpose");
                        sync("compute");
                        slotEnv[bop.getResult(0)] = vSlot;
                        transposed[bop.getResult(0)] = vtSlot;
                        panelFeat[bop.getResult(0)] = panelPitch(vFeat);
                        continue;
                      }

                      if (isa<intentdsl::iblock::OrderedLaneSum>(bop)) {
                        Value input = bop.getOperand(0);
                        Value dst = slotAt(&bop, 0, b.getF32Type());
                        bool contracted = false;
                        if (auto mul = input.getDefiningOp<arith::MulFOp>()) {
                          Value lhs = intentdsl::dsa::panelSource(mul.getLhs());
                          Value rhs = intentdsl::dsa::panelSource(mul.getRhs());
                          auto *left = lhs.getDefiningOp(), *right = rhs.getDefiningOp();
                          if (isa_and_nonnull<OrderedSliceRead>(left) &&
                              isa_and_nonnull<OrderedSliceRead>(right)) {
                            if (left->getBlock() == loop.getBody()) {
                              std::swap(lhs, rhs);
                              std::swap(left, right);
                            }
                            int64_t width = panelFeat.lookup(lhs);
                            if (left->getBlock() == &bb &&
                                right->getBlock() == loop.getBody() && width > 0 &&
                                width == panelFeat.lookup(rhs)) {
                              emitPanelProduct(dst, slotEnv.lookup(lhs),
                                               slotEnv.lookup(rhs), width, S, false);
                              contracted = true;
                            }
                          }
                        }
                        if (!contracted) {
                          sync("compute");
                          fillVec(dst, cI64(M * S), cF32(0.0f));
                          sync("compute");
                          int64_t members =
                              bop.getAttrOfType<IntegerAttr>("dsa.panel_width").getInt();
                          emitPanelMemberFold(
                              b, bop.getLoc(), dst, cI64(M), cI64(S), nt,
                              cI64(members), /*readInitial=*/false,
                              [&](Value row, Value token, Value member, Value carry) {
                                return b.create<arith::AddFOp>(
                                    loc, carry, elementAt(input, row, token, member));
                              });
                          sync("all");
                        }
                        slotEnv[bop.getResult(0)] = dst;
                        continue;
                      }

                      if (inputsReady && !prefix) {
                        Value dst = slotAt(&bop, 0, b.getF32Type());
                        emitStripElem(bop, dst, loopScalars, Value{}, nt);
                        sync("compute");
                        slotEnv[bop.getResult(0)] = dst;
                        continue;
                      }

                      if (prefix) {
                        Value dst = slotAt(&bop, 0, b.getF32Type());
                        Value padSrc;
                        if (auto br = dyn_cast<scf::IfOp>(bop))
                          padSrc =
                              br.elseBlock()->getTerminator()->getOperand(0);
                        else
                          padSrc = cast<arith::SelectOp>(bop).getFalseValue();
                        Value padVal = loopScalars.lookup(padSrc);
                        if (!padVal && padSrc.getDefiningOp())
                          padVal = lowerScalarExpr(*padSrc.getDefiningOp(),
                                                   loopScalars);

                        ifThenElse(
                            fullCausalStrip, {},
                            [&]() {
                              Value thenVal;
                              if (auto br = dyn_cast<scf::IfOp>(bop)) {
                                Operation *term = br.thenBlock()->getTerminator();
                                for (Operation &inOp :
                                     br.thenBlock()->without_terminator()) {
                                  bool isYielded =
                                      inOp.getResult(0) == term->getOperand(0);
                                  Value inSlot =
                                      isYielded ? dst
                                                : slotAt(&inOp, 0,
                                                         b.getF32Type());
                                  emitStripElem(inOp, inSlot, loopScalars,
                                                Value{}, cI64(S));
                                  sync("compute");
                                  slotEnv[inOp.getResult(0)] = inSlot;
                                }
                                thenVal = term->getOperand(0);
                              } else {
                                thenVal =
                                    cast<arith::SelectOp>(bop).getTrueValue();
                              }
                              Value srcS = slotEnv.lookup(thenVal);
                              if (srcS != dst) {
                                memcpy1D(dst, srcS, cI64(M * S), "NRAM2NRAM");
                                sync("io");
                              }
                            },
                            [&]() {
                              forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                                Value dRow = makeAddr(dst, {r}, {cI64(S)}, 1);
                                Value live = causalLive(r, t0, nt);
                                ifThenElse(
                                    b.create<arith::CmpIOp>(
                                        loc, arith::CmpIPredicate::sgt, live,
                                        cI64(0)),
                                    {},
                                    [&]() {
                                      Value thenVal;
                                      if (auto br = dyn_cast<scf::IfOp>(bop)) {
                                        for (Operation &inOp :
                                             br.thenBlock()
                                                 ->without_terminator()) {
                                          Value inSlot =
                                              slotAt(&inOp, 0, b.getF32Type());
                                          emitStripElem(inOp, inSlot,
                                                        loopScalars, r, live);
                                          sync("compute");
                                          slotEnv[inOp.getResult(0)] = inSlot;
                                        }
                                        thenVal = br.thenBlock()
                                                      ->getTerminator()
                                                      ->getOperand(0);
                                      } else {
                                        thenVal = cast<arith::SelectOp>(bop)
                                                      .getTrueValue();
                                      }
                                      Value sRow = makeAddr(
                                          slotEnv.lookup(thenVal), {r},
                                          {cI64(S)}, 1);
                                      memcpy1D(dRow, sRow, cI64(S),
                                               "NRAM2NRAM");
                                      sync("io");
                                      ifThen(b.create<arith::CmpIOp>(
                                                 loc, arith::CmpIPredicate::slt,
                                                 live, cI64(S)),
                                             [&]() {
                                               forLoop(live, cI64(S), cI64(1),
                                                       [&](Value j) {
                                                         storeAt(dRow, j,
                                                                 padVal);
                                                       });
                                               sync("all");
                                             });
                                    },
                                    [&]() {
                                      fillVec(dRow, cI64(S), padVal);
                                      sync("compute");
                                    });
                              });
                            });
                        slotEnv[bop.getResult(0)] = dst;
                        causalMaskedStrips.insert(bop.getResult(0));
                        continue;
                      }

                      if (offsets && isa<arith::TruncFOp>(bop)) {
                        Value srcVal = bop.getOperand(0);
                        Value srcSlot = slotEnv.lookup(srcVal);
                        if (hasWindow && !windowZeroedStrips.contains(srcVal) &&
                            !causalMaskedStrips.contains(srcVal)) {
                          ifThen(
                              b.create<arith::XOrIOp>(loc, curFullWinStrip,
                                                      cI1(true)),
                              [&]() {
                                sync("compute");
                                forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                                  Value sRow =
                                      makeAddr(srcSlot, {r}, {cI64(S)}, 1);
                                  Value rLo = b.create<arith::MinSIOp>(
                                      loc, nt,
                                      b.create<arith::MaxSIOp>(
                                          loc, cI64(0),
                                          b.create<arith::SubIOp>(
                                              loc, loadAt(loBuf, r), t0)));
                                  Value rHi = b.create<arith::MinSIOp>(
                                      loc, nt,
                                      b.create<arith::MaxSIOp>(
                                          loc, rLo,
                                          b.create<arith::SubIOp>(
                                              loc, loadAt(hiBuf, r), t0)));
                                  forLoop(cI64(0), rLo, cI64(1), [&](Value j) {
                                    storeAt(sRow, j, cF32(0.0f));
                                  });
                                  forLoop(rHi, cI64(S), cI64(1), [&](Value j) {
                                    storeAt(sRow, j, cF32(0.0f));
                                  });
                                });
                                sync("all");
                              });
                        } else if (!windowZeroedStrips.contains(srcVal) &&
                                   !causalMaskedStrips.contains(srcVal)) {
                          ifThen(b.create<arith::CmpIOp>(
                                     loc, arith::CmpIPredicate::slt, nt,
                                     cI64(S)),
                                 [&]() {
                                   sync("compute");
                                   forLoop(cI64(0), cI64(M), cI64(1),
                                           [&](Value r) {
                                             Value sRow = makeAddr(
                                                 srcSlot, {r}, {cI64(S)}, 1);
                                             forLoop(nt, cI64(S), cI64(1),
                                                     [&](Value j) {
                                                       storeAt(sRow, j,
                                                               cF32(0.0f));
                                                     });
                                           });
                                   sync("all");
                                 });
                        }
                        Value dst = slotAt(&bop, 0, halfTy);
                        narrowPanel(dst, srcSlot, M * S);
                        sync("compute");
                        slotEnv[bop.getResult(0)] = dst;
                        continue;
                      }

                    }

                    // Carry slots survive the strip. Resolve each update from
                    // the SSA yield and the arrays it reads.
                    for (unsigned k = 0; k < loop.getNumResults(); ++k) {
                      Value iter = loop.getRegionIterArgs()[k];
                      if (!isa<RankedTensorType>(iter.getType()))
                        continue;
                      Operation &combine = *yieldOp->getOperand(k).getDefiningOp();
                      unsigned seedArg = combine.getOperand(0) == iter ? 0 : 1;
                      Value term = combine.getOperand(1 - seedArg);
                      Value carry = slotEnv.lookup(iter);
                      int64_t members = intentdsl::kir::memberExtent(fn, iter, "block.shape");
                      int64_t stride = panelFeat.lookup(iter);
                      auto generic = [&] {
                        sync("compute");
                        forLoop(cI64(0), activeRows(), cI64(1), [&](Value row) {
                          Value begin = cI64(0);
                          Value end = nt;
                          if (hasWindow) {
                            begin = b.create<arith::MinSIOp>(
                                loc, nt, b.create<arith::MaxSIOp>(
                                             loc, begin, b.create<arith::SubIOp>(
                                                             loc, loadAt(loBuf, row), t0)));
                            end = b.create<arith::MaxSIOp>(
                                loc, begin, b.create<arith::MinSIOp>(
                                                loc, end, b.create<arith::SubIOp>(
                                                              loc, loadAt(hiBuf, row), t0)));
                          }
                          Value out = makeAddr(carry, {row}, {cI64(stride)}, 1);
                          Value depth = b.create<arith::SubIOp>(loc, end, begin);
                          emitPanelMemberFold(
                              b, combine.getLoc(), out, cI64(1), cI64(stride),
                              cI64(members), depth, /*readInitial=*/true,
                              [&](Value, Value column, Value at, Value seed) {
                                Value token = b.create<arith::AddIOp>(loc, begin, at);
                                Value value = elementAt(term, row, token, column);
                                IRMapping args;
                                args.map(iter, seed);
                                args.map(term, value);
                                auto *scalar = b.clone(combine, args);
                                scalar->getResult(0).setType(b.getF32Type());
                                return scalar->getResult(0);
                              });
                        });
                        sync("all");
                      };

                      Value weights, columns;
                      if (auto mul = term.getDefiningOp<arith::MulFOp>();
                          mul && isa<arith::AddFOp>(combine)) {
                        Value lhs = intentdsl::dsa::panelSource(mul.getLhs());
                        Value rhs = intentdsl::dsa::panelSource(mul.getRhs());
                        if (transposed.contains(lhs))
                          std::swap(lhs, rhs);
                        Value local = slotEnv.lookup(lhs);
                        if (local && !ownerScalars.contains(lhs) && !panelFeat.count(lhs) &&
                            transposed.contains(rhs) && panelFeat.lookup(rhs) == stride &&
                            cast<MemRefType>(local.getType()).getElementType() == halfTy) {
                          weights = local;
                          columns = transposed.lookup(rhs);
                        }
                      }
                      if (!columns) {
                        generic();
                        continue;
                      }

                      auto dense = [&] {
                        emitPanelProduct(carry, weights, columns, S, stride, true);
                      };
                      if (!hasWindow) {
                        dense();
                        continue;
                      }
                      // A zero weight cannot mask a nonfinite token outside
                      // the loop's active interval.
                      auto ok = ifThenElse(
                          curFullWinStrip, {b.getI1Type()},
                          [&] { b.create<scf::YieldOp>(loc, cI1(true)); },
                          [&] {
                            auto *finite = makeOp(
                                "finite_panel",
                                {columns, magScratch, cI64(S * stride),
                                 cI32(halfTy.isF16() ? 0x7c00 : 0x7f80)},
                                {b.getI1Type()}, {}, "finite-panel");
                            b.create<scf::YieldOp>(loc, finite->getResults());
                          },
                          false);
                      ifThenElse(ok.getResult(0), {}, dense, generic);
                    }

                    // Update scalar reduction carries at scf.yield.
                    for (unsigned k = 0; k < loop.getNumResults(); ++k) {
                      if (isa<RankedTensorType>(loop.getResult(k).getType()))
                        continue;
                      Value iterV = loop.getRegionIterArgs()[k];
                      Value carrySlot = slotAt(&op, k, b.getF32Type());
                      Operation *comb = yieldOp->getOperand(k).getDefiningOp();
                      unsigned carryOperand = comb->getOperand(0) == iterV ? 0 : 1;
                      Value stripV = comb->getOperand(1 - carryOperand);
                      Value stripSlot = slotEnv.lookup(stripV);
                      if (!isa<arith::AddFOp, arith::MaxNumFOp>(comb)) {
                        forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                          Value begin = cI64(0), end = nt;
                          if (hasWindow) {
                            begin = b.create<arith::MinSIOp>(
                                loc, nt, b.create<arith::MaxSIOp>(
                                             loc, begin, b.create<arith::SubIOp>(
                                                             loc, loadAt(loBuf, r), t0)));
                            end = b.create<arith::MaxSIOp>(
                                loc, begin, b.create<arith::MinSIOp>(
                                                loc, end, b.create<arith::SubIOp>(
                                                              loc, loadAt(hiBuf, r), t0)));
                          }
                          Value out = makeAddr(carrySlot, {r}, {cI64(1)}, 1);
                          Value src = makeAddr(stripSlot, {r, begin},
                                               {cI64(S), cI64(1)}, 1);
                          emitPanelReduction(
                              b, *comb, out, reduceScratch, src, cI64(1), cI64(S),
                              b.create<arith::SubIOp>(loc, end, begin),
                              loadAt(carrySlot, r), carryOperand);
                        });
                        sync("all");
                        continue;
                      }
                      bool isMax = isa<arith::MaxNumFOp>(comb);
                      bool masked = causalMaskedStrips.contains(stripV);
                      bool zeroed = windowZeroedStrips.contains(stripV);
                      Value padId =
                          isMax ? cF32(-std::numeric_limits<float>::infinity())
                                : cF32(0.0f);
                      auto emitPanelReduce = [&](Value redSrc) {
                        emitPanelReduction(b, *comb, panelRedOut, panelWork,
                                           redSrc, cI64(M), cI64(S), cI64(S));
                        if (!isMax) {
                          makeOp("vec_binary",
                                 {carrySlot, carrySlot, panelRedOut, cI64(M)},
                                 {},
                                 {b.getNamedAttr("op",
                                                 b.getStringAttr("add"))});
                          sync("compute");
                        } else {
                          sync("compute");
                          forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                            Value cur = loadAt(carrySlot, r);
                            Value blk = loadAt(panelRedOut, r);
                            Value nxt =
                                makeOp("scalar_math", {cur, blk},
                                       {b.getF32Type()},
                                       {b.getNamedAttr(
                                           "op", b.getStringAttr("max_num"))})
                                    ->getResult(0);
                            storeAt(carrySlot, r, nxt);
                          });
                          sync("all");
                        }
                      };

                      if ((M % 32 == 0) && (S % 32 == 0)) {
                        if (!isMax && ((hasWindow && zeroed && !masked) ||
                                       (!hasWindow && masked))) {
                          emitPanelReduce(stripSlot);
                        } else if (hasWindow) {
                          Value fullRed =
                              masked ? b.create<arith::AndIOp>(
                                           loc, curFullWinStrip,
                                           fullCausalStrip)
                                           .getResult()
                                     : curFullWinStrip;
                          ifThenElse(
                              fullRed, {},
                              [&]() { emitPanelReduce(stripSlot); },
                              [&]() {
                                memcpy1D(panelScratch2, stripSlot, cI64(M * S),
                                         "NRAM2NRAM");
                                sync("io");
                                forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                                  Value rLo = b.create<arith::MinSIOp>(
                                      loc, nt,
                                      b.create<arith::MaxSIOp>(
                                          loc, cI64(0),
                                          b.create<arith::SubIOp>(
                                              loc, loadAt(loBuf, r), t0)));
                                  Value hiLim =
                                      masked ? causalLive(r, t0, nt) : nt;
                                  Value rHi = b.create<arith::MinSIOp>(
                                      loc, hiLim,
                                      b.create<arith::MaxSIOp>(
                                          loc, rLo,
                                          b.create<arith::SubIOp>(
                                              loc, loadAt(hiBuf, r), t0)));
                                  Value pRow = makeAddr(panelScratch2, {r},
                                                        {cI64(S)}, 1);
                                  forLoop(cI64(0), rLo, cI64(1), [&](Value j) {
                                    storeAt(pRow, j, padId);
                                  });
                                  forLoop(rHi, cI64(S), cI64(1), [&](Value j) {
                                    storeAt(pRow, j, padId);
                                  });
                                });
                                sync("all");
                                emitPanelReduce(panelScratch2);
                              });
                        } else {
                          Value fullRed =
                              masked ? fullCausalStrip : curFullWinStrip;
                          ifThenElse(
                              fullRed, {},
                              [&]() { emitPanelReduce(stripSlot); },
                              [&]() {
                                memcpy1D(panelScratch2, stripSlot, cI64(M * S),
                                         "NRAM2NRAM");
                                sync("io");
                                forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                                  Value cnt =
                                      masked ? causalLive(r, t0, nt) : nt;
                                  Value pRow = makeAddr(panelScratch2, {r},
                                                        {cI64(S)}, 1);
                                  forLoop(cnt, cI64(S), cI64(1), [&](Value j) {
                                    storeAt(pRow, j, padId);
                                  });
                                });
                                sync("all");
                                emitPanelReduce(panelScratch2);
                              });
                        }
                        continue;
                      }

                      if (hasWindow) {
                        Value padId = isMax
                                          ? cF32(-std::numeric_limits<float>::infinity())
                                          : cF32(0.0f);
                        forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                          Value rLo = b.create<arith::MinSIOp>(
                              loc, nt,
                              b.create<arith::MaxSIOp>(
                                  loc, cI64(0),
                                  b.create<arith::SubIOp>(
                                      loc, loadAt(loBuf, r), t0)));
                          Value hiLim = masked ? causalLive(r, t0, nt) : nt;
                          Value rHi = b.create<arith::MinSIOp>(
                              loc, hiLim,
                              b.create<arith::MaxSIOp>(
                                  loc, rLo,
                                  b.create<arith::SubIOp>(
                                      loc, loadAt(hiBuf, r), t0)));
                          Value cnt = b.create<arith::SubIOp>(loc, rHi, rLo);
                          ifThen(
                              b.create<arith::CmpIOp>(
                                  loc, arith::CmpIPredicate::sgt, cnt, cI64(0)),
                              [&]() {
                                Value sRow =
                                    makeAddr(stripSlot, {r}, {cI64(S)}, 1);
                                Value redIn = sRow;
                                if (isMax || !zeroed || masked) {
                                  memcpy1D(convTmp, sRow, cI64(S), "NRAM2NRAM");
                                  sync("io");
                                  forLoop(cI64(0), rLo, cI64(1), [&](Value j) {
                                    storeAt(convTmp, j, padId);
                                  });
                                  forLoop(rHi, cI64(S), cI64(1), [&](Value j) {
                                    storeAt(convTmp, j, padId);
                                  });
                                  sync("compute");
                                  redIn = convTmp;
                                }
                                emitPanelReduction(b, *comb, scalarOutBuf,
                                                   reduceScratch, redIn, cI64(1),
                                                   cI64(S), cI64(S));
                                Value cur = loadAt(carrySlot, r);
                                Value blk = loadAt(scalarOutBuf, cI64(0));
                                Value nxt =
                                    isMax
                                        ? makeOp("scalar_math", {cur, blk},
                                                 {b.getF32Type()},
                                                 {b.getNamedAttr(
                                                     "op", b.getStringAttr(
                                                               "max_num"))})
                                              ->getResult(0)
                                        : b.create<arith::AddFOp>(loc, cur, blk)
                                              .getResult();
                                storeAt(carrySlot, r, nxt);
                              });
                        });
                      } else {
                        forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
                          Value cnt = masked ? causalLive(r, t0, nt) : nt;
                          ifThen(
                              b.create<arith::CmpIOp>(
                                  loc, arith::CmpIPredicate::sgt, cnt, cI64(0)),
                              [&]() {
                                Value sRow =
                                    makeAddr(stripSlot, {r}, {cI64(S)}, 1);
                                emitPanelReduction(b, *comb, scalarOutBuf,
                                                   reduceScratch, sRow, cI64(1),
                                                   cI64(S), cnt);
                                Value cur = loadAt(carrySlot, r);
                                Value blk = loadAt(scalarOutBuf, cI64(0));
                                Value nxt =
                                    isMax
                                        ? makeOp("scalar_math", {cur, blk},
                                                 {b.getF32Type()},
                                                 {b.getNamedAttr(
                                                     "op", b.getStringAttr(
                                                               "max_num"))})
                                              ->getResult(0)
                                        : b.create<arith::AddFOp>(loc, cur, blk)
                                              .getResult();
                                storeAt(carrySlot, r, nxt);
                              });
                        });
                      }
                    }
                  });
                  curLoopHasWindow = false;
                  continue;
                }
              }
            });
      });
    });
    return success();
  }

  // Lower multi-owner packed stream recurrence (dsa.owner_pack > 1).
  LogicalResult lowerPackedStreams(int64_t pack) {
    auto &bb = space.getRegion(0).front();
    int64_t tile = space.getAttrOfType<IntegerAttr>("block.owner_tile").getInt();
    int64_t owners = space.getAttrOfType<IntegerAttr>("block.owners").getInt();

    Value innerOwner = bb.getArguments().back();
    auto panel = space.getAttrOfType<DenseI64ArrayAttr>("dsa.packed_panel");
    int64_t K = panel[0], steps = panel[1], chunkSteps = panel[2];
    Value storage = buffer("members");
    Value streambuf = buffer("streams");
    Value deferred = buffer("deferred");
    Value workBuf = buffer("work");
    Value scalarOutBuf = buffer("scalar");

    auto isPackedVal = [&](Value v) {
      return intentdsl::dsa::ownerValueDependsOn(v, innerOwner);
    };

    int64_t stepTile =
        space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch")[1];
    auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
    forLoop(symTaskId, symGrid, symTaskDim, [&](Value job) {
      forLoop(cI64(0), cI64(stepTile), cI64(pack), [&](Value sub) {
        Value ownerBase = b.create<arith::AddIOp>(
            loc, b.create<arith::MulIOp>(loc, job, cI64(stepTile)), sub);
        ifThen(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                       ownerBase, cI64(owners)),
               [&]() {
                 llvm::DenseMap<Value, Value> env;
                 for (Value arg : fn.getArguments())
                   env[arg] = arg;
                 int64_t pitch = 1;
                 for (int i = axes.size() - 1; i >= 0; --i) {
                   int64_t ext = std::max<int64_t>(
                       1, dimAttr(space.getOperand(i), "block.shape", axes[i]));
                   Value coord = b.create<arith::RemSIOp>(
                       loc, b.create<arith::DivSIOp>(loc, ownerBase, cI64(pitch)),
                       cI64(ext));
                   env[bb.getArgument(i)] = coord;
                   pitch *= ext;
                 }

                 auto emitStreamTransfers = [&](scf::ForOp loop, bool publish,
                                                llvm::DenseMap<Operation *, Value> &sPtrs) {
                   for (auto &access : *loop.getBody()) {
                     auto d = access.getAttrOfType<DenseI64ArrayAttr>("dsa.stream");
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
                       coords.insert(
                           coords.begin() +
                               access.getAttrOfType<IntegerAttr>("axis").getInt(),
                           Value{});
                     } else {
                       llvm::append_range(coords, l ? l.getIndices() : w.getIndices());
                     }
                     Type elemTy = cast<MemRefType>(view.getType()).getElementType();
                     if (!publish)
                       sPtrs[&access] = nramPtr(streambuf, cI64(d[0]), elemTy);
                     if (bool(w) != publish)
                       continue;
                     Value local = sPtrs.lookup(&access);
                     SmallVector<Value> addrC, addrS;
                     for (auto [ax, cv] : llvm::enumerate(coords)) {
                       if (cv && int64_t(ax) != d[1]) {
                         addrC.push_back(env.lookup(cv));
                         addrS.push_back(cI64(dimAttr(view, "block.strides", ax)));
                       }
                     }
                     Value gPtr = makeAddr(view, addrC, addrS, 0);
                     int64_t width = d[3];
                     int64_t stepStride = dimAttr(view, "block.strides", d[1]);
                     if (auto binding = access.getAttrOfType<DictionaryAttr>(
                             "dsa.access_binding");
                         binding && binding.contains("linear_stream")) {
                       memcpy1D(publish ? gPtr : local, publish ? local : gPtr,
                                cI64(d[2] * width),
                                publish ? "NRAM2GDRAM" : "GDRAM2NRAM");
                     } else {
                       memcpy2D(publish ? gPtr : local, publish ? local : gPtr,
                                cI64(width),
                                cI64(publish ? stepStride : width),
                                cI64(publish ? width : stepStride),
                                cI64(d[2] - 1),
                                publish ? "NRAM2GDRAM" : "GDRAM2NRAM");
                     }
                   }
                 };

                 // Top-level instructions in bb.
                 for (auto &op : bb.without_terminator()) {
                   StringRef sn = op.getName().stripDialect();
                   if (auto loop = dyn_cast<scf::ForOp>(op)) {
                     llvm::DenseMap<Operation *, Value> streamPtrs;
                     emitStreamTransfers(loop, false, streamPtrs);
                     sync("io");

                     // Bind carried member slots.
                     SmallVector<Value> carryTemps;
                     unsigned offPos = 0;
                     auto loopOffs =
                         op.getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets");
                     for (auto [initV, iterA, resV] :
                          llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs(),
                                    loop.getResults())) {
                       Type et = cast<RankedTensorType>(resV.getType()).getElementType();
                       int64_t elems = (isPackedVal(resV) ? pack : 1) * K;
                       Value dstSlot = nramPtr(storage, cI64(loopOffs[offPos++]), et);
                       Value tmpSlot = nramPtr(storage, cI64(loopOffs[offPos++]), et);
                       if (isPackedVal(resV) && !isPackedVal(initV)) {
                         for (int64_t pIdx = 0; pIdx < pack; ++pIdx)
                           memcpy1D(makeAddr(dstSlot, {cI64(pIdx)}, {cI64(K)}, 1),
                                    env.lookup(initV), cI64(K), "NRAM2NRAM");
                         sync("io");
                       } else {
                         memcpy1D(dstSlot, env.lookup(initV), cI64(elems),
                                  "NRAM2NRAM");
                         sync("io");
                       }
                       env[resV] = dstSlot;
                       env[iterA] = dstSlot;
                       carryTemps.push_back(tmpSlot);
                     }

                     auto splat =
                         llvm::find_if(*loop.getBody(), [](Operation &op) {
                           return op.hasAttr("dsa.prebroadcast");
                         });
                     Operation *preBcastSplat =
                         splat == loop.getBody()->end() ? nullptr : &*splat;
                     Operation *preBcastLoad =
                         preBcastSplat
                             ? preBcastSplat->getOperand(0).getDefiningOp()
                             : nullptr;
                     StringRef loopImpl =
                         op.hasAttr("dsa.vector_mode")
                             ? op.getAttrOfType<StringAttr>("dsa.vector_mode")
                                   .getValue()
                             : StringRef();

                     forLoop(cI64(0), cI64(steps), cI64(chunkSteps), [&](Value w0) {
                       Value curSteps = b.create<arith::MinSIOp>(
                           loc, b.create<arith::SubIOp>(loc, cI64(steps), w0),
                           cI64(chunkSteps));
                       Value curRows =
                           b.create<arith::MulIOp>(loc, curSteps, cI64(pack));
                       if (preBcastSplat) {
                         Value vSrc = makeAddr(streamPtrs.lookup(preBcastLoad),
                                               {w0}, {cI64(pack)}, 1);
                         Value tmpArea =
                             makeAddr(deferred, {w0}, {cI64(pack * K)}, 1);
                         memcpy1D(tmpArea, vSrc, curRows, "NRAM2NRAM");
                         for (int64_t d = 1; d < K; d *= 2) {
                           Value chunkElems =
                               b.create<arith::MulIOp>(loc, curRows, cI64(d));
                           Value dstDup = makeAddr(tmpArea, {chunkElems},
                                                   {cI64(1)}, 1);
                           memcpy1D(dstDup, tmpArea, chunkElems, "NRAM2NRAM");
                         }
                         sync("io");
                         makeOp("tile_transpose",
                                {workBuf, tmpArea, cI64(K), curRows}, {}, {},
                                "nram-transpose");
                         sync("compute");
                       }

                       forLoop(cI64(0), curSteps, cI64(1), [&](Value localT) {
                         Value iv = b.create<arith::AddIOp>(loc, w0, localT);
                         env[loop.getInductionVar()] = iv;

                         for (auto &bop : loop.getBody()->without_terminator()) {
                           StringRef bsn = bop.getName().stripDialect();
                           StringRef bfn = bop.getName().getStringRef();
                           StringRef bImpl =
                               bop.hasAttr("dsa.vector_mode")
                                   ? bop.getAttrOfType<StringAttr>(
                                            "dsa.vector_mode")
                                         .getValue()
                                   : StringRef();
                           if (isa<memref::StoreOp>(bop)) {
                             if (bImpl == "deferred-row-reduction")
                               continue;
                             Value sBuf = streamPtrs.lookup(&bop);
                             forLoop(cI64(0), cI64(pack), cI64(1), [&](Value pIdx) {
                               Value idx = b.create<arith::AddIOp>(
                                   loc, b.create<arith::MulIOp>(loc, iv, cI64(pack)),
                                   pIdx);
                               storeAt(sBuf, idx, loadAt(env.lookup(bop.getOperand(0)), pIdx));
                             });
                             continue;
                           }
                           if (auto ld = dyn_cast<memref::LoadOp>(bop)) {
                             auto sd = bop.getAttrOfType<DenseI64ArrayAttr>("dsa.stream");
                             Value sBuf = streamPtrs.lookup(&bop);
                             if (sd[4] == 1)
                               env[bop.getResult(0)] = loadAt(sBuf, iv);
                             else
                               env[bop.getResult(0)] =
                                   makeAddr(sBuf, {iv}, {cI64(pack)}, 1);
                             continue;
                           }
                           if (bsn == "lane_sum") {
                             if (bImpl == "deferred-row-reduction")
                               continue;
                             makeOp("row_reduce",
                                    {scalarOutBuf, workBuf,
                                     env.lookup(bop.getOperand(0)), cI64(pack),
                                     cI64(K), cI64(K)},
                                    {},
                                    {b.getNamedAttr("algebra",
                                                    b.getStringAttr("sum"))},
                                    "row-reduce");
                             env[bop.getResult(0)] = scalarOutBuf;
                             continue;
                           }
                           if (bop.getNumResults() == 1 &&
                               isa<RankedTensorType>(bop.getResult(0).getType())) {
                             Value resV = bop.getResult(0);
                             if (&bop == preBcastSplat) {
                               env[resV] =
                                   makeAddr(workBuf, {localT}, {cI64(pack * K)}, 1);
                               continue;
                             }
                             if (bImpl == "broadcast-multiplier") {
                               env[resV] = env.lookup(bop.getOperand(0));
                               continue;
                             }
                             if (bImpl == "stream-view") {
                               env[resV] = makeAddr(streamPtrs.lookup(&bop),
                                                    {iv}, {cI64(K)}, 1);
                               continue;
                             }
                             Value local =
                                 bImpl == "deferred-row-reduction"
                                     ? makeAddr(deferred, {iv}, {cI64(pack * K)}, 1)
                                     : nramPtr(storage,
                                               cI64(bop.getAttrOfType<DenseI64ArrayAttr>(
                                                   "dsa.member_offsets")[0]),
                                               b.getF32Type());
                             env[resV] = local;
                             if (bsn == "slice_read") {
                               memcpy1D(local,
                                        makeAddr(streamPtrs.lookup(&bop), {iv},
                                                 {cI64(K)}, 1),
                                        cI64(K), "NRAM2NRAM");
                             } else if (bsn == "lane_splat") {
                               Value scIn = env.lookup(bop.getOperand(0));
                               if (isa<MemRefType>(scIn.getType())) {
                                 forLoop(cI64(0), cI64(pack), cI64(1),
                                         [&](Value pIdx) {
                                           Value dstP = makeAddr(local, {pIdx},
                                                                 {cI64(K)}, 1);
                                           fillVec(dstP, cI64(K),
                                                   loadAt(scIn, pIdx));
                                         });
                               } else {
                                 int64_t elems =
                                     (isPackedVal(resV) ? pack : 1) * K;
                                 fillVec(local, cI64(elems), scIn);
                               }
                             } else {
                               StringRef vOp = bfn == "arith.addf"   ? "add"
                                               : bfn == "arith.subf" ? "sub"
                                                                     : "mul";
                               auto isSplat = [&](unsigned idx) {
                                 auto *def = bop.getOperand(idx).getDefiningOp();
                                 auto tag =
                                     def ? def->getAttrOfType<StringAttr>(
                                               "dsa.vector_mode")
                                         : StringAttr();
                                 return tag &&
                                        tag.getValue() ==
                                            "broadcast-multiplier";
                               };
                               bool p0 = isPackedVal(bop.getOperand(0));
                               bool p1 = isPackedVal(bop.getOperand(1));
                               int64_t elems = ((p0 || p1) ? pack : 1) * K;
                               Value v0 = env.lookup(bop.getOperand(0));
                               Value v1 = env.lookup(bop.getOperand(1));
                               if (vOp == "mul" && isSplat(0) && isSplat(1)) {
                                 fillVec(local, cI64(elems),
                                         b.create<arith::MulFOp>(loc, v0, v1));
                               } else if (vOp == "mul" && (isSplat(0) || isSplat(1))) {
                                 makeOp("vec_scalar",
                                        {local, isSplat(0) ? v1 : v0,
                                         isSplat(0) ? v0 : v1, cI64(elems)},
                                        {},
                                        {b.getNamedAttr("op",
                                                        b.getStringAttr("mul"))});
                               } else if (vOp == "mul" && (p0 != p1)) {
                                 makeOp("cycle_mul",
                                        {local, p0 ? v0 : v1, p0 ? v1 : v0,
                                         cI64(pack * K), cI64(K)},
                                        {}, {}, "cycle-mul");
                               } else {
                                 makeOp("vec_binary",
                                        {local, v0, v1, cI64(elems)}, {},
                                        {b.getNamedAttr("op",
                                                        b.getStringAttr(vOp))});
                               }
                             }
                             continue;
                           }
                           if (Value sv = lowerScalarExpr(bop, env))
                             env[bop.getResult(0)] = sv;
                         }

                         if (loopImpl == "single-carry") {
                           Value yv =
                               loop.getBody()->getTerminator()->getOperand(0);
                           int64_t elems =
                               (isPackedVal(loop.getResult(0)) ? pack : 1) * K;
                           memcpy1D(env.lookup(loop.getResult(0)),
                                    env.lookup(yv), cI64(elems), "NRAM2NRAM");
                         } else {
                           for (auto [yv, tmp] : llvm::zip(
                                    loop.getBody()->getTerminator()->getOperands(),
                                    carryTemps)) {
                             int64_t elems = (isPackedVal(yv) ? pack : 1) * K;
                             memcpy1D(tmp, env.lookup(yv), cI64(elems),
                                      "NRAM2NRAM");
                           }
                           for (auto [rv, tmp] :
                                llvm::zip(loop.getResults(), carryTemps)) {
                             int64_t elems = (isPackedVal(rv) ? pack : 1) * K;
                             memcpy1D(env.lookup(rv), tmp, cI64(elems),
                                      "NRAM2NRAM");
                           }
                         }
                       });
                     });

                     if (deferred) {
                       Operation *defStore = nullptr;
                       for (auto &bop : *loop.getBody()) {
                         auto bTag =
                             bop.getAttrOfType<StringAttr>("dsa.vector_mode");
                         if (isa<memref::StoreOp>(bop) && bTag &&
                             bTag.getValue() == "deferred-row-reduction")
                           defStore = &bop;
                       }
                       Value outStream = streamPtrs.lookup(defStore);
                       sync("compute");
                       forLoop(cI64(0), cI64(steps), cI64(chunkSteps),
                               [&](Value w0) {
                                 Value curSteps = b.create<arith::MinSIOp>(
                                     loc,
                                     b.create<arith::SubIOp>(loc, cI64(steps), w0),
                                     cI64(chunkSteps));
                                 Value curRows = b.create<arith::MulIOp>(
                                     loc, curSteps, cI64(pack));
                                 Value srcChunk = makeAddr(deferred, {w0},
                                                           {cI64(pack * K)}, 1);
                                 Value dstChunk =
                                     makeAddr(outStream, {w0}, {cI64(pack)}, 1);
                                 makeOp("tile_transpose",
                                        {workBuf, srcChunk, curRows, cI64(K)},
                                        {}, {}, "nram-transpose");
                                 makeOp("sumpool",
                                        {dstChunk, workBuf, curRows, cI64(K)},
                                        {}, {}, "nram-sumpool");
                               });
                       sync("compute");
                     }
                     emitStreamTransfers(loop, true, streamPtrs);
                     continue;
                   }

                   if (sn == "slice_write") {
                     Value vec = env.lookup(op.getOperand(0));
                     Value view = op.getOperand(1);
                     int64_t sAxis =
                         op.getAttrOfType<IntegerAttr>("axis").getInt();
                     SmallVector<Value> addrC, addrS;
                     unsigned pos = 0;
                     for (Value cv : op.getOperands().drop_front(2)) {
                       if (int64_t(pos) == sAxis)
                         ++pos;
                       addrC.push_back(env.lookup(cv));
                       addrS.push_back(
                           cI64(dimAttr(view, "block.strides", pos)));
                       ++pos;
                     }
                     Value gPtr = makeAddr(view, addrC, addrS, 0);
                     int64_t kStride = dimAttr(view, "block.strides", sAxis);
                     sync("compute");
                     makeOp("tile_transpose", {workBuf, vec, cI64(pack), cI64(K)},
                            {}, {}, "nram-transpose");
                     sync("compute");
                     memcpy2D(gPtr, workBuf, cI64(pack), cI64(kStride),
                              cI64(pack), cI64(K - 1), "NRAM2GDRAM");
                     continue;
                   }

                   if (op.getNumResults() == 1 &&
                       isa<RankedTensorType>(op.getResult(0).getType())) {
                     Value resV = op.getResult(0);
                     int64_t elems = (isPackedVal(resV) ? pack : 1) * K;
                     Value local = nramPtr(
                         storage,
                         cI64(op.getAttrOfType<DenseI64ArrayAttr>(
                             "dsa.member_offsets")[0]),
                         b.getF32Type());
                     env[resV] = local;
                     if (sn == "lane_splat")
                       fillVec(local, cI64(elems), env.lookup(op.getOperand(0)));
                     continue;
                   }
                   if (Value sv = lowerScalarExpr(op, env))
                     env[op.getResult(0)] = sv;
                 }
               });
      });
    });
    return success();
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
    int64_t selectWidth = 0;
    Value rowCacheView, rowCacheRaw, rowCacheF32;
    int64_t rowCacheLen = 0;
    SmallVector<Value, 4> rowCacheOuter;
    llvm::DenseMap<Value, Value> env;
    llvm::DenseMap<Operation *, Value> streams;
  };

  bool tryEmitVectorStreamLoop(scf::ForOp loop, GeneralState &st) {
    if (!st.vecPool || !loop->hasAttr("dsa.vector_stream"))
      return false;

    auto tile = loop->getAttrOfType<DenseI64ArrayAttr>("dsa.stream_tile");
    int64_t N = tile[0], chunk = tile[1];
    bool isRed = loop.getNumResults() == 1;
    Block &body = *loop.getBody();
    auto *yieldOp = body.getTerminator();
    Operation *redComb =
        isRed ? yieldOp->getOperand(0).getDefiningOp() : nullptr;

    auto workSlot = [&](Operation &site, Type elem, bool mask = false) {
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
        b.getStringAttr("reduce_cached_row")) {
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
            makeOp("vec_cast", {dst, src, curLanes}, {},
                   {b.getNamedAttr("kind", b.getStringAttr("f16_to_f32"))});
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
            makeOp("vec_cast", {dst, src, curLanes}, {},
                   {b.getNamedAttr("kind", b.getStringAttr("f32_to_f16"))});
          vecEnv[bop.getResult(0)] = dst;
          return;
        }
        if (bop.getAttr("dsa.cached_access") == b.getStringAttr("reuse_shift"))
          return;
        if (bop.getAttr("dsa.cached_access") == b.getStringAttr("reuse_exp")) {
          vecEnv[bop.getResult(0)] =
              makeAddr(st.rowCacheF32, {c0}, {cI64(1)}, 1);
          return;
        }
        if (fnName == "math.exp" || fnName == "math.exp2") {
          bool isExp2 = fnName == "math.exp2";
          bool afn = compilerinfra::hasFastMath(&bop, arith::FastMathFlags::afn,
                                                profile.numerical);
          Value dst =
              bop.getAttr("dsa.cached_access") == b.getStringAttr("write_exp")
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
          vecEnv[sel.getResult()] =
              emitBitSelect(bop, maskEnv.lookup(sel.getCondition()),
                            sel.getTrueValue(), sel.getFalseValue());
          return;
        }
        StringRef opKind = fnName == "arith.addf"   ? "add"
                           : fnName == "arith.subf" ? "sub"
                                                    : "mul";
        Value u0 = bop.getOperand(0), u1 = bop.getOperand(1);
        bool v0 = vecEnv.contains(u0), v1 = vecEnv.contains(u1);
        Value dst = workSlot(bop, b.getF32Type());
        if (v0 && v1) {
          makeOp("vec_binary",
                 {dst, vecEnv.lookup(u0), vecEnv.lookup(u1), curLanes}, {},
                 {b.getNamedAttr("op", b.getStringAttr(opKind))});
        } else if (v0) {
          makeOp("vec_scalar",
                 {dst, vecEnv.lookup(u0), scEnv.lookup(u1), curLanes}, {},
                 {b.getNamedAttr("op", b.getStringAttr(opKind))});
        } else if (opKind == "sub") {
          makeOp("vec_scalar",
                 {dst, vecEnv.lookup(u1), cF32(-1.0f), curLanes}, {},
                 {b.getNamedAttr("op", b.getStringAttr("mul"))});
          makeOp("vec_scalar", {dst, dst, scEnv.lookup(u0), curLanes}, {},
                 {b.getNamedAttr("op", b.getStringAttr("add"))});
        } else {
          makeOp("vec_scalar",
                 {dst, vecEnv.lookup(u1), scEnv.lookup(u0), curLanes}, {},
                 {b.getNamedAttr("op", b.getStringAttr(opKind))});
        }
        vecEnv[bop.getResult(0)] = dst;
      };

      for (Operation &bop : body.without_terminator()) {
        if (&bop == redComb || isa<arith::CmpIOp>(bop))
          continue;
        if (auto ld = dyn_cast<memref::LoadOp>(bop)) {
          if (ld->getAttr("dsa.cached_access") ==
              b.getStringAttr("read_cached_row")) {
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
          Value dst = workSlot(bop, ld.getType());
          memcpy1D(dst,
                   streamChunkGlobalPtr(ld.getMemref(), ld.getIndices(), c0),
                   curLanes, "GDRAM2NRAM");
          sync("io");
          vecEnv[ld.getResult()] = dst;
          continue;
        }
        if (auto stOp = dyn_cast<memref::StoreOp>(bop)) {
          Value src = vecEnv.lookup(stOp.getValue());
          sync("compute");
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

    if (isRed) {
      Value initVal = st.env.lookup(loop.getInitArgs()[0]);
      bool isMax = isa<arith::MaxNumFOp>(redComb);
      Value iterV = loop.getRegionIterArgs()[0];
      Value rhs = redComb->getOperand(0) == iterV ? redComb->getOperand(1)
                                                  : redComb->getOperand(0);
      auto cLoop = forLoopCarry(
          cI64(0), cI64(N), cI64(chunk), ValueRange{initVal},
          [&](Value c0, ValueRange cIter) {
            Value curLanes = b.create<arith::MinSIOp>(
                loc, b.create<arith::SubIOp>(loc, cI64(N), c0), cI64(chunk));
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
    if (loop->getAttr("dsa.cached_access") == b.getStringAttr("publish_exp"))
      sync("compute");
    return true;
  }

  void emitGeneralStreamTransfers(scf::ForOp loop, bool publish,
                                  GeneralState &st) {
    for (auto &access : *loop.getBody()) {
      auto d = access.getAttrOfType<DenseI64ArrayAttr>("dsa.stream");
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
        Value local = nramPtr(st.streambuf, cI64(d[0]), elemTy);
        st.streams[&access] = local;
      }
      if (bool(w) != publish)
        continue;
      Value local = st.streams.lookup(&access);
      auto accTag = access.getAttrOfType<StringAttr>("dsa.vector_mode");
      if (w && accTag && accTag.getValue() == "deferred-row-reduction") {
        int64_t k = memberExtent(w.getValue().getDefiningOp()->getOperand(0));
        Value transDst = makeAddr(st.deferred, {cI64(d[2] * k)}, {cI64(1)}, 1);
        sync("compute");
        makeOp("tile_transpose", {transDst, st.deferred, cI64(d[2]), cI64(k)},
               {}, {}, "nram-transpose");
        makeOp("sumpool", {local, transDst, cI64(d[2]), cI64(k)}, {}, {},
               "nram-sumpool");
        sync("compute");
      }
      SmallVector<Value> addrC, addrS;
      for (auto [ax, cv] : llvm::enumerate(coords)) {
        if (cv && int64_t(ax) != d[1]) {
          addrC.push_back(st.env.lookup(cv));
          addrS.push_back(cI64(dimAttr(view, "block.strides", ax)));
        }
      }
      Value gPtr = makeAddr(view, addrC, addrS, 0);
      int64_t width = d[3];
      int64_t stepStride = dimAttr(view, "block.strides", d[1]);
      if (auto binding =
              access.getAttrOfType<DictionaryAttr>("dsa.access_binding");
          binding && binding.contains("linear_stream")) {
        memcpy1D(publish ? gPtr : local, publish ? local : gPtr,
                 cI64(d[2] * width), publish ? "NRAM2GDRAM" : "GDRAM2NRAM");
      } else {
        memcpy2D(publish ? gPtr : local, publish ? local : gPtr, cI64(width),
                 cI64(publish ? stepStride : width),
                 cI64(publish ? width : stepStride), cI64(d[2] - 1),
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
    if (auto d = op.getAttrOfType<DenseI64ArrayAttr>("dsa.stream"))
      return {st.streams.lookup(&op), st.env.lookup(at[d[1]])};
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
      if(kind=="owner_atomic"){
        auto order=op.getAttrOfType<StringAttr>("ordering").getValue();
        if(order=="seq_cst")return op.emitError("MLU370 has no cross-address sequential-consistency primitive");
        auto view=op.getOperand(0);auto rank=cast<MemRefType>(view.getType()).getRank();
        SmallVector<Value> coords,strides;
        for(int i=0;i<rank;++i){
          coords.push_back(arg(i+1));strides.push_back(cI64(dimAttr(view,"block.strides",i)));
        }
        SmallVector<Value> args{makeAddr(arg(0),coords,strides,0)};
        for(unsigned i=rank+1;i<op.getNumOperands();++i)args.push_back(arg(i));
        // CNCC uses a core fence before publishing GDRAM data in its shared
        // printf FIFO (bang_device_functions.h, __printf_core_fence).
        if(order=="release" || order=="acq_rel")sync("all");
        auto *rmw=makeOp("scalar_atomic",args,{b.getI32Type()},
                       {b.getNamedAttr("kind",op.getAttr("kind"))});
        if(order=="acquire" || order=="acq_rel")sync("all");
        st.env[op.getResult(0)]=rmw->getResult(0);
        continue;
      }
      auto implAttr = op.getAttrOfType<StringAttr>("dsa.vector_mode");
      StringRef impl = implAttr ? implAttr.getValue() : StringRef();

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
          makeOp("vec_scalar", {st.scanOut, st.scanOut, seed, cI64(n)}, {},
                 {b.getNamedAttr("op", b.getStringAttr("add"))});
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
              if (impl == "single-carry") {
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
        if (impl != "deferred-row-reduction") {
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
        if (impl == "broadcast-multiplier") {
          st.env[v] = arg(0);
          continue;
        }
        if (impl == "stream-view") {
          Value iv =
              st.env.lookup(cast<scf::ForOp>(op.getParentOp()).getInductionVar());
          st.env[v] = makeAddr(st.streams.lookup(&op), {iv}, {cI64(lanes)}, 1);
          continue;
        }
        Value local;
        if (write) {
          local = arg(0);
        } else if (impl == "deferred-row-reduction") {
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
              b.getStringAttr("read_cached_row")) {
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
        } else if (impl == "widen-bits") {
          makeOp("bf16_tile", {local, arg(0), cI64(lanes), cI64(lanes)}, {},
                 {b.getNamedAttr("mode", b.getStringAttr("widen"))},
                 "bf16-tile-convert");
        } else if (impl == "widen-half" || impl == "narrow-half") {
          makeOp("vec_cast", {local, arg(0), cI64(lanes)}, {},
                 {b.getNamedAttr(
                     "kind", b.getStringAttr(impl == "widen-half"
                                                 ? "f16_to_f32"
                                                 : "f32_to_f16"))});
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
            auto tag = def ? def->getAttrOfType<StringAttr>("dsa.vector_mode")
                           : StringAttr();
            return tag && tag.getValue() == "broadcast-multiplier";
          };
          if (vOp == "mul" && isSplat(0) && isSplat(1)) {
            fillVec(local, cI64(lanes),
                    b.create<arith::MulFOp>(loc, arg(0), arg(1)));
          } else if (vOp == "mul" && (isSplat(0) || isSplat(1)) &&
                     elemTy.isF32() && lanes % 32 == 0) {
            makeOp("vec_scalar",
                   {local, arg(isSplat(0) ? 1 : 0), arg(isSplat(0) ? 0 : 1),
                    cI64(lanes)},
                   {}, {b.getNamedAttr("op", b.getStringAttr("mul"))});
          } else if (elemTy.isF32() && lanes % 32 == 0 && vOp != "div") {
            makeOp("vec_binary", {local, arg(0), arg(1), cI64(lanes)}, {},
                   {b.getNamedAttr("op", b.getStringAttr(vOp))});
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
        if (impl == "deferred-row-reduction")
          continue;
        int64_t lanes = memberExtent(op.getOperand(0));
        if (auto padded = op.getAttrOfType<IntegerAttr>("dsa.padded_lanes"))
          lanes = padded.getInt();
        if (impl == "reduce32-reuse-product") {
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

  // Abstract 2D spatial plane stencil matcher & NRAM DMA+vector lowerer.
  LogicalResult lowerPlaneStencil(intentdsl::dsa::PlaneStencilPlan plan) {
    auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
    auto &bb = space.getRegion(0).front();
    unsigned na = axes.size();
    int64_t H = plan.H, W = plan.W;
    int64_t owners = space.getAttrOfType<IntegerAttr>("block.owners").getInt();
    int64_t numPlanes = owners / (H * W);
    int64_t center = buffer.extent("plane_center");
    int64_t xPadStride = buffer.extent("input_pitch"),
            outStride = buffer.extent("output_pitch"),
            alignedHW = buffer.extent("plane_lanes");
    Value xPadStorage = buffer("input_planes");
    Value outStorage = buffer("output_planes");
    Value tmpBuf = buffer("products");
    Value maskScratch = buffer("mask_scratch");

    SmallVector<std::pair<int64_t, int64_t>, 8> partialWins;
    SmallVector<Value, 8> winMasks;
    SmallVector<int64_t, 8> remCounts;
    SmallVector<Value, 8> remMasks;
    for (auto entry : buffer.list("mask_ranges")) {
      auto range = cast<DenseI64ArrayAttr>(entry);
      if (range.size() == 2) {
        partialWins.emplace_back(range[0], range[1]);
        winMasks.push_back(buffer("window_mask"));
      } else {
        remCounts.push_back(range[0]);
        remMasks.push_back(buffer("tail_mask"));
      }
    }
    Value winAccBuf = buffer("window_accumulator");
    // Zero-fill padded ping-pong input borders and initialize masks once per core.
    fillVec(xPadStorage, cI64(buffer.size("input_planes")), cF32(0.0f));
    fillVec(outStorage, cI64(buffer.size("output_planes")), cF32(0.0f));
    sync("compute");

    for (auto [pw, mBuf] : llvm::zip(partialWins, winMasks)) {
      auto [owLo, owHi] = pw;
      fillVec(mBuf, cI64(outStride), cI32(0));
      sync("compute");
      forLoop(cI64(0), cI64(W), cI64(1), [&](Value col) {
        Value ok = b.create<arith::AndIOp>(
            loc,
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, col,
                                    cI64(owLo)),
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, col,
                                    cI64(owHi)));
        storeAt(mBuf, col,
                b.create<arith::SelectOp>(loc, ok, cI32(-1), cI32(0)));
      });
      sync("all");
      for (Attribute run : buffer.list("broadcast_runs")) {
        auto range = cast<DenseI64ArrayAttr>(run);
        auto d = range[0], copyRows = range[1];
        memcpy1D(makeAddr(mBuf, {cI64(d * W)}, {cI64(1)}, 1), mBuf,
                 cI64(copyRows * W), "NRAM2NRAM");
        sync("io");
      }
    }
    for (auto [rem, rBuf] : llvm::zip(remCounts, remMasks)) {
      forLoop(cI64(0), cI64(64), cI64(1), [&](Value k) {
        Value ok =
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, k,
                                    cI64(rem));
        storeAt(rBuf, k, b.create<arith::SelectOp>(loc, ok, cI32(-1), cI32(0)));
      });
      sync("all");
    }

    auto &weightSlice = plan.weightSlice;
    llvm::DenseMap<Value, Value> paramCache;
    for (auto [view, count] : plan.parameters) {
      auto type = cast<MemRefType>(view.getType()).getElementType();
      auto ptr =
          buffer("parameter_" +
                 std::to_string(cast<BlockArgument>(view).getArgNumber()));
      memcpy1D(ptr, view, cI64(count), "GDRAM2NRAM");
      paramCache[view] = ptr;
    }
    if (!paramCache.empty())
      sync("io");

    auto bindOuterCoords = [&](Value pIdx, llvm::DenseMap<Value, Value> &env) {
      int64_t pitch = 1;
      for (int i = int(na) - 3; i >= 0; --i) {
        int64_t ext = std::max<int64_t>(
            1, dimAttr(space.getOperand(i), "block.shape", axes[i]));
        Value divVal =
            pitch == 1 ? pIdx
            : llvm::isPowerOf2_64(uint64_t(pitch))
                ? b.create<arith::ShRUIOp>(
                       loc, pIdx, cI64(llvm::Log2_64(uint64_t(pitch))))
                      .getResult()
                : b.create<arith::DivSIOp>(loc, pIdx, cI64(pitch)).getResult();
        Value coord =
            ext == 1 ? cI64(0)
            : llvm::isPowerOf2_64(uint64_t(ext))
                ? b.create<arith::AndIOp>(loc, divVal, cI64(ext - 1))
                      .getResult()
                : b.create<arith::RemSIOp>(loc, divVal, cI64(ext)).getResult();
        env[bb.getArgument(i)] = coord;
        pitch *= ext;
      }
    };

    auto planeViewPtr = [&](Value pIdx, Value view, ArrayRef<Value> outerC) {
      llvm::DenseMap<Value, Value> tmpEnv;
      bindOuterCoords(pIdx, tmpEnv);
      SmallVector<Value, 4> coords, strides;
      for (auto [ax, cv] : llvm::enumerate(outerC)) {
        coords.push_back(tmpEnv.lookup(cv));
        strides.push_back(cI64(dimAttr(view, "block.strides", ax)));
      }
      return makeAddr(view, coords, strides, 0);
    };

    auto xCenterSlot = [&](Value bufIdx) {
      Value off = b.create<arith::AddIOp>(
          loc, b.create<arith::MulIOp>(loc, bufIdx, cI64(xPadStride)),
          cI64(center));
      return makeAddr(xPadStorage, {off}, {cI64(1)}, 1);
    };
    auto outSlot = [&](Value bufIdx) {
      Value off = b.create<arith::MulIOp>(loc, bufIdx, cI64(outStride));
      return makeAddr(outStorage, {off}, {cI64(1)}, 1);
    };

    Value remPlanes = b.create<arith::MaxSIOp>(
        loc, cI64(0), b.create<arith::SubIOp>(loc, cI64(numPlanes), symTaskId));
    Value numIters = b.create<arith::DivSIOp>(
        loc,
        b.create<arith::SubIOp>(
            loc, b.create<arith::AddIOp>(loc, remPlanes, symTaskDim), cI64(1)),
        symTaskDim);

    ifThen(
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, numIters,
                                cI64(0)),
        [&]() {
          memcpy1D(xCenterSlot(cI64(0)),
                   planeViewPtr(symTaskId, plan.xView, plan.xOuterCoords),
                   cI64(H * W), "GDRAM2NRAM");
          sync("io");

          forLoop(cI64(0), numIters, cI64(1), [&](Value pIter) {
            Value planeIdx = b.create<arith::AddIOp>(
                loc, symTaskId,
                b.create<arith::MulIOp>(loc, pIter, symTaskDim));
            Value nextPlane =
                b.create<arith::AddIOp>(loc, planeIdx, symTaskDim);
            Value curIdx = b.create<arith::AndIOp>(loc, pIter, cI64(1));
            Value otherIdx = b.create<arith::SubIOp>(loc, cI64(1), curIdx);

            // Overlap BOTH next-plane GDRAM read and prev-plane GDRAM write with compute!
            ifThen(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                           nextPlane, cI64(numPlanes)),
                   [&]() {
                     memcpy1D(xCenterSlot(otherIdx),
                              planeViewPtr(nextPlane, plan.xView,
                                           plan.xOuterCoords),
                              cI64(H * W), "GDRAM2NRAM", /*isAsync=*/true);
                   });
            ifThen(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                           pIter, cI64(0)),
                   [&]() {
                     Value prevPlane =
                         b.create<arith::SubIOp>(loc, planeIdx, symTaskDim);
                     memcpy1D(planeViewPtr(prevPlane, plan.outView,
                                           plan.outOuterCoords),
                              outSlot(otherIdx), cI64(H * W), "NRAM2GDRAM",
                              /*isAsync=*/true);
                   });

            GeneralState st;
            for (Value arg : fn.getArguments())
              st.env[arg] = paramCache.contains(arg) ? paramCache.lookup(arg)
                                                     : arg;
            bindOuterCoords(planeIdx, st.env);

            for (Operation &op : bb.without_terminator()) {
              if (&op == plan.loop.getOperation() || isa<memref::StoreOp>(op))
                continue;
              if (llvm::any_of(op.getOperands(),
                               [&](Value u) { return !st.env.count(u); }))
                continue;
              if (auto ld = dyn_cast<memref::LoadOp>(op)) {
                auto [ptr, idx] =
                    generalScalarPtr(op, ld.getMemref(), ld.getIndices(), st);
                st.env[ld.getResult()] = loadAt(ptr, idx, ld.getType());
              } else if (Value sv = lowerScalarExpr(op, st.env)) {
                st.env[op.getResult(0)] = sv;
              }
            }

            Value curOut = outSlot(curIdx);
            Value curXBaseOff =
                b.create<arith::MulIOp>(loc, curIdx, cI64(xPadStride));
            Value initVal =
                plan.biasVal ? st.env.lookup(plan.biasVal) : cF32(0.0f);
            fillVec(curOut, cI64(alignedHW), initVal);

            auto evalTapWeight = [&](int64_t k) -> Value {
              st.env[plan.loop.getInductionVar()] = cI64(k);
              for (Operation *wOp : weightSlice) {
                if (auto ld = dyn_cast<memref::LoadOp>(*wOp)) {
                  auto [ptr, idx] = generalScalarPtr(*wOp, ld.getMemref(),
                                                     ld.getIndices(), st);
                  st.env[ld.getResult()] = loadAt(ptr, idx, ld.getType());
                } else if (Value sv = lowerScalarExpr(*wOp, st.env)) {
                  st.env[wOp->getResult(0)] = sv;
                }
              }
              return st.env.lookup(plan.weightVal);
            };

            auto emitTapAccum = [&](const auto &tp, Value targetAcc,
                                    bool overwrite) {
              Value wScalar = evalTapWeight(tp.k);
              auto span =
                  cast<DenseI64ArrayAttr>(buffer.list("tap_lanes")[tp.k]);
              auto full64 = span[0], rem64 = span[1], alignedLanes = span[2];
              int64_t relSrc = span[3];
              Value srcPtr = makeAddr(
                  xPadStorage,
                  {b.create<arith::AddIOp>(loc, curXBaseOff, cI64(relSrc))},
                  {cI64(1)}, 1);
              Value dstPtr = makeAddr(targetAcc, {cI64(span[4])}, {cI64(1)}, 1);
              if (overwrite) {
                makeOp("vec_scalar",
                       {dstPtr, srcPtr, wScalar, cI64(alignedLanes)}, {},
                       {b.getNamedAttr("op", b.getStringAttr("mul"))});
                return;
              }
              makeOp("vec_scalar",
                     {tmpBuf, srcPtr, wScalar, cI64(alignedLanes)}, {},
                     {b.getNamedAttr("op", b.getStringAttr("mul"))});
              if (rem64 > 0) {
                auto rIt = llvm::find(remCounts, rem64);
                Value rMask = remMasks[rIt - remCounts.begin()];
                Value tailPtr =
                    makeAddr(tmpBuf, {cI64(full64)}, {cI64(1)}, 1);
                makeOp("vec_bitselect",
                       {tailPtr, maskScratch, rMask, tailPtr, cF32(0.0f),
                        cI64(64)},
                       {}, {b.getNamedAttr("mode", b.getStringAttr("vs"))},
                       "ieee-vec-bitselect");
              }
              makeOp("vec_binary",
                     {dstPtr, dstPtr, tmpBuf, cI64(alignedLanes)}, {},
                     {b.getNamedAttr("op", b.getStringAttr("add"))});
            };

            // 1. Center full-width taps (owLo == 0 && owHi == W).
            for (const auto &tp : plan.taps) {
              if (tp.ohLo >= tp.ohHi || tp.owLo >= tp.owHi)
                continue;
              if (tp.owLo == 0 && tp.owHi == W)
                emitTapAccum(tp, curOut, false);
            }

            // 2. Partial horizontal windows: accumulate taps, bitwise-mask once, add!
            for (auto [pw, wMask] : llvm::zip(partialWins, winMasks)) {
              const auto *seedTap = static_cast<const decltype(&plan.taps[0])>(nullptr);
              for (const auto &tp : plan.taps) {
                if (tp.ohLo >= tp.ohHi || tp.owLo >= tp.owHi)
                  continue;
                if (tp.owLo == pw.first && tp.owHi == pw.second &&
                    tp.ohLo == 0 && tp.ohHi == H && ((H * W) % 64 == 0)) {
                  seedTap = &tp;
                  break;
                }
              }
              if (seedTap)
                emitTapAccum(*seedTap, winAccBuf, true);
              else
                fillVec(winAccBuf, cI64(alignedHW), cF32(0.0f));
              for (const auto &tp : plan.taps) {
                if (tp.ohLo >= tp.ohHi || tp.owLo >= tp.owHi || &tp == seedTap)
                  continue;
                if (tp.owLo == pw.first && tp.owHi == pw.second)
                  emitTapAccum(tp, winAccBuf, false);
              }
              makeOp("vec_bitselect",
                     {winAccBuf, maskScratch, wMask, winAccBuf, cF32(0.0f),
                      cI64(alignedHW)},
                     {}, {b.getNamedAttr("mode", b.getStringAttr("vs"))},
                     "ieee-vec-bitselect");
              makeOp("vec_binary",
                     {curOut, curOut, winAccBuf, cI64(alignedHW)}, {},
                     {b.getNamedAttr("op", b.getStringAttr("add"))});
            }

            sync("compute");
            sync("io");
          });

          Value lastIter =
              b.create<arith::SubIOp>(loc, numIters, cI64(1));
          Value lastCur = b.create<arith::AndIOp>(loc, lastIter, cI64(1));
          Value lastPlane = b.create<arith::AddIOp>(
              loc, symTaskId,
              b.create<arith::MulIOp>(loc, lastIter, symTaskDim));
          memcpy1D(
              planeViewPtr(lastPlane, plan.outView, plan.outOuterCoords),
              outSlot(lastCur), cI64(H * W), "NRAM2GDRAM");
          sync("io");
        });
    return success();
  }

  // Elementwise evaluation across independent positions in a staged row.
  // Scalar IR arithmetic between vector intrinsics keeps its own rounding.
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
               const std::optional<intentdsl::dsa::PrivateRows> &privatePlan) {
    auto &bb = space.getRegion(0).front();
    int64_t owners = space.getAttrOfType<IntegerAttr>("block.owners").getInt();
    GeneralState st;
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
          Value rawStaging =
              st.rowCacheRaw ? st.rowCacheRaw
                             : nramPtr(st.vecPool, cI64(0), et);
          memcpy1D(rawStaging, gPtr, cI64(st.rowCacheLen), "GDRAM2NRAM");
          sync("io");
          if (et.isBF16())
            makeOp("bf16_tile",
                   {st.rowCacheF32, rawStaging, cI64(st.rowCacheLen),
                    cI64(st.rowCacheLen)},
                   {}, {b.getNamedAttr("mode", b.getStringAttr("widen"))},
                   "bf16-tile-convert");
          else
            makeOp("vec_cast",
                   {st.rowCacheF32, rawStaging, cI64(st.rowCacheLen)}, {},
                   {b.getNamedAttr("kind", b.getStringAttr("f16_to_f32"))});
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
            makeOp("vec_cast", {products, row, cI64(tile)}, {},
                   {b.getNamedAttr("kind", b.getStringAttr("f16_to_f32"))});
            Value weight = b.create<arith::ExtFOp>(
                loc, b.getF32Type(),
                loadAt(st.privateRows.lookup(window.weights), tap));
            makeOp("vec_scalar", {products, products, weight, cI64(tile)}, {},
                   {b.getNamedAttr("op", b.getStringAttr("mul"))});
            makeOp("vec_binary",
                   {st.foldedColumn, st.foldedColumn, products, cI64(tile)}, {},
                   {b.getNamedAttr("op", b.getStringAttr("add"))});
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
        forLoop(baseOwner, endOwner, cI64(1), emitSingleOwner);
      }
    });
    return status;
  }

  LogicalResult lowerIndexedRowAdd(const intentdsl::dsa::IndexedRowAdd &p) {
    auto elem = cast<MemRefType>(p.source.getType()).getElementType();
    auto keys = buffer("keys");
    auto rows = buffer("source_rows");
    auto old = buffer("old_row");
    forLoop(symTaskId, symGrid, symTaskDim, [&](Value job) {
      Value first = b.create<arith::MulIOp>(loc, job, cI64(p.batch));
      Value live = b.create<arith::MinSIOp>(
          loc, cI64(p.batch),
          b.create<arith::SubIOp>(loc, cI64(p.rows), first));
      memcpy1D(keys, makeAddr(p.keys, {first}, {cI64(1)}, 0), live,
               "GDRAM2NRAM");
      Value count = b.create<arith::MulIOp>(loc, live, cI64(p.width));
      memcpy1D(rows, makeAddr(p.source, {first}, {cI64(p.width)}, 0), count,
               "GDRAM2NRAM");
      forLoop(cI64(0), live, cI64(1), [&](Value i) {
        Value target = toI64(loadAt(keys, i));
        auto dest = makeAddr(p.destination, {target}, {cI64(p.width)}, 0);
        auto delta = makeAddr(rows, {i}, {cI64(p.width)}, 1);
        makeOp("atomic_add", {old, dest, delta, cI64(p.width)}, {}, {},
               "native-row-atomic-add");
      });
    });
    return success();
  }

  LogicalResult
  lowerSegmentedRowGather(const intentdsl::dsa::SegmentedRowGather &p) {
    auto &body = space.getRegion(0).front();
    int64_t srcStride = dimAttr(p.source, "block.strides", 0);
    int64_t dstStride = dimAttr(p.destination, "block.strides", 0);
    int64_t outRowStride = buffer.extent("output_stride");

    Value offBuf = buffer("offsets");
    Value idxBuf = buffer("index_cache");
    Value idxTile = buffer("index_tile");
    Value accBuf = buffer("accumulator");
    Value stageStorage = buffer("stage");
    Value outStage = buffer("output");

    if (buffer.hasLayout("pad_gather")) {
      fillVec(stageStorage, cI64(2 * p.gatherBatch * p.pitch), cF32(0.0f));
      sync("compute");
    }

    auto stageRow = [&](Value slot, Value k) {
      Value rowIdx = b.create<arith::AddIOp>(
          loc, b.create<arith::MulIOp>(loc, slot, cI64(p.gatherBatch)), k);
      return makeAddr(stageStorage, {rowIdx}, {cI64(p.pitch)}, 1);
    };
    auto outRow = [&](Value outSlot) {
      return makeAddr(outStage, {outSlot}, {cI64(outRowStride)}, 1);
    };

    scf::ForOp foldOp = p.fold;
    std::function<void(Block &, llvm::DenseMap<Value, Value> &)>
        evalScalarBlock = [&](Block &blk, llvm::DenseMap<Value, Value> &env) {
          for (Operation &op : blk.without_terminator()) {
            if (&op == p.loLoad || &op == p.hiLoad || &op == p.zeroSplat ||
                &op == foldOp.getOperation() || &op == p.scaleSplat ||
                &op == p.scaleMul || &op == p.writeOp)
              continue;
            if (auto iff = dyn_cast<scf::IfOp>(op)) {
              SmallVector<Type> scTypes;
              for (Value r : op.getResults())
                scTypes.push_back(r.getType().isIndex() ? Type(b.getI64Type())
                                                        : r.getType());
              Value cond = env.lookup(iff.getCondition());
              if (iff.getElseRegion().empty()) {
                ifThen(cond, [&]() { evalScalarBlock(*iff.thenBlock(), env); });
              } else {
                auto termIf = ifThenElse(
                    cond, scTypes,
                    [&]() {
                      evalScalarBlock(*iff.thenBlock(), env);
                      SmallVector<Value> ys;
                      for (auto [si, r] : llvm::enumerate(op.getResults())) {
                        Value yv = env.lookup(
                            iff.thenBlock()->getTerminator()->getOperand(si));
                        if (r.getType().isIndex())
                          yv = toI64(yv);
                        ys.push_back(yv);
                      }
                      b.create<scf::YieldOp>(loc, ys);
                    },
                    [&]() {
                      evalScalarBlock(*iff.elseBlock(), env);
                      SmallVector<Value> ys;
                      for (auto [si, r] : llvm::enumerate(op.getResults())) {
                        Value yv = env.lookup(
                            iff.elseBlock()->getTerminator()->getOperand(si));
                        if (r.getType().isIndex())
                          yv = toI64(yv);
                        ys.push_back(yv);
                      }
                      b.create<scf::YieldOp>(loc, ys);
                    },
                    /*autoYield=*/false);
                for (auto [si, rv] : llvm::enumerate(termIf.getResults()))
                  env[op.getResult(si)] = rv;
              }
              continue;
            }
            env[op.getResult(0)] = lowerScalarExpr(op, env);
          }
        };

    auto evalScale = [&](Value curBag, Value loI32, Value hiI32) -> Value {
      if (!p.rowScale)
        return Value{};
      llvm::DenseMap<Value, Value> env;
      for (Value arg : fn.getArguments())
        env[arg] = arg;
      env[body.getArgument(0)] = curBag;
      env[p.loLoad->getResult(0)] = loI32;
      env[p.hiLoad->getResult(0)] = hiI32;
      evalScalarBlock(body, env);
      return env.lookup(p.rowScale);
    };

    Value perTask = b.create<arith::DivSIOp>(
        loc,
        b.create<arith::AddIOp>(
            loc, symGrid, b.create<arith::SubIOp>(loc, symTaskDim, cI64(1))),
        symTaskDim);
    Value b0 = b.create<arith::MulIOp>(loc, symTaskId, perTask);
    Value b1 = b.create<arith::MinSIOp>(
        loc, symGrid, b.create<arith::AddIOp>(loc, b0, perTask));

    ifThen(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, b0, b1),
           [&]() {
             forLoop(b0, b1, cI64(p.offChunk), [&](Value chunkStart) {
               Value nb = b.create<arith::MinSIOp>(
                   loc, cI64(p.offChunk),
                   b.create<arith::SubIOp>(loc, b1, chunkStart));
               Value nbPlus1 = b.create<arith::AddIOp>(loc, nb, cI64(1));
               memcpy1D(offBuf, makeAddr(p.offsets, {chunkStart}, {cI64(1)}, 0),
                        nbPlus1, "GDRAM2NRAM");
               sync("io");

               auto scan = forLoopCarry(
                   cI64(0), nb, cI64(1), {cI1(true), cI64(0)},
                   [&](Value k, ValueRange args) {
                     Value o0 = toI64(loadAt(offBuf, k));
                     Value o1 = toI64(loadAt(
                         offBuf, b.create<arith::AddIOp>(loc, k, cI64(1))));
                     Value seg = b.create<arith::SubIOp>(loc, o1, o0);
                     Value nonNeg = b.create<arith::CmpIOp>(
                         loc, arith::CmpIPredicate::sge, seg, cI64(0));
                     b.create<scf::YieldOp>(
                         loc,
                         ValueRange{b.create<arith::AndIOp>(loc, args[0],
                                                            nonNeg),
                                    b.create<arith::MaxSIOp>(loc, args[1],
                                                             seg)});
                   });
               Value baseOff = toI64(loadAt(offBuf, cI64(0)));
               Value endOff = toI64(loadAt(offBuf, nb));
               Value span = b.create<arith::SubIOp>(loc, endOff, baseOff);
               Value fastChunk = b.create<arith::AndIOp>(
                   loc, scan.getResult(0),
                   b.create<arith::AndIOp>(
                       loc,
                       b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge,
                                               baseOff, cI64(0)),
                       b.create<arith::AndIOp>(
                           loc,
                           b.create<arith::CmpIOp>(
                               loc, arith::CmpIPredicate::sle, endOff,
                               cI64(p.totalIndices)),
                           b.create<arith::AndIOp>(
                               loc,
                               b.create<arith::CmpIOp>(
                                   loc, arith::CmpIPredicate::sle, span,
                                   cI64(p.idxCap)),
                               b.create<arith::CmpIOp>(
                                   loc, arith::CmpIPredicate::sle,
                                   scan.getResult(1), cI64(p.gatherBatch))))));

               auto prefetchBag = [&](Value bagRel, Value slot) {
                 Value loRel = b.create<arith::SubIOp>(
                     loc, toI64(loadAt(offBuf, bagRel)), baseOff);
                 Value hiRel = b.create<arith::SubIOp>(
                     loc,
                     toI64(loadAt(
                         offBuf,
                         b.create<arith::AddIOp>(loc, bagRel, cI64(1)))),
                     baseOff);
                 Value cnt = b.create<arith::SubIOp>(loc, hiRel, loRel);
                 forLoop(cI64(0), cnt, cI64(1), [&](Value k) {
                   Value idx = toI64(loadAt(
                       idxBuf, b.create<arith::AddIOp>(loc, loRel, k)));
                   memcpy1D(stageRow(slot, k),
                            makeAddr(p.source, {idx}, {cI64(srcStride)}, 0),
                            cI64(p.width), "GDRAM2NRAM", /*isAsync=*/true);
                 });
               };

               ifThenElse(
                   fastChunk, {},
                   [&]() {
                     ifThen(b.create<arith::CmpIOp>(
                                loc, arith::CmpIPredicate::sgt, span, cI64(0)),
                            [&]() {
                              memcpy1D(
                                  idxBuf,
                                  makeAddr(p.indices, {baseOff}, {cI64(1)}, 0),
                                  span, "GDRAM2NRAM");
                              sync("io");
                            });
                     prefetchBag(cI64(0), cI64(0));
                     forLoop(cI64(0), nb, cI64(1), [&](Value i) {
                       Value slot = b.create<arith::AndIOp>(loc, i, cI64(1));
                       Value nextSlot =
                           b.create<arith::SubIOp>(loc, cI64(1), slot);
                       Value nextI = b.create<arith::AddIOp>(loc, i, cI64(1));
                       sync("io");
                       ifThen(b.create<arith::CmpIOp>(
                                  loc, arith::CmpIPredicate::slt, nextI, nb),
                              [&]() { prefetchBag(nextI, nextSlot); });

                       Value loI32 = loadAt(offBuf, i);
                       Value hiI32 = loadAt(offBuf, nextI);
                       Value cnt = b.create<arith::SubIOp>(
                           loc, toI64(hiI32), toI64(loI32));
                       ifThenElse(
                           b.create<arith::CmpIOp>(
                               loc, arith::CmpIPredicate::eq, cnt, cI64(0)),
                           {},
                           [&]() { fillVec(accBuf, cI64(p.pitch), cF32(0.0f)); },
                           [&]() {
                             makeOp("vec_scalar",
                                    {accBuf, stageRow(slot, cI64(0)),
                                     cF32(0.0f), cI64(p.pitch)},
                                    {},
                                    {b.getNamedAttr("op",
                                                    b.getStringAttr("add"))});
                             forLoop(cI64(1), cnt, cI64(1), [&](Value k) {
                               makeOp("vec_binary",
                                      {accBuf, accBuf, stageRow(slot, k),
                                       cI64(p.pitch)},
                                      {},
                                      {b.getNamedAttr("op",
                                                      b.getStringAttr("add"))});
                             });
                           });

                       Value curBag =
                           b.create<arith::AddIOp>(loc, chunkStart, i);
                       Value outSlot =
                           p.outBatch > 1
                               ? b.create<arith::RemSIOp>(loc, i,
                                                          cI64(p.outBatch))
                                     .getResult()
                               : cI64(0);
                       Value dstRow = outRow(outSlot);
                       if (p.rowScale) {
                         Value scaleVal = evalScale(curBag, loI32, hiI32);
                         makeOp("vec_scalar",
                                {dstRow, accBuf, scaleVal, cI64(outRowStride)},
                                {},
                                {b.getNamedAttr("op", b.getStringAttr("mul"))});
                       } else {
                         makeOp("vec_scalar",
                                {dstRow, accBuf, cF32(0.0f),
                                 cI64(outRowStride)},
                                {},
                                {b.getNamedAttr("op", b.getStringAttr("add"))});
                       }
                       sync("compute");

                       Value isLastInBatch = b.create<arith::CmpIOp>(
                           loc, arith::CmpIPredicate::eq, outSlot,
                           cI64(p.outBatch - 1));
                       Value isLastInChunk = b.create<arith::CmpIOp>(
                           loc, arith::CmpIPredicate::eq, nextI, nb);
                       ifThen(b.create<arith::OrIOp>(loc, isLastInBatch,
                                                     isLastInChunk),
                              [&]() {
                                Value flushStart = b.create<arith::SubIOp>(
                                    loc, curBag, outSlot);
                                Value flushBags = b.create<arith::AddIOp>(
                                    loc, outSlot, cI64(1));
                                Value flushElems = b.create<arith::MulIOp>(
                                    loc, flushBags, cI64(p.width));
                                memcpy1D(makeAddr(p.destination, {flushStart},
                                                  {cI64(dstStride)}, 0),
                                         outStage, flushElems, "NRAM2GDRAM",
                                         /*isAsync=*/true);
                              });
                     });
                     sync("io");
                   },
                   [&]() {
                     forLoop(cI64(0), nb, cI64(1), [&](Value i) {
                       Value nextI = b.create<arith::AddIOp>(loc, i, cI64(1));
                       Value loI32 = loadAt(offBuf, i);
                       Value hiI32 = loadAt(offBuf, nextI);
                       Value lo = toI64(loI32);
                       Value hi = toI64(hiI32);
                       fillVec(accBuf, cI64(p.pitch), cF32(0.0f));
                       sync("compute");
                       forLoop(lo, hi, cI64(p.gatherBatch), [&](Value pBase) {
                         Value chunk = b.create<arith::MinSIOp>(
                             loc, cI64(p.gatherBatch),
                             b.create<arith::SubIOp>(loc, hi, pBase));
                         memcpy1D(idxTile,
                                  makeAddr(p.indices, {pBase}, {cI64(1)}, 0),
                                  chunk, "GDRAM2NRAM");
                         sync("io");
                         forLoop(cI64(0), chunk, cI64(1), [&](Value k) {
                           Value idx = toI64(loadAt(idxTile, k));
                           memcpy1D(
                               stageRow(cI64(0), k),
                               makeAddr(p.source, {idx}, {cI64(srcStride)}, 0),
                               cI64(p.width), "GDRAM2NRAM", /*isAsync=*/true);
                         });
                         sync("io");
                         forLoop(cI64(0), chunk, cI64(1), [&](Value k) {
                           makeOp("vec_binary",
                                  {accBuf, accBuf, stageRow(cI64(0), k),
                                   cI64(p.pitch)},
                                  {},
                                  {b.getNamedAttr("op",
                                                  b.getStringAttr("add"))});
                         });
                         sync("compute");
                       });
                       Value curBag =
                           b.create<arith::AddIOp>(loc, chunkStart, i);
                       Value dstRow = outRow(cI64(0));
                       if (p.rowScale) {
                         Value scaleVal = evalScale(curBag, loI32, hiI32);
                         makeOp("vec_scalar",
                                {dstRow, accBuf, scaleVal, cI64(p.pitch)}, {},
                                {b.getNamedAttr("op", b.getStringAttr("mul"))});
                       } else {
                         makeOp("vec_scalar",
                                {dstRow, accBuf, cF32(0.0f), cI64(p.pitch)}, {},
                                {b.getNamedAttr("op", b.getStringAttr("add"))});
                       }
                       sync("compute");
                       memcpy1D(
                           makeAddr(p.destination, {curBag}, {cI64(dstStride)},
                                    0),
                           outStage, cI64(p.width), "NRAM2GDRAM");
                       sync("io");
                     });
                   });
             });
           });
    return success();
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
                b.getNamedAttr("bk", b.getI64IntegerAttr(bk)),
                b.getNamedAttr("mode", b.getStringAttr(mode))},
               "wram-conv-" + mode);
        sync("compute");
      });
      makeOp("vec_cast", {dst, acc, cI64(bm * bn)}, {},
             {b.getNamedAttr("kind", b.getStringAttr(spelling(elementType(acc)) +
                                                     "_to_" + spelling(elementType(dst))))});
      sync("compute");
      auto addr = makeAddr(out, {row, col}, {strideC, cI64(1)}, 0);
      memcpy2D(addr, dst, ns, strideC, cI64(bn),
               b.create<arith::SubIOp>(loc, rows, cI64(1)), "NRAM2GDRAM");
      sync("io");
    });
    return success();
  }

  LogicalResult run(ModuleOp m) {
    auto schedule = space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch");
    if (!schedule || schedule.size() != 2)
      return space.emitError("missing owner launch layout");
    int64_t owners = schedule[0], launchTile = schedule[1];
    int64_t slabBytes =
        space.getAttrOfType<IntegerAttr>("dsa.owner_bytes").getInt();
    int64_t workers =
        profile.services.get<intentdsl::dsa::LocalSupply>()->consumers;
    auto transfers =
        space.getAttrOfType<StringAttr>("dsa.transfers").getValue();
    auto packAttr = space.getAttrOfType<IntegerAttr>("dsa.owner_pack");
    int64_t pack = packAttr ? packAttr.getInt() : 1;
    auto indexed = transfers == "indexed-row-add"
                       ? intentdsl::dsa::readIndexedRows(fn)
                       : std::nullopt;
    if (transfers == "indexed-row-add" && !indexed)
      return failure();
    auto segGather = transfers == "segmented-row-gather"
                         ? intentdsl::dsa::readGather(fn)
                         : std::nullopt;
    if (transfers == "segmented-row-gather" && !segGather)
      return failure();
    auto privatePlan = transfers == "private-rows"
                           ? intentdsl::dsa::readPrivateRows(fn)
                           : std::nullopt;
    if (transfers == "private-rows" && !privatePlan)
      return failure();
    std::optional<intentdsl::dsa::PlaneStencilPlan> stencilPlan;
    if (space.hasAttr("dsa.plane_shape")) {
      auto plan = intentdsl::dsa::readStencil(space);
      if (failed(plan))
        return failure();
      stencilPlan = std::move(*plan);
    }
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
    LogicalResult st = productTile ? lowerProductTile(productTile)
                       : indexed     ? lowerIndexedRowAdd(*indexed)
                       : segGather ? lowerSegmentedRowGather(*segGather)
                       : transfers == "panel-fold" ? lowerPanelFold()
                       : pack > 1                  ? lowerPackedStreams(pack)
                       : stencilPlan ? lowerPlaneStencil(*stencilPlan)
                                     : lowerGeneral(launchTile, privatePlan);
    if (failed(st))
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

    auto abiJson =
        llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").getValue());
    if (!abiJson)
      return llvm::consumeError(abiJson.takeError()), failure();

    space.erase();

    if (!orderedTailGuards.empty()) {
      compilerinfra::IntegerRangeContext tailRanges(fn.getOperation());
      for (auto &tg : orderedTailGuards) {
        if (compilerinfra::proveTailAccess(tg.accessOp, &tailRanges).kind ==
            compilerinfra::TailKind::ExactInBounds) {
          Value cond = tg.guardIf->getOperand(0);
          tg.guardIf->erase();
          if (cond.use_empty())
            if (Operation *def = cond.getDefiningOp())
              def->erase();
        }
      }
    }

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
  ctx->getOrLoadDialect<intentdsl::bangc_src::BangcSrcDialect>();
  ctx->getOrLoadDialect<scf::SCFDialect>();
  ctx->getOrLoadDialect<arith::ArithDialect>();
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
