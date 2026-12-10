#include "intentdsl/levels/execution/cpu/ir/OwnerCodegen.h"
#include "MemberAccess.h"
#include "NaturalExp.h"
#include "intentdsl/levels/execution/cpu/ir/HostBuilder.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/RepeatedScore.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/execution/cpu/ir/WeightExp.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include <cmath>
#include <set>
#include "Dialect.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;

namespace {
Operation *makeOp(OpBuilder &b, Location loc, StringRef name,
                  ValueRange operands = {}, TypeRange types = {},
                  ArrayRef<NamedAttribute> attrs = {},
                  unsigned numRegions = 0) {
  OperationState s(loc, ("mojo_row." + name).str());
  s.addOperands(operands);
  s.addTypes(types);
  s.addAttributes(attrs);
  for (unsigned i = 0; i < numRegions; ++i)
    s.addRegion();
  return b.create(s);
}

Value constIdx(OpBuilder &b, Location loc, int64_t v) {
  return b.create<arith::ConstantIndexOp>(loc, v);
}

Value constF32(OpBuilder &b, Location loc, float v) {
  return b.create<arith::ConstantOp>(loc, b.getF32Type(), b.getF32FloatAttr(v));
}

Value addIdx(OpBuilder &b, Location loc, Value base, int64_t delta) {
  if (delta == 0)
    return base;
  return b.create<arith::AddIOp>(loc, base, constIdx(b, loc, delta));
}

Value makeAddr(OpBuilder &b, Location loc, Value ptr, ValueRange indices,
               ArrayRef<int64_t> strides) {
  SmallVector<Value> args{ptr};
  args.append(indices.begin(), indices.end());
  return makeOp(b, loc, "address", args, {b.getIndexType()},
                {b.getNamedAttr("strides", b.getDenseI64ArrayAttr(strides)),
                 b.getNamedAttr("index_bits", b.getI32IntegerAttr(64))})
      ->getResult(0);
}

struct OrderedLowerer {
  func::FuncOp fn;
  OpBuilder &b;
  Location loc;
  int64_t batch = 1;
  BlockArgument innerOwnerArg;
  bool batchSimd = false;
  llvm::DenseMap<Value, Value> batchVecs;
  OrderedLowerer(func::FuncOp fn, OpBuilder &b, Location loc) : fn(fn), b(b), loc(loc) {}

  DenseI64ArrayAttr argArray(Value v, StringRef key) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(
        cast<BlockArgument>(v).getArgNumber(), key);
  }

  int64_t memberLen(Value origVal) {
    return intentdsl::kir::memberExtent(fn, origVal, "cpu.shape");
  }

  int64_t simdWidthOf(Value origVal) {
    int64_t k = memberLen(origVal);
    return std::max<int64_t>(
        1, llvm::PowerOf2Ceil(uint64_t(std::max<int64_t>(1, k))));
  }

  Value readSlot(Value slot) {
    return makeOp(b, loc, "acc_read", {slot}, {slot.getType()})->getResult(0);
  }

  bool canBatchVecType(Type t) const {
    return batchSimd &&
           (t.isF32() || t.isBF16() ||
            t.isF16() || t.isIndex() ||
            t.isInteger(1) || t.isInteger(8) || t.isInteger(16) ||
            t.isInteger(32) || t.isInteger(64) || t.isUnsignedInteger(64));
  }

  Type vecElemType(Type t) const {
    return t.isIndex() ? b.getI64Type() : t;
  }

  RankedTensorType batchVecType(Type origTy) const {
    return RankedTensorType::get({batch}, vecElemType(origTy));
  }

  Value splatInt32(int32_t value) {
    auto word = b.create<arith::ConstantIntOp>(loc, value, 32);
    return makeOp(b, loc, "splat_scalar", {word},
                  {batchVecType(b.getI32Type())},
                  {b.getNamedAttr("width", b.getI64IntegerAttr(batch))})
        ->getResult(0);
  }

  // Mojo SIMD.ne on floats uses an ordered comparison.
  Value float32NaNMask(Value x) {
    auto bits =
        makeOp(b, loc, "simd_bitcast", {x}, {batchVecType(b.getI32Type())})
            ->getResult(0);
    Value magnitude =
        b.create<arith::AndIOp>(loc, bits, splatInt32(0x7fffffff));
    return makeOp(b, loc, "simd_cmpi", {magnitude, splatInt32(0x7f800000)},
                  {batchVecType(b.getI1Type())},
                  {b.getNamedAttr("pred", b.getStringAttr("gt"))})
        ->getResult(0);
  }

  Value getBatchVec(Value origVal, ArrayRef<IRMapping> lanes) {
    if (auto it = batchVecs.find(origVal); it != batchVecs.end() && it->second)
      return it->second;
    Type origTy = origVal.getType();
    Type elemTy = vecElemType(origTy);
    auto vecTy = RankedTensorType::get({batch}, elemTy);
    bool allSame = llvm::all_of(lanes, [&](const IRMapping &m) {
      return m.lookupOrNull(origVal) == lanes[0].lookupOrNull(origVal);
    });
    if (allSame) {
      Value s0 = lanes[0].lookupOrNull(origVal);
      if (!s0 && isa_and_nonnull<arith::ConstantOp, arith::ConstantIndexOp>(
                     origVal.getDefiningOp()))
        s0 = b.clone(*origVal.getDefiningOp())->getResult(0);
      assert(s0 && "missing scalar lane mapping for uniform batch vector value");
      if (origTy.isIndex())
        s0 = b.create<arith::IndexCastOp>(loc, b.getI64Type(), s0);
      return makeOp(b, loc, "splat_scalar", {s0}, {vecTy},
                    {b.getNamedAttr("width", b.getI64IntegerAttr(batch))})
          ->getResult(0);
    }
    SmallVector<Value, 32> scalars;
    for (const auto &m : lanes) {
      Value sl = m.lookup(origVal);
      if (origTy.isIndex())
        sl = b.create<arith::IndexCastOp>(loc, b.getI64Type(), sl);
      scalars.push_back(sl);
    }
    return makeOp(b, loc, "pack_apply", scalars, {vecTy},
                  {b.getNamedAttr("kind", b.getStringAttr("id"))})
        ->getResult(0);
  }

  bool isLaneUniformVal(Value v, ArrayRef<IRMapping> lanes) const {
    if (innerOwnerArg && v == innerOwnerArg && lanes.size() > 1)
      return false;
    if (isa_and_nonnull<arith::ConstantOp, arith::ConstantIndexOp>(
            v.getDefiningOp()))
      return true;
    if (!lanes[0].contains(v))
      return false;
    Value ref = lanes[0].lookup(v);
    return llvm::all_of(
        lanes, [&](const IRMapping &m) { return m.lookupOrNull(v) == ref; });
  }

  bool isContiguousLaneIndex(Value v, ArrayRef<IRMapping> lanes) const {
    if (!innerOwnerArg || !lanes[0].contains(innerOwnerArg))
      return false;
    if (v == innerOwnerArg)
      return true;
    if (auto add = v.getDefiningOp<arith::AddIOp>())
      return (isContiguousLaneIndex(add.getLhs(), lanes) &&
              isLaneUniformVal(add.getRhs(), lanes)) ||
             (isLaneUniformVal(add.getLhs(), lanes) &&
              isContiguousLaneIndex(add.getRhs(), lanes));
    if (auto sub = v.getDefiningOp<arith::SubIOp>())
      return isContiguousLaneIndex(sub.getLhs(), lanes) &&
             isLaneUniformVal(sub.getRhs(), lanes);
    return false;
  }

  Value evalScalarIndexLane0(Value v, IRMapping &m0) {
    if (m0.contains(v))
      return m0.lookup(v);
    if (isa_and_nonnull<arith::ConstantOp, arith::ConstantIndexOp>(
            v.getDefiningOp())) {
      Value c = b.clone(*v.getDefiningOp())->getResult(0);
      m0.map(v, c);
      return c;
    }
    if (auto add = v.getDefiningOp<arith::AddIOp>()) {
      Value lhs = evalScalarIndexLane0(add.getLhs(), m0);
      Value rhs = evalScalarIndexLane0(add.getRhs(), m0);
      if (lhs && rhs) {
        Value s = b.create<arith::AddIOp>(loc, lhs, rhs);
        m0.map(v, s);
        return s;
      }
    }
    if (auto sub = v.getDefiningOp<arith::SubIOp>()) {
      Value lhs = evalScalarIndexLane0(sub.getLhs(), m0);
      Value rhs = evalScalarIndexLane0(sub.getRhs(), m0);
      if (lhs && rhs) {
        Value s = b.create<arith::SubIOp>(loc, lhs, rhs);
        m0.map(v, s);
        return s;
      }
    }
    if (auto it = batchVecs.find(v); it != batchVecs.end()) {
      Value s = makeOp(b, loc, "extract_lane", {it->second}, {b.getI64Type()},
                       {b.getNamedAttr("lane", b.getI64IntegerAttr(0))})
                    ->getResult(0);
      if (v.getType().isIndex())
        s = b.create<arith::IndexCastOp>(loc, b.getIndexType(), s);
      m0.map(v, s);
      return s;
    }
    return Value{};
  }

  bool tryLowerBatchVecOp(Operation &op, SmallVectorImpl<IRMapping> &lanes) {
    if (!batchSimd || lanes.size() != size_t(batch) ||
        op.hasAttr("cpu.owner_common"))
      return false;
    auto n = op.getName().getStringRef();
    auto kind = op.getName().stripDialect();
    if (op.getNumResults() == 1 &&
        !isa<ShapedType>(op.getResult(0).getType()) &&
        (isMemoryEffectFree(&op) || isa<memref::LoadOp>(op)) &&
        !op.getOperands().empty() &&
        llvm::none_of(op.getOperands(),
                      [&](Value opr) { return batchVecs.contains(opr); }) &&
        llvm::all_of(op.getOperands(),
                     [&](Value opr) { return isLaneUniformVal(opr, lanes); }))
      return false;
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      auto strides = argArray(load.getMemref(), "cpu.strides");
      if (!innerOwnerArg || load.getIndices().empty() || strides.empty() ||
          strides[strides.size() - 1] != 1 ||
          !canBatchVecType(load.getResult().getType()) ||
          !isContiguousLaneIndex(load.getIndices().back(), lanes))
        return false;
      for (Value idx : load.getIndices().drop_back()) {
        if (!isLaneUniformVal(idx, lanes))
          return false;
      }
      Value ptr = lanes[0].lookup(load.getMemref());
      SmallVector<Value> idxs;
      for (Value idx : load.getIndices()) {
        Value v0 = evalScalarIndexLane0(idx, lanes[0]);
        if (!v0)
          return false;
        idxs.push_back(v0);
      }
      Value addr = makeAddr(b, loc, ptr, idxs, strides.asArrayRef());
      batchVecs[load.getResult()] = loadContiguousSlice(
          ptr, addr, vecElemType(load.getResult().getType()), batch);
      return true;
    }
    if (auto store = dyn_cast<memref::StoreOp>(op)) {
      auto strides = argArray(store.getMemref(), "cpu.strides");
      if (!innerOwnerArg || store.getIndices().empty() || strides.empty() ||
          strides[strides.size() - 1] != 1 ||
          !canBatchVecType(store.getValue().getType()) ||
          !isContiguousLaneIndex(store.getIndices().back(), lanes))
        return false;
      for (Value idx : store.getIndices().drop_back()) {
        if (!isLaneUniformVal(idx, lanes))
          return false;
      }
      Value ptr = lanes[0].lookup(store.getMemref());
      SmallVector<Value> idxs;
      for (Value idx : store.getIndices()) {
        Value v0 = evalScalarIndexLane0(idx, lanes[0]);
        if (!v0)
          return false;
        idxs.push_back(v0);
      }
      Value addr = makeAddr(b, loc, ptr, idxs, strides.asArrayRef());
      makeOp(b, loc, "store_slice",
             {ptr, addr, getBatchVec(store.getValue(), lanes)});
      return true;
    }
    if (op.getNumResults() != 1 || isa<ShapedType>(op.getResult(0).getType()) ||
        !canBatchVecType(op.getResult(0).getType()))
      return false;
    Type resTy = op.getResult(0).getType();
    if (isa<arith::ConstantOp, arith::ConstantIndexOp>(op))
      return false;
    if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
            arith::MaxNumFOp, arith::MinNumFOp, arith::AddIOp, arith::SubIOp,
            arith::MulIOp, arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp,
            arith::FloorDivSIOp, arith::DivSIOp, arith::DivUIOp,
            arith::RemSIOp, arith::RemUIOp, arith::AndIOp, arith::OrIOp,
            arith::XOrIOp>(op)) {
      if (!canBatchVecType(op.getOperand(0).getType()) ||
          !canBatchVecType(op.getOperand(1).getType()))
        return false;
      OperationState st(loc, n);
      st.addOperands({getBatchVec(op.getOperand(0), lanes),
                      getBatchVec(op.getOperand(1), lanes)});
      st.addTypes({batchVecType(resTy)});
      Operation *created = b.create(st);
      if (isa<FloatType>(resTy))
        compilerinfra::propagateNumericalFlags({&op}, created);
      batchVecs[op.getResult(0)] = created->getResult(0);
      return true;
    }
    if (auto implementation = op.getAttrOfType<StringAttr>("cpu.weight_exp");
        isa<math::ExpOp>(op) && implementation &&
        implementation == "fexp_u20") {
      auto ft = batchVecType(b.getF32Type()), it = batchVecType(b.getI32Type());
      auto literal = [&](float v) {
        return makeOp(b, loc, "splat_scalar", {constF32(b, loc, v)}, {ft},
                      {b.getNamedAttr("width", b.getI64IntegerAttr(batch))})
            ->getResult(0);
      };
      auto binary = [&](StringRef kind, Value x, Value y) -> Value {
        if (kind == "mul")
          return b.create<arith::MulFOp>(loc, x, y);
        return b.create<arith::SubFOp>(loc, x, y);
      };
      auto fma = [&](Value a, Value x, Value y) -> Value {
        return b.create<math::FmaOp>(loc, a, x, y);
      };
      auto compare = [&](StringRef pred, Value x, Value y) {
        return makeOp(b, loc, "simd_cmpi", {x, y},
                      {batchVecType(b.getI1Type())},
                      {b.getNamedAttr("pred", b.getStringAttr(pred))})
            ->getResult(0);
      };
      auto select = [&](Value m, Value x, Value y) {
        return makeOp(b, loc, "simd_select", {m, x, y}, {ft})->getResult(0);
      };
      auto convert = [&](Value x, StringRef to) {
        bool bits = to == "bitcast";
        return makeOp(b, loc, bits ? "simd_bitcast" : "scalar_cast", {x},
                      {to == "int32" ? it : ft})
            ->getResult(0);
      };

      batchVecs[op.getResult(0)] = intentdsl::cpu::reducedWeightExp(
          getBatchVec(op.getOperand(0), lanes), literal, binary, fma, compare,
          select,
          [&](Value x) -> Value { return b.create<math::FloorOp>(loc, x); },
          convert, [&](Value x) { return float32NaNMask(x); });
      return true;
    }
    if (auto e2 = dyn_cast<math::Exp2Op>(op);
        e2 && bitEnumContainsAll(e2.getFastmath(), arith::FastMathFlags::afn) &&
        resTy.isF32() && canBatchVecType(e2.getOperand().getType())) {
      auto vTy = batchVecType(resTy);
      // Mojo's SIMD exp2 clamps its exponent range. Split exceptional lanes
      // by an exact power of two to preserve f32 subnormals and overflow.
      auto splat = [&](float x) {
        return makeOp(b, loc, "splat_scalar", {constF32(b, loc, x)}, {vTy},
                      {b.getNamedAttr("width", b.getI64IntegerAttr(batch))})->getResult(0);
      };
      Value x = getBatchVec(e2.getOperand(), lanes);
      auto cmp = [&](StringRef pred, Value rhs) {
        return makeOp(b, loc, "simd_cmpi", {x, rhs}, {batchVecType(b.getI1Type())},
                      {b.getNamedAttr("pred", b.getStringAttr(pred))})->getResult(0);
      };
      auto select = [&](Value mask, Value yes, Value no) {
        return makeOp(b, loc, "simd_select", {mask, yes, no}, {vTy})->getResult(0);
      };
      Value zero = splat(0), one = splat(1);
      Value tiny = cmp("le", splat(-150)), overflow = cmp("ge", splat(128));
      Value low = cmp("lt", splat(-126)), high = cmp("gt", splat(126));
      Value shift = select(low, splat(64), select(high, splat(-64), zero));
      Value arg = select(tiny, zero, select(overflow, zero, x));
      arg = b.create<arith::AddFOp>(loc, arg, shift);
      Value frac = b.create<math::Exp2Op>(loc, arg, e2.getFastmath());
      Value factor = select(low, splat(0x1p-64f), select(high, splat(0x1p64f), one));
      Value weight = b.create<arith::MulFOp>(loc, frac, factor);

      // Between -150 and -149 the exact result rounds to the least
      // subnormal. Avoid a second rounding at the zero/minsub midpoint.
      auto minsub =
          makeOp(b, loc, "simd_bitcast", {splatInt32(1)}, {vTy})
              ->getResult(0);
      weight = select(cmp("lt", splat(-149)), minsub, weight);
      weight = select(tiny, zero, select(overflow, splat(std::numeric_limits<float>::infinity()), weight));
      batchVecs[e2.getResult()] = select(float32NaNMask(x), x, weight);
      return true;
    }
    if (isa<math::ExpOp, math::Exp2Op, math::LogOp, math::SqrtOp,
            math::RsqrtOp, math::AbsFOp, math::FloorOp, math::RoundEvenOp,
            arith::NegFOp, arith::ExtFOp, arith::TruncFOp, arith::ExtUIOp,
            arith::ExtSIOp, arith::TruncIOp, arith::UIToFPOp>(op)) {
      if (!canBatchVecType(op.getOperand(0).getType()))
        return false;
      OperationState st(loc, n);
      st.addOperands({getBatchVec(op.getOperand(0), lanes)});
      st.addTypes({batchVecType(resTy)});
      Operation *created = b.create(st);
      if (isa<FloatType>(resTy) && !isa<arith::UIToFPOp>(op))
        compilerinfra::propagateNumericalFlags({&op}, created);
      batchVecs[op.getResult(0)] = created->getResult(0);
      return true;
    }
    if (isa<arith::BitcastOp>(op)) {
      if (!canBatchVecType(op.getOperand(0).getType()))
        return false;
      batchVecs[op.getResult(0)] =
          makeOp(b, loc, "simd_bitcast",
                 {getBatchVec(op.getOperand(0), lanes)}, {batchVecType(resTy)})
              ->getResult(0);
      return true;
    }
    if (isa<arith::IndexCastOp, arith::SIToFPOp, arith::FPToSIOp>(op)) {
      if (!canBatchVecType(op.getOperand(0).getType()))
        return false;
      Value inVec = getBatchVec(op.getOperand(0), lanes);
      auto outVecTy = batchVecType(resTy);
      batchVecs[op.getResult(0)] =
          (inVec.getType() == outVecTy)
              ? inVec
              : makeOp(b, loc, "scalar_cast", {inVec}, {outVecTy})
                    ->getResult(0);
      return true;
    }
    if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
      if (!canBatchVecType(cmp.getLhs().getType()))
        return false;
      StringRef pred;
      switch (cmp.getPredicate()) {
      case arith::CmpIPredicate::eq:
        pred = "eq";
        break;
      case arith::CmpIPredicate::ne:
        pred = "ne";
        break;
      case arith::CmpIPredicate::slt:
        pred = "lt";
        break;
      case arith::CmpIPredicate::sle:
        pred = "le";
        break;
      case arith::CmpIPredicate::sgt:
        pred = "gt";
        break;
      case arith::CmpIPredicate::sge:
        pred = "ge";
        break;
      default:
        return false;
      }
      batchVecs[op.getResult(0)] =
          makeOp(b, loc, "simd_cmpi",
                 {getBatchVec(cmp.getLhs(), lanes),
                  getBatchVec(cmp.getRhs(), lanes)},
                 {batchVecType(b.getI1Type())},
                 {b.getNamedAttr("pred", b.getStringAttr(pred))})
              ->getResult(0);
      return true;
    }
    if (auto cmp = dyn_cast<arith::CmpFOp>(op)) {
      if (!canBatchVecType(cmp.getLhs().getType()))
        return false;
      if (cmp.getPredicate() == arith::CmpFPredicate::UNE &&
          cmp.getLhs().getType().isF32()) {
        Value lhsV = getBatchVec(cmp.getLhs(), lanes);
        if (cmp.getLhs() == cmp.getRhs()) {
          batchVecs[op.getResult(0)] = float32NaNMask(lhsV);
          return true;
        }
        Value rhsV = getBatchVec(cmp.getRhs(), lanes);
        Value oneV =
            makeOp(b, loc, "simd_cmpi", {lhsV, rhsV},
                   {batchVecType(b.getI1Type())},
                   {b.getNamedAttr("pred", b.getStringAttr("ne"))})
                ->getResult(0);
        Value nanMask =
            b.create<arith::OrIOp>(loc, float32NaNMask(lhsV),
                                   float32NaNMask(rhsV));
        batchVecs[op.getResult(0)] = b.create<arith::OrIOp>(loc, oneV, nanMask);
        return true;
      }
      StringRef pred;
      switch (cmp.getPredicate()) {
      case arith::CmpFPredicate::OEQ:
        pred = "eq";
        break;
      case arith::CmpFPredicate::ONE:
        pred = "ne";
        break;
      case arith::CmpFPredicate::OLT:
        pred = "lt";
        break;
      case arith::CmpFPredicate::OLE:
        pred = "le";
        break;
      case arith::CmpFPredicate::OGT:
        pred = "gt";
        break;
      case arith::CmpFPredicate::OGE:
        pred = "ge";
        break;
      default:
        return false;
      }
      batchVecs[op.getResult(0)] =
          makeOp(b, loc, "simd_cmpi",
                 {getBatchVec(cmp.getLhs(), lanes),
                  getBatchVec(cmp.getRhs(), lanes)},
                 {batchVecType(b.getI1Type())},
                 {b.getNamedAttr("pred", b.getStringAttr(pred))})
              ->getResult(0);
      return true;
    }
    if (auto sel = dyn_cast<arith::SelectOp>(op)) {
      if (!sel.getCondition().getType().isInteger(1) ||
          !canBatchVecType(sel.getTrueValue().getType()))
        return false;
      batchVecs[op.getResult(0)] =
          makeOp(b, loc, "simd_select",
                 {getBatchVec(sel.getCondition(), lanes),
                  getBatchVec(sel.getTrueValue(), lanes),
                  getBatchVec(sel.getFalseValue(), lanes)},
                 {batchVecType(resTy)})
              ->getResult(0);
      return true;
    }
    return false;
  }

  Value loadContiguousSlice(Value ptr, Value addr, Type elemTy, int64_t width) {
    auto vecTy = RankedTensorType::get({width}, elemTy);
    return makeOp(b, loc, "load_slice", {ptr, addr}, {vecTy},
                  {b.getNamedAttr("width", b.getI64IntegerAttr(width))})
        ->getResult(0);
  }

  Value activeLanes(int64_t width, int64_t valid, Value start = {}) {
    auto lanesTy = RankedTensorType::get({width}, b.getI32Type());
    auto maskTy = RankedTensorType::get({width}, b.getI1Type());
    auto widthAttr = b.getNamedAttr("width", b.getI64IntegerAttr(width));
    Value lanes =
        makeOp(b, loc, "simd_iota_add", {start ? start : constIdx(b, loc, 0)},
               {lanesTy}, {widthAttr})
            ->getResult(0);
    Value limit = b.create<arith::ConstantIntOp>(loc, valid, 32);
    return makeOp(b, loc, "simd_cmpi", {lanes, limit}, {maskTy},
                  {b.getNamedAttr("pred", b.getStringAttr("lt"))})->getResult(0);
  }

  Value emitSliceLoadGeneral(Value ptr, Value addr, Type vecTy, int64_t width,
                             int64_t valid, int64_t step, bool contig) {
    if (contig && valid == width)
      return makeOp(b, loc, "load_slice", {ptr, addr}, {vecTy},
                    {b.getNamedAttr("width", b.getI64IntegerAttr(width))})
          ->getResult(0);
    Type elemTy = cast<ShapedType>(vecTy).getElementType();
    if (contig) {
      int64_t bytes = elemTy.isIndex()
                          ? sizeof(int64_t)
                          : llvm::divideCeil(elemTy.getIntOrFloatBitWidth(), 8u);
      auto widthAttr = b.getNamedAttr("width", b.getI64IntegerAttr(width));
      Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(elemTy));
      Value pad = makeOp(b, loc, "splat_scalar", {zero}, {vecTy},
                         {widthAttr})->getResult(0);
      return makeOp(b, loc, "masked_slice",
                    {ptr, addr, activeLanes(width, valid), pad}, {vecTy},
                    {widthAttr, b.getNamedAttr("bytes", b.getI64IntegerAttr(bytes))})
          ->getResult(0);
    }
    Value slot =
        makeOp(b, loc, "acc_decl", {}, {vecTy},
               {b.getNamedAttr("width", b.getI64IntegerAttr(width))})
            ->getResult(0);
    auto *lLoop = makeOp(
        b, loc, "for_range",
        {constIdx(b, loc, 0), constIdx(b, loc, valid), constIdx(b, loc, 1)}, {},
        {}, 1);
    Block &lBb = lLoop->getRegion(0).emplaceBlock();
    Value laneIv = lBb.addArgument(b.getIndexType(), loc);
    {
      OpBuilder::InsertionGuard lg(b);
      b.setInsertionPointToEnd(&lBb);
      Value elemAddr = makeAddr(b, loc, ptr, {addr, laneIv}, {1, step});
      Value elem =
          makeOp(b, loc, "load_scalar", {ptr, elemAddr}, {elemTy})->getResult(0);
      makeOp(b, loc, "acc_insert_lane", {slot, laneIv, elem});
      makeOp(b, loc, "end");
    }
    return readSlot(slot);
  }

  void emitSliceStoreGeneral(Value ptr, Value addr, Value val, int64_t width,
                             int64_t valid, int64_t step, bool contig) {
    if (contig && valid == width) {
      makeOp(b, loc, "store_slice", {ptr, addr, val});
      return;
    }
    if (contig) {
      makeOp(b, loc, "masked_store", {ptr, addr, val, activeLanes(width, valid)}, {},
             {b.getNamedAttr("width", b.getI64IntegerAttr(width))});
      return;
    }
    Type elemTy = cast<ShapedType>(val.getType()).getElementType();
    auto *sLoop = makeOp(
        b, loc, "for_range",
        {constIdx(b, loc, 0), constIdx(b, loc, valid), constIdx(b, loc, 1)}, {},
        {}, 1);
    Block &sBb = sLoop->getRegion(0).emplaceBlock();
    Value laneIv = sBb.addArgument(b.getIndexType(), loc);
    OpBuilder::InsertionGuard sg(b);
    b.setInsertionPointToEnd(&sBb);
    Value elem =
        makeOp(b, loc, "extract_lane_dyn", {val, laneIv}, {elemTy})->getResult(0);
    Value elemAddr = makeAddr(b, loc, ptr, {addr, laneIv}, {1, step});
    makeOp(b, loc, "store_scalar", {ptr, elemAddr, elem});
    makeOp(b, loc, "end");
  }

  LogicalResult lowerSingleOp(Operation &op, IRMapping &map) {
    auto n = op.getName().getStringRef();
    auto kind = op.getName().stripDialect();
    if (kind == "lane_splat") {
      Value outOrig = op.getResult(0);
      Value in = map.lookup(op.getOperand(0));
      int64_t w = simdWidthOf(outOrig);
      Value res =
          makeOp(b, loc, "splat_scalar", {in}, {outOrig.getType()},
                 {b.getNamedAttr("width", b.getI64IntegerAttr(w))})
              ->getResult(0);
      map.map(outOrig, res);
      return success();
    }
    if (kind == "lane_vector") {
      Value native = makeOp(b, loc, "simd_bitcast",
          {map.lookup(op.getOperand(0))}, {op.getResult(0).getType()})->getResult(0);
      map.map(op.getResult(0), native);
      return success();
    }
    if (kind == "slice_read" || kind == "slice_write") {
      bool write = kind == "slice_write";
      Value origVec = write ? op.getOperand(0) : op.getResult(0);
      int64_t k = memberLen(origVec);
      Value origBase = op.getOperand(write ? 1 : 0);
      Value ptr = map.lookup(origBase);
      int64_t ax = op.getAttrOfType<IntegerAttr>("axis").getInt();
      auto allStrides = argArray(origBase, "cpu.strides");
      SmallVector<Value> coords;
      SmallVector<int64_t> coordStrides;
      for (auto [j, c] :
           llvm::enumerate(op.getOperands().drop_front(write ? 2 : 1))) {
        coords.push_back(map.lookup(c));
        coordStrides.push_back(allStrides[j + (int64_t(j) >= ax)]);
      }
      Value addr = makeAddr(b, loc, ptr, coords, coordStrides);
      int64_t w = std::max<int64_t>(
          1, llvm::PowerOf2Ceil(uint64_t(std::max<int64_t>(1, k))));
      int64_t step = allStrides[ax];
      bool contig = op.hasAttr("mojo_row.contiguous_simd");
      if (write) {
        emitSliceStoreGeneral(ptr, addr, map.lookup(origVec), w, k, step,
                              contig);
      } else {
        Value res = emitSliceLoadGeneral(ptr, addr, origVec.getType(), w, k,
                                         step, contig);
        map.map(origVec, res);
      }
      return success();
    }
    if (kind == "lane_sum") {
      Value origIn = op.getOperand(0);
      Value res =
          makeOp(b, loc, "lane_sum", {map.lookup(origIn)}, {b.getF32Type()})
              ->getResult(0);
      map.map(op.getResult(0), res);
      return success();
    }

    if (auto e2 = dyn_cast<math::Exp2Op>(op);
        e2 && bitEnumContainsAll(e2.getFastmath(), arith::FastMathFlags::afn) &&
        e2.getType().isF32()) {
      Value inVal = map.lookup(e2.getOperand());
      Value ln2Scalar = constF32(b, loc, 0.6931471824645996f);
      Value scaled =
          b.create<arith::MulFOp>(loc, inVal, ln2Scalar, e2.getFastmath());
      Value res =
          b.create<math::ExpOp>(loc, scaled, e2.getFastmath())->getResult(0);
      map.map(e2.getResult(), res);
      return success();
    }
    StringRef ns = op.getName().getDialectNamespace();
    if (ns == "vector" || isMemoryEffectFree(&op) || kind == "owner_atomic" ||
        isa<memref::LoadOp, memref::StoreOp>(op)) {
      if (op.getNumRegions())
        return op.emitError("expected a local operation");
      for (auto [i, v] : llvm::enumerate(op.getOperands()))
        if (!map.contains(v))
          return op.emitError("missing mapped operand ") << i
                 << " for local legalization";
      Operation *cloned = b.clone(op, map);
      // These scalar instructions are already assigned to a Mojo lane.
      // Keep arithmetic properties and discard the consumed CPU schedule.
      for (NamedAttribute attr : cloned->getDiscardableAttrDictionary())
        if (attr.getName().getValue().starts_with("cpu."))
          cloned->removeAttr(attr.getName());
      cloned->removeAttr("mojo_row.pack_scalars");
      return success();
    }
    return op.emitError("unsupported Mojo ordered instruction ") << n;
  }

};
} // namespace


namespace {
void bindOwnerOperations(func::FuncOp fn, OpBuilder &b,
                         llvm::iterator_range<Block::iterator> source,
                         IRMapping &mapping) {
  for (Operation &op : source)
    b.clone(op, mapping);
  for (auto [input, output] : mapping.getValueMap()) {
    auto oldType = dyn_cast<RankedTensorType>(input.getType());
    if (!oldType || oldType.hasStaticShape() || !intentdsl::kir::memberAxis(input))
      continue;
    int64_t extent = intentdsl::kir::memberExtent(fn, input, "cpu.shape");
    int64_t width = llvm::PowerOf2Ceil(uint64_t(std::max<int64_t>(1, extent)));
    output.setType(oldType.cloneWith(ArrayRef<int64_t>{width}, oldType.getElementType()));
  }
}

void bindOwnerExp(Operation &owner) {
  owner.walk([&](math::Exp2Op exp) {
    if (!exp.getType().isF32() ||
        !bitEnumContainsAll(exp.getFastmath(), arith::FastMathFlags::afn))
      return;
    OpBuilder b(exp);
    Location loc = exp.getLoc();
    Value scaled = b.create<arith::MulFOp>(
        loc, exp.getOperand(), constF32(b, loc, 0.6931471824645996f), exp.getFastmath());
    auto replacement = b.create<math::ExpOp>(loc, scaled, exp.getFastmath());
    exp.getResult().replaceAllUsesWith(replacement);
    exp.erase();
  });
}
} // namespace

static LogicalResult lowerMojoOrdered(Operation &task, RewriterBase &b) {
  auto fn = task.getParentOfType<func::FuncOp>();
  auto &space = task.getRegion(0).front().front();
  Location loc = space.getLoc();

  auto partitions = space.getAttrOfType<IntegerAttr>("cpu.column_partitions");
  int64_t owners =
      partitions ? partitions.getInt()
                 : space.getAttrOfType<IntegerAttr>("cpu.owners").getInt();
  auto ownerSpan = space.getAttrOfType<IntegerAttr>("cpu.task_owner_span");
  auto workerGrain = space.getAttrOfType<IntegerAttr>("cpu.worker_grain");
  auto cyclicWorkers = space.getAttrOfType<BoolAttr>("cpu.cyclic_workers");
  auto workerBatch = space.getAttrOfType<IntegerAttr>("cpu.worker_batch");
  if (!workerGrain || !cyclicWorkers || !workerBatch)
    return space.emitError("missing CPU worker schedule");
  int64_t grain = workerGrain.getInt();
  bool useCyclic = cyclicWorkers.getValue();
  int64_t ownerStep = workerBatch.getInt();
  bool projected = space.hasAttr("cpu.explicit_owner_group");
  auto windowAttr = space.getAttrOfType<IntegerAttr>("cpu.batch_score_window");
  auto foldTile = space.getAttrOfType<DenseI64ArrayAttr>("cpu.fold_tile");
  if (ownerStep > 1 && !projected)
    return space.emitError("missing explicit CPU owner group for Mojo");
  VectorType foldPanel;
  if (foldTile)
    space.walk([&](vector::ContractionOp op) {
      foldPanel = op.getLhsType();
      return WalkResult::interrupt();
    });
  if (foldTile && !foldPanel)
    return space.emitError("selected weighted fold has no CPU panel");

  Operation *foundLocalBuf = nullptr;
  for (Operation &op : space.getRegion(0).front()) {
    if (op.getName().getStringRef() == "cpu.local_buffer" &&
        !op.hasAttr("cpu.group_once")) {
      foundLocalBuf = &op;
      break;
    }
  }

  OrderedLowerer lowerer{fn, b, loc};
  auto projection = intentdsl::cpu::readProjectionOperands(space);
  auto &panel = projection.scores;
  bool matrixScores = panel && panel->dot->hasAttr("cpu.group_score_load");
  bool brg = matrixScores || bool(foldPanel);
  auto valuePanel = brg && projection.valueContract ? projection.values : std::nullopt;
  if (brg && projection.valueContract && !valuePanel)
    return space.emitError("weighted contraction has no proven value view");
  bool pv = bool(valuePanel);
  bool packedPV = pv && panel->element.isBF16();
  bool checkFinite =
      pv && llvm::any_of(space.getRegion(0).front(), [](Operation &op) {
        return op.getName().getStringRef() == "cpu.all_finite";
      });
  if (space.hasAttr("cpu.value_width") && !pv)
    return space.emitError("selected value panel has no explicit contraction");
  bool usesStack = space.walk([](Operation *op) {
    return isa<memref::AllocaOp>(op) || op->getName().getStringRef() == "cpu.local_buffer"
        ? WalkResult::interrupt() : WalkResult::advance();
  }).wasInterrupted();

  OperationState progState(loc, "mojo_row.ordered_program");
  progState.addAttribute("grain", b.getI64IntegerAttr(grain));
  if (windowAttr) {
    progState.addAttribute("owner_batch", b.getI64IntegerAttr(ownerStep));
    progState.addAttribute("window_slots", windowAttr);
  }
  progState.addRegion();
  progState.addRegion();
  Operation *prog = b.create(progState);

  // Region 0: row.mojo
  Block &kOuter = prog->getRegion(0).emplaceBlock();
  b.setInsertionPointToEnd(&kOuter);
  SmallVector<Attribute> hostArgTypes;
  auto privateColumns =
      space.getAttrOfType<DenseI64ArrayAttr>("cpu.private_columns");
  for (auto arg : fn.getArguments())
    hostArgTypes.push_back(TypeAttr::get(arg.getType()));

  auto *ownerFn =
      makeOp(b, loc, "owner_fn", {}, {},
             {b.getNamedAttr("user_arity",
                             b.getI64IntegerAttr(fn.getNumArguments())),
              b.getNamedAttr("uses_stack", b.getBoolAttr(usesStack)),
              b.getNamedAttr("owners", b.getI64IntegerAttr(owners))},
             1);
  makeOp(b, loc, "end");

  Block &fnBb = ownerFn->getRegion(0).emplaceBlock();
  SmallVector<Value> paramVals;
  for (auto arg : fn.getArguments())
    paramVals.push_back(fnBb.addArgument(arg.getType(), loc));
  Value loArg = fnBb.addArgument(b.getI64Type(), loc);
  Value hiArg = fnBb.addArgument(b.getI64Type(), loc);
  if (brg) {
    prog->setAttr("brgemm", b.getUnitAttr());
    ownerFn->setAttr("brgemm", b.getUnitAttr());
    fnBb.addArgument(b.getIndexType(), loc);
    fnBb.addArgument(b.getIndexType(), loc);
    if (packedPV || checkFinite) {
      ownerFn->setAttr("packed_values", b.getUnitAttr());
      if (!packedPV)
        ownerFn->setAttr("value_type", TypeAttr::get(panel->element));
      fnBb.addArgument(b.getIndexType(), loc);
      if (checkFinite) {
        ownerFn->setAttr("check_finite", b.getUnitAttr());
        auto slot = cast<BlockArgument>(valuePanel->read->getOperand(0));
        ownerFn->setAttr("finite_value_slot", b.getI64IntegerAttr(slot.getArgNumber()));
        fnBb.addArgument(b.getI32Type(), loc);
      }
    }
  }

  b.setInsertionPointToEnd(&fnBb);

  Block &ownerBody = space.getRegion(0).front();
  auto *setupEnd = intentdsl::cpu::taskSetupEnd(ownerBody);
  IRMapping taskValues;
  taskValues.map(fn.getArguments(), paramVals);
  if (setupEnd != &ownerBody.front()) {
    if (ownerSpan) {
      Value cursor = b.create<arith::IndexCastOp>(loc, b.getIndexType(), loArg);
      auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
      for (unsigned ax : intentdsl::cpu::ownerRadices(space)) {
        int64_t extent = std::max<int64_t>(1,
            lowerer.argArray(space.getOperand(ax), "cpu.shape")[axes[ax]]);
        Value radix = constIdx(b, loc, extent);
        Value rem = b.create<arith::RemSIOp>(loc, cursor, radix);
        taskValues.map(ownerBody.getArgument(ax), rem);
        cursor = b.create<arith::DivSIOp>(loc, cursor, radix);
      }
    }
    bindOwnerOperations(fn, b, llvm::make_range(ownerBody.begin(), setupEnd->getIterator()),
                        taskValues);
  }

  Value loInt = b.create<arith::IndexCastOp>(loc, b.getIndexType(), loArg);
  Value hiInt = b.create<arith::IndexCastOp>(loc, b.getIndexType(), hiArg);
  auto &srcBody = space.getRegion(0).front();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto innerAttr = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");

  Value scalarLo = loInt;
  if (ownerStep == 1 && !brg && !pv && !windowAttr && !foundLocalBuf &&
      !useCyclic && !privateColumns && axes && axes.size() == 1 &&
      srcBody.getNumArguments() == 1) {
    if (auto width =
            space.getAttrOfType<IntegerAttr>("cpu.owner_vector_lanes")) {
      auto ownerArg = srcBody.getArgument(0);
      int64_t flatW = width.getInt();
      bool owUsedAsVecVal = space.hasAttr("cpu.owner_vector_iota");
      // Hoist owner-invariant scalar operations once before the SIMD loops.
      IRMapping invMap;
      for (auto [origArg, newParam] : llvm::zip(fn.getArguments(), paramVals))
        invMap.map(origArg, newParam);
      for (Operation &bop : srcBody.without_terminator()) {
        bool dep = bop.hasAttr("cpu.vector_member");
        if (!dep) {
          if (failed(lowerer.lowerSingleOp(bop, invMap)))
            return failure();
        }
      }

      auto emitFlatVecAt = [&](Value baseOwner) -> LogicalResult {
        int64_t savedB = lowerer.batch;
        bool savedSimd = lowerer.batchSimd;
        BlockArgument savedIn = lowerer.innerOwnerArg;
        auto savedBV = std::move(lowerer.batchVecs);
        lowerer.batch = flatW;
        lowerer.batchSimd = true;
        lowerer.innerOwnerArg = ownerArg;
        lowerer.batchVecs.clear();
        SmallVector<IRMapping, 32> vLanes(flatW, invMap);
        for (int64_t l = 0; l < flatW; ++l)
          vLanes[l].map(ownerArg, baseOwner);
        if (owUsedAsVecVal) {
          Value baseI64 =
              b.create<arith::IndexCastOp>(loc, b.getI64Type(), baseOwner);
          lowerer.batchVecs[ownerArg] =
              makeOp(b, loc, "simd_iota_add", {baseI64},
                     {RankedTensorType::get({flatW}, b.getI64Type())},
                     {b.getNamedAttr("width", b.getI64IntegerAttr(flatW))})
                  ->getResult(0);
        }
        for (Operation &bop : srcBody.without_terminator()) {
          bool dep = bop.hasAttr("cpu.vector_member");
          if (!dep)
            continue;
          if (!lowerer.tryLowerBatchVecOp(bop, vLanes))
            return bop.emitError("unexpected scalar fallback in flat SIMD loop");
        }
        lowerer.batch = savedB;
        lowerer.batchSimd = savedSimd;
        lowerer.innerOwnerArg = savedIn;
        lowerer.batchVecs = std::move(savedBV);
        return success();
      };

      Value c0 = constIdx(b, loc, 0), cW = constIdx(b, loc, flatW),
            c4W = constIdx(b, loc, 4 * flatW);
      Value safeHi =
          b.create<arith::MinSIOp>(loc, hiInt, constIdx(b, loc, owners));
      Value span = b.create<arith::SubIOp>(loc, safeHi, loInt);
      Value ge4W =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, span, c4W);
      Value span4 = b.create<arith::SelectOp>(
          loc, ge4W,
          b.create<arith::MulIOp>(loc, b.create<arith::DivSIOp>(loc, span, c4W),
                                  c4W),
          c0);
      Value vecEnd4 = b.create<arith::AddIOp>(loc, loInt, span4);

      auto *vLoop4 =
          makeOp(b, loc, "for_range", {loInt, vecEnd4, c4W}, {}, {}, 1);
      Block &vBb4 = vLoop4->getRegion(0).emplaceBlock();
      Value iv4 = vBb4.addArgument(b.getIndexType(), loc);
      {
        OpBuilder::InsertionGuard g4(b);
        b.setInsertionPointToEnd(&vBb4);
        for (int64_t u = 0; u < 4; ++u) {
          if (failed(emitFlatVecAt(addIdx(b, loc, iv4, u * flatW))))
            return failure();
        }
        makeOp(b, loc, "end");
      }

      Value remSpan = b.create<arith::SubIOp>(loc, safeHi, vecEnd4);
      Value geW =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, remSpan, cW);
      Value span1 = b.create<arith::SelectOp>(
          loc, geW,
          b.create<arith::MulIOp>(
              loc, b.create<arith::DivSIOp>(loc, remSpan, cW), cW),
          c0);
      Value vecEnd1 = b.create<arith::AddIOp>(loc, vecEnd4, span1);

      auto *vLoop1 =
          makeOp(b, loc, "for_range", {vecEnd4, vecEnd1, cW}, {}, {}, 1);
      Block &vBb1 = vLoop1->getRegion(0).emplaceBlock();
      Value iv1 = vBb1.addArgument(b.getIndexType(), loc);
      {
        OpBuilder::InsertionGuard g1(b);
        b.setInsertionPointToEnd(&vBb1);
        if (failed(emitFlatVecAt(iv1)))
          return failure();
        makeOp(b, loc, "end");
      }
      scalarLo = vecEnd1;
    }
  }

  auto *ownerLoop = makeOp(
      b, loc, "for_range", {scalarLo, hiInt, constIdx(b, loc, ownerStep)}, {}, {}, 1);
  Block &oBb = ownerLoop->getRegion(0).emplaceBlock();
  Value owner = oBb.addArgument(b.getIndexType(), loc);

  b.setInsertionPointToEnd(&oBb);
  int64_t pitch = 1;
  for (unsigned ax : intentdsl::cpu::ownerRadices(space)) {
    int64_t ext = std::max<int64_t>(
        1, lowerer.argArray(space.getOperand(ax), "cpu.shape")[axes[ax]]);
    auto padded = pitch == 1 && innerAttr && ax == unsigned(innerAttr.getInt())
                      ? space.getAttrOfType<IntegerAttr>("cpu.owner_pitch")
                      : IntegerAttr{};
    if (padded)
      ext = padded.getInt();
    Value base =
        pitch == 1
            ? owner
            : (llvm::isPowerOf2_64(uint64_t(pitch))
                   ? b.create<arith::ShRUIOp>(
                          loc, owner,
                          constIdx(b, loc, llvm::Log2_64(uint64_t(pitch))))
                         .getResult()
                   : b.create<arith::DivSIOp>(loc, owner, constIdx(b, loc, pitch))
                         .getResult());
    Value coord =
        ext <= 1
            ? constIdx(b, loc, 0)
            : (llvm::isPowerOf2_64(uint64_t(ext))
                   ? b.create<arith::AndIOp>(loc, base, constIdx(b, loc, ext - 1))
                         .getResult()
                   : b.create<arith::RemSIOp>(loc, base, constIdx(b, loc, ext))
                         .getResult());
    taskValues.map(srcBody.getArgument(ax), coord);
    pitch *= ext;
  }

  bindOwnerOperations(fn, b, llvm::make_range(setupEnd->getIterator(),
                                              srcBody.getTerminator()->getIterator()), taskValues);
  makeOp(b, loc, "end");
  b.setInsertionPointToEnd(&fnBb);
  if (brg)
    makeOp(b, loc, "panel_return", {}, {},
           {b.getNamedAttr("code", b.getI32IntegerAttr(0))});
  makeOp(b, loc, "end");
  bindOwnerExp(*ownerFn);

  // Region 1: entry.c (structured C host function + OpenMP loop + kernel call)
  Block &hBb = prog->getRegion(1).emplaceBlock();
  b.setInsertionPointToEnd(&hBb);
  std::set<std::pair<std::string, std::string>> atomics;
  space.walk([&](Operation *op) {
    if (op->getName().stripDialect() == "owner_atomic")
      atomics.emplace(op->getAttrOfType<StringAttr>("kind").str(),
                      op->getAttrOfType<StringAttr>("ordering").str());
  });
  SmallVector<Attribute> atomicKinds, atomicOrderings;
  for (const auto &[kind, ordering] : atomics) {
    atomicKinds.push_back(b.getStringAttr(kind));
    atomicOrderings.push_back(b.getStringAttr(ordering));
  }
  SmallVector<NamedAttribute, 6> cFnAttrs{
      b.getNamedAttr("arg_types", b.getArrayAttr(hostArgTypes))};
  if (!atomicKinds.empty()) {
    cFnAttrs.push_back(
        b.getNamedAttr("atomic_kinds", b.getArrayAttr(atomicKinds)));
    cFnAttrs.push_back(
        b.getNamedAttr("atomic_orderings", b.getArrayAttr(atomicOrderings)));
  }
  if (checkFinite)
    cFnAttrs.push_back(b.getNamedAttr("check_finite", b.getUnitAttr()));
  if (pv && space.hasAttr("cpu.worker_output_ftz"))
    cFnAttrs.push_back(b.getNamedAttr("worker_output_ftz", b.getUnitAttr()));
  auto *cFn = makeOp(b, loc, "c_host_fn", {}, {}, cFnAttrs, 1);
  makeOp(b, loc, "end");

  Block &cFnBb = cFn->getRegion(0).emplaceBlock();
  b.setInsertionPointToEnd(&cFnBb);
  if (brg) {
    cFn->setAttr("brgemm", b.getUnitAttr());
    makeOp(b, loc, "owner_brgemm_plan", {}, {},
           {b.getNamedAttr(
                "rows", b.getI64IntegerAttr(foldTile ? ownerStep : panel->tokens)),
            b.getNamedAttr("cols",
                           b.getI64IntegerAttr(foldTile ? foldTile[1] : ownerStep)),
            b.getNamedAttr("dtype",
                           b.getI64IntegerAttr(
                               foldPanel ? (foldPanel.getElementType().isBF16() ? 1 : 2)
                               : panel->element.isF32() ? 0
                               : panel->element.isF16() ? 2
                                                        : 1)),
            b.getNamedAttr("depth", b.getI64IntegerAttr(
                                        foldPanel ? foldPanel.getDimSize(1)
                                        : panel->element.isF32()
                                            ? panel->depth
                                            : panel->depth & ~int64_t(1)))});
  }
  if (packedPV || checkFinite) {
    auto &value = *valuePanel;
    cFn->setAttr("packed_values", b.getUnitAttr());
    auto arg = cast<BlockArgument>(value.read->getOperand(0));
    if (!packedPV)
      cFn->setAttr("borrowed_values", b.getUnitAttr());
    auto *pack = makeOp(b, loc, "pack_value_table", {}, {},
           {b.getNamedAttr("ci.implementation",
                           b.getStringAttr(packedPV ? "exits/mojo::pack-bf16-rows"
                                                   : "exits/mojo::check-value-rows")),
            b.getNamedAttr("slot", b.getI64IntegerAttr(arg.getArgNumber())),
            b.getNamedAttr("rows",
                           b.getI64IntegerAttr(value.elements / value.columns)),
            b.getNamedAttr("columns", b.getI64IntegerAttr(value.columns)),
            b.getNamedAttr("plane_rows", b.getI64IntegerAttr(value.tokens))});
    if (!packedPV)
      pack->setAttr("value_type", TypeAttr::get(panel->element));
    else if (value.tokens % 2)
      pack->setAttr("packed_plane_rows", b.getI64IntegerAttr(value.tokens + 1));
    if (checkFinite)
      pack->setAttr("check_finite", b.getUnitAttr());
  }
  bool direct = !brg && !privateColumns && owners > 0 && owners <= grain;
  auto *ompFor = direct ? nullptr : makeOp(
      b, loc, "c_omp_for", {}, {},
      {b.getNamedAttr("count", b.getI64IntegerAttr(owners)),
       b.getNamedAttr("grain", b.getI64IntegerAttr(grain)),
       b.getNamedAttr("cyclic", b.getBoolAttr(useCyclic))},
      1);
  if (ompFor) {
    makeOp(b, loc, "end");
    if (privateColumns)
      ompFor->setAttr("private_columns", privateColumns);
    if (brg)
      ompFor->setAttr("brgemm", b.getUnitAttr());
    b.setInsertionPointToEnd(&ompFor->getRegion(0).emplaceBlock());
  }
  SmallVector<NamedAttribute, 6> callAttrs{
      b.getNamedAttr("arity", b.getI64IntegerAttr(fn.getNumArguments())),
      b.getNamedAttr("cyclic", b.getBoolAttr(useCyclic)),
      b.getNamedAttr("count", b.getI64IntegerAttr(owners)),
      b.getNamedAttr("grain", b.getI64IntegerAttr(grain))};
  if (privateColumns)
    callAttrs.push_back(
        b.getNamedAttr("private_slot", b.getI64IntegerAttr(privateColumns[0])));
  auto *invoke = makeOp(b, loc, "c_owner_call", {}, {}, callAttrs);
  if (direct)
    invoke->setAttr("direct", b.getUnitAttr());
  if (brg)
    invoke->setAttr("brgemm", b.getUnitAttr());
  if (packedPV || checkFinite)
    invoke->setAttr("packed_values", b.getUnitAttr());
  if (checkFinite)
    invoke->setAttr("check_finite", b.getUnitAttr());
  if (pv && space.hasAttr("cpu.worker_output_ftz"))
    invoke->setAttr("flush_output_denormals", b.getUnitAttr());
  makeOp(b, loc, "end");

  bindNaturalExp(*prog, b);
  return success();
}

namespace {
Operation *ownerFunction(Operation *op) {
  for (auto *parent = op->getParentOp(); parent; parent = parent->getParentOp())
    if (parent->getName().getStringRef() == "mojo_row.owner_fn")
      return parent;
  return nullptr;
}

struct OwnerMember : RewritePattern {
  OwnerMember(MLIRContext *ctx, StringRef name) : RewritePattern(name, 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rw) const override {
    if (!ownerFunction(op))
      return failure();
    auto fn = op->getParentOfType<func::FuncOp>();
    IRMapping operands;
    operands.map(op->getOperands(), op->getOperands());
    if (op->getName().getStringRef() == "cpu.lane_vector") {
      Value input = op->getOperand(0);
      auto inType = cast<VectorType>(input.getType());
      int64_t width = cast<RankedTensorType>(op->getResult(0).getType()).getNumElements();
      if (width != inType.getNumElements()) {
        auto read = input.getDefiningOp<vector::TransferReadOp>();
        if (!read || read.getMask() || !read.isDimInBounds(0) ||
            !read.getPermutationMap().isMinorIdentity() || width < inType.getNumElements())
          return rw.notifyMatchFailure(op, "the narrow member needs an in-bounds transfer");
        auto reg = VectorType::get({width}, inType.getElementType());
        Value live = rw.create<arith::ConstantIndexOp>(op->getLoc(), inType.getNumElements());
        Value mask = rw.create<vector::CreateMaskOp>(
            op->getLoc(), reg.clone(rw.getI1Type()), ValueRange{live});
        Value padded = rw.create<vector::TransferReadOp>(
            op->getLoc(), reg, read.getSource(), read.getIndices(), read.getPermutationMap(),
            read.getPadding(), mask, rw.getBoolArrayAttr({true}));
        operands.map(input, padded);
      }
    }
    OrderedLowerer lowerer{fn, rw, op->getLoc()};
    if (failed(lowerer.lowerSingleOp(*op, operands)))
      return failure();
    SmallVector<Value> results;
    for (Value value : op->getResults())
      results.push_back(operands.lookup(value));
    rw.replaceOp(op, results);
    return success();
  }
};

struct OwnerStackBuffer : RewritePattern {
  OwnerStackBuffer(MLIRContext *ctx, StringRef name) : RewritePattern(name, 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rw) const override {
    auto *owner = ownerFunction(op);
    auto type = dyn_cast<MemRefType>(op->getResult(0).getType());
    if (!owner || !type || !type.hasStaticShape() || !type.getLayout().isIdentity())
      return failure();
    int64_t count = type.getNumElements();
    SmallVector<NamedAttribute> attrs{
        rw.getNamedAttr("dtype", TypeAttr::get(type.getElementType())),
        rw.getNamedAttr("count", rw.getI64IntegerAttr(count))};
    if (auto role = op->getAttrOfType<StringAttr>("role");
        role && (role == "score_window" || role == "packed_queries" || role == "score_cache"))
      attrs.push_back(rw.getNamedAttr("role", role));
    Value pointer;
    {
      OpBuilder::InsertionGuard guard(rw);
      rw.setInsertionPointToStart(&owner->getRegion(0).front());
      pointer = makeOp(rw, op->getLoc(), "stack_alloc", {}, rw.getIndexType(), attrs)
                    ->getResult(0);
    }
    rw.replaceOpWithNewOp<UnrealizedConversionCastOp>(op, type, pointer);
    return success();
  }
};

struct OwnerFinite : RewritePattern {
  explicit OwnerFinite(MLIRContext *ctx) : RewritePattern("cpu.all_finite", 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rw) const override {
    auto *owner = ownerFunction(op);
    if (!owner)
      return failure();
    auto slot = owner->getAttrOfType<IntegerAttr>("finite_value_slot");
    if (!slot) {
      rw.replaceOpWithNewOp<arith::ConstantIntOp>(op, 0, 1);
      return success();
    }
    auto args = owner->getRegion(0).front().getArguments();
    auto arity = owner->getAttrOfType<IntegerAttr>("user_arity").getInt();
    if (args.size() != size_t(arity + 6) || op->getOperand(0) != args[slot.getInt()])
      return op->emitError("missing finiteness check for the packed view");
    auto zero = rw.create<arith::ConstantIntOp>(op->getLoc(), 0, 32);
    rw.replaceOpWithNewOp<arith::CmpIOp>(
        op, arith::CmpIPredicate::eq, args.back(), zero);
    return success();
  }
};

struct OwnerRegion : OpRewritePattern<scf::ExecuteRegionOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ExecuteRegionOp op,
                                PatternRewriter &rw) const override {
    if (!ownerFunction(op) || !llvm::hasSingleElement(op.getRegion()))
      return failure();
    auto &block = op.getRegion().front();
    auto yield = cast<scf::YieldOp>(block.getTerminator());
    SmallVector<Value> results(yield.getOperands());
    rw.eraseOp(yield);
    rw.inlineBlockBefore(&block, op);
    rw.replaceOp(op, results);
    return success();
  }
};

struct RealizeOwnerTask : RewritePattern {
  RealizeOwnerTask(MLIRContext *ctx, const TargetProfile &profile)
      : RewritePattern("cpu.owner_task", 1, ctx), profile(profile) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rw) const override {
    auto *facts = profile.services.get<intentdsl::CallFacts>();
    auto *machine = profile.services.get<intentdsl::cpu::RowMachine>();
    if (!facts || !machine)
      return rw.notifyMatchFailure(op, "missing Mojo call facts or CPU machine");
    if (failed(memberAccesses(op->getParentOfType<func::FuncOp>(), true)) ||
        failed(lowerMojoOrdered(*op, rw)))
      return failure();
    rw.setInsertionPoint(op);
    auto done = rw.create<arith::ConstantIndexOp>(op->getLoc(), 0);
    done->setAttr("cpu.synchronous_completion", rw.getUnitAttr());
    rw.replaceOp(op, done.getResult());
    return success();
  }

  const TargetProfile &profile;
};
} // namespace

void registerOwnerTaskPatterns(Unit &unit, DialectGate &gate) {
  gate.illegalOps.insert("cpu.owner_task");
  gate.illegalOps.insert("cpu.join");
  std::vector<std::string> memberRoots = {
      "cpu.slice_read", "cpu.slice_write", "cpu.lane_splat", "cpu.lane_vector",
      "cpu.lane_sum", "cpu.local_buffer", "cpu.all_finite", "memref.alloca",
      scf::ExecuteRegionOp::getOperationName().str()};
  gate.illegalOps.insert(memberRoots.begin(), memberRoots.end());
  unit.patterns.push_back(
      {{"owner-member", "mojo@realized", PatternKind::Rewrite, std::move(memberRoots),
        [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &) {
          auto *ctx = patterns.getContext();
          for (auto name : {"cpu.slice_read", "cpu.slice_write", "cpu.lane_splat",
                            "cpu.lane_vector", "cpu.lane_sum"})
            patterns.add<OwnerMember>(ctx, name);
          patterns.add<OwnerStackBuffer>(ctx, "cpu.local_buffer");
          patterns.add<OwnerStackBuffer>(ctx, "memref.alloca");
          patterns.add<OwnerFinite, OwnerRegion>(ctx);
        }, true, {}, {}}, COMPILERINFRA_SOURCE});
  unit.patterns.push_back(
      {{"owner-task", "mojo@realized", PatternKind::Rewrite,
        {"cpu.owner_task", "cpu.join"},
        [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &profile) {
          patterns.add<RealizeOwnerTask>(patterns.getContext(), profile);
          patterns.add<intentdsl::cpu::JoinSynchronousTask>(patterns.getContext());
        }, true, {},
        [](DialectRegistry &r) {
          r.insert<intentdsl::rowmojo::RowMojoDialect, arith::ArithDialect,
                   math::MathDialect, scf::SCFDialect>();
        }}, COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
