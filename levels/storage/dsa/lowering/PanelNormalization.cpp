#include "PanelTiling.h"
#include "intentdsl/levels/algorithm/kir/ir/OnlineNormalization.h"

namespace intentdsl::dsa::panel {
namespace {
Value exponential(OpBuilder &b, Location loc, DictionaryAttr math, Value x) {
  OperationState exp(loc, math.getAs<StringAttr>("exponent").getValue());
  exp.addOperands(x);
  exp.addTypes(x.getType());
  if (Attribute flags = math.get("exp_flags"))
    exp.addAttribute("fastmath", flags);
  if (Attribute mode = math.get("denormal-fp-math"))
    exp.addAttribute("denormal-fp-math", mode);
  return b.create(exp)->getResult(0);
}

arith::FastMathFlags flags(DictionaryAttr math, StringRef name) {
  auto value = math.getAs<arith::FastMathFlagsAttr>(name);
  return value ? value.getValue() : arith::FastMathFlags::none;
}
} // namespace

void PanelTiling::prepareOnlineMass() {
  OpBuilder::InsertionGuard guard(b);
  for (auto loop : llvm::make_early_inc_range(
           space.getRegion(0).front().getOps<scf::ForOp>())) {
    if (auto offset = loop->getAttrOfType<IntegerAttr>("dsa.online_mass_offset")) {
      b.setInsertionPoint(loop);
      onlineMass = nramPtr(storage, cI64(offset.getInt()), b.getF32Type());
      fillVec(onlineMass, cI64(M), cF32(0));
      fence(FenceScope::Compute);
    }
    if (loop->hasAttr("dsa.online_mass_result") && loop.getNumResults() == 1) {
      // Keep the shared local mass live for the epilogue. A mass-only replay
      // has no other effects or carries to materialize.
      b.setInsertionPoint(loop);
      auto cached = b.create<UnrealizedConversionCastOp>(
          loc, loop.getResultTypes(), onlineMass);
      buffers[cached.getResult(0)] = {onlineMass, {}, true, false, 0, 0};
      b.replaceOp(loop, cached.getResults());
    }
  }
}

void PanelTiling::finishOnlineMass(Strip &s) {
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointAfter(s.tiles);
  Value peak = buffers.lookup(s.tiles.getResult(0)).buffer;
  Value negInf = cF32(-std::numeric_limits<float>::infinity());
  ifThen(lt(s.lower, s.upper), [&] {
    forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
      auto allNegInf = b.create<arith::CmpFOp>(
          loc, arith::CmpFPredicate::OEQ, loadAt(peak, r), negInf);
      ifThen(allNegInf, [&] {
        storeAt(onlineMass, r, cF32(std::numeric_limits<float>::quiet_NaN()));
      });
    });
    fence(FenceScope::All);
  });
}

void PanelTiling::updateOnlineMass(Operation &maximum, Strip &s, Value peak,
                                   Value scores) {
  auto math = s.tiles->getAttrOfType<DictionaryAttr>("dsa.online_math");
  auto subFlags = flags(math, "sub_flags"), addFlags = flags(math, "add_flags");
  Value zero = cF32(0), negInf = cF32(-std::numeric_limits<float>::infinity());
  Value rows = cI64(M), width = cI64(S), cells = cI64(M * S);
  auto rowAddress = [&](Value buffer, Value row) {
    return offset(buffer, mul(row, width));
  };
  auto empty = [&](Value current) -> Value {
    return b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, current, negInf);
  };
  auto select = [&](Value pred, Value a, Value c) -> Value {
    return b.create<arith::SelectOp>(loc, pred, a, c);
  };
  ifThenElse(s.full, {}, [&] { transfer(padding, scores, cells); }, [&] {
    fillVec(padding, cells, negInf);
    fence(FenceScope::Compute);
    forLoop(cI64(0), rows, cI64(1), [&](Value r) {
      transfer(rowAddress(padding, r), rowAddress(scores, r), s.count);
    });
  });
  fence(FenceScope::Transfer);
  emitPanelReduction(b, maximum, panelRedOut, panelWork, padding, rows,
                     width, width, {}, 0);
  fence(FenceScope::Compute);
  forLoop(cI64(0), rows, cI64(1), [&](Value r) {
    Value next = b.create<arith::MaxNumFOp>(
        loc, loadAt(peak, r), loadAt(panelRedOut, r));
    storeAt(panelRedOut, r, next);
    Value origin = select(empty(next), zero, next);
    auto shift = b.create<arith::SubFOp>(loc, zero, origin, subFlags);
    auto row = rowAddress(padding, r);
    emitLocalMap(b, *shift, row, width, true, {row, origin});
    b.eraseOp(shift);
  });
  fence(FenceScope::All);
  Value exp = exponential(b, loc, math, zero);
  emitLocalMap(b, *exp.getDefiningOp(), padding, cells, true, {padding}, {},
               panelWork);
  b.eraseOp(exp.getDefiningOp());
  fence(FenceScope::Compute);
  auto sum = b.create<arith::AddFOp>(loc, zero, cF32(1), addFlags);
  emitPanelReduction(b, *sum, convTmp, panelWork, padding, rows, width, width,
                     {}, 0);
  b.eraseOp(sum);
  fence(FenceScope::All);
  forLoop(cI64(0), rows, cI64(1), [&](Value r) {
    Value oldPeak = loadAt(peak, r), next = loadAt(panelRedOut, r);
    Value origin = select(empty(next), zero, next);
    Value alpha = kir::normalizationAlpha(
        oldPeak, origin, zero, empty, select, [&](Value a, Value c) {
          return exponential(b, loc, math,
                             b.create<arith::SubFOp>(loc, a, c, subFlags));
        });
    Value mass = kir::mergeNormalizationCarry(
        loadAt(onlineMass, r), alpha, loadAt(convTmp, r),
        [&](Value a, Value c) -> Value { return b.create<arith::MulFOp>(loc, a, c); },
        [&](Value a, Value c) -> Value { return b.create<arith::AddFOp>(loc, a, c, addFlags); });
    storeAt(onlineMass, r, mass);
    storeAt(peak, r, next);
  });
  fence(FenceScope::All);
}
} // namespace intentdsl::dsa::panel
