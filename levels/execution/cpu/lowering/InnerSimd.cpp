#include "intentdsl/levels/execution/cpu/ir/InnerSimd.h"
#include "compilerinfra/Proofs.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include <algorithm>

namespace intentdsl::cpu {
using namespace mlir;

int64_t dimOfCpuView(func::FuncOp fn, Value view, StringRef attrName,
                     int64_t dimIdx) {
  auto ba = dyn_cast<BlockArgument>(view);
  if (!ba || !fn || ba.getOwner() != &fn.front())
    return 0;
  auto arr = fn.getArgAttrOfType<DenseI64ArrayAttr>(ba.getArgNumber(), attrName);
  if (!arr || dimIdx < 0 || size_t(dimIdx) >= arr.size())
    return 0;
  return arr[dimIdx];
}

std::optional<int64_t> staticCpuIndexVal(func::FuncOp fn, Value v,
                                         unsigned depth) {
  if (!v || !depth)
    return std::nullopt;
  if (auto cst = getConstantIntValue(v))
    return *cst;
  if (auto d = v.getDefiningOp<memref::DimOp>()) {
    if (auto ax = d.getConstantIndex())
      return dimOfCpuView(fn, d.getSource(), "cpu.shape", int64_t(*ax));
  }
  if (auto ic = v.getDefiningOp<arith::IndexCastOp>())
    return staticCpuIndexVal(fn, ic.getIn(), depth - 1);
  if (auto add = v.getDefiningOp<arith::AddIOp>()) {
    auto a = staticCpuIndexVal(fn, add.getLhs(), depth - 1);
    auto b = staticCpuIndexVal(fn, add.getRhs(), depth - 1);
    int64_t res = 0;
    if (a && b && !__builtin_add_overflow(*a, *b, &res))
      return res;
  }
  if (auto sub = v.getDefiningOp<arith::SubIOp>()) {
    auto a = staticCpuIndexVal(fn, sub.getLhs(), depth - 1);
    auto b = staticCpuIndexVal(fn, sub.getRhs(), depth - 1);
    int64_t res = 0;
    if (a && b && !__builtin_sub_overflow(*a, *b, &res))
      return res;
  }
  if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
    auto a = staticCpuIndexVal(fn, mul.getLhs(), depth - 1);
    auto b = staticCpuIndexVal(fn, mul.getRhs(), depth - 1);
    int64_t res = 0;
    if (a && b && !__builtin_mul_overflow(*a, *b, &res))
      return res;
  }
  return std::nullopt;
}

std::optional<int64_t> maxStaticCpuIndexVal(func::FuncOp fn, Value v,
                                            unsigned depth) {
  if (!v || !depth)
    return std::nullopt;
  if (auto exact = staticCpuIndexVal(fn, v, depth))
    return *exact;
  if (auto mn = v.getDefiningOp<arith::MinSIOp>()) {
    auto a = maxStaticCpuIndexVal(fn, mn.getLhs(), depth - 1);
    auto b = maxStaticCpuIndexVal(fn, mn.getRhs(), depth - 1);
    if (a && b)
      return std::min(*a, *b);
    return a ? a : b;
  }
  if (auto mx = v.getDefiningOp<arith::MaxSIOp>()) {
    auto a = maxStaticCpuIndexVal(fn, mx.getLhs(), depth - 1);
    auto b = maxStaticCpuIndexVal(fn, mx.getRhs(), depth - 1);
    if (a && b)
      return std::max(*a, *b);
  }
  if (auto sel = v.getDefiningOp<arith::SelectOp>()) {
    if (auto cmp = sel.getCondition().getDefiningOp<arith::CmpIOp>()) {
      auto p = cmp.getPredicate();
      if ((p == arith::CmpIPredicate::slt || p == arith::CmpIPredicate::sle) &&
          cmp.getLhs() == sel.getTrueValue() &&
          cmp.getRhs() == sel.getFalseValue()) {
        auto a = maxStaticCpuIndexVal(fn, sel.getTrueValue(), depth - 1);
        auto b = maxStaticCpuIndexVal(fn, sel.getFalseValue(), depth - 1);
        if (a && b)
          return std::min(*a, *b);
        return a ? a : b;
      }
      if ((p == arith::CmpIPredicate::sgt || p == arith::CmpIPredicate::sge) &&
          cmp.getLhs() == sel.getTrueValue() &&
          cmp.getRhs() == sel.getFalseValue()) {
        auto a = maxStaticCpuIndexVal(fn, sel.getTrueValue(), depth - 1);
        auto b = maxStaticCpuIndexVal(fn, sel.getFalseValue(), depth - 1);
        if (a && b)
          return std::max(*a, *b);
      }
    }
    auto a = maxStaticCpuIndexVal(fn, sel.getTrueValue(), depth - 1);
    auto b = maxStaticCpuIndexVal(fn, sel.getFalseValue(), depth - 1);
    if (a && b)
      return std::max(*a, *b);
  }
  return std::nullopt;
}

bool isStaticCpuMultipleOf(func::FuncOp fn, Value v, int64_t mod,
                           unsigned depth) {
  if (!v || !depth || mod <= 0)
    return false;
  if (auto exact = staticCpuIndexVal(fn, v, depth))
    return (*exact % mod) == 0;
  if (auto add = v.getDefiningOp<arith::AddIOp>())
    return isStaticCpuMultipleOf(fn, add.getLhs(), mod, depth - 1) &&
           isStaticCpuMultipleOf(fn, add.getRhs(), mod, depth - 1);
  if (auto sub = v.getDefiningOp<arith::SubIOp>())
    return isStaticCpuMultipleOf(fn, sub.getLhs(), mod, depth - 1) &&
           isStaticCpuMultipleOf(fn, sub.getRhs(), mod, depth - 1);
  if (auto mul = v.getDefiningOp<arith::MulIOp>())
    return isStaticCpuMultipleOf(fn, mul.getLhs(), mod, depth - 1) ||
           isStaticCpuMultipleOf(fn, mul.getRhs(), mod, depth - 1);
  if (auto sel = v.getDefiningOp<arith::SelectOp>())
    return isStaticCpuMultipleOf(fn, sel.getTrueValue(), mod, depth - 1) &&
           isStaticCpuMultipleOf(fn, sel.getFalseValue(), mod, depth - 1);
  if (auto mn = v.getDefiningOp<arith::MinSIOp>())
    return isStaticCpuMultipleOf(fn, mn.getLhs(), mod, depth - 1) &&
           isStaticCpuMultipleOf(fn, mn.getRhs(), mod, depth - 1);
  if (auto mx = v.getDefiningOp<arith::MaxSIOp>())
    return isStaticCpuMultipleOf(fn, mx.getLhs(), mod, depth - 1) &&
           isStaticCpuMultipleOf(fn, mx.getRhs(), mod, depth - 1);
  return false;
}

namespace {
bool knownNonnegVal(func::FuncOp fn, Value v, unsigned depth) {
  if (!v || !depth)
    return false;
  if (auto c = staticCpuIndexVal(fn, v))
    return *c >= 0;
  if (auto ba = dyn_cast<BlockArgument>(v)) {
    if (auto pFor = dyn_cast<scf::ForOp>(ba.getOwner()->getParentOp());
        pFor && ba == pFor.getInductionVar())
      return knownNonnegVal(fn, pFor.getLowerBound(), depth - 1) &&
             staticCpuIndexVal(fn, pFor.getStep()).value_or(-1) > 0;
  }
  if (auto add = v.getDefiningOp<arith::AddIOp>())
    return knownNonnegVal(fn, add.getLhs(), depth - 1) &&
           knownNonnegVal(fn, add.getRhs(), depth - 1);
  if (auto mul = v.getDefiningOp<arith::MulIOp>())
    return knownNonnegVal(fn, mul.getLhs(), depth - 1) &&
           knownNonnegVal(fn, mul.getRhs(), depth - 1);
  if (auto *def = v.getDefiningOp();
      def && isa<arith::FloorDivSIOp, arith::DivSIOp, arith::DivUIOp>(def))
    return knownNonnegVal(fn, def->getOperand(0), depth - 1) &&
           staticCpuIndexVal(fn, def->getOperand(1)).value_or(-1) > 0;
  if (auto *def = v.getDefiningOp();
      def && isa<arith::RemSIOp, arith::RemUIOp>(def))
    return knownNonnegVal(fn, def->getOperand(0), depth - 1) &&
           staticCpuIndexVal(fn, def->getOperand(1)).value_or(-1) > 0;
  return false;
}
} // namespace

bool hasCausalPrefixSelect(func::FuncOp fn, scf::ForOp loop) {
  if (!loop->hasAttr("kir.reassociate") ||
      staticCpuIndexVal(fn, loop.getStep()) != 1 || loop.getNumResults() == 0)
    return false;
  Value iv = loop.getInductionVar();
  auto isFloatConst = [](Value v, bool wantNegInf, bool wantZero) {
    auto cst = v ? v.getDefiningOp<arith::ConstantOp>() : arith::ConstantOp();
    auto fa = cst ? dyn_cast<FloatAttr>(cst.getValue()) : FloatAttr();
    if (!fa)
      return false;
    return (wantNegInf && fa.getValue().isNegInfinity()) ||
           (wantZero && fa.getValue().isPosZero());
  };
  auto extractBound = [&](Value cond, bool &trueInPrefix) -> Value {
    auto cmp = cond ? cond.getDefiningOp<arith::CmpIOp>() : arith::CmpIOp();
    if (!cmp)
      return {};
    auto pred = cmp.getPredicate();
    Value lhs = cmp.getLhs(), rhs = cmp.getRhs();
    if (lhs == iv && loop.isDefinedOutsideOfLoop(rhs)) {
      if (pred == arith::CmpIPredicate::sle || pred == arith::CmpIPredicate::slt) {
        trueInPrefix = true;
        return rhs;
      }
      if (pred == arith::CmpIPredicate::sgt || pred == arith::CmpIPredicate::sge) {
        trueInPrefix = false;
        return rhs;
      }
    } else if (rhs == iv && loop.isDefinedOutsideOfLoop(lhs)) {
      if (pred == arith::CmpIPredicate::sge || pred == arith::CmpIPredicate::sgt) {
        trueInPrefix = true;
        return lhs;
      }
      if (pred == arith::CmpIPredicate::slt || pred == arith::CmpIPredicate::sle) {
        trueInPrefix = false;
        return lhs;
      }
    }
    return {};
  };
  auto zeroOutOfPrefix = [&](auto &self, Value v, Value &bnd) -> bool {
    if (auto sel = v.getDefiningOp<arith::SelectOp>()) {
      bool inTrue = false;
      Value b = extractBound(sel.getCondition(), inTrue);
      if (!b)
        return false;
      Value outVal = inTrue ? sel.getFalseValue() : sel.getTrueValue();
      if (!isFloatConst(outVal, false, true) || (bnd && bnd != b))
        return false;
      bnd = b;
      return true;
    }
    Operation *def = v.getDefiningOp();
    if (!def)
      return false;
    if (isa<arith::TruncFOp, arith::ExtFOp>(def) ||
        def->getName().stripDialect() == "lane_splat")
      return self(self, def->getOperand(0), bnd);
    if (auto mul = dyn_cast<arith::MulFOp>(def))
      return self(self, mul.getLhs(), bnd) || self(self, mul.getRhs(), bnd);
    return false;
  };
  Value boundVal;
  auto *term = loop.getBody()->getTerminator();
  for (unsigned k = 0; k < loop.getNumResults(); ++k) {
    Value initArg = loop.getInitArgs()[k];
    Value iterArg = loop.getRegionIterArgs()[k];
    Value yVal = term->getOperand(k);
    if (isa_and_nonnull<arith::MaxNumFOp, arith::MaximumFOp>(
            yVal.getDefiningOp())) {
      if (!isFloatConst(initArg, true, false))
        return false;
      Operation *mx = yVal.getDefiningOp();
      Value step = mx->getOperand(0) == iterArg
                       ? mx->getOperand(1)
                       : (mx->getOperand(1) == iterArg ? mx->getOperand(0)
                                                       : Value{});
      auto sel = step ? step.getDefiningOp<arith::SelectOp>() : arith::SelectOp();
      bool inTrue = false;
      Value b = sel ? extractBound(sel.getCondition(), inTrue) : Value{};
      Value outV = sel ? (inTrue ? sel.getFalseValue() : sel.getTrueValue())
                       : Value{};
      if (!b || !isFloatConst(outV, true, false) || (boundVal && boundVal != b))
        return false;
      boundVal = b;
    } else if (auto ad = yVal.getDefiningOp<arith::AddFOp>()) {
      Value delta = ad.getLhs() == iterArg
                        ? ad.getRhs()
                        : (ad.getRhs() == iterArg ? ad.getLhs() : Value{});
      if (!delta || !zeroOutOfPrefix(zeroOutOfPrefix, delta, boundVal))
        return false;
    } else {
      return false;
    }
  }
  return bool(boundVal);
}

InnerSimdValClass InnerSimdPlan::getClass(func::FuncOp fn, Value v) const {
  if (auto it = vClass.find(v); it != vClass.end())
    return it->second;
  return {InnerSimdValClass::Uniform, isStaticCpuMultipleOf(fn, v, width, 6),
          knownNonnegVal(fn, v, 6)};
}

int64_t innerSimdWidth(scf::ForOp loop, int64_t vectorBits) {
  unsigned bits = 32;
  for (auto &op : loop.getBody()->without_terminator()) {
    for (Type type : op.getOperandTypes())
      if (auto element = dyn_cast<FloatType>(type))
        bits = std::max(bits, element.getWidth());
    for (Type type : op.getResultTypes())
      if (auto element = dyn_cast<FloatType>(type))
        bits = std::max(bits, element.getWidth());
  }
  return std::max<int64_t>(1, (vectorBits ? vectorBits : 512) / bits);
}

struct InnerSimdOptions {
  int64_t width = 16;
  bool isRvv = false;
  bool allowStoreLoop = true;
  bool allowNestedIf = true;
  bool allowExtendedOps = true;
  bool allowAffineShift = false;
  bool simpleBatchSimdOnly = false;
  bool rejectCausalPrefix = false;
};

static bool analyzeInnerSimdLoop(func::FuncOp fn, scf::ForOp loop,
                                 const InnerSimdOptions &opts,
                                 InnerSimdPlan &out) {
  out = InnerSimdPlan{};
  const int64_t W = opts.width;
  out.width = W;
  if (W < 2 || staticCpuIndexVal(fn, loop.getStep()) != 1 ||
      loop.getNumRegionIterArgs() > 1 ||
      (opts.rejectCausalPrefix && hasCausalPrefixSelect(fn, loop)))
    return false;
  if (llvm::any_of(*loop.getBody(), [](Operation &o) {
        return o.hasAttr("cpu.panel_engine");
      }))
    return false;

  const bool isRed = loop.getNumRegionIterArgs() == 1;
  out.isReduction = isRed;
  if (!isRed && !opts.allowStoreLoop)
    return false;

  if (isRed) {
    out.iterArg = loop.getRegionIterArgs()[0];
    if (!out.iterArg.hasOneUse())
      return false;
    Value yVal = loop.getBody()->getTerminator()->getOperand(0);
    out.redOp = yVal.getDefiningOp();
    if (!out.redOp || out.redOp->getBlock() != loop.getBody())
      return false;
    Type redTy = loop.getResult(0).getType();
    if ((redTy.isF32() || (opts.simpleBatchSimdOnly && redTy.isF64())) &&
        loop->hasAttr("kir.reassociate")) {
      if (auto add = dyn_cast<arith::AddFOp>(out.redOp)) {
        if (opts.isRvv &&
            !compilerinfra::hasFastMath(out.redOp, arith::FastMathFlags::reassoc))
          return false;
        out.isAdd = true;
        out.stepTerm = add.getLhs() == out.iterArg
                           ? add.getRhs()
                           : (add.getRhs() == out.iterArg ? add.getLhs()
                                                          : Value{});
      } else if (isa<arith::MaxNumFOp>(out.redOp) ||
                 (opts.allowExtendedOps && isa<arith::MaximumFOp>(out.redOp))) {
        out.isAdd = false;
        out.stepTerm = out.redOp->getOperand(0) == out.iterArg
                           ? out.redOp->getOperand(1)
                           : (out.redOp->getOperand(1) == out.iterArg
                                  ? out.redOp->getOperand(0)
                                  : Value{});
      } else {
        return false;
      }
    } else if (redTy.isSignlessInteger(32) && !opts.simpleBatchSimdOnly) {
      auto add = dyn_cast<arith::AddIOp>(out.redOp);
      if (!add || add.getOverflowFlags() != arith::IntegerOverflowFlags::none)
        return false;
      out.isAdd = true;
      out.isIntReduction = true;
      out.stepTerm = add.getLhs() == out.iterArg
                         ? add.getRhs()
                         : (add.getRhs() == out.iterArg ? add.getLhs()
                                                        : Value{});
    } else {
      return false;
    }
    if (!out.stepTerm || out.stepTerm == out.iterArg)
      return false;
  }

  auto vecElemOk = [&](Type t) {
    if (opts.simpleBatchSimdOnly && (t.isInteger(8) || t.isInteger(16)))
      return false;
    return t.isF32() || (opts.simpleBatchSimdOnly && t.isF64()) ||
           t.isBF16() || t.isF16() || t.isIndex() ||
           t.isInteger(1) || t.isInteger(8) || t.isInteger(16) ||
           t.isInteger(32) || t.isInteger(64) || t.isUnsignedInteger(64);
  };

  llvm::DenseSet<Value> writtenViews;
  for (Operation &bop : loop.getBody()->without_terminator()) {
    if (auto st = dyn_cast<memref::StoreOp>(bop)) {
      if (isRed || !isa<BlockArgument>(st.getMemref()))
        return false;
      writtenViews.insert(st.getMemref());
    }
  }
  if (!isRed && writtenViews.empty())
    return false;

  auto pureVecOpOk = [&](Operation &bop) -> bool {
    if (bop.getNumRegions() != 0 || bop.getNumResults() != 1 ||
        isa<ShapedType>(bop.getResult(0).getType()) ||
        !vecElemOk(bop.getResult(0).getType()))
      return false;
    if (opts.simpleBatchSimdOnly) {
      if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
              arith::MaxNumFOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
              arith::AndIOp, arith::OrIOp, arith::XOrIOp>(bop))
        return vecElemOk(bop.getOperand(0).getType()) &&
               vecElemOk(bop.getOperand(1).getType());
      if (isa<math::ExpOp, math::Exp2Op, math::LogOp, math::SqrtOp,
              math::RsqrtOp, arith::ExtFOp, arith::TruncFOp,
              arith::IndexCastOp, arith::SIToFPOp, arith::UIToFPOp,
              arith::FPToSIOp>(bop))
        return vecElemOk(bop.getOperand(0).getType());
      if (auto ci = dyn_cast<arith::CmpIOp>(bop)) {
        auto p = ci.getPredicate();
        return vecElemOk(ci.getLhs().getType()) &&
               (p == arith::CmpIPredicate::eq ||
                p == arith::CmpIPredicate::ne ||
                p == arith::CmpIPredicate::slt ||
                p == arith::CmpIPredicate::sle ||
                p == arith::CmpIPredicate::sgt ||
                p == arith::CmpIPredicate::sge);
      }
      if (auto cf = dyn_cast<arith::CmpFOp>(bop)) {
        auto p = cf.getPredicate();
        return vecElemOk(cf.getLhs().getType()) &&
               (p == arith::CmpFPredicate::OEQ ||
                p == arith::CmpFPredicate::ONE ||
                p == arith::CmpFPredicate::OLT ||
                p == arith::CmpFPredicate::OLE ||
                p == arith::CmpFPredicate::OGT ||
                p == arith::CmpFPredicate::OGE);
      }
      if (auto selOp = dyn_cast<arith::SelectOp>(bop))
        return selOp.getCondition().getType().isInteger(1) &&
               vecElemOk(selOp.getTrueValue().getType());
      return false;
    }
    if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
            arith::MaxNumFOp, arith::MinNumFOp, arith::AddIOp, arith::SubIOp,
            arith::MulIOp, arith::FloorDivSIOp, arith::DivSIOp, arith::DivUIOp,
            arith::RemSIOp, arith::RemUIOp, arith::ShLIOp, arith::ShRSIOp,
            arith::ShRUIOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp>(bop) ||
        (opts.allowExtendedOps &&
         isa<arith::MaximumFOp, arith::MinimumFOp, arith::MinSIOp,
             arith::MaxSIOp>(bop)))
      return vecElemOk(bop.getOperand(0).getType()) &&
             vecElemOk(bop.getOperand(1).getType());
    if (isa<math::ExpOp, math::Exp2Op, math::LogOp, math::SqrtOp,
            math::RsqrtOp, math::AbsFOp, math::FloorOp, math::RoundEvenOp,
            arith::NegFOp, arith::ExtFOp, arith::TruncFOp, arith::ExtUIOp,
            arith::ExtSIOp, arith::TruncIOp, arith::BitcastOp,
            arith::IndexCastOp, arith::SIToFPOp, arith::UIToFPOp,
            arith::FPToSIOp>(bop)) {
      if (isa<math::RoundEvenOp>(bop) && opts.allowExtendedOps)
        return false;
      return vecElemOk(bop.getOperand(0).getType());
    }
    if (auto ci = dyn_cast<arith::CmpIOp>(bop)) {
      auto p = ci.getPredicate();
      bool signedEq = p == arith::CmpIPredicate::eq ||
                      p == arith::CmpIPredicate::ne ||
                      p == arith::CmpIPredicate::slt ||
                      p == arith::CmpIPredicate::sle ||
                      p == arith::CmpIPredicate::sgt ||
                      p == arith::CmpIPredicate::sge;
      bool unsignedPred = p == arith::CmpIPredicate::ult ||
                          p == arith::CmpIPredicate::ule ||
                          p == arith::CmpIPredicate::ugt ||
                          p == arith::CmpIPredicate::uge;
      return vecElemOk(ci.getLhs().getType()) &&
             (signedEq || (opts.allowExtendedOps && unsignedPred));
    }
    if (auto cf = dyn_cast<arith::CmpFOp>(bop)) {
      auto p = cf.getPredicate();
      if (!vecElemOk(cf.getLhs().getType()))
        return false;
      if (opts.allowExtendedOps)
        return p == arith::CmpFPredicate::OEQ ||
               p == arith::CmpFPredicate::UNE ||
               p == arith::CmpFPredicate::OLT ||
               p == arith::CmpFPredicate::OLE ||
               p == arith::CmpFPredicate::OGT ||
               p == arith::CmpFPredicate::OGE;
      return p == arith::CmpFPredicate::OEQ ||
             p == arith::CmpFPredicate::ONE ||
             p == arith::CmpFPredicate::OLT ||
             p == arith::CmpFPredicate::OLE ||
             p == arith::CmpFPredicate::OGT ||
             p == arith::CmpFPredicate::OGE ||
             (p == arith::CmpFPredicate::UNE && cf.getLhs().getType().isF32());
    }
    if (auto selOp = dyn_cast<arith::SelectOp>(bop))
      return selOp.getCondition().getType().isInteger(1) &&
             vecElemOk(selOp.getTrueValue().getType());
    return false;
  };

  Value ivOrig = loop.getInductionVar();
  auto lbStatic = staticCpuIndexVal(fn, loop.getLowerBound());
  auto ubStaticMax = maxStaticCpuIndexVal(fn, loop.getUpperBound());
  out.exactMultiple = isStaticCpuMultipleOf(fn, loop.getLowerBound(), W) &&
                      isStaticCpuMultipleOf(fn, loop.getUpperBound(), W);
  bool alignedNonnegLb = lbStatic && *lbStatic >= 0 && (*lbStatic % W == 0);

  auto maxIdxBound = [&](auto &self, Value v,
                         unsigned depth) -> std::optional<int64_t> {
    if (!depth)
      return std::nullopt;
    if (v == ivOrig) {
      if (ubStaticMax && *ubStaticMax > 0)
        return *ubStaticMax - 1;
      return std::nullopt;
    }
    if (auto c = staticCpuIndexVal(fn, v))
      return *c;
    if (auto ba = dyn_cast<BlockArgument>(v)) {
      if (auto pFor = dyn_cast<scf::ForOp>(ba.getOwner()->getParentOp());
          pFor && ba == pFor.getInductionVar() &&
          staticCpuIndexVal(fn, pFor.getStep()) == 1) {
        if (auto pUb = maxStaticCpuIndexVal(fn, pFor.getUpperBound());
            pUb && *pUb > 0)
          return *pUb - 1;
      }
    }
    if (auto add = v.getDefiningOp<arith::AddIOp>()) {
      auto a = self(self, add.getLhs(), depth - 1);
      auto r = self(self, add.getRhs(), depth - 1);
      int64_t s = 0;
      if (a && r && !__builtin_add_overflow(*a, *r, &s))
        return s;
    }
    if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
      if (knownNonnegVal(fn, mul.getLhs(), 6) &&
          knownNonnegVal(fn, mul.getRhs(), 6)) {
        auto a = self(self, mul.getLhs(), depth - 1);
        auto r = self(self, mul.getRhs(), depth - 1);
        int64_t p = 0;
        if (a && r && *a >= 0 && *r >= 0 && !__builtin_mul_overflow(*a, *r, &p))
          return p;
      }
    }
    if (auto *def = v.getDefiningOp();
        def && isa<arith::FloorDivSIOp, arith::DivSIOp, arith::DivUIOp>(def)) {
      auto a = self(self, def->getOperand(0), depth - 1);
      auto c = staticCpuIndexVal(fn, def->getOperand(1));
      if (a && c && *a >= 0 && *c > 0 &&
          knownNonnegVal(fn, def->getOperand(0), 6))
        return *a / *c;
    }
    if (auto *def = v.getDefiningOp();
        def && isa<arith::RemSIOp, arith::RemUIOp>(def)) {
      auto a = self(self, def->getOperand(0), depth - 1);
      auto c = staticCpuIndexVal(fn, def->getOperand(1));
      if (c && *c > 0 && knownNonnegVal(fn, def->getOperand(0), 6))
        return a && *a >= 0 ? std::min(*a, *c - 1) : (*c - 1);
    }
    return std::nullopt;
  };

  out.vClass[ivOrig] = {InnerSimdValClass::Contiguous, alignedNonnegLb,
                        alignedNonnegLb};
  auto getClass = [&](Value v) { return out.getClass(fn, v); };
  auto isPureAffineShift = [&](auto &self, Value idx) -> bool {
    if (idx == ivOrig)
      return true;
    if (auto add = idx.getDefiningOp<arith::AddIOp>())
      return (self(self, add.getLhs()) &&
              getClass(add.getRhs()).kind == InnerSimdValClass::Uniform) ||
             (getClass(add.getLhs()).kind == InnerSimdValClass::Uniform &&
              self(self, add.getRhs()));
    if (auto sub = idx.getDefiningOp<arith::SubIOp>())
      return self(self, sub.getLhs()) &&
             getClass(sub.getRhs()).kind == InnerSimdValClass::Uniform;
    return false;
  };

  bool hasContigMem = false;
  for (Operation &bop : loop.getBody()->without_terminator()) {
    if (&bop == out.redOp)
      continue;
    if (isRed && llvm::is_contained(bop.getOperands(), out.iterArg))
      return false;
    if (auto ld = dyn_cast<memref::LoadOp>(bop)) {
      if (writtenViews.contains(ld.getMemref())) {
        // The contiguous store checks below guarantee distinct lanes.
        // A read at the identical coordinates is a pointwise update; a
        // shifted read might observe another iteration's store.
        auto capture = dyn_cast<BlockArgument>(ld.getMemref());
        auto attr = fn->getAttrOfType<StringAttr>("kir.abi");
        if (!capture || capture.getOwner() != &fn.front() || !attr)
          return false;
        auto abi = llvm::json::parse(attr.getValue());
        if (!abi) {
          llvm::consumeError(abi.takeError());
          return false;
        }
        auto *slots = abi->getAsArray();
        if (!slots || slots->size() <= capture.getArgNumber())
          return false;
        auto *slot = (*slots)[capture.getArgNumber()].getAsObject();
        // Independent Out storage cannot alias another argument. An InOut
        // input can share its physical storage with another readable view.
        if (!slot || slot->getString("direction") != "Out")
          return false;
        for (auto store : loop.getBody()->getOps<memref::StoreOp>())
          if (store.getMemref() == ld.getMemref() &&
              !llvm::equal(ld.getIndices(), store.getIndices()))
            return false;
      }
      Value mem = ld.getMemref();
      if (!isa<BlockArgument>(mem))
        return false;
      bool allUniform = llvm::all_of(ld.getIndices(), [&](Value idx) {
        return getClass(idx).kind == InnerSimdValClass::Uniform;
      });
      if (allUniform) {
        out.vClass[ld.getResult()] = {InnerSimdValClass::Uniform, false, false};
        continue;
      }
      int64_t rank = cast<MemRefType>(mem.getType()).getRank();
      int64_t extent = dimOfCpuView(fn, mem, "cpu.shape", rank - 1);
      Type et = ld.getResult().getType();
      if (ld.getIndices().empty() ||
          dimOfCpuView(fn, mem, "cpu.strides", rank - 1) != 1 ||
          (!opts.simpleBatchSimdOnly && extent < W) ||
          !vecElemOk(et) ||
          llvm::any_of(ld.getIndices().drop_back(), [&](Value idx) {
            return getClass(idx).kind != InnerSimdValClass::Uniform;
          }))
        return false;
      InnerSimdValClass backCl = getClass(ld.getIndices().back());
      if (backCl.kind != InnerSimdValClass::Contiguous)
        return false;
      bool directBounded =
          ld.getIndices().back() == ivOrig &&
          (out.exactMultiple || !ubStaticMax || *ubStaticMax <= extent);
      bool exprBounded =
          out.exactMultiple && backCl.nonneg &&
          maxIdxBound(maxIdxBound, ld.getIndices().back(), 8).value_or(extent) <
              extent;
      bool shiftBounded = opts.allowAffineShift &&
                          isPureAffineShift(isPureAffineShift,
                                            ld.getIndices().back());
      if (!directBounded && !exprBounded && !shiftBounded)
        return false;
      hasContigMem = true;
      out.allMem16Bit &= (et.isF16() || et.isBF16());
      out.contigMemOps.insert(&bop);
      out.vClass[ld.getResult()] = {InnerSimdValClass::Vec, false, false};
      continue;
    }
    if (auto st = dyn_cast<memref::StoreOp>(bop)) {
      Value mem = st.getMemref();
      int64_t rank = cast<MemRefType>(mem.getType()).getRank();
      Type et = st.getValue().getType();
      bool backOk = st.getIndices().empty()
                        ? false
                        : (st.getIndices().back() == ivOrig ||
                           (opts.allowAffineShift &&
                            isPureAffineShift(isPureAffineShift,
                                              st.getIndices().back())));
      if (!backOk || dimOfCpuView(fn, mem, "cpu.strides", rank - 1) != 1 ||
          (!opts.simpleBatchSimdOnly && dimOfCpuView(fn, mem, "cpu.shape", rank - 1) < W) ||
          !vecElemOk(et) ||
          llvm::any_of(st.getIndices().drop_back(), [&](Value idx) {
            return getClass(idx).kind != InnerSimdValClass::Uniform;
          }))
        return false;
      hasContigMem = true;
      out.allMem16Bit &= (et.isF16() || et.isBF16());
      out.contigMemOps.insert(&bop);
      continue;
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(bop)) {
      if (!opts.allowNestedIf || ifOp.getNumResults() != 1 ||
          ifOp.getElseRegion().empty() ||
          isa<ShapedType>(ifOp.getResult(0).getType()) ||
          !vecElemOk(ifOp.getResult(0).getType()))
        return false;
      auto checkBranch = [&](Block *brBb) -> bool {
        for (Operation &sub : brBb->without_terminator()) {
          if (isRed && llvm::is_contained(sub.getOperands(), out.iterArg))
            return false;
          if (isa<arith::ConstantOp, arith::ConstantIndexOp, memref::DimOp>(sub))
            continue;
          if (!pureVecOpOk(sub))
            return false;
          for (Value o : sub.getOperands())
            if (getClass(o).kind == InnerSimdValClass::Contiguous)
              out.needsIvIota = true;
        }
        return true;
      };
      if (!checkBranch(ifOp.thenBlock()) || !checkBranch(ifOp.elseBlock()))
        return false;
      if (getClass(ifOp.getCondition()).kind == InnerSimdValClass::Contiguous)
        out.needsIvIota = true;
      out.hasNestedIf = true;
      out.vClass[ifOp.getResult(0)] = {InnerSimdValClass::Vec, false, false};
      continue;
    }
    if (bop.getNumRegions() != 0)
      return false;
    if (isa<memref::DimOp, arith::ConstantOp, arith::ConstantIndexOp>(bop)) {
      Value r = bop.getResult(0);
      out.vClass[r] = {InnerSimdValClass::Uniform,
                       isStaticCpuMultipleOf(fn, r, W, 2),
                       knownNonnegVal(fn, r, 2)};
      continue;
    }
    if (bop.getNumResults() != 1 ||
        isa<ShapedType>(bop.getResult(0).getType()))
      return false;
    Value res = bop.getResult(0);
    // Simple affine emitters can widen a memory-only loop from 16 to 32
    // lanes. Quotient/remainder congruences proved at W do not transfer.
    if (!opts.simpleBatchSimdOnly &&
        isa<arith::FloorDivSIOp, arith::DivSIOp, arith::DivUIOp>(bop) &&
        res.getType().isIndex()) {
      auto lc = getClass(bop.getOperand(0));
      auto rc = getClass(bop.getOperand(1));
      auto rhsC = staticCpuIndexVal(fn, bop.getOperand(1));
      if (lc.kind == InnerSimdValClass::Uniform &&
          rc.kind == InnerSimdValClass::Uniform) {
        out.vClass[res] = {InnerSimdValClass::Uniform, false,
                           lc.nonneg && rhsC.value_or(-1) > 0};
        continue;
      }
      if (rhsC && *rhsC >= W && (*rhsC % W == 0) &&
          lc.kind == InnerSimdValClass::Contiguous && lc.multW &&
          (isa<arith::FloorDivSIOp>(bop) || lc.nonneg)) {
        out.vClass[res] = {InnerSimdValClass::Uniform, false, lc.nonneg};
        continue;
      }
    }
    if (!opts.simpleBatchSimdOnly && isa<arith::RemSIOp, arith::RemUIOp>(bop) &&
        res.getType().isIndex()) {
      auto lc = getClass(bop.getOperand(0));
      auto rc = getClass(bop.getOperand(1));
      auto rhsC = staticCpuIndexVal(fn, bop.getOperand(1));
      if (lc.kind == InnerSimdValClass::Uniform &&
          rc.kind == InnerSimdValClass::Uniform) {
        out.vClass[res] = {InnerSimdValClass::Uniform, false,
                           lc.nonneg && rhsC.value_or(-1) > 0};
        continue;
      }
      if (rhsC && *rhsC >= W && (*rhsC % W == 0) &&
          lc.kind == InnerSimdValClass::Contiguous && lc.multW && lc.nonneg) {
        out.vClass[res] = {InnerSimdValClass::Contiguous, true, true};
        continue;
      }
    }
    if (auto add = dyn_cast<arith::AddIOp>(bop);
        add && res.getType().isIndex()) {
      auto lc = getClass(add.getLhs()), rc = getClass(add.getRhs());
      if (lc.kind == InnerSimdValClass::Uniform &&
          rc.kind == InnerSimdValClass::Uniform) {
        out.vClass[res] = {InnerSimdValClass::Uniform, lc.multW && rc.multW,
                           lc.nonneg && rc.nonneg};
        continue;
      }
      if ((lc.kind == InnerSimdValClass::Contiguous &&
           rc.kind == InnerSimdValClass::Uniform) ||
          (lc.kind == InnerSimdValClass::Uniform &&
           rc.kind == InnerSimdValClass::Contiguous)) {
        out.vClass[res] = {InnerSimdValClass::Contiguous, lc.multW && rc.multW,
                           lc.nonneg && rc.nonneg};
        continue;
      }
    }
    if (auto sub = dyn_cast<arith::SubIOp>(bop);
        sub && res.getType().isIndex()) {
      auto lc = getClass(sub.getLhs()), rc = getClass(sub.getRhs());
      if (lc.kind == InnerSimdValClass::Uniform &&
          rc.kind == InnerSimdValClass::Uniform) {
        out.vClass[res] = {InnerSimdValClass::Uniform, lc.multW && rc.multW,
                           false};
        continue;
      }
      if (lc.kind == InnerSimdValClass::Contiguous &&
          rc.kind == InnerSimdValClass::Uniform) {
        out.vClass[res] = {InnerSimdValClass::Contiguous, lc.multW && rc.multW,
                           false};
        continue;
      }
    }
    bool allUniform = llvm::all_of(bop.getOperands(), [&](Value opr) {
      return getClass(opr).kind == InnerSimdValClass::Uniform;
    });
    if (allUniform) {
      if (!pureVecOpOk(bop) &&
          !(opts.simpleBatchSimdOnly && vecElemOk(res.getType()) && isMemoryEffectFree(&bop)))
        return false;
      bool mw = false, nn = false;
      if (auto mul = dyn_cast<arith::MulIOp>(bop);
          mul && res.getType().isIndex()) {
        auto lc = getClass(mul.getLhs()), rc = getClass(mul.getRhs());
        mw = lc.multW || rc.multW;
        nn = lc.nonneg && rc.nonneg;
      }
      out.vClass[res] = {InnerSimdValClass::Uniform, mw, nn};
      continue;
    }
    if (!pureVecOpOk(bop))
      return false;
    for (Value opr : bop.getOperands())
      if (getClass(opr).kind == InnerSimdValClass::Contiguous)
        out.needsIvIota = true;
    out.vClass[res] = {InnerSimdValClass::Vec, false, false};
  }
  if (isRed && getClass(out.stepTerm).kind == InnerSimdValClass::Contiguous)
    out.needsIvIota = true;
  return hasContigMem;
}

namespace {
bool selectNativeWidth(scf::ForOp loop, int64_t vectorBits,
                       InnerSimdPlan &simdPlan) {
  Value ivOrig = loop.getInductionVar();
  llvm::DenseSet<Value> dependsOnIv{ivOrig};
  for (auto &[val, cls] : simdPlan.vClass)
    if (cls.kind != InnerSimdValClass::Uniform)
      dependsOnIv.insert(val);
  auto isContigIvExpr = [&](auto &self, Value idx) -> bool {
    if (idx == ivOrig)
      return true;
    if (auto add = idx.getDefiningOp<arith::AddIOp>())
      return (self(self, add.getLhs()) &&
              !dependsOnIv.contains(add.getRhs())) ||
             (!dependsOnIv.contains(add.getLhs()) && self(self, add.getRhs()));
    if (auto sub = idx.getDefiningOp<arith::SubIOp>())
      return self(self, sub.getLhs()) && !dependsOnIv.contains(sub.getRhs());
    return false;
  };
  for (Operation *mOp : simdPlan.contigMemOps) {
    Value backIdx = isa<memref::LoadOp>(mOp)
                        ? cast<memref::LoadOp>(mOp).getIndices().back()
                        : cast<memref::StoreOp>(mOp).getIndices().back();
    if (!isContigIvExpr(isContigIvExpr, backIdx))
      return false;
  }

  llvm::DenseSet<Operation *> pureAddrOps;
  for (Operation &bop : llvm::reverse(loop.getBody()->without_terminator())) {
    if (!isa<arith::AddIOp, arith::SubIOp>(bop))
      continue;
    Value r = bop.getResult(0);
    if (!dependsOnIv.contains(r) || !isContigIvExpr(isContigIvExpr, r))
      continue;
    bool onlyAddr = llvm::all_of(r.getUses(), [&](OpOperand &u) {
      Operation *user = u.getOwner();
      if (pureAddrOps.contains(user))
        return true;
      if (auto ld = dyn_cast<memref::LoadOp>(user))
        return !ld.getIndices().empty() &&
               u.getOperandNumber() == ld.getNumOperands() - 1;
      if (auto st = dyn_cast<memref::StoreOp>(user))
        return !st.getIndices().empty() &&
               u.getOperandNumber() == st.getNumOperands() - 1;
      return false;
    });
    if (onlyAddr)
      pureAddrOps.insert(&bop);
  }
  bool ivUsedAsVecVal = llvm::any_of(ivOrig.getUses(), [&](OpOperand &u) {
    Operation *user = u.getOwner();
    if (pureAddrOps.contains(user))
      return false;
    if (auto ld = dyn_cast<memref::LoadOp>(user))
      return ld.getIndices().empty() ||
             u.getOperandNumber() != ld.getNumOperands() - 1;
    if (auto st = dyn_cast<memref::StoreOp>(user))
      return st.getIndices().empty() ||
             u.getOperandNumber() != st.getNumOperands() - 1;
    return true;
  });
  bool has64BitVal = ivUsedAsVecVal;
  for (Operation &bop : loop.getBody()->without_terminator()) {
    if (&bop == simdPlan.redOp || pureAddrOps.contains(&bop) ||
        bop.getNumResults() != 1 || !dependsOnIv.contains(bop.getResult(0)))
      continue;
    Type rt = bop.getResult(0).getType();
    if (rt.isIndex() || rt.isInteger(64) || rt.isUnsignedInteger(64))
      has64BitVal = true;
  }

  int64_t W = simdPlan.width;
  if (!simdPlan.isReduction && vectorBits >= 512 && simdPlan.allMem16Bit &&
      !has64BitVal)
    W = 32;

  simdPlan.width = W;
  simdPlan.needsIvIota = ivUsedAsVecVal;
  auto lb = getConstantIntValue(loop.getLowerBound());
  auto ub = getConstantIntValue(loop.getUpperBound());
  simdPlan.exactMultiple = lb && ub && *ub >= *lb && (*ub - *lb) % W == 0;
  Builder b(loop.getContext());
  for (auto *addr : pureAddrOps)
    addr->setAttr("cpu.address_only", b.getUnitAttr());
  return true;
}

void recordLayout(scf::ForOp loop, const InnerSimdPlan &plan, bool multiple) {
  Builder b(loop.getContext());
  NamedAttrList attrs;
  attrs.set("width", b.getI64IntegerAttr(plan.width));
  if (plan.exactMultiple)
    attrs.set("full_vectors", b.getUnitAttr());
  if (plan.needsIvIota)
    attrs.set("iota", b.getUnitAttr());
  if (plan.isReduction) {
    attrs.set(
        "carry_operand",
        b.getI64IntegerAttr(plan.redOp->getOperand(0) == plan.iterArg ? 0 : 1));
  }
  loop->setAttr(multiple ? "cpu.group_inner_vector" : "cpu.inner_vector",
                attrs.getDictionary(b.getContext()));
  StringRef layout = multiple ? "cpu.group_lane_layout" : "cpu.lane_layout";
  for (auto &[value, cls] : plan.vClass) {
    if (auto *op = value.getDefiningOp();
        op && cls.kind != InnerSimdValClass::Uniform)
      op->setAttr(layout,
                  b.getStringAttr(cls.kind == InnerSimdValClass::Vec ? "vector"
                                                                     : "ramp"));
  }
  for (auto *op : plan.contigMemOps)
    op->setAttr(layout, b.getStringAttr("unit-stride"));
}
} // namespace

bool readInnerSimdLoop(scf::ForOp loop, bool multiple, InnerSimdPlan &plan) {
  auto shape = loop->getAttrOfType<DictionaryAttr>(
      multiple ? "cpu.group_inner_vector" : "cpu.inner_vector");
  if (!shape)
    return false;
  auto width = shape.getAs<IntegerAttr>("width");
  if (!width || width.getInt() < 2)
    return false;
  plan.width = width.getInt();
  plan.exactMultiple = bool(shape.get("full_vectors"));
  plan.needsIvIota = bool(shape.get("iota"));
  if (auto at = shape.getAs<IntegerAttr>("carry_operand")) {
    if (loop.getNumRegionIterArgs() != 1 || at.getInt() < 0 || at.getInt() > 1)
      return false;
    plan.redOp = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp();
    plan.iterArg = loop.getRegionIterArgs()[0];
    if (!plan.redOp || plan.redOp->getNumOperands() != 2 ||
        plan.redOp->getOperand(at.getInt()) != plan.iterArg)
      return false;
    plan.stepTerm = plan.redOp->getOperand(1 - at.getInt());
    plan.isReduction = true;
    plan.isIntReduction = isa<arith::AddIOp>(plan.redOp);
    plan.isAdd = plan.isIntReduction || isa<arith::AddFOp>(plan.redOp);
  }
  plan.vClass[loop.getInductionVar()].kind = InnerSimdValClass::Contiguous;
  for (Operation &op : loop.getBody()->without_terminator()) {
    auto layout = op.getAttrOfType<StringAttr>(
        multiple ? "cpu.group_lane_layout" : "cpu.lane_layout");
    if (!layout)
      continue;
    if (layout == "unit-stride")
      plan.contigMemOps.insert(&op);
    if (op.getNumResults() == 1)
      plan.vClass[op.getResult(0)].kind = layout == "ramp"
                                              ? InnerSimdValClass::Contiguous
                                              : InnerSimdValClass::Vec;
  }
  return true;
}

namespace {
struct InnerSimdReductionPass
    : PassWrapper<InnerSimdReductionPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InnerSimdReductionPass)
  bool isRvv, nativeWidth;
  int64_t vectorBits;
  explicit InnerSimdReductionPass(const RowMachine &machine)
      : isRvv(machine.boundWidening),
        nativeWidth(machine.nativeInnerVectorWidth),
        vectorBits(machine.vectorBits) {}

  void runOnOperation() final {
    ModuleOp m = getOperation();
    Builder b(&getContext());
    for (auto fn : m.getOps<func::FuncOp>()) {
      if (fn.empty() || fn.front().empty())
        continue;
      Operation &task = fn.front().front();
      if (task.getName().getStringRef() != "cpu.owner_task")
        continue;
      Operation &space = task.getRegion(0).front().front();
      space.walk([&](scf::ForOp loop) {
        loop->removeAttr("cpu.simd_inner_loop");
        loop->removeAttr("cpu.simd_exact_multiple");
        for (bool multiple : {false, true}) {
          InnerSimdOptions opts;
          opts.isRvv = isRvv;
          opts.allowStoreLoop = !multiple;
          opts.allowNestedIf = !nativeWidth && !multiple;
          opts.allowExtendedOps = !nativeWidth;
          opts.simpleBatchSimdOnly = nativeWidth && !multiple;
          opts.allowAffineShift = opts.simpleBatchSimdOnly;
          opts.width =
              opts.simpleBatchSimdOnly ? innerSimdWidth(loop, vectorBits) : 16;
          InnerSimdPlan plan;
          if (!analyzeInnerSimdLoop(fn, loop, opts, plan) ||
              (opts.simpleBatchSimdOnly &&
               !selectNativeWidth(loop, vectorBits, plan)))
            continue;
          loop->setAttr("cpu.simd_inner_loop", b.getUnitAttr());
          if (plan.exactMultiple && plan.width == 16)
            loop->setAttr("cpu.simd_exact_multiple", b.getUnitAttr());
          recordLayout(loop, plan, multiple);
        }
      });
    }
  }
};
} // namespace

void addInnerSimdReductionPass(OpPassManager &pm,
                               const compilerinfra::TargetProfile &profile) {
  auto *rm = profile.services.get<RowMachine>();
  if (rm)
    pm.addPass(std::make_unique<InnerSimdReductionPass>(*rm));
}

} // namespace intentdsl::cpu
