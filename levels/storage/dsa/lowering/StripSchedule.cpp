#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Matchers.h"
namespace intentdsl::dsa {
using namespace mlir;
LogicalResult scheduleStrip(func::FuncOp fn, scf::ForOp loop, bool install) {
  Builder b(fn.getContext());
  auto *yieldOp = loop.getBody()->getTerminator();
  auto dimAttr = [&](Value view, StringRef key, unsigned axis) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(
        cast<BlockArgument>(view).getArgNumber(), key)[axis];
  };
  int64_t K = -1;
  bool ubIsFullDimK = false;
  if (auto dimOp = loop.getUpperBound().getDefiningOp<memref::DimOp>()) {
    int64_t dRank = cast<MemRefType>(dimOp.getSource().getType()).getRank();
    if (isa<BlockArgument>(dimOp.getSource()) && dimOp.getConstantIndex() &&
        *dimOp.getConstantIndex() == size_t(dRank - 2)) {
      K = dimAttr(dimOp.getSource(), "block.shape", *dimOp.getConstantIndex());
      ubIsFullDimK = true;
    }
  }
  if (K < 0) {
    for (Operation &bop : loop.getBody()->without_terminator()) {
      if (auto r = bop.getAttrOfType<StringAttr>("dsa.panel_role");
          r && (r == "strip_slice" || r == "strip_dual_slice" ||
                r == "strip_transpose_slice")) {
        Value kv = bop.getOperand(0);
        int64_t rk = cast<MemRefType>(kv.getType()).getRank();
        K = dimAttr(kv, "block.shape", rk - 2);
        break;
      }
    }
  }
  bool paged = llvm::any_of(loop.getBody()->getOperations(), [](Operation &o) {
    auto r = o.getAttrOfType<StringAttr>("dsa.panel_role");
    return r && r.getValue().starts_with("paged_");
  });
  if (fn.front().front().getAttrOfType<TypeAttr>("dsa.panel_element").getValue().isF32()) {
    APInt bound;
    ubIsFullDimK |= matchPattern(loop.getUpperBound(), m_ConstantInt(&bound)) &&
                    bound.getSExtValue() == K;
  }
  bool hasWindow = !paged && (!matchPattern(loop.getLowerBound(), m_Zero()) ||
                              !ubIsFullDimK);
  auto isFloatConstPred = [](Value v,
                             llvm::function_ref<bool(const APFloat &)> pred) {
    auto c = v ? v.getDefiningOp<arith::ConstantOp>() : arith::ConstantOp{};
    auto fa = c ? dyn_cast<FloatAttr>(c.getValue()) : FloatAttr{};
    return fa && pred(fa.getValue());
  };
  auto isNegInfVal = [&](Value v) {
    return isFloatConstPred(
        v, [](const APFloat &x) { return x.isInfinity() && x.isNegative(); });
  };
  auto isZeroVal = [&](Value v) {
    return isFloatConstPred(v, [](const APFloat &x) { return x.isZero(); });
  };

  // OwnerStreams proved each carry is a row reduction or an
  // outer-product update. Both accumulate in float on MLU370.
  auto outerProduct = [&](unsigned k) -> Operation * {
    auto add = yieldOp->getOperand(k).getDefiningOp<arith::AddFOp>();
    if (!add)
      return nullptr;
    Value term = add.getLhs() == loop.getRegionIterArgs()[k] ? add.getRhs()
                                                             : add.getLhs();
    auto *producer = term.getDefiningOp();
    return producer && producer->getAttr("dsa.panel_role") ==
                           b.getStringAttr("strip_outer_acc")
               ? producer
               : nullptr;
  };
  auto causalPadOf = [&](Value v) -> Value {
    Operation *d = v.getDefiningOp();
    if (!d || d->getAttrOfType<StringAttr>("dsa.panel_role") !=
                  StringAttr::get(b.getContext(), "strip_causal_mask"))
      return Value{};
    if (auto br = dyn_cast<scf::IfOp>(d))
      return br.elseBlock()->getTerminator()->getOperand(0);
    if (auto sel = dyn_cast<arith::SelectOp>(d))
      return sel.getFalseValue();
    return Value{};
  };
  bool canTrimCausal = true;
  for (unsigned k = 0; k < loop.getNumResults(); ++k) {
    Value iterV = loop.getRegionIterArgs()[k];
    Operation *comb = yieldOp->getOperand(k).getDefiningOp();
    Value rhs = comb->getOperand(0) == iterV ? comb->getOperand(1)
                                             : comb->getOperand(0);
    if (!outerProduct(k)) {
      Value pad = causalPadOf(rhs);
      if (!pad || (isa<arith::MaxNumFOp>(comb) && !isNegInfVal(pad)) ||
          (isa<arith::AddFOp>(comb) && !isZeroVal(pad)))
        canTrimCausal = false;
    } else {
      Operation *omul = rhs.getDefiningOp();
      bool okW = false;
      for (Value u : omul->getOperands()) {
        Value base = panelSource(u);
        if (auto tr = base.getDefiningOp<arith::TruncFOp>()) {
          Value pad = causalPadOf(tr.getIn());
          if (pad && isZeroVal(pad))
            okW = true;
        }
      }
      if (!okW)
        canTrimCausal = false;
    }
  }

  auto field = [&](Operation *op, StringRef key, Attribute v) {
    if (install && v)
      op->setAttr(key, v);
    return op->getAttr(key) == v;
  };
  if (!field(loop, "dsa.strip_extent", b.getI64IntegerAttr(K)) ||
      !field(loop, "dsa.paged_bounds", paged ? b.getUnitAttr() : UnitAttr{}) ||
      !field(loop, "dsa.window_bounds",
             hasWindow ? b.getUnitAttr() : UnitAttr{}) ||
      !field(loop, "dsa.trim_causal",
             canTrimCausal ? b.getUnitAttr() : UnitAttr{}))
    return loop.emitError("inconsistent folded strip iteration range");
  for (unsigned i = 0; i < loop.getNumResults(); ++i)
    if (auto *producer = outerProduct(i))
      if (!field(producer, "dsa.outer_carry", b.getI64IntegerAttr(i)))
        return producer->emitError("invalid outer-product carry");
  return success();
}
} // namespace intentdsl::dsa
