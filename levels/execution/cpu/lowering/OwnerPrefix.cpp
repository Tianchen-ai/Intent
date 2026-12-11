#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
struct TightenedLoopBound {
  Value cmpResult, boundVal;
  bool inclusive, hasBufferStore;
};

bool isNegInfConst(Value v) {
  auto cst = v.getDefiningOp<arith::ConstantOp>();
  if (!cst)
    return false;
  if (auto fa = dyn_cast<FloatAttr>(cst.getValue()))
    return fa.getValue().isNegative() && fa.getValue().isInfinity();
  return false;
}

bool isNegInfWhenFalse(Value v, Value cond) {
  if (auto sel = v.getDefiningOp<arith::SelectOp>())
    return sel.getCondition() == cond && isNegInfConst(sel.getFalseValue());
  if (auto ifOp = v.getDefiningOp<scf::IfOp>())
    if (ifOp.getCondition() == cond && !ifOp.getElseRegion().empty() &&
        ifOp.getNumResults() == 1)
      return isNegInfConst(ifOp.elseYield().getOperand(0));
  return false;
}

bool isZeroWhenFalse(Value v, Value cond) {
  if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto fa = dyn_cast<FloatAttr>(cst.getValue()))
      return fa.getValue().isZero();
    return false;
  }
  if (auto sel = v.getDefiningOp<arith::SelectOp>())
    return sel.getCondition() == cond &&
           isZeroWhenFalse(sel.getFalseValue(), cond);
  if (auto ifOp = v.getDefiningOp<scf::IfOp>())
    if (ifOp.getCondition() == cond && !ifOp.getElseRegion().empty() &&
        ifOp.getNumResults() == 1)
      return isZeroWhenFalse(ifOp.elseYield().getOperand(0), cond);
  if (auto ext = v.getDefiningOp<arith::ExtFOp>())
    return isZeroWhenFalse(ext.getIn(), cond);
  if (auto tr = v.getDefiningOp<arith::TruncFOp>())
    return isZeroWhenFalse(tr.getIn(), cond);
  if (Operation *def = v.getDefiningOp()) {
    if (def->getName().stripDialect() == "lane_splat")
      return isZeroWhenFalse(def->getOperand(0), cond);
    if (auto mul = dyn_cast<arith::MulFOp>(def)) {
      using F = arith::FastMathFlags;
      // The other operand must be finite for a masked zero to annihilate it.
      return kir::hasFastMath(mul, F::nnan | F::ninf) &&
             (isZeroWhenFalse(mul.getLhs(), cond) ||
              isZeroWhenFalse(mul.getRhs(), cond));
    }
  }
  return false;
}

bool preservesIterArgWhenFalse(Value yielded, Value iterArg, Value cond) {
  if (yielded == iterArg)
    return true;
  if (auto sel = yielded.getDefiningOp<arith::SelectOp>())
    if (sel.getCondition() == cond && sel.getFalseValue() == iterArg)
      return true;
  if (auto ifOp = yielded.getDefiningOp<scf::IfOp>()) {
    if (ifOp.getCondition() == cond && !ifOp.getElseRegion().empty()) {
      for (auto [res, elseVal] :
           llvm::zip(ifOp.getResults(), ifOp.elseYield().getOperands()))
        if (res == yielded && elseVal == iterArg)
          return true;
    }
  }
  if (Operation *def = yielded.getDefiningOp()) {
    StringRef n = def->getName().getStringRef();
    if (n == "arith.maximumf" || n == "arith.maxnumf") {
      if (def->getOperand(0) == iterArg &&
          isNegInfWhenFalse(def->getOperand(1), cond))
        return true;
      if (def->getOperand(1) == iterArg &&
          isNegInfWhenFalse(def->getOperand(0), cond))
        return true;
    }
    if (n == "arith.addf") {
      if (def->getOperand(0) == iterArg &&
          isZeroWhenFalse(def->getOperand(1), cond))
        return true;
      if (def->getOperand(1) == iterArg &&
          isZeroWhenFalse(def->getOperand(0), cond))
        return true;
    }
  }
  return false;
}

std::optional<TightenedLoopBound> analyzeCausalLoop(func::FuncOp fn,
                                                    scf::ForOp loop) {
  if (staticCpuIndexVal(fn, loop.getStep()) != 1 || loop.getInitArgs().empty())
    return std::nullopt;
  bool hasBufStore = false;
  bool unsafeEffect = loop.getBody()
                          ->walk([&](Operation *op) {
                            if (op == loop.getBody()->getTerminator())
                              return WalkResult::advance();
                            StringRef n = op->getName().getStringRef();
                            if (isa<scf::ForOp>(op))
                              return WalkResult::interrupt();
                            if (isa<scf::IfOp, scf::YieldOp>(op))
                              return WalkResult::advance();
                            if (n == "cpu.buffer_store") {
                              hasBufStore = true;
                              return WalkResult::advance();
                            }
                            if (n == "cpu.buffer_load" ||
                                isa<memref::LoadOp, memref::DimOp>(op) ||
                                op->getName().stripDialect() == "slice_read" ||
                                isMemoryEffectFree(op))
                              return WalkResult::advance();
                            return WalkResult::interrupt();
                          })
                          .wasInterrupted();
  if (unsafeEffect)
    return std::nullopt;

  Value iv = loop.getInductionVar();
  auto yieldOp = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  auto isLoopInvariant = [&](Value v) {
    if (auto ba = dyn_cast<BlockArgument>(v))
      return ba.getOwner() != loop.getBody();
    if (Operation *def = v.getDefiningOp())
      return !loop->isProperAncestor(def);
    return false;
  };

  for (auto cmpOp : loop.getBody()->getOps<arith::CmpIOp>()) {
    Value boundVal;
    bool inclusive = false;
    auto pred = cmpOp.getPredicate();
    if (cmpOp.getLhs() == iv && isLoopInvariant(cmpOp.getRhs())) {
      if (pred == arith::CmpIPredicate::sle) {
        boundVal = cmpOp.getRhs();
        inclusive = true;
      } else if (pred == arith::CmpIPredicate::slt) {
        boundVal = cmpOp.getRhs();
        inclusive = false;
      }
    } else if (cmpOp.getRhs() == iv && isLoopInvariant(cmpOp.getLhs())) {
      if (pred == arith::CmpIPredicate::sge) {
        boundVal = cmpOp.getLhs();
        inclusive = true;
      }
    }
    if (!boundVal || !boundVal.getType().isIndex())
      continue;
    bool allPreserved = true;
    for (auto [yVal, iterArg] :
         llvm::zip(yieldOp.getOperands(), loop.getRegionIterArgs())) {
      if (!preservesIterArgWhenFalse(yVal, iterArg, cmpOp.getResult())) {
        allPreserved = false;
        break;
      }
    }
    if (allPreserved)
      return TightenedLoopBound{cmpOp.getResult(), boundVal, inclusive,
                                hasBufStore};
  }
  return std::nullopt;
}

} // namespace

void scheduleOwnerPrefixes(func::FuncOp fn, Operation &space) {
  DenseMap<Operation *, TightenedLoopBound> bounds;
  space.walk([&](scf::ForOp loop) {
    if (auto bound = analyzeCausalLoop(fn, loop))
      bounds.try_emplace(loop, *bound);
  });
  Builder b(fn.getContext());
  for (auto &[loop, bound] : bounds) {
    bool clamp = true;
    if (bound.hasBufferStore) {
      // A truncated store may leave its tail undefined. Only clamp when all
      // readers of local storage observe the same inclusive/exclusive prefix.
      clamp = !space
                   .walk([&](Operation *op) {
                     if (op->getName().getStringRef() != "cpu.buffer_load")
                       return WalkResult::advance();
                     auto at = bounds.find(op->getParentOfType<scf::ForOp>());
                     return at != bounds.end() &&
                                    at->second.boundVal == bound.boundVal &&
                                    at->second.inclusive == bound.inclusive
                                ? WalkResult::advance()
                                : WalkResult::interrupt();
                   })
                   .wasInterrupted();
    }
    auto cmp = bound.cmpResult.getDefiningOp<arith::CmpIOp>();
    cmp->setAttr("cpu.prefix_bound",
                 b.getI64IntegerAttr(cmp.getLhs() == bound.boundVal ? 0 : 1));
    cmp->setAttr("cpu.clamp_prefix", b.getBoolAttr(clamp));
  }
}

std::optional<OwnerPrefix> readOwnerPrefix(scf::ForOp loop) {
  for (auto cmp : loop.getBody()->getOps<arith::CmpIOp>()) {
    if (auto which = cmp->getAttrOfType<IntegerAttr>("cpu.prefix_bound")) {
      auto clamp = cmp->getAttrOfType<BoolAttr>("cpu.clamp_prefix");
      if (!clamp || which.getInt() < 0 || which.getInt() > 1)
        return std::nullopt;
      auto pred = cmp.getPredicate();
      return OwnerPrefix{cmp.getResult(), cmp->getOperand(which.getInt()),
                         pred == arith::CmpIPredicate::sle ||
                             pred == arith::CmpIPredicate::sge,
                         clamp.getValue()};
    }
  }
  return std::nullopt;
}
} // namespace intentdsl::cpu
