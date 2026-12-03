#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {
using namespace mlir;

namespace {
void eraseDeadInBlock(Block &bb, RewriterBase &rw) {
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<Operation *> candidates;
    for (Operation &op : bb.without_terminator())
      candidates.push_back(&op);
    for (Operation *op : llvm::reverse(candidates)) {
      if (!op->use_empty() || op->getNumRegions() != 0)
        continue;
      if (isMemoryEffectFree(op) || isa<memref::LoadOp, memref::DimOp>(op) ||
          op->getName().stripDialect() == "slice_read") {
        rw.eraseOp(op);
        changed = true;
      }
    }
  }
}

void canonicalizeOwnerSpace(Operation &space) {
  IRRewriter rw(space.getContext());
  Block &body = space.getRegion(0).front();
  auto cached = space.getAttrOfType<IntegerAttr>("cpu.score_cache");
  auto window = space.getAttrOfType<IntegerAttr>("cpu.batch_score_window");
  auto batchAttr = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  auto innerAttr = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");

  auto isCommonVal = [&](Value v) -> bool {
    if (!batchAttr || batchAttr.getInt() <= 1)
      return false;
    if (auto ba = dyn_cast<BlockArgument>(v)) {
      if (ba.getOwner() == &body)
        return !innerAttr || int64_t(ba.getArgNumber()) != innerAttr.getInt();
      if (auto lp = dyn_cast<scf::ForOp>(ba.getOwner()->getParentOp()))
        return v == lp.getInductionVar();
      return true;
    }
    auto *def = v.getDefiningOp();
    return def && def->hasAttr("cpu.owner_common");
  };

  if (!cached && !window) {
    bool simplified = true;
    while (simplified) {
      simplified = false;
      space.walk([&](arith::SelectOp sel) {
        if (sel.getTrueValue() == sel.getFalseValue()) {
          rw.replaceOp(sel, sel.getTrueValue());
          simplified = true;
        }
      });
      SmallVector<scf::IfOp, 8> ifs;
      space.walk<WalkOrder::PostOrder>([&](scf::IfOp ifOp) {
        if (!ifOp.getElseRegion().empty() && ifOp.getNumResults() > 0)
          ifs.push_back(ifOp);
      });
      for (scf::IfOp ifOp : ifs) {
        auto *tTerm = ifOp.thenBlock()->getTerminator();
        auto *eTerm = ifOp.elseBlock()->getTerminator();
        SmallVector<unsigned, 8> keep;
        for (unsigned k = 0; k < ifOp.getNumResults(); ++k) {
          if (ifOp.getResult(k).use_empty()) {
            simplified = true;
            continue;
          }
          if (tTerm->getOperand(k) == eTerm->getOperand(k)) {
            ifOp.getResult(k).replaceAllUsesWith(tTerm->getOperand(k));
            simplified = true;
            continue;
          }
          keep.push_back(k);
        }
        if (keep.size() == ifOp.getNumResults())
          continue;
        SmallVector<Type, 4> newTys;
        SmallVector<Value, 4> tYields, eYields;
        for (unsigned k : keep) {
          newTys.push_back(ifOp.getResult(k).getType());
          tYields.push_back(tTerm->getOperand(k));
          eYields.push_back(eTerm->getOperand(k));
        }
        rw.setInsertionPoint(ifOp);
        auto newIf = rw.create<scf::IfOp>(ifOp.getLoc(), newTys,
                                          ifOp.getCondition(), true);
        newIf->setDiscardableAttrs(ifOp->getDiscardableAttrDictionary());
        auto moveBody = [&](Block *src, Block *dst, ArrayRef<Value> yVals) {
          if (dst->mightHaveTerminator())
            rw.eraseOp(dst->getTerminator());
          for (Operation &sub :
               llvm::make_early_inc_range(src->without_terminator()))
            sub.moveBefore(dst, dst->end());
          rw.setInsertionPointToEnd(dst);
          rw.create<scf::YieldOp>(ifOp.getLoc(), yVals);
        };
        moveBody(ifOp.thenBlock(), newIf.thenBlock(), tYields);
        moveBody(ifOp.elseBlock(), newIf.elseBlock(), eYields);
        for (auto [idx, k] : llvm::enumerate(keep))
          ifOp.getResult(k).replaceAllUsesWith(newIf.getResult(idx));
        rw.eraseOp(ifOp);
      }
      SmallVector<scf::ForOp, 8> loops;
      space.walk<WalkOrder::PostOrder>([&](scf::ForOp lp) {
        if (lp.getNumRegionIterArgs() > 0)
          loops.push_back(lp);
      });
      for (scf::ForOp lp : loops) {
        auto *term = lp.getBody()->getTerminator();
        SmallVector<unsigned, 8> keep;
        for (unsigned k = 0; k < lp.getNumRegionIterArgs(); ++k) {
          Value rArg = lp.getRegionIterArgs()[k];
          Value initV = lp.getInitArgs()[k];
          Value yVal = term->getOperand(k);
          if ((yVal == rArg && rArg.hasOneUse()) ||
              (yVal == initV && rArg.use_empty())) {
            lp.getResult(k).replaceAllUsesWith(initV);
            simplified = true;
            continue;
          }
          if (lp.getResult(k).use_empty() && rArg.use_empty()) {
            simplified = true;
            continue;
          }
          keep.push_back(k);
        }
        if (keep.size() == lp.getNumRegionIterArgs())
          continue;
        SmallVector<Value, 4> newInits, newYields;
        for (unsigned k : keep)
          newInits.push_back(lp.getInitArgs()[k]);
        rw.setInsertionPoint(lp);
        auto newLp = rw.create<scf::ForOp>(lp.getLoc(), lp.getLowerBound(),
                                           lp.getUpperBound(), lp.getStep(),
                                           newInits);
        newLp->setDiscardableAttrs(lp->getDiscardableAttrDictionary());
        Block *srcBb = lp.getBody();
        Block *dstBb = newLp.getBody();
        if (dstBb->mightHaveTerminator())
          rw.eraseOp(dstBb->getTerminator());
        lp.getInductionVar().replaceAllUsesWith(newLp.getInductionVar());
        for (auto [idx, k] : llvm::enumerate(keep))
          lp.getRegionIterArgs()[k].replaceAllUsesWith(
              newLp.getRegionIterArgs()[idx]);
        for (unsigned k : keep)
          newYields.push_back(term->getOperand(k));
        for (Operation &sub :
             llvm::make_early_inc_range(srcBb->without_terminator()))
          sub.moveBefore(dstBb, dstBb->end());
        rw.setInsertionPointToEnd(dstBb);
        rw.create<scf::YieldOp>(lp.getLoc(), newYields);
        for (auto [idx, k] : llvm::enumerate(keep))
          lp.getResult(k).replaceAllUsesWith(newLp.getResult(idx));
        rw.eraseOp(lp);
      }
    }

    auto isIvPlusZero = [](Value v, Value iv) {
      if (v == iv)
        return true;
      auto add = v.getDefiningOp<arith::AddIOp>();
      if (!add)
        return false;
      return (add.getLhs() == iv && getConstantIntValue(add.getRhs()) == 0) ||
             (add.getRhs() == iv && getConstantIntValue(add.getLhs()) == 0);
    };
    auto matchEqIvConst = [&](Value cond, Value iv, int64_t expected) {
      auto cmp = cond.getDefiningOp<arith::CmpIOp>();
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::eq)
        return false;
      return (isIvPlusZero(cmp.getLhs(), iv) &&
              getConstantIntValue(cmp.getRhs()) == expected) ||
             (isIvPlusZero(cmp.getRhs(), iv) &&
              getConstantIntValue(cmp.getLhs()) == expected);
    };
    space.walk<WalkOrder::PostOrder>([&](Block *blk) {
      bool changedBlk = true;
      while (changedBlk) {
        changedBlk = false;
        for (Operation &op : *blk) {
          auto prod = dyn_cast<scf::ForOp>(op);
          if (!prod)
            continue;
          auto cons = dyn_cast_or_null<scf::ForOp>(prod->getNextNode());
          if (!cons)
            continue;
          auto kOpt = getConstantIntValue(prod.getUpperBound());
          if (!kOpt || *kOpt < 1 ||
              getConstantIntValue(prod.getLowerBound()) != 0 ||
              getConstantIntValue(prod.getStep()) != 1 ||
              int64_t(prod.getNumRegionIterArgs()) != *kOpt ||
              getConstantIntValue(cons.getLowerBound()) != 0 ||
              getConstantIntValue(cons.getStep()) != 1 ||
              getConstantIntValue(cons.getUpperBound()) != *kOpt ||
              cons.getNumRegionIterArgs() != 1)
            continue;
          int64_t K = *kOpt;
          if (llvm::any_of(prod.getResults(), [&](Value r) {
                return llvm::any_of(r.getUsers(), [&](Operation *u) {
                  return !cons->isProperAncestor(u);
                });
              }))
            continue;
          bool hasSideEffect = prod.walk([](Operation *inner) {
                                     if (isa<memref::StoreOp>(inner) ||
                                         inner->getName().stripDialect() ==
                                             "slice_write" ||
                                         inner->getName().stripDialect() ==
                                             "owner_atomic")
                                       return WalkResult::interrupt();
                                     return WalkResult::advance();
                                   })
                                   .wasInterrupted();
          if (hasSideEffect)
            continue;
          auto *prodTerm = prod.getBody()->getTerminator();
          Value elemVal;
          llvm::SmallPtrSet<Operation *, 8> slotWrites;
          bool slotsOk = true;
          for (int64_t r = 0; r < K; ++r) {
            Value iterR = prod.getRegionIterArgs()[r];
            auto sel = prodTerm->getOperand(r).getDefiningOp<arith::SelectOp>();
            if (!iterR.hasOneUse() || !sel || !sel->hasOneUse() ||
                sel->getBlock() != prod.getBody() ||
                sel.getFalseValue() != iterR ||
                !matchEqIvConst(sel.getCondition(), prod.getInductionVar(), r)) {
              slotsOk = false;
              break;
            }
            slotWrites.insert(sel);
            if (r == 0)
              elemVal = sel.getTrueValue();
            else if (sel.getTrueValue() != elemVal) {
              slotsOk = false;
              break;
            }
          }
          if (!slotsOk || !elemVal ||
              llvm::is_contained(prod.getRegionIterArgs(), elemVal))
            continue;

          if (!llvm::all_of(cons.getBody()->without_terminator(),
                            [](Operation &bop) {
                              return isMemoryEffectFree(&bop) &&
                                     bop.getNumRegions() == 0;
                            }))
            continue;
          Value consIter = cons.getRegionIterArgs()[0];
          Operation *redOp =
              cons.getBody()->getTerminator()->getOperand(0).getDefiningOp();
          if (!consIter.hasOneUse() || !redOp ||
              redOp->getBlock() != cons.getBody())
            continue;
          Value muxVal;
          if (auto af = dyn_cast<arith::AddFOp>(redOp)) {
            muxVal = af.getLhs() == consIter
                         ? af.getRhs()
                         : (af.getRhs() == consIter ? af.getLhs() : Value{});
          } else if (auto ai = dyn_cast<arith::AddIOp>(redOp);
                     ai &&
                     ai.getOverflowFlags() ==
                         arith::IntegerOverflowFlags::none) {
            muxVal = ai.getLhs() == consIter
                         ? ai.getRhs()
                         : (ai.getRhs() == consIter ? ai.getLhs() : Value{});
          } else if (redOp->getName().getStringRef() == "kir.map" &&
                     redOp->getNumOperands() == 2 &&
                     redOp->getAttrOfType<StringAttr>("opcode") == "add") {
            muxVal = redOp->getOperand(0) == consIter
                         ? redOp->getOperand(1)
                         : (redOp->getOperand(1) == consIter
                                ? redOp->getOperand(0)
                                : Value{});
          }
          if (!muxVal)
            continue;
          Value selected = muxVal;
          bool muxOk = true;
          for (int64_t r = K - 1; r >= 1; --r) {
            auto sel = muxVal.getDefiningOp<arith::SelectOp>();
            if (!sel || sel->getBlock() != cons.getBody() ||
                sel.getTrueValue() != prod.getResult(r) ||
                !matchEqIvConst(sel.getCondition(), cons.getInductionVar(), r)) {
              muxOk = false;
              break;
            }
            muxVal = sel.getFalseValue();
          }
          if (!muxOk || muxVal != prod.getResult(0))
            continue;

          rw.setInsertionPoint(cons);
          auto fused = rw.create<scf::ForOp>(
              prod.getLoc(), prod.getLowerBound(), prod.getUpperBound(),
              prod.getStep(), ValueRange{cons.getInitArgs()[0]});
          fused->setDiscardableAttrs(cons->getDiscardableAttrDictionary());
          Block *fBb = fused.getBody();
          if (fBb->mightHaveTerminator())
            rw.eraseOp(fBb->getTerminator());
          rw.setInsertionPointToEnd(fBb);
          IRMapping mapping;
          mapping.map(prod.getInductionVar(), fused.getInductionVar());
          for (Operation &sub : prod.getBody()->without_terminator())
            if (!slotWrites.contains(&sub))
              rw.clone(sub, mapping);
          mapping.map(consIter, fused.getRegionIterArgs()[0]);
          mapping.map(selected, mapping.lookupOrDefault(elemVal));
          Value nextAcc = rw.clone(*redOp, mapping)->getResult(0);
          rw.create<scf::YieldOp>(prod.getLoc(), ValueRange{nextAcc});
          cons.getResult(0).replaceAllUsesWith(fused.getResult(0));
          rw.eraseOp(cons);
          rw.eraseOp(prod);
          eraseDeadInBlock(*fBb, rw);
          changedBlk = true;
          break;
        }
      }
      eraseDeadInBlock(*blk, rw);
    });
  }

  for (auto loop : body.getOps<scf::ForOp>()) {
    SmallVector<scf::IfOp, 4> candIfs;
    for (auto ifOp : loop.getBody()->getOps<scf::IfOp>()) {
      if (ifOp.getElseRegion().empty() || ifOp.getNumResults() == 0)
        continue;
      if (!llvm::all_of(ifOp.getResultTypes(), [](Type t) {
            return isa<FloatType, IntegerType, IndexType>(t);
          }))
        continue;
      auto safeRegion = [](Region &reg) {
        for (Operation &op : reg.front().without_terminator()) {
          if (op.getNumRegions() != 0 || !isPure(&op))
            return false;
        }
        return true;
      };
      if (safeRegion(ifOp.getThenRegion()) && safeRegion(ifOp.getElseRegion()))
        candIfs.push_back(ifOp);
    }
    for (scf::IfOp ifOp : candIfs) {
      for (Region *reg : {&ifOp.getThenRegion(), &ifOp.getElseRegion()}) {
        SmallVector<Operation *, 8> toMove;
        for (Operation &op : reg->front().without_terminator())
          toMove.push_back(&op);
        for (Operation *op : toMove)
          op->moveBefore(ifOp);
      }
      rw.setInsertionPoint(ifOp);
      auto *tTerm = ifOp.getThenRegion().front().getTerminator();
      auto *eTerm = ifOp.getElseRegion().front().getTerminator();
      SmallVector<Value, 4> selects;
      for (unsigned k = 0; k < ifOp.getNumResults(); ++k) {
        Value tVal = tTerm->getOperand(k), eVal = eTerm->getOperand(k);
        auto sel = rw.create<arith::SelectOp>(ifOp.getLoc(),
                                              ifOp.getCondition(), tVal, eVal);
        if (isCommonVal(ifOp.getCondition()) && isCommonVal(tVal) &&
            isCommonVal(eVal))
          sel->setAttr("cpu.owner_common", rw.getUnitAttr());
        selects.push_back(sel.getResult());
      }
      rw.replaceOp(ifOp, selects);
    }
  }
}

struct OwnerCanonicalizePass
    : PassWrapper<OwnerCanonicalizePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OwnerCanonicalizePass)
  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.empty() || fn.front().empty())
        continue;
      Operation &task = fn.front().front();
      if (task.getName().getStringRef() != "cpu.owner_task")
        continue;
      canonicalizeOwnerSpace(task.getRegion(0).front().front());
    }
  }
};
} // namespace

void addOwnerCanonicalizePass(OpPassManager &pm) {
  pm.addPass(std::make_unique<OwnerCanonicalizePass>());
}

} // namespace intentdsl::cpu
