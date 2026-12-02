#include "compilerinfra/Proofs.h"
#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/FoldProducts.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedGeometry.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/PrefixContraction.h"
#include "intentdsl/levels/execution/cpu/ir/RepeatedScore.h"
#include "intentdsl/levels/execution/cpu/ir/ScoreCache.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
using namespace mlir;
using namespace compilerinfra;
namespace intentdsl::cpu {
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
LogicalResult verifyOwnerLayouts(func::FuncOp fn, Operation &space,
                                 const TargetProfile &p) {
  auto facts = p.services.get<CallFacts>();
  auto grain = space.getAttrOfType<IntegerAttr>("cpu.grain");
  if (auto parts = space.getAttrOfType<IntegerAttr>("cpu.column_partitions")) {
    auto plan = facts ? kir::columnFold(space, *facts) : std::nullopt;
    if (!plan || !grain || grain.getInt() != 1 ||
        space.getAttr("cpu.column_rows") !=
            Builder(fn.getContext()).getI64IntegerAttr(plan->rows) ||
        !fitsColumnFold(*plan, parts.getInt(), *p.services.get<RowMachine>()))
      return space.emitError("invalid partitioned column reduction");
  }
  if (facts && failed(kir::verifyProjectedOwners(space, *facts)))
    return failure();
  int64_t limit = 256;
  if (facts && space.hasAttr("cpu.fold_panel")) {
    auto axis =
        space.getAttrOfType<DenseI64ArrayAttr>("axes").asArrayRef().back();
    if (auto *dims = facts->shapeOf(space.getOperands().back()))
      limit = std::max(limit, (*dims)[axis].getAsInteger().value_or(0));
  }
  if (!facts || !grain || grain.getInt() < 1 || grain.getInt() > limit ||
      !llvm::isPowerOf2_64(grain.getInt()) ||
      space.getAttr("cpu.owners") !=
          Builder(fn.getContext())
              .getI64IntegerAttr(kir::ownerCount(&space, *facts)))
    return space.emitError(
        "owner range or task grain disagrees with call facts");
  for (auto arg : fn.getArguments())
    if (isa<MemRefType>(arg.getType()))
      for (auto key : {"shape", "strides"}) {
        auto *input =
            facts->arguments[arg.getArgNumber()].getAsObject()->getArray(key);
        auto attr = fn.getArgAttrOfType<DenseI64ArrayAttr>(
            arg.getArgNumber(), std::string("cpu.") + key);
        if (!input || !attr || attr.size() != input->size())
          return fn.emitError("missing task layout");
        for (auto [a, v] : llvm::zip(attr.asArrayRef(), *input))
          if (v.getAsInteger() != a)
            return fn.emitError("incorrect task layout");
      }
  return success();
}
} // namespace

bool ownerTask(func::FuncOp fn) {
  return fn && !fn.empty() &&
         fn.front().front().getName().getStringRef() == "cpu.owner_task";
}
LogicalResult verifyOwnerGrain(func::FuncOp fn, Operation &space,
                               const TargetProfile &p) {
  if (space.getAttr("cpu.vector_panel") != orderedGeometry(space, p))
    return space.emitError(
        "ordered vector panel disagrees with the target or view geometry");
  if (failed(kir::verifyOwnerBody(fn, space, "cpu")))
    return failure();
  auto facts = p.services.get<CallFacts>();
  auto grain = space.getAttrOfType<IntegerAttr>("cpu.grain");
  auto cached = space.getAttrOfType<IntegerAttr>("cpu.score_cache");
  if (auto axis = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner")) {
    auto reuse =
        facts ? sharedInterval(&space, *facts, *p.services.get<RowMachine>())
              : std::nullopt;
    auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
    int64_t w = batch ? batch.getInt() : 0;
    if (!reuse || axis.getInt() != reuse->axis || cached ||
        !llvm::isPowerOf2_64(w) || w < 2 ||
        w > (space.hasAttr("cpu.value_width")
                 ? std::max(p.services.get<RowMachine>()->orderedMatrixOwners,
                            p.services.get<RowMachine>()->packedOwners)
                 : std::max(p.services.get<RowMachine>()->packedOwners,
                            space.hasAttr("cpu.batch_score_window") ? p.services.get<RowMachine>()->repeatedScoreOwners : 0u)) ||
        !grain || grain.getInt() % w || reuse->group % w || reuse->extent % w)
      return space.emitError("shared interval must project identical input "
                             "coordinates across independent owners");
    if (space.getRegion(0).hasOneBlock() && axis.getInt() >= 0 &&
        static_cast<unsigned>(axis.getInt()) <
            space.getRegion(0).front().getNumArguments()) {
      Value innerArg = space.getRegion(0).front().getArgument(axis.getInt());
      compilerinfra::IntegerRangeContext tailRanges(fn.getOperation());
      auto badTail = space.walk([&](Operation *op) {
        // Scalarized row publications use memref.store instead of slice_write.
        // Their directly projected owner coordinate has the same packed span.
        if (auto store = dyn_cast<memref::StoreOp>(op)) {
          auto *shape = facts->shapeOf(store.getMemRef());
          for (auto [i, coord] : llvm::enumerate(store.getIndices()))
            if (coord == innerArg &&
                (!shape || i >= shape->size() ||
                 (*shape)[i].getAsInteger().value_or(-1) < reuse->extent))
              return WalkResult::interrupt();
        }
        if (!isa<compilerinfra::TiledAccessOpInterface>(op) ||
            !llvm::is_contained(op->getOperands(), innerArg))
          return WalkResult::advance();
        auto tp = compilerinfra::proveTailAccess(op, &tailRanges);
        return (tp.proven &&
                tp.kind == compilerinfra::TailKind::ExactInBounds)
                   ? WalkResult::advance()
                   : WalkResult::interrupt();
      });
      if (badTail.wasInterrupted())
        return space.emitError(
            "packed cpu.owner_batch tile exceeds proven owner-axis extent");
    }
    auto bad = space.walk([&](Operation *op) {
      return op->hasAttr("cpu.owner_common") !=
                     (op->getNumResults() == 1 &&
                      invariantOwnerValue(op->getResult(0), space, *reuse))
                 ? WalkResult::interrupt()
                 : WalkResult::advance();
    });
    if (bad.wasInterrupted())
      return space.emitError("invalid common value for packed owners");
  } else {
    auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
    if (!batch || batch.getInt() != 1 ||
        space
            .walk([](Operation *op) {
              return op->hasAttr("cpu.owner_common") ? WalkResult::interrupt()
                                                     : WalkResult::advance();
            })
            .wasInterrupted())
      return space.emitError(
          "unpacked owner space requires cpu.owner_batch = 1 without common marks");
  }
  auto panel = cached ? reusableScores(&space, p) : std::nullopt;
  if (cached && (!panel || cached.getInt() != panel->keys))
    return space.emitError(
        "score cache requires two equivalent contractions over the key axis");
  auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  auto repeat =
      (batch && batch.getInt() > 1) ? repeatedScore(space) : std::nullopt;
  auto window = space.getAttrOfType<IntegerAttr>("cpu.batch_score_window");
  if (window &&
      (!batch || batch.getInt() < 2 || !repeat || window.getInt() <= 0 ||
       (!space.hasAttr("cpu.online_normalization") && !space.hasAttr("cpu.prefix_contraction") &&
        window.getInt() >
            scoreSlotLimit(*p.services.get<RowMachine>()) / batch.getInt())))
    return space.emitError("invalid private score window");
  Operation *expectedRecord =
      panel ? panel->record : (window && repeat ? repeat->record : nullptr);
  Operation *expectedReplay =
      panel ? panel->replay : (window && repeat ? repeat->replay : nullptr);
  auto inner = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  auto dotPanel =
      window && inner && batch
          ? selectOrderedDot(space, p, inner.getInt(), batch.getInt())
          : std::nullopt;
  auto scoreTile = space.getAttrOfType<IntegerAttr>("cpu.score_tile");
  bool online = space.hasAttr("cpu.online_normalization");
  if (scoreTile &&
      (!dotPanel ||
       !acceptsScoreTile(*p.services.get<RowMachine>(), scoreTile.getInt(),
                         dotPanel->tokens, online)))
    return space.emitError("invalid ordered dot tile");
  if (online &&
      (!scoreTile || !space.hasAttr("cpu.value_width") ||
       fn->getAttrOfType<StringAttr>("kir.normalization") != "online-eligible"))
    return space.emitError(
        "online normalization requires a permitted contraction chain");
  auto implId = Builder(fn.getContext())
                    .getStringAttr("exits/" + p.name + "::onednn-brgemm-bf16");
  auto valueWidth = space.getAttrOfType<IntegerAttr>("cpu.value_width");
  auto valuePanel = valueWidth && dotPanel
                        ? orderedValuePanel(space, *facts, *dotPanel)
                        : std::nullopt;
  if (space.hasAttr("cpu.prefix_contraction") &&
      (online || !scoreTile || !valuePanel || !inner || !batch ||
       !acceptsPrefixContraction(space, *facts, *p.services.get<RowMachine>(),
                                 inner.getInt(), batch.getInt(), *valuePanel)))
    return space.emitError("prefix contraction requires matching aligned causal folds");
  if (valueWidth && (!scoreTile || !valuePanel || !valuePanel->supported(p) ||
                     !window || window.getInt() < valuePanel->tokens ||
                     valuePanel->columns != valueWidth.getInt()))
    return space.emitError("invalid ordered value panel");
  if (space.hasAttr("cpu.worker_output_ftz") !=
      (valuePanel && allowsWorkerOutputFtz(space, p)))
    return space.emitError(
        "worker flush mode requires uniform output denormal permission");
  auto marks = space.walk([&](Operation *v) {
    if (v->getAttr("cpu.pv_engine") !=
        (valuePanel && v == valuePanel->add ? implId : StringAttr{}))
      return WalkResult::interrupt();
    if (v->getAttr("cpu.panel_engine") !=
        ((scoreTile && dotPanel && v == dotPanel->dot) ? implId : StringAttr{}))
      return WalkResult::interrupt();
    if (v->hasAttr("cpu.record_score") != (v == expectedRecord) ||
        v->hasAttr("cpu.replay_score") != (v == expectedReplay))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (marks.wasInterrupted())
    return space.emitError(
        "score recording and replay must refer to the same key and query");
  return verifyOwnerLayouts(fn, space, p);
}

llvm::Error materializeOwnerBuffers(func::FuncOp fn, RewriterBase &rw,
                                    const TargetProfile &profile, StringRef realization) {
  auto &task = fn.front().front();
  task.setAttr("cpu.realization", rw.getStringAttr(realization));
  task.removeAttr("cpu.storage");
  auto &space = task.getRegion(0).front().front();
  auto &body = space.getRegion(0).front();
  Location loc = space.getLoc();
  OpBuilder::InsertionGuard guard(rw);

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

  // 0. Strip dead pass-through carries and trivial selects on unbuffered tasks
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
        for (NamedAttribute na : ifOp->getAttrs())
          newIf->setAttr(na.getName(), na.getValue());
        auto moveBody = [&](Block *src, Block *dst, ArrayRef<Value> yVals) {
          if (dst->mightHaveTerminator())
            rw.eraseOp(dst->getTerminator());
          for (Operation &sub : llvm::make_early_inc_range(src->without_terminator()))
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
        for (unsigned k : keep) {
          newInits.push_back(lp.getInitArgs()[k]);
          newYields.push_back(term->getOperand(k));
        }
        rw.setInsertionPoint(lp);
        auto newLp = rw.create<scf::ForOp>(lp.getLoc(), lp.getLowerBound(),
                                           lp.getUpperBound(), lp.getStep(),
                                           newInits);
        for (NamedAttribute na : lp->getAttrs())
          newLp->setAttr(na.getName(), na.getValue());
        Block *srcBb = lp.getBody();
        Block *dstBb = newLp.getBody();
        if (dstBb->mightHaveTerminator())
          rw.eraseOp(dstBb->getTerminator());
        lp.getInductionVar().replaceAllUsesWith(newLp.getInductionVar());
        for (auto [idx, k] : llvm::enumerate(keep))
          lp.getRegionIterArgs()[k].replaceAllUsesWith(
              newLp.getRegionIterArgs()[idx]);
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
    SmallVector<Block *, 8> blocks;
    space.walk<WalkOrder::PostOrder>([&](Block *blk) { blocks.push_back(blk); });
    for (Block *blk : blocks) {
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
          if (!kOpt || *kOpt < 2 || *kOpt > 64 ||
              getConstantIntValue(prod.getLowerBound()) != 0 ||
              getConstantIntValue(prod.getStep()) != 1 ||
              prod.getNumRegionIterArgs() != unsigned(*kOpt) ||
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
          bool slotsOk = true;
          for (int64_t r = 0; r < K; ++r) {
            Value iterR = prod.getRegionIterArgs()[r];
            auto sel = prodTerm->getOperand(r).getDefiningOp<arith::SelectOp>();
            if (!iterR.hasOneUse() || !sel ||
                sel->getBlock() != prod.getBody() ||
                sel.getFalseValue() != iterR ||
                !matchEqIvConst(sel.getCondition(), prod.getInductionVar(),
                                r)) {
              slotsOk = false;
              break;
            }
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
          bool isFloatAdd = false;
          bool isKirMapAdd = false;
          if (auto af = dyn_cast<arith::AddFOp>(redOp)) {
            isFloatAdd = true;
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
            isKirMapAdd = true;
            muxVal = redOp->getOperand(0) == consIter
                         ? redOp->getOperand(1)
                         : (redOp->getOperand(1) == consIter
                                ? redOp->getOperand(0)
                                : Value{});
          }
          if (!muxVal)
            continue;
          bool muxOk = true;
          for (int64_t r = K - 1; r >= 1; --r) {
            auto sel = muxVal.getDefiningOp<arith::SelectOp>();
            if (!sel || sel->getBlock() != cons.getBody() ||
                sel.getTrueValue() != prod.getResult(r) ||
                !matchEqIvConst(sel.getCondition(), cons.getInductionVar(),
                                r)) {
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
          for (NamedAttribute na : cons->getAttrs())
            fused->setAttr(na.getName(), na.getValue());
          Block *fBb = fused.getBody();
          if (fBb->mightHaveTerminator())
            rw.eraseOp(fBb->getTerminator());
          prod.getInductionVar().replaceAllUsesWith(fused.getInductionVar());
          for (Operation &sub :
               llvm::make_early_inc_range(prod.getBody()->without_terminator()))
            sub.moveBefore(fBb, fBb->end());
          rw.setInsertionPointToEnd(fBb);
          Value nextAcc;
          if (isKirMapAdd) {
            OperationState ms(cons.getLoc(), "kir.map");
            ms.addOperands({fused.getRegionIterArgs()[0], elemVal});
            ms.addTypes({cons.getResult(0).getType()});
            ms.addAttributes(redOp->getAttrs());
            nextAcc = rw.create(ms)->getResult(0);
          } else if (isFloatAdd) {
            auto af = cast<arith::AddFOp>(redOp);
            nextAcc = rw.create<arith::AddFOp>(
                cons.getLoc(), fused.getRegionIterArgs()[0], elemVal,
                af.getFastmathAttr());
          } else {
            nextAcc = rw.create<arith::AddIOp>(
                cons.getLoc(), fused.getRegionIterArgs()[0], elemVal);
          }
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
    }
  }

  // 1. Flatten side-effect-free scalar scf.if inside owner folds into arith.select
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
          if (op.getNumRegions() != 0 || !isMemoryEffectFree(&op) ||
              isa<arith::DivSIOp, arith::DivUIOp, arith::FloorDivSIOp,
                  arith::CeilDivSIOp, arith::RemSIOp, arith::RemUIOp>(&op))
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

  // 2. Tighten associative fold upper bounds under monotonic prefix predicates
  {
    auto topLoops = llvm::to_vector(body.getOps<scf::ForOp>());
    auto isFloatConst = [](Value v, bool wantNegInf, bool wantZero) {
      auto cst = v ? v.getDefiningOp<arith::ConstantOp>() : arith::ConstantOp();
      auto fa = cst ? dyn_cast<FloatAttr>(cst.getValue()) : FloatAttr();
      if (!fa)
        return false;
      return (wantNegInf && fa.getValue().isNegInfinity()) ||
             (wantZero && fa.getValue().isPosZero());
    };
    auto sameTopExpr = [&](auto &self, Value x, Value y) -> bool {
      if (x == y)
        return true;
      auto *px = x ? x.getDefiningOp() : nullptr;
      auto *py = y ? y.getDefiningOp() : nullptr;
      if (!px || !py || px->getBlock() != &body || py->getBlock() != &body ||
          px->getName() != py->getName() || px->getNumRegions() != 0 ||
          px->getNumResults() != 1 || x.getType() != y.getType() ||
          px->getPropertiesAsAttribute() != py->getPropertiesAsAttribute() ||
          px->getNumOperands() != py->getNumOperands())
        return false;
      return llvm::all_of(
          llvm::zip(px->getOperands(), py->getOperands()),
          [&](auto pair) { return self(self, std::get<0>(pair), std::get<1>(pair)); });
    };
    auto isTopLevelVal = [&](Value v) {
      if (auto ba = dyn_cast<BlockArgument>(v))
        return ba.getOwner() == &body || ba.getOwner() == &fn.front();
      auto *def = v.getDefiningOp();
      return def && def->getBlock() == &body &&
             def->isBeforeInBlock(topLoops.front());
    };
    auto extractPrefixBound = [&](Value cond, Value iv,
                                  bool &inPrefixWhenTrue) -> Value {
      auto cmp = cond ? cond.getDefiningOp<arith::CmpIOp>() : arith::CmpIOp();
      if (!cmp)
        return {};
      auto pred = cmp.getPredicate();
      if (pred == arith::CmpIPredicate::sge && cmp.getRhs() == iv &&
          isTopLevelVal(cmp.getLhs())) {
        inPrefixWhenTrue = true;
        return cmp.getLhs();
      }
      if (pred == arith::CmpIPredicate::sle && cmp.getLhs() == iv &&
          isTopLevelVal(cmp.getRhs())) {
        inPrefixWhenTrue = true;
        return cmp.getRhs();
      }
      return {};
    };
    Value guardedView;
    auto zeroOutOfPrefix = [&](auto &self, Value v, Value iv,
                               Value &boundOut) -> bool {
      if (auto sel = v.getDefiningOp<arith::SelectOp>()) {
        bool inTrue = false;
        Value bnd = extractPrefixBound(sel.getCondition(), iv, inTrue);
        if (!bnd)
          return false;
        Value outVal = inTrue ? sel.getFalseValue() : sel.getTrueValue();
        if (!isFloatConst(outVal, false, true))
          return false;
        if (boundOut && !sameTopExpr(sameTopExpr, boundOut, bnd))
          return false;
        boundOut = bnd;
        return true;
      }
      auto *def = v.getDefiningOp();
      if (!def)
        return false;
      if (isa<arith::TruncFOp, arith::ExtFOp>(def) ||
          def->getName().stripDialect() == "lane_splat")
        return self(self, def->getOperand(0), iv, boundOut);
      if (auto mul = dyn_cast<arith::MulFOp>(def)) {
        // A masked zero times Inf or NaN is observable. The selected PV
        // contract has already proved the packed view immutable for this call.
        if (!mul->hasOneUse() ||
            !(*mul->getUsers().begin())->hasAttr("cpu.pv_engine"))
          return false;
        for (unsigned i = 0; i < 2; ++i) {
          auto ext = mul->getOperand(i).getDefiningOp<arith::ExtFOp>();
          auto *read = ext ? ext.getIn().getDefiningOp() : nullptr;
          if (!read || read->getName().stripDialect() != "slice_read")
            continue;
          Value view = read->getOperand(0);
          if ((!guardedView || guardedView == view) &&
              self(self, mul->getOperand(1-i), iv, boundOut)) {
            guardedView = view;
            return true;
          }
        }
      }
      return false;
    };

    bool allBounded = !topLoops.empty();
    Value commonBound;
    for (size_t li = 0; li < topLoops.size() && allBounded; ++li) {
      scf::ForOp lp = topLoops[li];
      if (!lp->hasAttr("kir.reassociate") ||
          !matchPattern(lp.getStep(), m_One()) || lp.getNumResults() == 0) {
        allBounded = false;
        break;
      }
      if (li > 0 &&
          (!sameTopExpr(sameTopExpr, topLoops[0].getLowerBound(),
                        lp.getLowerBound()) ||
           !sameTopExpr(sameTopExpr, topLoops[0].getUpperBound(),
                        lp.getUpperBound()))) {
        allBounded = false;
        break;
      }
      Value iv = lp.getInductionVar();
      auto *term = lp.getBody()->getTerminator();
      for (unsigned k = 0; k < lp.getNumResults(); ++k) {
        Value initArg = lp.getInitArgs()[k];
        Value iterArg = lp.getRegionIterArgs()[k];
        Value yVal = term->getOperand(k);
        if (auto mx = yVal.getDefiningOp<arith::MaxNumFOp>()) {
          if (!isFloatConst(initArg, true, false)) {
            allBounded = false;
            break;
          }
          Value stepVal =
              mx.getLhs() == iterArg
                  ? mx.getRhs()
                  : (mx.getRhs() == iterArg ? mx.getLhs() : Value{});
          auto sel =
              stepVal ? stepVal.getDefiningOp<arith::SelectOp>() : arith::SelectOp();
          bool inTrue = false;
          Value bnd =
              sel ? extractPrefixBound(sel.getCondition(), iv, inTrue) : Value{};
          Value outVal =
              sel ? (inTrue ? sel.getFalseValue() : sel.getTrueValue()) : Value{};
          if (!bnd || !isFloatConst(outVal, true, false) ||
              (commonBound && !sameTopExpr(sameTopExpr, commonBound, bnd))) {
            allBounded = false;
            break;
          }
          commonBound = bnd;
        } else if (auto ad = yVal.getDefiningOp<arith::AddFOp>()) {
          Value delta =
              ad.getLhs() == iterArg
                  ? ad.getRhs()
                  : (ad.getRhs() == iterArg ? ad.getLhs() : Value{});
          if (!delta || !zeroOutOfPrefix(zeroOutOfPrefix, delta, iv, commonBound)) {
            allBounded = false;
            break;
          }
        } else {
          allBounded = false;
          break;
        }
      }
    }

    if (allBounded && commonBound) {
      int64_t B = batchAttr ? batchAttr.getInt() : 1;
      bool canTighten = false;
      rw.setInsertionPoint(topLoops.front());
      auto maybeMarkCommon = [&](Operation *op) -> Value {
        if (B > 1)
          op->setAttr("cpu.owner_common", rw.getUnitAttr());
        return op->getResult(0);
      };
      Value exclusive;
      if (B == 1) {
        Value c1 = rw.create<arith::ConstantIndexOp>(loc, 1);
        exclusive = rw.create<arith::AddIOp>(loc, commonBound, c1);
        canTighten = true;
      } else if (isCommonVal(commonBound)) {
        Value c1 = maybeMarkCommon(rw.create<arith::ConstantIndexOp>(loc, 1));
        exclusive =
            maybeMarkCommon(rw.create<arith::AddIOp>(loc, commonBound, c1));
        canTighten = true;
      } else if (innerAttr &&
                 commonBound == body.getArgument(innerAttr.getInt())) {
        Value cB = maybeMarkCommon(rw.create<arith::ConstantIndexOp>(loc, B));
        Value c1 = maybeMarkCommon(rw.create<arith::ConstantIndexOp>(loc, 1));
        Value qGrp = maybeMarkCommon(
            rw.create<arith::FloorDivSIOp>(loc, commonBound, cB));
        Value nextGrp =
            maybeMarkCommon(rw.create<arith::AddIOp>(loc, qGrp, c1));
        exclusive = maybeMarkCommon(rw.create<arith::MulIOp>(loc, nextGrp, cB));
        canTighten = true;
      }
      if (canTighten) {
        Value lo0 = topLoops.front().getLowerBound();
        Value hi0 = topLoops.front().getUpperBound();
        if (guardedView) {
          OperationState check(loc, "cpu.all_finite");
          check.addOperands(guardedView);
          check.addTypes(rw.getI1Type());
          Value finite = maybeMarkCommon(rw.create(check));
          exclusive = maybeMarkCommon(
              rw.create<arith::SelectOp>(loc, finite, exclusive, hi0));
        }
        Value gtLo = maybeMarkCommon(rw.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::sgt, exclusive, lo0));
        Value clamped = maybeMarkCommon(
            rw.create<arith::SelectOp>(loc, gtLo, exclusive, lo0));
        Value ltHi = maybeMarkCommon(rw.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::slt, clamped, hi0));
        Value tightHi = maybeMarkCommon(
            rw.create<arith::SelectOp>(loc, ltHi, clamped, hi0));
        for (scf::ForOp lp : topLoops) {
          lp.getLowerBoundMutable().assign(lo0);
          lp.getUpperBoundMutable().assign(tightHi);
        }
      }
    }
  }

  if (!cached && !window) {
    screenRankedInsertions(body, rw, profile);
    return llvm::Error::success();
  }

  Operation *recordOp = nullptr, *replayOp = nullptr;
  space.walk([&](Operation *op) {
    if (op->hasAttr("cpu.record_score"))
      recordOp = op;
    if (op->hasAttr("cpu.replay_score"))
      replayOp = op;
  });
  if (!recordOp || !replayOp)
    return llvm::createStringError(
        "missing score record/replay marks for local buffer materialization");

  int64_t slots = cached ? cached.getInt() : window.getInt();
  StringRef role = cached ? "score_cache" : "score_window";
  rw.setInsertionPointToStart(&body);
  OperationState bufState(loc, "cpu.local_buffer");
  bufState.addAttribute("elements", rw.getI64IntegerAttr(slots));
  bufState.addAttribute("element_type", TypeAttr::get(rw.getF32Type()));
  bufState.addAttribute("role", rw.getStringAttr(role));
  bufState.addTypes(MemRefType::get({slots}, rw.getF32Type()));
  Value buf = rw.create(bufState)->getResult(0);

  if (cached) {
    auto loop1 = recordOp->getParentOfType<scf::ForOp>();
    auto loop2 = replayOp->getParentOfType<scf::ForOp>();
    if (!loop1 || !loop2)
      return llvm::createStringError("score cache marks must reside in folds");
    recordOp->removeAttr("cpu.record_score");
    rw.setInsertionPointAfter(recordOp);
    OperationState st(loc, "cpu.buffer_store");
    st.addOperands({recordOp->getResult(0), buf, loop1.getInductionVar()});
    rw.create(st);

    rw.setInsertionPoint(replayOp);
    OperationState ld(loc, "cpu.buffer_load");
    ld.addOperands({buf, loop2.getInductionVar()});
    ld.addTypes(replayOp->getResult(0).getType());
    Value loaded = rw.create(ld)->getResult(0);
    replayOp->replaceAllUsesWith(ValueRange{loaded});
    rw.eraseOp(replayOp);
    eraseDeadInBlock(*loop2.getBody(), rw);
    return llvm::Error::success();
  }

  // Materialize windowed score recording, replay, and over-window recompute
  auto loop1 = recordOp->getParentOfType<scf::ForOp>();
  auto loop2 = replayOp->getParentOfType<scf::ForOp>();
  if (!loop1 || !loop2 || loop1->getBlock() != &body ||
      loop2->getBlock() != &body)
    return llvm::createStringError(
        "windowed score marks must reside in top-level owner folds");

  auto markCommon = [&](Operation *op) -> Value {
    op->setAttr("cpu.owner_common", rw.getUnitAttr());
    return op->getResult(0);
  };

  Value lo = loop1.getLowerBound();
  Value hi = loop1.getUpperBound();
  recordOp->removeAttr("cpu.record_score");

  rw.setInsertionPointAfter(recordOp);
  Value off1 =
      markCommon(rw.create<arith::SubIOp>(loc, loop1.getInductionVar(), lo));
  Value win1 = markCommon(rw.create<arith::ConstantIndexOp>(loc, slots));
  Value inWin = markCommon(
      rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, off1, win1));
  auto storeIf = rw.create<scf::IfOp>(loc, TypeRange{}, inWin, false);
  storeIf->setAttr("cpu.window_guard", rw.getUnitAttr());
  rw.setInsertionPointToStart(&storeIf.getThenRegion().front());
  OperationState st(loc, "cpu.buffer_store");
  st.addOperands({recordOp->getResult(0), buf, off1});
  rw.create(st);

  // Build two-way scf.if (hi - lo <= slots) around loop2
  rw.setInsertionPoint(loop2);
  Value span = markCommon(rw.create<arith::SubIOp>(loc, hi, lo));
  Value win2 = markCommon(rw.create<arith::ConstantIndexOp>(loc, slots));
  Value fits = markCommon(
      rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, span, win2));
  auto replayIf =
      rw.create<scf::IfOp>(loc, loop2.getResultTypes(), fits, true);
  replayIf->setAttr("cpu.window_branch", rw.getUnitAttr());

  // Then branch: clone loop2, replace replayOp with buffer_load, erase dead score ops
  {
    auto &thenBb = replayIf.getThenRegion().front();
    rw.setInsertionPointToStart(&thenBb);
    IRMapping map;
    auto replayLoop = cast<scf::ForOp>(rw.clone(*loop2.getOperation(), map));
    Operation *clonedReplay = nullptr;
    for (Operation &op : *replayLoop.getBody()) {
      if (op.hasAttr("cpu.replay_score")) {
        clonedReplay = &op;
        break;
      }
    }
    if (!clonedReplay)
      return llvm::createStringError("missing cloned replay op in window");
    rw.setInsertionPoint(clonedReplay);
    Value off2 = markCommon(
        rw.create<arith::SubIOp>(loc, replayLoop.getInductionVar(), lo));
    OperationState ld(loc, "cpu.buffer_load");
    ld.addOperands({buf, off2});
    ld.addTypes(clonedReplay->getResult(0).getType());
    Value loaded = rw.create(ld)->getResult(0);
    clonedReplay->replaceAllUsesWith(ValueRange{loaded});
    rw.eraseOp(clonedReplay);
    eraseDeadInBlock(*replayLoop.getBody(), rw);

    rw.setInsertionPointToEnd(&thenBb);
    if (thenBb.mightHaveTerminator())
      thenBb.getTerminator()->erase();
    rw.create<scf::YieldOp>(loc, replayLoop.getResults());
  }

  // Else branch: move original loop2 for over-window recomputation
  replayOp->removeAttr("cpu.replay_score");
  loop2.walk([](arith::AddFOp add) { add->removeAttr("cpu.pv_engine"); });
  loop2->replaceAllUsesWith(replayIf.getResults());
  {
    auto &elseBb = replayIf.getElseRegion().front();
    if (elseBb.mightHaveTerminator())
      elseBb.getTerminator()->erase();
    loop2->moveBefore(&elseBb, elseBb.end());
    rw.setInsertionPointToEnd(&elseBb);
    rw.create<scf::YieldOp>(loc, loop2.getResults());
  }
  return llvm::Error::success();
}

LogicalResult verifyOwnerBuffers(func::FuncOp fn, const TargetProfile &p,
                                 StringRef realization) {
  auto &task = fn.front().front();
  Builder b(fn.getContext());
  if (task.getOperands() != fn.getArguments() ||
      !llvm::hasSingleElement(task.getRegion(0)) ||
      task.getRegion(0).front().getOperations().size() != 2 ||
      fn.front().getOperations().size() != 3 ||
      task.getNextNode()->getName().getStringRef() != "cpu.join" ||
      task.getNextNode()->getOperand(0) != task.getResult(0) ||
      task.getRegion(0).front().back().getName().getStringRef() != "cpu.end")
    return task.emitError("invalid ordered task captures or completion");
  if (task.hasAttr("cpu.storage") ||
      task.getAttr("cpu.realization") != b.getStringAttr(realization))
    return task.emitError("incorrect ordered task carry storage");

  auto &space = task.getRegion(0).front().front();
  if (space.getName().getStringRef() != "cpu.owner_space" ||
      !llvm::hasSingleElement(space.getRegion(0)))
    return space.emitError("expected cpu.owner_space");
  if (failed(verifyOwnerLayouts(fn, space, p)))
    return failure();

  auto valueWidth = space.getAttrOfType<IntegerAttr>("cpu.value_width");
  if (space.hasAttr("cpu.worker_output_ftz") !=
      (valueWidth && allowsWorkerOutputFtz(space, p)))
    return space.emitError("invalid materialized worker denormal mode");
  if (valueWidth) {
    auto inner = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
    auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
    auto qk = inner && batch
                  ? selectOrderedDot(space, p, inner.getInt(), batch.getInt())
                  : std::nullopt;
    auto pv = qk ? orderedValuePanel(space, *p.services.get<CallFacts>(), *qk)
                 : std::nullopt;
    auto engine = b.getStringAttr("exits/" + p.name + "::onednn-brgemm-bf16");
    if (!pv || !pv->supported(p) || pv->columns != valueWidth.getInt() ||
        qk->dot->getAttr("cpu.panel_engine") != engine ||
        space
            .walk([&](Operation *op) {
              return op->getAttr("cpu.pv_engine") ==
                             (op == pv->add ? engine : StringAttr{})
                         ? WalkResult::advance()
                         : WalkResult::interrupt();
            })
            .wasInterrupted())
      return space.emitError(
          "materialized value projection must match the marked replay fold");
  } else if (space
                 .walk([](Operation *op) {
                   return op->hasAttr("cpu.pv_engine") ? WalkResult::interrupt()
                                                       : WalkResult::advance();
                 })
                 .wasInterrupted()) {
    return space.emitError("value contraction requires an ordered value panel");
  }
  // No unmaterialized score marks may remain at cpu@buffers
  bool lingeringMarks = space
                            .walk([](Operation *op) {
                              return (op->hasAttr("cpu.record_score") ||
                                      op->hasAttr("cpu.replay_score"))
                                         ? WalkResult::interrupt()
                                         : WalkResult::advance();
                            })
                            .wasInterrupted();
  if (lingeringMarks)
    return space.emitError("unmaterialized score record/replay mark at cpu@buffers");

  auto cached = space.getAttrOfType<IntegerAttr>("cpu.score_cache");
  auto window = space.getAttrOfType<IntegerAttr>("cpu.batch_score_window");
  auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  if (window &&
      (!batch || batch.getInt() < 2 || window.getInt() <= 0 ||
       (!space.hasAttr("cpu.online_normalization") && !space.hasAttr("cpu.prefix_contraction") &&
        window.getInt() >
            scoreSlotLimit(*p.services.get<RowMachine>()) / batch.getInt())))
    return space.emitError("invalid materialized score window");

  Operation *localBuf = nullptr;
  unsigned stores = 0, loads = 0;
  bool badBuf =
      space
          .walk([&](Operation *op) {
            auto n = op->getName().getStringRef();
            if (n == "cpu.local_buffer") {
              if (localBuf || op->getBlock() != &space.getRegion(0).front())
                return WalkResult::interrupt();
              auto elems = op->getAttrOfType<IntegerAttr>("elements");
              auto role = op->getAttrOfType<StringAttr>("role");
              auto mt = dyn_cast<MemRefType>(op->getResult(0).getType());
              if (!elems || elems.getInt() <= 0 || !mt || mt.getRank() != 1 ||
                  !mt.getElementType().isF32() || !role)
                return WalkResult::interrupt();
              localBuf = op;
            } else if (n == "cpu.buffer_store") {
              ++stores;
              if (!localBuf || op->getNumOperands() != 3 ||
                  op->getOperand(1) != localBuf->getResult(0) ||
                  !op->getOperand(0).getType().isF32() ||
                  !op->getOperand(2).getType().isIndex())
                return WalkResult::interrupt();
            } else if (n == "cpu.buffer_load") {
              ++loads;
              if (!localBuf || op->getNumOperands() != 2 ||
                  op->getOperand(0) != localBuf->getResult(0) ||
                  !op->getResult(0).getType().isF32() ||
                  !op->getOperand(1).getType().isIndex())
                return WalkResult::interrupt();
            }
            return WalkResult::advance();
          })
          .wasInterrupted();
  if (badBuf)
    return space.emitError("invalid task-local buffer operation in cpu.owner_space");

  if (cached || window) {
    int64_t expected = cached ? cached.getInt() : window.getInt();
    if (!localBuf ||
        localBuf->getAttrOfType<IntegerAttr>("elements").getInt() != expected ||
        stores != 1 || loads != 1)
      return space.emitError("missing materialized local score buffer, store, or load");
    if (window) {
      int64_t slots = window.getInt();
      auto isConstIdx = [](Value v, int64_t want) {
        auto cst = v ? v.getDefiningOp<arith::ConstantIndexOp>()
                     : arith::ConstantIndexOp();
        return cst && cst.value() == want;
      };
      auto sameBound = [&](auto &self, Value x, Value y) -> bool {
        if (x == y)
          return true;
        auto *px = x ? x.getDefiningOp() : nullptr;
        auto *py = y ? y.getDefiningOp() : nullptr;
        if (!px || !py || px->getName() != py->getName() ||
            px->getNumRegions() != 0 || py->getNumRegions() != 0 ||
            px->getNumResults() != 1 || py->getNumResults() != 1 ||
            x.getType() != y.getType() ||
            px->getPropertiesAsAttribute() != py->getPropertiesAsAttribute() ||
            px->getNumOperands() != py->getNumOperands())
          return false;
        return llvm::all_of(
            llvm::zip(px->getOperands(), py->getOperands()), [&](auto pair) {
              return self(self, std::get<0>(pair), std::get<1>(pair));
            });
      };
      auto isSubOf = [&](Value v, Value lhsWant, Value rhsWant) {
        auto sub = v ? v.getDefiningOp<arith::SubIOp>() : arith::SubIOp();
        return sub && sameBound(sameBound, sub.getLhs(), lhsWant) &&
               sameBound(sameBound, sub.getRhs(), rhsWant);
      };

      SmallVector<scf::IfOp, 2> guards, branches;
      space.walk([&](scf::IfOp ifOp) {
        if (ifOp->hasAttr("cpu.window_guard"))
          guards.push_back(ifOp);
        if (ifOp->hasAttr("cpu.window_branch"))
          branches.push_back(ifOp);
      });
      if (guards.size() != 1 || branches.size() != 1)
        return space.emitError(
            "windowed owner task requires unique store guard and recompute branch");

      scf::IfOp guardIf = guards[0], branchIf = branches[0];
      auto loop1 = dyn_cast_or_null<scf::ForOp>(guardIf->getParentOp());
      if (!loop1 || loop1->getBlock() != &space.getRegion(0).front() ||
          branchIf->getBlock() != &space.getRegion(0).front() ||
          !loop1->isBeforeInBlock(branchIf) ||
          !guardIf.getElseRegion().empty() || branchIf.getElseRegion().empty())
        return space.emitError("invalid windowed fold or branch placement");

      auto thenLoops =
          llvm::to_vector(branchIf.getThenRegion().front().getOps<scf::ForOp>());
      auto elseLoops =
          llvm::to_vector(branchIf.getElseRegion().front().getOps<scf::ForOp>());
      if (thenLoops.size() != 1 || elseLoops.size() != 1)
        return branchIf.emitError(
            "window branch must wrap single replay and recompute folds");
      scf::ForOp thenLoop = thenLoops[0], elseLoop = elseLoops[0];
      Value lo = loop1.getLowerBound(), hi = loop1.getUpperBound();
      if (!matchPattern(loop1.getStep(), m_One()) ||
          !matchPattern(thenLoop.getStep(), m_One()) ||
          !matchPattern(elseLoop.getStep(), m_One()) ||
          !sameBound(sameBound, lo, thenLoop.getLowerBound()) ||
          !sameBound(sameBound, lo, elseLoop.getLowerBound()) ||
          !sameBound(sameBound, hi, thenLoop.getUpperBound()) ||
          !sameBound(sameBound, hi, elseLoop.getUpperBound()))
        return branchIf.emitError(
            "windowed folds must share identical [lo, hi) iteration bounds");

      // Verify guard predicate: (iv1 - lo) < slots
      auto gCmp = guardIf.getCondition().getDefiningOp<arith::CmpIOp>();
      bool validGuardCond =
          gCmp &&
          ((gCmp.getPredicate() == arith::CmpIPredicate::slt &&
            isSubOf(gCmp.getLhs(), loop1.getInductionVar(), lo) &&
            isConstIdx(gCmp.getRhs(), slots)) ||
           (gCmp.getPredicate() == arith::CmpIPredicate::sgt &&
            isConstIdx(gCmp.getLhs(), slots) &&
            isSubOf(gCmp.getRhs(), loop1.getInductionVar(), lo)));
      if (!validGuardCond)
        return guardIf.emitError(
            "window guard condition must compare (iv - lo) < window slots");

      unsigned guardStores = 0;
      bool validStoreIdx = true;
      guardIf.getThenRegion().walk([&](Operation *o) {
        if (o->getName().getStringRef() == "cpu.buffer_store") {
          ++guardStores;
          validStoreIdx &=
              isSubOf(o->getOperand(2), loop1.getInductionVar(), lo);
        }
      });
      if (guardStores != 1 || !validStoreIdx)
        return guardIf.emitError(
            "window guard must contain the buffer_store indexed at (iv - lo)");

      // Verify replay/recompute predicate: (hi - lo) <= slots
      auto bCmp = branchIf.getCondition().getDefiningOp<arith::CmpIOp>();
      bool validBranchCond =
          bCmp &&
          ((bCmp.getPredicate() == arith::CmpIPredicate::sle &&
            isSubOf(bCmp.getLhs(), hi, lo) &&
            isConstIdx(bCmp.getRhs(), slots)) ||
           (bCmp.getPredicate() == arith::CmpIPredicate::sge &&
            isConstIdx(bCmp.getLhs(), slots) &&
            isSubOf(bCmp.getRhs(), hi, lo)) ||
           (bCmp.getPredicate() == arith::CmpIPredicate::slt &&
            isSubOf(bCmp.getLhs(), hi, lo) &&
            isConstIdx(bCmp.getRhs(), slots + 1)));
      if (!validBranchCond)
        return branchIf.emitError(
            "window branch condition must compare (hi - lo) <= window slots");

      unsigned thenLoads = 0, elseLoads = 0;
      bool validLoadIdx = true;
      thenLoop.getBody()->walk([&](Operation *o) {
        if (o->getName().getStringRef() == "cpu.buffer_load") {
          ++thenLoads;
          validLoadIdx &=
              isSubOf(o->getOperand(1), thenLoop.getInductionVar(), lo);
        }
      });
      branchIf.getElseRegion().walk([&](Operation *o) {
        if (o->getName().getStringRef() == "cpu.buffer_load")
          ++elseLoads;
      });
      if (thenLoads != 1 || !validLoadIdx)
        return branchIf.emitError(
            "window replay branch must read score window at (iv - lo)");
      if (elseLoads != 0)
        return branchIf.emitError(
            "over-window recomputation branch must not read score window");
    }
  } else if (localBuf || stores || loads) {
    return space.emitError("unexpected local buffer in unbuffered owner task");
  }
  return success();
}
LogicalResult verifyOwnerTask(func::FuncOp fn, const TargetProfile &p,
                              StringRef storage) {
  auto &task = fn.front().front();
  Builder b(fn.getContext());
  if (task.getOperands() != fn.getArguments() ||
      !llvm::hasSingleElement(task.getRegion(0)) ||
      task.getRegion(0).front().getOperations().size() != 2 ||
      fn.front().getOperations().size() != 3 ||
      task.getNextNode()->getName().getStringRef() != "cpu.join" ||
      task.getNextNode()->getOperand(0) != task.getResult(0) ||
      task.getRegion(0).front().back().getName().getStringRef() != "cpu.end")
    return task.emitError("invalid ordered task captures or completion");
  if (storage == "pending"
          ? task.getAttr("cpu.storage") != b.getStringAttr("private-values")
          : task.hasAttr("cpu.storage") ||
                task.getAttr("cpu.realization") != b.getStringAttr(storage))
    return task.emitError("incorrect ordered task carry storage");
  return verifyOwnerGrain(fn, task.getRegion(0).front().front(), p);
}
} // namespace intentdsl::cpu
namespace CI_UNIT_NAMESPACE {
using namespace intentdsl;
void ownerTasks(Unit &u) {
  DecisionFamily f;
  f.name = "ordered-owners";
  f.applies = [](Operation *o) {
    return o->getName().getStringRef() == "cpu.owner_space" &&
           !o->hasAttr("cpu.grain");
  };
  f.read = [](Operation *o) { return o->getAttr("cpu.owner_choice"); };
  f.write = [](Operation *o, Attribute a) {
    o->setAttr("cpu.owner_choice", a);
    return llvm::Error::success();
  };
  f.verify = [](Operation *o, Attribute a,
                const TargetProfile &p) -> llvm::Error {
    int64_t limit = 256;
    if (auto d = dyn_cast<DictionaryAttr>(a)) {
      if (auto parts = d.getAs<IntegerAttr>("column_partitions")) {
        auto fold = kir::columnFold(*o, *p.services.get<CallFacts>());
        if (!fold || d.size() != 2 ||
            d.get("grain") != Builder(o->getContext()).getI64IntegerAttr(1) ||
            !cpu::fitsColumnFold(*fold, parts.getInt(),
                                 *p.services.get<cpu::RowMachine>()))
          return llvm::createStringError("invalid column reduction partition");
      } else if (auto tile = d.getAs<DenseI64ArrayAttr>("fold_panel")) {
        auto *facts = p.services.get<CallFacts>();
        auto plan =
            kir::foldProducts(*o, o->getParentOfType<func::FuncOp>(), *facts);
        auto *shape = facts->shapeOf(o->getOperands().back());
        auto axis =
            o->getAttrOfType<DenseI64ArrayAttr>("axes").asArrayRef().back();
        if (!shape || !plan || tile.size() != 2 ||
            !d.getAs<IntegerAttr>("grain") ||
            !cpu::fitsProductPanel(*plan, tile[0], tile[1],
                                   (*shape)[axis].getAsInteger().value_or(0),
                                   *p.services.get<cpu::RowMachine>()) ||
            d.getAs<IntegerAttr>("grain").getInt() % tile[0])
          return llvm::createStringError("invalid contraction fold panel");
        limit = std::max(limit, (*shape)[axis].getAsInteger().value_or(0));
        if (auto error = p.checkImplementation("exits/" + p.name +
                                               (plan->nativeBf16
                                                    ? "::onednn-brgemm-bf16"
                                                    : "::onednn-brgemm-f16")))
          return error;
      } else if (auto inner = d.getAs<IntegerAttr>("inner")) {
        auto reuse = cpu::sharedInterval(o, *p.services.get<CallFacts>(),
                                         *p.services.get<cpu::RowMachine>());
        auto batch = d.getAs<IntegerAttr>("batch"),
             grain = d.getAs<IntegerAttr>("grain");
        auto w = batch ? batch.getInt() : 0;
        auto retained = d.getAs<IntegerAttr>("window");
        bool brg = bool(d.get("engine"));
        auto tile = d.getAs<IntegerAttr>("score_tile");
        bool online = d.contains("online");
        bool prefix = d.contains("prefix");
        auto panel = brg ? cpu::selectOrderedDot(*o, p, inner.getInt(), w)
                         : std::nullopt;
        auto valueWidth = d.getAs<IntegerAttr>("value_width");
        auto valuePanel = valueWidth && panel
                              ? cpu::orderedValuePanel(
                                    *o, *p.services.get<CallFacts>(), *panel)
                              : std::nullopt;
        if (!reuse || reuse->axis != inner.getInt() ||
            (prefix && (online || !valuePanel || !tile ||
                        tile.getInt() != p.services.get<cpu::RowMachine>()->orderedDotTokens ||
                        !cpu::acceptsPrefixContraction(*o, *p.services.get<CallFacts>(),
                             *p.services.get<cpu::RowMachine>(), inner.getInt(), w, *valuePanel))) ||
            (valueWidth &&
             (!valuePanel || !valuePanel->supported(p) || !retained ||
              valuePanel->columns != valueWidth.getInt() ||
              retained.getInt() < panel->tokens)) ||
            (brg &&
             (!retained ||
              d.getAs<StringAttr>("engine") != "onednn-brgemm-bf16" || !panel ||
              !tile ||
              !cpu::acceptsScoreTile(*p.services.get<cpu::RowMachine>(),
                                     tile.getInt(), panel->tokens, online))) ||
            (d.contains("online") &&
             (!valuePanel || !tile || panel->tokens % tile.getInt() ||
              o->getParentOfType<func::FuncOp>()->getAttrOfType<StringAttr>(
                  "kir.normalization") != "online-eligible")) ||
            d.size() != (retained ? 4u : 3u) + 2 * brg + bool(valueWidth) +
                            d.contains("online") + prefix ||
            w < 2 || !llvm::isPowerOf2_64(w) ||
            w > (d.contains("value_width")
                     ? std::max(p.services.get<cpu::RowMachine>()
                                    ->orderedMatrixOwners,
                                p.services.get<cpu::RowMachine>()->packedOwners)
                     : std::max(p.services.get<cpu::RowMachine>()->packedOwners,
                                retained ? p.services.get<cpu::RowMachine>()
                                               ->repeatedScoreOwners
                                         : 0u)) ||
            !grain || grain.getInt() % w || reuse->group % w ||
            reuse->extent % w ||
            (retained &&
             (retained.getInt() <= 0 ||
              (!online && !prefix &&
               retained.getInt() >
                   cpu::scoreSlotLimit(*p.services.get<cpu::RowMachine>()) /
                       w) ||
              !cpu::repeatedScore(*o))))
          return llvm::createStringError("invalid shared interval traversal");
      } else {
        auto s = cpu::reusableScores(o, p);
        auto extent = d.getAs<IntegerAttr>("scores");
        if (!s || !extent || extent.getInt() != s->keys)
          return llvm::createStringError("invalid retained score range");
      }
      a = d.get("grain");
    }
    auto w = dyn_cast<IntegerAttr>(a);
    if (!w || w.getInt() < 1 || w.getInt() > limit ||
        !llvm::isPowerOf2_64(w.getInt()))
      return llvm::createStringError("invalid ordered task grain");
    return llvm::Error::success();
  };
  f.verifyCandidate = [](Operation *, const StructuralCandidate &c,
                         const TargetProfile &p) -> llvm::Error {
    if (auto d = dyn_cast<DictionaryAttr>(c.value)) {
      auto w = d.getAs<IntegerAttr>("grain");
      if (auto parts = d.getAs<IntegerAttr>("column_partitions")) {
        if (!w || w.getInt() != 1 || c.topology != "split-column-fold" ||
            c.id != "column-parts-" + std::to_string(parts.getInt()) ||
            c.preconditions != std::vector<std::string>{"exclusive-output",
                                                        "reassociable-fold"})
          return llvm::createStringError("invalid split column candidate");
        return llvm::Error::success();
      }
      if (auto tile = d.getAs<DenseI64ArrayAttr>("fold_panel")) {
        if (!w || tile.size() != 2 || c.topology != "product-panels" ||
            c.id != "product-" + std::to_string(tile[0]) + "x" +
                        std::to_string(tile[1]) +
                        (w.getInt() == 2 * tile[0]
                             ? ""
                             : "-g" + std::to_string(w.getInt())))
          return llvm::createStringError(
              "incorrect contraction fold candidate");
        return llvm::Error::success();
      }
      bool shared = bool(d.getAs<IntegerAttr>("inner"));
      auto batch = d.getAs<IntegerAttr>("batch");
      auto tile = d.getAs<IntegerAttr>("score_tile");
      auto tw = p.services.get<cpu::RowMachine>()->orderedDotTokens;
      if (!w || shared != bool(batch) ||
          c.id != (shared ? "shared-" : "retained-") +
                      std::to_string(w.getInt()) +
                      (shared ? "x" + std::to_string(batch.getInt()) : "") +
                      (d.get("window") ? "-scores" : "") +
                      (d.get("engine") ? "-brgemm" : "") +
                      (tile && tw && tile.getInt() != tw
                           ? "-" + std::to_string(tile.getInt())
                           : "") +
                      (d.contains("value_width") ? "-pv" : "") +
                      (d.contains("online") ? "-online" : "") +
                      (d.contains("prefix") ? "-prefix" : "") ||
          c.topology !=
              (shared ? "shared-interval-owners" : "retained-scores") ||
          c.preconditions != std::vector<std::string>{"exclusive-output"})
        return llvm::createStringError("invalid retained row candidate");
      return llvm::Error::success();
    }
    if (c.id !=
            "grain-" + std::to_string(cast<IntegerAttr>(c.value).getInt()) ||
        c.topology != "independent-owners" ||
        c.preconditions != std::vector<std::string>{"exclusive-output"})
      return llvm::createStringError("incorrect owner task candidate");
    return llvm::Error::success();
  };
  u.families.push_back(
      {{std::move(f), "cpu@formed", "cpu@formed"}, COMPILERINFRA_SOURCE});
  Strategy s;
  s.name = "owner-grains";
  s.family = u.qualify("ordered-owners");
  s.enumerate = [](Operation *o, const TargetProfile &p, AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    std::vector<StructuralCandidate> cs;
    for (auto w : {1, 8, 32, 128, 256})
      cs.push_back({"grain-" + std::to_string(w),
                    "independent-owners",
                    Builder(o->getContext()).getI64IntegerAttr(w),
                    {"exclusive-output"}});
    auto *facts = p.services.get<CallFacts>();
    if (auto fold = kir::columnFold(*o, *facts)) {
      const auto &machine = *p.services.get<cpu::RowMachine>();
      Builder b(o->getContext());
      for (int64_t parts = 2; cpu::fitsColumnFold(*fold, parts, machine);
           parts = std::min(parts * 2, machine.workers)) {
        auto d = b.getDictionaryAttr(
            {b.getNamedAttr("grain", b.getI64IntegerAttr(1)),
             b.getNamedAttr("column_partitions", b.getI64IntegerAttr(parts))});
        cs.push_back({"column-parts-" + std::to_string(parts),
                      "split-column-fold",
                      d,
                      {"exclusive-output", "reassociable-fold"}});
        if (parts == machine.workers)
          break;
      }
    }
    if (auto fold =
            kir::foldProducts(*o, o->getParentOfType<func::FuncOp>(), *facts)) {
      auto engine =
          "exits/" + p.name +
          (fold->nativeBf16 ? "::onednn-brgemm-bf16" : "::onednn-brgemm-f16");
      if (auto err = p.checkImplementation(engine))
        llvm::consumeError(std::move(err));
      else {
        auto axis =
            o->getAttrOfType<DenseI64ArrayAttr>("axes").asArrayRef().back();
        auto extent = (*facts->shapeOf(o->getOperands().back()))[axis]
                          .getAsInteger()
                          .value_or(0);
        auto &machine = *p.services.get<cpu::RowMachine>();
        int64_t owners = kir::ownerCount(o, *facts);
        bool wholePlane = machine.staticCyclicFoldTasks && !fold->rectangular &&
                          extent > 0 && llvm::isPowerOf2_64(extent) &&
                          owners / extent >= machine.workers;
        Builder b(o->getContext());
        for (int64_t rows : {16, 32, 64, 128})
          for (int64_t keys : {32, 64, 128, 256}) {
            if (!cpu::fitsProductPanel(*fold, rows, keys, extent, machine))
              continue;
            auto addGrain = [&](int64_t grain) {
              auto d = b.getDictionaryAttr(
                  {b.getNamedAttr("grain", b.getI64IntegerAttr(grain)),
                   b.getNamedAttr("fold_panel",
                                  b.getDenseI64ArrayAttr({rows, keys}))});
              std::string id =
                  "product-" + std::to_string(rows) + "x" + std::to_string(keys);
              if (grain != 2 * rows)
                id += "-g" + std::to_string(grain);
              cs.push_back({id, "product-panels", d,
                            {"exclusive-output", "reassociable-fold"}, {engine}});
            };
            addGrain(2 * rows);
            if (wholePlane && extent > 2 * rows)
              addGrain(extent);
          }
      }
    }
    if (auto panel = cpu::reusableScores(o, p)) {
      Builder b(o->getContext());
      for (int w : {8, 32, 128}) {
        auto d = b.getDictionaryAttr(
            {b.getNamedAttr("grain", b.getI64IntegerAttr(w)),
             b.getNamedAttr("scores", b.getI64IntegerAttr(panel->keys))});
        cs.push_back({"retained-" + std::to_string(w),
                      "retained-scores",
                      d,
                      {"exclusive-output"}});
      }
    }
    return cs;
  };
  u.strategies.push_back({std::move(s), COMPILERINFRA_SOURCE});
  Realizer r;
  r.name = "group-owners";
  r.family = u.qualify("ordered-owners");
  r.apply = [](Operation *o, Attribute a, const TargetProfile &p,
               RewriterBase &b) -> llvm::Error {
    auto f = p.services.get<CallFacts>();
    auto count = kir::ownerCount(o, *f);
    if (count < 0)
      return llvm::createStringError("unrepresentable ordered task range");
    auto fn = o->getParentOfType<func::FuncOp>();
    for (auto arg : fn.getArguments())
      if (isa<MemRefType>(arg.getType())) {
        if (arg.getArgNumber() >= f->arguments.size())
          return llvm::createStringError("missing bound argument facts");
        const auto *obj = f->arguments[arg.getArgNumber()].getAsObject();
        if (!obj)
          return llvm::createStringError("expected view object for memref argument");
        for (auto key : {"shape", "strides"}) {
          const auto *arr = obj->getArray(key);
          if (!arr)
            return llvm::createStringError("missing shape or strides on memref argument");
          SmallVector<int64_t> values;
          for (auto &v : *arr)
            values.push_back(*v.getAsInteger());
          fn.setArgAttr(arg.getArgNumber(), std::string("cpu.") + key,
                        b.getDenseI64ArrayAttr(values));
        }
      }
    // The paired realization can be cheaper even when neither independent
    // member would select a product panel. Price it with the same machine facts.
    if (fn->hasAttr("kir.sibling_fold")) {
      SmallVector<double> rates;
      for (auto name : {"vector", "read_16_mid_bw", "sync"}) {
        auto *fact = p.services.facts.find(name);
        if (!fact || !fact->value.getAsNumber())
          break;
        rates.push_back(*fact->value.getAsNumber());
      }
      if (rates.size() == 3 && llvm::all_of(rates, [](double r) { return r > 0; }))
        fn->setAttr("cpu.fold_rates", b.getDenseF64ArrayAttr(rates));
    }
    o->removeAttr("cpu.owner_choice");
    int64_t ownerBatch = 1;
    bool useBrgemm = false, usePV = false;
    if (auto d = dyn_cast<DictionaryAttr>(a)) {
      if (auto parts = d.getAs<IntegerAttr>("column_partitions")) {
        o->setAttr("cpu.column_partitions", parts);
        o->setAttr("cpu.column_rows",
                   b.getI64IntegerAttr(kir::columnFold(*o, *f)->rows));
      } else if (auto tile = d.getAs<DenseI64ArrayAttr>("fold_panel")) {
        o->setAttr("cpu.fold_panel", tile);
      } else if (auto axis = d.getAs<IntegerAttr>("inner")) {
        o->setAttr("cpu.innermost_owner", axis);
        useBrgemm = d.contains("engine");
        usePV = d.contains("value_width");
        if (d.contains("online"))
          o->setAttr("cpu.online_normalization", b.getUnitAttr());
        if (d.contains("prefix"))
          o->setAttr("cpu.prefix_contraction", b.getUnitAttr());
        if (useBrgemm)
          o->setAttr("cpu.score_tile", d.get("score_tile"));
        ownerBatch = d.getAs<IntegerAttr>("batch").getInt();
        if (auto win = d.get("window")) {
          o->setAttr("cpu.batch_score_window", win);
          auto rep = *cpu::repeatedScore(*o);
          rep.record->setAttr("cpu.record_score", b.getUnitAttr());
          rep.replay->setAttr("cpu.replay_score", b.getUnitAttr());
        }
        auto shared =
            *cpu::sharedInterval(o, *f, *p.services.get<cpu::RowMachine>());
        o->walk([&](Operation *op) {
          if (op->getNumResults() == 1 &&
              cpu::invariantOwnerValue(op->getResult(0), *o, shared))
            op->setAttr("cpu.owner_common", b.getUnitAttr());
        });
      } else {
        auto s = cpu::reusableScores(o, p);
        o->setAttr("cpu.score_cache", d.get("scores"));
        s->record->setAttr("cpu.record_score", b.getUnitAttr());
        s->replay->setAttr("cpu.replay_score", b.getUnitAttr());
      }
      a = d.get("grain");
    }

    o->setAttr("cpu.owner_batch", b.getI64IntegerAttr(ownerBatch));
    o->setAttr("cpu.grain", a);
    o->setAttr("cpu.owners", b.getI64IntegerAttr(count));
    if (useBrgemm) {
      auto panel = cpu::selectOrderedDot(
          *o, p, o->getAttrOfType<IntegerAttr>("cpu.innermost_owner").getInt(),
          ownerBatch);
      if (!panel)
        return llvm::createStringError("unsupported ordered contraction panel");
      if (usePV) {
        auto v = cpu::orderedValuePanel(*o, *f, *panel);
        if (!v)
          return llvm::createStringError("invalid weighted value contraction");
        if (auto err = cpu::bindReducedWeightExp(*o, *v, p))
          return err;
        v->add->setAttr(
            "cpu.pv_engine",
            b.getStringAttr("exits/" + p.name + "::onednn-brgemm-bf16"));
        o->setAttr("cpu.value_width", b.getI64IntegerAttr(v->columns));
        if (cpu::allowsWorkerOutputFtz(*o, p))
          o->setAttr("cpu.worker_output_ftz", b.getUnitAttr());
      }
      panel->dot->setAttr(
          "cpu.panel_engine",
          b.getStringAttr("exits/" + p.name + "::onednn-brgemm-bf16"));
    }
    if (auto geometry = cpu::orderedGeometry(*o, p))
      o->setAttr("cpu.vector_panel", geometry);
    return llvm::Error::success();
  };
  u.realizers.push_back({std::move(r), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
