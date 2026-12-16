#include "StripPrefix.h"
#include "IndexedCarries.h"
#include "OwnerPredication.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::block {
namespace {
struct IndexedIncrement {
  Value key, delta;
};

std::optional<IndexedIncrement> indexedIncrement(scf::ForOp loop,
                                                  bool allowFloat = false) {
  if (!indexedCarryExtent(loop))
    return std::nullopt;
  auto carry = loop.getRegionIterArgs().front();
  auto *add = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp();
  auto elem = getElementTypeOrSelf(carry.getType());
  if (!isReorderableSum(add, loop) ||
      (!elem.isInteger(32) && !(allowFloat && elem.isF32())))
    return std::nullopt;
  Value term = add->getOperand(0) == carry ? add->getOperand(1)
               : add->getOperand(1) == carry ? add->getOperand(0) : Value();
  auto select = term ? term.getDefiningOp<arith::SelectOp>() : arith::SelectOp();
  auto cmp = select ? select.getCondition().getDefiningOp<arith::CmpIOp>()
                    : arith::CmpIOp();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::eq)
    return std::nullopt;
  auto key = cmp.getLhs().getDefiningOp<kir::OwnerLaneSplat>();
  auto bins = cmp.getRhs().getDefiningOp<arith::ConstantOp>();
  auto delta = select.getTrueValue().getDefiningOp<kir::OwnerLaneSplat>();
  auto zero = select.getFalseValue().getDefiningOp<kir::OwnerLaneSplat>();
  if (!key || !bins || indexAxisExtent(bins) !=
                           cast<RankedTensorType>(carry.getType()).getDimSize(0) ||
      !delta || !zero || !(elem.isF32()
                               ? matchPattern(zero.getSplatValue(), m_AnyZeroFloat())
                               : matchPattern(zero.getSplatValue(), m_Zero())))
    return std::nullopt;
  return IndexedIncrement{key.getSplatValue(), delta.getSplatValue()};
}

// View lowering normalizes negative indices by adding the dimension. On the
// range established by the KIR precondition that adjustment is the identity.
Value unwrapNegativeIndex(Value index, int64_t extent) {
  auto normalize = index.getDefiningOp<arith::SelectOp>();
  auto cmp = normalize ? normalize.getCondition().getDefiningOp<arith::CmpIOp>()
                       : arith::CmpIOp();
  auto add = normalize ? normalize.getTrueValue().getDefiningOp<arith::AddIOp>()
                       : arith::AddIOp();
  if (cmp && add && cmp.getPredicate() == arith::CmpIPredicate::slt &&
      cmp.getLhs() == normalize.getFalseValue() &&
      matchPattern(cmp.getRhs(), m_Zero()) && add.getLhs() == cmp.getLhs() &&
      getConstantIntValue(add.getRhs()) == extent)
    return cmp.getLhs();
  return index;
}

Value countedKey(IndexedIncrement increment, int64_t bins) {
  auto count = increment.delta.getDefiningOp<arith::SelectOp>();
  auto safe = increment.key.getDefiningOp<arith::SelectOp>();
  if (!count || !safe || safe.getCondition() != count.getCondition() ||
      !matchPattern(safe.getFalseValue(), m_Zero()) ||
      !matchPattern(count.getFalseValue(), m_Zero()) ||
      !matchPattern(count.getTrueValue(), m_One()))
    return {};
  auto range = count.getCondition().getDefiningOp<arith::CmpIOp>();
  // An unguarded scatter covers all points. A predicate containing any
  // author activity mask cannot establish that equivalence.
  if (!range || !range->hasAttrOfType<UnitAttr>("kir.precondition") ||
      range.getPredicate() != arith::CmpIPredicate::ult ||
      range.getLhs() != safe.getTrueValue() ||
      getConstantIntValue(range.getRhs()) != bins)
    return {};
  return range.getLhs();
}

bool samePointValue(Value a, scf::ForOp left, Value b, scf::ForOp right) {
  if (a == b ||
      (a == left.getInductionVar() && b == right.getInductionVar()))
    return true;
  auto *x = a.getDefiningOp(), *y = b.getDefiningOp();
  return x && y && x->getNumResults() == 1 && y->getNumResults() == 1 &&
         x->getName() == y->getName() && a.getType() == b.getType() &&
         x->getAttrs() == y->getAttrs() &&
         x->getPropertiesAsAttribute() == y->getPropertiesAsAttribute() &&
         ((isa<memref::LoadOp>(x) && x->getBlock() == left.getBody() &&
           y->getBlock() == right.getBody()) || (isPure(x) && isPure(y))) &&
         x->getNumRegions() == 0 && y->getNumRegions() == 0 &&
         x->getNumOperands() == y->getNumOperands() &&
         llvm::all_of(llvm::zip(x->getOperands(), y->getOperands()), [&](auto pair) {
           return samePointValue(std::get<0>(pair), left, std::get<1>(pair), right);
         });
}

bool mayWrite(Operation *root, func::FuncOp fn, Value view,
              const CallFacts *facts = nullptr) {
  return root->walk([&](Operation *op) {
    if (isa<scf::ForOp, scf::IfOp>(op) || isMemoryEffectFree(op))
      return WalkResult::advance();
    auto effects = dyn_cast<MemoryEffectOpInterface>(op);
    if (!effects)
      return WalkResult::interrupt();
    SmallVector<MemoryEffects::EffectInstance> accesses;
    effects.getEffects(accesses);
    for (auto &access : accesses) {
      if (isa<MemoryEffects::Read>(access.getEffect()))
        continue;
      if (!access.getValue() ||
          !orderedViewsDisjoint(fn, facts, view, access.getValue()))
        return WalkResult::interrupt();
    }
    return WalkResult::advance();
  }).wasInterrupted();
}

Operation *previousWriter(Operation *before, func::FuncOp fn, Value view,
                          const CallFacts *facts = nullptr) {
  for (auto *op = before->getPrevNode(); op; op = op->getPrevNode())
    if (mayWrite(op, fn, view, facts))
      return op;
  return nullptr;
}

bool fullRange(scf::ForOp loop, int64_t extent) {
  return loop && matchPattern(loop.getLowerBound(), m_Zero()) &&
         matchPattern(loop.getStep(), m_One()) &&
         getConstantIntValue(loop.getUpperBound()) == extent;
}

template <typename Access>
bool accessesSlice(Access op, scf::ForOp loop, kir::OwnerSlice slice) {
  ValueRange indices = op.getIndices();
  return op.getMemRef() == slice.getOwnerView() && !indices.empty() &&
         slice.getMemberAxis() == int64_t(indices.size()) - 1 &&
         indices.back() == loop.getInductionVar() &&
         llvm::equal(indices.drop_back(), slice.getOwnerIndices());
}

SmallVector<memref::StoreOp>
distinctStores(scf::ForOp scatter, func::FuncOp fn,
               const CallFacts *facts = nullptr) {
  auto increment = indexedIncrement(scatter);
  auto size = getConstantIntValue(scatter.getUpperBound());
  if (!increment || !size || *size <= 0 || *size > INT32_MAX ||
      !fullRange(scatter, *size) || !matchPattern(increment->delta, m_One()))
    return {};
  Value init = scatter.getInitArgs().front();
  auto cursor = init.getDefiningOp<kir::OwnerSlice>();
  if (!cursor)
    return {};
  int64_t bins = cast<RankedTensorType>(init.getType()).getDimSize(0);
  auto prefix = dyn_cast_or_null<scf::ForOp>(
      previousWriter(cursor, fn, cursor.getOwnerView(), facts));
  if (!fullRange(prefix, bins) || prefix.getNumRegionIterArgs() != 1 ||
      !matchPattern(prefix.getInitArgs().front(), m_Zero()))
    return {};
  Value old = prefix.getRegionIterArgs().front();
  auto add = prefix.getBody()->getTerminator()->getOperand(0)
                 .getDefiningOp<arith::AddIOp>();
  if (!add || !isReorderableSum(add, prefix) ||
      (add.getLhs() != old && add.getRhs() != old))
    return {};
  auto countLoad = (add.getLhs() == old ? add.getRhs() : add.getLhs())
                       .getDefiningOp<memref::LoadOp>();
  auto stores = prefix.getBody()->getOps<memref::StoreOp>();
  if (!countLoad || countLoad->getBlock() != prefix.getBody() ||
      !llvm::hasSingleElement(stores) || (*stores.begin()).getValue() != old ||
      !accessesSlice(*stores.begin(), prefix, cursor) ||
      !orderedViewsDisjoint(fn, facts, cursor.getOwnerView(),
                            countLoad.getMemRef()))
    return {};
  if (llvm::any_of(prefix.getBody()->without_terminator(), [&](Operation &op) {
        return &op != countLoad && &op != *stores.begin() && !isMemoryEffectFree(&op);
      }))
    return {};
  Operation *countWriter =
      previousWriter(prefix, fn, countLoad.getMemRef(), facts);
  scf::ForOp countLoop;
  Value key;
  if (auto counts = dyn_cast_or_null<kir::OwnerSlice>(countWriter)) {
    if (!counts.getStoredMember() || !accessesSlice(countLoad, prefix, counts))
      return {};
    countLoop = counts.getStoredMember().getDefiningOp<scf::ForOp>();
    if (!fullRange(countLoop, *size) ||
        countLoop->getBlock() != scatter->getBlock() ||
        !indexedCarryExtent(countLoop))
      return {};
    auto seed = countLoop.getInitArgs().front().getDefiningOp<kir::OwnerSlice>();
    auto count = indexedIncrement(countLoop);
    if (!count || !seed || seed.getOwnerView() != counts.getOwnerView() ||
        seed.getMemberAxis() != counts.getMemberAxis() ||
        !llvm::equal(seed.getOwnerIndices(), counts.getOwnerIndices()) ||
        cast<RankedTensorType>(countLoop.getResult(0).getType()).getDimSize(0) !=
            bins)
      return {};
    auto clear = dyn_cast_or_null<scf::ForOp>(
        previousWriter(seed, fn, seed.getOwnerView(), facts));
    if (!fullRange(clear, bins))
      return {};
    auto zeros = clear.getBody()->getOps<memref::StoreOp>();
    if (!llvm::hasSingleElement(zeros) ||
        !accessesSlice(*zeros.begin(), clear, seed) ||
        !matchPattern((*zeros.begin()).getValue(), m_Zero()) ||
        llvm::any_of(clear.getBody()->without_terminator(), [&](Operation &op) {
          return &op != *zeros.begin() && !isMemoryEffectFree(&op);
        }))
      return {};
    // A write to the count slice after its snapshot would invalidate the scan.
    if (previousWriter(counts, fn, counts.getOwnerView(), facts) != clear)
      return {};
    key = countedKey(*count, bins);
  } else if (auto inMemory = dyn_cast_or_null<scf::ForOp>(countWriter)) {
    countLoop = inMemory;
    auto countView = dyn_cast<BlockArgument>(countLoad.getMemRef());
    if (countLoop.getNumResults() != 0 || !fullRange(countLoop, *size) ||
        countLoop->getBlock() != scatter->getBlock() || !countView ||
        countView.getOwner() != &fn.front() ||
        !injectiveSliceLayout(fn, countView, facts) ||
        countLoad.getIndices().empty() ||
        countLoad.getIndices().back() != prefix.getInductionVar() ||
        !llvm::all_of(countLoad.getIndices().drop_back(), [&](Value i) {
          return prefix.isDefinedOutsideOfLoop(i);
        }))
      return {};
    auto clear = dyn_cast_or_null<scf::ForOp>(
        previousWriter(countLoop, fn, countLoad.getMemRef(), facts));
    if (!fullRange(clear, bins))
      return {};
    auto zeros = clear.getBody()->getOps<memref::StoreOp>();
    if (!llvm::hasSingleElement(zeros))
      return {};
    auto zero = *zeros.begin();
    if (zero.getMemRef() != countLoad.getMemRef() ||
        zero.getIndices().size() != countLoad.getIndices().size() ||
        zero.getIndices().back() != clear.getInductionVar() ||
        !llvm::equal(zero.getIndices().drop_back(),
                     countLoad.getIndices().drop_back()) ||
        !matchPattern(zero.getValue(), m_Zero()) ||
        llvm::any_of(clear.getBody()->without_terminator(), [&](Operation &op) {
          return &op != zero && !isMemoryEffectFree(&op);
        }))
      return {};
    scf::IfOp guard;
    for (Operation &op : countLoop.getBody()->without_terminator()) {
      if (auto branch = dyn_cast<scf::IfOp>(op)) {
        if (guard)
          return {};
        guard = branch;
        continue;
      }
      if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        if (!orderedViewsDisjoint(fn, facts, ld.getMemRef(),
                                  countLoad.getMemRef()))
          return {};
        continue;
      }
      if (!isMemoryEffectFree(&op))
        return {};
    }
    if (!guard || !guard.getElseRegion().empty())
      return {};
    auto range = guard.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!range || !range->hasAttrOfType<UnitAttr>("kir.precondition") ||
        range.getPredicate() != arith::CmpIPredicate::ult ||
        getConstantIntValue(range.getRhs()) != bins)
      return {};
    auto matchesCountCell = [&](Value memref, ValueRange indices) {
      return memref == countLoad.getMemRef() &&
             indices.size() == countLoad.getIndices().size() &&
             indices.back() == range.getLhs() &&
             llvm::equal(indices.drop_back(), countLoad.getIndices().drop_back());
    };
    bool validIncrement = false;
    if (auto atomic =
            dyn_cast_or_null<memref::AtomicRMWOp>(guardedOwnerEffect(guard))) {
      validIncrement = atomic.getKind() == arith::AtomicRMWKind::addi &&
                       matchPattern(atomic.getValue(), m_One()) &&
                       matchesCountCell(atomic.getMemref(), atomic.getIndices());
    } else {
      auto loads = guard.thenBlock()->getOps<memref::LoadOp>();
      auto writes = guard.thenBlock()->getOps<memref::StoreOp>();
      if (llvm::hasSingleElement(loads) && llvm::hasSingleElement(writes)) {
        auto ld = *loads.begin();
        auto st = *writes.begin();
        auto inc = st.getValue().getDefiningOp<arith::AddIOp>();
        Value other = inc ? (inc.getLhs() == ld ? inc.getRhs()
                             : inc.getRhs() == ld ? inc.getLhs()
                                                  : Value())
                          : Value();
        validIncrement =
            inc && isReorderableSum(inc, countLoop) && other &&
            matchPattern(other, m_One()) &&
            matchesCountCell(ld.getMemRef(), ld.getIndices()) &&
            matchesCountCell(st.getMemRef(), st.getIndices()) &&
            llvm::all_of(guard.thenBlock()->without_terminator(),
                         [&](Operation &op) {
                           return &op == ld || &op == st ||
                                  isMemoryEffectFree(&op);
                         });
      }
    }
    if (!validIncrement)
      return {};
    key = range.getLhs();
  } else {
    return {};
  }
  if (!key || !samePointValue(key, countLoop,
                              unwrapNegativeIndex(increment->key, bins), scatter))
    return {};
  for (auto load : countLoop.getBody()->getOps<memref::LoadOp>())
    for (auto *op = countLoop->getNextNode(); op != scatter; op = op->getNextNode())
      if (!op || mayWrite(op, fn, load.getMemRef(), facts))
        return {};

  SmallVector<memref::StoreOp> result;
  for (auto store : scatter.getBody()->getOps<memref::StoreOp>()) {
    auto view = dyn_cast<BlockArgument>(store.getMemRef());
    if (!view || view.getOwner() != &fn.front() || store.getIndices().empty() ||
        !injectiveSliceLayout(fn, view, facts) ||
        !llvm::all_of(store.getIndices().drop_back(),
                      [&](Value v) { return scatter.isDefinedOutsideOfLoop(v); }))
      continue;
    auto extent =
        orderedArgDim(fn, facts, view, store.getIndices().size() - 1);
    if (!extent || *extent < *size)
      continue;
    auto idx = unwrapNegativeIndex(store.getIndices().back(), *extent)
                   .getDefiningOp<arith::IndexCastOp>();
    auto ticket = idx ? idx.getIn().getDefiningOp<tensor::ExtractOp>()
                      : tensor::ExtractOp();
    if (ticket && ticket.getTensor() == scatter.getRegionIterArgs().front() &&
        llvm::equal(ticket.getIndices(), ValueRange{increment->key}))
      result.push_back(store);
  }
  return result;
}
SmallVector<memref::StoreOp>
distinctPartitionStores(scf::ForOp scatter, func::FuncOp fn,
                        const CallFacts *facts) {
  auto size = getConstantIntValue(scatter.getUpperBound());
  if (!size || *size <= 0 || *size > INT32_MAX || !fullRange(scatter, *size) ||
      scatter.getNumRegionIterArgs() != 1 ||
      !scatter.getRegionIterArgs().front().getType().isInteger(32) ||
      !matchPattern(scatter.getInitArgs().front(), m_Zero()))
    return {};
  Value carry = scatter.getRegionIterArgs().front();
  auto add = scatter.getBody()
                 ->getTerminator()
                 ->getOperand(0)
                 .getDefiningOp<arith::AddIOp>();
  if (!add || !isReorderableSum(add, scatter) ||
      (add.getLhs() != carry && add.getRhs() != carry))
    return {};
  Value delta = add.getLhs() == carry ? add.getRhs() : add.getLhs();
  Value indicator;
  if (auto ext = delta.getDefiningOp<arith::ExtUIOp>();
      ext && ext.getIn().getType().isInteger(1)) {
    indicator = ext.getIn();
  } else if (auto sel = delta.getDefiningOp<arith::SelectOp>();
             sel && matchPattern(sel.getTrueValue(), m_One()) &&
             matchPattern(sel.getFalseValue(), m_Zero())) {
    indicator = sel.getCondition();
  } else {
    return {};
  }

  auto isIndexCastOf = [](Value v, Value src) {
    auto cast = v.getDefiningOp<arith::IndexCastOp>();
    return cast && cast.getIn() == src;
  };
  auto isPresentPredicate = [&](Value cond) {
    if (cond == indicator)
      return true;
    auto cmp = cond.getDefiningOp<arith::CmpIOp>();
    if (!cmp)
      return false;
    if (cmp.getLhs() == delta && matchPattern(cmp.getRhs(), m_Zero()))
      return cmp.getPredicate() == arith::CmpIPredicate::ne ||
             cmp.getPredicate() == arith::CmpIPredicate::sgt ||
             cmp.getPredicate() == arith::CmpIPredicate::ugt;
    if (cmp.getLhs() == delta && matchPattern(cmp.getRhs(), m_One()))
      return cmp.getPredicate() == arith::CmpIPredicate::eq;
    return false;
  };

  scf::ForOp totalLoop;
  for (auto *prev = scatter->getPrevNode(); prev; prev = prev->getPrevNode()) {
    auto candidate = dyn_cast<scf::ForOp>(prev);
    if (!fullRange(candidate, *size) || candidate.getNumRegionIterArgs() != 1 ||
        !candidate.getRegionIterArgs().front().getType().isInteger(32) ||
        !matchPattern(candidate.getInitArgs().front(), m_Zero()))
      continue;
    Value totCarry = candidate.getRegionIterArgs().front();
    auto totAdd = candidate.getBody()
                      ->getTerminator()
                      ->getOperand(0)
                      .getDefiningOp<arith::AddIOp>();
    if (!totAdd || !isReorderableSum(totAdd, candidate) ||
        (totAdd.getLhs() != totCarry && totAdd.getRhs() != totCarry))
      continue;
    Value totDelta =
        totAdd.getLhs() == totCarry ? totAdd.getRhs() : totAdd.getLhs();
    if (!samePointValue(totDelta, candidate, delta, scatter) ||
        llvm::any_of(candidate.getBody()->without_terminator(),
                     [](Operation &op) {
                       return !isa<memref::LoadOp>(op) &&
                              !isMemoryEffectFree(&op);
                     }))
      continue;
    bool clobbered = false;
    for (auto load : candidate.getBody()->getOps<memref::LoadOp>())
      for (auto *op = candidate->getNextNode(); op != scatter;
           op = op->getNextNode())
        if (!op || mayWrite(op, fn, load.getMemRef(), facts))
          clobbered = true;
    if (!clobbered) {
      totalLoop = candidate;
      break;
    }
  }
  if (!totalLoop)
    return {};

  SmallVector<memref::StoreOp> result;
  for (auto store : scatter.getBody()->getOps<memref::StoreOp>()) {
    auto view = dyn_cast<BlockArgument>(store.getMemRef());
    if (!view || view.getOwner() != &fn.front() || store.getIndices().empty() ||
        !injectiveSliceLayout(fn, view, facts) ||
        !llvm::all_of(store.getIndices().drop_back(),
                      [&](Value v) { return scatter.isDefinedOutsideOfLoop(v); }))
      continue;
    auto extent =
        orderedArgDim(fn, facts, view, store.getIndices().size() - 1);
    if (!extent || *extent < *size)
      continue;
    auto sel = unwrapNegativeIndex(store.getIndices().back(), *extent)
                   .getDefiningOp<arith::SelectOp>();
    if (!sel || !isPresentPredicate(sel.getCondition()))
      continue;
    bool validOk = isIndexCastOf(sel.getTrueValue(), carry);
    if (!validOk)
      if (auto sub = sel.getTrueValue().getDefiningOp<arith::SubIOp>())
        validOk = matchPattern(sub.getRhs(), m_One()) &&
                  isIndexCastOf(sub.getLhs(), add.getResult());
    if (!validOk)
      continue;
    auto tail = sel.getFalseValue().getDefiningOp<arith::AddIOp>();
    if (!tail)
      continue;
    auto matchesTail = [&](Value totalPart, Value missingPart) {
      if (!isIndexCastOf(totalPart, totalLoop.getResult(0)))
        return false;
      auto sub = missingPart.getDefiningOp<arith::SubIOp>();
      return sub && sub.getLhs() == scatter.getInductionVar() &&
             (isIndexCastOf(sub.getRhs(), add.getResult()) ||
              isIndexCastOf(sub.getRhs(), carry));
    };
    if (matchesTail(tail.getLhs(), tail.getRhs()) ||
        matchesTail(tail.getRhs(), tail.getLhs()))
      result.push_back(store);
  }
  return result;
}
} // namespace

void proveDistinctMemberStores(func::FuncOp fn, Operation &space,
                               const CallFacts *facts) {
  space.walk([&](scf::ForOp loop) {
    for (auto store : loop.getBody()->getOps<memref::StoreOp>())
      store->removeAttr(distinctMemberStore);
    auto extracts = loop.getBody()->getOps<tensor::ExtractOp>();
    for (auto extract : extracts)
      extract->removeAttr(inBoundsPrefixKey);
    auto stores = distinctStores(loop, fn, facts);
    if (stores.empty())
      stores = distinctPartitionStores(loop, fn, facts);
    if (stores.empty())
      return;
    for (auto store : stores)
      store->setAttr(distinctMemberStore, UnitAttr::get(fn.getContext()));
    if (auto increment = indexedIncrement(loop)) {
      Value carry = loop.getRegionIterArgs().front();
      Value next = loop.getBody()->getTerminator()->getOperand(0);
      // The matching histogram counted the same key under its KIR range
      // precondition. That proof applies to both versions of the cursor.
      for (auto extract : extracts)
        if ((extract.getTensor() == carry || extract.getTensor() == next) &&
            extract.getIndices() == ValueRange{increment->key})
          extract->setAttr(inBoundsPrefixKey, UnitAttr::get(fn.getContext()));
    }
  });
}

bool hasPairwisePrefix(scf::ForOp loop) {
  return indexedIncrement(loop, /*allowFloat=*/true).has_value();
}

bool hasSortablePrefix(scf::ForOp loop) {
  auto stores = loop.getBody()->getOps<memref::StoreOp>();
  if (stores.empty() || !llvm::all_of(stores, [](memref::StoreOp store) {
        return store->hasAttrOfType<UnitAttr>(distinctMemberStore);
      }))
    return false;
  auto increment = indexedIncrement(loop);
  auto prefix = matchPrefixCarry(loop);
  if (!increment || !prefix || !prefix->observesOld || prefix->observesNext ||
      !matchPattern(increment->delta, m_One()))
    return false;
  return llvm::all_of(loop.getRegionIterArgs().front().getUsers(), [&](Operation *op) {
    if (op == prefix->combine)
      return true;
    auto extract = cast<tensor::ExtractOp>(op);
    return llvm::equal(extract.getIndices(), ValueRange{increment->key});
  });
}

bool isMemoryPrefix(scf::ForOp loop) {
  auto kind = loop->getAttrOfType<StringAttr>("block.indexed_prefix");
  return kind &&
         (kind.getValue() == "memory" || kind.getValue() == "sorted_memory") &&
         memberStrip(loop);
}

bool canKeepPrefixInMemory(scf::ForOp loop, Operation &space) {
  if (loop->getParentOp() != &space || !hasSortablePrefix(loop))
    return false;
  Value initial = loop.getInitArgs().front(), final = loop.getResult(0);
  if (!initial.hasOneUse() || !final.hasOneUse())
    return false;
  auto read = initial.getDefiningOp<kir::OwnerSlice>();
  auto write = dyn_cast<kir::OwnerSlice>(*final.getUsers().begin());
  if (!read || !write || write.getStoredMember() != final ||
      read.getOwnerView() != write.getOwnerView() ||
      read.getMemberAxis() != write.getMemberAxis() ||
      !llvm::equal(read.getOwnerIndices(), write.getOwnerIndices()) ||
      read->getBlock() != loop->getBlock() || write->getBlock() != loop->getBlock())
    return false;
  // The virtual slice and its publication delimit exactly this carry. No
  // intervening memory effect can observe the change in publication time.
  auto onlyPureBetween = [](Operation *from, Operation *to) {
    for (auto *op = from->getNextNode(); op != to; op = op->getNextNode())
      if (!op || !isMemoryEffectFree(op))
        return false;
    return true;
  };
  // Every owner coordinate is encoded in the slice, whose layout was proved
  // injective when the virtual carry was formed.
  return onlyPureBetween(read, loop) && onlyPureBetween(loop, write) &&
         llvm::all_of(space.getRegion(0).front().getArguments(), [&](Value owner) {
           return llvm::is_contained(read.getOwnerIndices(), owner);
         });
}

bool hasUnitIndexedCounts(scf::ForOp loop) {
  auto increment = indexedIncrement(loop);
  if (!increment)
    return false;
  if (matchPattern(increment->delta, m_One()))
    return true;
  auto mask = increment->delta.getDefiningOp<arith::SelectOp>();
  return mask && matchPattern(mask.getTrueValue(), m_One()) &&
         matchPattern(mask.getFalseValue(), m_Zero());
}

bool preferMemberCountStrip(scf::ForOp loop, const OwnerMachine &machine) {
  if (!hasUnitIndexedCounts(loop))
    return false;
  if (machine.nativeTileHistogram)
    return true;
  auto extent = getConstantIntValue(loop.getUpperBound());
  auto bins = cast<RankedTensorType>(loop.getResult(0).getType()).getDimSize(0);
  // Dense counting creates a bin-by-point rectangle. For larger partitions,
  // retain the option to prefetch points without expanding that rectangle.
  return extent && bins > 0 && *extent <= machine.residentRegisters / bins;
}
} // namespace intentdsl::block
