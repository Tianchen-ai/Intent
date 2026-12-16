#include "OwnerTiles.h"
#include "OwnerPredication.h"
#include "IndexedCarries.h"
#include "StripPrefix.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/execution/block/ir/AtomicFolds.h"
#include "intentdsl/levels/execution/block/decisions/RowCapacity.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block {
using namespace mlir;
// A constant translation preserves member identity. Keep its offset for the
// per-view dependence test and for address emission on the member axis.
static std::optional<int64_t> memberOffset(Value v, scf::ForOp loop) {
  if (v == loop.getInductionVar())
    return 0;
  auto a = v.getDefiningOp<arith::AddIOp>();
  if (!a)
    return {};
  auto iv = loop.getInductionVar();
  auto offset = a.getLhs() == iv   ? getConstantIntValue(a.getRhs())
                : a.getRhs() == iv ? getConstantIntValue(a.getLhs())
                                   : std::nullopt;
  auto size = getConstantIntValue(loop.getUpperBound());
  if (!offset || !size || *offset < 0 || *size < 0 ||
      *offset > INT64_MAX - *size)
    return {};
  return offset;
}

static std::optional<std::pair<unsigned, int64_t>>
findMemberAxis(ValueRange indices, scf::ForOp loop) {
  std::optional<std::pair<unsigned, int64_t>> found;
  for (auto [ax, idx] : llvm::enumerate(indices)) {
    if (auto off = memberOffset(idx, loop)) {
      if (found)
        return std::nullopt;
      found = {static_cast<unsigned>(ax), *off};
    } else if (!loop.isDefinedOutsideOfLoop(idx)) {
      return std::nullopt;
    }
  }
  return found;
}

static bool hasUniformPhiloxKey(iblock::PhiloxUniform op, func::FuncOp fn) {
  Value key = op.getKey();
  auto arg = dyn_cast<BlockArgument>(key);
  return (arg && arg.getOwner() == &fn.front()) ||
         key.getDefiningOp<arith::ConstantOp>();
}

static bool independentMap(func::FuncOp fn, Operation &space, int64_t rows,
                           scf::ForOp loop, const CallFacts *facts) {
  if (loop.getNumResults() != 0 ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()))
    return false;
  if (!loop.isDefinedOutsideOfLoop(loop.getUpperBound()))
    return false;
  if (rows > 1) {
    // Multi-owner tiles require the loop bound to be invariant across owners.
    if (auto barg = dyn_cast<BlockArgument>(loop.getUpperBound());
        barg && barg.getOwner() == &space.getRegion(0).front())
      return false;
    if (!isa<arith::ConstantOp, arith::ConstantIndexOp, memref::DimOp>(
            loop.getUpperBound().getDefiningOp()))
      return false;
  }
  Value iv = loop.getInductionVar();
  bool atomicMap = loop->walk([](memref::AtomicRMWOp) {
    return WalkResult::interrupt();
  }).wasInterrupted();
  SmallVector<memref::LoadOp, 4> loads;
  SmallVector<memref::StoreOp, 4> stores;
  SmallVector<memref::AtomicRMWOp, 4> atomics;
  std::function<bool(Block &, bool)> checkBlock = [&](Block &blk,
                                                      bool top) -> bool {
    for (Operation &site : blk.without_terminator()) {
      auto br = dyn_cast<scf::IfOp>(site);
      Operation *guarded = guardedOwnerEffect(br);
      if (br && !guarded) {
        if (br.getNumResults() == 0 || br.getElseRegion().empty() ||
            !checkBlock(*br.thenBlock(), false) ||
            !checkBlock(*br.elseBlock(), false))
          return false;
        continue;
      }
      Operation &inst = guarded ? *guarded : site;
      if (inst.getNumRegions() != 0)
        return false;
      if (auto philox = dyn_cast<iblock::PhiloxUniform>(inst)) {
        if (!hasUniformPhiloxKey(philox, fn))
          return false;
        continue;
      }
      if (auto ld = dyn_cast<memref::LoadOp>(inst)) {
        if (!top && !guarded)
          return false;
        auto arg = dyn_cast<BlockArgument>(ld.getMemRef());
        if (!arg || arg.getOwner() != &fn.front())
          return false;
        if (atomicMap) {
          loads.push_back(ld);
          continue;
        }
        int ivCount = 0;
        for (Value idx : ld.getIndices()) {
          if (memberOffset(idx, loop))
            ++ivCount;
          else if (!loop.isDefinedOutsideOfLoop(idx))
            return false;
        }
        if (ivCount > 1)
          return false;
        loads.push_back(ld);
        continue;
      }
      if (auto st = dyn_cast<memref::StoreOp>(inst)) {
        if (!top)
          return false;
        auto arg = dyn_cast<BlockArgument>(st.getMemRef());
        if (!arg || arg.getOwner() != &fn.front() || st.getIndices().empty())
          return false;
        auto member = findMemberAxis(st.getIndices(), loop);
        if (!member || (member->first + 1 != st.getIndices().size() &&
                        !injectiveSliceLayout(fn, arg, facts)))
          return false;
        stores.push_back(st);
        continue;
      }
      if (auto atomic = dyn_cast<memref::AtomicRMWOp>(inst)) {
        auto view = dyn_cast<BlockArgument>(atomic.getMemref());
        if (!view || view.getOwner() != &fn.front() || !atomic->use_empty() ||
            (atomic.getKind() != arith::AtomicRMWKind::addi &&
             atomic.getKind() != arith::AtomicRMWKind::addf))
          return false;
        atomics.push_back(atomic);
        continue;
      }
      if (!isa<arith::ConstantOp>(inst) &&
          (!inst.hasTrait<OpTrait::Elementwise>() ||
           !isMemoryEffectFree(&inst) || inst.getNumResults() != 1 ||
           !inst.getResult(0).getType().isIntOrIndexOrFloat() ||
           (!top && !isSpeculatable(&inst))))
        return false;
    }
    return true;
  };
  if (!checkBlock(*loop.getBody(), true))
    return false;
  if (!atomics.empty()) {
    return stores.empty() && llvm::all_of(atomics, [&](memref::AtomicRMWOp op) {
      return llvm::all_of(loads, [&](memref::LoadOp load) {
        return orderedViewsDisjoint(fn, facts, op.getMemref(), load.getMemRef());
      });
    });
  }
  if (stores.empty())
    return false;
  auto aliasGroup = [&](Value memrefVal) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(memrefVal);
    if (!arg || arg.getOwner() != &fn.front())
      return std::nullopt;
    auto attr = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(),
                                                 "block.alias_group");
    if (attr)
      return attr.getInt();
    // During cost estimation the selected layout has not been attached yet.
    if (facts && !fn->hasAttr("kir.iteration") &&
        arg.getArgNumber() < facts->arguments.size())
      if (auto *desc = facts->arguments[arg.getArgNumber()].getAsObject())
        return desc->getInteger("alias_group");
    return std::nullopt;
  };
  for (size_t i = 0; i < stores.size(); ++i) {
    auto sg = aliasGroup(stores[i].getMemRef());
    if (!sg)
      return false;
    // Parent snapshots are live across this publication. Keep the owner's
    // lane layout when another member of the block could issue the store
    // before the original lane has taken its snapshot.
    if (rows > 1 && space
                        .walk([&](memref::LoadOp load) {
                          if (loop->isAncestor(load))
                            return WalkResult::advance();
                          auto group = aliasGroup(load.getMemRef());
                          if (group && *group != *sg)
                            return WalkResult::advance();
                          for (auto *scope = loop.getOperation();
                               scope && scope != &space;
                               scope = scope->getParentOp())
                            if (scope->getBlock() == load->getBlock() &&
                                load->isBeforeInBlock(scope))
                              return WalkResult::interrupt();
                          return WalkResult::advance();
                        })
                        .wasInterrupted())
      return false;
    for (size_t j = i + 1; j < stores.size(); ++j) {
      auto og = aliasGroup(stores[j].getMemRef());
      if (!og)
        return false;
      if (*sg == *og && stores[i].getIndices() != stores[j].getIndices()) {
        if (stores[i].getMemRef() != stores[j].getMemRef())
          return false;
        auto firstMember = *findMemberAxis(stores[i].getIndices(), loop);
        auto secondMember = *findMemberAxis(stores[j].getIndices(), loop);
        if (firstMember.first != secondMember.first)
          return false;
        unsigned ax = firstMember.first;
        bool sameFixed = true, distinctConst = false;
        for (unsigned k = 0; k < stores[i].getIndices().size(); ++k) {
          if (k == ax)
            continue;
          Value a = stores[i].getIndices()[k], b = stores[j].getIndices()[k];
          if (a != b) {
            sameFixed = false;
            auto x = getConstantIntValue(a), y = getConstantIntValue(b);
            if (x && y && *x != *y)
              distinctConst = true;
          }
        }
        if (!sameFixed) {
          // Separate fixed coordinates of an injective view cannot overlap,
          // regardless of which member of each slice is being stored.
          auto view = cast<BlockArgument>(stores[i].getMemRef());
          if (!distinctConst || !injectiveSliceLayout(fn, view, facts))
            return false;
          continue;
        }
        auto n = getConstantIntValue(loop.getUpperBound());
        int64_t a = firstMember.second, d = secondMember.second;
        if (!n || std::max(a, d) - std::min(a, d) < *n)
          return false;
      } else if (*sg == *og && stores[i].getMemRef() != stores[j].getMemRef())
        return false;
    }
    for (auto ld : loads) {
      auto lg = aliasGroup(ld.getMemRef());
      if (!lg)
        return false;
      if (*sg == *lg) {
        if (stores[i].getMemRef() != ld.getMemRef())
          return false;
        auto write = stores[i].getIndices(), read = ld.getIndices();
        if (write != read) {
          // A map may read several disjoint slices before publishing each
          // one in place. Normalize iv+0, but keep the read-before-write
          // check for the same physical lane.
          auto writeMember = *findMemberAxis(write, loop);
          auto readMember = findMemberAxis(read, loop);
          if (!readMember || writeMember.first != readMember->first)
            return false;
          for (unsigned k = 0; k < write.size(); ++k)
            if (k != writeMember.first && write[k] != read[k])
              return false;
          auto size = getConstantIntValue(loop.getUpperBound());
          if (!size ||
              !injectiveSliceLayout(fn, cast<BlockArgument>(ld.getMemRef()), facts))
            return false;
          if (std::abs(readMember->second - writeMember.second) >= *size)
            continue;
          if (readMember->second != writeMember.second)
            return false;
        }
        Operation *readSite = loop.getBody()->findAncestorOpInBlock(*ld);
        Operation *writeSite =
            loop.getBody()->findAncestorOpInBlock(*stores[i]);
        if (!readSite || !writeSite || !readSite->isBeforeInBlock(writeSite))
          return false;
      }
    }
  }
  return true;
}

std::optional<ExtremeCarry> stableExtreme(scf::ForOp loop) {
  auto iter = loop.getRegionIterArgs();
  auto yielded = loop.getBody()->getTerminator()->getOperands();
  std::optional<unsigned> valuePos, indexPos;
  for (auto [i, next] : llvm::enumerate(yielded)) {
    if (next == iter[i])
      continue;
    if (iter[i].getType().isIndex() && !indexPos)
      indexPos = i;
    else if (isa<FloatType>(iter[i].getType()) && !valuePos)
      valuePos = i;
    else
      return std::nullopt;
  }
  if (!valuePos || !indexPos)
    return std::nullopt;
  Value lhs = iter[*valuePos], oldIndex = iter[*indexPos],
        iv = loop.getInductionVar();
  auto val = yielded[*valuePos].getDefiningOp<arith::SelectOp>();
  auto idx = yielded[*indexPos].getDefiningOp<arith::SelectOp>();
  if (!val || !idx || val.getCondition() != idx.getCondition() ||
      val.getTrueValue() != lhs || idx.getTrueValue() != oldIndex ||
      idx.getFalseValue() != iv)
    return std::nullopt;
  Value rhs = val.getFalseValue();
  SmallVector<Value> pending{rhs};
  DenseSet<Value> seen;
  while (!pending.empty()) {
    Value v = pending.pop_back_val();
    if (!seen.insert(v).second || loop.isDefinedOutsideOfLoop(v) || v == iv)
      continue;
    auto *op = v.getDefiningOp();
    if (!op || op->getBlock() != loop.getBody() || op->getNumRegions())
      return std::nullopt;
    llvm::append_range(pending, op->getOperands());
  }
  auto cmp = [](Value v, arith::CmpFPredicate pred, Value a, Value b) {
    auto c = v.getDefiningOp<arith::CmpFOp>();
    return c && c.getPredicate() == pred && c.getLhs() == a && c.getRhs() == b;
  };
  auto nan = [&](Value v, Value x) {
    return cmp(v, arith::CmpFPredicate::UNO, x, x) ||
           cmp(v, arith::CmpFPredicate::UNE, x, x);
  };
  auto test = val.getCondition().getDefiningOp<arith::SelectOp>();
  if (!test || !nan(test.getCondition(), lhs))
    return std::nullopt;
  auto nanTie = test.getTrueValue().getDefiningOp<arith::SelectOp>();
  auto order = test.getFalseValue().getDefiningOp<arith::OrIOp>();
  if (!nanTie || !order || !nan(nanTie.getCondition(), rhs) ||
      !matchPattern(nanTie.getFalseValue(), m_One()))
    return std::nullopt;
  auto tie = order.getRhs().getDefiningOp<arith::AndIOp>();
  auto earlier = nanTie.getTrueValue().getDefiningOp<arith::CmpIOp>();
  if (!tie || !earlier || tie.getRhs() != earlier.getResult() ||
      earlier.getPredicate() != arith::CmpIPredicate::sle ||
      earlier.getLhs() != oldIndex || earlier.getRhs() != iv ||
      !cmp(tie.getLhs(), arith::CmpFPredicate::OEQ, lhs, rhs))
    return std::nullopt;
  bool max = cmp(order.getLhs(), arith::CmpFPredicate::OGT, lhs, rhs);
  if (!max && !cmp(order.getLhs(), arith::CmpFPredicate::OLT, lhs, rhs))
    return std::nullopt;

  return ExtremeCarry{*valuePos, *indexPos, max};
}

// Shared coordinates occupy one fragment per block. A member-varying
// value that also depends on the owner occupies one fragment per owner lane.
int64_t memberStripWidth(scf::ForOp loop, Operation &space, int64_t extent,
                         int64_t ownerTile, const compilerinfra::TargetProfile &p) {
  auto physical = space.getAttrOfType<IntegerAttr>("block.matrix_rows");
  int64_t rows = physical ? physical.getInt() : ownerTile;
  // Bound the issued rectangle before exit legalization expands its address
  // and mask values.
  int64_t rectangularWidth = std::min(
      llvm::PowerOf2Ceil(extent),
      llvm::bit_floor<uint64_t>(std::max<int64_t>(1, 2048 / rows)));
  auto *machine = p.services.get<OwnerMachine>();
  if (!machine || machine->residentRegisters <= 0)
    return rectangularWidth;
  enum { Owner = 1, Member = 2 };
  DenseMap<Value, unsigned> axes;
  auto dims = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!dims)
    return rectangularWidth;
  auto *facts = p.services.get<CallFacts>();
  // Follow the owner launch order. Its step is the logical tile size;
  // the physical width only determines the size of an owner fragment.
  auto first = space.getAttrOfType<IntegerAttr>("block.pair_axis");
  if (!first)
    first = space.getAttrOfType<IntegerAttr>("block.group_axis");
  int64_t pitch = 1;
  auto schedule = [&](unsigned i) {
    auto *shape = facts ? facts->shapeOf(space.getOperand(i)) : nullptr;
    int64_t size = shape && dims[i] >= 0 && uint64_t(dims[i]) < shape->size()
                       ? (*shape)[dims[i]].getAsInteger().value_or(0)
                       : 0;
    bool uniform = pitch > 0 && pitch % ownerTile == 0;
    axes[space.getRegion(0).front().getArgument(i)] = uniform ? 0u : Owner;
    pitch = size > 0 && pitch <= INT64_MAX / size ? pitch * size : 0;
  };
  if (first)
    schedule(first.getInt());
  for (int i = dims.size() - 1; i >= 0; --i)
    if (!first || first.getInt() != i)
      schedule(i);
  axes[loop.getInductionVar()] = Member;
  std::function<unsigned(Value)> variation = [&](Value v) -> unsigned {
    if (auto it = axes.find(v); it != axes.end())
      return it->second;
    unsigned mask = 0;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      auto parent = dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
      if (parent && v == parent.getInductionVar())
        mask = variation(parent.getLowerBound()) |
               variation(parent.getUpperBound()) | variation(parent.getStep());
      else if (!isa<func::FuncOp>(arg.getOwner()->getParentOp()))
        mask = Owner;
    } else {
      auto *op = v.getDefiningOp();
      if (op->getNumRegions())
        mask = Owner;
      for (Value operand : op->getOperands())
        mask |= variation(operand);
    }
    return axes[v] = mask;
  };
  // Count peak simultaneously live member-varying SSA words. Owner-only
  // captures do not scale with strip width. Index registers are 64-bit.
  DenseSet<Value> live;
  int64_t peak = 0, words = 0;
  bool mixed = false;
  auto cost = [&](Value v) -> int64_t {
    if (!v.getType().isIntOrIndexOrFloat())
      return 0;
    unsigned mask = variation(v);
    if (!(mask & Member))
      return 0;
    mixed |= mask & Owner;
    int64_t bits =
        v.getType().isIndex() ? 64 : v.getType().getIntOrFloatBitWidth();
    return llvm::divideCeil(bits, 32) * ((mask & Owner) ? rows : 1);
  };
  auto addLive = [&](Value value) {
    if (live.insert(value).second)
      words += cost(value);
  };
  auto yield = loop.getBody()->getTerminator()->getOperands();
  // Account for the inputs to the horizontal reductions. The SCF carries
  // and the scalar combiners no longer run on every member after conversion.
  if (auto extrema = stableExtreme(loop)) {
    auto select = yield[extrema->value].getDefiningOp<arith::SelectOp>();
    addLive(select.getFalseValue());
  } else {
    for (auto [i, value] : llvm::enumerate(yield)) {
      SmallVector<Operation *> combiners;
      Value term = matchReduction(loop.getRegionIterArgs(), i, combiners);
      // The cost model can see KIR before its combiners become arithmetic.
      addLive(term ? term : value);
    }
  }
  peak = words;
  for (Operation &op : llvm::reverse(loop.getBody()->without_terminator())) {
    if (llvm::none_of(op.getResults(), [&](Value v) { return live.contains(v); }))
      continue;
    for (Value v : op.getResults())
      if (live.erase(v)) words -= cost(v);
    for (Value v : op.getOperands())
      addLive(v);
    peak = std::max(peak, words);
  }
  // The emitted strip also needs a member index even when the term itself
  // is invariant. Charge its index width as the minimum fragment demand.
  int64_t wordsPerMember = std::max<int64_t>(2, peak);
  int64_t budgetWidth = llvm::bit_floor<uint64_t>(
      std::max<int64_t>(1, machine->residentRegisters / wordsPerMember));
  // Keep the established limit on the issued rectangle. Exit legalization
  // expands gathers, predicates and addresses beyond these live SSA values.
  int64_t issueWidth = mixed ? rectangularWidth : llvm::PowerOf2Ceil(extent);
  return std::min(budgetWidth, issueWidth);
}

std::optional<int64_t> projectedRowFoldExtent(Operation &space) {
  if (auto extent = space.getAttrOfType<IntegerAttr>("block.row_projection"))
    return extent.getInt();
  std::optional<int64_t> extent;
  for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>()) {
    if (!loop->hasAttr("block.moments"))
      continue;
    auto end = getConstantIntValue(loop.getUpperBound());
    if (!end || *end < 16 || *end > INT32_MAX || (extent && *extent != *end))
      return std::nullopt;
    extent = end;
  }
  return extent;
}

std::optional<int64_t>
projectedRowStripWidth(Operation &space, int64_t ownerTile,
                       const compilerinfra::TargetProfile &p) {
  auto extent = projectedRowFoldExtent(space);
  auto *caps = p.services.get<RowCapacity>();
  if (!extent || *extent < 2 || !caps || caps->rows.empty())
    return std::nullopt;
  DenseSet<Value> inputs;
  uint64_t bytesPerMember = 0;
  uint64_t folds = 0;
  for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>()) {
    if (getConstantIntValue(loop.getUpperBound()) != *extent ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()))
      continue;
    if (loop->hasAttr("block.moments"))
      ++folds;
    else if (loop->hasAttr("kir.reassociate"))
      folds += llvm::count_if(loop.getResultTypes(), [](Type type) {
        return isa<FloatType>(type);
      });
    for (auto load : loop.getBody()->getOps<memref::LoadOp>())
      if (inputs.insert(load.getMemref()).second)
        bytesPerMember += llvm::divideCeil(
            load.getType().getIntOrFloatBitWidth(), 8u);
  }
  if (!folds)
    return std::nullopt;
  uint64_t limit = llvm::PowerOf2Ceil(*extent);
  unsigned width = 0;
  for (const auto &row : caps->rows) {
    if ((ownerTile && row.rows != ownerTile) || row.width > limit)
      continue;
    uint64_t lanes = uint64_t(row.width) * row.rows;
    if (caps->stagedInputBudget &&
        bytesPerMember > caps->stagedInputBudget / lanes)
      continue;
    if (caps->maxExpandedReductionLanes &&
        folds > caps->maxExpandedReductionLanes / lanes)
      continue;
    width = std::max(width, row.width);
  }
  return width;
}

static bool independentPrefixStores(func::FuncOp fn, scf::ForOp loop,
                                    const CallFacts *facts) {
  SmallVector<memref::StoreOp> stores;
  for (auto store : loop.getBody()->getOps<memref::StoreOp>()) {
    auto view = dyn_cast<BlockArgument>(store.getMemRef());
    if (!view || view.getOwner() != &fn.front() ||
        !injectiveSliceLayout(fn, view, facts) || store.getIndices().empty() ||
        (!store->hasAttrOfType<UnitAttr>(distinctMemberStore) &&
         !memberOffset(store.getIndices().back(), loop)) ||
        llvm::any_of(store.getIndices().drop_back(), [&](Value index) {
          return !loop.isDefinedOutsideOfLoop(index);
        }))
      return false;
    for (auto load : loop.getBody()->getOps<memref::LoadOp>())
      if (!orderedViewsDisjoint(fn, facts, view, load.getMemRef()))
        return false;
    for (auto prior : stores)
      if (!orderedViewsDisjoint(fn, facts, view, prior.getMemRef()))
        return false;
    stores.push_back(store);
  }
  return true;
}

static StringRef prefixStrategy(IndexedPrefix strategy) {
  switch (strategy) {
  case IndexedPrefix::Pairwise: return "pairwise";
  case IndexedPrefix::Memory: return "memory";
  case IndexedPrefix::Sorted: return "sorted";
  case IndexedPrefix::SortedMemory: return "sorted_memory";
  case IndexedPrefix::OneHot: return {};
  }
  llvm_unreachable("unknown indexed prefix strategy");
}

std::optional<TransposedMapInfo>
transposedMapInfo(Operation &space, const compilerinfra::TargetProfile &p) {
  auto *machine = p.services.get<OwnerMachine>();
  auto *facts = p.services.get<CallFacts>();
  if (!machine || machine->parallelMembers <= 1 ||
      space.getNumRegions() != 1 || !space.getRegion(0).hasOneBlock())
    return std::nullopt;
  auto &body = space.getRegion(0).front();
  auto loops = body.getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops))
    return std::nullopt;
  auto loop = *loops.begin();
  if (loop.getNumResults() != 0 ||
      llvm::any_of(body.without_terminator(), [&](Operation &op) {
        return &op != loop && !isa<memref::DimOp>(op) && !isMemoryEffectFree(&op);
      }) ||
      loop->walk([](memref::AtomicRMWOp) { return WalkResult::interrupt(); })
          .wasInterrupted())
    return std::nullopt;
  auto fn = space.getParentOfType<func::FuncOp>();
  auto extent = orderedStaticLoopExtent(loop, fn, facts);
  if (!extent || *extent <= 1 || !independentMap(fn, space, 2, loop, facts))
    return std::nullopt;
  auto dependsOnOwner = [&](Value idx) -> bool {
    if (!loop.isDefinedOutsideOfLoop(idx))
      return false;
    SmallVector<Value, 8> pending{idx};
    DenseSet<Value> seen;
    while (!pending.empty()) {
      Value cur = pending.pop_back_val();
      if (!seen.insert(cur).second)
        continue;
      if (auto barg = dyn_cast<BlockArgument>(cur); barg && barg.getOwner() == &body)
        return true;
      if (Operation *def = cur.getDefiningOp();
          def && space.getRegion(0).isAncestor(def->getParentRegion()))
        llvm::append_range(pending, def->getOperands());
    }
    return false;
  };
  auto getStride = [&](BlockArgument view, unsigned ax) -> std::optional<int64_t> {
    if (auto attr = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                           "block.strides");
        attr && ax < attr.size())
      return std::abs(attr[ax]);
    if (facts) {
      auto s = facts->axisStride(&space, view.getArgNumber(), ax);
      if (s)
        return std::abs(*s);
      llvm::consumeError(s.takeError());
    }
    return std::nullopt;
  };
  bool hasTransposed = false;
  double bytesPerPoint = 0.0;
  double minElemBytes = 0.0;
  auto inspectAccess = [&](Value memrefVal, ValueRange indices) {
    auto view = dyn_cast<BlockArgument>(memrefVal);
    if (!view || view.getOwner() != &fn.front())
      return;
    Type elemTy = getElementTypeOrSelf(memrefVal.getType());
    if (elemTy.isInteger(1) || !elemTy.isIntOrFloat())
      return;
    double elemBytes = std::max<double>(
        1.0, llvm::divideCeil(elemTy.getIntOrFloatBitWidth(), 8u));
    bytesPerPoint += elemBytes;
    minElemBytes = minElemBytes > 0.0 ? std::min(minElemBytes, elemBytes) : elemBytes;
    int64_t minOwnerStride = INT64_MAX, minMemberStride = INT64_MAX;
    bool hasOwner = false, hasMember = false;
    for (auto [ax, idx] : llvm::enumerate(indices)) {
      auto st = getStride(view, static_cast<unsigned>(ax));
      if (!st || *st <= 0)
        continue;
      if (memberOffset(idx, loop)) {
        hasMember = true;
        minMemberStride = std::min(minMemberStride, *st);
      } else if (dependsOnOwner(idx)) {
        hasOwner = true;
        minOwnerStride = std::min(minOwnerStride, *st);
      }
    }
    if (hasOwner && hasMember && minOwnerStride < minMemberStride)
      hasTransposed = true;
  };
  loop.walk([&](Operation *inst) {
    if (auto ld = dyn_cast<memref::LoadOp>(inst))
      inspectAccess(ld.getMemRef(), ld.getIndices());
    else if (auto st = dyn_cast<memref::StoreOp>(inst))
      inspectAccess(st.getMemRef(), st.getIndices());
  });
  if (!hasTransposed || minElemBytes <= 0.0)
    return std::nullopt;
  return TransposedMapInfo{*extent, bytesPerPoint, minElemBytes};
}

bool validTiledMapChoice(Operation &space,
                         const compilerinfra::TargetProfile &p, int64_t rows,
                         int64_t stripWidth) {
  auto info = transposedMapInfo(space, p);
  if (!info)
    return false;
  return rows >= 8 && rows <= 64 && llvm::isPowerOf2_64(rows) &&
         stripWidth >= 16 && stripWidth <= 64 &&
         llvm::isPowerOf2_64(stripWidth) && rows * stripWidth <= 4096 &&
         stripWidth <= std::max<int64_t>(16, llvm::PowerOf2Ceil(info->extent));
}

std::optional<MemberStrip>
classifyMemberStrip(func::FuncOp fn, Operation &space, int64_t rows,
                    scf::ForOp loop, const compilerinfra::TargetProfile &p,
                    const CallFacts *facts) {
  if (loop->hasAttr("block.contribution_width"))
    return std::nullopt;
  if (auto write = indexedMemberUpdate(loop)) {
    if (!llvm::all_of(loop.getBody()->without_terminator(), [&](Operation &op) {
          if (auto read = dyn_cast<tensor::ExtractOp>(op))
            return read.getTensor() == write.getDest();
          return &op == write || isa<memref::LoadOp, arith::ConstantOp>(op) ||
                 (op.hasTrait<OpTrait::Elementwise>() && isPure(&op));
        }))
      return std::nullopt;
    return MemberStrip{int64_t(llvm::PowerOf2Ceil(write.getType().getDimSize(0))),
                       false};
  }
  if (!loop.getNumResults()) {
    if (!independentMap(fn, space, rows, loop, facts))
      return std::nullopt;
    if (auto mapStrip = space.getAttrOfType<IntegerAttr>("block.map_strip"))
      return MemberStrip{mapStrip.getInt(), false};
    auto budget = space.getAttrOfType<IntegerAttr>("block.token_span");
    auto extent = space.getAttrOfType<IntegerAttr>("block.row_projection");
    if (!budget && extent && getConstantIntValue(loop.getUpperBound()) ==
                                 extent.getInt())
      if (auto width = projectedRowStripWidth(space, rows, p); width && *width)
        return MemberStrip{*width, false};
    if (auto split = space.getAttrOfType<IntegerAttr>("block.fold_split")) {
      auto *machine = p.services.get<OwnerMachine>();
      int64_t extent = atomicFoldExtent(&space);
      if (!machine || !extent)
        return std::nullopt;
      int64_t perBlock = llvm::divideCeil(extent, split.getInt());
      int64_t elements = machine->warpSize * machine->maxGroupReads;
      int64_t width = llvm::bit_floor<uint64_t>(std::max<int64_t>(1, elements / rows));
      return MemberStrip{std::min<int64_t>(width, llvm::PowerOf2Ceil(perBlock)),
                         false};
    }
    int64_t width = std::max<int64_t>(
        16, std::min<int64_t>(4096, budget ? budget.getInt() : 512) / rows);
    if (auto n = getConstantIntValue(loop.getUpperBound());
        n && *n > 0 && *n < width && loop->getParentOfType<scf::ForOp>())
      width = std::max<int64_t>(16, llvm::PowerOf2Ceil(*n));
    return MemberStrip{width, false};
  }
  auto extreme = stableExtreme(loop);
  int64_t payload = indexedCarryExtent(loop);
  auto prefix = matchPrefixCarry(loop);
  if (prefix && (rows != 1 || !independentPrefixStores(fn, loop, facts)))
    return std::nullopt;
  if (!matchPattern(loop.getStep(), m_One()) ||
      (!extreme && !matchPattern(loop.getLowerBound(), m_Zero())) ||
      (extreme && !getConstantIntValue(loop.getLowerBound())))
    return std::nullopt;
  auto n = getConstantIntValue(loop.getUpperBound());
  bool moments = loop->hasAttr("block.moments");
  // A member fold nested in an ordered sweep can still reduce one strip
  // across the CTA. The combiner's reassociation permission is checked
  // below, independently of how the surrounding owners were formed.
  bool scalarFloat =
      (space.hasAttr("block.row_projection") ||
       loop->getParentOfType<scf::ForOp>()) &&
      llvm::all_of(loop.getResultTypes(),
                   [](Type type) { return isa<FloatType>(type); });
  if (!n || *n < (extreme || payload || prefix ? 2 : 16) ||
      (!payload && !prefix && !scalarFloat && !moments && *n > 4096) ||
      ((scalarFloat || moments || prefix) && *n > INT32_MAX) ||
      (payload && (*n > INT32_MAX || rows != 1)))
    return std::nullopt;
  if (!extreme && !prefix && !moments)
    for (auto [i, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
      SmallVector<Operation *> combiners;
      if ((!payload && !scalarFloat && !arg.getType().isInteger(32)) ||
          !matchReduction(loop.getRegionIterArgs(), i, combiners) ||
          combiners.size() != 1)
        return std::nullopt;
      auto *combine = combiners.front();
      if (scalarFloat) {
        if (!isa<arith::AddFOp, arith::MaxNumFOp>(combine) ||
            !shared::reorderableReduction(combine, loop))
          return std::nullopt;
      } else if (!isReorderableSum(combine, loop)) {
        return std::nullopt;
      }
    }
  // Keep a predicated load's mask when projecting its member lanes. Other
  // region operations still need a separate proof before they can be tiled.
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto philox = dyn_cast<iblock::PhiloxUniform>(op)) {
      if (!hasUniformPhiloxKey(philox, fn))
        return std::nullopt;
      continue;
    }
    Operation *guarded = guardedOwnerEffect(dyn_cast<scf::IfOp>(op));
    if (auto load = dyn_cast<memref::LoadOp>(guarded ? guarded : &op)) {
      auto base = dyn_cast<BlockArgument>(load.getMemref());
      if (base && base.getOwner() == &fn.front() && !load.getIndices().empty())
        continue;
    }
    if (payload && isa<kir::OwnerLaneSplat>(op))
      continue;
    if (prefix && (isa<memref::StoreOp>(op) ||
                   (payload && isa<tensor::ExtractOp>(op))))
      continue;
    if (op.getNumRegions() || op.getNumResults() != 1 ||
        !getElementTypeOrSelf(op.getResult(0)).isIntOrIndexOrFloat() ||
        (!payload && isa<ShapedType>(op.getResult(0).getType())) ||
        (!isa<arith::ConstantOp>(op) && !op.hasTrait<OpTrait::Elementwise>()) ||
        !isMemoryEffectFree(&op))
      return std::nullopt;
  }
  auto ownerTile = space.getAttrOfType<IntegerAttr>("block.owner_tile");
  int64_t width = memberStripWidth(loop, space, *n,
                                  ownerTile ? ownerTile.getInt() : rows, p);
  if (scalarFloat || moments)
    if (projectedRowFoldExtent(space) == n)
      if (auto planned = projectedRowStripWidth(space, rows, p); planned && *planned)
        width = *planned;
  IndexedPrefix strategy = IndexedPrefix::OneHot;
  if (payload) {
    auto *machine = p.services.get<OwnerMachine>();
    if (!machine || machine->residentRegisters <= payload)
      return std::nullopt;
    // The carry stays resident and the one-hot comparisons and selected deltas
    // are live across members.
    int64_t limit = width;
    int64_t budget = machine->residentRegisters - payload;
    bool memoryEligible = prefix && machine->orderedTileMemory &&
                          !machine->nativeTileGather &&
                          canKeepPrefixInMemory(loop, space);
    if (prefix && machine->sortPanelWidth > machine->scatterPanelWidth &&
        *n > machine->scatterPanelWidth && hasSortablePrefix(loop)) {
      bool nativeSorted =
          machine->nativeTileGather && machine->nativeTileHistogram;
      if (memoryEligible || nativeSorted) {
        int64_t regPool =
            memoryEligible ? machine->residentRegisters : budget;
        int64_t cap = std::min<int64_t>(
            {limit, machine->sortPanelWidth, int64_t(llvm::PowerOf2Ceil(*n))});
        for (int64_t w = llvm::bit_floor<uint64_t>(std::max<int64_t>(0, cap));
             w > machine->scatterPanelWidth; w /= 2) {
          if (w <= regPool / 16 && payload <= INT32_MAX / (2 * w))
            return MemberStrip{w, true, extreme,
                               memoryEligible ? IndexedPrefix::SortedMemory
                                              : IndexedPrefix::Sorted};
        }
      }
    }
    if (memoryEligible) {
      int64_t cap = std::max<int64_t>(0, std::min(limit, machine->scatterPanelWidth));
      for (int64_t w = llvm::bit_floor<uint64_t>(cap); w >= 2; w /= 2) {
        // Both placements need the rank matrix. Without a register gather,
        // the resident table also visits B*W cells for each of lookup and
        // update. Memory issues one point read and at most one write per bin.
        if (w <= machine->residentRegisters / (w + 4) &&
            w + std::min(w, payload) < __int128(2) * payload * w)
          return MemberStrip{w, true, extreme, IndexedPrefix::Memory};
      }
    }
    width = std::min<int64_t>(
        width, llvm::bit_floor<uint64_t>(
                   budget / (2 * payload)));
    // Native histograms keep one key and predicate per point. Their panel
    // width does not need to reserve the expanded one-hot rectangle.
    if (!prefix && hasUnitIndexedCounts(loop)) {
      // The dense unit-count reduction keeps a predicate per cell and one
      // selected i32 term. The native form has only point-sized scratch.
      int64_t limit = machine->nativeTileHistogram
                          ? std::min(machine->histogramPanelWidth, budget / 4)
                          : std::min(machine->minHistogramPanelWidth,
                                     budget / (payload + 4));
      width = std::max<int64_t>(width, std::min<int64_t>(
          llvm::bit_floor<uint64_t>(limit), llvm::PowerOf2Ceil(*n)));
    }
    if (prefix && hasPairwisePrefix(loop)) {
      int64_t cap = std::min(limit, machine->scatterPanelWidth);
      if (width >= 2)
        cap = std::min(cap, payload);
      bool nativeCounts = machine->nativeTileHistogram && hasUnitIndexedCounts(loop);
      for (int64_t w = llvm::bit_floor<uint64_t>(std::max<int64_t>(0, cap));
           w >= 2; w /= 2) {
        // The rank, seed lookup and carry reduction are separate phases.
        // Without native primitives, the latter two have a B-by-W tile.
        int64_t scratch = std::max({w, nativeCounts ? int64_t(1) : payload,
                                   machine->nativeTileGather ? int64_t(1) : payload});
        if (w > budget / (scratch + 4))
          continue;
        // Compare work per point. One-hot scans scale with the bin count,
        // while each pairwise rank visits W points in its own strip.
        if (w >= width) {
          width = w;
          strategy = IndexedPrefix::Pairwise;
        }
        break;
      }
    }
    // The compact prefix is the fallback when neither dense strategy fits
    // a strip that can make progress in parallel.
    if (prefix && width < 2 && *n >= payload &&
        payload <= machine->sortPanelWidth / 2 &&
        payload <= machine->residentRegisters / 16 && hasSortablePrefix(loop)) {
      width = payload;
      strategy = IndexedPrefix::Sorted;
    }
  }
  if (width < (payload ? 2 : 4) && !extreme)
    return std::nullopt;
  return MemberStrip{std::max<int64_t>(width, 2), true, extreme, strategy};
}
static IntegerAttr ownerWidth(Operation &space) {
  if (auto physical = space.getAttrOfType<IntegerAttr>("block.matrix_rows"))
    return physical;
  return space.getAttrOfType<IntegerAttr>("block.owner_tile");
}
bool coversPrefixWithOneStrip(scf::ForOp loop, Operation &space,
                             const compilerinfra::TargetProfile &p) {
  if (!matchPrefixCarry(loop))
    return false;
  auto extent = getConstantIntValue(loop.getUpperBound());
  auto fn = space.getParentOfType<func::FuncOp>();
  auto plan = classifyMemberStrip(fn, space, 1, loop, p,
                                  p.services.get<CallFacts>());
  return extent && plan && plan->width >= *extent;
}
void planOwnerStrips(func::FuncOp fn, const compilerinfra::TargetProfile &p) {
  auto &space = fn.front().front();
  auto rows = ownerWidth(space);
  if (!rows)
    return;
  auto *facts = p.services.get<CallFacts>();
  proveDistinctMemberStores(fn, space, facts);
  space.walk([&](scf::ForOp loop) {
    if (auto strip =
            classifyMemberStrip(fn, space, rows.getInt(), loop, p, facts)) {
      // The arithmetic remains in the author's SCF for consumers that stage
      // it in local storage; register-tile consumers use the member extent.
      hoistOwnerScalars(loop, [](Operation *) { return false; });
      setMemberStrip(loop, strip->width);
      if (auto strategy = prefixStrategy(strip->indexedPrefix); !strategy.empty())
        loop->setAttr("block.indexed_prefix", Builder(fn).getStringAttr(strategy));
    }
  });
}
LogicalResult verifyOwnerStrips(func::FuncOp fn,
                                const compilerinfra::TargetProfile &p) {
  auto &space = fn.front().front();
  auto rows = ownerWidth(space);
  return failure(space
                     .walk([&](scf::ForOp loop) {
                       if (auto width = loop->getAttr("block.member_strip")) {
                         auto proof = rows ? classifyMemberStrip(
                                                 fn, space, rows.getInt(), loop, p)
                                           : std::nullopt;
                         auto strategy = loop->getAttrOfType<StringAttr>("block.indexed_prefix");
                         auto strip = dyn_cast<iblock::MemberStripAttr>(width);
                         if (!proof || !strip || strip.getWidth() != proof->width ||
                             prefixStrategy(proof->indexedPrefix) !=
                                 (strategy ? strategy.getValue() : StringRef())) {
                           loop.emitOpError("member strip requires independent "
                                            "accesses or associative carries");
                           return WalkResult::interrupt();
                         }
                       }
                       return WalkResult::advance();
                     })
                     .wasInterrupted());
}
} // namespace intentdsl::block
