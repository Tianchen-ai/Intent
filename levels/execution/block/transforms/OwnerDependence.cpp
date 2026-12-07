#include "OwnerTiles.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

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

static bool independentMap(func::FuncOp fn, Operation &space, int64_t rows,
                           scf::ForOp loop) {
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
  SmallVector<memref::LoadOp, 4> loads;
  SmallVector<memref::StoreOp, 4> stores;
  std::function<bool(Block &, bool)> checkBlock = [&](Block &blk,
                                                      bool top) -> bool {
    for (Operation &inst : blk.without_terminator()) {
      if (auto br = dyn_cast<scf::IfOp>(inst)) {
        if (br.getNumResults() == 0 || br.getElseRegion().empty() ||
            !checkBlock(*br.thenBlock(), false) ||
            !checkBlock(*br.elseBlock(), false))
          return false;
        continue;
      }
      if (inst.getNumRegions() != 0)
        return false;
      if (auto ld = dyn_cast<memref::LoadOp>(inst)) {
        if (!top)
          return false;
        auto arg = dyn_cast<BlockArgument>(ld.getMemRef());
        if (!arg || arg.getOwner() != &fn.front())
          return false;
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
        if (!arg || arg.getOwner() != &fn.front() || st.getIndices().empty() ||
            !memberOffset(st.getIndices().back(), loop))
          return false;
        for (Value idx : st.getIndices().drop_back())
          if (!loop.isDefinedOutsideOfLoop(idx))
            return false;
        stores.push_back(st);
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
  if (!checkBlock(*loop.getBody(), true) || stores.empty())
    return false;
  auto aliasGroup = [&](Value memrefVal) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(memrefVal);
    if (!arg || arg.getOwner() != &fn.front())
      return std::nullopt;
    auto attr = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(),
                                                 "block.alias_group");
    return attr ? std::optional<int64_t>(attr.getInt()) : std::nullopt;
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
        if (stores[i].getMemRef() != stores[j].getMemRef() ||
            stores[i].getIndices().drop_back() !=
                stores[j].getIndices().drop_back())
          return false;
        auto n = getConstantIntValue(loop.getUpperBound());
        int64_t a = *memberOffset(stores[i].getIndices().back(), loop);
        int64_t d = *memberOffset(stores[j].getIndices().back(), loop);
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
        if (stores[i].getMemRef() != ld.getMemRef() ||
            stores[i].getIndices() != ld.getIndices() ||
            !ld->isBeforeInBlock(stores[i]))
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

std::optional<MemberStrip> classifyMemberStrip(func::FuncOp fn,
                                               Operation &space, int64_t rows,
                                               scf::ForOp loop) {
  if (loop->hasAttr("block.contribution_width"))
    return std::nullopt;
  if (!loop.getNumResults()) {
    if (!independentMap(fn, space, rows, loop))
      return std::nullopt;
    auto budget = space.getAttrOfType<IntegerAttr>("block.token_span");
    return MemberStrip{
        std::max<int64_t>(
            16, std::min<int64_t>(4096, budget ? budget.getInt() : 512) / rows),
        false};
  }
  auto extreme = stableExtreme(loop);
  if (!matchPattern(loop.getStep(), m_One()) ||
      (!extreme && !matchPattern(loop.getLowerBound(), m_Zero())) ||
      (extreme && !getConstantIntValue(loop.getLowerBound())))
    return std::nullopt;
  auto n = getConstantIntValue(loop.getUpperBound());
  if (!n || *n < (extreme ? 2 : 16) || *n > 4096)
    return std::nullopt;
  if (!extreme)
    for (auto [i, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
      SmallVector<Operation *> combiners;
      if (!arg.getType().isInteger(32) ||
          !matchReduction(loop.getRegionIterArgs(), i, combiners) ||
          combiners.size() != 1 || !isa<arith::AddIOp>(combiners.front()))
        return std::nullopt;
      if (cast<arith::AddIOp>(combiners.front()).getOverflowFlags() !=
          arith::IntegerOverflowFlags::none)
        return std::nullopt;
    }
  // Reordering the additions is legal modulo 2^32. Do not speculate loads
  // from guarded regions or reorder an observable write.
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      auto base = dyn_cast<BlockArgument>(load.getMemref());
      if (base && base.getOwner() == &fn.front() && !load.getIndices().empty())
        continue;
    }
    if (op.getNumRegions() || op.getNumResults() != 1 ||
        !op.getResult(0).getType().isIntOrIndexOrFloat() ||
        (!isa<arith::ConstantOp>(op) && !op.hasTrait<OpTrait::Elementwise>()) ||
        !isMemoryEffectFree(&op))
      return std::nullopt;
  }
  int64_t width = integerPanelWidth(*n, rows);
  if (width < 4 && !extreme)
    return std::nullopt;
  return MemberStrip{std::max<int64_t>(width, 2), true, extreme};
}
static IntegerAttr ownerWidth(Operation &space) {
  if (auto physical = space.getAttrOfType<IntegerAttr>("block.matrix_rows"))
    return physical;
  return space.getAttrOfType<IntegerAttr>("block.owner_tile");
}
void planOwnerStrips(func::FuncOp fn) {
  auto &space = fn.front().front();
  auto rows = ownerWidth(space);
  if (!rows)
    return;
  space.walk([&](scf::ForOp loop) {
    if (auto strip = classifyMemberStrip(fn, space, rows.getInt(), loop)) {
      // The arithmetic remains in the author's SCF for consumers that stage
      // it in local storage; register-tile consumers use the member extent.
      hoistOwnerScalars(loop, [](Operation *) { return false; });
      loop->setAttr("block.member_strip",
                    Builder(fn).getI64IntegerAttr(strip->width));
    }
  });
}
LogicalResult verifyOwnerStrips(func::FuncOp fn) {
  auto &space = fn.front().front();
  auto rows = ownerWidth(space);
  return failure(space
                     .walk([&](scf::ForOp loop) {
                       if (auto width = loop->getAttr("block.member_strip")) {
                         auto proof = rows ? classifyMemberStrip(
                                                 fn, space, rows.getInt(), loop)
                                           : std::nullopt;
                         if (!proof || width != Builder(fn).getI64IntegerAttr(
                                                    proof->width)) {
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
