#include "intentdsl/levels/execution/cpu/ir/OwnerCodegen.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "mlir/Transforms/RegionUtils.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/CSE.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
bool hasSharedPointWork(scf::ForOp first, scf::ForOp second,
                        llvm::function_ref<bool(Value, Value)> sameCapture = {}) {
  DenseMap<Value, Value> common{{second.getInductionVar(),
                                 first.getInductionVar()}};
  unsigned computations = 0;
  for (Operation &op : second.getBody()->without_terminator()) {
    if (op.getNumResults() != 1 ||
        !llvm::any_of(op.getOperands(), [&](Value v) { return common.contains(v); }))
      continue;
    for (Operation &peer : first.getBody()->without_terminator()) {
      if (!OperationEquivalence::isEquivalentTo(
              &peer, &op,
              [&](Value lhs, Value rhs) {
                return success(common.lookup(rhs) == lhs ||
                               (!common.contains(rhs) && lhs == rhs &&
                                first.isDefinedOutsideOfLoop(lhs)) ||
                               (sameCapture && sameCapture(lhs, rhs)));
              },
              nullptr, OperationEquivalence::IgnoreLocations))
        continue;
      common.try_emplace(op.getResult(0), peer.getResult(0));
      if (sameCapture) {
        if (isa<math::ExpOp, math::Exp2Op>(op))
          return true;
        break;
      }
      if (!isa<memref::LoadOp>(op) && !op.getResult(0).getType().isIndex() &&
          ++computations >= 2)
        return true;
      break;
    }
  }
  return false;
}

} // namespace

void fuseReadOnlyIntegerPointLoops(Operation &space, const RowMachine &caps) {
  IRRewriter rewriter(space.getContext());
  auto ownerBatch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  int64_t owners = ownerBatch ? ownerBatch.getInt() : 1;
  // Each member's integer carry becomes a separate SIMD accumulator when
  // the point loop is vectorized. Leave space for the indices and operands.
  int64_t carryBudget = std::max<int64_t>(0, caps.ownerRegisters - 8);
  auto eligible = [](scf::ForOp loop) {
    return loop && loop.getNumResults() != 0 && loop->getAttrs().empty() &&
           llvm::all_of(loop.getResultTypes(),
                        [](Type type) { return type.isSignlessInteger(); }) &&
           llvm::all_of(loop.getBody()->without_terminator(), [](Operation &op) {
             return isa<memref::LoadOp>(op) ||
                    (op.getNumRegions() == 0 && isMemoryEffectFree(&op));
           });
  };
  space.walk<WalkOrder::PostOrder>([&](Block *body) {
    for (Operation *op = !body->empty() ? &body->front() : nullptr; op;) {
      auto first = dyn_cast<scf::ForOp>(op);
      op = op->getNextNode();
      auto second = dyn_cast_or_null<scf::ForOp>(op);
      if (!eligible(first) || !eligible(second) ||
          first.getNumResults() + second.getNumResults() > carryBudget / owners ||
          first.getLowerBound() != second.getLowerBound() ||
          first.getUpperBound() != second.getUpperBound() ||
          first.getStep() != second.getStep())
        continue;
      // Fusion retains each carry's evaluation order. It is profitable only
      // when it removes repeated point work and the carries fit the registers.
      llvm::SetVector<Value> inputs;
      getUsedValuesDefinedAbove(second.getRegion(), inputs);
      inputs.insert(second->operand_begin(), second->operand_end());
      if (llvm::any_of(first.getResults(), [&](Value v) { return inputs.contains(v); }) ||
          !hasSharedPointWork(first, second))
        continue;
      auto fused = fuseIndependentSiblingForLoops(first, second, rewriter);
      op = fused.getOperation();
      SmallVector<Operation *> kept;
      for (Operation &inst :
           llvm::make_early_inc_range(fused.getBody()->without_terminator())) {
        Operation *match = nullptr;
        for (Operation *prev : kept) {
          if (OperationEquivalence::isEquivalentTo(
                  prev, &inst, OperationEquivalence::exactValueMatch, nullptr,
                  OperationEquivalence::IgnoreLocations)) {
            match = prev;
            break;
          }
        }
        if (match)
          rewriter.replaceOp(&inst, match->getResults());
        else
          kept.push_back(&inst);
      }
      DominanceInfo dominance(op);
      eliminateCommonSubExpressions(rewriter, dominance, op);
    }
  });
}

namespace {
void fuseReadOnlyPointLoops(func::FuncOp fn, Operation &task, Operation &space,
                            const RowMachine &caps, const CallFacts &facts) {
  fuseReadOnlyIntegerPointLoops(space, caps);
  IRRewriter rewriter(space.getContext());

  if (!caps.materializeMatrixScores || !caps.vectorBits)
    return;
  auto &body = space.getRegion(0).front();
  auto immutable = immutableOwnerViews(fn, task, space, facts);
  if (immutable.empty())
    return;
  auto readOnly = [&](Operation *op) {
    if (auto read = dyn_cast<memref::LoadOp>(op))
      return immutable.contains(read.getMemref());
    if (auto read = dyn_cast<OrderedSliceRead>(op))
      return immutable.contains(read.getView());
    return !op->getNumRegions() && isPure(op);
  };
  // Move the second sweep above the first writeback when its inputs are
  // immutable. Fuse only when this exposes a shared exponential to CSE.
  for (auto first : llvm::make_early_inc_range(body.getOps<scf::ForOp>())) {
    if (!first.getNumResults() ||
        (first.getBody()->getOps<math::Exp2Op>().empty() &&
         first.getBody()->getOps<math::ExpOp>().empty()))
      continue;
    Operation *next = first->getNextNode();
    while (next && (readOnly(next) || isa<OrderedSliceWrite>(next)))
      next = next->getNextNode();
    auto second = dyn_cast_or_null<scf::ForOp>(next);
    if (!second || first->getAttrs() != second->getAttrs() ||
        first.getLowerBound() != second.getLowerBound() ||
        first.getUpperBound() != second.getUpperBound() ||
        first.getStep() != second.getStep() ||
        !llvm::all_of(first.getBody()->without_terminator(),
                      [&](Operation &op) { return readOnly(&op); }) ||
        !llvm::all_of(second.getBody()->without_terminator(),
                      [&](Operation &op) { return readOnly(&op); }))
      continue;
    int64_t registers = 0;
    SmallVector<Value> carries(first.getInitArgs());
    llvm::append_range(carries, second.getInitArgs());
    for (Value carry : carries) {
      int64_t width = isa<RankedTensorType>(carry.getType())
                          ? kir::memberExtent(fn, carry, "cpu.shape") : 1;
      registers += width > 0 ? llvm::divideCeil(width, caps.vectorBits / 32)
                             : caps.ownerRegisters;
    }
    if (registers > caps.ownerRegisters / 2)
      continue;
    auto same = [&](auto &self, Value lhs, Value rhs) -> bool {
      if (lhs == rhs)
        return true;
      auto *a = lhs.getDefiningOp();
      auto *b = rhs.getDefiningOp();
      return a && b && a->getBlock() == &body && b->getBlock() == &body &&
             readOnly(a) && readOnly(b) &&
             cast<OpResult>(lhs).getResultNumber() == cast<OpResult>(rhs).getResultNumber() &&
             OperationEquivalence::isEquivalentTo(
                 a, b, [&](Value x, Value y) { return success(self(self, x, y)); },
                 nullptr, OperationEquivalence::IgnoreLocations);
    };
    if (!hasSharedPointWork(first, second,
                            [&](Value x, Value y) { return same(same, x, y); }))
      continue;
    llvm::SetVector<Value> inputs;
    getUsedValuesDefinedAbove(second.getRegion(), inputs);
    inputs.insert(second->operand_begin(), second->operand_end());
    llvm::SetVector<Operation *> hoist;
    auto canMove = [&](auto &self, Value value) -> bool {
      auto *def = value.getDefiningOp();
      if (!def || def->getBlock() != &body || def->isBeforeInBlock(first))
        return true;
      if (!readOnly(def))
        return false;
      if (!llvm::all_of(def->getOperands(), [&](Value v) { return self(self, v); }))
        return false;
      hoist.insert(def);
      return true;
    };
    if (!llvm::all_of(inputs, [&](Value v) { return canMove(canMove, v); }))
      continue;
    for (auto *def : hoist)
      rewriter.moveOpBefore(def, first);
    auto attrs = first->getAttrDictionary();
    rewriter.moveOpAfter(second, first);
    auto fused = fuseIndependentSiblingForLoops(first, second, rewriter);
    fused->setAttrs(attrs);
    DominanceInfo dominance(&space);
    eliminateCommonSubExpressions(rewriter, dominance, &space);
    break;
  }
}

void unrollShortWindow(Operation &space, unsigned budget) {
  auto &body = space.getRegion(0).front();
  unsigned used = 0;
  bool changed = true;
  while (changed) {
    changed = false;
    for (auto loop : llvm::make_early_inc_range(body.getOps<scf::ForOp>())) {
      auto hi = getConstantIntValue(loop.getUpperBound());
      if (getConstantIntValue(loop.getLowerBound()) != 0 ||
          getConstantIntValue(loop.getStep()) != 1 || !hi || *hi < 2 || *hi > 16)
        continue;
      // Unrolling a small fixed window exposes constant tap coordinates to
      // the target compiler. Retain the source accumulator and guard order.
      auto variesWithTap = [&](auto &self, Value value) -> bool {
        if (value == loop.getInductionVar())
          return true;
        Operation *def = value.getDefiningOp();
        return def && loop->isAncestor(def) &&
               def->getName().getDialectNamespace() == "arith" &&
               llvm::any_of(def->getOperands(),
                            [&](Value operand) { return self(self, operand); });
      };
      bool guardedTap = false;
      unsigned ops = 0;
      loop.walk([&](Operation *op) {
        ++ops;
        if (auto load = dyn_cast<memref::LoadOp>(op))
          guardedTap |= isa<scf::IfOp>(load->getParentOp()) &&
                        llvm::any_of(load.getIndices(), [&](Value index) {
                          return variesWithTap(variesWithTap, index);
                        });
      });
      unsigned added = ops * (*hi - 1);
      if (!guardedTap || ops * *hi > budget || used + added > budget)
        continue;
      used += added;
      (void)loopUnrollByFactor(loop, *hi);
      changed = true;
    }
  }
}

void simplifyAndDeduplicateReadOnlyBlock(Operation &space, Block &block) {
  IRRewriter rewriter(space.getContext());
  Block &topBlock = space.getRegion(0).front();
  Operation *topAncestor = block.getParentOp();
  while (topAncestor && topAncestor->getBlock() != &topBlock)
    topAncestor = topAncestor->getParentOp();
  SmallVector<arith::ConstantOp> constants;
  if (&block != &topBlock && topAncestor) {
    for (Operation &top : topBlock.without_terminator()) {
      if (&top == topAncestor)
        break;
      if (auto cst = dyn_cast<arith::ConstantOp>(top))
        constants.push_back(cst);
    }
  }
  auto findOrMaterializeConstant = [&](Operation &anchor, Attribute attr,
                                       Type type) -> Value {
    auto typedAttr = llvm::dyn_cast_if_present<TypedAttr>(attr);
    if (!typedAttr)
      return {};
    for (auto cst : constants) {
      if (cst.getValue() == typedAttr && cst.getResult().getType() == type &&
          (cst->getBlock() != &block || cst->isBeforeInBlock(&anchor))) {
        if (anchor.hasAttr("cpu.owner_common"))
          cst->setAttr("cpu.owner_common", rewriter.getUnitAttr());
        return cst.getResult();
      }
    }
    if (!arith::ConstantOp::isBuildableWith(typedAttr, type))
      return {};
    rewriter.setInsertionPoint(&anchor);
    auto created =
        rewriter.create<arith::ConstantOp>(anchor.getLoc(), type, typedAttr);
    if (anchor.hasAttr("cpu.owner_common"))
      created->setAttr("cpu.owner_common", rewriter.getUnitAttr());
    constants.push_back(created);
    return created.getResult();
  };

  SmallVector<Operation *> keptPure;
  SmallVector<Operation *> keptReads;
  SmallVector<Operation *> forwardOps;
  for (Operation &inst : block.without_terminator())
    forwardOps.push_back(&inst);
  for (Operation *opPtr : forwardOps) {
    Operation &inst = *opPtr;
    if (auto cst = dyn_cast<arith::ConstantOp>(inst)) {
      Value existing;
      for (auto prev : constants) {
        if (prev != cst && prev.getValue() == cst.getValue() &&
            prev.getResult().getType() == cst.getResult().getType() &&
            (prev->getBlock() != &block || prev->isBeforeInBlock(&inst))) {
          if (inst.hasAttr("cpu.owner_common"))
            prev->setAttr("cpu.owner_common", rewriter.getUnitAttr());
          existing = prev.getResult();
          break;
        }
      }
      if (existing) {
        rewriter.replaceOp(&inst, existing);
        continue;
      }
      constants.push_back(cst);
      keptPure.push_back(&inst);
      continue;
    }
    bool isRead = isa<memref::LoadOp, vector::TransferReadOp>(inst);
    bool isPureOp = inst.getNumRegions() == 0 && isMemoryEffectFree(&inst);
    if (!isRead && !isPureOp) {
      keptReads.clear();
      continue;
    }
    if (isPureOp && inst.getNumResults() == 1) {
      SmallVector<OpFoldResult, 1> folded;
      if (succeeded(inst.fold(folded)) && folded.size() == 1 && folded[0]) {
        if (auto val = llvm::dyn_cast_if_present<Value>(folded[0])) {
          rewriter.replaceOp(&inst, val);
          continue;
        }
        if (auto attr = llvm::dyn_cast_if_present<Attribute>(folded[0])) {
          if (Value cst = findOrMaterializeConstant(
                  inst, attr, inst.getResult(0).getType())) {
            rewriter.replaceOp(&inst, cst);
            continue;
          }
        }
      }
    }
    auto &pool = isRead ? keptReads : keptPure;
    Operation *match = nullptr;
    for (Operation *prev : pool) {
      if (OperationEquivalence::isEquivalentTo(
              prev, &inst, OperationEquivalence::exactValueMatch, nullptr,
              OperationEquivalence::IgnoreLocations)) {
        match = prev;
        break;
      }
    }
    if (match) {
      if (inst.hasAttr("cpu.owner_common"))
        match->setAttr("cpu.owner_common", rewriter.getUnitAttr());
      rewriter.replaceOp(&inst, match->getResults());
    } else {
      pool.push_back(&inst);
    }
  }
  SmallVector<Operation *> cleanupOps;
  for (Operation &inst : block.without_terminator())
    cleanupOps.push_back(&inst);
  for (Operation *inst : llvm::reverse(cleanupOps)) {
    if (inst->use_empty() &&
        (isa<memref::LoadOp, vector::TransferReadOp>(inst) ||
         (inst->getNumRegions() == 0 && isMemoryEffectFree(inst))))
      rewriter.eraseOp(inst);
  }
}

} // namespace

void unrollPeriodicStripLoops(func::FuncOp fn, Operation &space) {
  SmallVector<scf::ForOp> candidates;
  space.walk([&](scf::ForOp loop) {
    if (!loop.getBody()->getOps<scf::ForOp>().empty() ||
        loop.getNumResults() == 0 ||
        !llvm::all_of(loop.getResultTypes(),
                      [](Type t) { return isa<VectorType>(t); }))
      return;
    auto lo = staticCpuIndexVal(fn, loop.getLowerBound());
    auto hi = staticCpuIndexVal(fn, loop.getUpperBound());
    auto step = staticCpuIndexVal(fn, loop.getStep());
    if (!lo || !hi || !step || *lo < 0 || *step <= 1 || *hi <= *lo ||
        (*hi - *lo) % *step != 0)
      return;
    int64_t trip = (*hi - *lo) / *step;
    if (trip < 2 || trip > 16)
      return;
    bool hasPeriodicSubblock = false;
    for (Operation *user : loop.getInductionVar().getUsers()) {
      if (isa<arith::DivUIOp, arith::DivSIOp, arith::FloorDivSIOp,
              arith::RemUIOp, arith::RemSIOp>(user) &&
          user->getOperand(0) == loop.getInductionVar()) {
        auto div = staticCpuIndexVal(fn, user->getOperand(1));
        if (div && *div > *step) {
          hasPeriodicSubblock = true;
          break;
        }
      }
    }
    if (!hasPeriodicSubblock)
      return;
    unsigned ops = 0;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (!isa<memref::LoadOp, vector::TransferReadOp>(op) &&
          (op.getNumRegions() != 0 || !isMemoryEffectFree(&op)))
        return;
      ++ops;
    }
    if (ops * trip <= 1280)
      candidates.push_back(loop);
  });
  IRRewriter rewriter(space.getContext());
  SmallPtrSet<Block *, 4> blocks;
  for (scf::ForOp loop : candidates) {
    int64_t lo = *staticCpuIndexVal(fn, loop.getLowerBound());
    int64_t hi = *staticCpuIndexVal(fn, loop.getUpperBound());
    int64_t step = *staticCpuIndexVal(fn, loop.getStep());
    int64_t trip = (hi - lo) / step;
    Block *parent = loop->getBlock();
    rewriter.setInsertionPoint(loop);
    SmallVector<Value> carries(loop.getInitArgs());
    for (int64_t t = 0; t < trip; ++t) {
      IRMapping map;
      Value iv =
          rewriter.create<arith::ConstantIndexOp>(loop.getLoc(), lo + t * step);
      map.map(loop.getInductionVar(), iv);
      for (auto [arg, carry] :
           llvm::zip_equal(loop.getRegionIterArgs(), carries))
        map.map(arg, carry);
      for (Operation &inst : loop.getBody()->without_terminator())
        rewriter.clone(inst, map);
      carries.clear();
      for (Value yielded : loop.getBody()->getTerminator()->getOperands())
        carries.push_back(map.lookupOrDefault(yielded));
    }
    rewriter.replaceOp(loop, carries);
    blocks.insert(parent);
  }
  for (Block *parent : blocks)
    simplifyAndDeduplicateReadOnlyBlock(space, *parent);
}

namespace {
bool vectorElement(Type t) {
  return t.isF32() || t.isBF16() || t.isF16() || t.isIndex() ||
         t.isInteger(1) || t.isInteger(32) || t.isInteger(64);
}

bool hasVectorPrimitive(Operation &op, const RowMachine &caps) {
  if (!llvm::all_of(op.getOperandTypes(), vectorElement) ||
      !vectorElement(op.getResult(0).getType()))
    return false;
  if (auto cmp = dyn_cast<arith::CmpFOp>(op)) {
    using P = arith::CmpFPredicate;
    auto p = cmp.getPredicate();
    return p == P::OEQ || p == (caps.unorderedOwnerNE ? P::UNE : P::ONE) ||
           p == P::OLT || p == P::OLE || p == P::OGT || p == P::OGE;
  }
  if (auto cmp = dyn_cast<arith::CmpIOp>(op))
    return caps.unsignedOwnerCompare ||
           cmp.getPredicate() == arith::CmpIPredicate::eq ||
           cmp.getPredicate() == arith::CmpIPredicate::ne ||
           cmp.getPredicate() == arith::CmpIPredicate::slt ||
           cmp.getPredicate() == arith::CmpIPredicate::sle ||
           cmp.getPredicate() == arith::CmpIPredicate::sgt ||
           cmp.getPredicate() == arith::CmpIPredicate::sge;
  if (isa<arith::MaximumFOp, arith::MinimumFOp, arith::MinNumFOp>(op))
    return caps.ieeeOwnerExtrema;
  return isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::MaxNumFOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
             arith::AndIOp, arith::OrIOp, arith::XOrIOp, math::ExpOp,
             math::Exp2Op, math::LogOp, math::SqrtOp, math::RsqrtOp,
             arith::ExtFOp, arith::TruncFOp, arith::IndexCastOp,
             arith::SIToFPOp, arith::UIToFPOp, arith::FPToSIOp,
             arith::SelectOp>(op);
}

// Vectorize independent owners only when every varying address is a unit
// stride stream. A scalar invariant load must not observe any preceding store.
void vectorizeOwnerLoop(func::FuncOp fn, Operation &space,
                        const CallFacts &facts, const RowMachine &caps) {
  auto &body = space.getRegion(0).front();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto owners = space.getAttrOfType<IntegerAttr>("cpu.owners");
  auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  if (!caps.ownerVectorLanes || !axes || axes.size() != 1 || !owners ||
      space.hasAttr("cpu.column_partitions") || space.hasAttr("cpu.fold_tile") ||
      space.hasAttr("cpu.task_owner_span") ||
      !batch || batch.getInt() != 1 ||
      body.getNumArguments() != 1 || owners.getInt() <= 0 ||
      dimOfCpuView(fn, space.getOperand(0), "cpu.shape", axes[0]) !=
          owners.getInt())
    return;
  Value owner = body.getArgument(0);
  DenseSet<Value> varying{owner}, reads, writes, flatStreams, invariantReads;
  SmallVector<Operation *> members;
  auto depends = [&](Value v) { return varying.contains(v); };
  bool narrowMemory = true, wideValue = false, iota = false;
  for (Operation &op : body.without_terminator()) {
    if (op.getNumRegions())
      return;
    Value mem;
    ValueRange indices;
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      mem = load.getMemref();
      if (writes.contains(mem))
        return;
      reads.insert(mem);
      indices = load.getIndices();
      if (!llvm::any_of(indices, depends)) {
        invariantReads.insert(mem);
        continue;
      }
    } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
      mem = store.getMemref();
      writes.insert(mem);
      indices = store.getIndices();
      iota |= store.getValue() == owner;
    }
    if (mem) {
      Type elem = cast<MemRefType>(mem.getType()).getElementType();
      if (!isa<BlockArgument>(mem) || indices.empty() ||
          indices.back() != owner ||
          llvm::any_of(indices.drop_back(), depends) ||
          dimOfCpuView(fn, mem, "cpu.strides", indices.size() - 1) != 1 ||
          dimOfCpuView(fn, mem, "cpu.shape", indices.size() - 1) < owners.getInt() ||
          !vectorElement(elem) ||
          (caps.rankOneOwnerSlices && indices.size() != 1))
        return;
      narrowMemory &= elem.isF16() || elem.isBF16();
      if (indices.size() == 1 &&
          !fn.getArgAttr(cast<BlockArgument>(mem).getArgNumber(), "kir.indexing"))
        flatStreams.insert(mem);
    } else {
      if (isa<memref::DimOp, arith::ConstantOp>(op))
        continue;
      if (op.getNumResults() != 1 || !isMemoryEffectFree(&op) ||
          isa<ShapedType>(op.getResult(0).getType()))
        return;
      if (!llvm::any_of(op.getOperands(), depends))
        continue;
      if (!hasVectorPrimitive(op, caps))
        return;
      iota |= llvm::is_contained(op.getOperands(), owner);
    }
    members.push_back(&op);
    if (op.getNumResults()) {
      Value result = op.getResult(0);
      varying.insert(result);
      wideValue |= result.getType().isIndex() || result.getType().isInteger(64);
    }
  }
  auto aliasGroup = [&](Value view) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(view);
    if (arg && arg.getOwner() == &fn.front() &&
        arg.getArgNumber() < facts.arguments.size())
      if (auto *fact = facts.arguments[arg.getArgNumber()].getAsObject())
        return fact->getInteger("alias_group");
    return std::nullopt;
  };
  if (writes.empty())
    return;
  for (Value w : writes) {
    auto group = aliasGroup(w);
    auto mayAlias = [&](Value v) {
      if (v == w)
        return invariantReads.contains(v);
      auto other = aliasGroup(v);
      if (group && other)
        return *group < 0 || *other < 0 || group == other;
      // Binding rejects partial overlaps with writable arguments. Identical
      // flat views accessed at [owner] can only alias within the same lane.
      return !flatStreams.contains(v) || !flatStreams.contains(w) ||
             invariantReads.contains(v) || invariantReads.contains(w);
    };
    if (llvm::any_of(reads, mayAlias) || llvm::any_of(writes, mayAlias))
      return;
  }
  unsigned lanes = narrowMemory && !iota && !wideValue
                       ? caps.narrowOwnerVectorLanes
                       : caps.ownerVectorLanes;
  if (caps.rankOneOwnerSlices && owners.getInt() < lanes)
    return;
  Location loc = space.getLoc();
  OpBuilder b(&body.front());
  OperationState interval(loc, "cpu.task_interval");
  interval.addTypes({b.getIndexType(), b.getIndexType()});
  auto *bounds = b.create(interval);
  Value lo = bounds->getResult(0), hi = bounds->getResult(1);
  b.setInsertionPoint(body.getTerminator());
  auto index = [&](int64_t value) {
    return b.create<arith::ConstantIndexOp>(loc, value);
  };
  auto vectorType = [&](Type element) { return VectorType::get({lanes}, element); };
  Value offsets;
  if (iota)
    offsets = b.create<vector::StepOp>(loc, vectorType(b.getIndexType()));
  auto pack = [&](Value base) {
    IRMapping values;
    auto broadcast = [&](Value v) {
      return b.create<vector::BroadcastOp>(loc, vectorType(v.getType()), v);
    };
    auto packed = [&](Value v) -> Value {
      if (Value value = values.lookupOrNull(v))
        return value;
      Value value = broadcast(v);
      values.map(v, value);
      return value;
    };
    if (offsets)
      values.map(owner, b.create<arith::AddIOp>(loc, offsets, broadcast(base)));
    auto coordinates = [&](ValueRange scalar) {
      SmallVector<Value> coords(scalar.drop_back());
      coords.push_back(base);
      return coords;
    };
    for (Operation *op : members) {
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        Value padding = b.create<arith::ConstantOp>(loc, b.getZeroAttr(load.getType()));
        Value data = b.create<vector::TransferReadOp>(
            loc, vectorType(load.getType()), load.getMemref(), coordinates(load.getIndices()),
            padding, ArrayRef<bool>{true});
        values.map(load.getResult(), data);
      } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
        b.create<vector::TransferWriteOp>(
            loc, packed(store.getValue()), store.getMemref(), coordinates(store.getIndices()),
            ArrayRef<bool>{true});
      } else {
        OperationState inst(op->getLoc(), op->getName());
        for (Value operand : op->getOperands())
          inst.addOperands(packed(operand));
        inst.addTypes(vectorType(op->getResult(0).getType()));
        inst.addAttributes(op->getAttrs());
        values.map(op->getResult(0), b.create(inst)->getResult(0));
      }
    }
  };
  auto strip = [&](Value begin, unsigned packets) -> Value {
    Value step = index(packets * lanes);
    Value remaining = b.create<arith::SubIOp>(loc, hi, begin);
    Value count = b.create<arith::DivSIOp>(loc, remaining, step);
    Value end = b.create<arith::AddIOp>(
        loc, begin, b.create<arith::MulIOp>(loc, count, step));
    auto loop = b.create<scf::ForOp>(loc, begin, end, step);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(loop.getBody());
    Value base = loop.getInductionVar();
    pack(base);
    for (unsigned i = 1; i < packets; ++i)
      pack(b.create<arith::AddIOp>(loc, base, index(i * lanes)));
    return end;
  };
  // The launch clips its interval to the owner extent. Full packets stay
  // within that interval and the final loop publishes the remaining owners.
  if (owners.getInt() >= 4 * lanes)
    lo = strip(lo, 4);
  lo = strip(lo, 1);
  auto tail = b.create<scf::ForOp>(loc, lo, hi, index(1));
  tail->setAttr("cpu.task_setup", b.getUnitAttr());
  b.setInsertionPointToStart(tail.getBody());
  IRMapping scalar;
  scalar.map(owner, tail.getInductionVar());
  for (Operation *member : members)
    b.clone(*member, scalar);
  for (Operation *member : llvm::reverse(members))
    member->erase();

  if (caps.ownerStreamGrainLimit) {
    int64_t grain = space.getAttrOfType<IntegerAttr>("cpu.grain").getInt();
    auto target = llvm::bit_floor(uint64_t(std::max(
        grain, owners.getInt() / std::max<int64_t>(caps.workers, 1))));
    space.setAttr("cpu.worker_grain", b.getI64IntegerAttr(std::max(
        grain, std::min(caps.ownerStreamGrainLimit, int64_t(target)))));
  }
}

// State writes and divergent while loops preclude evaluating a control
// region just once. A target can additionally require separate slice reads.
void planSharedRegions(Operation &space, const RowMachine &caps) {
  llvm::SmallPtrSet<Operation *, 16> unsafeRegions;
  space.walk<WalkOrder::PostOrder>([&](Operation *op) {
    auto n = op->getName().getStringRef();
    bool unsafe = unsafeRegions.erase(op);
    if (auto loop = dyn_cast<scf::ForOp>(op))
      unsafe |= bool(readOwnerPrefix(loop));
    else if (n == "cpu.slice_read")
      unsafe |= !caps.sharedOwnerSlices;
    else if (isa<scf::WhileOp>(op) || n == "cpu.all_finite" ||
             n == "cpu.buffer_load" || n == "cpu.buffer_store" ||
             n == "cpu.owner_atomic" || n == "cpu.slice_write")
      unsafe = true;
    else if (!isa<memref::LoadOp, memref::DimOp, scf::IfOp, scf::YieldOp>(op))
      unsafe |= !isMemoryEffectFree(op);

    if (unsafe) {
      if (op != &space)
        unsafeRegions.insert(op->getParentOp());
    } else if (isa<scf::IfOp, scf::ForOp>(op) &&
               !op->hasAttr("cpu.window_guard") &&
               !op->hasAttr("cpu.window_branch")) {
      op->setAttr("cpu.share_owner_body", UnitAttr::get(op->getContext()));
    }
  });
}

bool hasVariableOwnerTrip(func::FuncOp fn, Operation &space);

bool smallDirectWork(func::FuncOp fn, int64_t owners) {
  if (owners <= 0 || owners > 256)
    return false;
  bool heavyOp = fn.walk([](Operation *op) {
    StringRef ns = op->getName().getDialectNamespace();
    StringRef name = op->getName().stripDialect();
    if (ns == "math" || name == "ordered_dot" || name == "score_product" ||
        name == "contract" || name == "philox")
      return WalkResult::interrupt();
    return WalkResult::advance();
  }).wasInterrupted();
  if (heavyOp)
    return false;
  int64_t totalBytes = 0;
  for (BlockArgument arg : fn.getArguments()) {
    auto memTy = dyn_cast<MemRefType>(arg.getType());
    if (!memTy)
      continue;
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),
                                                        "cpu.shape");
    if (!shape)
      return false;
    int64_t elems = 1;
    for (int64_t d : shape.asArrayRef()) {
      if (d < 0 || llvm::MulOverflow(elems, d, elems))
        return false;
    }
    int64_t elemBytes =
        std::max<int64_t>(1, (memTy.getElementTypeBitWidth() + 7) / 8);
    int64_t argBytes = 0;
    if (llvm::MulOverflow(elems, elemBytes, argBytes) ||
        llvm::AddOverflow(totalBytes, argBytes, totalBytes))
      return false;
  }
  return totalBytes <= 16384;
}

bool provenIndexUlt(Operation &space, Operation *site, Value idx,
                    int64_t limit) {
  auto isZeroExpr = [](Value v) -> bool {
    if (getConstantIntValue(v) == 0)
      return true;
    auto sub = v.getDefiningOp<arith::SubIOp>();
    return sub && sub.getLhs() == sub.getRhs();
  };
  auto matchLegalizedUlt = [&](Value cond) -> bool {
    auto topXor = cond.getDefiningOp<arith::XOrIOp>();
    if (!topXor)
      return false;
    auto tryPair = [&](Value boundPart, Value signPart) -> bool {
      auto boundCmp = boundPart.getDefiningOp<arith::CmpIOp>();
      auto signCmp = signPart.getDefiningOp<arith::CmpIOp>();
      if (!boundCmp || !signCmp ||
          signCmp.getPredicate() != arith::CmpIPredicate::slt ||
          !isZeroExpr(signCmp.getRhs()))
        return false;
      auto pred = boundCmp.getPredicate();
      if (pred != arith::CmpIPredicate::slt &&
          pred != arith::CmpIPredicate::sle)
        return false;
      if (boundCmp.getLhs() != idx)
        return false;
      Value boundVal = boundCmp.getRhs();
      auto bound = getConstantIntValue(boundVal);
      if (!bound || *bound < 0 ||
          !(pred == arith::CmpIPredicate::slt ? *bound <= limit
                                              : *bound < limit))
        return false;
      auto signXor = signCmp.getLhs().getDefiningOp<arith::XOrIOp>();
      return signXor &&
             ((signXor.getLhs() == idx && signXor.getRhs() == boundVal) ||
              (signXor.getRhs() == idx && signXor.getLhs() == boundVal));
    };
    return tryPair(topXor.getLhs(), topXor.getRhs()) ||
           tryPair(topXor.getRhs(), topXor.getLhs());
  };
  auto condProves = [&](auto &self, Value cond) -> bool {
    if (auto andOp = cond.getDefiningOp<arith::AndIOp>())
      return self(self, andOp.getLhs()) || self(self, andOp.getRhs());
    if (matchLegalizedUlt(cond))
      return true;
    auto cmp = cond.getDefiningOp<arith::CmpIOp>();
    if (!cmp)
      return false;
    auto pred = cmp.getPredicate();
    if (pred == arith::CmpIPredicate::ult ||
        pred == arith::CmpIPredicate::ule) {
      if (cmp.getLhs() != idx)
        return false;
      auto bound = getConstantIntValue(cmp.getRhs());
      return bound && *bound >= 0 &&
             (pred == arith::CmpIPredicate::ult ? *bound <= limit
                                                : *bound < limit);
    }
    if (pred == arith::CmpIPredicate::ugt ||
        pred == arith::CmpIPredicate::uge) {
      if (cmp.getRhs() != idx)
        return false;
      auto bound = getConstantIntValue(cmp.getLhs());
      return bound && *bound >= 0 &&
             (pred == arith::CmpIPredicate::ugt ? *bound <= limit
                                                : *bound < limit);
    }
    return false;
  };
  for (Operation *cur = site; cur && cur != &space; cur = cur->getParentOp()) {
    auto parentIf = dyn_cast<scf::IfOp>(cur->getParentOp());
    if (!parentIf)
      continue;
    if (parentIf.getThenRegion().isAncestor(cur->getParentRegion()) &&
        condProves(condProves, parentIf.getCondition()))
      return true;
  }
  return false;
}

// Accumulate relaxed unused-result i32 atomic adds targeting a small contiguous
// 1-D table into a task-private stack histogram, flushing non-zero bins once
// per task interval.
void privatizeOwnerAtomics(func::FuncOp fn, Operation &space,
                           const CallFacts &facts, const RowMachine &caps) {
  Block &body = space.getRegion(0).front();
  if (taskInterval(body) || space.hasAttr("cpu.fold_tile") ||
      space.hasAttr("cpu.owner_pitch") || space.hasAttr("cpu.private_columns") ||
      space.hasAttr("cpu.task_owner_span"))
    return;
  auto ownersAttr = space.getAttrOfType<IntegerAttr>("cpu.owners");
  auto axesAttr = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!ownersAttr || !axesAttr ||
      axesAttr.size() != body.getNumArguments() ||
      axesAttr.size() != space.getNumOperands())
    return;
  int64_t owners = ownersAttr.getInt();

  SmallVector<Operation *, 4> atomicOps;
  llvm::SmallPtrSet<Operation *, 4> atomicSet;
  BlockArgument target;
  bool badAtomic = body.walk([&](Operation *op) {
    if (op->getName().getStringRef() != "cpu.owner_atomic")
      return WalkResult::advance();
    auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
    auto kind = op->getAttrOfType<StringAttr>("kind");
    auto ordering = op->getAttrOfType<StringAttr>("ordering");
    if (!arg || arg.getOwner() != &fn.front() ||
        (target && arg != target) || op->getNumOperands() != 3 ||
        !op->use_empty() || !kind || kind.getValue() != "add" || !ordering ||
        ordering.getValue() != "relaxed" ||
        !op->getOperand(1).getType().isIndex() ||
        !op->getOperand(2).getType().isInteger(32))
      return WalkResult::interrupt();
    target = arg;
    atomicOps.push_back(op);
    atomicSet.insert(op);
    return WalkResult::advance();
  }).wasInterrupted();
  if (badAtomic || atomicOps.empty() || !target)
    return;

  auto targetTy = dyn_cast<MemRefType>(target.getType());
  auto shapeAttr = fn.getArgAttrOfType<DenseI64ArrayAttr>(target.getArgNumber(),
                                                          "cpu.shape");
  auto stridesAttr = fn.getArgAttrOfType<DenseI64ArrayAttr>(
      target.getArgNumber(), "cpu.strides");
  if (!targetTy || targetTy.getRank() != 1 ||
      !targetTy.getElementType().isInteger(32) || !shapeAttr ||
      shapeAttr.size() != 1 || !stridesAttr || stridesAttr.size() != 1 ||
      stridesAttr[0] != 1)
    return;
  int64_t bins = shapeAttr[0];
  if (bins < 1 || bins > 1024 || owners < std::max<int64_t>(64, 2 * bins))
    return;

  for (Operation *user : target.getUsers())
    if (space.isAncestor(user) && !atomicSet.contains(user))
      return;

  if (target.getArgNumber() < facts.arguments.size()) {
    if (auto *tObj = facts.arguments[target.getArgNumber()].getAsObject()) {
      if (auto tAlias = tObj->getInteger("alias_group")) {
        for (BlockArgument other : fn.getArguments()) {
          if (other == target)
            continue;
          bool usedInSpace = llvm::any_of(other.getUsers(), [&](Operation *u) {
            return space.isAncestor(u);
          });
          if (!usedInSpace)
            continue;
          if (other.getArgNumber() >= facts.arguments.size())
            return;
          auto *oObj = facts.arguments[other.getArgNumber()].getAsObject();
          auto oAlias = oObj ? oObj->getInteger("alias_group") : std::nullopt;
          if (!oAlias || *oAlias == *tAlias)
            return;
        }
      }
    }
  }

  for (Operation *op : atomicOps)
    if (!provenIndexUlt(space, op, op->getOperand(1), bins))
      return;

  auto radices = ownerRadices(space);
  if (radices.size() != body.getNumArguments())
    return;
  SmallVector<int64_t, 4> radixExtents;
  for (unsigned ax : radices) {
    auto *sh = facts.shapeOf(space.getOperand(ax));
    int64_t dim = axesAttr[ax];
    if (!sh || dim < 0 || size_t(dim) >= sh->size() ||
        !(*sh)[dim].getAsInteger())
      return;
    int64_t ext = *(*sh)[dim].getAsInteger();
    if (ext <= 0)
      return;
    radixExtents.push_back(ext);
  }

  int64_t workers = std::max<int64_t>(1, caps.workers);
  int64_t serialCutoff = std::max<int64_t>(16384, 32 * bins);
  int64_t workerGrain = owners;
  if (workers > 1 && owners > serialCutoff) {
    int64_t targetGrain = llvm::divideCeil(owners, workers);
    workerGrain = std::max<int64_t>(
        std::max<int64_t>(4096, 16 * bins),
        int64_t(llvm::bit_floor(uint64_t(targetGrain))));
  }
  bool singleWorker = (workers <= 1 || owners <= workerGrain);

  SmallVector<Operation *> origOps;
  for (Operation &op : body.without_terminator())
    origOps.push_back(&op);

  Location loc = space.getLoc();
  OpBuilder b(&body.front());
  OperationState intervalState(loc, "cpu.task_interval");
  intervalState.addTypes({b.getIndexType(), b.getIndexType()});
  Operation *bounds = b.create(intervalState);
  Value lo = bounds->getResult(0), hi = bounds->getResult(1);
  auto buffer =
      b.create<memref::AllocaOp>(loc, MemRefType::get({bins}, b.getI32Type()));
  buffer->setAttr("cpu.task_private", b.getUnitAttr());

  b.setInsertionPoint(body.getTerminator());
  Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
  Value c1 = b.create<arith::ConstantIndexOp>(loc, 1);
  Value cBins = b.create<arith::ConstantIndexOp>(loc, bins);
  Value z32 = b.create<arith::ConstantIntOp>(loc, 0, 32);

  b.create<scf::ForOp>(
      loc, c0, cBins, c1, ValueRange{},
      [&](OpBuilder &nb, Location at, Value bin, ValueRange) {
        nb.create<BufferStore>(at, z32, buffer, bin);
        nb.create<scf::YieldOp>(at);
      });

  auto ownerLoop = b.create<scf::ForOp>(
      loc, lo, hi, c1, ValueRange{},
      [&](OpBuilder &nb, Location at, Value ownerIv, ValueRange) {
        IRMapping map;
        Value cursor = ownerIv;
        for (auto [pos, ax] : llvm::enumerate(radices)) {
          int64_t ext = radixExtents[pos];
          Value coord;
          if (ext <= 1) {
            coord = c0;
          } else {
            Value radix = nb.create<arith::ConstantIndexOp>(at, ext);
            coord = nb.create<arith::RemUIOp>(at, cursor, radix);
            if (pos + 1 < radices.size())
              cursor = nb.create<arith::DivUIOp>(at, cursor, radix);
          }
          map.map(body.getArgument(ax), coord);
        }
        for (Operation *orig : origOps)
          nb.clone(*orig, map);
        nb.create<scf::YieldOp>(at);
      });

  SmallVector<Operation *, 4> clonedAtomics;
  ownerLoop.walk([&](Operation *op) {
    op->removeAttr("cpu.share_owner_body");
    if (op->getName().getStringRef() == "cpu.owner_atomic")
      clonedAtomics.push_back(op);
  });
  for (Operation *ca : clonedAtomics) {
    OpBuilder ab(ca);
    Location aloc = ca->getLoc();
    Value idx = ca->getOperand(1);
    Value delta = ca->getOperand(2);
    Value oldVal = ab.create<BufferLoad>(aloc, ab.getI32Type(), buffer, idx);
    Value nextVal = ab.create<arith::AddIOp>(aloc, oldVal, delta);
    ab.create<BufferStore>(aloc, nextVal, buffer, idx);
    ca->erase();
  }

  auto flush = b.create<scf::ForOp>(
      loc, c0, cBins, c1, ValueRange{},
      [&](OpBuilder &nb, Location at, Value bin, ValueRange) {
        Value delta = nb.create<BufferLoad>(at, nb.getI32Type(), buffer, bin);
        Value nz =
            nb.create<arith::CmpIOp>(at, arith::CmpIPredicate::ne, delta, z32);
        nb.create<scf::IfOp>(at, nz, [&](OpBuilder &ib, Location iat) {
          if (singleWorker) {
            Value cur =
                ib.create<memref::LoadOp>(iat, target, ValueRange{bin});
            Value sum = ib.create<arith::AddIOp>(iat, cur, delta);
            auto st =
                ib.create<memref::StoreOp>(iat, sum, target, ValueRange{bin});
            st->setAttr("cpu.in_bounds", ib.getUnitAttr());
          } else {
            OperationState atomicSt(iat, "cpu.owner_atomic");
            atomicSt.addOperands({target, bin, delta});
            atomicSt.addTypes(ib.getI32Type());
            atomicSt.addAttribute("kind", ib.getStringAttr("add"));
            atomicSt.addAttribute("ordering", ib.getStringAttr("relaxed"));
            ib.create(atomicSt);
          }
          ib.create<scf::YieldOp>(iat);
        });
        nb.create<scf::YieldOp>(at);
      });
  flush->setAttr("cpu.task_setup", b.getUnitAttr());

  for (Operation *orig : llvm::reverse(origOps))
    orig->erase();

  space.setAttr("cpu.owner_batch", b.getI64IntegerAttr(1));
  space.setAttr("cpu.worker_grain", b.getI64IntegerAttr(workerGrain));
  space.setAttr("cpu.cyclic_workers", b.getBoolAttr(false));
}

struct OwnerLoops : PassWrapper<OwnerLoops, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OwnerLoops)
  OwnerLoops(const CallFacts &facts, const RowMachine &caps)
      : facts(facts), caps(caps) {}
  const CallFacts &facts;
  const RowMachine &caps;
  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.empty() || fn.front().empty())
        continue;
      Operation &task = fn.front().front();
      if (task.getName().getStringRef() != "cpu.owner_task")
        continue;
      Operation &space = task.getRegion(0).front().front();
      if (caps.windowUnrollBudget)
        unrollShortWindow(space, caps.windowUnrollBudget);
      if (caps.vectorBits > 0)
        unrollPeriodicStripLoops(fn, space);
      if (caps.clampOwnerPrefixes)
        scheduleOwnerPrefixes(fn, space);
      fuseReadOnlyPointLoops(fn, task, space, caps, facts);
      planSharedRegions(space, caps);
      vectorizeOwnerLoop(fn, space, facts, caps);
      privatizeOwnerAtomics(fn, space, facts, caps);
      if (!space.hasAttr("cpu.worker_grain") &&
          !space.hasAttr("cpu.fold_tile") &&
          !taskInterval(space.getRegion(0).front()) &&
          hasVariableOwnerTrip(fn, space)) {
        auto count = space.getAttrOfType<IntegerAttr>("cpu.column_partitions");
        if (!count)
          count = space.getAttrOfType<IntegerAttr>("cpu.owners");
        auto width = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
        auto span = space.getAttrOfType<IntegerAttr>("cpu.task_owner_span");
        if (!span)
          span = space.getAttrOfType<IntegerAttr>("cpu.grain");
        if (count && width && width.getInt() >= 1 && span) {
          int64_t batch = width.getInt();
          int64_t owners = count.getInt(), grain = span.getInt();
          bool directSmall = !space.hasAttr("cpu.owner_pitch") &&
                             !space.hasAttr("cpu.private_columns") &&
                             smallDirectWork(fn, owners);
          if (directSmall) {
            grain = std::max(grain, ((owners + batch - 1) / batch) * batch);
          } else if (!space.hasAttr("cpu.owner_pitch") && owners >= 2 * batch) {
            int64_t target = std::max(batch, owners / 64);
            grain = std::min(grain, ((target + batch - 1) / batch) * batch);
          }
          Builder b(fn.getContext());
          space.setAttr("cpu.worker_grain", b.getI64IntegerAttr(grain));
          space.setAttr("cpu.cyclic_workers",
                        b.getBoolAttr(!directSmall && owners > grain));
        }
      }
    }
  }
};

bool hasVariableOwnerTrip(func::FuncOp fn, Operation &space) {
  auto invariant = [&](Value value) {
    if (staticCpuIndexVal(fn, value))
      return true;
    if (auto *def = value.getDefiningOp())
      return !space.isProperAncestor(def);
    return !space.getRegion(0).isAncestor(value.getParentRegion());
  };
  return space.walk([&](scf::ForOp loop) {
    Value lower = loop.getLowerBound(), upper = loop.getUpperBound();
    if (invariant(loop.getStep())) {
      if (invariant(lower) && invariant(upper))
        return WalkResult::advance();
      // A fringe with an owner-dependent origin can have a fixed trip count.
      if (auto sum = upper.getDefiningOp<arith::AddIOp>())
        if ((sum.getLhs() == lower && invariant(sum.getRhs())) ||
            (sum.getRhs() == lower && invariant(sum.getLhs())))
          return WalkResult::advance();
    }
    return WalkResult::interrupt();
  }).wasInterrupted();
}

bool keepMemberStoresTogether(scf::ForOp loop, int64_t vectorBits) {
  if (loop.getNumRegionIterArgs())
    return false;
  unsigned writes = 0;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto store = dyn_cast<vector::TransferWriteOp>(op)) {
      if (store.getMask() || !store.isDimInBounds(0) ||
          !isa<BlockArgument>(store.getSource()) ||
          store.getVectorType().getNumElements() < vectorBits / 32)
        return false;
      ++writes;
    } else if (auto read = dyn_cast<vector::TransferReadOp>(op)) {
      if (read.getMask() || !read.isDimInBounds(0) ||
          !isa<BlockArgument>(read.getSource()))
        return false;
    } else if (op.getNumRegions() || !isMemoryEffectFree(&op) ||
               llvm::any_of(op.getResultTypes(), llvm::IsaPred<TensorType>)) {
      return false;
    }
  }
  return writes >= 2;
}

bool hasIndependentMemberPackets(func::FuncOp fn, Operation &space) {
  if (space.hasAttr("cpu.owner_pitch") || space.hasAttr("cpu.batch_score_window"))
    return false;
  auto innerAxis = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  Block &topBb = space.getRegion(0).front();
  Value innerArg =
      (innerAxis && unsigned(innerAxis.getInt()) < topBb.getNumArguments())
          ? topBb.getArgument(innerAxis.getInt())
          : Value{};
  auto refsVal = [&](auto &self, Value expr, Value target) -> bool {
    if (!expr || !target)
      return false;
    if (expr == target)
      return true;
    Operation *def = expr.getDefiningOp();
    if (!def || !isa<arith::AddIOp, arith::SubIOp>(def))
      return false;
    return llvm::any_of(def->getOperands(),
                        [&](Value opr) { return self(self, opr, target); });
  };
  auto contiguousWidth = [&](Operation &op, Value index) -> int64_t {
    Value source;
    ValueRange coordinates;
    int64_t width = 1;
    if (auto read = dyn_cast<memref::LoadOp>(op)) {
      source = read.getMemref();
      coordinates = read.getIndices();
    } else if (auto write = dyn_cast<memref::StoreOp>(op)) {
      source = write.getMemref();
      coordinates = write.getIndices();
    } else if (auto read = dyn_cast<vector::TransferReadOp>(op)) {
      if (read.getMask() || !read.getPermutationMap().isMinorIdentity())
        return 0;
      source = read.getSource();
      coordinates = read.getIndices();
      width = read.getVectorType().getNumElements();
    } else if (auto write = dyn_cast<vector::TransferWriteOp>(op)) {
      if (write.getMask() || !write.getPermutationMap().isMinorIdentity())
        return 0;
      source = write.getSource();
      coordinates = write.getIndices();
      width = write.getVectorType().getNumElements();
    }
    if (coordinates.empty() || !refsVal(refsVal, coordinates.back(), index))
      return 0;
    if (isTaskPrivateBuffer(source))
      return width;
    auto arg = dyn_cast<BlockArgument>(source);
    if (!arg || arg.getOwner() != &fn.front())
      return 0;
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),
                                                       "cpu.strides");
    return strides && !strides.empty() && strides.asArrayRef().back() == 1
               ? width
               : 0;
  };
  bool hasOwnerContigMem = false;
  space.walk([&](Operation *op) {
    StringRef k = op->getName().stripDialect();
    if (k == "local_buffer" || k == "buffer_load" || k == "buffer_store" ||
        k == "slice_read" || k == "slice_write") {
      hasOwnerContigMem = true;
      return;
    }
    hasOwnerContigMem |= contiguousWidth(*op, innerArg) != 0;
  });
  bool hasInnerContigFor = false;
  for (Operation &op : topBb) {
    auto f = dyn_cast<scf::ForOp>(op);
    if (!f)
      continue;
    auto stCst = f.getStep().getDefiningOp<arith::ConstantIndexOp>();
    if (!stCst || stCst.value() <= 0)
      continue;
    Value iv = f.getInductionVar();
    hasInnerContigFor |= llvm::any_of(f.getBody()->without_terminator(),
        [&](Operation &member) { return contiguousWidth(member, iv) == stCst.value(); });
  }
  return !hasOwnerContigMem && hasInnerContigFor;
}

} // namespace

bool planWideOwnerTile(func::FuncOp fn, Operation &space, int64_t batch) {
  auto memberLen = [&](Value v) { return kir::memberExtent(fn, v, "cpu.shape"); };
  if (batch < 4)
    return false;

  bool hasLargeBatchSlice = false;
  bool ok = true;
  space.walk([&](Operation *op) {
    if (!ok)
      return;
    for (Value res : op->getResults()) {
      if (!isa<RankedTensorType>(res.getType()))
        continue;
      int64_t k = memberLen(res);
      if (k >= 64) {
        if (k % 16 != 0 && !space.hasAttr("cpu.value_width")) {
          ok = false;
          return;
        }
        if (batch * k >= 256)
          hasLargeBatchSlice = true;
      }
    }
  });
  if (!ok || !hasLargeBatchSlice)
    return false;

  int64_t foundAcc = 0;
  space.walk([&](Operation *op) {
    if (!ok)
      return;
    auto kind = op->getName().stripDialect();
    bool touchesWide = false;
    for (Value v : op->getOperands())
      touchesWide |= isa<RankedTensorType>(v.getType()) && memberLen(v) >= 64;
    for (Value v : op->getResults())
      touchesWide |= isa<RankedTensorType>(v.getType()) && memberLen(v) >= 64;
    if (!touchesWide)
      return;
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      for (Value init : loop.getInitArgs()) {
        if (isa<RankedTensorType>(init.getType()) && memberLen(init) >= 64) {
          int64_t k = memberLen(init);
          if (foundAcc != 0 && foundAcc != k)
            ok = false;
          foundAcc = k;
        }
      }
      return;
    }
    if (kind == "slice_read" || kind == "slice_write") {
      Value view = op->getOperand(kind == "slice_read" ? 0 : 1);
      auto axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
      if (dimOfCpuView(fn, view, "cpu.strides", axis) != 1 ||
          dimOfCpuView(fn, view, "cpu.shape", axis) <= 0)
        ok = false;
    } else if (kind != "extf" && kind != "truncf" && kind != "lane_splat" &&
               kind != "lane_sum" && kind != "mulf" && kind != "addf" &&
               !isa<scf::IfOp, scf::YieldOp>(op)) {
      ok = false;
    }
  });
  if (!ok)
    return false;

  Builder b(fn.getContext());
  auto &topBb = space.getRegion(0).front();
  int64_t curOff = 0;
  for (Operation &op : topBb) {
    if (op.getName().stripDialect() == "slice_read") {
      int64_t k = memberLen(op.getResult(0));
      if (k >= 64) {
        op.setAttr("cpu.packet_offset", b.getI64IntegerAttr(curOff));
        curOff += llvm::alignTo(k, 16);
      }
    }
  }
  auto padded = [](int64_t extent) -> int64_t {
    return extent ? llvm::alignTo(extent, 16) + (extent % 32 == 0 ? 16 : 0) : 0;
  };
  space.setAttr("cpu.owner_packet", b.getDictionaryAttr({
      b.getNamedAttr("invariant_stride", b.getI64IntegerAttr(padded(curOff))),
      b.getNamedAttr("accumulator_extent", b.getI64IntegerAttr(foundAcc)),
      b.getNamedAttr("accumulator_stride", b.getI64IntegerAttr(padded(foundAcc)))}));
  return true;
}

namespace {
// The target with explicit live owner SIMD values selects this schedule
// after native vector unrolling has fixed the member transfer widths.
struct OwnerGroupSchedule
    : PassWrapper<OwnerGroupSchedule, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OwnerGroupSchedule)
  explicit OwnerGroupSchedule(int64_t vectorBits) : vectorBits(vectorBits) {}

  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (!ownerTask(fn))
        continue;
      auto &space = fn.front().front().getRegion(0).front().front();
      Builder b(fn.getContext());
      auto count = space.getAttrOfType<IntegerAttr>("cpu.column_partitions");
      if (!count)
        count = space.getAttrOfType<IntegerAttr>("cpu.owners");
      auto width = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
      auto span = space.getAttrOfType<IntegerAttr>("cpu.worker_grain");
      if (!span)
        span = space.getAttrOfType<IntegerAttr>("cpu.task_owner_span");
      if (!span)
        span = space.getAttrOfType<IntegerAttr>("cpu.grain");
      if (!count || !width || width.getInt() < 1 || !span)
        continue;

      int64_t batch = width.getInt();
      auto tile = space.getAttrOfType<DenseI64ArrayAttr>("cpu.fold_tile");
      if (tile)
        batch = tile[0];
      int64_t owners = count.getInt(), grain = span.getInt();
      bool directSmall = !tile && !space.hasAttr("cpu.owner_pitch") &&
                         !space.hasAttr("cpu.private_columns") &&
                         smallDirectWork(fn, owners);
      if (directSmall)
        grain = std::max(grain, ((owners + batch - 1) / batch) * batch);
      bool variableTrip = !directSmall &&
                          !taskInterval(space.getRegion(0).front()) &&
                          hasVariableOwnerTrip(fn, space);
      if (!space.hasAttr("cpu.worker_grain") &&
          !space.hasAttr("cpu.owner_pitch") && variableTrip &&
          owners >= 2 * batch) {
        int64_t target = std::max(batch, owners / 64);
        grain = std::min(grain, ((target + batch - 1) / batch) * batch);
      }
      space.setAttr("cpu.worker_grain", b.getI64IntegerAttr(grain));
      space.setAttr("cpu.cyclic_workers", b.getBoolAttr(variableTrip && owners > grain));
      if (!tile && !space.hasAttr("cpu.owner_packet") &&
          !planWideOwnerTile(fn, space, batch) && batch > 1 &&
          hasIndependentMemberPackets(fn, space))
        batch = 1;
      space.setAttr("cpu.worker_batch", b.getI64IntegerAttr(batch));
      if (batch < 2)
        continue;
      space.walk([&](scf::ForOp loop) {
        // Interleaving multiple independent full-width output streams
        // extends their live ranges. Complete each owner's loop first.
        if (keepMemberStoresTogether(loop, vectorBits))
          loop->setAttr("cpu.serial_member_stores", b.getUnitAttr());
      });
    }
  }

  int64_t vectorBits;
};
} // namespace

bool uniformOwnerInputs(Operation &op, llvm::function_ref<bool(Value)> same) {
  if (!op.hasAttr("cpu.share_owner_body") ||
      !llvm::all_of(op.getOperands(), same))
    return false;
  llvm::SetVector<Value> captures;
  getUsedValuesDefinedAbove(op.getRegions(), captures);
  return llvm::all_of(captures, same);
}

void addOwnerLoopSchedule(OpPassManager &pm,
                          const compilerinfra::TargetProfile &p) {
  auto *facts = p.services.get<CallFacts>();
  auto *caps = p.services.get<RowMachine>();
  if (facts && caps)
    pm.addPass(std::make_unique<OwnerLoops>(*facts, *caps));
}

void addOwnerGroupSchedule(OpPassManager &pm, int64_t vectorBits) {
  pm.addPass(std::make_unique<OwnerGroupSchedule>(vectorBits));
}
} // namespace intentdsl::cpu
