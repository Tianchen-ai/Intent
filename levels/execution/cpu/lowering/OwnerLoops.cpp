#include "intentdsl/levels/execution/cpu/ir/OwnerCodegen.h"
#include "mlir/Transforms/RegionUtils.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
void unrollShortWindow(Operation &space, unsigned budget) {
  auto &body = space.getRegion(0).front();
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
    if (!guardedTap || ops * *hi > budget)
      continue;
    (void)loopUnrollByFactor(loop, *hi);
  }
}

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
void planOwnerLoop(func::FuncOp fn, Operation &space, const CallFacts &facts,
                   const RowMachine &caps) {
  auto &body = space.getRegion(0).front();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto owners = space.getAttrOfType<IntegerAttr>("cpu.owners");
  if (!caps.ownerVectorLanes || !axes || axes.size() != 1 || !owners ||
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
          !vectorElement(elem) ||
          (caps.rankOneOwnerSlices &&
           (indices.size() != 1 ||
            dimOfCpuView(fn, mem, "cpu.shape", 0) < caps.ownerVectorLanes)))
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
  Builder b(fn.getContext());
  space.setAttr("cpu.owner_vector_lanes", b.getI64IntegerAttr(lanes));
  if (iota)
    space.setAttr("cpu.owner_vector_iota", b.getUnitAttr());
  for (auto *op : members)
    op->setAttr("cpu.vector_member", b.getUnitAttr());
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
      if (caps.clampOwnerPrefixes)
        scheduleOwnerPrefixes(fn, space);
      planSharedRegions(space, caps);
      planOwnerLoop(fn, space, facts, caps);
    }
  }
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
} // namespace intentdsl::cpu
