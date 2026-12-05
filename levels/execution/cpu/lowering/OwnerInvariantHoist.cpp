#include "intentdsl/levels/execution/cpu/ir/OwnerInvariantHoist.h"
#include "intentdsl/levels/execution/cpu/ir/InnerSimd.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

namespace intentdsl::cpu {
using namespace mlir;

bool readOwnerInvPlan(Block &srcBb, SharedOwnerInvPlan &out) {
  out = SharedOwnerInvPlan{};
  for (Operation &op : srcBb.without_terminator()) {
    if (auto lp = dyn_cast<scf::ForOp>(op)) {
      if (auto gAttr = lp->getAttrOfType<IntegerAttr>("cpu.owner_inv_g_loop")) {
        out.gLoop = lp;
        out.G = gAttr.getInt();
        break;
      }
    }
  }
  if (!out.gLoop || out.G <= 0)
    return false;

  for (Operation &op : srcBb.without_terminator()) {
    if (&op == out.gLoop.getOperation())
      break;
    if (op.hasAttr("cpu.owner_inv_top"))
      out.topInvOps.push_back(&op);
  }

  for (Operation &op : out.gLoop.getBody()->without_terminator()) {
    if (op.hasAttr("cpu.owner_inv_g")) {
      out.gInvOps.insert(&op);
      if (auto bIdx =
              op.getAttrOfType<DenseI64ArrayAttr>("cpu.owner_inv_g_boundary")) {
        for (int64_t idx : bIdx.asArrayRef())
          if (idx >= 0 && unsigned(idx) < op.getNumResults())
            out.gBoundaryVals.push_back(op.getResult(unsigned(idx)));
      }
      continue;
    }
    if (auto jLoop = dyn_cast<scf::ForOp>(op)) {
      auto jAttr = jLoop->getAttrOfType<IntegerAttr>("cpu.owner_inv_j_loop");
      if (!jAttr || !jLoop->hasAttr("cpu.simd_inner_loop"))
        continue;
      SharedOwnerInvPlan::JPlan jp;
      jp.J = jAttr.getInt();
      for (Operation &jop : jLoop.getBody()->without_terminator()) {
        if (jop.hasAttr("cpu.owner_inv_j")) {
          jp.jInvOps.insert(&jop);
          if (jop.hasAttr("cpu.owner_inv_j_boundary") &&
              jop.getNumResults() == 1)
            jp.jBoundaryVals.push_back(jop.getResult(0));
        }
      }
      if (!jp.jBoundaryVals.empty())
        out.jPlans[jLoop.getOperation()] = std::move(jp);
    }
  }
  return !out.jPlans.empty();
}

namespace {
bool computeAndMarkOwnerInvPlan(func::FuncOp fn, Operation &space,
                                const CallFacts &facts) {
  if (space.hasAttr("cpu.fold_panel") ||
      space.hasAttr("cpu.batch_score_window") ||
      space.hasAttr("cpu.private_columns"))
    return false;
  auto ownersAttr = space.getAttrOfType<IntegerAttr>("cpu.owners");
  if (!ownersAttr || ownersAttr.getInt() < 16)
    return false;
  Block &srcBb = space.getRegion(0).front();
  for (Operation &op : srcBb)
    if (op.getName().getStringRef() == "cpu.local_buffer")
      return false;

  auto aliasGroupOf = [&](Value v) -> std::optional<int64_t> {
    auto ba = dyn_cast<BlockArgument>(v);
    if (!ba || ba.getOwner() != &fn.front() ||
        ba.getArgNumber() >= facts.arguments.size())
      return std::nullopt;
    if (auto *obj = facts.arguments[ba.getArgNumber()].getAsObject())
      return obj->getInteger("alias_group");
    return std::nullopt;
  };
  llvm::DenseSet<Value> writtenViews;
  llvm::DenseSet<int64_t> writtenGroups;
  srcBb.walk([&](Operation *op) {
    Value wv;
    if (auto st = dyn_cast<memref::StoreOp>(op))
      wv = st.getMemref();
    else if (op->getName().stripDialect() == "slice_write")
      wv = op->getOperand(1);
    else if (op->getName().stripDialect() == "owner_atomic")
      wv = op->getOperand(0);
    if (wv) {
      writtenViews.insert(wv);
      if (auto ag = aliasGroupOf(wv))
        writtenGroups.insert(*ag);
    }
  });
  for (Value arg : fn.getArguments())
    if (auto ag = aliasGroupOf(arg); ag && writtenGroups.contains(*ag))
      writtenViews.insert(arg);

  scf::ForOp gLoop;
  for (Operation &op : srcBb.without_terminator()) {
    if (auto lp = dyn_cast<scf::ForOp>(op)) {
      // Initialization and publication can use the same trip count as the
      // group loop. Only a group enclosing a SIMD reduction can own a cache.
      if (llvm::none_of(lp.getBody()->getOps<scf::ForOp>(), [](scf::ForOp inner) {
            return inner->hasAttr("cpu.simd_inner_loop") &&
                   inner->hasAttr("cpu.simd_exact_multiple");
          }))
        continue;
      auto lbC = staticCpuIndexVal(fn, lp.getLowerBound());
      auto ubC = staticCpuIndexVal(fn, lp.getUpperBound());
      auto stC = staticCpuIndexVal(fn, lp.getStep());
      if (lbC && *lbC == 0 && stC && *stC == 1 && ubC && *ubC >= 1 &&
          *ubC <= 64) {
        if (gLoop)
          return false;
        gLoop = lp;
      }
    }
  }
  if (!gLoop)
    return false;

  SharedOwnerInvPlan plan;
  llvm::DenseSet<Value> ownerDep;
  for (Value ba : srcBb.getArguments())
    ownerDep.insert(ba);
  for (Operation &op : srcBb.without_terminator()) {
    if (&op == gLoop.getOperation())
      break;
    bool bad = op.getNumRegions() != 0 ||
               llvm::any_of(op.getOperands(),
                            [&](Value v) { return ownerDep.contains(v); });
    if (!bad) {
      if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        auto ba = dyn_cast<BlockArgument>(ld.getMemref());
        if (!ba || ba.getOwner() != &fn.front() ||
            writtenViews.contains(ld.getMemref()))
          bad = true;
      } else if (!isMemoryEffectFree(&op)) {
        bad = true;
      }
    }
    if (bad) {
      for (Value r : op.getResults())
        ownerDep.insert(r);
    } else {
      plan.topInvOps.push_back(&op);
    }
  }

  for (Value rArg : gLoop.getRegionIterArgs())
    ownerDep.insert(rArg);

  int64_t G = *staticCpuIndexVal(fn, gLoop.getUpperBound());
  int64_t totalElems = 0;
  for (Operation &op : gLoop.getBody()->without_terminator()) {
    llvm::DenseSet<Value> localDefs;
    bool gInv = true;
    op.walk([&](Operation *inner) {
      for (Region &reg : inner->getRegions())
        for (Block &blk : reg)
          for (Value ba : blk.getArguments())
            localDefs.insert(ba);
      if (inner != &op)
        for (Value r : inner->getResults())
          localDefs.insert(r);
      return WalkResult::advance();
    });
    op.walk([&](Operation *inner) {
      StringRef inN = inner->getName().getStringRef();
      StringRef inK = inner->getName().stripDialect();
      if (isa<memref::StoreOp, scf::WhileOp>(inner) || inK == "slice_write" ||
          inK == "slice_read" || inK == "owner_atomic" ||
          inN == "cpu.buffer_store" || inN == "cpu.buffer_load" ||
          inN == "cpu.all_finite") {
        gInv = false;
        return WalkResult::interrupt();
      }
      if (auto ld = dyn_cast<memref::LoadOp>(inner)) {
        auto ba = dyn_cast<BlockArgument>(ld.getMemref());
        if (!ba || ba.getOwner() != &fn.front() ||
            writtenViews.contains(ld.getMemref())) {
          gInv = false;
          return WalkResult::interrupt();
        }
      } else if (inner->getNumRegions() == 0 && !isMemoryEffectFree(inner) &&
                 !isa<scf::YieldOp>(inner)) {
        gInv = false;
        return WalkResult::interrupt();
      }
      for (Value opr : inner->getOperands()) {
        if (!localDefs.contains(opr) && ownerDep.contains(opr)) {
          gInv = false;
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    if (gInv) {
      plan.gInvOps.insert(&op);
      continue;
    }

    if (auto jLoop = dyn_cast<scf::ForOp>(op)) {
      auto jLb = staticCpuIndexVal(fn, jLoop.getLowerBound());
      auto jUb = staticCpuIndexVal(fn, jLoop.getUpperBound());
      auto jSt = staticCpuIndexVal(fn, jLoop.getStep());
      if (jLb && *jLb == 0 && jSt && *jSt == 1 && jUb && *jUb >= 16 &&
          *jUb <= 4096 && (*jUb % 16 == 0) &&
          jLoop.getNumRegionIterArgs() == 1 &&
          jLoop->hasAttr("cpu.simd_inner_loop") &&
          jLoop->hasAttr("cpu.simd_exact_multiple")) {
        Operation *redOp =
            jLoop.getBody()->getTerminator()->getOperand(0).getDefiningOp();
        llvm::DenseSet<Value> localOwnDep(ownerDep);
        localOwnDep.insert(jLoop.getRegionIterArgs()[0]);
        llvm::DenseSet<Operation *> rawJInv;
        llvm::DenseSet<Value> ivDep{jLoop.getInductionVar()};
        llvm::DenseSet<Value> loadDep;
        for (Operation &jop : jLoop.getBody()->without_terminator()) {
          if (&jop == redOp)
            continue;
          bool anyOwn = llvm::any_of(jop.getOperands(), [&](Value v) {
            return localOwnDep.contains(v);
          });
          bool badJ =
              anyOwn || jop.getNumRegions() != 0 || jop.getNumResults() != 1;
          if (!badJ) {
            if (auto ld = dyn_cast<memref::LoadOp>(jop)) {
              auto ba = dyn_cast<BlockArgument>(ld.getMemref());
              if (!ba || ba.getOwner() != &fn.front() ||
                  writtenViews.contains(ld.getMemref()))
                badJ = true;
            } else if (!isMemoryEffectFree(&jop)) {
              badJ = true;
            }
          }
          Value res = jop.getNumResults() == 1 ? jop.getResult(0) : Value{};
          if (badJ) {
            for (Value r : jop.getResults())
              localOwnDep.insert(r);
            continue;
          }
          rawJInv.insert(&jop);
          if (llvm::any_of(jop.getOperands(),
                           [&](Value v) { return ivDep.contains(v); }))
            ivDep.insert(res);
          if (isa<memref::LoadOp>(jop) ||
              llvm::any_of(jop.getOperands(),
                           [&](Value v) { return loadDep.contains(v); }))
            loadDep.insert(res);
        }

        SmallVector<Value, 2> candBounds;
        llvm::DenseSet<Value> candSet;
        for (Operation &jop : jLoop.getBody()->without_terminator()) {
          if (!rawJInv.contains(&jop))
            continue;
          Value r = jop.getResult(0);
          if (!(r.getType().isF32() || r.getType().isSignlessInteger(32)) ||
              !ivDep.contains(r) || !loadDep.contains(r))
            continue;
          bool usedOutside = llvm::any_of(r.getUsers(), [&](Operation *u) {
            return !rawJInv.contains(u);
          });
          if (usedOutside) {
            candBounds.push_back(r);
            candSet.insert(r);
          }
        }
        if (!candBounds.empty()) {
          llvm::DenseSet<Operation *> cone;
          SmallVector<Value, 16> wl(candBounds.begin(), candBounds.end());
          while (!wl.empty()) {
            Value cur = wl.pop_back_val();
            Operation *def = cur.getDefiningOp();
            if (!def || !rawJInv.contains(def) || !cone.insert(def).second)
              continue;
            for (Value opr : def->getOperands())
              wl.push_back(opr);
          }
          bool coneClosed = true;
          for (Operation *cop : cone) {
            Value cr = cop->getResult(0);
            if (candSet.contains(cr))
              continue;
            for (Operation *u : cr.getUsers()) {
              if (!cone.contains(u)) {
                coneClosed = false;
                break;
              }
            }
            if (!coneClosed)
              break;
          }
          if (coneClosed) {
            SharedOwnerInvPlan::JPlan jp;
            jp.J = *jUb;
            jp.jInvOps = std::move(cone);
            jp.jBoundaryVals = std::move(candBounds);
            totalElems += G * jp.J * int64_t(jp.jBoundaryVals.size());
            plan.jPlans[jLoop.getOperation()] = std::move(jp);
          }
        }
      }
    }
    for (Value r : op.getResults())
      ownerDep.insert(r);
  }

  if (plan.jPlans.empty())
    return false;

  // Compute only the backward slice needed to prepare the invariant lane
  // values, or a cacheable scalar used in the owner. In particular a bounds
  // check on a private buffer belongs next to its store in the owner loop.
  llvm::DenseSet<Operation *> needed;
  SmallVector<Operation *> pending;
  auto require = [&](Value value) {
    auto *producer = value.getDefiningOp();
    if (producer && plan.gInvOps.contains(producer) && needed.insert(producer).second)
      pending.push_back(producer);
  };
  for (auto &[loop, fragment] : plan.jPlans)
    for (Operation *op : fragment.jInvOps)
      for (Value operand : op->getOperands())
        require(operand);
  for (Operation *op : plan.gInvOps)
    for (Value value : op->getResults())
      if ((value.getType().isF32() || value.getType().isSignlessInteger(32)) &&
          llvm::any_of(value.getUsers(), [&](Operation *use) {
            auto *outer = gLoop.getBody()->findAncestorOpInBlock(*use);
            return outer && !plan.gInvOps.contains(outer);
          }))
        require(value);
  while (!pending.empty())
    pending.pop_back_val()->walk([&](Operation *nested) {
      for (Value operand : nested->getOperands())
        require(operand);
    });
  plan.gInvOps = std::move(needed);

  llvm::DenseMap<Operation *, SmallVector<int64_t, 2>> gBoundIndices;
  for (Operation &op : gLoop.getBody()->without_terminator()) {
    if (!plan.gInvOps.contains(&op) ||
        isa<arith::ConstantOp, arith::ConstantIndexOp>(op))
      continue;
    for (auto [resIdx, r] : llvm::enumerate(op.getResults())) {
      bool usedByOwnerDep = false;
      for (Operation *u : r.getUsers()) {
        Operation *topU = u;
        while (topU && topU->getBlock() != gLoop.getBody())
          topU = topU->getParentOp();
        if (topU && plan.gInvOps.contains(topU))
          continue;
        if (topU && plan.jPlans.count(topU) &&
            plan.jPlans[topU].jInvOps.contains(u))
          continue;
        usedByOwnerDep = true;
        break;
      }
      if (usedByOwnerDep) {
        if (!(r.getType().isF32() || r.getType().isSignlessInteger(32)))
          return false;
        gBoundIndices[&op].push_back(int64_t(resIdx));
        totalElems += G;
      }
    }
  }

  if (totalElems <= 0 || totalElems > 16384)
    return false;

  Builder b(fn.getContext());
  gLoop->setAttr("cpu.owner_inv_g_loop", b.getI64IntegerAttr(G));
  for (Operation *topOp : plan.topInvOps)
    topOp->setAttr("cpu.owner_inv_top", b.getUnitAttr());
  for (Operation *gOp : plan.gInvOps) {
    gOp->setAttr("cpu.owner_inv_g", b.getUnitAttr());
    if (auto it = gBoundIndices.find(gOp); it != gBoundIndices.end())
      gOp->setAttr("cpu.owner_inv_g_boundary",
                   b.getDenseI64ArrayAttr(it->second));
  }
  for (auto &[jOp, jp] : plan.jPlans) {
    jOp->setAttr("cpu.owner_inv_j_loop", b.getI64IntegerAttr(jp.J));
    for (Operation *cop : jp.jInvOps)
      cop->setAttr("cpu.owner_inv_j", b.getUnitAttr());
    for (Value jv : jp.jBoundaryVals)
      if (Operation *def = jv.getDefiningOp())
        def->setAttr("cpu.owner_inv_j_boundary", b.getUnitAttr());
  }
  return true;
}

struct OwnerInvariantHoistPass
    : PassWrapper<OwnerInvariantHoistPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OwnerInvariantHoistPass)
  CallFacts facts;
  bool hasFacts = false;
  explicit OwnerInvariantHoistPass(const CallFacts *f) : hasFacts(f != nullptr) {
    if (f)
      facts = *f;
  }

  void runOnOperation() final {
    if (!hasFacts)
      return;
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.empty() || fn.front().empty())
        continue;
      Operation &task = fn.front().front();
      if (task.getName().getStringRef() != "cpu.owner_task")
        continue;
      computeAndMarkOwnerInvPlan(fn, task.getRegion(0).front().front(), facts);
    }
  }
};
} // namespace

void addOwnerInvariantHoistPass(OpPassManager &pm, const CallFacts *facts) {
  pm.addPass(std::make_unique<OwnerInvariantHoistPass>(facts));
}

} // namespace intentdsl::cpu
