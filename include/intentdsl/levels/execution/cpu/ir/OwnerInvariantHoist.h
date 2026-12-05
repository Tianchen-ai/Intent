#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace intentdsl::cpu {

struct SharedOwnerInvPlan {
  struct JPlan {
    int64_t J = 0;
    llvm::DenseSet<mlir::Operation *> jInvOps;
    llvm::SmallVector<mlir::Value, 2> jBoundaryVals;
    llvm::DenseMap<mlir::Value, mlir::Value> jBufs;
  };
  mlir::scf::ForOp gLoop;
  int64_t G = 0;
  llvm::SmallVector<mlir::Operation *, 8> topInvOps;
  llvm::DenseSet<mlir::Operation *> gInvOps;
  llvm::SmallVector<mlir::Value, 8> gBoundaryVals;
  llvm::DenseMap<mlir::Value, mlir::Value> gBufs;
  llvm::DenseMap<mlir::Operation *, JPlan> jPlans;

  void allocateBuffers(
      llvm::function_ref<mlir::Value(mlir::Type, int64_t)> allocate) {
    for (auto value : gBoundaryVals)
      gBufs[value] = allocate(value.getType(), G);
    for (auto &entry : jPlans) {
      auto &plan = entry.second;
      for (auto value : plan.jBoundaryVals)
        plan.jBufs[value] = allocate(value.getType(), G * plan.J);
    }
  }
};

// Interpret the invariant cut at one inner SIMD loop. A producer outside
// the cut is skipped during preparation; a cached producer is restored
// from its boundary buffer (if live) during replay.
struct InnerInvariantPhase {
  const SharedOwnerInvPlan::JPlan *cut;
  bool preparing, replaying;
  InnerInvariantPhase(const SharedOwnerInvPlan &owner, mlir::scf::ForOp loop,
                      bool prepare, bool replay) {
    auto it = owner.jPlans.find(loop.getOperation());
    cut = it == owner.jPlans.end() ? nullptr : &it->second;
    preparing = prepare && cut;
    replaying = replay && cut;
  }
  bool skip(mlir::Operation *op) const {
    return preparing && !cut->jInvOps.contains(op);
  }
  bool restore(mlir::Operation *op) const {
    return replaying && cut->jInvOps.contains(op);
  }
};

bool readOwnerInvPlan(mlir::Block &srcBb, SharedOwnerInvPlan &out);

void addOwnerInvariantHoistPass(mlir::OpPassManager &pm,
                                const CallFacts *facts);

} // namespace intentdsl::cpu
