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
};

bool readOwnerInvPlan(mlir::Block &srcBb, SharedOwnerInvPlan &out);

void addOwnerInvariantHoistPass(mlir::OpPassManager &pm,
                                const CallFacts *facts);

} // namespace intentdsl::cpu
