#pragma once

#include "BoundExtent.h"
#include "OwnerAssembly.h"

namespace intentdsl::kir {

struct OwnerDomain {
  struct Axis {
    mlir::Value base;
    int64_t dimension;
  };

  llvm::SmallVector<Axis> axes;
  llvm::SmallVector<Forall> parallel;
  llvm::SmallDenseSet<mlir::Operation *> slicePublications;
  view_store tiledStore;
  llvm::SmallVector<unsigned> freeAxes;
  bool serial = false;
  bool bucketFirst = false;
};

mlir::FailureOr<OwnerDomain> analyzeOwnerDomain(mlir::func::FuncOp fn, Forall root,
                                              bool block, const CallFacts *facts);
bool independentBuckets(mlir::func::FuncOp fn, mlir::Operation &store,
                        const CallFacts *facts);
bool consumedBeforeStore(mlir::Operation &load, const CallFacts *facts);

} // namespace intentdsl::kir
