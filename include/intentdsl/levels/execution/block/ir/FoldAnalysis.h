#pragma once

#include "intentdsl/levels/execution/block/ir/FoldAccess.h"
#include "intentdsl/levels/execution/block/ir/FoldIssue.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace intentdsl::block {
struct FoldCarry {
  mlir::Operation *combiner;
  mlir::Value term;
};

struct FoldLoop {
  mlir::scf::ForOp loop;
  llvm::SmallVector<FoldCarry> carries;
  llvm::SmallPtrSet<mlir::Operation *, 16> live;
};

std::optional<FoldLoop> analyzeFold(mlir::scf::ForOp, bool paired);
FoldGeometry foldGeometry(mlir::Operation &, const CallFacts &);
bool hasParallelFold(mlir::Operation *, const compilerinfra::TargetProfile &,
                     int64_t span, bool paired = false);

struct TileDot {
  mlir::Value rows, tokens;
};
struct TileAccumulate {
  mlir::Value values, weights;
};
std::optional<TileDot> tileDot(kir::OwnerLaneSum, mlir::scf::ForOp);
std::optional<TileAccumulate> tileAccumulate(mlir::Value, mlir::scf::ForOp);
std::optional<unsigned> issueAxis(mlir::Operation *,
                                  const compilerinfra::TargetProfile &,
                                  int64_t rows, int64_t span);

bool hasReassociativeNormalization(mlir::Operation &);
void partitionOwnerFolds(mlir::Operation *, unsigned, int64_t rows, int64_t span);
} // namespace intentdsl::block
