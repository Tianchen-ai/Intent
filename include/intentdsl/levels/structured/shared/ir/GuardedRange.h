#pragma once
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::shared {
struct OwnerGuardBound {
  mlir::Value value;
  bool inclusive = false;
  bool operator==(const OwnerGuardBound &other) const {
    return value == other.value && inclusive == other.inclusive;
  }
};
struct OwnerGuardRange {
  OwnerGuardBound lower, upper;
  bool operator==(const OwnerGuardRange &other) const {
    return lower == other.lower && upper == other.upper;
  }
};
using GuardedTerm = mlir::Value (*)(mlir::Value, mlir::Operation *, mlir::scf::ForOp);
using LoopPredicate = bool (*)(mlir::scf::ForOp);

llvm::SmallVector<mlir::Value> iterationGuards(mlir::scf::ForOp, GuardedTerm);
OwnerGuardRange guardedPredicateRange(mlir::Value, mlir::scf::ForOp);
OwnerGuardRange guardedOwnerRange(mlir::scf::ForOp, GuardedTerm = nullptr,
                                 LoopPredicate online = nullptr);
std::pair<mlir::Value, mlir::Value>
clampOwnerRange(mlir::OpBuilder &, mlir::Location, mlir::Value lower,
                mlir::Value upper, OwnerGuardRange);
void clampGuardedOwnerRanges(mlir::Operation &, GuardedTerm = nullptr,
                             LoopPredicate online = nullptr,
                             LoopPredicate deferred = nullptr);
} // namespace intentdsl::shared
