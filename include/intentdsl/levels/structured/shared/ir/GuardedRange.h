#pragma once
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::shared {
// Magnitude bound for a normalized weighted sum with nonnegative weights
// no greater than one and at least one unit weight in a nonempty row.
double normalizedValueLimit(mlir::FloatType weight, mlir::FloatType accumulator,
                            mlir::FloatType output, int64_t count);
// Positive IEEE encodings are ordered by magnitude, with all NaN encodings
// above infinity. Round the cutoff down so the integer test cannot widen it.
int64_t normalizedMagnitudeBits(mlir::FloatType value, int64_t count,
                                mlir::FloatType output = {});
mlir::FloatType narrowestPublication(mlir::Operation &owners,
                                     mlir::FloatType value);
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

// A mask on just one product operand still evaluates zero times the other.
// Count exceptional values of that operand in a half-open prefix.
mlir::Value nonfiniteIncrement(mlir::OpBuilder &, mlir::Location,
                               mlir::Value operand, mlir::Type countType);
mlir::Value nonfiniteOutside(mlir::OpBuilder &, mlir::Location,
                             mlir::Value before, mlir::Value through,
                             mlir::Value total);
} // namespace intentdsl::shared
