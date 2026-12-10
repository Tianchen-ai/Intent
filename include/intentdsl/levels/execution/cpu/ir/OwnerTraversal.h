#pragma once
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
namespace intentdsl::cpu {
// Consecutive owners may visit one input interval even when the author's
// innermost owner is a split of that interval. Writes remain owner-local.
struct OwnerReuse {
  unsigned axis;
  int64_t group, extent;
  double readBytes;
  mlir::Value quotient;
  bool repeatable;
  bool disjointPublications;
  bool supports(int64_t lanes, int64_t grain) const {
    if (lanes < 1 || grain % lanes)
      return false;
    if (extent % lanes == 0)
      return group % lanes == 0;
    // Shift the last packet inward. Both packets touching the overlap must
    // belong to one host task, even across consecutive planes.
    return repeatable && !quotient && extent >= lanes &&
           extent <= INT64_MAX - (lanes - 1) && grain / 2 >= lanes &&
           llvm::divideCeil(extent, lanes) * lanes % grain == 0;
  }
};
std::optional<OwnerReuse> sharedInterval(mlir::Operation *, const CallFacts &,
                                         const RowMachine &);
bool invariantOwnerValue(mlir::Value, mlir::Operation &, const OwnerReuse &);
mlir::FailureOr<llvm::DenseSet<mlir::Operation *>>
commonOwnerOperations(mlir::Operation &, const OwnerReuse &);
mlir::LogicalResult markCommonOwnerOperations(mlir::Operation &,
                                              const OwnerReuse *);
llvm::SmallVector<unsigned> ownerRadices(mlir::Operation &);
} // namespace intentdsl::cpu
