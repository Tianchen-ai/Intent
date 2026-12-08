#pragma once

#include "StripProjection.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"

namespace intentdsl::block {
// Keep the operands required by each contraction as SSA uses while its
// producers are projected separately.
struct StripDotInputs {
  unsigned lhs, rhs;
};

void populateStripContractions(
    RewritePatternSet &, StripProjection &, Operation *operands,
    const DenseMap<Operation *, StripDotInputs> &scores,
    const DenseMap<Operation *, StripDotInputs> &updates, ValueRange carries,
    const Value &alpha, arith::FastMathFlags scaleFlags, bool ordered);
void orientSmallStripDots(OwnerTiles &);
} // namespace intentdsl::block
