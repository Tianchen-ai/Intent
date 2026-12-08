#pragma once

#include "StripProjection.h"

namespace intentdsl::block {
struct PrefixCarry {
  Operation *combine;
  Value term;
  bool observesOld;
  bool observesNext;
};

std::optional<PrefixCarry> matchPrefixCarry(scf::ForOp);
void stagePrefixPoints(scf::ForOp, PrefixCarry);
void populateStripPrefixes(RewritePatternSet &, StripProjection &, Value carry,
                           Value seed, PrefixCarry);
void proveDistinctMemberStores(func::FuncOp, Operation &space);
inline constexpr llvm::StringLiteral distinctMemberStore =
    "block.distinct_member_store";
} // namespace intentdsl::block
