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
void stagePrefixPoints(scf::ForOp, PrefixCarry, Value carriedView,
                       bool hoistExtraReads = true);
void populateStripPrefixes(RewritePatternSet &, StripProjection &, Value carry,
                           Value seed, PrefixCarry);
void populateSortedPrefix(RewritePatternSet &, StripProjection &, Value carry,
                           Value seed, PrefixCarry);
void useNativeHistograms(scf::ForOp);
void proveDistinctMemberStores(func::FuncOp, Operation &space,
                               const CallFacts *facts = nullptr);
bool hasSortablePrefix(scf::ForOp);
bool hasPairwisePrefix(scf::ForOp);
bool canKeepPrefixInMemory(scf::ForOp, Operation &space);
bool isMemoryPrefix(scf::ForOp);
void writeMemoryPrefix(StripProjection &);
bool hasUnitIndexedCounts(scf::ForOp);
inline constexpr llvm::StringLiteral distinctMemberStore =
    "block.distinct_member_store";
inline constexpr llvm::StringLiteral inBoundsPrefixKey =
    "block.in_bounds_prefix_key";
} // namespace intentdsl::block
