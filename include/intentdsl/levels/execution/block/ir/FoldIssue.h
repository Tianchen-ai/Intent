#pragma once

#include <cstdint>

namespace intentdsl::block {
struct OwnerMachine;

struct FoldGeometry {
  int64_t lanes = 1;
  int64_t extent = 0;
};

struct FoldIssueUsage {
  int64_t depth = 0;
  int64_t operandBits = 32;
  int64_t shapedCarries = 0;
  bool sharedValueTokens = false;
};

bool foldIssueFits(const OwnerMachine &, int64_t span, FoldGeometry);
bool pairedFoldIssueFits(const OwnerMachine &, int64_t rows, int64_t span,
                         FoldIssueUsage);
} // namespace intentdsl::block
