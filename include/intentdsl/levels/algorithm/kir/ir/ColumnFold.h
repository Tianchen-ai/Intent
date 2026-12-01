#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"

namespace intentdsl::kir {
struct ColumnFold {
  int64_t rows, columns, matrixBytes = 0, rowBytes = 0, columnBytes = 0;
  int64_t matrixReads = 0, narrowestMatrixElement = INT64_MAX;

  double readBytes(int64_t partitions, int64_t columnGroups) const {
    return double(columns) * rows * matrixBytes +
           double(columnGroups) * rows * rowBytes +
           double(columns) * partitions * columnBytes;
  }
  double partialBytes(int64_t partitions) const {
    return partitions > 1 ? double(partitions) * columns * sizeof(float) : 0.;
  }
  void record(compilerinfra::CostEstimate &cost, int64_t partitions) const {
    cost.terms["partial_buffer_bytes"] = {partialBytes(partitions), "B"};
    cost.terms["reduction_partitions"] = {double(partitions), "count"};
  }
};
std::optional<ColumnFold> columnFold(mlir::Operation &, const CallFacts &);
} // namespace intentdsl::kir
