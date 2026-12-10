#pragma once

#include "MatrixTransfers.h"

namespace intentdsl::block {
struct MatrixOutput {
  Value row, column, validRow, validColumn;
  SmallVector<Value, 3> prefix;
  Value routeWidth;
  bool directTransfer = true;
  bool fullTile = false;
};

LogicalResult lowerMatrixEpilogue(Tiles &, MatrixAccess &, const MatrixTarget &,
                                 Value accumulator, const MatrixOutput &);
} // namespace intentdsl::block
