#pragma once

#include "mlir/Analysis/DataFlowFramework.h"

namespace intentdsl::block {

// Each query describes the source SSA value across owners of one program.
class OwnerUniformity {
public:
  explicit OwnerUniformity(mlir::Operation &space);
  mlir::LogicalResult run();
  bool varies(mlir::Value value) const;

private:
  mlir::Operation &space;
  mlir::DataFlowSolver solver;
};

} // namespace intentdsl::block
