#pragma once

#include "mlir/Analysis/DataFlowFramework.h"

namespace intentdsl::shared {

// Each query describes the source SSA value across owners of one program.
class OwnerUniformity {
public:
  enum class ResultVariation { Infer, Uniform, Varying };
  using ClassifyResult = ResultVariation (*)(mlir::Operation *);

  explicit OwnerUniformity(mlir::Operation &space,
                           ClassifyResult classify = nullptr);
  mlir::LogicalResult run();
  bool varies(mlir::Value value) const;

private:
  mlir::Operation &space;
  mlir::DataFlowSolver solver;
};

} // namespace intentdsl::shared
