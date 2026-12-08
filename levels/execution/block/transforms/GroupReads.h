#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::block {
struct OwnerMachine;
struct PanelRead {
  mlir::Value view;
  llvm::SmallVector<mlir::Value> coords;
  int64_t panelAxis, sliceAxis, sliceWidth, offset;
};
std::optional<PanelRead> panelRead(mlir::Operation &, mlir::scf::ForOp,
                                  unsigned width, bool unrolled);
bool readOnlyInLoop(mlir::Value, mlir::scf::ForOp);
void prepareOwnerLoops(mlir::Operation &, const OwnerMachine &, unsigned group);
} // namespace intentdsl::block
