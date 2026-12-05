#pragma once
#include "intentdsl/levels/execution/block/ir/MatrixAccess.h"
namespace intentdsl::block {
mlir::LogicalResult planMatrixPanels(mlir::func::FuncOp, const MatrixTarget &);
mlir::LogicalResult verifyScaleDispatch(mlir::func::FuncOp,
                                        const compilerinfra::TargetProfile &,
                                        llvm::StringRef);
}
