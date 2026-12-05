#pragma once
#include "intentdsl/levels/execution/block/ir/Contraction.h"
namespace intentdsl::block {
llvm::Error bindCudaProfile(compilerinfra::TargetProfile &,
                            const llvm::json::Object &options);
std::shared_ptr<MatrixTarget>
cudaMatrixTarget(llvm::StringRef unit, const llvm::json::Object &options,
                 MatrixTarget::ScaledAccess, bool nativeMX, bool mixedMX);
void legalizeBlockMath(mlir::OpPassManager &, kir::MathTarget,
                       const compilerinfra::TargetProfile &);
} // namespace intentdsl::block
