#pragma once

#include "mlir/IR/PatternMatch.h"

namespace mlir {
class OpPassManager;
}

namespace intentdsl::cpu {
void populateNativeVectorUnroll(mlir::RewritePatternSet &, int64_t vectorBits);
void addNativeVectorLowering(mlir::OpPassManager &, int64_t vectorBits,
                             bool lowerRegisterStrips = false);
} // namespace intentdsl::cpu
