#pragma once
#include "compilerinfra/Terminal.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/StringExtras.h"

namespace CI_UNIT_NAMESPACE {
// tl.div_rn and tl.sqrt_rn accept fp32. Libdevice overloads both for fp64.
inline std::string roundedMath(const compilerinfra::LocalOpView &v,
                               llvm::StringRef op, llvm::StringRef sep = ",") {
  auto prefix = mlir::getElementTypeOrSelf(v.resultType(0)).isF64()
                    ? "libdevice."
                    : "tl.";
  return (prefix + op + "_rn(" + llvm::join(v.operands(), sep) + ")").str();
}
} // namespace CI_UNIT_NAMESPACE
