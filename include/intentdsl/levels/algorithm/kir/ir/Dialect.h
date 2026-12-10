#pragma once
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"

namespace mlir::OpTrait {
template <typename T> class IsCanonicalKIR : public TraitBase<T, IsCanonicalKIR> {};
template <typename T> class IsKIROwner : public TraitBase<T, IsKIROwner> {};
}

#include "intentdsl/levels/algorithm/kir/Dialect.h.inc"
