#pragma once

#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/algorithm/kir/Ops.h.inc"

namespace intentdsl::kir {
mlir::Value matchMomentSamples(mlir::Operation *fold, mlir::ArrayAttr &names,
                               mlir::Operation **difference = nullptr);
std::optional<int64_t> ownerSliceWidth(mlir::Value slice, mlir::Value owner);
}
