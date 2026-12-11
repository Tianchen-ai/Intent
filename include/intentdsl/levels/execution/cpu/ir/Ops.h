#pragma once

#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/cpu/Ops.h.inc"
