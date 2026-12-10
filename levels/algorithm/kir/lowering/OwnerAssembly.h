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

// CPU still consumes its existing owner and panel forms until its target
// conversion is installed. The block path produces typed KIR here.
template <typename Op>
mlir::Operation *createOwnerOp(
    mlir::OpBuilder &builder, bool legacyCpu, mlir::Location loc,
    mlir::TypeRange results = {}, mlir::ValueRange operands = {},
    llvm::ArrayRef<mlir::NamedAttribute> attrs = {}) {
  if (!legacyCpu)
    return builder.create<Op>(loc, results, operands, attrs).getOperation();
  mlir::OperationState state(
      loc, ("cpu." + Op::getOperationName().drop_front(4)).str());
  state.addTypes(results);
  state.addOperands(operands);
  state.addAttributes(attrs);
  if constexpr (Op::template hasTrait<mlir::OpTrait::OneRegion>())
    state.addRegion();
  return builder.create(state);
}
} // namespace intentdsl::kir
