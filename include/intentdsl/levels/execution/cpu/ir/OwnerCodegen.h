#pragma once
#include "intentdsl/levels/execution/cpu/ir/FoldProducts.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

namespace intentdsl::cpu {
struct OwnerAtomicAccess {
  mlir::Value base;
  mlir::OperandRange indices, data;
  llvm::StringRef kind;
  mlir::Attribute ordering;
  explicit OwnerAtomicAccess(mlir::Operation &op)
      : base(op.getOperand(0)),
        indices(op.getOperands().slice(
            1, mlir::cast<mlir::MemRefType>(base.getType()).getRank())),
        data(op.getOperands().drop_front(1 + indices.size())),
        kind(op.getAttrOfType<mlir::StringAttr>("kind").getValue()),
        ordering(op.getAttr("ordering")) {}
};

// The body is shared only when the CPU effect check succeeded and each free
// SSA operand has the same physical representation in all active owners.
bool uniformOwnerInputs(mlir::Operation &,
                        llvm::function_ref<bool(mlir::Value)> same);

// Seed remaining iterations after a separately lowered contraction slice.
struct FoldRemainder {
  mlir::Value lower, upper;
  llvm::SmallVector<mlir::Value> initial;
};
} // namespace intentdsl::cpu
