#pragma once
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::kir {
// After the enclosing kernel admits reassociation, a local combine can
// still restrict it. A projected sum only needs the reassoc permission.
inline bool permitsReassociatedCombine(mlir::Operation *op) {
  return op && !op->hasAttr("denormal-fp-math") &&
         (!op->hasAttr("fastmath") ||
          hasFastMath(op, mlir::arith::FastMathFlags::reassoc));
}

// A reduction may contain unused intermediate calculations. Only discard
// them when the returned value is the binary map and no other effect survives.
inline mlir::Operation *binaryCombine(mlir::Block &body, llvm::StringRef opcode = {}) {
  if (body.getNumArguments() != 2 || body.back().getNumOperands() != 1)
    return nullptr;
  auto *op = body.back().getOperand(0).getDefiningOp();
  if (!op || op->getBlock() != &body || op->getName().getStringRef() != "kir.map" ||
      !llvm::equal(op->getOperands(), body.getArguments()) ||
      (!opcode.empty() && op->getAttrOfType<mlir::StringAttr>("opcode") != opcode))
    return nullptr;
  for (auto &other : body.without_terminator())
    if (&other != op && (other.getNumRegions() || !mlir::isPure(&other)))
      return nullptr;
  return op;
}
} // namespace intentdsl::kir
