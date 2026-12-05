#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl {
struct CopyViews {
  mlir::BlockArgument source, destination;
};

// A transpose traversal can reorder a complete rectangular read-to-write map.
// The row argument is the iteration coordinate for both accesses.
inline std::optional<CopyViews> transposedCopyViews(mlir::Operation *op) {
  using namespace mlir;
  auto fn = op->getParentOfType<func::FuncOp>();
  if (!fn || fn->hasAttr("kir.iteration") || fn->hasAttr("kir.owner_axis") ||
      !op->getNumOperands() || op->getNumRegions() != 1 ||
      !op->getRegion(0).hasOneBlock())
    return {};
  auto &body = op->getRegion(0).front();
  if (body.getNumArguments() != 1) return {};
  Operation *read = nullptr, *write = nullptr;
  for (Operation &inst : body.without_terminator()) {
    auto name = inst.getName().stripDialect();
    if (name == "read" && !read) read = &inst;
    else if (name == "write" && !write) write = &inst;
    else if (!inst.use_empty() || !isPure(&inst)) return {};
  }
  if (!read || !write || read->getNumOperands() != 2 || write->getNumOperands() != 3 ||
      read->getOperand(1) != body.getArgument(0) || write->getOperand(1) != read->getOperand(1) ||
      read->getOperand(0) != op->getOperand(0) || write->getOperand(2) != read->getResult(0))
    return {};
  auto axes = write->getAttrOfType<DenseI64ArrayAttr>("axes");
  auto src = dyn_cast<BlockArgument>(read->getOperand(0));
  auto dst = dyn_cast<BlockArgument>(write->getOperand(0));
  if (!axes || axes.asArrayRef() != ArrayRef<int64_t>({1, 0}) || !src || !dst ||
      src == dst || src.getOwner() != &fn.front() || dst.getOwner() != &fn.front() ||
      cast<MemRefType>(src.getType()).getRank() != 2 ||
      cast<MemRefType>(dst.getType()).getRank() != 2)
    return {};
  return CopyViews{src, dst};
}
inline bool rectangularCopy(mlir::Operation *op, bool projectViews = false) {
  auto views = transposedCopyViews(op);
  if (!views || !projectViews) return views.has_value();
  return llvm::all_of(views->source.getOwner()->getArguments(), [&](mlir::Value arg) {
    return arg == views->source || arg == views->destination ||
           !mlir::isa<mlir::MemRefType>(arg.getType());
  });
}
} // namespace intentdsl
