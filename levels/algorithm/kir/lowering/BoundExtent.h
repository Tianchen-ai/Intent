#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
namespace intentdsl::kir {
// Equal extents may occur several times in a bound signature. Execution
// vectors retain the occurrence of the axis within each view's ABI, including
// when binding has replaced two distinct symbols by the same integer.
inline bool sameLastMember(const llvm::json::Array &a, const llvm::json::Array &b) {
  return !a.empty() && !b.empty() && a.back() == b.back() &&
         llvm::count(a, a.back()) == llvm::count(b, b.back());
}
inline std::optional<int64_t> boundExtent(mlir::Value view, unsigned axis,
                                          const CallFacts *facts) {
  auto type = mlir::dyn_cast<mlir::MemRefType>(view.getType());
  if (!type || axis >= unsigned(type.getRank()))
    return {};
  if (!type.isDynamicDim(axis))
    return type.getDimSize(axis);
  auto arg = mlir::dyn_cast<mlir::BlockArgument>(view);
  if (!arg || !mlir::isa<mlir::func::FuncOp>(arg.getOwner()->getParentOp()))
    return {};
  auto *shape = facts ? facts->shapeOf(arg) : nullptr;
  return shape && axis < shape->size() ? (*shape)[axis].getAsInteger()
                                       : std::nullopt;
}
inline bool matchesExtent(mlir::Value upper, mlir::Value view, unsigned axis,
                          const CallFacts *facts) {
  auto *op = upper.getDefiningOp();
  if (!op)
    return false;
  if (op->getName().getStringRef() == "kir.dim")
    return op->getOperand(0) == view &&
           op->getAttrOfType<mlir::IntegerAttr>("axis").getInt() == axis;
  if (op->getName().getStringRef() != "kir.constant")
    return false;
  auto v = op->getAttrOfType<mlir::IntegerAttr>("value");
  return v && boundExtent(view, axis, facts) == v.getInt();
}
mlir::LogicalResult specializeShapes(mlir::func::FuncOp fn, const CallFacts *facts);
} // namespace intentdsl::kir
