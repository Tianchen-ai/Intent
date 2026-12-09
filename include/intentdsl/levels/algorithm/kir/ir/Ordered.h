#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
namespace intentdsl::kir {
// The same buffer access ops can target a score cache or an ordinary private
// allocation. Only the latter is already present at the formed boundary.
inline mlir::Value privateStorage(mlir::Operation &op) {
  auto name = op.getName().getStringRef();
  if (name != "cpu.buffer_load" && name != "cpu.buffer_store" &&
      name != "memref.load" && name != "memref.store")
    return {};
  auto v = op.getOperand(name == "cpu.buffer_store" || name == "memref.store"
                             ? 1 : 0);
  auto *alloc = v.getDefiningOp();
  return alloc && alloc->getName().getStringRef() == "memref.alloca" ? v : mlir::Value{};
}
bool orderedOwners(mlir::func::FuncOp);
mlir::LogicalResult verifyOwners(mlir::func::FuncOp, llvm::StringRef dialect);
mlir::LogicalResult verifyOwnerBody(mlir::func::FuncOp, mlir::Operation &,
                                    llvm::StringRef);
int64_t ownerCount(mlir::Operation *, const CallFacts &);
mlir::LogicalResult verifyProjectedOwners(mlir::Operation &, const CallFacts &);
// The extent identity survives dtype conversions and scf loop carries.
std::optional<std::pair<mlir::BlockArgument, unsigned>> memberAxis(mlir::Value);
int64_t memberExtent(mlir::func::FuncOp, mlir::Value,
                     llvm::StringRef shapeAttr);
} // namespace intentdsl::kir
