#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Permutation.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
namespace intentdsl::cpu {
using intentdsl::rectangularCopy;
// The destination is a captured SSA operand of the transposed write. Read it
// from earlier task IR as well as from its materialized transpose_tile.
inline std::optional<unsigned> transposeDestination(mlir::Operation &task) {
  if (auto dst = task.getAttrOfType<mlir::IntegerAttr>("cpu.transpose_dst")) {
    if (dst.getInt() < 0 || uint64_t(dst.getInt()) >= task.getNumOperands()) return {};
    return unsigned(dst.getInt());
  }
  auto &body = task.getRegion(0).front();
  std::optional<unsigned> result;
  task.walk([&](mlir::Operation *op) {
    auto name = op->getName().stripDialect();
    mlir::Value value;
    if (name == "transpose_tile") value = op->getOperand(1);
    else if ((name == "write" || name == "write_panel") && op->hasAttr("axes"))
      value = op->getOperand(0);
    if (auto arg = mlir::dyn_cast_if_present<mlir::BlockArgument>(value);
        arg && arg.getOwner() == &body && arg.getArgNumber())
      result = arg.getArgNumber() - 1;
  });
  return result;
}
inline mlir::DictionaryAttr partition(mlir::Builder &b, llvm::StringRef walk,
                                      mlir::ArrayAttr rows) {
  return b.getDictionaryAttr(
      {b.getNamedAttr("walk", b.getStringAttr(walk)),
       b.getNamedAttr("rows", rows),
       b.getNamedAttr("tile", b.getI64IntegerAttr(walk == "tile" ? 32 : 1))});
}
} // namespace intentdsl::cpu
