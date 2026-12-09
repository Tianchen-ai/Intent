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
// The full panel intersects all owner ranges. The scalar fringe uses the
// complementary half-open range and the corresponding row of each tile carry.
template <class Index, class Ops, class Bind, class Lookup, class Tiles,
          class Fringe>
mlir::LogicalResult lowerFoldProducts(kir::FoldProducts &p, int64_t owners,
                                      int64_t width, Index zero, Index step,
                                      Ops &ops, Bind bind, Lookup lookup,
                                      Tiles tiles, Fringe fringe) {
  std::optional<Index> bound;
  for (int64_t lane = 0; lane < owners; ++lane) {
    bind(lane);
    if (p.monotoneBound && lane != (p.prefix ? 0 : owners - 1))
      continue;
    auto value = lookup(lane, p.prefix ? p.loop.getUpperBound()
                                       : p.loop.getLowerBound());
    if (mlir::failed(value))
      return mlir::failure();
    bound = !bound     ? *value
            : p.prefix ? ops.min(*value, *bound)
                       : ops.max(*value, *bound);
  }
  if (!bound)
    return mlir::failure();
  if (!p.prefix)
    *bound = ops.add(*bound, ops.index(width - 1));
  auto split = ops.clamp(ops.tileProduct(ops.div(*bound, step), step, width),
                         zero, p.steps);
  if (mlir::failed(tiles(p.prefix ? zero : split,
                         p.prefix ? split : ops.upper(p.steps))))
    return mlir::failure();
  return fringe(split);
}

template <class Lookup, class Extract, class Emit>
mlir::LogicalResult emitFoldFringe(kir::FoldProducts &p, mlir::Value split,
                                   Lookup lookup, Extract extract, Emit emit) {
  auto *fold = p.loop.getOperation();
  if (mlir::failed(emit(nullptr, fold, nullptr)))
    return mlir::failure();
  FoldRemainder fringe{p.prefix ? split : lookup(p.loop.getLowerBound()),
                       p.prefix ? lookup(p.loop.getUpperBound()) : split,
                       {}};
  for (auto [n, carry] : llvm::enumerate(p.loop.getInitArgs()))
    fringe.initial.push_back(extract(n, carry));
  auto *epilogue = fold->getNextNode();
  if (mlir::failed(emit(fold, epilogue, &fringe)))
    return mlir::failure();
  return epilogue ? emit(epilogue, nullptr, nullptr) : mlir::success();
}
} // namespace intentdsl::cpu
