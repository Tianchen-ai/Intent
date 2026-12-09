#pragma once
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

namespace intentdsl::cpu {
// Each divergent owner has its own loop state. Bind all block arguments
// before evaluating the body and publish results in source carry order.
template <class Init, class Open, class Bind, class Emit, class Finish>
mlir::LogicalResult lowerOwnerWhile(mlir::scf::WhileOp loop, mlir::OpBuilder &b,
                                    int64_t first, int64_t count, Init init,
                                    Open open, Bind bind, Emit emit,
                                    Finish finish) {
  auto &source = loop.getAfter().front();
  for (auto lane = first; lane < first + count; ++lane) {
    auto frame = init(loop.getInits(), lane);
    auto &body = open(frame);
    {
      mlir::OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&body);
      for (auto [i, arg] : llvm::enumerate(source.getArguments()))
        bind(frame, lane, i, arg);
      if (mlir::failed(emit(frame, source, lane)))
        return mlir::failure();
    }
    for (auto [i, result] : llvm::enumerate(loop.getResults()))
      finish(frame, lane, i, result);
  }
  return mlir::success();
}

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
