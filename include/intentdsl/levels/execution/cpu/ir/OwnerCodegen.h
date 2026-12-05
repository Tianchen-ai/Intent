#pragma once
#include "intentdsl/levels/execution/cpu/ir/FoldProducts.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerInvariantHoist.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

namespace intentdsl::cpu {
// A group-invariant prepass computes the cut; its replay uses only the
// remaining instructions. Scalar constants can be rematerialized in either.
inline auto ownerInstructions(mlir::Block &body, const SharedOwnerInvPlan &plan,
                              bool prepare, bool replay, bool terminator,
                              mlir::Operation *first = nullptr,
                              mlir::Operation *stop = nullptr) {
  auto begin = first ? first->getIterator() : body.begin();
  auto end = stop         ? stop->getIterator()
             : terminator ? body.end()
                          : body.getTerminator()->getIterator();
  bool grouped = plan.gLoop && &body == &plan.gLoop->getRegion(0).front();
  return llvm::make_filter_range(
      llvm::make_range(begin, end), [=, &plan](mlir::Operation &op) {
        if (!grouped)
          return true;
        if (prepare)
          return !mlir::isa<mlir::scf::YieldOp>(op) &&
                 (plan.gInvOps.contains(&op) || plan.jPlans.count(&op));
        return !replay || !plan.gInvOps.contains(&op) ||
               mlir::isa<mlir::arith::ConstantOp>(op);
      });
}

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

// Divide [lo, hi) into full vectors and a scalar tail. The native writer
// spells index math and decides whether the reduction needs the active mask.
template <class Index, class Ops, class Compare>
Index vectorEnd(Ops &ops, Index lo, Index hi, Index zero, Index width,
                bool exact, bool needMask, Compare compare, Index &active) {
  if (exact && !needMask)
    return hi;
  auto span = ops.sub(hi, lo);
  active = compare(span, width);
  if (exact)
    return hi;
  auto aligned = ops.mul(ops.div(span, width), width);
  return ops.add(lo, ops.select(active, aligned, zero));
}

// A vector strip contributes to the original scalar carry only after its
// horizontal reduction. The scalar remainder must start from that value.
inline bool finishVectorLoop(bool precompute, bool reduction, bool fullVectors,
                             llvm::function_ref<void()> mergeLanes,
                             llvm::function_ref<bool()> scalarRemainder,
                             llvm::function_ref<void()> publishCarry) {
  if (precompute)
    return true;
  if (reduction)
    mergeLanes();
  if (!fullVectors && !scalarRemainder())
    return false;
  if (reduction)
    publishCarry();
  return true;
}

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
