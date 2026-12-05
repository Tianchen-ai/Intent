#pragma once
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include <optional>

namespace intentdsl::block {
struct KeyedIteration {
  mlir::memref::LoadOp keys;
  mlir::Value bucket;
};

// A failed equality must preserve the original carry. Additional conjuncts
// remain in the replayed body, as do the original evaluation order and type.
inline std::optional<KeyedIteration> keyedIteration(mlir::scf::ForOp loop) {
  using namespace mlir;
  auto *body = loop.getBody();
  if (loop.getNumResults() != 1)
    return {};
  auto update = body->getTerminator()->getOperand(0).getDefiningOp<arith::SelectOp>();
  if (!update || update.getFalseValue() != loop.getRegionIterArgs().front() ||
      !llvm::all_of(body->without_terminator(), [](Operation &op) {
        return isa<memref::LoadOp>(op) || (!op.getNumRegions() && isMemoryEffectFree(&op));
      }))
    return {};
  auto find = [&](auto &&self, Value cond) -> std::optional<KeyedIteration> {
    if (auto both = cond.getDefiningOp<arith::AndIOp>()) {
      if (auto found = self(self, both.getLhs()))
        return found;
      return self(self, both.getRhs());
    }
    auto cmp = cond.getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::eq)
      return {};
    Value key = cmp.getLhs(), bucket = cmp.getRhs();
    if (loop.isDefinedOutsideOfLoop(key))
      std::swap(key, bucket);
    if (!loop.isDefinedOutsideOfLoop(bucket))
      return {};
    if (auto cast = key.getDefiningOp<arith::IndexCastOp>())
      key = cast.getIn();
    auto load = key.getDefiningOp<memref::LoadOp>();
    if (!load || load->getBlock() != body || load.getIndices().size() != 1 ||
        load.getIndices().front() != loop.getInductionVar())
      return {};
    return KeyedIteration{load, bucket};
  };
  return find(find, update.getCondition());
}
} // namespace intentdsl::block
