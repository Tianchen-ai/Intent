#include "intentdsl/levels/structured/shared/ir/Moments.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

namespace intentdsl::shared {
using namespace mlir;

Moments mergeMoments(
    OpBuilder &b, Location loc, Moments left, Moments right,
    llvm::function_ref<Value(Value, Type)> like,
    llvm::function_ref<Value(Value, Value, Value)> select) {
  auto [an, am, av] = left;
  auto [bn, bm, bv] = right;
  Type count = an.getType(), floatRow = am.getType();
  Value n = b.create<arith::AddIOp>(loc, an, bn);
  Value divisor = b.create<arith::MaxSIOp>(
      loc, n, like(b.create<arith::ConstantIntOp>(loc, 1, 32), count));
  Value fraction = b.create<arith::DivFOp>(
      loc, b.create<arith::SIToFPOp>(loc, floatRow, bn),
      b.create<arith::SIToFPOp>(loc, floatRow, divisor));
  Value delta = b.create<arith::SubFOp>(loc, bm, am);
  Value correction = b.create<arith::MulFOp>(loc, delta, fraction);
  Value central = b.create<arith::MulFOp>(
      loc, delta, b.create<arith::SIToFPOp>(loc, floatRow, an));
  auto add = [&](Value x, Value y) -> Value {
    return b.create<arith::AddFOp>(loc, x, y);
  };
  Value spread = add(add(av, bv), b.create<arith::MulFOp>(loc, central, correction));
  Value zero = like(b.create<arith::ConstantIntOp>(loc, 0, 32), count);
  Value leftEmpty = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, an, zero);
  Value rightEmpty = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, bn, zero);
  return {n, select(leftEmpty, bm, select(rightEmpty, am, add(am, correction))),
          select(leftEmpty, bv, select(rightEmpty, av, spread))};
}
} // namespace intentdsl::shared
