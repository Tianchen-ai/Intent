#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"

namespace intentdsl::kir {
inline mlir::Value emitPhilox(
    mlir::OpBuilder &b, mlir::Location loc, mlir::Value seed, mlir::Value idx,
    bool returnBits,
    llvm::function_ref<mlir::Value(mlir::Value, mlir::Value, mlir::Value)> choose,
    bool wideningMultiply = false) {
  using namespace mlir;
  // Philox4x32-10: four consecutive logical indices share a counter block.
  auto word = [&](uint32_t v) -> Value {
    return b.create<arith::ConstantIntOp>(loc, v, 32);
  };
  auto shift64 = [&](Value x, unsigned s) -> Value {
    return b.create<arith::ShRUIOp>(
        loc, x, b.create<arith::ConstantIntOp>(loc, s, 64));
  };
  auto low = [&](Value x) -> Value {
    return b.create<arith::TruncIOp>(loc, b.getI32Type(), x);
  };
  Value ctr = shift64(idx, 2);
  Value x = low(ctr), y = low(shift64(ctr, 32)), z = word(0), w = word(0),
        k0 = low(seed), k1 = low(shift64(seed, 32));
  for (unsigned round = 0; round < 10; ++round) {
    auto product = [&](Value n, uint32_t m) -> std::pair<Value, Value> {
      if (wideningMultiply) {
        // x86 can compute both halves with a widening unsigned multiply.
        Value wide = b.create<arith::ExtUIOp>(loc, b.getI64Type(), n);
        Value factor = b.create<arith::ConstantIntOp>(loc, m, 64);
        Value full = b.create<arith::MulIOp>(loc, wide, factor);
        return {low(shift64(full, 32)), low(full)};
      }
      // Keep the high half exact on scalar ALUs with narrow multipliers.
      auto hi = [&](Value v) -> Value {
        return b.create<arith::ShRUIOp>(loc, v, word(16));
      };
      auto lo = [&](Value v) -> Value {
        return b.create<arith::AndIOp>(loc, v, word(65535));
      };
      auto mul = [&](Value a, uint32_t c) -> Value {
        return b.create<arith::MulIOp>(loc, a, word(c));
      };
      auto add = [&](Value a, Value c) -> Value {
        return b.create<arith::AddIOp>(loc, a, c);
      };
      Value a = hi(n), d = lo(n);
      Value cross = add(mul(a, m & 65535), hi(mul(d, m & 65535)));
      Value high = add(add(mul(a, m >> 16), hi(cross)),
                       hi(add(lo(cross), mul(d, m >> 16))));
      return {high, mul(n, m)};
    };
    auto left = product(x, 0xd2511f53), right = product(z, 0xcd9e8d57);
    x = b.create<arith::XOrIOp>(loc, right.first,
                                b.create<arith::XOrIOp>(loc, y, k0));
    z = b.create<arith::XOrIOp>(loc, left.first,
                                b.create<arith::XOrIOp>(loc, w, k1));
    y = right.second;
    w = left.second;
    k0 = b.create<arith::AddIOp>(loc, k0, word(0x9e3779b9));
    k1 = b.create<arith::AddIOp>(loc, k1, word(0xbb67ae85));
  }
  auto bit = [&](uint32_t m) -> Value {
    return b.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ne,
        b.create<arith::AndIOp>(loc, low(idx), word(m)), word(0));
  };
  Value odd = bit(1),
        bits = choose(bit(2), choose(odd, w, z), choose(odd, y, x));
  if (returnBits)
    return bits;
  Value mant = b.create<arith::ShRUIOp>(loc, bits, word(8));
  return b.create<arith::MulFOp>(
      loc, b.create<arith::SIToFPOp>(loc, b.getF32Type(), mant),
      b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0x1p-24f)));
}
} // namespace intentdsl::kir
