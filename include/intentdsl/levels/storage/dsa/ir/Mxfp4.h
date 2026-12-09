#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"

namespace intentdsl::dsa {

inline mlir::Value decodeFp4(mlir::OpBuilder &b, mlir::Location loc,
                            mlir::Value packed, mlir::Value shift) {
  using namespace mlir;
  auto integer = [&](int32_t n) -> Value {
    return b.create<arith::ConstantIntOp>(loc, n, 32);
  };
  Value code = b.create<arith::ShRUIOp>(loc, packed, shift);
  Value sign = b.create<arith::AndIOp>(loc, code, integer(8));
  Value exp = b.create<arith::AndIOp>(loc,
      b.create<arith::ShRUIOp>(loc, code, integer(1)), integer(3));
  Value fraction = b.create<arith::AndIOp>(loc, code, integer(1));
  Value subnormal = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, exp, integer(0));
  Value exponent = b.create<arith::SubIOp>(loc, exp, integer(1));
  Value safe = b.create<arith::SelectOp>(loc, subnormal, integer(0), exponent);
  Value normal = b.create<arith::ShLIOp>(loc,
      b.create<arith::AddIOp>(loc, fraction, integer(2)), safe);
  Value doubled = b.create<arith::SelectOp>(loc, subnormal, fraction, normal);
  Value magnitude = b.create<arith::SIToFPOp>(loc, b.getF32Type(), doubled);
  Value negative = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, sign, integer(0));
  Value pos = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.5f));
  Value neg = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(-0.5f));
  return b.create<arith::MulFOp>(loc,
      b.create<arith::SelectOp>(loc, negative, neg, pos), magnitude);
}

inline mlir::Value decodeE8M0(mlir::OpBuilder &b, mlir::Location loc,
                             mlir::Value byte, int32_t bias, int32_t nan) {
  using namespace mlir;
  auto integer = [&](int32_t n) -> Value {
    return b.create<arith::ConstantIntOp>(loc, n, 32);
  };
  Value missing = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, byte, integer(nan));
  Value lowest = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, byte, integer(0));
  Value biased = b.create<arith::AddIOp>(loc, byte, integer(127 - bias));
  Value bits = b.create<arith::ShLIOp>(loc, biased, integer(23));
  Value finite = b.create<arith::SelectOp>(loc, lowest, integer(1 << (149 - bias)), bits);
  Value factor = b.create<arith::SelectOp>(loc, missing, integer(0x7fc00000), finite);
  return b.create<arith::BitcastOp>(loc, b.getF32Type(), factor);
}

} // namespace intentdsl::dsa
