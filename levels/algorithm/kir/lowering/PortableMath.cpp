#include "PortableMath.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include <cmath>

namespace intentdsl::kir {
using namespace mlir;
namespace {
// Work in binary64 to retain guard bits through range reduction and
// cancellation. Each primitive below is a real SSA instruction and can be tiled
// independently.
struct Expansion {
  OpBuilder b;
  Location l;
  explicit Expansion(Operation *op) : b(op), l(op->getLoc()) {}
  Value c(double v) {
    return b.create<arith::ConstantOp>(l, b.getF64FloatAttr(v));
  }
  Value ci(int64_t v) { return b.create<arith::ConstantIntOp>(l, v, 64); }
  Value wide(Value x) { return b.create<arith::ExtFOp>(l, b.getF64Type(), x); }
  Value narrow(Value x) {
    return b.create<arith::TruncFOp>(l, b.getF32Type(), x);
  }
  Value add(Value x, Value y) { return b.create<arith::AddFOp>(l, x, y); }
  Value sub(Value x, Value y) { return b.create<arith::SubFOp>(l, x, y); }
  Value mul(Value x, Value y) { return b.create<arith::MulFOp>(l, x, y); }
  Value div(Value x, Value y) { return b.create<arith::DivFOp>(l, x, y); }
  Value neg(Value x) { return b.create<arith::NegFOp>(l, x); }
  Value abs(Value x) { return b.create<math::AbsFOp>(l, x); }
  Value exp(Value x) { return b.create<math::ExpOp>(l, x); }
  Value log(Value x) { return b.create<math::LogOp>(l, x); }
  Value floor(Value x) { return b.create<math::FloorOp>(l, x); }
  Value sqrt(Value x) { return b.create<math::SqrtOp>(l, x); }
  Value lt(Value x, Value y) {
    return b.create<arith::CmpFOp>(l, arith::CmpFPredicate::OLT, x, y);
  }
  Value eq(Value x, Value y) {
    return b.create<arith::CmpFOp>(l, arith::CmpFPredicate::OEQ, x, y);
  }
  Value pick(Value p, Value t, Value f) {
    return b.create<arith::SelectOp>(l, p, t, f);
  }
  Value sign(Value x) {
    auto bits = b.create<arith::BitcastOp>(l, b.getI64Type(), x);
    return b.create<arith::CmpIOp>(l, arith::CmpIPredicate::slt, bits, ci(0));
  }
  Value withSign(Value magnitude, Value x) {
    return pick(sign(x), neg(magnitude), magnitude);
  }
  Value roundEven32(Value x) {
    // All binary32 values at or above 2^23 in magnitude are integral.
    // Guard the conversion itself so infinity and NaN cannot reach fptosi.
    auto fp = [&](float v) -> Value {
      return b.create<arith::ConstantOp>(l, b.getF32FloatAttr(v));
    };
    auto word = [&](int32_t v) -> Value {
      return b.create<arith::ConstantIntOp>(l, v, 32);
    };
    auto i32 = b.getI32Type();
    Value magnitude = abs(x), small = lt(magnitude, fp(0x1p23f));
    Value safe = pick(small, magnitude, fp(0));
    Value whole = b.create<arith::FPToSIOp>(l, i32, safe);
    Value fraction =
        sub(safe, b.create<arith::SIToFPOp>(l, x.getType(), whole));
    Value half = fp(0.5f);
    Value odd = b.create<arith::AndIOp>(l, whole, word(1));
    Value inc = pick(eq(fraction, half), odd,
                     pick(lt(half, fraction), word(1), word(0)));
    Value rounded = b.create<arith::SIToFPOp>(
        l, x.getType(), b.create<arith::AddIOp>(l, whole, inc));
    Value bits = b.create<arith::BitcastOp>(l, i32, x);
    Value negative =
        b.create<arith::CmpIOp>(l, arith::CmpIPredicate::slt, bits, word(0));
    return pick(small, pick(negative, neg(rounded), rounded), x);
  }
  Value atanUnit(Value u) {
    // tan(pi/8) bisects [0,pi/4]. The alternating series then has
    // |z| <= sqrt(2)-1, with remainder below |z|^25/25.
    Value upper = lt(c(0.41421356237309505), u);
    Value z = pick(upper, div(sub(u, c(1)), add(u, c(1))), u), z2 = mul(z, z);
    Value poly = c(-1.0 / 23);
    for (int k = 21; k >= 1; k -= 2)
      poly = add(c((k % 4 == 1 ? 1.0 : -1.0) / k), mul(z2, poly));
    return add(pick(upper, c(0.7853981633974483), c(0)), mul(z, poly));
  }
  Value atan2(Value y, Value x) {
    Value a = abs(y), d = abs(x), swap = lt(d, a);
    Value ratio = div(pick(swap, d, a), pick(swap, a, d));
    ratio = pick(eq(a, d), pick(eq(a, c(0)), c(0), c(1)), ratio);
    Value angle = atanUnit(ratio);
    angle = pick(swap, sub(c(1.5707963267948966), angle), angle);
    return withSign(pick(sign(x), sub(c(3.141592653589793), angle), angle), y);
  }
  Value trigSeries(Value r, bool cosine) {
    Value r2 = mul(r, r);
    int last = cosine ? 16 : 17;
    Value poly = c(1 / std::tgamma(last + 1));
    for (int k = last - 2; k >= (cosine ? 0 : 1); k -= 2)
      poly = add(c(((k / 2) % 2 ? -1.0 : 1.0) / std::tgamma(k + 1)),
                 mul(poly, r2));
    return cosine ? poly : mul(r, poly);
  }
  Value trig(Value x32, bool cosine) {
    // Payne-Hanek: multiply the 24-bit significand by a window of 1/(2*pi)
    // in Q0.64, modulo one turn. Eight binary exponents share each window.
    // Truncation error is below 2^(24+7-64) turns for every normal f32.
    Value x = wide(x32), ax = abs(x);
    Value raw = b.create<arith::BitcastOp>(l, b.getI32Type(), x32);
    Value word = b.create<arith::ExtUIOp>(l, b.getI64Type(), raw);
    Value exponent = b.create<arith::AndIOp>(
        l, b.create<arith::ShRUIOp>(l, word, ci(23)), ci(255));
    Value mant = b.create<arith::OrIOp>(
        l, b.create<arith::AndIOp>(l, word, ci(0x7fffff)), ci(1 << 23));
    // floor(2^256/(2*pi)), hexadecimal digits of the mathematical constant.
    llvm::APInt inv(
        256, "28be60db9391054a7f09d5f47d4d377036d8a5664f10e4107f9458eaf7aef158",
        16);
    Value factor = ci(0);
    for (unsigned base = 120; base <= 248; base += 8) {
      auto window =
          inv.zext(320).extractBitsAsZExtValue(64, 256 - 64 + 150 - base);
      Value use = b.create<arith::CmpIOp>(l, arith::CmpIPredicate::sge,
                                          exponent, ci(base));
      factor = pick(use, ci(static_cast<int64_t>(window)), factor);
    }
    Value shift = b.create<arith::AndIOp>(l, exponent, ci(7));
    Value frac = b.create<arith::ShLIOp>(
        l, b.create<arith::MulIOp>(l, mant, factor), shift);
    Value turns =
        mul(b.create<arith::SIToFPOp>(l, b.getF64Type(), frac), c(0x1p-64));
    Value q = floor(add(mul(turns, c(4)), c(0.5)));
    Value r = mul(sub(turns, mul(c(0.25), q)), c(6.283185307179586));
    Value s = trigSeries(r, false), co = trigSeries(r, true);
    Value a = cosine ? co : s;
    Value quadrant =
        pick(eq(q, c(0)), a,
             pick(eq(q, c(1)), cosine ? neg(s) : co,
                  pick(eq(q, c(-1)), cosine ? s : neg(co), neg(a))));
    quadrant = pick(lt(ax, c(0.5)), trigSeries(ax, cosine), quadrant);
    if (!cosine)
      quadrant = pick(sign(x), neg(quadrant), quadrant);
    return pick(lt(ax, c(std::numeric_limits<double>::infinity())), quadrant,
                sub(x, x));
  }
  Value erfPair(Value x, bool complement) {
    // P(1/2,t) uses the convergent exp(-t) series; Q(1/2,t) uses the
    // incomplete-gamma continued fraction (DLMF 8.9.2), evaluated backwards.
    Value a = abs(x), t = mul(a, a), scale = mul(c(1.1283791670955126), a);
    Value series = c(1);
    for (int i = 24; i >= 1; --i)
      series = add(c(1), mul(div(t, c(i + 0.5)), series));
    Value small = mul(mul(scale, exp(neg(t))), series);
    Value frac = c(0);
    for (int i = 30; i >= 1; --i)
      frac = div(c(-i * (i - 0.5)), add(add(t, c(2 * i + 0.5)), frac));
    Value tail =
        div(mul(mul(c(0.5), scale), exp(neg(t))), add(add(t, c(0.5)), frac));
    tail = pick(lt(c(11), a), c(0), tail);
    if (complement) {
      Value pos = pick(lt(a, c(1.5)), sub(c(1), small), tail);
      return pick(sign(x), sub(c(2), pos), pos);
    }
    return withSign(pick(lt(a, c(1.5)), small, sub(c(1), tail)), x);
  }
  Value power(Value x, Value y) {
    Value a = abs(x), ay = abs(y), one = c(1), zero = c(0), inf = c(INFINITY);
    Value integral = eq(y, floor(y)), half = mul(c(0.5), y);
    Value odd = b.create<arith::AndIOp>(l, integral, lt(floor(half), half));
    Value magnitude = exp(mul(y, log(a)));
    Value nonzero =
        pick(lt(x, zero),
             pick(integral, pick(odd, neg(magnitude), magnitude), c(NAN)),
             magnitude);
    Value pos = lt(zero, y);
    auto signedResult = [&](Value z) { return pick(odd, withSign(z, x), z); };
    Value ans = pick(eq(a, zero), signedResult(pick(pos, zero, inf)), nonzero);
    ans = pick(eq(a, inf), signedResult(pick(pos, inf, zero)), ans);
    ans =
        pick(eq(ay, inf),
             pick(eq(a, one), one,
                  pick(lt(a, one), pick(pos, zero, inf), pick(pos, inf, zero))),
             ans);
    auto nan = b.create<arith::OrIOp>(
        l, b.create<arith::CmpFOp>(l, arith::CmpFPredicate::UNE, x, x),
        b.create<arith::CmpFOp>(l, arith::CmpFPredicate::UNE, y, y));
    ans = pick(nan, c(NAN), ans);
    return pick(eq(y, zero), one, pick(eq(x, one), one, ans));
  }
};
} // namespace
Value expandBinary32(Operation *map, StringRef n) {
  Expansion g(map);
  Value x0 = map->getOperand(0);
  if (n == "rint")
    return g.roundEven32(x0);
  Value x = g.wide(x0), y;
  if (map->getNumOperands() > 1)
    y = g.wide(map->getOperand(1));
  Value r;
  if (n == "sin" || n == "cos")
    r = g.trig(x0, n == "cos");
  else if (n == "atan2")
    r = g.atan2(x, y);
  else if (n == "atan")
    r = g.atan2(x, g.c(1));
  else if (n == "asin" || n == "acos") {
    Value t = g.sqrt(g.mul(g.sub(g.c(1), x), g.add(g.c(1), x)));
    r = n == "asin" ? g.atan2(x, t) : g.atan2(t, x);
  } else if (n == "erf" || n == "erfc")
    r = g.erfPair(x, n == "erfc");
  else if (n == "copysign")
    r = g.withSign(g.abs(x), y);
  else if (n == "pow")
    r = g.power(x, y);
  else if (n == "log1p" || n == "expm1") {
    // At |x| < 2^-25 the binary32 result rounds to x.
    Value ordinary =
        n == "log1p" ? g.log(g.add(g.c(1), x)) : g.sub(g.exp(x), g.c(1));
    r = g.pick(g.lt(g.abs(x), g.c(0x1p-25)), x, ordinary);
  } else if (n == "sinh" || n == "cosh" || n == "tanh") {
    Value a = g.abs(x), t = g.exp(g.neg(a)), t2 = g.mul(t, t), one = g.c(1);
    if (n == "cosh")
      r = g.div(g.add(one, t2), g.mul(g.c(2), t));
    else {
      Value value = g.div(g.sub(one, t2),
                          n == "tanh" ? g.add(one, t2) : g.mul(g.c(2), t));
      r = g.pick(g.lt(a, g.c(0x1p-25)), x, g.withSign(value, x));
    }
  } else
    return {};
  return g.narrow(r);
}
} // namespace intentdsl::kir
