#include "MatrixPlacement.h"
#include "MatrixTileOps.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"

namespace intentdsl::block {
namespace {
Value q8kArgmaxKey(Tiles &t, Value v, Value ix, int64_t blockElems) {
  auto &b = t.b;
  auto loc = t.loc;
  auto vTy = cast<RankedTensorType>(v.getType());
  auto i32Ty = vTy.clone(b.getI32Type());
  auto i64Ty = cast<RankedTensorType>(ix.getType());
  Value raw = b.create<arith::BitcastOp>(loc, i32Ty, v);
  Value absBits = b.create<arith::AndIOp>(loc, raw, tileInt(t, 0x7fffffff, i32Ty));
  Value isNeg = compareTile(t, arith::CmpIPredicate::slt, raw, tileInt(t, 0, i32Ty));
  Value abs64 = tileCast<arith::ExtSIOp>(t, absBits, b.getI64Type());
  Value sign64 = b.create<arith::SelectOp>(loc, isNeg, tileInt(t, 1, i64Ty),
                                           tileInt(t, 0, i64Ty));
  Value revIx = b.create<arith::SubIOp>(loc, tileInt(t, blockElems - 1, i64Ty), ix);
  return b.create<arith::OrIOp>(
      loc,
      b.create<arith::OrIOp>(
          loc, b.create<arith::ShLIOp>(loc, abs64, tileInt(t, 9, i64Ty)),
          b.create<arith::ShLIOp>(loc, revIx, tileInt(t, 1, i64Ty))),
      sign64);
}
std::pair<Value, Value> q8kScaleFromKey(Tiles &t, Value bestKey, float maxQ) {
  auto &b = t.b;
  auto loc = t.loc;
  Value magBits = tileCast<arith::TruncIOp>(t, b.create<arith::ShRUIOp>(loc, bestKey, tileInt(t, 9, bestKey.getType())),
      b.getI32Type());
  Value bestSign = tileCast<arith::TruncIOp>(t, b.create<arith::AndIOp>(loc, bestKey, tileInt(t, 1, bestKey.getType())),
      b.getI32Type());
  Value magF = b.create<arith::BitcastOp>(loc, b.getF32Type(), magBits);
  Value negF = b.create<arith::SubFOp>(loc, t.scalar(0), magF);
  Value extreme = b.create<arith::SelectOp>(
      loc, compareTile(t, arith::CmpIPredicate::ne, bestSign, tileInt(t, 0, bestSign.getType())),
      negF, magF);
  Value empty = compareTile(t, arith::CmpIPredicate::eq, magBits,
                    tileInt(t, 0, magBits.getType()));
  Value inv = rounded<arith::DivFOp>(t, t.scalar(maxQ),
      b.create<arith::SelectOp>(loc, empty, t.scalar(1), extreme));
  Value ds = b.create<arith::SelectOp>(
      loc, empty, t.scalar(0), rounded<arith::DivFOp>(t, t.scalar(1), inv));
  return {inv, ds};
}
Value q8kQuantizeVec(Tiles &t, Value v, Value inv, float loQ, float hiQ) {
  auto &b = t.b;
  auto loc = t.loc;
  auto nearest = b.create<math::RoundEvenOp>(
      loc, rounded<arith::MulFOp>(t, t.like(inv, v.getType()), v));
  auto clamp = b.create<arith::MinNumFOp>(
      loc,
      b.create<arith::MaxNumFOp>(loc, nearest,
                                 t.like(t.scalar(loQ), v.getType())),
      t.like(t.scalar(hiQ), v.getType()));
  return tileCast<arith::FPToSIOp>(t, clamp, b.getI32Type());
}

Value contractQ4K(Tiles &t, MatrixAccess &p, const MatrixCoordinates &coordinates) {
  auto &b = t.b;
  auto loc = t.loc;
  auto [row, col, gp, validRow, validCol] = coordinates;
  auto q4 = cast<intentdsl::kir::Q4KType>(
                p.dot.getAttrOfType<TypeAttr>("kir.storage").getValue())
                .getLayout();
  auto encoder = cast<iblock::MatrixRecordDot>(p.dot).getActivation()
                     .getDefiningOp<iblock::MatrixQ8Encode>();
  auto q8 = cast<intentdsl::kir::Q8KType>(
                encoder->getAttrOfType<TypeAttr>("kir.storage").getValue())
                .getLayout();
  auto w = cast<iblock::MatrixRecordDot>(p.dot).getWeights(),
       x = encoder.getValues();
  return foldMatrixTiles(t, p.shape[2] / q4.elements, zeroTile(t, {p.tile[0]}), [&](Value g, Value acc) {
        auto ix = t.lanes(q8.elements);
        auto v = t.read(x, t.address(x, {g, ix}, {-1, 0}));
        auto [inv, ds] = q8kScaleFromKey(t, t.reduce(q8kArgmaxKey(t, v, ix, q8.elements), "max", 0), -127.0f);
        auto q = q8kQuantizeVec(t, v, inv, -128.0f, 127.0f);
        auto byte = [&](Value index, int dim) {
          auto ptr = t.address(w, {row, g, index}, {0, -1, dim});
          auto mask = t.like(
              validRow,
              cast<RankedTensorType>(ptr.getType()).clone(b.getI1Type()), 0);
          return tileCast<arith::ExtUIOp>(t, t.read(w, ptr, mask), b.getI32Type());
        };
        auto half = [&](int offset) {
          return b.create<iblock::MatrixFromLEHalf>(
              loc, acc.getType(), byte(t.integer(offset), -1),
              byte(t.integer(offset + 1), -1));
        };
        auto d = half(q4.d), dm = half(q4.dmin);
        auto j =
            b.create<arith::DivUIOp>(loc, ix, tileInt(t, q4.group, ix.getType()));
        auto slot = b.create<arith::RemUIOp>(
            loc, j, tileInt(t, q4.halfGroups, ix.getType()));
        auto field = [&](int base) {
          return byte(
              b.create<arith::AddIOp>(loc, slot, tileInt(t, base, slot.getType())),
              1);
        };
        auto low = field(q4.factors),
             high = field(q4.factors + q4.halfGroups),
             packed = field(q4.factors + 2 * q4.halfGroups);
        Type ty = low.getType(),
             maskType = cast<RankedTensorType>(ty).clone(b.getI1Type());
        auto firstHalf = t.like(
            compareTile(t, arith::CmpIPredicate::slt, j, t.integer(q4.halfGroups)),
            maskType, 1);
        auto nibMask = tileInt(t, (1 << q4.nibbleBits) - 1, ty),
             bits = tileInt(t, q4.nibbleBits, ty);
        auto coeff = [&](Value x, Value upper) {
          auto top = b.create<arith::ShLIOp>(
              loc, b.create<arith::ShRUIOp>(loc, x, tileInt(t, q4.scaleBits, ty)),
              bits);
          return b.create<arith::SelectOp>(
              loc, firstHalf,
              b.create<arith::AndIOp>(loc, x,
                                      tileInt(t, (1 << q4.scaleBits) - 1, ty)),
              b.create<arith::OrIOp>(loc, upper, top));
        };
        auto sc = coeff(low, b.create<arith::AndIOp>(loc, packed, nibMask));
        auto mn = coeff(high, b.create<arith::ShRUIOp>(loc, packed, bits));
        auto offset = b.create<arith::AddIOp>(
            loc,
            b.create<arith::MulIOp>(
                loc, b.create<arith::DivUIOp>(loc, j, tileInt(t, 2, ix.getType())),
                tileInt(t, q4.group, ix.getType())),
            b.create<arith::RemUIOp>(loc, ix, tileInt(t, q4.group, ix.getType())));
        auto raw = byte(b.create<arith::AddIOp>(loc, offset,
                                                tileInt(t, q4.packed, ix.getType())),
                        1);
        auto shift = b.create<arith::MulIOp>(
            loc, b.create<arith::RemUIOp>(loc, j, tileInt(t, 2, ix.getType())),
            tileInt(t, q4.nibbleBits, ix.getType()));
        auto nib = b.create<arith::AndIOp>(
            loc,
            b.create<arith::ShRUIOp>(
                loc, raw,
                t.like(tileCast<arith::TruncIOp>(t, shift, b.getI32Type()), ty, 1)),
            nibMask);
        auto activation = t.like(q, ty, 1);
        auto sum = t.reduce(
            b.create<arith::MulIOp>(
                loc, b.create<arith::MulIOp>(loc, sc, nib), activation),
            "sum");
        auto correction =
            t.reduce(b.create<arith::MulIOp>(loc, mn, activation), "sum");
        auto residual = rounded<arith::SubFOp>(t, rounded<arith::MulFOp>(t, d,
                   tileCast<arith::SIToFPOp>(t, sum, b.getF32Type())),
            rounded<arith::MulFOp>(t, dm,
                   tileCast<arith::SIToFPOp>(t, correction, b.getF32Type())));
        return b
            .create<arith::AddFOp>(
                loc, acc,
                rounded<arith::MulFOp>(t, t.like(ds, acc.getType()), residual))
            .getResult();
      });
}

Value contractRecordQuads(Tiles &t, MatrixAccess &p, const MatrixCoordinates &coordinates) {
  auto &b = t.b;
  auto loc = t.loc;
  auto [row, col, gp, validRow, validCol] = coordinates;
  const auto *spec = kir::quantFormatSpec(p.dot);
  Value w = p.dot.getOperand(0);
  Value x = spec->q8kActivation
                ? p.dot.getOperand(1).getDefiningOp()->getOperand(0)
                : p.dot.getOperand(1);
  bool exactRows = p.shape[0] > 0 && p.shape[0] % p.tile[0] == 0;

  const auto &pl0 = spec->planes[0];
  const auto &pl1 = spec->planes[1];
  Value j64 = t.lanes(64);
  Type j64Ty = j64.getType();
  Value lane32 = b.create<arith::AndIOp>(loc, j64, tileInt(t, 31, j64Ty));
  Value quadBit = b.create<arith::ShRUIOp>(loc, j64, tileInt(t, 5, j64Ty));
  Value subIdx4 = b.create<arith::ShRUIOp>(loc, j64, tileInt(t, 4, j64Ty));
  auto addOff = [&](Value base, int64_t off) -> Value {
    return off == 0
               ? base
               : b.create<arith::AddIOp>(loc, base, tileInt(t, off, j64Ty))
                     .getResult();
  };
  Value qlOff[2], qhOff[2], scOff[2][2], xOff[2][2];
  for (int h = 0; h < 2; ++h) {
    qlOff[h] = addOff(j64, pl0.baseByte + h * 64);
    qhOff[h] = addOff(lane32, pl1.baseByte + h * 32);
    for (int q = 0; q < 2; ++q) {
      scOff[h][q] = addOff(subIdx4, spec->subScaleOffset + h * 8 + q * 4);
      xOff[h][q] = addOff(j64, h * 128 + q * 64);
    }
  }
  Value qhSh1D[2];
  qhSh1D[0] = tileCast<arith::TruncIOp>(t, b.create<arith::MulIOp>(loc, quadBit, tileInt(t, pl1.shiftUnit, j64Ty)),
      b.getI32Type());
  qhSh1D[1] = tileCast<arith::TruncIOp>(t, b.create<arith::MulIOp>(
          loc, b.create<arith::AddIOp>(loc, quadBit, tileInt(t, 2, j64Ty)),
          tileInt(t, pl1.shiftUnit, j64Ty)),
      b.getI32Type());
  int mask0 = (1 << pl0.bitWidth) - 1;
  int mask1 = (1 << pl1.bitWidth) - 1;
  return foldMatrixTiles(t, p.shape[2] / spec->blockElements, zeroTile(t, {p.tile[0]}),
      [&](Value g, Value acc) {
        Value vAct[2][2], qAct[2][2];
        for (int h = 0; h < 2; ++h)
          for (int q = 0; q < 2; ++q)
            vAct[h][q] =
                t.read(x, t.address(x, {g, xOff[h][q]}, {-1, 0}));
        Value ds;
        if (spec->q8kActivation) {
          intentdsl::kir::Q8KRecord q8;
          Value k00 = q8kArgmaxKey(t, vAct[0][0], xOff[0][0], 256);
          Value k01 = q8kArgmaxKey(t, vAct[0][1], xOff[0][1], 256);
          Value k10 = q8kArgmaxKey(t, vAct[1][0], xOff[1][0], 256);
          Value k11 = q8kArgmaxKey(t, vAct[1][1], xOff[1][1], 256);
          Value kMax = b.create<arith::MaxSIOp>(
              loc, b.create<arith::MaxSIOp>(loc, k00, k01),
              b.create<arith::MaxSIOp>(loc, k10, k11));
          float maxQ = -float((1 << (q8.elementBits - 1)) - 1);
          float loQ = -float(1 << (q8.elementBits - 1));
          float hiQ = float((1 << (q8.elementBits - 1)) - 1);
          auto [inv, dsVal] =
              q8kScaleFromKey(t, t.reduce(kMax, "max", 0), maxQ);
          ds = dsVal;
          for (int h = 0; h < 2; ++h)
            for (int q = 0; q < 2; ++q)
              qAct[h][q] = q8kQuantizeVec(t, vAct[h][q], inv, loQ, hiQ);
        }
        auto byte = [&](Value index, int dim) {
          auto ptr = t.address(w, {row, g, index}, {0, -1, dim});
          Value loaded;
          if (exactRows) {
            loaded = t.read(w, ptr);
          } else {
            auto mask = t.like(
                validRow,
                cast<RankedTensorType>(ptr.getType()).clone(b.getI1Type()),
                0);
            loaded = t.read(w, ptr, mask);
          }
          auto u = tileCast<arith::ExtUIOp>(t, loaded, b.getI32Type());
          return b.create<arith::AndIOp>(loc, u, tileInt(t, 255, u.getType()))
              .getResult();
        };
        auto halfAt = [&](int offset) {
          return b.create<iblock::MatrixFromLEHalf>(
          loc, acc.getType(), byte(t.integer(offset), -1),
          byte(t.integer(offset + 1), -1));
        };
        Type tileI32Ty = t.shaped({p.tile[0], 64}, b.getI32Type());
        Value sumLane;
        for (int h = 0; h < 2; ++h) {
          Value ql = byte(qlOff[h], 1);
          Value qh = byte(qhOff[h], 1);
          for (int q = 0; q < 2; ++q) {
            Value qlShift =
                q == 0 ? ql
                       : b.create<arith::ShRUIOp>(
                              loc, ql, tileInt(t, pl0.shiftUnit, tileI32Ty))
                             .getResult();
            Value p0 = b.create<arith::AndIOp>(loc, qlShift,
                                               tileInt(t, mask0, tileI32Ty));
            if (pl0.destBitOffset > 0)
              p0 = b.create<arith::ShLIOp>(
                  loc, p0, tileInt(t, pl0.destBitOffset, tileI32Ty));
            Value p1 = b.create<arith::AndIOp>(
                loc,
                b.create<arith::ShRUIOp>(
                    loc, qh, t.like(qhSh1D[q], tileI32Ty, 1)),
                tileInt(t, mask1, tileI32Ty));
            if (pl1.destBitOffset > 0)
              p1 = b.create<arith::ShLIOp>(
                  loc, p1, tileInt(t, pl1.destBitOffset, tileI32Ty));
            Value code = b.create<arith::OrIOp>(loc, p0, p1);
            if (spec->zeroBias != 0)
              code = b.create<arith::SubIOp>(
                  loc, code, tileInt(t, spec->zeroBias, tileI32Ty));
            Value scU8 = byte(scOff[h][q], 1);
            Value scS8 = b.create<arith::SubIOp>(
                loc,
                b.create<arith::XOrIOp>(loc, scU8, tileInt(t, 128, tileI32Ty)),
                tileInt(t, 128, tileI32Ty));
            Value wI32 = b.create<arith::MulIOp>(loc, code, scS8);
            if (spec->q8kActivation) {
              Value prod = b.create<arith::MulIOp>(
                  loc, wI32, t.like(qAct[h][q], tileI32Ty, 1));
              sumLane =
                  sumLane
                      ? b.create<arith::AddIOp>(loc, sumLane, prod)
                            .getResult()
                      : prod;
            } else {
              Value fW = tileCast<arith::SIToFPOp>(t, wI32, b.getF32Type());
              Value prod = b.create<arith::MulFOp>(
                  loc, fW, t.like(vAct[h][q], fW.getType(), 1));
              sumLane =
                  sumLane
                      ? b.create<arith::AddFOp>(loc, sumLane, prod)
                            .getResult()
                      : prod;
            }
          }
        }
        Value d = spec->scaleCode ==
                          intentdsl::kir::QuantScaleCode::LeHalfAtOffset
                      ? halfAt(spec->superScaleOffset)
                      : t.like(t.scalar(1.0f), acc.getType());
        if (spec->q8kActivation) {
          Value sumI = t.reduce(sumLane, "sum", 1);
          Value scaledSum = rounded<arith::MulFOp>(t, d,
              tileCast<arith::SIToFPOp>(t, sumI, b.getF32Type()));
          return b
              .create<arith::AddFOp>(
                  loc, acc,
                  rounded<arith::MulFOp>(t, t.like(ds, acc.getType()),
                         scaledSum))
              .getResult();
        }
        Value sumF = t.reduce(sumLane, "sum", 1);
        return b
            .create<arith::AddFOp>(loc, acc,
                                   rounded<arith::MulFOp>(t, d, sumF))
            .getResult();
      });

}

Value contractRecordPlanes(Tiles &t, MatrixAccess &p, const MatrixCoordinates &coordinates) {
  auto &b = t.b;
  auto loc = t.loc;
  auto [row, col, gp, validRow, validCol] = coordinates;
  const auto *spec = kir::quantFormatSpec(p.dot);
  Value w = p.dot.getOperand(0);
  Value x = spec->q8kActivation
                ? p.dot.getOperand(1).getDefiningOp()->getOperand(0)
                : p.dot.getOperand(1);
  bool exactRows = p.shape[0] > 0 && p.shape[0] % p.tile[0] == 0;

  auto ix = t.lanes(spec->blockElements);
  Value half = b.create<arith::DivUIOp>(loc, ix, tileInt(t, 128, ix.getType()));
  Value inHalf = b.create<arith::RemUIOp>(loc, ix, tileInt(t, 128, ix.getType()));
  Value quad = b.create<arith::DivUIOp>(loc, inHalf, tileInt(t, 32, ix.getType()));
  Value lane = b.create<arith::RemUIOp>(loc, inHalf, tileInt(t, 32, ix.getType()));
  Value quadOdd = b.create<arith::RemUIOp>(loc, quad, tileInt(t, 2, ix.getType()));
  Value quadHalf = b.create<arith::DivUIOp>(loc, quad, tileInt(t, 2, ix.getType()));
  auto makeRangeOff = [&](int baseOffset, int64_t count) -> Value {
    Value idx = t.lanes(count);
    return baseOffset == 0
               ? idx
               : b.create<arith::AddIOp>(loc, idx,
                                         tileInt(t, baseOffset, idx.getType()))
                     .getResult();
  };
  SmallVector<Value, 2> planeOffs(spec->numBitPlanes);
  SmallVector<Value, 2> planeSh1D(spec->numBitPlanes);
  for (int pi = 0; pi < spec->numBitPlanes; ++pi) {
    const auto &pl = spec->planes[pi];
    if (spec->blockElements == 256 && pl.halfStride == 64 &&
        pl.quadByteStep == 32) {
      planeOffs[pi] = makeRangeOff(pl.baseByte, 128);
    } else if (spec->blockElements == 256 && pl.halfStride == 32 &&
               pl.quadByteStep == 0) {
      planeOffs[pi] = makeRangeOff(pl.baseByte, 64);
    } else {
      planeOffs[pi] = b.create<arith::AddIOp>(
          loc,
          b.create<arith::AddIOp>(
              loc, tileInt(t, pl.baseByte, ix.getType()),
              b.create<arith::MulIOp>(loc, half,
                                      tileInt(t, pl.halfStride, ix.getType()))),
          b.create<arith::AddIOp>(
              loc,
              b.create<arith::MulIOp>(loc, quadOdd,
                                      tileInt(t, pl.quadByteStep, ix.getType())),
              lane));
    }
    Value shFactor = pl.quadShiftMode == 0 ? quadHalf : quad;
    Value sh64 = b.create<arith::MulIOp>(loc, shFactor,
                                         tileInt(t, pl.shiftUnit, ix.getType()));
    planeSh1D[pi] = tileCast<arith::TruncIOp>(t, sh64, b.getI32Type());
  }
  Value subOffPre;
  int64_t numSubPre = 0;
  bool fastSubScale = false;
  if (spec->subScaleOffset >= 0 && spec->subBlockElements > 0) {
    numSubPre = spec->blockElements / spec->subBlockElements;
    fastSubScale = spec->blockElements % spec->subBlockElements == 0 &&
                   numSubPre > 0 && llvm::isPowerOf2_64(numSubPre);
    subOffPre = fastSubScale
                    ? makeRangeOff(spec->subScaleOffset, numSubPre)
                    : b.create<arith::AddIOp>(
                          loc, tileInt(t, spec->subScaleOffset, ix.getType()),
                          b.create<arith::DivUIOp>(
                              loc, ix,
                              tileInt(t, spec->subBlockElements, ix.getType())))
                          .getResult();
  }
  return foldMatrixTiles(t, p.shape[2] / spec->blockElements, zeroTile(t, {p.tile[0]}),
      [&](Value g, Value acc) {
        Value ds, qAct, vAct;
        if (spec->q8kActivation) {
          intentdsl::kir::Q8KRecord q8;
          auto v = t.read(x, t.address(x, {g, ix}, {-1, 0}));
          float maxQ = -float((1 << (q8.elementBits - 1)) - 1);
          float loQ = -float(1 << (q8.elementBits - 1));
          float hiQ = float((1 << (q8.elementBits - 1)) - 1);
          Value inv;
          if (spec->blockElements <= 256) {
            std::tie(inv, ds) = q8kScaleFromKey(t, t.reduce(q8kArgmaxKey(t, v, ix, spec->blockElements), "max",
                         0),
                maxQ);
          } else {
            auto abs = b.create<math::AbsFOp>(loc, v);
            auto peak = t.reduce(abs, "max", 0);
            auto eq = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                              abs, t.like(peak, v.getType()));
            auto first = t.reduce(
                b.create<arith::SelectOp>(
                    loc, eq, ix, tileInt(t, spec->blockElements, ix.getType())),
                "min", 0);
            auto extreme = t.reduce(
                b.create<arith::SelectOp>(
                    loc, compareTile(t, arith::CmpIPredicate::eq, ix, first), v,
                    t.like(t.scalar(0), v.getType())),
                "sum", 0);
            auto empty = b.create<arith::CmpFOp>(
                loc, arith::CmpFPredicate::OEQ, peak, t.scalar(0));
            inv = rounded<arith::DivFOp>(t, t.scalar(maxQ),
                b.create<arith::SelectOp>(loc, empty, t.scalar(1), extreme));
            ds = b.create<arith::SelectOp>(
                loc, empty, t.scalar(0),
                rounded<arith::DivFOp>(t, t.scalar(1), inv));
          }
          qAct = q8kQuantizeVec(t, v, inv, loQ, hiQ);
        } else {
          vAct = t.read(x, t.address(x, {g, ix}, {-1, 0}));
        }
        auto byte = [&](Value index, int dim) {
          auto ptr = t.address(w, {row, g, index}, {0, -1, dim});
          Value loaded;
          if (exactRows) {
            loaded = t.read(w, ptr);
          } else {
            auto mask = t.like(
                validRow,
                cast<RankedTensorType>(ptr.getType()).clone(b.getI1Type()),
                0);
            loaded = t.read(w, ptr, mask);
          }
          auto u = tileCast<arith::ExtUIOp>(t, loaded, b.getI32Type());
          return b.create<arith::AndIOp>(loc, u, tileInt(t, 255, u.getType()))
              .getResult();
        };
        auto halfAt = [&](int offset) {
          return b.create<iblock::MatrixFromLEHalf>(
            loc, acc.getType(), byte(t.integer(offset), -1),
            byte(t.integer(offset + 1), -1));
        };
        Value code;
        for (int pi = 0; pi < spec->numBitPlanes; ++pi) {
          const auto &pl = spec->planes[pi];
          Value raw;
          if (spec->blockElements == 256 && pl.halfStride == 64 &&
              pl.quadByteStep == 32) {
            Value raw128 = byte(planeOffs[pi], 1);
            Value as3D = reshapeMatrixTile(t, raw128, {p.tile[0], 2, 64});
            raw = reshapeMatrixTile(t,
                expandMatrixTile(t, as3D, {p.tile[0], 2, 2, 64}, 2),
                {p.tile[0], 256});
          } else if (spec->blockElements == 256 && pl.halfStride == 32 &&
                     pl.quadByteStep == 0) {
            Value raw64 = byte(planeOffs[pi], 1);
            Value as3D = reshapeMatrixTile(t, raw64, {p.tile[0], 2, 32});
            raw = reshapeMatrixTile(t,
                expandMatrixTile(t, as3D, {p.tile[0], 2, 4, 32}, 2),
                {p.tile[0], 256});
          } else {
            raw = byte(planeOffs[pi], 1);
          }
          Type ty = raw.getType();
          Value sh32 = t.like(planeSh1D[pi], ty, 1);
          Value part = b.create<arith::AndIOp>(
              loc, b.create<arith::ShRUIOp>(loc, raw, sh32),
              tileInt(t, (1 << pl.bitWidth) - 1, ty));
          if (pl.destBitOffset > 0)
            part = b.create<arith::ShLIOp>(
                loc, part, tileInt(t, pl.destBitOffset, ty));
          code = pi == 0 ? part
                         : b.create<arith::OrIOp>(loc, code, part)
                               .getResult();
        }
        Type ty = code.getType();
        if (spec->zeroBias != 0)
          code = b.create<arith::SubIOp>(loc, code, tileInt(t, spec->zeroBias, ty));
        if (spec->subScaleOffset >= 0 && spec->subBlockElements > 0) {
          Value scS8;
          if (fastSubScale) {
            Value scU8Sub = byte(subOffPre, 1);
            Type subTy = scU8Sub.getType();
            Value scS8Sub = b.create<arith::SubIOp>(
                loc, b.create<arith::XOrIOp>(loc, scU8Sub, tileInt(t, 128, subTy)),
                tileInt(t, 128, subTy));
            scS8 = reshapeMatrixTile(t,
                expandMatrixTile(t, scS8Sub,
                           {p.tile[0], numSubPre, spec->subBlockElements}, 2),
                {p.tile[0], spec->blockElements});
          } else {
            Value scU8 = byte(subOffPre, 1);
            scS8 = b.create<arith::SubIOp>(
                loc, b.create<arith::XOrIOp>(loc, scU8, tileInt(t, 128, ty)),
                tileInt(t, 128, ty));
          }
          code = b.create<arith::MulIOp>(loc, code, scS8);
        }
        Value d = spec->scaleCode ==
                          intentdsl::kir::QuantScaleCode::LeHalfAtOffset
                      ? halfAt(spec->superScaleOffset)
                      : t.like(t.scalar(1.0f), acc.getType());
        if (spec->q8kActivation) {
          Value prod = b.create<arith::MulIOp>(
              loc, code, t.like(qAct, ty, 1));
          Value sumI = t.reduce(prod, "sum", 1);
          Value scaledSum = rounded<arith::MulFOp>(t, d,
              tileCast<arith::SIToFPOp>(t, sumI, b.getF32Type()));
          return b
              .create<arith::AddFOp>(
                  loc, acc,
                  rounded<arith::MulFOp>(t, t.like(ds, acc.getType()), scaledSum))
              .getResult();
        }
        Value fWeight = tileCast<arith::SIToFPOp>(t, code, b.getF32Type());
        Value fProd = b.create<arith::MulFOp>(
            loc, fWeight, t.like(vAct, fWeight.getType(), 1));
        Value sumF = t.reduce(fProd, "sum", 1);
        return b
            .create<arith::AddFOp>(loc, acc,
                                   rounded<arith::MulFOp>(t, d, sumF))
            .getResult();
      });
}


template <Value (*Contract)(Tiles &, MatrixAccess &, const MatrixCoordinates &)>
LogicalResult placeRecordProduct(Tiles &t, MatrixAccess &p,
                                 const MatrixTarget &caps) {
  auto coordinates = matrixCoordinates(t, p);
  return lowerMatrixEpilogue(t, p, caps, Contract(t, p, coordinates),
                            coordinates.vectorOutput());
}

bool recordFormat(MatrixAccess &p, const MatrixTarget &) {
  const auto *spec = kir::quantFormatSpec(p.dot);
  return spec && spec->roleLayout == kir::QuantRoleLayout::RecordGemv;
}

bool recordQuads(MatrixAccess &p, const MatrixTarget &caps) {
  if (!recordFormat(p, caps) || !caps.flatRecordBitPlanes ||
      !p.dot.hasAttr("block.encoded_panel"))
    return false;
  const auto *spec = kir::quantFormatSpec(p.dot);
  return spec->blockElements == 256 && spec->numBitPlanes == 2 &&
      spec->subScaleOffset >= 0 && spec->subBlockElements == 16 &&
      spec->planes[0].halfStride == 64 &&
      spec->planes[0].quadByteStep == 32 &&
      spec->planes[0].quadShiftMode == 0 &&
      spec->planes[1].halfStride == 32 &&
      spec->planes[1].quadByteStep == 0 &&
      spec->planes[1].quadShiftMode == 1;
}
} // namespace

void registerRecordProducts(compilerinfra::Unit &unit) {
  registerMatrixPlacement<iblock::MatrixRecordDot>(
      unit, "q4k-record-product", placeRecordProduct<contractQ4K>,
      COMPILERINFRA_SOURCE);
  registerMatrixPlacement<iblock::MatrixQuantContract>(
      unit, "record-product-quads", placeRecordProduct<contractRecordQuads>,
      COMPILERINFRA_SOURCE, recordQuads, 2);
  registerMatrixPlacement<iblock::MatrixQuantContract>(
      unit, "record-product-planes", placeRecordProduct<contractRecordPlanes>,
      COMPILERINFRA_SOURCE, recordFormat);
}
} // namespace intentdsl::block
