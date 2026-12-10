#include "MatrixTileOps.h"

namespace intentdsl::block {
Value foldMatrixTiles(Tiles &t, int64_t count, Value init,
                      llvm::function_ref<Value(Value, Value)> step) {
  auto &b = t.b;
  auto loop = b.create<scf::ForOp>(t.loc, t.integer(0), t.integer(count),
                                   t.integer(1), ValueRange{init});
  loop->setAttr("block.runtime_range", b.getUnitAttr());
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(loop.getBody());
    b.create<scf::YieldOp>(
        t.loc, step(loop.getInductionVar(), loop.getRegionIterArgs().front()));
  }
  return loop.getResult(0);
}

Value guardMatrixTile(Tiles &t, Value condition, Type result,
                      llvm::function_ref<Value()> fast,
                      llvm::function_ref<Value()> fallback) {
  auto &b = t.b;
  auto branch = b.create<scf::IfOp>(t.loc, TypeRange{result}, condition, true);
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(branch.thenBlock());
    b.create<scf::YieldOp>(t.loc, fast());
    b.setInsertionPointToStart(branch.elseBlock());
    b.create<scf::YieldOp>(t.loc, fallback());
  }
  return branch.getResult(0);
}

// Decode the bit offsets specified by the storage format.
Value packedLaneShift(Tiles &t, Value subLane, const kir::QuantFormatSpec &spec) {
  auto &b = t.b;
  auto loc = t.loc;
  Type shTy = cast<RankedTensorType>(subLane.getType()).clone(b.getI32Type());
  if (spec.packFactor <= 1)
    return tileInt(t, spec.laneBitShifts[0], shTy);
  bool affine = true;
  int step = spec.laneBitShifts[1] - spec.laneBitShifts[0];
  for (int idx = 1; idx < spec.packFactor; ++idx)
    if (spec.laneBitShifts[idx] - spec.laneBitShifts[idx - 1] != step)
      affine = false;
  if (affine) {
    Value sub32 = tileCast<arith::TruncIOp>(t, subLane, b.getI32Type());
    Value scaled = b.create<arith::MulIOp>(loc, sub32, tileInt(t, step, shTy));
    return spec.laneBitShifts[0] == 0
               ? scaled
               : Value(b.create<arith::AddIOp>(loc, scaled,
                                               tileInt(t, spec.laneBitShifts[0], shTy)));
  }
  if (spec.packFactor == 8) {
    int base = spec.laneBitShifts[0];
    int s0 = spec.laneBitShifts[1] - base;
    int s1 = spec.laneBitShifts[2] - base;
    bool twoLevel = true;
    for (int idx = 0; idx < 8; ++idx)
      if (spec.laneBitShifts[idx] != base + (idx & 1) * s0 + (idx >> 1) * s1)
        twoLevel = false;
    if (twoLevel) {
      Value sub32 = tileCast<arith::TruncIOp>(t, subLane, b.getI32Type());
      Value odd = b.create<arith::AndIOp>(loc, sub32, tileInt(t, 1, shTy));
      Value hi = b.create<arith::ShRUIOp>(loc, sub32, tileInt(t, 1, shTy));
      Value term0 = b.create<arith::MulIOp>(loc, odd, tileInt(t, s0, shTy));
      Value term1 = b.create<arith::MulIOp>(loc, hi, tileInt(t, s1, shTy));
      Value sum = b.create<arith::AddIOp>(loc, term0, term1);
      return base == 0 ? sum
                       : Value(b.create<arith::AddIOp>(loc, sum,
                                                       tileInt(t, base, shTy)));
    }
  }
  Value sh = tileInt(t, spec.laneBitShifts[0], shTy);
  for (int idx = 1; idx < spec.packFactor; ++idx) {
    Value eq = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, subLane,
                                       tileInt(t, idx, subLane.getType()));
    sh = b.create<arith::SelectOp>(loc, eq, tileInt(t, spec.laneBitShifts[idx], shTy),
                                   sh);
  }
  return sh;
}

Value decodeQuantCode(Tiles &t, Value codeI32, const kir::QuantFormatSpec &spec) {
  auto &b = t.b;
  auto loc = t.loc;
  Type ty = codeI32.getType();
  Type fTy = cast<RankedTensorType>(ty).clone(b.getF32Type());
  if (spec.valueCode == intentdsl::kir::QuantValueCode::Fp4E2M1) {
    Value s = b.create<arith::AndIOp>(
        loc, b.create<arith::ShRUIOp>(loc, codeI32, tileInt(t, 3, ty)), tileInt(t, 1, ty));
    Value e = b.create<arith::AndIOp>(
        loc, b.create<arith::ShRUIOp>(loc, codeI32, tileInt(t, 1, ty)), tileInt(t, 3, ty));
    Value m = b.create<arith::AndIOp>(loc, codeI32, tileInt(t, 1, ty));
    Value isSub = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, e, tileInt(t, 0, ty));
    Value safeShift = b.create<arith::SelectOp>(
        loc, isSub, tileInt(t, 0, ty),
        b.create<arith::SubIOp>(loc, e, tileInt(t, 1, ty)));
    Value normDouble = b.create<arith::ShLIOp>(
        loc, b.create<arith::AddIOp>(loc, m, tileInt(t, 2, ty)), safeShift);
    Value magDouble =
        b.create<arith::SelectOp>(loc, isSub, m, normDouble);
    Value magF = tileCast<arith::SIToFPOp>(t, magDouble, b.getF32Type());
    Value neg = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, s, tileInt(t, 0, ty));
    Value halfScale = b.create<arith::SelectOp>(
        loc, neg, t.like(t.scalar(-0.5f), fTy), t.like(t.scalar(0.5f), fTy));
    return b.create<arith::MulFOp>(loc, halfScale, magF);
  }
  return tileCast<arith::SIToFPOp>(t, codeI32, b.getF32Type());
}
// IEEE binary16 encodes 1024 + code as (0x6400 | code) for a 10-bit
// unsigned code. The difference of two such numbers is exact.
Value decodeGroupedWeights(Tiles &t, Value wCode, Value zCode, Value scVal,
                           Type dstElem, const kir::QuantFormatSpec &spec,
                           int bcastAxis, bool exactHalf) {
  auto &b = t.b;
  auto loc = t.loc;
  auto dstTy = cast<RankedTensorType>(wCode.getType()).clone(dstElem);
  bool exactHalfBias = exactHalf &&
      dstElem.isF16() && t.elem(scVal.getType()).isF16() &&
      spec.valueCode == intentdsl::kir::QuantValueCode::UnsignedAffine &&
      spec.packBits > 0 && spec.packBits <= 10 && spec.zeroBias >= 0 &&
      spec.zeroBias <= 1023 && !(spec.hasZeroView && spec.zeroBias != 0);
  if (exactHalfBias) {
    constexpr int32_t kFp16Exp1024 = 0x6400;
    auto biasToF16 = [&](Value uCode) -> Value {
      Value biased =
          b.create<arith::OrIOp>(loc, uCode, tileInt(t, kFp16Exp1024, uCode.getType()));
      Value i16 = tileCast<arith::TruncIOp>(t, biased, b.getI16Type());
      auto f16Ty = cast<RankedTensorType>(i16.getType()).clone(b.getF16Type());
      return b.create<arith::BitcastOp>(loc, f16Ty, i16);
    };
    Value wF16 = biasToF16(wCode);
    Value zF16;
    if (spec.hasZeroView) {
      Value zRaw = biasToF16(zCode);
      zF16 = zRaw.getType() == dstTy ? zRaw : t.like(zRaw, dstTy, bcastAxis);
    } else {
      Value zConst = b.create<arith::ConstantOp>(
          loc, b.getF16Type(),
          b.getFloatAttr(b.getF16Type(), double(1024 + spec.zeroBias)));
      zF16 = t.like(zConst, dstTy);
    }
    Value diffF16 = b.create<arith::SubFOp>(loc, wF16, zF16);
    Value scUse =
        scVal.getType() == dstTy ? scVal : t.like(scVal, dstTy, bcastAxis);
    return b.create<arith::MulFOp>(loc, diffF16, scUse);
  }
  Type i32Ty = wCode.getType();
  if (spec.hasZeroView) {
    Value zUse = zCode.getType() == i32Ty ? zCode : t.like(zCode, i32Ty, bcastAxis);
    wCode = b.create<arith::SubIOp>(loc, wCode, zUse);
  }
  if (spec.zeroBias != 0)
    wCode = b.create<arith::SubIOp>(loc, wCode, tileInt(t, spec.zeroBias, i32Ty));
  Value wF32 = decodeQuantCode(t, wCode, spec);
  if (!t.elem(scVal.getType()).isF32())
    scVal = tileCast<arith::ExtFOp>(t, scVal, b.getF32Type());
  Value scUse = scVal.getType() == wF32.getType()
                    ? scVal
                    : t.like(scVal, wF32.getType(), bcastAxis);
  Value prod = b.create<arith::MulFOp>(loc, wF32, scUse);
  return dstElem.isF32() ? prod : tileCast<arith::TruncFOp>(t, prod, dstElem);
}

} // namespace intentdsl::block
