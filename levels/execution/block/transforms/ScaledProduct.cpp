#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/block/ir/ScaledProduct.h"
namespace intentdsl::block {
namespace {
struct ScaleTiles {
 Tiles &t;
 OpBuilder &b;
 Location loc;
 explicit ScaleTiles(Tiles &t):t(t),b(t.b),loc(t.loc){}
    Value reshape(Value v, ArrayRef<int64_t> shape) {
      return t.op("reshape", v, t.shaped(shape, t.elem(v.getType())))
          ->getResult(0);
    }
    Value castTo(StringRef op, Value v, Type e) {
      OperationState st(loc, op);
      st.addOperands(v);
      st.addTypes(cast<RankedTensorType>(v.getType()).clone(e));
      return b.create(st)->getResult(0);
    }
    Value lit(int64_t val, Type ty) {
      return t.like(
          b.create<arith::ConstantOp>(loc, b.getIntegerAttr(t.elem(ty), val)),
          ty);
    }
};
}
Value scalesInRange(Tiles &t,Value v,DenseI64ArrayAttr range,bool packed){
 auto &b=t.b;auto loc=t.loc; ScaleTiles tiles(t);
      auto count = cast<RankedTensorType>(v.getType()).getNumElements();
      Value codes = tiles.castTo("arith.extui", tiles.reshape(v, {count}), b.getI32Type());
      if(packed)codes = b.create<arith::AndIOp>(loc, codes, tiles.lit(255, codes.getType()));
      return b.create<arith::AndIOp>(
          loc,
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge,
                                  t.reduce(codes, "min", 0),
                                  b.create<arith::ConstantIntOp>(loc, range[0], 32)),
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                  t.reduce(codes, "max", 0),
                                  b.create<arith::ConstantIntOp>(loc, range[1]+1, 32)));

}
Value decodedProduct(Tiles &t,Value lhs,Value left,Value rhs,Value right,Value acc,int64_t k,bool packed,bool narrow){
 auto &b=t.b;auto loc=t.loc; ScaleTiles tiles(t);
 auto dims=cast<RankedTensorType>(acc.getType()).getShape();
 auto m=dims[0],n=dims[1]; int64_t group=kir::MX8Block{}.group,g=k/group;
    auto rescale = [&](Value x, Value s, ArrayRef<int64_t> dims, int axis) {
      auto codes = tiles.castTo("arith.extui", s, b.getI32Type());
      if(packed)codes=b.create<arith::AndIOp>(loc,codes,tiles.lit(255,codes.getType()));
      auto factor =
          t.op("e8m0", codes,
               cast<RankedTensorType>(s.getType()).clone(b.getF32Type()))
              ->getResult(0);
      Value val=tiles.reshape(x,dims);
      if(!packed)val=tiles.castTo("arith.extf",val,b.getF32Type());
      auto scaled = t.op("expand_scale", factor, val.getType(),
                         {b.getNamedAttr("axis", b.getI64IntegerAttr(axis))})
                        ->getResult(0);
      Value out = b.create<arith::MulFOp>(loc, val, scaled);
      return narrow ? tiles.castTo("arith.truncf", out, b.getBF16Type()) : out;
    };
  if(packed){int64_t kBytes=k/2;
        Value kk = t.lanes(k);
        Value odd = b.create<arith::RemUIOp>(loc, kk, tiles.lit(2, kk.getType()));
        Value sh1D = tiles.castTo(
            "arith.trunci",
            b.create<arith::MulIOp>(loc, odd, tiles.lit(4, kk.getType())),
            b.getI32Type());
        auto decodeFp4 = [&](Value codeI32) {
          Type ty = codeI32.getType();
          Type fTy = cast<RankedTensorType>(ty).clone(b.getF32Type());
          Value s = b.create<arith::AndIOp>(
              loc, b.create<arith::ShRUIOp>(loc, codeI32, tiles.lit(3, ty)), tiles.lit(1, ty));
          Value e = b.create<arith::AndIOp>(
              loc, b.create<arith::ShRUIOp>(loc, codeI32, tiles.lit(1, ty)), tiles.lit(3, ty));
          Value mant = b.create<arith::AndIOp>(loc, codeI32, tiles.lit(1, ty));
          Value isSub = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                e, tiles.lit(0, ty));
          Value safeShift = b.create<arith::SelectOp>(
              loc, isSub, tiles.lit(0, ty),
              b.create<arith::SubIOp>(loc, e, tiles.lit(1, ty)));
          Value normDbl = b.create<arith::ShLIOp>(
              loc, b.create<arith::AddIOp>(loc, mant, tiles.lit(2, ty)), safeShift);
          Value magF = tiles.castTo(
              "arith.sitofp",
              b.create<arith::SelectOp>(loc, isSub, mant, normDbl),
              b.getF32Type());
          Value neg = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, s,
                                              tiles.lit(0, ty));
          Value halfS = b.create<arith::SelectOp>(
              loc, neg, t.like(t.scalar(-0.5f), fTy),
              t.like(t.scalar(0.5f), fTy));
          return b.create<arith::MulFOp>(loc, halfS, magF);
        };
        Value aU32 = tiles.castTo("arith.extui", lhs, b.getI32Type());
        aU32 = b.create<arith::AndIOp>(loc, aU32, tiles.lit(255, aU32.getType()));
        Value aDup = tiles.reshape(
            t.op("expand_scale", aU32, t.shaped({m, kBytes, 2}, b.getI32Type()),
                 {b.getNamedAttr("axis", b.getI64IntegerAttr(2))})
                ->getResult(0),
            {m, k});
        Value aNib = b.create<arith::AndIOp>(
            loc,
            b.create<arith::ShRUIOp>(loc, aDup, t.like(sh1D, aDup.getType(), 1)),
            tiles.lit(15, aDup.getType()));
        Value rU32 = tiles.castTo("arith.extui", rhs, b.getI32Type());
        rU32 = b.create<arith::AndIOp>(loc, rU32, tiles.lit(255, rU32.getType()));
        Value rDup = tiles.reshape(
            t.op("expand_scale", rU32, t.shaped({kBytes, 2, n}, b.getI32Type()),
                 {b.getNamedAttr("axis", b.getI64IntegerAttr(1))})
                ->getResult(0),
            {k, n});
        Value rNib = b.create<arith::AndIOp>(
            loc,
            b.create<arith::ShRUIOp>(loc, rDup, t.like(sh1D, rDup.getType(), 0)),
            tiles.lit(15, rDup.getType()));
        return t.dot(
            tiles.reshape(rescale(decodeFp4(aNib), left, {m, g, 32}, 2), {m, k}),
            tiles.reshape(rescale(decodeFp4(rNib), right, {g, 32, n}, 1), {k, n}),
            false, acc);

  }
    return t.dot(tiles.reshape(rescale(lhs, left, {m, g, group}, 2), {m, k}),
                 tiles.reshape(rescale(rhs, right, {g, group, n}, 1), {k, n}),
                 false, acc);

}
Value guardedProduct(Tiles &t,Value cond,Type result,llvm::function_ref<Value(bool)> emit){
 auto branch=t.b.create<scf::IfOp>(t.loc, TypeRange{result},cond,true);
 for(bool fast:{true,false}){
   t.b.setInsertionPointToStart(fast?branch.thenBlock():branch.elseBlock());
   t.b.create<scf::YieldOp>(t.loc,emit(fast));
 }
 t.b.setInsertionPointAfter(branch);
 return branch.getResult(0);
}
} // namespace intentdsl::block
