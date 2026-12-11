#include "PanelTiling.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"

namespace intentdsl::dsa::panel {
void PanelTiling::product(arith::MulFOp productOp, Value outF32, Value lhsHalf,
                          Value rhsFilterMajor, int64_t Kdim, int64_t Cdim,
                          bool accumulate) {
  auto runWram = [&](bool guardedWindow) {
    auto contract = [&](Value dst, Value rhs, bool carry) {
      emitPanelContract(b, *productOp, dst, lhsHalf, rhs, filter, M,
                        bankColumns, Kdim, carry, guardedWindow);
    };
    if (Cdim == bankColumns) {
      fence(FenceScope::Compute);
      transfer(filter, rhsFilterMajor, cI64(bankColumns * Kdim));
      contract(outF32, rhsFilterMajor, accumulate);
      fence(FenceScope::Compute);
    } else if (Cdim < bankColumns) {
      Value padNram = nramPtr(
          storage,
          cI64(layout().getAs<IntegerAttr>("conversion_offset").getInt()),
          halfTy);
      fillVec(padNram, cI64(bankColumns * Kdim),
              b.create<arith::ConstantOp>(loc, b.getZeroAttr(halfTy)));
      transfer(padNram, rhsFilterMajor, cI64(Cdim * Kdim));
      fence(FenceScope::Transfer);
      transfer(filter, padNram, cI64(bankColumns * Kdim));
      contract(convTmp, padNram, false);
      fence(FenceScope::Compute);
      forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
        Value dstRow = makeAddr(outF32, {r}, {cI64(Cdim)});
        Value srcRow = makeAddr(convTmp, {r}, {cI64(bankColumns)});
        if (accumulate)
          addStrip(dstRow, dstRow, srcRow, cI64(Cdim));
        else
          transfer(dstRow, srcRow, cI64(Cdim));
      });
      fence(FenceScope::Compute);
    } else {
      forLoop(cI64(0), cI64(Cdim), cI64(bankColumns), [&](Value fOff) {
        Value fltSrc = makeAddr(rhsFilterMajor, {fOff}, {cI64(Kdim)});
        fence(FenceScope::Compute);
        transfer(filter, fltSrc, cI64(bankColumns * Kdim));
        contract(convTmp, fltSrc, false);
        fence(FenceScope::Compute);
        forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
          Value dstRow = makeAddr(outF32, {r, fOff}, {cI64(Cdim), cI64(1)});
          Value srcRow = makeAddr(convTmp, {r}, {cI64(bankColumns)});
          if (accumulate)
            addStrip(dstRow, dstRow, srcRow, cI64(bankColumns));
          else
            transfer(dstRow, srcRow, cI64(bankColumns));
        });
      });
    }
  };

  if (halfTy.isBF16() && !kir::permitsBf16Dot(productOp)) {
    fence(FenceScope::Compute);
    auto scratch = layout().getAs<IntegerAttr>("guard_elements");
    Value okL =
        b.create<NormalProductPanelOp>(loc, b.getI1Type(), lhsHalf, magScratch,
                                       flagScratch, cI64(M * Kdim), scratch);
    Value okR = b.create<NormalProductPanelOp>(
        loc, b.getI1Type(), rhsFilterMajor, magScratch, flagScratch,
        cI64(Cdim * Kdim), scratch);
    Value bothOk = b.create<arith::AndIOp>(loc, okL, okR);
    ifThenElse(
        bothOk, {}, [&]() { runWram(/*guardedWindow=*/true); },
        [&]() {
          if (!accumulate)
            fillVec(outF32, cI64(M * Cdim), cF32(0.0f));
          fence(FenceScope::Compute);
          emitPanelContract(b, *productOp, outF32, lhsHalf, rhsFilterMajor,
                            filter, M, Cdim, Kdim, /*accumulate=*/true, /*guarded=*/false,
                            /*preserveSubnormals=*/true);
        });
  } else {
    runWram(/*guardedWindow=*/false);
  }
}
} // namespace intentdsl::dsa::panel
