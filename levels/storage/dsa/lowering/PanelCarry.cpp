#include "PanelTiling.h"

namespace intentdsl::dsa::panel {
LogicalResult PanelTiling::bufferizeUpdate(Operation *comb, Strip &s,
                                           Value iter, const Tile &dest,
                                           unsigned arg) {
  auto range = [&](Value r) {
    Value lo = cI64(0), hi = s.count;
    if (s.window) {
      lo = min(hi, max(lo, sub(loadAt(s.lower, r), s.start)));
      hi = max(lo, min(hi, sub(loadAt(s.upper, r), s.start)));
    }
    return std::pair{lo, hi};
  };
  auto padInput = [&](Value src, Value fill) {
    Value out = nramPtr(padding, cI64(0), fill.getType());
    fillVec(out, cI64(M * S), fill);
    fence(FenceScope::Compute);
    forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
      auto [lo, hi] = range(r);
      ifThen(lt(lo, hi), [&] {
        Value begin = add(mul(r, cI64(S)), lo);
        transfer(offset(out, begin), offset(src, begin), sub(hi, lo));
      });
    });
    fence(FenceScope::Transfer);
    return out;
  };
  Value term = comb->getOperand(1 - arg);
  if (!dest.members) {
    auto src = tile(term);
    if (!src) {
      return comb->emitOpError("missing placed row reduction input");
    }
    if (s.tiles->hasAttr("dsa.online_math")) {
      updateOnlineMass(*comb, s, dest.buffer, src->buffer);
      return success();
    }
    auto individual = [&] {
      forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
        auto [lo, hi] = range(r);
        Value out = offset(dest.buffer, r);
        emitPanelReduction(b, *comb, out, reduceScratch,
                           offset(src->buffer, add(mul(r, cI64(S)), lo)),
                           cI64(1), cI64(S), sub(hi, lo), loadAt(out, cI64(0)),
                           arg);
      });
      fence(FenceScope::All);
    };
    auto identity = comb->getAttrOfType<FloatAttr>("dsa.inactive_value");
    if (!isa<arith::AddFOp, arith::MaxNumFOp>(comb)) {
      individual();
      return success();
    }
    auto dense = [&](Value input) {
      emitPanelReduction(b, *comb, panelRedOut, panelWork, input, cI64(M),
                         cI64(S), cI64(S), {}, arg);
      fence(FenceScope::Compute);
      SmallVector<Value> ins{dest.buffer, panelRedOut};
      if (arg)
        std::swap(ins[0], ins[1]);
      emitLocalMap(b, *comb, dest.buffer, cI64(M), true, ins);
      fence(FenceScope::Compute);
    };
    ifThenElse(
        s.full, {}, [&] { dense(src->buffer); },
        [&] {
          if (!identity) {
            individual();
            return;
          }
          Value pad = b.create<arith::ConstantOp>(loc, identity);
          dense(padInput(src->buffer, pad));
        });
    return success();
  }
  auto generic = [&] {
    forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
      auto [lo, hi] = range(r);
      auto out = offset(dest.buffer, mul(r, cI64(dest.pitch)));
      emitPanelMemberFold(b, loc, out, cI64(1), cI64(dest.pitch),
                          cI64(dest.members), sub(hi, lo), true,
                          [&](Value, Value f, Value k, Value carry) {
                            IRMapping map;
                            map.map(iter, carry);
                            map.map(term, at(term, &s, r, add(lo, k), f));
                            auto scalar = b.clone(*comb, map);
                            scalar->getResult(0).setType(carry.getType());
                            return scalar->getResult(0);
                          });
    });
    fence(FenceScope::All);
  };
  auto prod = term.getDefiningOp<arith::MulFOp>();
  if (prod && prod->hasAttr("dsa.inactive_value")) {
    auto a = tile(panelSource(prod.getLhs())),
         c = tile(panelSource(prod.getRhs()));
    if (a && a->transpose)
      std::swap(a, c);
    if (a && c && c->transpose && a->owner && a->token && !a->members &&
        cast<MemRefType>(a->buffer.getType()).getElementType() == halfTy) {
      auto dense = [&](Value lhs) {
        product(prod, dest.buffer, lhs, c->transpose, S, dest.pitch, true);
      };
      auto panel = [&] {
        ifThenElse(
            s.full, {}, [&] { dense(a->buffer); },
            [&] {
              auto padded = [&] {
                dense(
                    padInput(a->buffer, b.create<arith::ConstantOp>(
                                            loc, prod->getAttrOfType<TypedAttr>(
                                                     "dsa.inactive_value"))));
              };
              if (s.boundedValues ||
                  !prod->hasAttr("dsa.check_padding_partner")) {
                padded();
                return;
              }
              // The other operand is shared between rows. Zero-padding the
              // row-specific operand preserves an absent product only for
              // finite partners. Otherwise execute the exact, bounded
              // reduction.
              Value finite =
                  b.create<FinitePanelOp>(loc, b.getI1Type(), c->transpose,
                                          magScratch, cI64(S * dest.pitch));
              ifThenElse(finite, {}, padded, generic);
            });
      };
      if (s.boundedValues)
        ifThenElse(s.boundedValues, {}, panel, generic);
      else
        panel();
      return success();
    }
  }
  generic();
  return success();
}

namespace {
// A single producer updates its own placed iteration argument. Keep writes at
// the yield so earlier source operations still observe the incoming values.
struct PlaceUpdate : RewritePattern {
  PlaceUpdate(MLIRContext *ctx, PanelTiling &tiling)
      : RewritePattern(MatchAnyOpTypeTag(), 2, ctx), tiling(tiling) {}
  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rw) const override {
    if (op->getNumOperands() != 2 || op->getNumResults() != 1 ||
        op->getNumRegions() || !op->hasOneUse() || !isMemoryEffectFree(op))
      return failure();
    auto *s = tiling.stripFor(op);
    if (!s || op->getBlock() != s->points.getBody())
      return failure();
    OpOperand &use = *op->use_begin();
    auto yield = dyn_cast<scf::YieldOp>(use.getOwner());
    if (!yield || yield->getParentOp() != s->points)
      return failure();
    Value iter = s->points.getRegionIterArgs()[use.getOperandNumber()];
    auto dest = tiling.tile(iter);
    if (!dest || llvm::count(op->getOperands(), iter) != 1)
      return failure();
    auto online = s->tiles->getAttrOfType<IntegerAttr>("dsa.online_mass_result");
    if (online && online.getInt() == use.getOperandNumber()) {
      rw.replaceOp(op, iter);
      return success();
    }
    OpBuilder::InsertionGuard guard(tiling.b);
    tiling.b.setInsertionPoint(yield);
    if (failed(tiling.bufferizeUpdate(op, *s, iter, *dest,
                                      op->getOperand(0) == iter ? 0 : 1)))
      return failure();
    rw.replaceOp(op, iter);
    return success();
  }
  PanelTiling &tiling;
};
} // namespace

void populateCarryPatterns(RewritePatternSet &patterns, PanelTiling &tiling) {
  patterns.add<PlaceUpdate>(patterns.getContext(), tiling);
}

} // namespace intentdsl::dsa::panel
