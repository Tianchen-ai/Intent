#include "PanelTiling.h"

namespace intentdsl::dsa::panel {
void PanelTiling::combine(scf::YieldOp yield, Strip &s) {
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
  for (auto [i, iter] : llvm::enumerate(s.points.getRegionIterArgs())) {
    auto dest = tile(iter);
    if (!dest)
      continue;
    auto *comb = yield.getOperand(i).getDefiningOp();
    if (!comb || comb->getNumOperands() != 2 ||
        !llvm::is_contained(comb->getOperands(), iter)) {
      yield.emitError("placed recurrence has no binary update");
      invalid = true;
      return;
    }
    unsigned arg = comb->getOperand(0) == iter ? 0 : 1;
    Value term = comb->getOperand(1 - arg);
    if (!dest->members) {
      auto src = tile(term);
      if (!src) {
        comb->emitError("missing placed row reduction input");
        invalid = true;
        return;
      }
      auto individual = [&] {
        forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
          auto [lo, hi] = range(r);
          Value out = offset(dest->buffer, r);
          emitPanelReduction(b, *comb, out, reduceScratch,
                             offset(src->buffer, add(mul(r, cI64(S)), lo)),
                             cI64(1), cI64(S), sub(hi, lo),
                             loadAt(out, cI64(0)), arg);
        });
        fence(FenceScope::All);
      };
      auto identity = comb->getAttrOfType<FloatAttr>("dsa.inactive_value");
      if (!isa<arith::AddFOp, arith::MaxNumFOp>(comb)) {
        individual();
        continue;
      }
      auto dense = [&](Value input) {
        emitPanelReduction(b, *comb, panelRedOut, panelWork, input, cI64(M),
                           cI64(S), cI64(S), {}, arg);
        fence(FenceScope::Compute);
        SmallVector<Value> ins{dest->buffer, panelRedOut};
        if (arg)
          std::swap(ins[0], ins[1]);
        emitLocalApply(b, *comb, dest->buffer, cI64(M), true, ins);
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
      continue;
    }
    auto generic = [&] {
      forLoop(cI64(0), cI64(M), cI64(1), [&](Value r) {
        auto [lo, hi] = range(r);
        auto out = offset(dest->buffer, mul(r, cI64(dest->pitch)));
        emitPanelMemberFold(b, loc, out, cI64(1), cI64(dest->pitch),
                            cI64(dest->members), sub(hi, lo), true,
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
    if (prod && isa<arith::AddFOp>(comb)) {
      auto a = tile(panelSource(prod.getLhs())),
           c = tile(panelSource(prod.getRhs()));
      if (a && a->transpose)
        std::swap(a, c);
      if (a && c && c->transpose && a->owner && a->token && !a->members &&
          cast<MemRefType>(a->buffer.getType()).getElementType() == halfTy) {
        auto dense = [&](Value lhs) {
          product(dest->buffer, lhs, c->transpose, S, dest->pitch, true);
        };
        ifThenElse(
            s.full, {}, [&] { dense(a->buffer); },
            [&] {
              auto padded = [&] {
                dense(padInput(a->buffer, b.create<arith::ConstantOp>(
                                              loc, b.getZeroAttr(halfTy))));
              };
              if (!s.window) {
                padded();
                return;
              }
              // The other operand is shared between rows. Zero-padding the
              // row-specific operand preserves an absent product only for
              // finite partners. Otherwise execute the exact, bounded
              // reduction.
              Value finite =
                  b.create<FinitePanelOp>(loc, b.getI1Type(), c->transpose,
                                          magScratch, cI64(S * dest->pitch));
              ifThenElse(finite, {}, padded, generic);
            });
        continue;
      }
    }
    generic();
  }
}

namespace {
struct PlaceYield : OpRewritePattern<scf::YieldOp> {
  PlaceYield(MLIRContext *ctx, PanelTiling &t) : OpRewritePattern(ctx), t(t) {}
  LogicalResult matchAndRewrite(scf::YieldOp op,
                                PatternRewriter &rw) const override {
    auto *s = t.stripFor(op);
    if (!s || op->getParentOp() != s->points || !op.getNumOperands())
      return failure();
    OpBuilder::InsertionGuard guard(t.b);
    t.b.setInsertionPoint(op);
    t.combine(op, *s);
    rw.modifyOpInPlace(op, [&] {
      for (auto [i, arg] : llvm::enumerate(s->points.getRegionIterArgs()))
        if (t.tile(arg))
          op->setOperand(i, arg);
    });
    return success();
  }
  PanelTiling &t;
};
} // namespace

void populateCarryPatterns(RewritePatternSet &patterns, PanelTiling &tiling) {
  patterns.add<PlaceYield>(patterns.getContext(), tiling);
}

} // namespace intentdsl::dsa::panel
