#include "StripContraction.h"
#include "PanelProjection.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
using namespace mlir;
namespace intentdsl::block {
namespace {
// Normalize the projected range before the strip consumes it. The strip
// converts each panel ordinal back into the physical coordinate of lane 0.
struct CountPanels : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    auto span = loop->getAttrOfType<IntegerAttr>("block.counted_panels");
    if (!span)
      return failure();
    auto loc = loop.getLoc();
    auto count = [&](Value bound, int64_t bias) -> Value {
      int64_t width = span.getInt();
      if (auto constant = getConstantIntValue(bound)) {
        int64_t value = *constant + bias;
        int64_t q = value / width - (value % width < 0);
        return rw.create<arith::ConstantIntOp>(loc, q, 32);
      }
      if (bias)
        bound = rw.create<arith::AddIOp>(
            loc, bound, rw.create<arith::ConstantIntOp>(loc, bias, 64));
      Value widthValue = rw.create<arith::ConstantIntOp>(loc, width, 64);
      auto quotient = rw.create<arith::FloorDivSIOp>(loc, bound, widthValue);
      return rw.create<arith::TruncIOp>(loc, rw.getI32Type(), quotient);
    };
    Value begin = count(loop.getLowerBound(), 0);
    Value end = count(loop.getUpperBound(), span.getInt() - 1);
    auto replacement = rw.create<scf::ForOp>(
        loc, begin, end, rw.create<arith::ConstantIntOp>(loc, 1, 32),
        loop.getInitArgs());
    rw.replaceOp(loop, replacement.getResults());
    return success();
  }
};

// For a Cartesian comparison of lane coordinates, min(lhs) <= max(rhs)
// is exactly the test that at least one lane is active. Sink an exclusively
// masked SIMT dot and its epilogue so an empty tile only publishes its fill.
void guardMaskedDots(OwnerTiles &t, scf::ForOp loop) {
  for (auto sel : llvm::make_early_inc_range(loop.getBody()->getOps<arith::SelectOp>())) {
    auto cmp = sel.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || (cmp.getPredicate() != arith::CmpIPredicate::sle &&
                 cmp.getPredicate() != arith::CmpIPredicate::slt))
      continue;
    auto axis = [](Value v) -> Operation * {
      auto *op = v.getDefiningOp();
      if (!op || op->getName().stripDialect() != "tile_broadcast")
        return nullptr;
      auto from = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      auto to = dyn_cast<RankedTensorType>(v.getType());
      return from && from.getRank() == 1 && to && to.getRank() == 2 ? op : nullptr;
    };
    auto *x = axis(cmp.getLhs()), *y = axis(cmp.getRhs());
    if (!x || !y || x->getAttr("axis") == y->getAttr("axis"))
      continue;
    SmallVector<Operation *> producers;
    bool hasDot = false;
    auto visit = [&](auto &&self, Value v) -> void {
      auto *op = v.getDefiningOp();
      if (!op || op->getBlock() != sel->getBlock() || !v.hasOneUse() ||
          op->getNumRegions() || op->getNumResults() != 1 || !isPure(op))
        return;
      for (Value input : op->getOperands()) self(self, input);
      producers.push_back(op);
      if (op->getName().stripDialect() == "tile_dot" &&
          getElementTypeOrSelf(op->getOperand(0)).isF32())
        hasDot = true;
    };
    visit(visit, sel.getTrueValue());
    if (!hasDot) continue;
    OpBuilder::InsertionGuard insertion(t.b);
    t.b.setInsertionPoint(sel);
    auto bound = [&](Operation *op, StringRef algebra) {
      OpBuilder::InsertionGuard insertion(t.b);
      auto v = op->getOperand(0);
      if (loop.isDefinedOutsideOfLoop(v)) t.b.setInsertionPoint(loop);
      return t.reduce(v, algebra, 0);
    };
    Value any = t.b.create<arith::CmpIOp>(sel.getLoc(), cmp.getPredicate(),
                                          bound(x, "min"), bound(y, "max"));
    auto guard = t.b.create<scf::IfOp>(sel.getLoc(), TypeRange{sel.getType()}, any, true);
    sel.replaceAllUsesWith(guard.getResult(0));
    t.b.setInsertionPointToStart(guard.elseBlock());
    t.b.create<scf::YieldOp>(sel.getLoc(), sel.getFalseValue());
    for (auto *producer : producers)
      producer->moveBefore(guard.thenBlock(), guard.thenBlock()->end());
    sel->moveBefore(guard.thenBlock(), guard.thenBlock()->end());
    t.b.setInsertionPointToEnd(guard.thenBlock());
    t.b.create<scf::YieldOp>(sel.getLoc(), sel.getResult());
  }
}
} // namespace
SmallVector<Value> OwnerTiles::tileContribution(scf::ForOp loop, const Values &parent,
                                         Value mask,
                                         const OnlinePanelFusion *online) {
  int64_t span =
      loop->getAttrOfType<IntegerAttr>("block.contribution_width").getInt();
  bool paired = space.hasAttr("block.pair_axis");
  auto asScalar = [&](Value v, StringRef algebra) -> Value {
    auto fragment = dyn_cast<RankedTensorType>(v.getType());
    if (!fragment)
      return v;
    if (rows != logical && fragment.getRank() == 1)
      v = op("tile_prefix", v, shaped({logical}, elem(v.getType())))
              ->getResult(0);
    return reduce(v, algebra, 0);
  };
  Value lower = at(loop.getLowerBound(), parent),
        upper = at(loop.getUpperBound(), parent);
  bool full = loop->hasAttr("block.full_panels");
  StripProjection projection{*this, parent, span, mask, {}, true};
  projection.singleOwner = !paired;
  projection.full = full;
  projection.repairMaskedNaN = loop->hasAttr("block.repair_masked_nan");
  auto uniform = [&](Value v) { return asScalar(v, "min"); };
  Value width = integer(span), lo = uniform(lower), hi = asScalar(upper, "max");
  if (online && online->causalUpper) {
    Value maxBnd = asScalar(at(online->causalUpper, parent), "max");
    Value under = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                          maxBnd, hi);
    Value cap = online->causalInclusive
                    ? Value(b.create<arith::AddIOp>(loc, maxBnd, integer(1)))
                    : maxBnd;
    hi = select(under, cap, hi);
  }
  Value start =
      full ? lo
           : Value(b.create<arith::MulIOp>(
                 loc, b.create<arith::FloorDivSIOp>(loc, lo, width), width));
  SmallVector<Value> init;
  bool needLoopSeen =
      online && online->condVal && !online->causalUpper;
  bool onlineUseExp2 = false;
  Value hoistedScaleRow, hoistedScaleTile;
  if (online) {
    auto mTy = shaped({rows}, b.getF32Type());
    init.push_back(broadcast(scalar(-INFINITY), mTy));
    if (needLoopSeen) {
      auto seenTy = shaped({rows}, b.getI32Type());
      init.push_back(
          broadcast(b.create<arith::ConstantIntOp>(loc, 0, 32), seenTy));
    }
    onlineUseExp2 =
        online->isExp2 ||
        bitEnumContainsAll(online->expFlags, arith::FastMathFlags::afn);
    if (online->scaleVal && loop.isDefinedOutsideOfLoop(online->scaleVal)) {
      Value rawS = at(online->scaleVal, parent);
      if (!online->isExp2 && onlineUseExp2) {
        Value log2e =
            broadcast(scalar(1.4426950408889634f), rawS.getType());
        rawS = b.create<arith::MulFOp>(loc, rawS, log2e, online->expFlags);
      }
      hoistedScaleRow = broadcast(rawS, mTy);
      if (paired) {
        Axis sAx = isa<RankedTensorType>(rawS.getType()) ? Axis::Owner
                                                         : Axis::Scalar;
        hoistedScaleTile = projection.expand({rawS, sAx}, Axis::Both);
      } else {
        Value s1 = isa<RankedTensorType>(rawS.getType())
                       ? (cast<RankedTensorType>(rawS.getType()).getRank() == 2
                              ? op("drop_unit_owner", rawS,
                                   shaped({cast<RankedTensorType>(rawS.getType())
                                               .getDimSize(1)},
                                          elem(rawS.getType())))
                                    ->getResult(0)
                              : asScalar(rawS, "min"))
                       : rawS;
        hoistedScaleTile = broadcast(s1, shaped({span}, b.getF32Type()));
      }
    }
  }
  for (Value seed : loop.getInitArgs())
    init.push_back(broadcast(at(seed, parent), lifted(seed)));
  // Materialize the common SCF range using physical carry types.
  auto range = b.create<scf::ForOp>(loc, start, hi, integer(1), init);
  PatternRewriter rw(fn.getContext());
  bool counted = loop->hasAttr("block.counted_panels");
  if (counted) {
    range->setAttr("block.counted_panels", b.getI64IntegerAttr(span));
    auto next = std::next(range->getIterator());
    rw.setInsertionPoint(range);
    if (failed(CountPanels(fn.getContext()).matchAndRewrite(range, rw)))
      llvm_unreachable("counted panel range requires a span");
    range = cast<scf::ForOp>(&*std::prev(next));
  }
  auto [l, points] = stripMineOwner(rw, range, span, counted ? hi : Value());
  l->setAttr(symbol("runtime_range"), b.getUnitAttr());
  l->setAttr("block.contribution_width", b.getI64IntegerAttr(span));
  b.setInsertionPoint(points);
  Value base = points.getLowerBound();
  projection.base = base;
  Value token = projection.panelDomain(
      lo, hi, lower, upper, !paired || loop->hasAttr("block.uniform_tokens"));
  Value any = projection.mask(Axis::Member);
  Value live = projection.mask(Axis::Both);
  projection.placements[loop.getInductionVar()] = {token, Axis::Member};
  llvm::SmallPtrSet<Operation *, 16> folded;
  Operation *onlineAnchor = nullptr;
  Value onlineMNew, onlineSeenNew, onlineAlpha;
  if (online) {
    onlineAnchor = online->guardOp ? online->guardOp : online->expOp;
    folded.insert(onlineAnchor);
    folded.insert(online->subOp);
    if (online->mulOp)
      folded.insert(online->mulOp);
    if (onlineAnchor != online->expOp)
      folded.insert(online->expOp);
  }
  llvm::SmallPtrSet<Operation *, 4> mmaProducts;
  auto yielded = loop.getBody()->getTerminator()->getOperands();
  for (Value r : yielded) {
    auto *comb = r.getDefiningOp();
    folded.insert(comb);
    if (comb->hasAttr("block.masked_dot_update")) {
      auto *product = comb->getOperand(1).getDefiningOp();
      mmaProducts.insert(product);
      folded.insert(product);
      for (Value input : product->getOperands())
        if (auto *op = input.getDefiningOp();
            isa_and_nonnull<kir::OwnerLaneSplat>(op) &&
            input.hasOneUse()) {
          folded.insert(op);
          if (auto *ext = op->getOperand(0).getDefiningOp();
              ext && isa<arith::ExtFOp>(ext) && op->getOperand(0).hasOneUse())
            folded.insert(ext);
        }
    }
  }
  for (auto &o : *loop.getBody())
    if (o.hasAttr("block.pair_dot")) {
      auto *product = o.getOperand(0).getDefiningOp();
      mmaProducts.insert(product);
      folded.insert(product);
    }
  for (auto &o : loop.getBody()->without_terminator())
    if (isa<arith::ExtFOp>(o) && o.getOperand(0).getDefiningOp() &&
        isa<kir::OwnerSlice>(o.getOperand(0).getDefiningOp()) &&
        !o.use_empty() &&
        llvm::all_of(o.getUsers(),
                     [&](Operation *u) { return mmaProducts.contains(u); }))
      folded.insert(&o);
  BlockArgument pairOwner;
  if (auto pairAttr = space.getAttrOfType<IntegerAttr>("block.pair_axis"))
    pairOwner = space.getRegion(0).front().getArgument(pairAttr.getInt());
  DenseMap<Value, int64_t> payloads;
  DenseSet<Value> sharedIndices;
  loop.walk([&](Operation *op) {
    for (Value v : op->getResults()) {
      if (isa<RankedTensorType>(v.getType()))
        payloads[v] = std::max<int64_t>(
            1, llvm::PowerOf2Ceil(kir::memberExtent(fn, v, "block.shape")));
      if (paired && v.getType().isIndex() &&
          sharedCoordinate(v, pairOwner, loop, logical))
        sharedIndices.insert(v);
    }
  });
  projection.payloads = &payloads;
  projection.shared = &sharedIndices;
  projection.deferred = &folded;
  // The handles are SSA operands so replacements automatically update the
  // inputs of contractions and of the online algebra across local rewrites.
  OpBuilder anchors(loop.getBody()->getTerminator());
  auto anchorsOp = anchors.create<UnrealizedConversionCastOp>(loc, TypeRange{},
                                                              ValueRange{});
  auto hold = [&](Value v) -> unsigned {
    unsigned n = anchorsOp->getNumOperands();
    anchorsOp->insertOperands(n, v);
    return n;
  };
  auto saved = [&](unsigned i) { return anchorsOp->getOperand(i); };
  DenseMap<Operation *, StripDotInputs> updates, dots;
  for (Value r : yielded) {
    Operation *comb = r.getDefiningOp();
    if (paired && comb->hasAttr("block.masked_dot_update")) {
      auto inputs = *tileAccumulate(comb->getOperand(1), loop);
      updates.try_emplace(comb,
                          StripDotInputs{hold(inputs.weights), hold(inputs.values)});
    }
  }
  for (auto &site : loop.getBody()->without_terminator())
    if (site.hasAttr("block.pair_dot")) {
      auto inputs = *intentdsl::block::tileDot(&site, loop);
      dots.try_emplace(&site,
                       StripDotInputs{hold(inputs.rows), hold(inputs.tokens)});
    }
  unsigned score = 0, condition = 0;
  if (online) {
    score = hold(online->scoreVal);
    if (online->condVal)
      condition = hold(online->condVal);
  }
  if (onlineAnchor)
    onlineAnchor->walk([&](Operation *op) {
      if (op != onlineAnchor)
        folded.insert(op);
    });
  points.getRegion().takeBody(loop.getRegion());
  b.setInsertionPoint(points);
  projection.destination = points;
  auto rescale = [&](Operation &old, PatternRewriter &rw) {
    Value sTile =
        paired ? projection.expand(projection.get(saved(score)), Axis::Both)
               : projection.uniform(projection.get(saved(score))).value;
    if (!isa<RankedTensorType>(sTile.getType()))
      sTile = broadcast(sTile, shaped({span}, b.getF32Type()));
    Value validMask;
    if (online->condVal) {
      Value cTile = paired ? projection.expand(projection.get(saved(condition)), Axis::Both)
                 : projection.uniform(projection.get(saved(condition))).value;
      validMask = broadcast(
          cTile, cast<RankedTensorType>(sTile.getType()).clone(b.getI1Type()));
    }
    if (!full) {
      Value domMask = paired ? live : any;
      validMask = validMask
                      ? Value(b.create<arith::AndIOp>(loc, validMask, domMask))
                      : domMask;
    }
    Value negInfTile = broadcast(scalar(-INFINITY), sTile.getType());
    Value sMasked = validMask ? select(validMask, sTile, negInfTile) : sTile;
    Value mPrev = l.getRegionIterArgs()[0];
    if (needLoopSeen) {
      Value seenPrev = l.getRegionIterArgs()[1];
      Value rowValid =
          validMask ? broadcast(reduce(castElement(validMask, b.getI32Type()),
                                       "max", paired ? 1 : 0),
                                seenPrev.getType())
                    : broadcast(b.create<arith::ConstantIntOp>(loc, 1, 32),
                                seenPrev.getType());
      onlineSeenNew = b.create<arith::OrIOp>(loc, seenPrev, rowValid);
    }
    Value mPanel = broadcast(reduce(sMasked, "max", paired ? 1 : 0),
                             mPrev.getType());
    onlineMNew =
        b.create<arith::MaxNumFOp>(loc, mPrev, mPanel, online->maxFlags);
    Value negInfRow = broadcast(scalar(-INFINITY), onlineMNew.getType());
    Value zeroRow = broadcast(scalar(0.f), onlineMNew.getType());
    Value prevNegInf = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                               mPrev, negInfRow);
    Value allMasked = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                              onlineMNew, negInfRow);
    Value mSafe = select(allMasked, zeroRow, onlineMNew);
    Value mDiff = b.create<arith::SubFOp>(loc, mPrev, mSafe, online->subFlags);
    if (hoistedScaleRow) {
      mDiff = b.create<arith::MulFOp>(loc, mDiff, hoistedScaleRow,
                                      online->scaleFlags);
    } else if (online->scaleVal) {
      Value sRow = broadcast(projection.get(online->scaleVal).value, mDiff.getType());
      mDiff = b.create<arith::MulFOp>(loc, mDiff, sRow, online->scaleFlags);
      if (!online->isExp2 && onlineUseExp2)
        mDiff = b.create<arith::MulFOp>(
            loc, mDiff, broadcast(scalar(1.4426950408889634f), mDiff.getType()),
            online->expFlags);
    } else if (!online->isExp2 && onlineUseExp2) {
      mDiff = b.create<arith::MulFOp>(
          loc, mDiff, broadcast(scalar(1.4426950408889634f), mDiff.getType()),
          online->expFlags);
    }
    Value rawAlpha =
        onlineUseExp2
            ? Value(b.create<math::Exp2Op>(loc, mDiff, online->expFlags))
            : Value(b.create<math::ExpOp>(loc, mDiff, online->expFlags));
    onlineAlpha = select(prevNegInf, zeroRow, rawAlpha);
    Value mSafeTile =
        paired ? projection.expand({mSafe, Axis::Owner}, Axis::Both)
               : broadcast(projection.uniform({mSafe, Axis::Owner}).value, sTile.getType());
    Value sShift =
        b.create<arith::SubFOp>(loc, sTile, mSafeTile, online->subFlags);
    if (hoistedScaleTile) {
      sShift = b.create<arith::MulFOp>(loc, sShift, hoistedScaleTile,
                                       online->scaleFlags);
    } else if (online->scaleVal) {
      auto sFrag = projection.get(online->scaleVal);
      Value sTileScale = paired
                             ? projection.expand(sFrag, Axis::Both)
                             : broadcast(projection.uniform(sFrag).value,
                                         sShift.getType());
      sShift = b.create<arith::MulFOp>(loc, sShift,
                                       broadcast(sTileScale, sShift.getType()),
                                       online->scaleFlags);
      if (!online->isExp2 && onlineUseExp2)
        sShift = b.create<arith::MulFOp>(
            loc, sShift,
            broadcast(scalar(1.4426950408889634f), sShift.getType()),
            online->expFlags);
    } else if (!online->isExp2 && onlineUseExp2) {
      sShift = b.create<arith::MulFOp>(
          loc, sShift, broadcast(scalar(1.4426950408889634f), sShift.getType()),
          online->expFlags);
    }
    Value wRaw =
        onlineUseExp2
            ? Value(b.create<math::Exp2Op>(loc, sShift, online->expFlags))
            : Value(b.create<math::ExpOp>(loc, sShift, online->expFlags));
    Value zeroTile = broadcast(scalar(0.f), sTile.getType());
    Value wTile = validMask ? select(validMask, wRaw, zeroTile) : wRaw;

    projection.replace(&old, wTile, paired ? Axis::Both : Axis::Member, rw);
    return success();
  };
  RewritePatternSet patterns(fn.getContext());
  auto *ctx = fn.getContext();
  populateStripProjection(patterns, projection);
  unsigned onlineHead = online ? (needLoopSeen ? 2u : 1u) : 0u;
  auto accIterArgs = l.getRegionIterArgs().drop_front(onlineHead);
  arith::FastMathFlags scaleFlags =
      online ? online->subFlags | online->expFlags : arith::FastMathFlags::none;
  populateStripContractions(patterns, projection, anchorsOp, dots, updates,
                            accIterArgs, onlineAlpha, scaleFlags,
                            loop->hasAttr("block.ordered_members"));
  auto guardedWeight = [&](scf::IfOp op, PatternRewriter &rw) {
    return op == onlineAnchor ? rescale(*op, rw) : failure();
  };
  auto weight = [&](Operation *op, PatternRewriter &rw) {
    return op == onlineAnchor ? rescale(*op, rw) : failure();
  };
  if (onlineAnchor) {
    patterns.add<PanelProjection<scf::IfOp>>(ctx, 2, guardedWeight);
    patterns.add<PanelElementwise>(ctx, weight);
  }
  walkAndApplyPatterns(points, FrozenRewritePatternSet(std::move(patterns)));
  SmallVector<Value> next;
  if (online) {
    next.push_back(onlineMNew);
    if (needLoopSeen)
      next.push_back(onlineSeenNew);
  }
  for (auto [ret, carry] : llvm::zip_equal(yielded, accIterArgs)) {
    if (projection.placements.contains(ret)) {
      next.push_back(projection.get(ret).value);
      continue;
    }
    auto *comb = ret.getDefiningOp();
    auto combFlags = kir::getFastMathFlags(comb);
    Value acc = carry;
    if (online)
      acc = b.create<arith::MulFOp>(
          loc, acc, broadcast(onlineAlpha, acc.getType(), 0),
          combFlags & scaleFlags);
    auto rhs = comb->getOperand(1);
    auto rhsFragment = projection.get(rhs);
    auto x = paired ? projection.expand(rhsFragment, Axis::Both)
                    : projection.uniform(rhsFragment).value;
    Value keep = paired ? live : any;
    if (!isa<RankedTensorType>(x.getType()))
      x = broadcast(x, shaped({span}, elem(x.getType())));
    bool max = isa<arith::MaxNumFOp>(comb);
    Value term =
        full ? x
             : select(keep, x,
                      broadcast(scalar(max ? -INFINITY : 0.f), x.getType()));
    auto partial = reduce(term, max ? "max" : "sum", paired ? 1 : 0);
    partial = broadcast(partial, acc.getType(),
                        !paired && isa<ShapedType>(rhs.getType()) ? 1 : 0);
    next.push_back(
        max ? Value(b.create<arith::MaxNumFOp>(loc, acc, partial, combFlags))
            : Value(b.create<arith::AddFOp>(loc, acc, partial, combFlags)));
  }
  l.getBody()->getTerminator()->erase();
  points.erase();
  b.setInsertionPointToEnd(l.getBody());
  b.create<scf::YieldOp>(loc, next);
  if (paired && fn->getAttrOfType<StringAttr>("kir.matmul_precision") != "high")
    guardMaskedDots(*this, l);
  b.setInsertionPointAfter(l);
  if (!online)
    return SmallVector<Value>(l.getResults());
  Value finalM = l.getResult(0);
  auto rowI64Ty = shaped({rows}, b.getI64Type());
  auto rowI1Ty = shaped({rows}, b.getI1Type());
  Value hasValid;
  if (needLoopSeen) {
    Value finalSeen = l.getResult(1);
    Value zeroSeen = broadcast(b.create<arith::ConstantIntOp>(loc, 0, 32),
                               finalSeen.getType());
    hasValid = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, finalSeen,
                                       zeroSeen);
  } else {
    Value loRow = broadcast(widen(lower), rowI64Ty);
    Value hiRow = broadcast(widen(upper), rowI64Ty);
    hasValid =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, loRow, hiRow);
    if (online->causalUpper) {
      Value cuRow = broadcast(widen(at(online->causalUpper, parent)), rowI64Ty);
      Value zeroI64 = broadcast(integer(0), rowI64Ty);
      Value cuOk = b.create<arith::CmpIOp>(
          loc,
          online->causalInclusive ? arith::CmpIPredicate::sge
                                  : arith::CmpIPredicate::sgt,
          cuRow, zeroI64);
      hasValid = b.create<arith::AndIOp>(loc, hasValid, cuOk);
    }
    hasValid = broadcast(hasValid, rowI1Ty);
  }
  Value negInfM = broadcast(scalar(-INFINITY), finalM.getType());
  Value mIsNegInf =
      b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, finalM, negInfM);
  Value allValidNegInf = b.create<arith::AndIOp>(loc, hasValid, mIsNegInf);
  SmallVector<Value> outs{finalM};
  for (Value res : l.getResults().drop_front(onlineHead)) {
    auto resTy = cast<RankedTensorType>(res.getType());
    Value nanMask = resTy.getRank() == 2
                        ? broadcast(allValidNegInf, resTy.clone(b.getI1Type()), 0)
                        : allValidNegInf;
    outs.push_back(b.create<arith::SelectOp>(
        loc, nanMask, broadcast(scalar(NAN), resTy), res));
  }
  return outs;
}
} // namespace intentdsl::block
