#include "StripProjection.h"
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
  bool transMma = false;
  if (access.minMmaRows > 0 && paired && (!online || !online->condVal) && full &&
      rows < access.minMmaRows && span >= access.minMmaRows &&
      !loop->hasAttr("block.ordered_members") &&
      !loop->hasAttr("block.repair_masked_nan")) {
    bool okDims = true;
    unsigned dotCount = 0;
    for (auto &o : loop.getBody()->without_terminator()) {
      if (o.hasAttr("block.pair_dot")) {
        ++dotCount;
        auto ops = intentdsl::block::tileDot(&o, loop);
        if (!ops) {
          okDims = false;
          break;
        }
        auto qTy = dyn_cast<RankedTensorType>(at(ops->rows, parent).getType());
        if (!qTy || qTy.getRank() != 2 || qTy.getDimSize(1) < access.minMmaRows) {
          okDims = false;
          break;
        }
      }
    }
    for (Value r : loop.getBody()->getTerminator()->getOperands()) {
      auto *comb = r.getDefiningOp();
      if (comb && comb->hasAttr("block.masked_dot_update")) {
        auto rt = dyn_cast<RankedTensorType>(lifted(r));
        if (!rt || rt.getRank() != 2 || rt.getDimSize(1) < access.minMmaRows) {
          okDims = false;
          break;
        }
      }
    }
    transMma = okDims && dotCount > 0;
  }
  int tokAxis = transMma ? 0 : 1;
  StripProjection projection{*this, parent, span, mask, {}, true};
  projection.singleOwner = !paired;
  projection.memberFirst = transMma;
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
  SmallVector<Type> types;
  bool needLoopSeen =
      online && online->condVal && !online->causalUpper;
  bool onlineUseExp2 = false;
  Value hoistedScaleRow, hoistedScaleTile;
  if (online) {
    auto mTy = shaped({rows}, b.getF32Type());
    init.push_back(broadcast(scalar(-INFINITY), mTy));
    types.push_back(mTy);
    if (needLoopSeen) {
      auto seenTy = shaped({rows}, b.getI32Type());
      init.push_back(
          broadcast(b.create<arith::ConstantIntOp>(loc, 0, 32), seenTy));
      types.push_back(seenTy);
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
  llvm::DenseMap<Value, Value> hoistedTransQ;
  if (transMma) {
    for (auto &o : loop.getBody()->without_terminator()) {
      if (!o.hasAttr("block.pair_dot"))
        continue;
      auto ops = *intentdsl::block::tileDot(&o, loop);
      if (hoistedTransQ.count(ops.rows))
        continue;
      Value qVal = at(ops.rows, parent);
      auto qTy = cast<RankedTensorType>(qVal.getType());
      Value qt =
          op("transpose", qVal,
             shaped({qTy.getDimSize(1), qTy.getDimSize(0)},
                    qTy.getElementType()))
              ->getResult(0);
      hoistedTransQ[ops.rows] = qt;
    }
  }
  auto yieldedEarly = loop.getBody()->getTerminator()->getOperands();
  SmallVector<bool> carryTransposed;
  for (auto [idx, v] : llvm::enumerate(loop.getInitArgs())) {
    auto *comb = yieldedEarly[idx].getDefiningOp();
    bool isMatCarry =
        transMma && comb && comb->hasAttr("block.masked_dot_update");
    carryTransposed.push_back(isMatCarry);
    auto t = lifted(v);
    Value iv = at(v, parent);
    if (isMatCarry) {
      auto rt = cast<RankedTensorType>(t);
      auto tt = shaped({rt.getDimSize(1), rt.getDimSize(0)},
                       rt.getElementType());
      if (auto ivTy = dyn_cast<RankedTensorType>(iv.getType());
          ivTy && ivTy.getRank() == 2)
        iv = op("transpose", iv, tt)->getResult(0);
      t = tt;
    }
    init.push_back(broadcast(iv, t));
    types.push_back(t);
  }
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
  struct UpdateOperands {
    unsigned weights, values;
    bool masked;
    Value view;
    int64_t axis = 0;
    SmallVector<Value> coords;
  };
  DenseMap<Operation *, UpdateOperands> updates;
  for (Value r : yielded) {
    Operation *comb = r.getDefiningOp();
    if (!paired || !comb->hasAttr("block.masked_dot_update"))
      continue;
    auto operands = *tileAccumulate(comb->getOperand(1), loop);
    auto rounding = operands.weights.getDefiningOp<arith::TruncFOp>();
    UpdateOperands info{hold(operands.weights),
                        hold(operands.values),
                        online && rounding &&
                            rounding.getIn() == online->weightVal,
                        {},
                        0,
                        {}};
    if (auto rd = operands.values.getDefiningOp<kir::OwnerSlice>();
        rd && llvm::all_of(rd.getOwnerIndices(), [&](Value v) {
          return v == loop.getInductionVar() || loop.isDefinedOutsideOfLoop(v);
        })) {
      info.view = rd.getOwnerView();
      info.axis = rd.getMemberAxis();
      for (auto v : rd.getOwnerIndices())
        info.coords.push_back(v == loop.getInductionVar() ? Value() : v);
    }
    updates.try_emplace(comb, std::move(info));
  }
  DenseMap<Operation *, std::pair<unsigned, unsigned>> dots;
  for (auto &site : loop.getBody()->without_terminator())
    if (site.hasAttr("block.pair_dot")) {
      auto operands = *tileDot(&site, loop);
      dots[&site] = {hold(operands.rows), hold(operands.tokens)};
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
    Value mPanel = broadcast(reduce(sMasked, "max", paired ? tokAxis : 0),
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
  auto contract = [&](kir::OwnerLaneSum old, PatternRewriter &rw) {
    if (folded.contains(old))
      return failure();
    auto it = dots.find(old);
    if (it == dots.end())
      return failure();
    auto [r, k] = it->second;
    Value lhs = projection.get(saved(r)).value;
    Value rhs = projection.get(saved(k)).value;
    Value result = transMma ? dot(rhs, hoistedTransQ.lookup(saved(r)), false)
                            : dot(lhs, rhs, true);
    projection.replace(old, result, Axis::Both, rw);
    return success();
  };
  RewritePatternSet patterns(fn.getContext());
  auto *ctx = fn.getContext();
  populateStripProjection(patterns, projection);
  patterns.add<PanelProjection<kir::OwnerLaneSum, OpInterfaceRewritePattern>>(
      ctx, 1, contract);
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
  unsigned onlineHead = online ? (needLoopSeen ? 2u : 1u) : 0u;
  if (online) {
    next.push_back(onlineMNew);
    if (needLoopSeen)
      next.push_back(onlineSeenNew);
  }
  auto accIterArgs = l.getRegionIterArgs().drop_front(onlineHead);
  for (auto [idx, ret, rawAcc] : llvm::enumerate(yielded, accIterArgs)) {
    auto *comb = ret.getDefiningOp();
    auto combFlags = intentdsl::kir::getFastMathFlags(comb);
    bool isMatCarry = carryTransposed[idx];
    Value acc =
        online ? Value(b.create<arith::MulFOp>(
                     loc, rawAcc,
                     broadcast(onlineAlpha, rawAcc.getType(),
                               isMatCarry ? 1 : 0),
                     combFlags & (online->subFlags | online->expFlags)))
               : rawAcc;
    auto rhs = comb->getOperand(1);
    if (paired && comb->hasAttr("block.masked_dot_update")) {
      const auto &inputs = updates.find(comb)->second;
      auto w = projection.expand(projection.get(saved(inputs.weights)), Axis::Both);
      auto v = projection.get(saved(inputs.values)).value;
      auto zero = castElement(scalar(0), elem(w.getType()));
      bool alreadyMasked=inputs.masked;
      auto guarded = (full || alreadyMasked)
                         ? w
                         : select(live, w, broadcast(zero, w.getType()));
      auto w16 = castElement(guarded, elem(v.getType()));
      if (loop->hasAttr("block.ordered_members")) {
        // QK has already issued across independent owners and tokens. Consume
        // its rounded scores in source order for an explicitly ordered PV
        // carry. Select the previous carry for tail tokens, even for NaN/Inf.
        auto replay = b.create<scf::ForOp>(loc, integer(0), integer(span),
                                           integer(1), ValueRange{acc});
        replay->setAttr(symbol("runtime_range"), b.getUnitAttr());
        b.setInsertionPointToStart(replay.getBody());
        Value j = castElement(replay.getInductionVar(), b.getI32Type());
        auto extract = [&](Value tile, unsigned axis) -> Value {
          auto ty = cast<RankedTensorType>(tile.getType());
          int64_t length = ty.getDimSize(1 - axis);
          if (access.nativeTileGather) {
            SmallVector<int64_t> dims(ty.getShape());
            dims[axis] = 1;
            auto ids = broadcast(j, shaped(dims, b.getI32Type()));
            return reshapeTile(tileGather(tile, ids, axis), {length});
          }
          // Selecting a single lane in the integer representation also
          // preserves NaN payloads and negative zeros on targets without
          // a register gather.
          Value lane = lanes(span);
          Value isJ = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                              lane, like(widen(j), lane.getType()));
          auto bits = IntegerType::get(b.getContext(), ty.getElementTypeBitWidth());
          auto bitTy = ty.clone(bits);
          Value raw = b.create<arith::BitcastOp>(loc, bitTy, tile);
          Value singled = select(broadcast(isJ, ty.clone(b.getI1Type()), axis),
                                 raw, broadcast(castElement(integer(0), bits), bitTy));
          // Every index but one contributes zero.
          Value wide = singled;
          if (bits.getWidth() < 32)
            wide = b.create<arith::ExtUIOp>(loc, ty.clone(b.getI32Type()), singled);
          Value one = reduce(wide, "sum", axis);
          if (bits.getWidth() < 32)
            one = b.create<arith::TruncIOp>(loc, shaped({length}, bits), one);
          return b.create<arith::BitcastOp>(loc, shaped({length}, ty.getElementType()), one);
        };
        Value wj = castElement(extract(w16, 1), b.getF32Type());
        Value vj = castElement(extract(v, 0), b.getF32Type());
        Value cur = replay.getRegionIterArgs().front();
        Value product = b.create<arith::MulFOp>(
            loc, broadcast(wj, cur.getType(), 0), broadcast(vj, cur.getType(), 1),
            kir::getFastMathFlags(rhs.getDefiningOp()));
        Value updated = b.create<arith::AddFOp>(loc, cur, product, combFlags);
        if (!full) {
          Value lane = lanes(span);
          Value isJ = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                              lane, like(widen(j), lane.getType()));
          auto liveJ = reduce(b.create<arith::AndIOp>(
              loc, live, broadcast(isJ, live.getType(), 1)), "max", 1);
          updated = select(broadcast(liveJ, cast<RankedTensorType>(cur.getType()).clone(b.getI1Type()), 0),
                           updated, cur);
        }
        b.create<scf::YieldOp>(loc, ValueRange{updated});
        b.setInsertionPointAfter(replay);
        next.push_back(replay.getResult(0));
      } else if (!loop->hasAttr("block.repair_masked_nan")) {
        if (isMatCarry) {
          auto vTy = cast<RankedTensorType>(v.getType());
          Value vt =
              op("transpose", v,
                 shaped({vTy.getDimSize(1), vTy.getDimSize(0)},
                        vTy.getElementType()))
                  ->getResult(0);
          next.push_back(dot(vt, w16, false, acc));
        } else {
          next.push_back(dot(w16, v, false, acc));
        }
      } else {
        bool canRereadV=bool(inputs.view);
        SmallVector<Value> vOuter;
        for (auto v:inputs.coords) vOuter.push_back(v ? widen(projection.uniform(projection.get(v)).value) : Value());
        auto eTy = elem(v.getType());
        auto zElem = castElement(scalar(0), eTy);
        auto zW = broadcast(zElem, w16.getType());
        auto zV = broadcast(zElem, v.getType());
        auto diffW = b.create<arith::SubFOp>(loc, w16, w16);
        auto diffV = b.create<arith::SubFOp>(loc, v, v);
        auto finW =
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, diffW, zW);
        auto finV =
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, diffV, zV);
        auto nfW =
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNE, diffW, zW);
        auto nfV =
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNE, diffV, zV);
        auto hasNf = b.create<arith::OrIOp>(
            loc, reduce(reduce(nfW, "max", 1), "max", 0),
            reduce(reduce(nfV, "max", 1), "max", 0));
        Value fast =
            dot(select(finW, w16, zW), select(finV, v, zV), false, acc);
        auto fix = b.create<scf::IfOp>(loc, fast.getType(), hasNf, true);
        b.setInsertionPointToStart(fix.thenBlock());
        auto c0 = b.create<arith::ConstantIntOp>(loc, 0, 32),
             cSpan = b.create<arith::ConstantIntOp>(loc, span, 32),
             c1 = b.create<arith::ConstantIntOp>(loc, 1, 32);
        auto fixLoop = b.create<scf::ForOp>(loc, c0, cSpan, c1, ValueRange{fast});
        fixLoop->setAttr(symbol("runtime_range"), b.getUnitAttr());
        b.setInsertionPointToStart(fixLoop.getBody());
        Value cur = fixLoop.getRegionIterArgs()[0];
        Value j64 = b.create<arith::ExtSIOp>(loc, b.getI64Type(),
                                             fixLoop.getInductionVar());
        auto tokAxis = lanes(span);
        auto isJ = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                           tokAxis, like(j64, tokAxis.getType()));
        auto isJW = broadcast(isJ, live.getType(), 1);
        auto liveJ = reduce(b.create<arith::AndIOp>(loc, live, isJW), "max", 1);
        auto wJ = castElement(reduce(select(isJW, w16, zW), "sum", 1),
                              b.getF32Type());
        Value vJ;
        if (canRereadV) {
          Value view = inputs.view;
          int64_t ax = inputs.axis;
          int64_t n = shape(view)[ax];
          int64_t padded = std::max<int64_t>(1, llvm::PowerOf2Ceil(n));
          Value tokJ = b.create<arith::AddIOp>(loc, widen(base), j64);
          SmallVector<Value> coordsJ;
          SmallVector<int64_t> axesJ;
          for (Value oc : vOuter) {
            coordsJ.push_back(oc ? oc : tokJ);
            axesJ.push_back(-1);
          }
          Value kAxis = lanes(padded);
          coordsJ.insert(coordsJ.begin() + ax, kAxis);
          axesJ.insert(axesJ.begin() + ax, 0);
          Value anyJ = reduce(b.create<arith::AndIOp>(loc, any, isJ), "max", 0);
          Value maskJ = broadcast(anyJ, shaped({padded}, b.getI1Type()));
          if (padded != n) {
            Value within = b.create<arith::CmpIOp>(
                loc, arith::CmpIPredicate::slt, kAxis,
                like(integer(n), kAxis.getType()));
            maskJ = b.create<arith::AndIOp>(loc, maskJ, within);
          }
          vJ = castElement(read(view, address(view, coordsJ, axesJ), maskJ),
                           b.getF32Type());
        } else {
          auto isJV = broadcast(
              isJ, cast<RankedTensorType>(v.getType()).clone(b.getI1Type()), 0);
          vJ = castElement(reduce(select(isJV, v, zV), "sum", 0),
                           b.getF32Type());
        }
        auto accMaskTy =
            cast<RankedTensorType>(cur.getType()).clone(b.getI1Type());
        auto classify = [&](Value vec, int axis) {
          auto z1 = broadcast(scalar(0.f), vec.getType());
          auto p1 = broadcast(scalar(INFINITY), vec.getType());
          auto n1 = broadcast(scalar(-INFINITY), vec.getType());
          auto lift = [&](Value p) { return broadcast(p, accMaskTy, axis); };
          Value nan = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNE,
                                              vec, vec);
          Value notNan = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                                 vec, vec);
          Value pinf = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                               vec, p1);
          Value ninf = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                               vec, n1);
          Value inf = b.create<arith::OrIOp>(loc, pinf, ninf);
          Value zero = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                               vec, z1);
          Value nz = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNE,
                                             vec, z1);
          Value mx = b.create<arith::MaxNumFOp>(loc, vec, z1);
          Value pos = b.create<arith::AndIOp>(
              loc, nz,
              b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, mx, vec));
          Value neg = b.create<arith::AndIOp>(
              loc, b.create<arith::AndIOp>(loc, notNan, nz),
              b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, mx, z1));
          return std::tuple{lift(nan),  lift(pinf), lift(ninf), lift(inf),
                            lift(zero), lift(pos),  lift(neg)};
        };
        auto [wNan, wPInf, wNInf, wInf, wZero, wPos, wNeg] = classify(wJ, 0);
        auto [vNan, vPInf, vNInf, vInf, vZero, vPos, vNeg] = classify(vJ, 1);
        auto and2 = [&](Value a, Value c) -> Value {
          return b.create<arith::AndIOp>(loc, a, c);
        };
        auto or2 = [&](Value a, Value c) -> Value {
          return b.create<arith::OrIOp>(loc, a, c);
        };
        auto live2D = broadcast(liveJ, accMaskTy, 0);
        auto termPInf = and2(
            live2D,
            or2(or2(and2(wPInf, vPos), and2(wPos, vPInf)),
                or2(and2(wNInf, vNeg), and2(wNeg, vNInf))));
        auto termNInf = and2(
            live2D,
            or2(or2(and2(wPInf, vNeg), and2(wPos, vNInf)),
                or2(and2(wNInf, vPos), and2(wNeg, vPInf))));
        auto termNan = and2(
            live2D,
            or2(or2(wNan, vNan), or2(and2(wInf, vZero), and2(wZero, vInf))));
        auto pInfAcc = broadcast(scalar(INFINITY), cur.getType());
        auto nInfAcc = broadcast(scalar(-INFINITY), cur.getType());
        auto nanAcc = broadcast(scalar(NAN), cur.getType());
        auto badP = and2(
            termPInf,
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, cur,
                                    nInfAcc));
        auto badN = and2(
            termNInf,
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, cur,
                                    pInfAcc));
        auto stayNan =
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNE, cur, cur);
        cur = select(termPInf, pInfAcc, cur);
        cur = select(termNInf, nInfAcc, cur);
        cur = select(or2(or2(termNan, stayNan), or2(badP, badN)), nanAcc, cur);
        b.create<scf::YieldOp>(loc, ValueRange{cur});
        b.setInsertionPointAfter(fixLoop);
        b.create<scf::YieldOp>(loc, fixLoop.getResults());
        b.setInsertionPointToStart(fix.elseBlock());
        b.create<scf::YieldOp>(loc, ValueRange{fast});
        b.setInsertionPointAfter(fix);
        next.push_back(fix.getResult(0));
      }
    } else {
      bool max = isa<arith::MaxNumFOp>(comb);
      auto rhsFragment = projection.get(rhs);
      auto x = paired ? projection.expand(rhsFragment, Axis::Both)
                      : projection.uniform(rhsFragment).value;
      Value keep = paired ? live : any;
      if (!isa<RankedTensorType>(x.getType()))
        x = broadcast(x, shaped({span}, elem(x.getType())));
      Value term =
          full ? x
               : select(keep, x,
                        broadcast(scalar(max ? -INFINITY : 0.f), x.getType()));
      auto partial = reduce(term, max ? "max" : "sum", paired ? tokAxis : 0);
      if (!paired && isa<ShapedType>(rhs.getType()))
        partial = broadcast(partial, acc.getType(), 1);
      else
        partial = broadcast(partial, acc.getType());
      next.push_back(
          max ? Value(b.create<arith::MaxNumFOp>(loc, acc, partial, combFlags))
              : Value(b.create<arith::AddFOp>(loc, acc, partial, combFlags)));
    }
  }
  l.getBody()->getTerminator()->erase();
  points.erase();
  b.setInsertionPointToEnd(l.getBody());
  b.create<scf::YieldOp>(loc, next);
  if (paired && fn->getAttrOfType<StringAttr>("kir.matmul_precision") != "high")
    guardMaskedDots(*this, l);
  b.setInsertionPointAfter(l);
  auto restoreOrientation = [&](Value res, unsigned i) -> Value {
    if (!carryTransposed[i])
      return res;
    auto rt = cast<RankedTensorType>(res.getType());
    return op("transpose", res,
              shaped({rt.getDimSize(1), rt.getDimSize(0)}, rt.getElementType()))
        ->getResult(0);
  };
  if (!online) {
    SmallVector<Value> out;
    for (auto [i, v] : llvm::enumerate(l.getResults()))
      out.push_back(restoreOrientation(v, i));
    return out;
  }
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
  for (auto [idx, resVal] : llvm::enumerate(l.getResults().drop_front(onlineHead))) {
    Value res = resVal;
    res = restoreOrientation(res, idx);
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
