#include "StripContraction.h"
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
SmallVector<Value> OwnerTiles::tileContribution(scf::ForOp loop,
                                                const Values &parent,
                                                Value mask) {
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
  Value start =
      full ? lo
           : Value(b.create<arith::MulIOp>(
                 loc, b.create<arith::FloorDivSIOp>(loc, lo, width), width));
  SmallVector<Value> init;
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
  for (StringRef attr : {"kir.reassociate", "block.online_normalization"})
    if (Attribute permission = loop->getAttr(attr))
      l->setAttr(attr, permission);
  b.setInsertionPoint(points);
  Value base = points.getLowerBound();
  projection.base = base;
  Value token = projection.panelDomain(
      lo, hi, lower, upper, !paired || loop->hasAttr("block.uniform_tokens"));
  Value any = projection.mask(Axis::Member);
  Value live = projection.mask(Axis::Both);
  projection.placements[loop.getInductionVar()] = {token, Axis::Member};
  llvm::SmallPtrSet<Operation *, 16> folded;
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
  points.getRegion().takeBody(loop.getRegion());
  b.setInsertionPoint(points);
  projection.destination = points;
  RewritePatternSet patterns(fn.getContext());
  auto *ctx = fn.getContext();
  populateStripProjection(patterns, projection);
  auto accIterArgs = l.getRegionIterArgs();
  populateStripContractions(patterns, projection, anchorsOp, dots, updates,
                            accIterArgs, loop->hasAttr("block.ordered_members"));
  walkAndApplyPatterns(points, FrozenRewritePatternSet(std::move(patterns)));
  SmallVector<Value> next;
  for (auto [ret, carry] : llvm::zip_equal(yielded, accIterArgs)) {
    if (projection.placements.contains(ret)) {
      next.push_back(projection.get(ret).value);
      continue;
    }
    auto *comb = ret.getDefiningOp();
    auto combFlags = kir::getFastMathFlags(comb);
    Value acc = carry;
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
  return SmallVector<Value>(l.getResults());
}
} // namespace intentdsl::block
