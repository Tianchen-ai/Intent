#include "StripContraction.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

namespace intentdsl::block {
namespace {
template <class Combiner>
struct PanelReduction : OpRewritePattern<Combiner> {
  PanelReduction(MLIRContext *ctx, StripProjection &projection, ValueRange carries)
      : OpRewritePattern<Combiner>(ctx), s(projection), carries(carries) {}

  LogicalResult matchAndRewrite(Combiner op, PatternRewriter &rw) const override {
    if (s.handles(op) || op->hasAttr("block.masked_dot_update"))
      return failure();
    auto argument = dyn_cast<BlockArgument>(op.getLhs());
    if (!argument || argument.getOwner() != op->getBlock() ||
        !argument.getArgNumber())
      return failure();
    auto &t = s.t;
    OpBuilder::InsertionGuard insertion(t.b);
    s.setInsertionPoint(op);
    auto loc = op.getLoc();
    Value acc = carries[argument.getArgNumber() - 1];
    Fragment fragment = s.get(op.getRhs());
    Axis domain = s.singleOwner ? Axis::Member : Axis::Both;
    Value lanes = s.singleOwner ? s.uniform(fragment).value
                                : s.expand(fragment, domain);
    if (!isa<RankedTensorType>(lanes.getType()))
      lanes = t.broadcast(lanes, s.type(domain, t.elem(lanes.getType())));
    constexpr bool max = std::is_same_v<Combiner, arith::MaxNumFOp>;
    if (!s.full)
      lanes = t.select(s.mask(domain), lanes,
                       t.broadcast(t.scalar(max ? -INFINITY : 0.f), lanes.getType()));
    Value partial = t.reduce(lanes, max ? "max" : "sum", s.singleOwner ? 0 : 1);
    int axis = s.singleOwner && isa<ShapedType>(op.getRhs().getType()) ? 1 : 0;
    Value combined = t.b.create<Combiner>(
        loc, acc, t.broadcast(partial, acc.getType(), axis), op.getFastmath());
    s.replace(op, combined, Axis::Owner, rw);
    return success();
  }

  StripProjection &s;
  ValueRange carries;
};

// For a Cartesian comparison of lane coordinates, min(lhs) <= max(rhs)
// is exactly the test that at least one lane is active. Sink an exclusively
// masked SIMT dot and its epilogue so an empty tile only publishes its fill.
void guardMaskedStripDots(OwnerTiles &t, scf::ForOp loop) {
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

FailureOr<SmallVector<Value>>
OwnerTiles::projectPanelPoints(StripProjection &projection, scf::ForOp loop,
                               OwnerGuardRange guard) {
  int64_t span = projection.width;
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
  Value lower = at(loop.getLowerBound(), projection.captures),
        upper = at(loop.getUpperBound(), projection.captures);
  bool full = loop->hasAttr("block.full_panels");
  projection.singleOwner = !paired;
  projection.full = full;
  projection.repairMaskedNaN = loop->hasAttr("block.repair_masked_nan");
  Value width = integer(span), lo = asScalar(lower, "min"), hi = asScalar(upper, "max");
  if (guard.lower.value)
    guard.lower.value = asScalar(at(guard.lower.value, projection.captures), "min");
  if (guard.upper.value)
    guard.upper.value = asScalar(at(guard.upper.value, projection.captures), "max");
  auto [begin, end] = clampOwnerRange(b, loc, lo, hi, guard);
  Value start =
      full && !guard.lower.value ? begin
           : Value(b.create<arith::MulIOp>(
                 loc, b.create<arith::FloorDivSIOp>(loc, begin, width), width));
  auto [l, points] = projection.createRange(loop, start, end,
                                           loop->hasAttr("block.counted_panels"));
  l->setAttr("block.contribution_width", b.getI64IntegerAttr(span));
  for (StringRef attr : {"kir.reassociate", "block.online_normalization"})
    if (Attribute permission = loop->getAttr(attr))
      l->setAttr(attr, permission);
  projection.base = points.getLowerBound();
  Value token = projection.panelDomain(
      lo, hi, lower, upper, !paired || loop->hasAttr("block.uniform_tokens"));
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
  // Contraction inputs follow their producers' SSA replacements.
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
  patterns.add<PanelReduction<arith::AddFOp>, PanelReduction<arith::MaxNumFOp>>(
      ctx, projection, accIterArgs);
  walkAndApplyPatterns(points, FrozenRewritePatternSet(std::move(patterns)));
  SmallVector<Value> next;
  for (Value ret : yielded) {
    auto placement = projection.placements.find(ret);
    if (placement == projection.placements.end()) {
      points.emitOpError("no projection for panel carry");
      return failure();
    }
    next.push_back(placement->second.value);
  }
  l.getBody()->getTerminator()->erase();
  points.erase();
  b.setInsertionPointToEnd(l.getBody());
  b.create<scf::YieldOp>(loc, next);
  if (paired && fn->getAttrOfType<StringAttr>("kir.matmul_precision") != "high")
    guardMaskedStripDots(*this, l);
  b.setInsertionPointAfter(l);
  return SmallVector<Value>(l.getResults());
}
} // namespace intentdsl::block
