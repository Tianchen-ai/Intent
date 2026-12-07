#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
namespace intentdsl::dsa {
using namespace mlir;

namespace {
struct StripMine : OpRewritePattern<scf::ForOp> {
  StripMine(MLIRContext *ctx, int64_t span) : OpRewritePattern(ctx), span(span) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rewriter) const override {
    if (!loop->hasAttr("dsa.strip_extent") || loop->hasAttr("dsa.strip_mined"))
      return failure();
    if (!matchPattern(loop.getStep(), m_One()))
      return rewriter.notifyMatchFailure(loop, "strip schedule requires a unit step");

    Location loc = loop.getLoc();
    Type indexType = loop.getInductionVar().getType();
    Value width = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getIntegerAttr(indexType, span));
    auto strip = rewriter.create<scf::ForOp>(
        loc, loop.getLowerBound(), loop.getUpperBound(), width, loop.getInitArgs());
    strip->setAttrs(loop->getAttrs());
    strip->setAttr("dsa.strip_mined", rewriter.getUnitAttr());
    rewriter.setInsertionPointToStart(strip.getBody());
    Value base = strip.getInductionVar();
    Value end = rewriter.create<arith::MinSIOp>(
        loc, loop.getUpperBound(), rewriter.create<arith::AddIOp>(loc, base, width));
    auto points = rewriter.create<scf::ForOp>(
        loc, base, end, loop.getStep(), strip.getRegionIterArgs());
    if (Attribute placement = strip->getAttr("dsa.panel_placement"))
      points->setAttr("dsa.panel_placement", placement);
    rewriter.eraseBlock(points.getBody());
    rewriter.inlineRegionBefore(loop.getRegion(), points.getRegion(),
                               points.getRegion().end());
    if (strip.getNumResults()) {
      rewriter.setInsertionPointToEnd(strip.getBody());
      rewriter.create<scf::YieldOp>(loc, points.getResults());
    }
    rewriter.replaceOp(loop, strip.getResults());
    return success();
  }

  int64_t span;
};
} // namespace

LogicalResult stripMineOwnerLoops(Operation &space) {
  auto span = space.getAttrOfType<IntegerAttr>("dsa.panel_span");
  if (!span || span.getInt() <= 0)
    return space.emitOpError("missing strip width");
  SmallVector<Operation *> loops;
  for (Operation &op : space.getRegion(0).front().without_terminator())
    if (isa<scf::ForOp>(op) && op.hasAttr("dsa.strip_extent"))
      loops.push_back(&op);
  for (Operation *op : loops) {
    LoopLikeOpInterface loop = cast<LoopLikeOpInterface>(op);
    // A resident value has a storage lifetime in the strip. Move only
    // speculatable scalar SSA computations across that allocation scope.
    moveLoopInvariantCode(
        loop.getLoopRegions(),
        [&](Value v, Region *) { return loop.isDefinedOutsideOfLoop(v); },
        [](Operation *op, Region *) {
          return op->getNumResults() == 1 &&
                 op->getResult(0).getType().isIntOrIndexOrFloat() &&
                 !op->hasAttr("dsa.member_offsets") && isPure(op);
        },
        [&](Operation *invariant, Region *) { loop.moveOutOfLoop(invariant); });
  }
  RewritePatternSet patterns(space.getContext());
  patterns.add<StripMine>(space.getContext(), span.getInt());
  GreedyRewriteConfig config;
  config.strictMode = GreedyRewriteStrictness::ExistingOps;
  config.fold = false;
  config.cseConstants = false;
  config.enableRegionSimplification = GreedySimplifyRegionLevel::Disabled;
  if (failed(applyOpPatternsGreedily(loops, std::move(patterns), config)))
    return space.emitOpError("failed to strip-mine the owner loops");
  for (Operation &op : space.getRegion(0).front().without_terminator())
    if (op.hasAttr("dsa.strip_extent") && !op.hasAttr("dsa.strip_mined"))
      return op.emitError("loop was not strip-mined");
  return success();
}

LogicalResult scheduleStrip(func::FuncOp fn, scf::ForOp loop,
                            unsigned ownerAxis, bool install) {
  Builder b(fn.getContext());
  auto *yieldOp = loop.getBody()->getTerminator();
  auto dimAttr = [&](Value view, StringRef key, unsigned axis) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(
        cast<BlockArgument>(view).getArgNumber(), key)[axis];
  };
  int64_t K = -1;
  bool ubIsFullDimK = false;
  if (auto dimOp = loop.getUpperBound().getDefiningOp<memref::DimOp>()) {
    int64_t dRank = cast<MemRefType>(dimOp.getSource().getType()).getRank();
    if (isa<BlockArgument>(dimOp.getSource()) && dimOp.getConstantIndex() &&
        *dimOp.getConstantIndex() == size_t(dRank - 2)) {
      K = dimAttr(dimOp.getSource(), "block.shape", *dimOp.getConstantIndex());
      ubIsFullDimK = true;
    }
  }
  if (K < 0) {
    for (Operation &bop : loop.getBody()->without_terminator()) {
      if (bop.getName().stripDialect() == "slice_read" &&
          bop.hasAttr("dsa.member_offsets") && !bop.hasAttr("dsa.panel_paged")) {
        Value kv = bop.getOperand(0);
        int64_t rk = cast<MemRefType>(kv.getType()).getRank();
        K = dimAttr(kv, "block.shape", rk - 2);
        break;
      }
    }
  }
  bool paged = llvm::any_of(loop.getBody()->getOperations(), [](Operation &o) {
    return o.hasAttr("dsa.panel_paged");
  });
  APInt bound;
  ubIsFullDimK |= matchPattern(loop.getUpperBound(), m_ConstantInt(&bound)) &&
                  bound.getSExtValue() == K;
  bool hasWindow = !paged && (!matchPattern(loop.getLowerBound(), m_Zero()) ||
                              !ubIsFullDimK);
  auto isFloatConstPred = [](Value v,
                             llvm::function_ref<bool(const APFloat &)> pred) {
    auto c = v ? v.getDefiningOp<arith::ConstantOp>() : arith::ConstantOp{};
    auto fa = c ? dyn_cast<FloatAttr>(c.getValue()) : FloatAttr{};
    return fa && pred(fa.getValue());
  };
  auto isNegInfVal = [&](Value v) {
    return isFloatConstPred(
        v, [](const APFloat &x) { return x.isInfinity() && x.isNegative(); });
  };
  auto isZeroVal = [&](Value v) {
    return isFloatConstPred(v, [](const APFloat &x) { return x.isZero(); });
  };

  // Skip strips only when the padding is an identity for every carry update.
  auto prefixPadding = [&](Value v) -> Value {
    Operation *d = v.getDefiningOp();
    if (!d || !d->hasAttr("dsa.prefix_restricted"))
      return Value{};
    if (auto br = dyn_cast<scf::IfOp>(d))
      return br.elseBlock()->getTerminator()->getOperand(0);
    if (auto sel = dyn_cast<arith::SelectOp>(d))
      return sel.getFalseValue();
    return Value{};
  };
  bool trimEmptyPrefix = true;
  auto field = [&](Operation *op, StringRef key, Attribute v) {
    if (install && v)
      op->setAttr(key, v);
    return op->getAttr(key) == v;
  };
  DenseSet<Operation *> finite;
  for (unsigned k = 0; k < loop.getNumResults(); ++k) {
    Value iterV = loop.getRegionIterArgs()[k];
    Operation *comb = yieldOp->getOperand(k).getDefiningOp();
    Value rhs = comb->getOperand(0) == iterV ? comb->getOperand(1)
                                             : comb->getOperand(0);
    if (!isa<RankedTensorType>(iterV.getType())) {
      if (!field(comb, "dsa.inactive_value",
                 arith::getNeutralElement(comb).value_or(TypedAttr{})))
        return failure();
      Value pad = prefixPadding(rhs);
      if (!((isa<arith::MaxNumFOp>(comb) && isNegInfVal(pad)) ||
            (isa<arith::AddFOp>(comb) && isZeroVal(pad))))
        trimEmptyPrefix = false;
    } else if (auto mul = rhs.getDefiningOp<arith::MulFOp>();
               mul && isa<arith::AddFOp>(comb)) {
      // At a transfer tail both operands are padded. Inside a row-specific
      // window the shared operand stays live and must admit zero padding.
      auto element =
          loop->getParentOp()->getAttrOfType<TypeAttr>("dsa.panel_element");
      if (!element ||
          !field(mul, "dsa.inactive_value",
                 b.getZeroAttr(element.getValue())) ||
          !field(mul, "dsa.check_padding_partner",
                 hasWindow ? b.getUnitAttr() : UnitAttr{}))
        return failure();
      bool canSkipProduct = false;
      for (auto [i, u] : llvm::enumerate(mul->getOperands())) {
        Value base = panelSource(u);
        if (auto tr = base.getDefiningOp<arith::TruncFOp>()) {
          Value pad = prefixPadding(tr.getIn());
          if (!pad || !isZeroVal(pad))
            continue;
          // Zero annihilates a floating product only with a finite partner.
          // Bind a checkable contiguous footprint to the trimming decision.
          auto read = panelSource(mul->getOperand(1 - i))
                          .getDefiningOp<iblock::OrderedSliceRead>();
          if (!read || read.getIndices().empty() ||
              read.getIndices().back() != loop.getInductionVar() ||
              read->hasAttr("dsa.panel_paged"))
            continue;
          auto arg = dyn_cast<BlockArgument>(read.getView());
          if (!arg || arg.getOwner() != &fn.front())
            continue;
          auto type = cast<MemRefType>(arg.getType());
          int rank = type.getRank();
          if (rank < 2 || read.getAxis() != rank - 1 ||
              type.getElementTypeBitWidth() != 16 ||
              dimAttr(arg, "block.strides", rank - 1) != 1 ||
              dimAttr(arg, "block.strides", rank - 2) !=
                  dimAttr(arg, "block.shape", rank - 1))
            continue;
          Value owner = loop->getBlock()->getArgument(ownerAxis);
          if (!llvm::all_of(read.getIndices().drop_back(), [&](Value index) {
                return loop.isDefinedOutsideOfLoop(index) &&
                       !ownerValueDependsOn(index, owner);
              }))
            continue;
          finite.insert(read);
          canSkipProduct = true;
        }
      }
      if (!canSkipProduct)
        trimEmptyPrefix = false;
    } else {
      trimEmptyPrefix = false;
    }
  }

  for (Operation &op : loop.getBody()->without_terminator())
    if (!field(&op, "dsa.prefix_requires_finite",
               trimEmptyPrefix && finite.contains(&op) ? b.getUnitAttr()
                                                       : UnitAttr{}))
      return failure();
  if (!field(loop, "dsa.strip_extent", b.getI64IntegerAttr(K)) ||
      !field(loop, "dsa.paged_bounds", paged ? b.getUnitAttr() : UnitAttr{}) ||
      !field(loop, "dsa.window_bounds",
             hasWindow ? b.getUnitAttr() : UnitAttr{}) ||
      !field(loop, "dsa.trim_prefix",
             trimEmptyPrefix ? b.getUnitAttr() : UnitAttr{}))
    return loop.emitError("inconsistent folded strip iteration range");
  return success();
}
} // namespace intentdsl::dsa
