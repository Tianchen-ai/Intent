#include "PanelCoordinates.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Matchers.h"
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
namespace intentdsl::dsa {
using namespace mlir;

namespace {
struct PromoteSingleReductionPanel : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &b) const override {
    if (loop->getParentOp()->getName().getStringRef() != "block.owner_space")
      return failure();
    auto reductions = loop.getBody()->getOps<scf::ForOp>();
    if (!llvm::hasSingleElement(reductions) ||
        !(*reductions.begin())->hasAttr("kir.reassociate"))
      return failure();
    SmallVector<Operation *> indexOps;
    loop.walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (op->getName().getDialectNamespace() == "arith" &&
          !isa<arith::ConstantOp>(op) && op->getNumResults() == 1 &&
          op->getResult(0).getType().isIndex())
        indexOps.push_back(op);
    });
    if (failed(loop.promoteIfSingleIteration(b)))
      return b.notifyMatchFailure(loop, "panel loop has more than one iteration");
    // Promotion exposes the constant live width and the unit-stride address
    // of the remaining reduction. Fold those coordinates before placement.
    for (Operation *op : indexOps) {
      if (auto add = dyn_cast<arith::AddIOp>(op)) {
        if (matchPattern(add.getLhs(), m_Zero())) {
          b.replaceOp(add, add.getRhs());
          continue;
        }
      }
      SmallVector<Value> folded;
      // Promotion erases the matched loop. Materialize folded constants at
      // the surviving operation, where they dominate their uses.
      b.setInsertionPoint(op);
      if (succeeded(b.tryFold(op, folded)) && !folded.empty() &&
          folded.front() != op->getResult(0))
        b.replaceOp(op, folded);
    }
    return success();
  }
};

struct StripMine : OpRewritePattern<scf::ForOp> {
  StripMine(MLIRContext *ctx, int64_t span) : OpRewritePattern(ctx), span(span) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rewriter) const override {
    if (!loop->hasAttr("dsa.strip_extent") || loop->hasAttr("dsa.strip_mined"))
      return failure();
    if (!matchPattern(loop.getStep(), m_One()))
      return rewriter.notifyMatchFailure(loop, "strip schedule requires a unit step");

    auto [strip, points] = block::stripMineOwner(rewriter, loop, span);
    strip->setAttr("dsa.strip_mined", rewriter.getUnitAttr());
    if (Attribute placement = strip->getAttr("dsa.panel_placement"))
      points->setAttr("dsa.panel_placement", placement);
    return success();
  }

  int64_t span;
};
} // namespace

void singleReductionPanel(compilerinfra::Unit &unit) {
  compilerinfra::PatternContribution pattern;
  pattern.name = "promote-single-reduction-panel";
  pattern.at = "dsa@formed";
  pattern.kind = compilerinfra::PatternKind::Rewrite;
  pattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *,
         const compilerinfra::TargetProfile &) {
        patterns.add<PromoteSingleReductionPanel>(patterns.getContext());
      };
  unit.patterns.push_back({std::move(pattern), COMPILERINFRA_SOURCE});
}

LogicalResult stripMineOwnerLoops(Operation &space) {
  auto span = space.getAttrOfType<IntegerAttr>("dsa.panel_span");
  if (!span || span.getInt() <= 0)
    return space.emitOpError("missing strip width");
  SmallVector<Operation *> loops;
  for (Operation &op : space.getRegion(0).front().without_terminator())
    if (isa<scf::ForOp>(op) && op.hasAttr("dsa.strip_extent"))
      loops.push_back(&op);
  for (Operation *op : loops) {
    block::hoistOwnerScalars(cast<scf::ForOp>(op), [](Operation *op) {
      return op->hasAttr("dsa.member_offsets");
    });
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
  bool shifted = llvm::any_of(loop.getBody()->getOps<iblock::OrderedSliceRead>(),
                              [&](iblock::OrderedSliceRead read) {
    if (read.getIndices().empty() || read->hasAttr("dsa.panel_paged"))
      return false;
    auto offset = panelCoordinateOffset(read.getIndices().back(),
                                        loop.getInductionVar());
    return offset && *offset;
  });
  APInt bound;
  ubIsFullDimK |= matchPattern(loop.getUpperBound(), m_ConstantInt(&bound)) &&
                  bound.getSExtValue() == K;
  bool hasWindow = !paged && !shifted &&
                   (!matchPattern(loop.getLowerBound(), m_Zero()) ||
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
  Value owner = loop->getBlock()->getArgument(ownerAxis);
  Value iv = loop.getInductionVar();
  std::function<bool(Value)> stripInvariant = [&](Value x) -> bool {
    if (!x || x == iv)
      return false;
    if (loop.isDefinedOutsideOfLoop(x))
      return true;
    auto *def = x.getDefiningOp();
    if (!def || def->getNumRegions() || !isMemoryEffectFree(def))
      return false;
    return llvm::all_of(def->getOperands(), stripInvariant);
  };
  auto rowInvariant = [&](Value x) -> bool {
    if (!stripInvariant(x))
      return false;
    if (auto *def = x.getDefiningOp(); def && def->hasAttr("dsa.owner_uniform"))
      return true;
    return !ownerValueDependsOn(x, owner);
  };
  std::function<bool(Value)> rowTranslation = [&](Value x) -> bool {
    if (x == owner)
      return true;
    if (auto add = x.getDefiningOp<arith::AddIOp>())
      return (rowInvariant(add.getRhs()) && rowTranslation(add.getLhs())) ||
             (rowInvariant(add.getLhs()) && rowTranslation(add.getRhs()));
    if (auto sub = x.getDefiningOp<arith::SubIOp>())
      return rowInvariant(sub.getRhs()) && rowTranslation(sub.getLhs());
    return false;
  };
  std::function<bool(Value)> isRowInterval = [&](Value mask) -> bool {
    if (auto both = mask.getDefiningOp<arith::AndIOp>())
      return isRowInterval(both.getLhs()) && isRowInterval(both.getRhs());
    auto cmp = mask.getDefiningOp<arith::CmpIOp>();
    if (!cmp)
      return false;
    auto pred = cmp.getPredicate();
    Value rhs = cmp.getRhs();
    if (cmp.getLhs() != iv) {
      if (rhs != iv)
        return false;
      rhs = cmp.getLhs();
      switch (pred) {
      case arith::CmpIPredicate::slt:
        pred = arith::CmpIPredicate::sgt;
        break;
      case arith::CmpIPredicate::sle:
        pred = arith::CmpIPredicate::sge;
        break;
      case arith::CmpIPredicate::sgt:
        pred = arith::CmpIPredicate::slt;
        break;
      case arith::CmpIPredicate::sge:
        pred = arith::CmpIPredicate::sle;
        break;
      default:
        return false;
      }
    }
    if (pred != arith::CmpIPredicate::slt &&
        pred != arith::CmpIPredicate::sle &&
        pred != arith::CmpIPredicate::sgt &&
        pred != arith::CmpIPredicate::sge)
      return false;
    return rowInvariant(rhs) || rowTranslation(rhs);
  };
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
  bool hasIntervalBounds = false;
  auto inactivePadding = [&](Value v) -> Value {
    if (Value pad = prefixPadding(v))
      return pad;
    auto sel = v.getDefiningOp<arith::SelectOp>();
    if (!sel || !sel.getType().isF32() || !sel->hasAttr("dsa.member_offsets") ||
        !sel.getFalseValue().getDefiningOp<arith::ConstantOp>() ||
        !isRowInterval(sel.getCondition()))
      return Value{};
    hasIntervalBounds = true;
    return sel.getFalseValue();
  };
  bool trimEmptyPrefix = !paged && !shifted && loop.getNumResults() > 0;
  auto field = [&](Operation *op, StringRef key, Attribute v) {
    if (install && v)
      op->setAttr(key, v);
    return op->getAttr(key) == v;
  };
  DenseSet<Operation *> finite;
  DenseSet<Operation *> weightPartners;
  for (unsigned k = 0; k < loop.getNumResults(); ++k) {
    Value iterV = loop.getRegionIterArgs()[k];
    Operation *comb = yieldOp->getOperand(k).getDefiningOp();
    Value rhs = comb->getOperand(0) == iterV ? comb->getOperand(1)
                                             : comb->getOperand(0);
    if (!isa<RankedTensorType>(iterV.getType())) {
      if (!field(comb, "dsa.inactive_value",
                 arith::getNeutralElement(comb).value_or(TypedAttr{})))
        return failure();
      Value pad = inactivePadding(rhs);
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
          if (!llvm::all_of(read.getIndices().drop_back(), [&](Value index) {
                return loop.isDefinedOutsideOfLoop(index) &&
                       !ownerValueDependsOn(index, owner);
              }))
            continue;
          weightPartners.insert(read);
          Value pad = inactivePadding(tr.getIn());
          if (!pad || !isZeroVal(pad))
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
    if (!field(&op, "dsa.weight_partner",
               weightPartners.contains(&op) ? b.getUnitAttr() : UnitAttr{}) ||
        !field(&op, "dsa.prefix_requires_finite",
               trimEmptyPrefix && finite.contains(&op) ? b.getUnitAttr()
                                                       : UnitAttr{}))
      return failure();
  bool trimPrefixOnly = trimEmptyPrefix && !hasIntervalBounds;
  bool trimInterval = trimEmptyPrefix && hasIntervalBounds;
  if (!field(loop, "dsa.strip_extent", b.getI64IntegerAttr(K)) ||
      !field(loop, "dsa.paged_bounds", paged ? b.getUnitAttr() : UnitAttr{}) ||
      !field(loop, "dsa.shifted_bounds", shifted ? b.getUnitAttr() : UnitAttr{}) ||
      !field(loop, "dsa.window_bounds",
             hasWindow ? b.getUnitAttr() : UnitAttr{}) ||
      !field(loop, "dsa.trim_prefix",
             trimPrefixOnly ? b.getUnitAttr() : UnitAttr{}) ||
      !field(loop, "dsa.trim_interval",
             trimInterval ? b.getUnitAttr() : UnitAttr{}))
    return loop.emitError("inconsistent folded strip iteration range");
  return success();
}
} // namespace intentdsl::dsa
