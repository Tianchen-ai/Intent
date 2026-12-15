#include "intentdsl/levels/execution/cpu/ir/OwnerChoice.h"
#include "compilerinfra/Proofs.h"
#include "intentdsl/levels/structured/shared/ir/GuardedRange.h"
#include "intentdsl/levels/execution/cpu/ir/FoldProducts.h"
#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedGeometry.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/RepeatedScore.h"
#include "intentdsl/levels/execution/cpu/ir/ScoreCache.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include <numeric>
using namespace mlir;
using namespace compilerinfra;
namespace intentdsl::cpu {
namespace {
void eraseDeadInBlock(Block &bb, RewriterBase &rw) {
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<Operation *> candidates;
    for (Operation &op : bb.without_terminator())
      candidates.push_back(&op);
    for (Operation *op : llvm::reverse(candidates)) {
      if (!op->use_empty() || op->getNumRegions() != 0)
        continue;
      if (isMemoryEffectFree(op) || isa<memref::LoadOp, memref::DimOp>(op) ||
          op->getName().stripDialect() == "slice_read") {
        rw.eraseOp(op);
        changed = true;
      }
    }
  }
}
LogicalResult verifyOwnerLayouts(func::FuncOp fn, Operation &space,
                                 const TargetProfile &p) {
  auto facts = p.services.get<CallFacts>();
  auto grain = space.getAttrOfType<IntegerAttr>("cpu.grain");
  if (auto parts = space.getAttrOfType<IntegerAttr>("cpu.column_partitions")) {
    auto plan = !facts ? std::nullopt
                : space.hasAttr("cpu.private_columns")
                    ? privateColumnFold(space, *facts)
                    : kir::columnFold(space, *facts);
    if (!plan || !grain || grain.getInt() != 1 ||
        space.getAttr("cpu.column_rows") !=
            Builder(fn.getContext()).getI64IntegerAttr(plan->rows) ||
        !fitsColumnFold(*plan, parts.getInt(), *p.services.get<RowMachine>()))
      return space.emitError("invalid partitioned column reduction");
  }
  if (facts && failed(kir::verifyProjectedOwners(space, *facts)))
    return failure();
  int64_t limit = 256;
  if (facts && space.hasAttr("cpu.fold_tile")) {
    auto axis =
        space.getAttrOfType<DenseI64ArrayAttr>("axes").asArrayRef().back();
    if (auto *dims = facts->shapeOf(space.getOperands().back()))
      limit = std::max(limit, (*dims)[axis].getAsInteger().value_or(0));
  }
  int64_t owners = facts ? kir::ownerCount(&space, *facts) : -1;
  if (auto pad = space.getAttrOfType<IntegerAttr>("cpu.owner_pitch")) {
    // The grain boundary verifies independence before score buffering rewrites
    // the loop nest. The physical packet layout survives that rewrite.
    auto axis = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
    auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
    auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
    if (!facts || owners < 0 || !axis || axis.getInt() < 0 ||
        axis.getInt() >= space.getNumOperands() || !axes ||
        axes.size() != space.getNumOperands())
      return space.emitError("missing bound owner geometry");
    auto *shape = facts->shapeOf(space.getOperand(axis.getInt()));
    int64_t dim = axes[axis.getInt()];
    int64_t extent = shape && dim >= 0 && uint64_t(dim) < shape->size()
                         ? (*shape)[dim].getAsInteger().value_or(0)
                         : 0;
    int64_t lanes = batch ? batch.getInt() : 0;
    if (!grain || lanes < 2 || lanes > grain.getInt() / 2 || extent < lanes ||
        extent % lanes == 0 || grain.getInt() % lanes ||
        pad.getInt() < extent ||
        pad.getInt() - extent != lanes - extent % lanes ||
        pad.getInt() % grain.getInt() ||
        llvm::MulOverflow(owners / extent, pad.getInt(), owners))
      return space.emitError("invalid shifted owner tail");
  }
  if (!facts || !grain || grain.getInt() < 1 || grain.getInt() > limit ||
      (!space.hasAttr("cpu.fold_tile") && !llvm::isPowerOf2_64(grain.getInt())) ||
      space.getAttr("cpu.owners") !=
          Builder(fn.getContext()).getI64IntegerAttr(owners))
    return space.emitError(
        "owner range or task grain disagrees with call facts");
  for (auto arg : fn.getArguments())
    if (isa<MemRefType>(arg.getType()))
      for (auto key : {"shape", "strides"}) {
        auto *input =
            facts->arguments[arg.getArgNumber()].getAsObject()->getArray(key);
        auto attr = fn.getArgAttrOfType<DenseI64ArrayAttr>(
            arg.getArgNumber(), std::string("cpu.") + key);
        if (!input || !attr || attr.size() != input->size())
          return fn.emitError("missing task layout");
        for (auto [a, v] : llvm::zip(attr.asArrayRef(), *input))
          if (v.getAsInteger() != a)
            return fn.emitError("incorrect task layout");
      }
  return success();
}
} // namespace

bool ownerTask(func::FuncOp fn) {
  return fn && !fn.empty() &&
         fn.front().front().getName().getStringRef() == "cpu.owner_task";
}
LogicalResult verifyOwnerGrain(func::FuncOp fn, Operation &space,
                               const TargetProfile &p) {
  if (space.getAttr("cpu.vector_panel") != orderedGeometry(space, p))
    return space.emitError(
        "ordered vector panel disagrees with the target or view geometry");
  if (failed(kir::verifyOwnerBody(fn, space)))
    return failure();
  auto facts = p.services.get<CallFacts>();
  auto grain = space.getAttrOfType<IntegerAttr>("cpu.grain");
  auto cached = space.getAttrOfType<IntegerAttr>("cpu.score_cache");
  if (auto axis = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner")) {
    auto reuse =
        facts ? sharedInterval(&space, *facts, *p.services.get<RowMachine>())
              : std::nullopt;
    auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
    int64_t w = batch ? batch.getInt() : 0;
    if (!reuse || axis.getInt() != reuse->axis || cached ||
        !llvm::isPowerOf2_64(w) || w < 2 ||
        w > (space.hasAttr("cpu.value_width")
                 ? std::max(p.services.get<RowMachine>()->orderedMatrixOwners,
                            p.services.get<RowMachine>()->packedOwners)
                 : std::max(
                       p.services.get<RowMachine>()->packedOwners,
                       space.hasAttr("cpu.batch_score_window")
                           ? p.services.get<RowMachine>()->repeatedScoreOwners
                           : 0u)) ||
        !grain || !reuse->supports(w, grain.getInt()) ||
        bool(reuse->extent % w) != space.hasAttr("cpu.owner_pitch"))
      return space.emitError("shared interval must project identical input "
                             "coordinates across independent owners");
    if (space.getRegion(0).hasOneBlock() && axis.getInt() >= 0 &&
        static_cast<unsigned>(axis.getInt()) <
            space.getRegion(0).front().getNumArguments()) {
      Value innerArg = space.getRegion(0).front().getArgument(axis.getInt());
      compilerinfra::IntegerRangeContext tailRanges(fn.getOperation());
      auto badTail = space.walk([&](Operation *op) {
        // Scalarized row publications use memref.store instead of slice_write.
        // Their directly projected owner coordinate has the same packed span.
        if (auto store = dyn_cast<memref::StoreOp>(op)) {
          auto *shape = facts->shapeOf(store.getMemRef());
          for (auto [i, coord] : llvm::enumerate(store.getIndices()))
            if (coord == innerArg &&
                (!shape || i >= shape->size() ||
                 (*shape)[i].getAsInteger().value_or(-1) < reuse->extent))
              return WalkResult::interrupt();
        }
        if (!isa<compilerinfra::TiledAccessOpInterface>(op) ||
            !llvm::is_contained(op->getOperands(), innerArg))
          return WalkResult::advance();
        auto tp = compilerinfra::proveTailAccess(op, &tailRanges);
        return (tp.proven &&
                tp.kind == compilerinfra::TailKind::ExactInBounds)
                   ? WalkResult::advance()
                   : WalkResult::interrupt();
      });
      if (badTail.wasInterrupted())
        return space.emitError(
            "packed cpu.owner_batch tile exceeds proven owner-axis extent");
    }
    auto common = commonOwnerOperations(space, *reuse);
    if (failed(common))
      return space.emitError("could not analyze packed owner uniformity");
    auto bad = space.walk([&](Operation *op) {
      if (op->hasAttr("cpu.owner_common") && !common->contains(op)) {
        op->emitOpError("invalid common value for packed owners");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (bad.wasInterrupted())
      return failure();
  } else {
    auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
    if (!batch || batch.getInt() != 1 ||
        space
            .walk([](Operation *op) {
              return op->hasAttr("cpu.owner_common") ? WalkResult::interrupt()
                                                     : WalkResult::advance();
            })
            .wasInterrupted())
      return space.emitError(
          "unpacked owner space requires cpu.owner_batch = 1 without common marks");
  }
  auto panel = cached ? reusableScores(&space, p) : std::nullopt;
  if (cached && (!panel || cached.getInt() != panel->keys))
    return space.emitError(
        "score cache requires two equivalent contractions over the key axis");
  auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  auto repeat =
      (batch && batch.getInt() > 1) ? repeatedScore(space) : std::nullopt;
  auto window = space.getAttrOfType<IntegerAttr>("cpu.batch_score_window");
  if (window &&
      (!batch || batch.getInt() < 2 || !repeat || window.getInt() <= 0 ||
       window.getInt() >
           scoreSlotLimit(*p.services.get<RowMachine>()) / batch.getInt()))
    return space.emitError("invalid private score window");
  Operation *expectedRecord =
      panel ? panel->record : (window && repeat ? repeat->record : nullptr);
  Operation *expectedReplay =
      panel ? panel->replay : (window && repeat ? repeat->replay : nullptr);
  auto inner = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  auto dotPanel =
      window && inner && batch
          ? selectOrderedDot(space, p, inner.getInt(), batch.getInt())
          : std::nullopt;
  auto scoreTile = space.getAttrOfType<IntegerAttr>("cpu.score_tile");
  if (scoreTile &&
      (!dotPanel ||
       !acceptsScoreTile(*p.services.get<RowMachine>(), scoreTile.getInt(),
                         dotPanel->tokens)))
    return space.emitError("invalid ordered dot tile");
  auto implId = dotPanel ? StringAttr::get(fn.getContext(), dotPanel->implementation(p))
                         : StringAttr{};
  auto valueWidth = space.getAttrOfType<IntegerAttr>("cpu.value_width");
  auto valuePanel = valueWidth && dotPanel
                        ? orderedValuePanel(space, *facts, *dotPanel)
                        : std::nullopt;
  if (valueWidth && (!scoreTile || !valuePanel || !valuePanel->supported(p) ||
                     !window || window.getInt() < valuePanel->tokens ||
                     valuePanel->columns != valueWidth.getInt()))
    return space.emitError("invalid ordered value panel");
  if (space.hasAttr("cpu.worker_output_ftz") !=
      (valuePanel && allowsWorkerOutputFtz(space, p)))
    return space.emitError(
        "worker flush mode requires uniform output denormal permission");
  auto marks = space.walk([&](Operation *v) {
    if (v->getAttr("cpu.pv_engine") !=
        (valuePanel && v == valuePanel->add ? implId : StringAttr{}))
      return WalkResult::interrupt();
    if (v->getAttr("cpu.panel_engine") !=
        ((scoreTile && dotPanel && v == dotPanel->dot) ? implId : StringAttr{}))
      return WalkResult::interrupt();
    if (v->hasAttr("cpu.record_score") != (v == expectedRecord) ||
        v->hasAttr("cpu.replay_score") != (v == expectedReplay))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (marks.wasInterrupted())
    return space.emitError(
        "score recording and replay must refer to the same key and query");
  return verifyOwnerLayouts(fn, space, p);
}

llvm::Error materializeOwnerBuffers(func::FuncOp fn, RewriterBase &rw,
                                    const TargetProfile &profile, StringRef realization) {
  auto &task = fn.front().front();
  task.setAttr("cpu.realization", rw.getStringAttr(realization));
  task.removeAttr("cpu.storage");
  auto &space = task.getRegion(0).front().front();
  auto &body = space.getRegion(0).front();
  Location loc = space.getLoc();
  OpBuilder::InsertionGuard guard(rw);

  auto cached = space.getAttrOfType<IntegerAttr>("cpu.score_cache");
  auto window = space.getAttrOfType<IntegerAttr>("cpu.batch_score_window");
  auto batchAttr = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  auto innerAttr = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  auto *machine = profile.services.get<RowMachine>();
  auto *facts = profile.services.get<CallFacts>();
  std::optional<OrderedValuePanel> prefixValues;
  if (window && batchAttr && innerAttr && machine && facts &&
      machine->panelRowSweeps && !space.hasAttr("cpu.score_tile") &&
      !space.hasAttr("cpu.owner_pitch")) {
    auto batch = batchAttr.getInt();
    auto dot = orderedDotPanel(space, *facts, innerAttr.getInt(), batch,
                               /*requiresFtz=*/false);
    auto reuse = sharedInterval(&space, *facts, *machine);
    if (dot && dot->element.isBF16() && dot->tokens <= window.getInt() &&
        reuse && reuse->axis == innerAttr.getInt() && reuse->extent == dot->tokens)
      if (auto value = orderedValuePanel(space, *facts, *dot, /*requiresFtz=*/false);
          value && !value->separate && preferFiniteValuePrefix(
              *machine, kir::ownerCount(&space, *facts), batch, dot->tokens,
              value->columns, value->elements))
        prefixValues = value;
  }

  auto isCommonVal = [&](Value v) -> bool {
    if (!batchAttr || batchAttr.getInt() <= 1)
      return false;
    if (auto ba = dyn_cast<BlockArgument>(v)) {
      if (ba.getOwner() == &body)
        return !innerAttr || int64_t(ba.getArgNumber()) != innerAttr.getInt();
      if (auto lp = dyn_cast<scf::ForOp>(ba.getOwner()->getParentOp()))
        return v == lp.getInductionVar();
      return true;
    }
    auto *def = v.getDefiningOp();
    return def && def->hasAttr("cpu.owner_common");
  };

  // 2. Tighten associative fold upper bounds under monotonic prefix predicates
  {
    auto topLoops = llvm::to_vector(body.getOps<scf::ForOp>());
    auto isFloatConst = [](Value v, bool wantNegInf, bool wantZero) {
      auto cst = v ? v.getDefiningOp<arith::ConstantOp>() : arith::ConstantOp();
      auto fa = cst ? dyn_cast<FloatAttr>(cst.getValue()) : FloatAttr();
      if (!fa)
        return false;
      return (wantNegInf && fa.getValue().isNegInfinity()) ||
             (wantZero && fa.getValue().isPosZero());
    };
    auto sameTopExpr = [&](auto &self, Value x, Value y) -> bool {
      if (x == y)
        return true;
      auto *px = x ? x.getDefiningOp() : nullptr;
      auto *py = y ? y.getDefiningOp() : nullptr;
      if (!px || !py || px->getBlock() != &body || py->getBlock() != &body ||
          px->getName() != py->getName() || px->getNumRegions() != 0 ||
          px->getNumResults() != 1 || x.getType() != y.getType() ||
          px->getPropertiesAsAttribute() != py->getPropertiesAsAttribute() ||
          px->getNumOperands() != py->getNumOperands())
        return false;
      return llvm::all_of(
          llvm::zip(px->getOperands(), py->getOperands()),
          [&](auto pair) { return self(self, std::get<0>(pair), std::get<1>(pair)); });
    };
    auto isTopLevelVal = [&](Value v) {
      if (auto ba = dyn_cast<BlockArgument>(v))
        return ba.getOwner() == &body || ba.getOwner() == &fn.front();
      auto *def = v.getDefiningOp();
      return def && def->getBlock() == &body &&
             def->isBeforeInBlock(topLoops.front());
    };
    auto extractPrefixBound = [&](Value cond, Value iv,
                                  bool &inPrefixWhenTrue) -> Value {
      auto cmp = cond ? cond.getDefiningOp<arith::CmpIOp>() : arith::CmpIOp();
      if (!cmp)
        return {};
      auto pred = cmp.getPredicate();
      if (pred == arith::CmpIPredicate::sge && cmp.getRhs() == iv &&
          isTopLevelVal(cmp.getLhs())) {
        inPrefixWhenTrue = true;
        return cmp.getLhs();
      }
      if (pred == arith::CmpIPredicate::sle && cmp.getLhs() == iv &&
          isTopLevelVal(cmp.getRhs())) {
        inPrefixWhenTrue = true;
        return cmp.getRhs();
      }
      return {};
    };
    Value guardedView;
    auto zeroOutOfPrefix = [&](auto &self, Value v, Value iv,
                               Value &boundOut) -> bool {
      if (auto sel = v.getDefiningOp<arith::SelectOp>()) {
        bool inTrue = false;
        Value bnd = extractPrefixBound(sel.getCondition(), iv, inTrue);
        if (!bnd)
          return false;
        Value outVal = inTrue ? sel.getFalseValue() : sel.getTrueValue();
        if (!isFloatConst(outVal, false, true))
          return false;
        if (boundOut && !sameTopExpr(sameTopExpr, boundOut, bnd))
          return false;
        boundOut = bnd;
        return true;
      }
      auto *def = v.getDefiningOp();
      if (!def)
        return false;
      if (isa<arith::TruncFOp, arith::ExtFOp>(def) ||
          def->getName().stripDialect() == "lane_splat")
        return self(self, def->getOperand(0), iv, boundOut);
      if (auto mul = dyn_cast<arith::MulFOp>(def)) {
        // A masked zero times Inf or NaN is observable. The selected PV
        // contract has already proved the packed view immutable for this call.
        if (!mul->hasOneUse())
          return false;
        auto *add = *mul->getUsers().begin();
        if (!add->hasAttr("cpu.pv_engine") &&
            (!prefixValues || add != prefixValues->add))
          return false;
        for (unsigned i = 0; i < 2; ++i) {
          auto ext = mul->getOperand(i).getDefiningOp<arith::ExtFOp>();
          auto *read = (ext ? ext.getIn() : mul->getOperand(i)).getDefiningOp();
          if (!read || read->getName().stripDialect() != "slice_read")
            continue;
          Value view = read->getOperand(0);
          if ((add->hasAttr("cpu.pv_engine") || read == prefixValues->read) &&
              (!guardedView || guardedView == view) &&
              self(self, mul->getOperand(1-i), iv, boundOut)) {
            guardedView = view;
            return true;
          }
        }
      }
      return false;
    };

    bool allBounded = !topLoops.empty();
    Value commonBound;
    for (size_t li = 0; li < topLoops.size() && allBounded; ++li) {
      scf::ForOp lp = topLoops[li];
      if (!lp->hasAttr("kir.reassociate") ||
          !matchPattern(lp.getStep(), m_One()) || lp.getNumResults() == 0) {
        allBounded = false;
        break;
      }
      if (li > 0 &&
          (!sameTopExpr(sameTopExpr, topLoops[0].getLowerBound(),
                        lp.getLowerBound()) ||
           !sameTopExpr(sameTopExpr, topLoops[0].getUpperBound(),
                        lp.getUpperBound()))) {
        allBounded = false;
        break;
      }
      Value iv = lp.getInductionVar();
      auto *term = lp.getBody()->getTerminator();
      for (unsigned k = 0; k < lp.getNumResults(); ++k) {
        Value initArg = lp.getInitArgs()[k];
        Value iterArg = lp.getRegionIterArgs()[k];
        Value yVal = term->getOperand(k);
        if (auto mx = yVal.getDefiningOp<arith::MaxNumFOp>()) {
          if (!isFloatConst(initArg, true, false)) {
            allBounded = false;
            break;
          }
          Value stepVal =
              mx.getLhs() == iterArg
                  ? mx.getRhs()
                  : (mx.getRhs() == iterArg ? mx.getLhs() : Value{});
          auto sel =
              stepVal ? stepVal.getDefiningOp<arith::SelectOp>() : arith::SelectOp();
          bool inTrue = false;
          Value bnd =
              sel ? extractPrefixBound(sel.getCondition(), iv, inTrue) : Value{};
          Value outVal =
              sel ? (inTrue ? sel.getFalseValue() : sel.getTrueValue()) : Value{};
          if (!bnd || !isFloatConst(outVal, true, false) ||
              (commonBound && !sameTopExpr(sameTopExpr, commonBound, bnd))) {
            allBounded = false;
            break;
          }
          commonBound = bnd;
        } else if (auto ad = yVal.getDefiningOp<arith::AddFOp>()) {
          Value delta =
              ad.getLhs() == iterArg
                  ? ad.getRhs()
                  : (ad.getRhs() == iterArg ? ad.getLhs() : Value{});
          if (!delta || !zeroOutOfPrefix(zeroOutOfPrefix, delta, iv, commonBound)) {
            allBounded = false;
            break;
          }
        } else {
          allBounded = false;
          break;
        }
      }
    }

    bool scanValues = guardedView && prefixValues &&
                      guardedView == prefixValues->read->getOperand(0);
    if (allBounded && commonBound &&
        (!scanValues || commonBound == body.getArgument(innerAttr.getInt()))) {
      int64_t B = batchAttr ? batchAttr.getInt() : 1;
      bool canTighten = false;
      rw.setInsertionPoint(topLoops.front());
      auto maybeMarkCommon = [&](Operation *op) -> Value {
        if (B > 1)
          op->setAttr("cpu.owner_common", rw.getUnitAttr());
        return op->getResult(0);
      };
      Value exclusive;
      if (B == 1) {
        Value c1 = rw.create<arith::ConstantIndexOp>(loc, 1);
        exclusive = rw.create<arith::AddIOp>(loc, commonBound, c1);
        canTighten = true;
      } else if (isCommonVal(commonBound)) {
        Value c1 = maybeMarkCommon(rw.create<arith::ConstantIndexOp>(loc, 1));
        exclusive =
            maybeMarkCommon(rw.create<arith::AddIOp>(loc, commonBound, c1));
        canTighten = true;
      } else if (innerAttr &&
                 commonBound == body.getArgument(innerAttr.getInt())) {
        Value cB = maybeMarkCommon(rw.create<arith::ConstantIndexOp>(loc, B));
        Value c1 = maybeMarkCommon(rw.create<arith::ConstantIndexOp>(loc, 1));
        // The displaced final packet overlaps its predecessor. Their common
        // upper bound must cover both, including the last logical owner.
        if (auto pitch = space.getAttrOfType<IntegerAttr>("cpu.owner_pitch")) {
          Value from =
              rw.create<arith::ConstantIndexOp>(loc, pitch.getInt() - 2 * B);
          Value last =
              rw.create<arith::ConstantIndexOp>(loc, pitch.getInt() - 1);
          Value fringe = rw.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::sge, commonBound, from);
          commonBound =
              rw.create<arith::SelectOp>(loc, fringe, last, commonBound);
        }
        Value qGrp = maybeMarkCommon(
            rw.create<arith::FloorDivSIOp>(loc, commonBound, cB));
        Value nextGrp =
            maybeMarkCommon(rw.create<arith::AddIOp>(loc, qGrp, c1));
        exclusive = maybeMarkCommon(rw.create<arith::MulIOp>(loc, nextGrp, cB));
        canTighten = true;
      }
      if (canTighten) {
        Value lo0 = topLoops.front().getLowerBound();
        Value hi0 = topLoops.front().getUpperBound();
        if (scanValues) {
          int64_t strip = machine->orderedDotTokens;
          int64_t columns = prefixValues->columns;
          int64_t width = orderedRegisterValueWidth(*machine, B, strip,
                                                     columns, /*widen=*/true);
          strip = orderedReplayTokens(*machine, B, strip, prefixValues->tokens,
                                      columns, width);
          Value tile = maybeMarkCommon(rw.create<arith::ConstantIndexOp>(loc, strip));
          Value padding = maybeMarkCommon(rw.create<arith::ConstantIndexOp>(loc, strip - 1));
          Value padded = maybeMarkCommon(rw.create<arith::AddIOp>(loc, exclusive, padding));
          Value trips = maybeMarkCommon(rw.create<arith::DivSIOp>(loc, padded, tile));
          exclusive = maybeMarkCommon(rw.create<arith::MulIOp>(loc, trips, tile));
        } else if (auto scoreTile =
                       space.getAttrOfType<IntegerAttr>("cpu.score_tile");
                   guardedView && scoreTile && machine &&
                   machine->orderedDotTokens > 0 &&
                   space.hasAttr("cpu.value_width")) {
          int64_t step = std::lcm(B, scoreTile.getInt());
          APInt hiConst;
          if (step > B && matchPattern(hi0, m_ConstantInt(&hiConst)) &&
              hiConst.isStrictlyPositive() &&
              (hiConst.getSExtValue() % step) == 0) {
            Value tile =
                maybeMarkCommon(rw.create<arith::ConstantIndexOp>(loc, step));
            Value padding = maybeMarkCommon(
                rw.create<arith::ConstantIndexOp>(loc, step - 1));
            Value padded = maybeMarkCommon(
                rw.create<arith::AddIOp>(loc, exclusive, padding));
            Value trips =
                maybeMarkCommon(rw.create<arith::DivSIOp>(loc, padded, tile));
            exclusive =
                maybeMarkCommon(rw.create<arith::MulIOp>(loc, trips, tile));
          }
        }
        if (guardedView) {
          OperationState check(loc, "cpu.all_finite");
          check.addOperands(guardedView);
          auto view = cast<BlockArgument>(guardedView);
          auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(
              view.getArgNumber(), "cpu.shape");
          auto element =
              cast<FloatType>(getElementTypeOrSelf(guardedView.getType()));
          check.addAttribute(
              "magnitude_limit",
              rw.getI64IntegerAttr(shared::normalizedMagnitudeBits(
                  element, shape[shape.size() - 2],
                  shared::narrowestPublication(space, element))));
          check.addTypes(rw.getI1Type());
          Value finite = maybeMarkCommon(rw.create(check));
          exclusive = maybeMarkCommon(
              rw.create<arith::SelectOp>(loc, finite, exclusive, hi0));
        }
        Value gtLo = maybeMarkCommon(rw.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::sgt, exclusive, lo0));
        Value clamped = maybeMarkCommon(
            rw.create<arith::SelectOp>(loc, gtLo, exclusive, lo0));
        Value ltHi = maybeMarkCommon(rw.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::slt, clamped, hi0));
        Value tightHi = maybeMarkCommon(
            rw.create<arith::SelectOp>(loc, ltHi, clamped, hi0));
        for (scf::ForOp lp : topLoops) {
          lp.getLowerBoundMutable().assign(lo0);
          lp.getUpperBoundMutable().assign(tightHi);
        }
      }
    }
  }

  if (!cached && !window)
    return llvm::Error::success();

  Operation *recordOp = nullptr, *replayOp = nullptr;
  space.walk([&](Operation *op) {
    if (op->hasAttr("cpu.record_score"))
      recordOp = op;
    if (op->hasAttr("cpu.replay_score"))
      replayOp = op;
  });
  if (!replayOp && recordOp)
    if (auto rep = repeatedScore(space); rep && rep->record == recordOp) {
      replayOp = rep->replay;
      replayOp->setAttr("cpu.replay_score", rw.getUnitAttr());
    }
  if (!recordOp || !replayOp)
    return llvm::createStringError(
        "missing score record/replay marks for local buffer materialization");

  int64_t slots = cached ? cached.getInt() : window.getInt();
  StringRef role = cached ? "score_cache" : "score_window";
  rw.setInsertionPointToStart(&body);
  OperationState bufState(loc, "cpu.local_buffer");
  bufState.addAttribute("elements", rw.getI64IntegerAttr(slots));
  bufState.addAttribute("element_type", TypeAttr::get(rw.getF32Type()));
  bufState.addAttribute("role", rw.getStringAttr(role));
  bufState.addTypes(MemRefType::get({slots}, rw.getF32Type()));
  // Further consumers can share the recorded score when every token fits.
  // Their epilogues (including division by a previously reduced mass) stay
  // in their original loops. Re-prove equivalence and alias safety across
  // the full interval before introducing any stores to the private window.
  SmallVector<RepeatedScore> extraReplays;
  if (window) {
    auto producer = recordOp->getParentOfType<scf::ForOp>();
    auto firstConsumer = replayOp->getParentOfType<scf::ForOp>();
    auto lo = getConstantIntValue(producer.getLowerBound());
    auto hi = getConstantIntValue(producer.getUpperBound());
    if (lo && hi && *lo >= 0 && *hi >= *lo && *hi - *lo <= slots) {
      for (auto next : body.getOps<scf::ForOp>()) {
        if (!firstConsumer->isBeforeInBlock(next))
          continue;
        auto match = repeatedScore(space, next);
        if (match && match->record == recordOp)
          extraReplays.push_back(*match);
      }
    }
  }
  Value buf = rw.create(bufState)->getResult(0);
  for (auto &match : extraReplays) {
    auto next = match.second;
    rw.setInsertionPoint(match.replay);
    auto offset = rw.create<arith::SubIOp>(loc, next.getInductionVar(), next.getLowerBound());
    offset->setAttr("cpu.owner_common", rw.getUnitAttr());
    OperationState ld(loc, "cpu.buffer_load");
    ld.addOperands({buf, offset});
    ld.addTypes(match.replay->getResultTypes());
    rw.replaceOp(match.replay, rw.create(ld)->getResults());
    eraseDeadInBlock(*next.getBody(), rw);
  }

  if (cached) {
    auto loop1 = recordOp->getParentOfType<scf::ForOp>();
    auto loop2 = replayOp->getParentOfType<scf::ForOp>();
    if (!loop1 || !loop2)
      return llvm::createStringError("score cache marks must reside in folds");
    recordOp->removeAttr("cpu.record_score");
    rw.setInsertionPointAfter(recordOp);
    OperationState st(loc, "cpu.buffer_store");
    st.addOperands({recordOp->getResult(0), buf, loop1.getInductionVar()});
    rw.create(st);

    rw.setInsertionPoint(replayOp);
    OperationState ld(loc, "cpu.buffer_load");
    ld.addOperands({buf, loop2.getInductionVar()});
    ld.addTypes(replayOp->getResult(0).getType());
    Value loaded = rw.create(ld)->getResult(0);
    replayOp->replaceAllUsesWith(ValueRange{loaded});
    rw.eraseOp(replayOp);
    eraseDeadInBlock(*loop2.getBody(), rw);
    return llvm::Error::success();
  }

  // Materialize windowed score recording, replay, and over-window recompute
  auto loop1 = recordOp->getParentOfType<scf::ForOp>();
  auto loop2 = replayOp->getParentOfType<scf::ForOp>();
  if (!loop1 || !loop2 || loop1->getBlock() != &body ||
      loop2->getBlock() != &body)
    return llvm::createStringError(
        "windowed score marks must reside in top-level owner folds");

  auto markCommon = [&](Operation *op) -> Value {
    op->setAttr("cpu.owner_common", rw.getUnitAttr());
    return op->getResult(0);
  };

  Value lo = loop1.getLowerBound();
  Value hi = loop1.getUpperBound();
  recordOp->removeAttr("cpu.record_score");

  rw.setInsertionPointAfter(recordOp);
  Value off1 =
      markCommon(rw.create<arith::SubIOp>(loc, loop1.getInductionVar(), lo));
  Value win1 = markCommon(rw.create<arith::ConstantIndexOp>(loc, slots));
  Value inWin = markCommon(
      rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, off1, win1));
  auto storeIf = rw.create<scf::IfOp>(loc, TypeRange{}, inWin, false);
  storeIf->setAttr("cpu.window_guard", rw.getUnitAttr());
  rw.setInsertionPointToStart(&storeIf.getThenRegion().front());
  OperationState st(loc, "cpu.buffer_store");
  st.addOperands({recordOp->getResult(0), buf, off1});
  rw.create(st);

  // Build two-way scf.if (hi - lo <= slots) around loop2
  rw.setInsertionPoint(loop2);
  Value span = markCommon(rw.create<arith::SubIOp>(loc, hi, lo));
  Value win2 = markCommon(rw.create<arith::ConstantIndexOp>(loc, slots));
  Value fits = markCommon(
      rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, span, win2));
  auto replayIf =
      rw.create<scf::IfOp>(loc, loop2.getResultTypes(), fits, true);
  replayIf->setAttr("cpu.window_branch", rw.getUnitAttr());

  // Then branch: clone loop2, replace replayOp with buffer_load, erase dead score ops
  {
    auto &thenBb = replayIf.getThenRegion().front();
    rw.setInsertionPointToStart(&thenBb);
    IRMapping map;
    auto replayLoop = cast<scf::ForOp>(rw.clone(*loop2.getOperation(), map));
    Operation *clonedReplay = nullptr;
    for (Operation &op : *replayLoop.getBody()) {
      if (op.hasAttr("cpu.replay_score")) {
        clonedReplay = &op;
        break;
      }
    }
    if (!clonedReplay)
      return llvm::createStringError("missing cloned replay op in window");
    rw.setInsertionPoint(clonedReplay);
    Value off2 = markCommon(
        rw.create<arith::SubIOp>(loc, replayLoop.getInductionVar(), lo));
    OperationState ld(loc, "cpu.buffer_load");
    ld.addOperands({buf, off2});
    ld.addTypes(clonedReplay->getResult(0).getType());
    Value loaded = rw.create(ld)->getResult(0);
    clonedReplay->replaceAllUsesWith(ValueRange{loaded});
    rw.eraseOp(clonedReplay);
    eraseDeadInBlock(*replayLoop.getBody(), rw);

    rw.setInsertionPointToEnd(&thenBb);
    if (thenBb.mightHaveTerminator())
      thenBb.getTerminator()->erase();
    rw.create<scf::YieldOp>(loc, replayLoop.getResults());
  }

  // Else branch: move original loop2 for over-window recomputation
  replayOp->removeAttr("cpu.replay_score");
  loop2.walk([](arith::AddFOp add) { add->removeAttr("cpu.pv_engine"); });
  loop2->replaceAllUsesWith(replayIf.getResults());
  {
    auto &elseBb = replayIf.getElseRegion().front();
    if (elseBb.mightHaveTerminator())
      elseBb.getTerminator()->erase();
    loop2->moveBefore(&elseBb, elseBb.end());
    rw.setInsertionPointToEnd(&elseBb);
    rw.create<scf::YieldOp>(loc, loop2.getResults());
  }
  return llvm::Error::success();
}

LogicalResult verifyOwnerBuffers(func::FuncOp fn, const TargetProfile &p,
                                 StringRef realization) {
  auto &task = fn.front().front();
  Builder b(fn.getContext());
  if (task.getOperands() != fn.getArguments() ||
      !llvm::hasSingleElement(task.getRegion(0)) ||
      task.getRegion(0).front().getOperations().size() != 2 ||
      fn.front().getOperations().size() != 3 ||
      task.getNextNode()->getName().getStringRef() != "cpu.join" ||
      task.getNextNode()->getOperand(0) != task.getResult(0) ||
      task.getRegion(0).front().back().getName().getStringRef() != "cpu.end")
    return task.emitError("invalid ordered task captures or completion");
  if (task.hasAttr("cpu.storage") ||
      task.getAttr("cpu.realization") != b.getStringAttr(realization))
    return task.emitError("incorrect ordered task carry storage");

  auto &space = task.getRegion(0).front().front();
  if (space.getName().getStringRef() != "cpu.owner_space" ||
      !llvm::hasSingleElement(space.getRegion(0)))
    return space.emitError("expected cpu.owner_space");
  if (failed(verifyOwnerLayouts(fn, space, p)))
    return failure();

  auto valueWidth = space.getAttrOfType<IntegerAttr>("cpu.value_width");
  vector::ContractionOp matrixScore;
  SmallVector<vector::ContractionOp, 2> nativePanels;
  if (valueWidth && space.hasAttr("cpu.explicit_owner_group")) {
    space.walk([&](vector::ContractionOp op) {
      if (op->hasAttr("cpu.panel_view_axes"))
        nativePanels.push_back(op);
    });
    auto scoreTile = space.getAttrOfType<IntegerAttr>("cpu.score_tile");
    auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
    auto shape = space.getAttrOfType<DenseI64ArrayAttr>("cpu.score_shape");
    if (nativePanels.size() != 2 || !scoreTile || !batch || !shape ||
        shape.size() != 2)
      return space.emitError("invalid explicit native attention panels");
    auto [score, value] = std::pair{nativePanels[0], nativePanels[1]};
    auto engine = score->getAttrOfType<StringAttr>("ci.implementation");
    auto scoreResult = dyn_cast<VectorType>(score.getResult().getType());
    auto valueResult = dyn_cast<VectorType>(value.getResult().getType());
    if (!engine || value->getAttr("ci.implementation") != engine ||
        !scoreResult || !valueResult ||
        scoreResult.getShape() != ArrayRef<int64_t>{batch.getInt(), scoreTile.getInt()} ||
        valueResult.getShape() != ArrayRef<int64_t>{batch.getInt(), valueWidth.getInt()} ||
        !scoreResult.getElementType().isF32() || !valueResult.getElementType().isF32() ||
        score.getLhsType().getNumElements() != batch.getInt() * shape[1] ||
        value.getLhsType().getNumElements() != batch.getInt() * scoreTile.getInt())
      return space.emitError("native score and replay panels disagree with the CPU tile");
    if (auto error = p.checkImplementation(engine.getValue()))
      return space.emitError() << llvm::toString(std::move(error));
  }
  bool badScore = space.walk([&](vector::ContractionOp op) {
    if (!op->hasAttr("cpu.score_panel"))
      return WalkResult::advance();
    if (matrixScore)
      return WalkResult::interrupt();
    matrixScore = op;
    return WalkResult::advance();
  }).wasInterrupted();
  auto projection = matrixScore ? readProjectionOperands(space) : ProjectionOperands{};
  if (badScore || (matrixScore && !projection.scores))
    return space.emitError("invalid materialized score contraction");
  auto relativeToken = [](Value token, scf::ForOp loop) {
    if (matchPattern(loop.getLowerBound(), m_Zero()))
      return token == loop.getInductionVar();
    auto offset = token.getDefiningOp<arith::SubIOp>();
    return offset && offset.getLhs() == loop.getInductionVar() &&
           offset.getRhs() == loop.getLowerBound();
  };
  Value matrixScores;
  if (matrixScore) {
    auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
    auto *load = projection.scores->dot;
    auto keyLoop = load->getParentOfType<scf::ForOp>();
    auto result = dyn_cast<VectorType>(matrixScore.getResult().getType());
    auto store = matrixScore->hasOneUse()
        ? dyn_cast<vector::TransferWriteOp>(*matrixScore->getUsers().begin())
        : vector::TransferWriteOp{};
    if (!batch || !keyLoop || !result || !store ||
        !load->hasAttr("cpu.group_score_load") || load->getNumOperands() != 3 ||
        load->getOperand(0) != store.getSource() ||
        !relativeToken(load->getOperand(1), keyLoop) ||
        !load->getOperand(2).getDefiningOp() ||
        load->getOperand(2).getDefiningOp()->getName().getStringRef() != "cpu.owner_lane" ||
        result.getShape() != ArrayRef<int64_t>{projection.scores->tokens, batch.getInt()})
      return matrixScore.emitError("invalid grouped score write or owner read");
    matrixScores = store.getSource();
  }
  if (space.hasAttr("cpu.worker_output_ftz") !=
      (valueWidth && allowsWorkerOutputFtz(space, p)))
    return space.emitError("invalid materialized worker denormal mode");
  Value valueWeights, valueOutput;
  if (valueWidth && nativePanels.empty()) {
    auto inner = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
    auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
    auto qk = matrixScore ? projection.scores : inner && batch
                  ? selectOrderedDot(space, p, inner.getInt(), batch.getInt())
                  : std::nullopt;
    auto contract = projection.valueContract;
    auto pv = contract ? projection.values :
        qk ? orderedValuePanel(space, *p.services.get<CallFacts>(), *qk)
           : std::nullopt;
    auto engine = qk ? b.getStringAttr(qk->implementation(p)) : StringAttr{};
    if (!pv || !pv->supported(p) || pv->columns != valueWidth.getInt() ||
        (matrixScore && matrixScore->getAttr("ci.implementation") != engine) ||
        qk->dot->getAttr("cpu.panel_engine") != engine ||
        space
            .walk([&](Operation *op) {
              return op->getAttr("cpu.pv_engine") ==
                             (!contract && op == pv->add ? engine : StringAttr{})
                         ? WalkResult::advance()
                         : WalkResult::interrupt();
            })
            .wasInterrupted())
      return space.emitError(
          "materialized value projection must match the marked replay fold");
    if (contract) {
      auto weights = contract.getLhs().getDefiningOp<vector::TransferReadOp>();
      auto values = contract.getRhs().getDefiningOp<vector::TransferReadOp>();
      auto out = contract->hasOneUse()
          ? dyn_cast<vector::TransferWriteOp>(*contract->getUsers().begin())
          : vector::TransferWriteOp{};
      auto storeShape = [&](VectorType type, ArrayRef<int64_t> shape, Type element) {
        return type.getShape() == shape && type.getElementType() == element;
      };
      if (!batch || !weights || !values || !out ||
          contract->getAttr("ci.implementation") != engine ||
          !storeShape(weights.getVectorType(), {qk->tokens, batch.getInt()}, qk->element) ||
          !storeShape(values.getVectorType(), {qk->tokens, pv->columns}, qk->element) ||
          !storeShape(out.getVectorType(), {batch.getInt(), pv->columns}, b.getF32Type()) ||
          (qk->element.isBF16() && !intentdsl::kir::permitsBf16Dot(contract)))
        return contract.emitError("invalid grouped value contraction or destination");
      valueWeights = weights.getSource();
      valueOutput = out.getSource();
    }
  } else if (space
                 .walk([](Operation *op) {
                   return op->hasAttr("cpu.pv_engine") ? WalkResult::interrupt()
                                                       : WalkResult::advance();
                 })
                 .wasInterrupted()) {
    return space.emitError("value contraction requires an ordered value panel");
  }
  if (!valueWidth) {
    for (auto &op : space.getRegion(0).front()) {
      if (op.getName().getStringRef() != "cpu.local_buffer" || !op.hasAttr("cpu.group_once"))
        continue;
      auto role = op.getAttrOfType<StringAttr>("role");
      if (role == "token_weights")
        valueWeights = op.getResult(0);
      if (role == "value_panel")
        valueOutput = op.getResult(0);
    }
    if (bool(valueWeights) != bool(valueOutput))
      return space.emitError("incomplete grouped replay storage");
  }
  // No unmaterialized score marks may remain at cpu@buffers
  bool lingeringMarks = space
                            .walk([](Operation *op) {
                              return (op->hasAttr("cpu.record_score") ||
                                      op->hasAttr("cpu.replay_score"))
                                         ? WalkResult::interrupt()
                                         : WalkResult::advance();
                            })
                            .wasInterrupted();
  if (lingeringMarks)
    return space.emitError("unmaterialized score record/replay mark at cpu@buffers");

  auto cached = space.getAttrOfType<IntegerAttr>("cpu.score_cache");
  auto window = space.getAttrOfType<IntegerAttr>("cpu.batch_score_window");
  auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  if (window &&
      (!batch || batch.getInt() < 2 || window.getInt() <= 0 ||
       window.getInt() >
           scoreSlotLimit(*p.services.get<RowMachine>()) / batch.getInt()))
    return space.emitError("invalid materialized score window");

  bool explicitGroup = space.hasAttr("cpu.explicit_owner_group");
  Operation *localBuf = nullptr;
  Operation *scoreStore = nullptr, *scoreLoad = nullptr;
  SmallVector<Operation *> fullWindowReads;
  auto validAccess = [&](Value buffer, Type valueType, OperandRange indices) {
    auto *storage = explicitGroup ? buffer.getDefiningOp() : localBuf;
    if (!storage || storage->getName().getStringRef() != "cpu.local_buffer" ||
        storage->getBlock() != &space.getRegion(0).front() ||
        buffer != storage->getResult(0))
      return false;
    auto memref = cast<MemRefType>(buffer.getType());
    return valueType == memref.getElementType() &&
           indices.size() == static_cast<size_t>(memref.getRank());
  };
  bool badBuf =
      space
          .walk([&](Operation *op) {
            if (kir::privateStorage(*op))
              return WalkResult::advance();
            auto n = op->getName().getStringRef();
            if (n == "cpu.local_buffer") {
              if (op->hasAttr("cpu.group_once")) {
                auto elems = op->getAttrOfType<IntegerAttr>("elements");
                auto type = dyn_cast<MemRefType>(op->getResult(0).getType());
                auto role = op->getAttrOfType<StringAttr>("role");
                bool valueScratch = type && role &&
                    ((role == "token_weights" && op->getResult(0) == valueWeights) ||
                     (role == "value_panel" && op->getResult(0) == valueOutput)) &&
                    type.getRank() == 2 && op->getBlock() == &space.getRegion(0).front();
                if (!elems || elems.getInt() <= 0 || !type || !type.hasStaticShape() ||
                    type.getNumElements() != elems.getInt() ||
                    op->getAttr("element_type") != TypeAttr::get(type.getElementType()) ||
                    !role ||
                    (!valueScratch && (role == "score_panel"
                         ? op->getResult(0) != matrixScores || type.getRank() != 2 ||
                               !type.getElementType().isF32()
                         : !matrixScore || role != "packed_queries" || type.getRank() != 1 ||
                               !type.getElementType().isBF16() ||
                               !op->getParentOp()->hasAttr("cpu.group_once"))))
                  return WalkResult::interrupt();
                return WalkResult::advance();
              }
              if ((!explicitGroup && localBuf) ||
                  op->getBlock() != &space.getRegion(0).front())
                return WalkResult::interrupt();
              auto elems = op->getAttrOfType<IntegerAttr>("elements");
              auto role = op->getAttrOfType<StringAttr>("role");
              auto mt = dyn_cast<MemRefType>(op->getResult(0).getType());
              if (!elems || elems.getInt() <= 0 || !mt || mt.getRank() != 1 ||
                  mt.getDimSize(0) != elems.getInt() || !mt.getElementType().isF32() ||
                  op->getAttr("element_type") != TypeAttr::get(mt.getElementType()) || !role)
                return WalkResult::interrupt();
              localBuf = op;
            } else if (n == "cpu.buffer_store") {
              if (op->getOperand(1) == valueWeights) {
                auto loop = dyn_cast<scf::ForOp>(op->getParentOp());
                auto type = cast<MemRefType>(valueWeights.getType());
                return loop && loop->hasAttr("cpu.value_replay") &&
                               op->getNumOperands() == 4 &&
                               op->getOperand(0).getType() == type.getElementType() &&
                               relativeToken(op->getOperand(2), loop) &&
                               op->getOperand(3).getDefiningOp() &&
                               op->getOperand(3).getDefiningOp()->getName().getStringRef() ==
                                   "cpu.owner_lane"
                           ? WalkResult::advance() : WalkResult::interrupt();
              }
              if ((!explicitGroup && scoreStore) ||
                  !validAccess(op->getOperand(1), op->getOperand(0).getType(),
                                             op->getOperands().drop_front(2)))
                return WalkResult::interrupt();
              scoreStore = op;
            } else if (n == "cpu.buffer_load") {
              if (op->getOperand(0) == valueWeights) {
                auto group = op->getParentOfType<scf::ExecuteRegionOp>();
                auto type = cast<MemRefType>(valueWeights.getType());
                return group && group->hasAttr("cpu.group_once") &&
                               op->getNumOperands() == 3 &&
                               op->getResult(0).getType() == type.getElementType()
                           ? WalkResult::advance() : WalkResult::interrupt();
              }
              if (matrixScore && op == projection.scores->dot &&
                  op->hasAttr("cpu.group_score_load")) {
                auto *storage = op->getOperand(0).getDefiningOp();
                auto role = storage ? storage->getAttrOfType<StringAttr>("role")
                                    : StringAttr{};
                return role == "score_panel" && storage->hasAttr("cpu.group_once") &&
                               op->getNumOperands() == 3 &&
                               op->getResult(0).getType().isF32()
                           ? WalkResult::advance() : WalkResult::interrupt();
              }
              if (!validAccess(op->getOperand(0), op->getResult(0).getType(),
                                            op->getOperands().drop_front()))
                return WalkResult::interrupt();
              auto branch = op->getParentOfType<scf::IfOp>();
              if (window && (!branch || !branch->hasAttr("cpu.window_branch")))
                fullWindowReads.push_back(op);
              else if (explicitGroup || !scoreLoad)
                scoreLoad = op;
              else
                return WalkResult::interrupt();
            }
            return WalkResult::advance();
          })
          .wasInterrupted();
  if (badBuf)
    return space.emitError("invalid task-local buffer operation in cpu.owner_space");

  if (cached || window) {
    int64_t expected = cached ? cached.getInt() : window.getInt();
    if (!localBuf ||
        localBuf->getAttrOfType<IntegerAttr>("elements").getInt() != expected ||
        !scoreStore || !scoreLoad)
      return space.emitError("missing materialized local score buffer, store, or load");
    if (window) {
      int64_t slots = window.getInt();
      auto isConstIdx = [](Value v, int64_t want) {
        auto cst = v ? v.getDefiningOp<arith::ConstantIndexOp>()
                     : arith::ConstantIndexOp();
        return cst && cst.value() == want;
      };
      auto sameBound = [&](auto &self, Value x, Value y) -> bool {
        if (x == y)
          return true;
        auto *px = x ? x.getDefiningOp() : nullptr;
        auto *py = y ? y.getDefiningOp() : nullptr;
        if (!px || !py || px->getName() != py->getName() ||
            px->getNumRegions() != 0 || py->getNumRegions() != 0 ||
            px->getNumResults() != 1 || py->getNumResults() != 1 ||
            x.getType() != y.getType() ||
            px->getPropertiesAsAttribute() != py->getPropertiesAsAttribute() ||
            px->getNumOperands() != py->getNumOperands())
          return false;
        return llvm::all_of(
            llvm::zip(px->getOperands(), py->getOperands()), [&](auto pair) {
              return self(self, std::get<0>(pair), std::get<1>(pair));
            });
      };
      auto isSubOf = [&](Value v, Value lhsWant, Value rhsWant) {
        auto sub = v ? v.getDefiningOp<arith::SubIOp>() : arith::SubIOp();
        return sub && sameBound(sameBound, sub.getLhs(), lhsWant) &&
               sameBound(sameBound, sub.getRhs(), rhsWant);
      };

      auto guardIf = dyn_cast<scf::IfOp>(scoreStore->getParentOp());
      auto branchIf = scoreLoad->getParentOfType<scf::IfOp>();
      if (!guardIf || !branchIf || !guardIf->hasAttr("cpu.window_guard") ||
          !branchIf->hasAttr("cpu.window_branch"))
        return space.emitError("windowed score accesses require a store guard and a replay branch");
      // Only the conditions actually guarding these accesses may use the
      // masked-store and cached-replay lowerings. Other ifs lower normally.
      if (space.walk([&](scf::IfOp op) {
            return (op != guardIf && op->hasAttr("cpu.window_guard")) ||
                           (op != branchIf && op->hasAttr("cpu.window_branch"))
                       ? WalkResult::interrupt() : WalkResult::advance();
          }).wasInterrupted())
        return space.emitError("score window annotation on an unrelated branch");
      auto loop1 = dyn_cast_or_null<scf::ForOp>(guardIf->getParentOp());
      if (!loop1 || loop1->getBlock() != &space.getRegion(0).front() ||
          branchIf->getBlock() != &space.getRegion(0).front() ||
          !loop1->isBeforeInBlock(branchIf) ||
          !guardIf.getElseRegion().empty() || branchIf.getElseRegion().empty())
        return space.emitError("invalid windowed fold or branch placement");

      // Identify the folds by the state that is returned to the owner. Other
      // computation in the branch need not have any particular op count.
      auto thenLoop = returnedScoreFold(branchIf.thenYield());
      if (!thenLoop && valueOutput && branchIf.thenYield().getNumOperands())
        thenLoop = branchIf.thenYield().getOperand(0).getDefiningOp<scf::ForOp>();
      auto elseLoop = returnedScoreFold(branchIf.elseYield());
      if (!thenLoop || !elseLoop)
        return branchIf.emitError(
            "window branch must return the replay and recompute fold states");
      Value lo = loop1.getLowerBound(), hi = loop1.getUpperBound();
      for (Operation *read : fullWindowReads) {
        auto loop = dyn_cast<scf::ForOp>(read->getParentOp());
        auto lower = getConstantIntValue(lo), upper = getConstantIntValue(hi);
        if (!loop || loop->getBlock() != branchIf->getBlock() ||
            !branchIf->isBeforeInBlock(loop) || !lower || !upper || *lower < 0 ||
            *upper < *lower || *upper - *lower > slots ||
            !matchPattern(loop.getStep(), m_One()) ||
            !sameBound(sameBound, lo, loop.getLowerBound()) ||
            !sameBound(sameBound, hi, loop.getUpperBound()) ||
            !isSubOf(read->getOperand(1), loop.getInductionVar(), lo))
          return read->emitError("additional score consumer must read the complete resident window");
      }
      if (!matchPattern(loop1.getStep(), m_One()) ||
          !matchPattern(thenLoop.getStep(), m_One()) ||
          !matchPattern(elseLoop.getStep(), m_One()) ||
          !sameBound(sameBound, lo, thenLoop.getLowerBound()) ||
          !sameBound(sameBound, lo, elseLoop.getLowerBound()) ||
          !sameBound(sameBound, hi, thenLoop.getUpperBound()) ||
          !sameBound(sameBound, hi, elseLoop.getUpperBound()))
        return branchIf.emitError(
            "windowed folds must share identical [lo, hi) iteration bounds");

      // Verify guard predicate: (iv1 - lo) < slots
      auto gCmp = guardIf.getCondition().getDefiningOp<arith::CmpIOp>();
      bool validGuardCond =
          gCmp &&
          ((gCmp.getPredicate() == arith::CmpIPredicate::slt &&
            isSubOf(gCmp.getLhs(), loop1.getInductionVar(), lo) &&
            isConstIdx(gCmp.getRhs(), slots)) ||
           (gCmp.getPredicate() == arith::CmpIPredicate::sgt &&
            isConstIdx(gCmp.getLhs(), slots) &&
            isSubOf(gCmp.getRhs(), loop1.getInductionVar(), lo)));
      if (!validGuardCond)
        return guardIf.emitError(
            "window guard condition must compare (iv - lo) < window slots");

      if (!isSubOf(scoreStore->getOperand(2), loop1.getInductionVar(), lo))
        return guardIf.emitError(
            "window guard must contain the buffer_store indexed at (iv - lo)");

      // Verify replay/recompute predicate: (hi - lo) <= slots
      auto bCmp = branchIf.getCondition().getDefiningOp<arith::CmpIOp>();
      bool validBranchCond =
          bCmp &&
          ((bCmp.getPredicate() == arith::CmpIPredicate::sle &&
            isSubOf(bCmp.getLhs(), hi, lo) &&
            isConstIdx(bCmp.getRhs(), slots)) ||
           (bCmp.getPredicate() == arith::CmpIPredicate::sge &&
            isConstIdx(bCmp.getLhs(), slots) &&
            isSubOf(bCmp.getRhs(), hi, lo)) ||
           (bCmp.getPredicate() == arith::CmpIPredicate::slt &&
            isSubOf(bCmp.getLhs(), hi, lo) &&
            isConstIdx(bCmp.getRhs(), slots + 1)));
      if (!validBranchCond)
        return branchIf.emitError(
            "window branch condition must compare (hi - lo) <= window slots");

      if (!thenLoop->isAncestor(scoreLoad) ||
          !isSubOf(scoreLoad->getOperand(1), thenLoop.getInductionVar(), lo))
        return branchIf.emitError(
            "window replay branch must read score window at (iv - lo)");
    }
  } else if (!explicitGroup && (localBuf || scoreStore || scoreLoad)) {
    return space.emitError("unexpected local buffer in unbuffered owner task");
  }
  return success();
}
LogicalResult verifyOwnerTask(func::FuncOp fn, const TargetProfile &p,
                              StringRef storage) {
  auto &task = fn.front().front();
  Builder b(fn.getContext());
  if (task.getOperands() != fn.getArguments() ||
      !llvm::hasSingleElement(task.getRegion(0)) ||
      task.getRegion(0).front().getOperations().size() != 2 ||
      fn.front().getOperations().size() != 3 ||
      task.getNextNode()->getName().getStringRef() != "cpu.join" ||
      task.getNextNode()->getOperand(0) != task.getResult(0) ||
      task.getRegion(0).front().back().getName().getStringRef() != "cpu.end")
    return task.emitError("invalid ordered task captures or completion");
  if (storage == "pending"
          ? task.getAttr("cpu.storage") != b.getStringAttr("private-values")
          : task.hasAttr("cpu.storage") ||
                task.getAttr("cpu.realization") != b.getStringAttr(storage))
    return task.emitError("incorrect ordered task carry storage");
  return verifyOwnerGrain(fn, task.getRegion(0).front().front(), p);
}
} // namespace intentdsl::cpu
namespace CI_UNIT_NAMESPACE {
using namespace intentdsl;
void ownerTasks(Unit &u) {
  DecisionFamily f;
  f.name = "ordered-owners";
  f.applies = [](Operation *o) {
    return o->getName().getStringRef() == "cpu.owner_space" &&
           !o->hasAttr("cpu.grain");
  };
  f.read = [](Operation *o) { return o->getAttr("cpu.owner_choice"); };
  f.write = [](Operation *o, Attribute a) {
    o->setAttr("cpu.owner_choice", a);
    return llvm::Error::success();
  };
  f.verify = [](Operation *o, Attribute a,
                const TargetProfile &p) -> llvm::Error {
    int64_t limit = 256;
    bool productPanels = false;
    auto d = dyn_cast<cpu::OwnerChoiceAttr>(a);
    if (!d)
      return llvm::createStringError("expected a typed CPU owner choice");
    if (d.getMode() != cpu::OwnerMode::Independent) {
      if (auto parts = d.getColumnPartitions()) {
        auto fold = kir::columnFold(*o, *p.services.get<CallFacts>());
        if (!fold ||
            d.getGrain() != Builder(o->getContext()).getI64IntegerAttr(1) ||
            !cpu::fitsColumnFold(*fold, parts.getInt(),
                                 *p.services.get<cpu::RowMachine>()))
          return llvm::createStringError("invalid column reduction partition");
      } else if (auto tile = d.getFoldTile()) {
        productPanels = true;
        auto *facts = p.services.get<CallFacts>();
        auto plan =
            cpu::foldProducts(*o, o->getParentOfType<func::FuncOp>(), *facts);
        auto *shape = facts->shapeOf(o->getOperands().back());
        auto axis =
            o->getAttrOfType<DenseI64ArrayAttr>("axes").asArrayRef().back();
        if (!shape || !plan || tile.size() != 2 ||
            !d.getGrain() ||
            !cpu::fitsProductPanel(*plan, tile[0], tile[1],
                                   (*shape)[axis].getAsInteger().value_or(0),
                                   *p.services.get<cpu::RowMachine>()) ||
            d.getGrain().getInt() % tile[0])
          return llvm::createStringError("invalid contraction fold panel");
        limit = std::max(limit, (*shape)[axis].getAsInteger().value_or(0));
        if (auto error = p.checkImplementation("exits/" + p.name +
                                               (plan->nativeBf16
                                                    ? "::onednn-brgemm-bf16"
                                                    : "::onednn-brgemm-f16")))
          return error;
      } else if (auto inner = d.getInner()) {
        auto reuse = cpu::sharedInterval(o, *p.services.get<CallFacts>(),
                                         *p.services.get<cpu::RowMachine>());
        auto batch = d.getBatch(),
             grain = d.getGrain();
        auto w = batch ? batch.getInt() : 0;
        auto retained = d.getWindow();
        bool brg = bool(d.getEngine());
        auto tile = d.getScoreTile();
        auto panel = brg ? cpu::selectOrderedDot(*o, p, inner.getInt(), w)
                         : std::nullopt;
        auto valueWidth = d.getValueWidth();
        auto valuePanel = valueWidth && panel
                              ? cpu::orderedValuePanel(
                                    *o, *p.services.get<CallFacts>(), *panel)
                              : std::nullopt;
        if (!reuse || reuse->axis != inner.getInt() ||
            (valueWidth &&
             (!valuePanel || !valuePanel->supported(p) || !retained ||
              valuePanel->columns != valueWidth.getInt() ||
              retained.getInt() < panel->tokens)) ||
            (brg &&
             (!retained || !panel ||
              d.getEngine() != panel->engine() || !tile ||
              !cpu::supportsPackedValueTile(*o, *p.services.get<CallFacts>(),
                                            *p.services.get<cpu::RowMachine>(), *panel,
                                            valuePanel, w, tile.getInt()) ||
              !cpu::acceptsScoreTile(*p.services.get<cpu::RowMachine>(),
                                     tile.getInt(), panel->tokens))) ||
            w < 2 || !llvm::isPowerOf2_64(w) ||
            w > (d.getValueWidth()
                     ? std::max(p.services.get<cpu::RowMachine>()
                                    ->orderedMatrixOwners,
                                p.services.get<cpu::RowMachine>()->packedOwners)
                     : std::max(p.services.get<cpu::RowMachine>()->packedOwners,
                                retained ? p.services.get<cpu::RowMachine>()
                                               ->repeatedScoreOwners
                                         : 0u)) ||
            !grain || !reuse->supports(w, grain.getInt()) ||
            (retained &&
             (retained.getInt() <= 0 ||
              retained.getInt() >
                  cpu::scoreSlotLimit(*p.services.get<cpu::RowMachine>()) / w ||
              !cpu::repeatedScore(*o))))
          return llvm::createStringError("invalid shared interval traversal");
      } else {
        auto s = cpu::reusableScores(o, p);
        auto extent = d.getScores();
        if (!s || !extent || extent.getInt() != s->keys)
          return llvm::createStringError("invalid retained score range");
      }
    }
    auto w = d.getGrain();
    if (!w || w.getInt() < 1 || w.getInt() > limit ||
        (!productPanels && !llvm::isPowerOf2_64(w.getInt())))
      return llvm::createStringError("invalid ordered task grain");
    return llvm::Error::success();
  };
  f.verifyCandidate = [](Operation *, const StructuralCandidate &c,
                         const TargetProfile &p) -> llvm::Error {
    auto d = dyn_cast<cpu::OwnerChoiceAttr>(c.value);
    if (!d)
      return llvm::createStringError("expected a typed CPU owner choice");
    if (d.getMode() != cpu::OwnerMode::Independent) {
      auto w = d.getGrain();
      if (auto parts = d.getColumnPartitions()) {
        if (!w || w.getInt() != 1 || c.topology != "split-column-fold" ||
            c.id != "column-parts-" + std::to_string(parts.getInt()) ||
            c.preconditions != std::vector<std::string>{"exclusive-output",
                                                        "reassociable-fold"})
          return llvm::createStringError("invalid split column candidate");
        return llvm::Error::success();
      }
      if (auto tile = d.getFoldTile()) {
        if (!w || tile.size() != 2 || c.topology != "product-panels" ||
            c.id != "product-" + std::to_string(tile[0]) + "x" +
                        std::to_string(tile[1]) +
                        (w.getInt() == 2 * tile[0]
                             ? ""
                             : "-g" + std::to_string(w.getInt())))
          return llvm::createStringError(
              "incorrect contraction fold candidate");
        return llvm::Error::success();
      }
      bool shared = bool(d.getInner());
      auto batch = d.getBatch();
      auto tile = d.getScoreTile();
      auto tw = p.services.get<cpu::RowMachine>()->orderedDotTokens;
      if (!w || shared != bool(batch) ||
          c.id != (shared ? "shared-" : "retained-") +
                      std::to_string(w.getInt()) +
                      (shared ? "x" + std::to_string(batch.getInt()) : "") +
                      (d.getWindow() ? "-scores" : "") +
                      (d.getEngine() ? (d.getEngine().getValue() == "weft-amx-bf16"
                                           ? "-amx" : "-brgemm") : "") +
                      (tile && tw && tile.getInt() != tw
                           ? "-" + std::to_string(tile.getInt())
                           : "") +
                      (d.getValueWidth() ? "-pv" : "") ||
          c.topology !=
              (shared ? "shared-interval-owners" : "retained-scores") ||
          c.preconditions != std::vector<std::string>{"exclusive-output"})
        return llvm::createStringError("invalid retained row candidate");
      return llvm::Error::success();
    }
    if (c.id !=
            "grain-" + std::to_string(d.getGrain().getInt()) ||
        c.topology != "independent-owners" ||
        c.preconditions != std::vector<std::string>{"exclusive-output"})
      return llvm::createStringError("incorrect owner task candidate");
    return llvm::Error::success();
  };
  u.families.push_back(
      {{std::move(f), "cpu@formed", "cpu@formed"}, COMPILERINFRA_SOURCE});
  Strategy s;
  s.name = "owner-grains";
  s.family = u.qualify("ordered-owners");
  s.enumerate = [](Operation *o, const TargetProfile &p, AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    std::vector<StructuralCandidate> cs;
    Builder b(o->getContext());
    for (auto w : {1, 8, 32, 128, 256})
      cs.push_back({"grain-" + std::to_string(w),
                    "independent-owners",
                    cpu::OwnerChoiceAttr::get(
                        b.getContext(), cpu::OwnerMode::Independent,
                        b.getI64IntegerAttr(w), {}, {}, {}, {}, {}, {}, {}, {}, {}),
                    {"exclusive-output"}});
    auto *facts = p.services.get<CallFacts>();
    if (auto fold = kir::columnFold(*o, *facts)) {
      const auto &machine = *p.services.get<cpu::RowMachine>();
      Builder b(o->getContext());
      for (int64_t parts = 2; cpu::fitsColumnFold(*fold, parts, machine);
           parts = std::min(parts * 2, machine.workers)) {
        auto d = cpu::OwnerChoiceAttr::get(
            b.getContext(), cpu::OwnerMode::Column, b.getI64IntegerAttr(1),
            b.getI64IntegerAttr(parts), {}, {}, {}, {}, {}, {}, {}, {});
        cs.push_back({"column-parts-" + std::to_string(parts),
                      "split-column-fold",
                      d,
                      {"exclusive-output", "reassociable-fold"}});
        if (parts == machine.workers)
          break;
      }
    }
    if (auto fold =
            cpu::foldProducts(*o, o->getParentOfType<func::FuncOp>(), *facts)) {
      auto engine =
          "exits/" + p.name +
          (fold->nativeBf16 ? "::onednn-brgemm-bf16" : "::onednn-brgemm-f16");
      if (auto err = p.checkImplementation(engine))
        llvm::consumeError(std::move(err));
      else {
        auto axis =
            o->getAttrOfType<DenseI64ArrayAttr>("axes").asArrayRef().back();
        auto extent = (*facts->shapeOf(o->getOperands().back()))[axis]
                          .getAsInteger()
                          .value_or(0);
        auto &machine = *p.services.get<cpu::RowMachine>();
        int64_t owners = kir::ownerCount(o, *facts);
        bool wholePlane =
            machine.staticCyclicFoldTasks && extent > 0 &&
            owners / extent >= machine.workers &&
            (!fold->rectangular || (owners / extent) % machine.workers == 0);
        Builder b(o->getContext());
        // Explore a bounded set of cache tile sizes. For non-aligned planes
        // choose complete panels instead of dropping the contraction candidate.
        auto panelSizes = [](int64_t extent, int64_t min, int64_t step) {
          SmallVector<int64_t, 4> sizes;
          for (int64_t cap = 2 * min; cap <= 16 * min; cap *= 2) {
            for (int64_t tile = cap; tile >= min; tile -= step) {
              if (extent % tile)
                continue;
              if (sizes.empty() || sizes.back() != tile)
                sizes.push_back(tile);
              break;
            }
          }
          return sizes;
        };
        auto rowSizes = panelSizes(extent, 8, 1);
        auto keySizes = panelSizes(fold->steps, 16, 16);
        for (int64_t rows : rowSizes)
          for (int64_t keys : keySizes) {
            if (!cpu::fitsProductPanel(*fold, rows, keys, extent, machine))
              continue;
            auto addGrain = [&](int64_t grain) {
              auto d = cpu::OwnerChoiceAttr::get(
                  b.getContext(), cpu::OwnerMode::Product, b.getI64IntegerAttr(grain),
                  {}, b.getDenseI64ArrayAttr({rows, keys}), {}, {}, {}, {}, {}, {}, {});
              std::string id =
                  "product-" + std::to_string(rows) + "x" + std::to_string(keys);
              if (grain != 2 * rows)
                id += "-g" + std::to_string(grain);
              cs.push_back({id, "product-panels", d,
                            {"exclusive-output", "reassociable-fold"}, {engine}});
            };
            addGrain(2 * rows);
            if (wholePlane && extent > 2 * rows)
              addGrain(extent);
          }
      }
    }
    if (auto panel = cpu::reusableScores(o, p)) {
      Builder b(o->getContext());
      for (int w : {8, 32, 128}) {
        auto d = cpu::OwnerChoiceAttr::get(
            b.getContext(), cpu::OwnerMode::Retained, b.getI64IntegerAttr(w),
            {}, {}, b.getI64IntegerAttr(panel->keys), {}, {}, {}, {}, {}, {});
        cs.push_back({"retained-" + std::to_string(w),
                      "retained-scores",
                      d,
                      {"exclusive-output"}});
      }
    }
    return cs;
  };
  u.strategies.push_back({std::move(s), COMPILERINFRA_SOURCE});
  Realizer r;
  r.name = "group-owners";
  r.family = u.qualify("ordered-owners");
  r.apply = [](Operation *o, Attribute a, const TargetProfile &p,
               RewriterBase &b) -> llvm::Error {
    auto f = p.services.get<CallFacts>();
    auto count = kir::ownerCount(o, *f);
    if (count < 0)
      return llvm::createStringError("unrepresentable ordered task range");
    auto fn = o->getParentOfType<func::FuncOp>();
    for (auto arg : fn.getArguments())
      if (isa<MemRefType>(arg.getType())) {
        if (arg.getArgNumber() >= f->arguments.size())
          return llvm::createStringError("missing bound argument facts");
        const auto *obj = f->arguments[arg.getArgNumber()].getAsObject();
        if (!obj)
          return llvm::createStringError("expected view object for memref argument");
        for (auto key : {"shape", "strides"}) {
          const auto *arr = obj->getArray(key);
          if (!arr)
            return llvm::createStringError("missing shape or strides on memref argument");
          SmallVector<int64_t> values;
          for (auto &v : *arr)
            values.push_back(*v.getAsInteger());
          fn.setArgAttr(arg.getArgNumber(), std::string("cpu.") + key,
                        b.getDenseI64ArrayAttr(values));
        }
      }
    // The paired realization can be cheaper even when neither independent
    // member would select a product panel. Price it with the same machine facts.
    if (fn->hasAttr("kir.sibling_fold")) {
      SmallVector<double> rates;
      for (auto name : {"vector", "read_16_mid_bw", "sync"}) {
        auto *fact = p.services.facts.find(name);
        if (!fact || !fact->value.getAsNumber())
          break;
        rates.push_back(*fact->value.getAsNumber());
      }
      if (rates.size() == 3 && llvm::all_of(rates, [](double r) { return r > 0; }))
        fn->setAttr("cpu.fold_rates", b.getDenseF64ArrayAttr(rates));
    }
    o->removeAttr("cpu.owner_choice");
    int64_t ownerBatch = 1;
    std::optional<cpu::OwnerReuse> shared;
    bool useBrgemm = false, usePV = false;
    auto d = cast<cpu::OwnerChoiceAttr>(a);
    if (d.getMode() != cpu::OwnerMode::Independent) {
      if (auto parts = d.getColumnPartitions()) {
        o->setAttr("cpu.column_partitions", parts);
        o->setAttr("cpu.column_rows",
                   b.getI64IntegerAttr(kir::columnFold(*o, *f)->rows));
      } else if (auto tile = d.getFoldTile()) {
        o->setAttr("cpu.fold_tile", tile);
      } else if (auto axis = d.getInner()) {
        o->setAttr("cpu.innermost_owner", axis);
        useBrgemm = bool(d.getEngine());
        usePV = bool(d.getValueWidth());
        if (useBrgemm)
          o->setAttr("cpu.score_tile", d.getScoreTile());
        ownerBatch = d.getBatch().getInt();
        if (auto win = d.getWindow()) {
          o->setAttr("cpu.batch_score_window", win);
          auto rep = *cpu::repeatedScore(*o);
          rep.record->setAttr("cpu.record_score", b.getUnitAttr());
          rep.replay->setAttr("cpu.replay_score", b.getUnitAttr());
        }
        shared = cpu::sharedInterval(o, *f, *p.services.get<cpu::RowMachine>());
        if (!shared)
          return llvm::createStringError("missing shared owner interval");
        if (shared->extent % ownerBatch) {
          int64_t pitch = llvm::alignTo(shared->extent, ownerBatch);
          if (llvm::MulOverflow(count / shared->extent, pitch, count))
            return llvm::createStringError("shifted owner count overflow");
          o->setAttr("cpu.owner_pitch", b.getI64IntegerAttr(pitch));
        }
      } else {
        auto s = cpu::reusableScores(o, p);
        o->setAttr("cpu.score_cache", d.getScores());
        s->record->setAttr("cpu.record_score", b.getUnitAttr());
        s->replay->setAttr("cpu.replay_score", b.getUnitAttr());
      }
    }

    o->setAttr("cpu.owner_batch", b.getI64IntegerAttr(ownerBatch));
    o->setAttr("cpu.grain", d.getGrain());
    o->setAttr("cpu.owners", b.getI64IntegerAttr(count));
    if (shared && failed(cpu::markCommonOwnerOperations(*o, &*shared)))
      return llvm::createStringError("could not analyze packed owner uniformity");
    if (useBrgemm) {
      auto panel = cpu::selectOrderedDot(
          *o, p, o->getAttrOfType<IntegerAttr>("cpu.innermost_owner").getInt(),
          ownerBatch);
      if (!panel)
        return llvm::createStringError("unsupported ordered contraction panel");
      if (usePV) {
        auto v = cpu::orderedValuePanel(*o, *f, *panel);
        if (!v)
          return llvm::createStringError("invalid weighted value contraction");
        if (fn->hasAttr("cpu.weight_exp_enabled"))
          if (auto err = cpu::bindReducedWeightExp(*o, *v, p))
            return err;
        v->add->setAttr(
            "cpu.pv_engine",
            b.getStringAttr(panel->implementation(p)));
        o->setAttr("cpu.value_width", b.getI64IntegerAttr(v->columns));
        if (cpu::allowsWorkerOutputFtz(*o, p))
          o->setAttr("cpu.worker_output_ftz", b.getUnitAttr());
      }
      panel->dot->setAttr(
          "cpu.panel_engine",
          b.getStringAttr(panel->implementation(p)));
    }
    if (auto geometry = cpu::orderedGeometry(*o, p))
      o->setAttr("cpu.vector_panel", geometry);
    return llvm::Error::success();
  };
  u.realizers.push_back({std::move(r), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
