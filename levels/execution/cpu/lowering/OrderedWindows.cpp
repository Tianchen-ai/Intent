#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/structured/shared/ir/GuardedRange.h"
#include "intentdsl/levels/structured/shared/ir/OnlinePair.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include <numeric>

#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::cpu {
using namespace mlir;

// Outside the envelope every owner's weight is zero. Accumulate the
// original zero products in a separate, owner-invariant traversal so Inf
// and NaN in those operands still poison the corresponding output lane.
bool narrowMaskedLoop(OrderedOwnerSpace space, const OwnerReuse &reuse,
                      scf::ForOp loop, Value lower, Value upper,
                      ArrayRef<shared::ScalarMaskedProduct> products) {
  struct Residual {
    unsigned carry;
    Value operand;
    OrderedSliceRead read;
    arith::ExtFOp extend;
    arith::FastMathFlags flags;
  };
  SmallVector<Residual> residuals;
  for (auto product : products) {
    auto update = loop.getBody()->getTerminator()->getOperand(product.carry)
                      .getDefiningOp<arith::AddFOp>();
    auto mul = update.getRhs().getDefiningOp<arith::MulFOp>();
    Value operand = mul->getOperand(1 - product.weightOperand);
    auto extend = operand.getDefiningOp<arith::ExtFOp>();
    auto read = (extend ? extend.getIn() : operand).getDefiningOp<OrderedSliceRead>();
    if (!read || read->getBlock() != loop.getBody() ||
        !invariantOwnerValue(operand, *space, reuse) ||
        llvm::any_of(read.getIndices(), [&](Value index) {
          return index != loop.getInductionVar() &&
                 !loop.isDefinedOutsideOfLoop(index);
        }))
      return false;
    residuals.push_back({product.carry, operand, read, extend, mul.getFastmath()});
  }
  Value first = loop.getLowerBound(), end = loop.getUpperBound();
  loop.setLowerBound(lower);
  loop.setUpperBound(upper);
  IRRewriter b(space.getContext());
  b.setInsertionPoint(loop);
  Location loc = loop.getLoc();
  auto emit = [&](Value first, Value end, Value initial, const Residual &term) {
    auto tail = b.create<scf::ForOp>(
        loc, first, end, loop.getStep(), ValueRange{initial},
        [&](OpBuilder &body, Location at, Value iv, ValueRange carry) {
          IRMapping map;
          map.map(loop.getInductionVar(), iv);
          body.clone(*term.read, map);
          if (term.extend)
            body.clone(*term.extend, map);
          Value seed = loop.getInitArgs()[term.carry];
          Value product = body.create<arith::MulFOp>(
              at, seed, map.lookup(term.operand), term.flags);
          Value sum = body.create<arith::AddFOp>(at, carry.front(), product);
          body.create<scf::YieldOp>(at, sum);
        });
    return tail.getResult(0);
  };
  for (const Residual &term : residuals) {
    Value seed = loop.getInitArgs()[term.carry];
    Value prefix = emit(first, lower, seed, term);
    Value outside = emit(upper, end, prefix, term);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointAfter(loop);
    Value inside = loop.getResult(term.carry);
    auto sum = b.create<arith::AddFOp>(loc, inside, outside);
    sum->setAttr("cpu.masked_product_tail", b.getUnitAttr());
    b.replaceAllUsesExcept(inside, sum, sum);
  }
  return true;
}

// The score and value replay visit the same two-sided window. The envelope
// includes every owner in the packet. Preserve the full fold if an omitted
// zero-weight term would multiply a nonfinite value.
void materializeGuardedReplayRange(Operation &space, const OrderedDotPanel &score,
                                   const OrderedValuePanel &value,
                                   const CallFacts &facts, const RowMachine &machine,
                                   int64_t batch) {
  auto window = space.getAttrOfType<IntegerAttr>("cpu.batch_score_window");
  bool native = score.dot->hasAttr("cpu.panel_engine");
  if (score.element.isBF16() || score.dot->hasAttr("cpu.group_score_load") ||
      (native ? !value.add->hasAttr("cpu.pv_engine")
              : !window || window.getInt() < score.tokens) ||
      value.separate || space.hasAttr("cpu.owner_pitch") ||
      !llvm::isPowerOf2_64(value.columns))
    return;
  auto peak = dyn_cast<scf::ForOp>(score.dot->getParentOp());
  auto replay = dyn_cast<scf::ForOp>(value.add->getParentOp());
  if (!peak || !replay || peak.getNumResults() != 1 ||
      !matchPattern(peak.getLowerBound(), m_Zero()) ||
      getConstantIntValue(peak.getUpperBound()) != score.tokens)
    return;
  auto branch = dyn_cast<scf::IfOp>(replay->getParentOp());
  if (!branch || !branch->hasAttr("cpu.window_branch") ||
      branch.getElseRegion().empty())
    return;
  auto outside = returnedScoreFold(branch.elseYield());
  auto test = branch.getCondition().getDefiningOp<arith::CmpIOp>();
  auto span = test ? test.getLhs().getDefiningOp<arith::SubIOp>() : arith::SubIOp{};
  if (!outside || !span || span.getLhs() != peak.getUpperBound() ||
      span.getRhs() != peak.getLowerBound())
    return;
  auto peakUpdate = peak.getBody()->getTerminator()->getOperand(0)
                        .getDefiningOp<arith::MaxNumFOp>();
  if (!peakUpdate || peakUpdate.getLhs() != peak.getRegionIterArgs().front())
    return;
  auto maskedPeak = peakUpdate.getRhs().getDefiningOp<arith::SelectOp>();
  auto maskedWeight = value.weight.getDefiningOp<arith::SelectOp>();
  auto fallback = outside.getBody()->getTerminator()->getOperands().back()
                      .getDefiningOp<arith::AddFOp>();
  if (!maskedPeak || !maskedWeight || !fallback ||
      !matchPattern(maskedWeight.getFalseValue(), m_PosZeroFloat()))
    return;
  FloatAttr absent;
  if (!matchPattern(maskedPeak.getFalseValue(), m_Constant(&absent)) ||
      !absent.getValue().isNegInfinity())
    return;
  auto range = shared::guardedPredicateRange(maskedPeak.getCondition(), peak);
  if (!range.lower.value || !range.upper.value ||
      !(range == shared::guardedPredicateRange(maskedWeight.getCondition(), replay)))
    return;
  auto fallbackMul = fallback.getRhs().getDefiningOp<arith::MulFOp>();
  if (!fallbackMul || fallback.getLhs() != outside.getRegionIterArgs().back())
    return;
  auto sameValueSlice = [&](Value read) {
    if (auto ext = read.getDefiningOp<arith::ExtFOp>())
      read = ext.getIn();
    auto *op = read.getDefiningOp();
    return op && op->getName() == value.read->getName() &&
           op->getAttr("axis") == value.read->getAttr("axis") &&
           op->getOperands().drop_back() == value.read->getOperands().drop_back() &&
           op->getOperands().back() == outside.getInductionVar();
  };
  bool sameRange = llvm::any_of(llvm::seq<unsigned>(0, 2), [&](unsigned i) {
    if (!sameValueSlice(fallbackMul->getOperand(1 - i)))
      return false;
    Value term = fallbackMul->getOperand(i);
    auto *splat = term.getDefiningOp();
    if (!isa_and_nonnull<OrderedLaneSplat>(splat))
      return false;
    Value weight = splat->getOperand(0);
    if (auto ext = weight.getDefiningOp<arith::ExtFOp>())
      if (auto round = ext.getIn().getDefiningOp<arith::TruncFOp>())
        weight = round.getIn();
    auto select = weight.getDefiningOp<arith::SelectOp>();
    return select && matchPattern(select.getFalseValue(), m_PosZeroFloat()) &&
           shared::guardedPredicateRange(select.getCondition(), outside) == range;
  });
  if (!sameRange)
    return;

  auto reuse = sharedInterval(&space, facts, machine);
  auto axis = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  if (!reuse || !axis || reuse->axis != axis.getInt() || reuse->extent % batch)
    return;
  auto &body = space.getRegion(0).front();
  Value owner = body.getArgument(reuse->axis);
  auto left = range.lower.value.getDefiningOp<arith::SubIOp>();
  if (!left || left.getLhs() != owner || range.upper.value != owner ||
      !invariantOwnerValue(left.getRhs(), space, *reuse))
    return;
  auto cast = left.getRhs().getDefiningOp<arith::IndexCastOp>();
  auto widthType = cast ? dyn_cast<IntegerType>(cast.getIn().getType()) : IntegerType{};
  auto widthConstant = getConstantIntValue(left.getRhs());
  if ((!widthType || widthType.getWidth() > 32) &&
      (!widthConstant || !llvm::isInt<32>(*widthConstant)))
    return;

  SmallVector<arith::SubIOp> offsets;
  BufferStore store;
  BufferLoad load;
  auto recordIndex = [&](Operation *op, scf::ForOp loop, unsigned index) {
    auto offset = op->getOperand(index).getDefiningOp<arith::SubIOp>();
    if (offset && offset.getLhs() == loop.getInductionVar() &&
        offset.getRhs() == loop.getLowerBound())
      offsets.push_back(offset);
  };
  peak.walk([&](BufferStore access) {
    store = access;
    recordIndex(access, peak, 2);
  });
  replay.walk([&](BufferLoad access) {
    load = access;
    recordIndex(access, replay, 1);
  });
  if (offsets.size() != 2 || !store || !load || store.getBuffer() != load.getBuffer() ||
      !llvm::hasNItems(store.getBuffer().getUses(), 2) ||
      (native && !planWideOwnerTile(space.getParentOfType<func::FuncOp>(), space, batch)))
    return;

  OpBuilder b(peak);
  Location loc = peak.getLoc();
  Value v = value.read->getOperand(0);
  auto elem = mlir::cast<FloatType>(score.element);
  int64_t limitBits = shared::normalizedMagnitudeBits(
      elem, score.tokens, shared::narrowestPublication(space, elem));
  Value finite = b.create<AllFiniteOp>(loc, b.getI1Type(), v,
                                       b.getI64IntegerAttr(limitBits));
  finite.getDefiningOp()->setAttr("cpu.owner_common", b.getUnitAttr());
  auto group = b.create<scf::ExecuteRegionOp>(
      loc, TypeRange{b.getIndexType(), b.getIndexType()});
  group->setAttr("cpu.group_once", b.getUnitAttr());
  if (!native)
    group->setAttr("cpu.owner_common", b.getUnitAttr());
  auto &control = group.getRegion().emplaceBlock();
  b.setInsertionPointToStart(&control);
  auto index = [&](int64_t n) -> Value { return b.create<arith::ConstantIndexOp>(loc, n); };
  Value zero = index(0), one = index(1), end = index(score.tokens);
  Value last = b.create<arith::AddIOp>(loc, owner, index(batch - 1));
  range.lower.value = b.create<arith::SubIOp>(loc, owner, left.getRhs());
  range.upper.value = last;
  auto [lo, hi] = shared::clampOwnerRange(b, loc, zero, end, range);
  lo = b.create<arith::MinSIOp>(loc, lo, end);
  hi = b.create<arith::MaxSIOp>(loc, lo, hi);
  auto geometry = space.getAttrOfType<DictionaryAttr>("cpu.vector_panel");
  auto tile = geometry ? geometry.getAs<IntegerAttr>("token_tile") : IntegerAttr{};
  if (!native && machine.panelRowSweeps && tile && tile.getInt() > 1 &&
      score.tokens % tile.getInt() == 0) {
    // The score and weight predicates still mask any added lanes. Scan
    // outside the aligned interval for nonfinite values in omitted terms.
    int64_t width = tile.getInt();
    Value step = index(width);
    Value start = b.create<arith::DivUIOp>(loc, lo, step);
    Value padded = b.create<arith::AddIOp>(loc, hi, index(width - 1));
    Value stop = b.create<arith::DivUIOp>(loc, padded, step);
    lo = b.create<arith::MulIOp>(loc, start, step);
    hi = b.create<arith::MulIOp>(loc, stop, step);
  }

  auto check = b.create<scf::IfOp>(loc, TypeRange{b.getI1Type()}, finite, true);
  b.setInsertionPointToStart(check.thenBlock());
  Value no = b.create<arith::ConstantIntOp>(loc, 0, 1);
  b.create<scf::YieldOp>(loc, no);
  b.setInsertionPointToStart(check.elseBlock());
  int64_t width = std::gcd(value.columns, int64_t(machine.ownerVectorLanes));
  auto vec = VectorType::get({width}, score.element);
  auto flags = vec.clone(b.getI1Type());
  Value empty = b.create<arith::ConstantOp>(loc, flags, b.getZeroAttr(flags));
  Value padding = b.create<arith::ConstantOp>(loc, score.element, b.getZeroAttr(score.element));
  auto plane = value.read->getOperands().drop_front().drop_back();
  auto scan = [&](Value first, Value last, Value initial) -> Value {
    auto rows = b.create<scf::ForOp>(loc, first, last, one, ValueRange{initial},
        [&](OpBuilder &nested, Location at, Value token, ValueRange carry) {
          auto columns = nested.create<scf::ForOp>(
              at, zero, nested.create<arith::ConstantIndexOp>(at, value.columns),
              nested.create<arith::ConstantIndexOp>(at, width), carry,
              [&](OpBuilder &inner, Location at, Value column, ValueRange old) {
                SmallVector<Value> coords(plane.begin(), plane.end());
                coords.append({token, column});
                Value raw = inner.create<vector::TransferReadOp>(
                    at, vec, v, coords, padding, ArrayRef<bool>{true});
                Value magnitude = inner.create<math::AbsFOp>(at, raw);
                APFloat limit(elem.getFloatSemantics(),
                              APInt(elem.getWidth(), limitBits));
                if (limitBits < 0)
                  limit = APFloat::getInf(elem.getFloatSemantics(), true);
                Value bound = inner.create<arith::ConstantOp>(
                    at, DenseElementsAttr::get(
                            vec, inner.getFloatAttr(elem, limit)));
                Value ok = inner.create<arith::CmpFOp>(
                    at, arith::CmpFPredicate::OLE, magnitude, bound);
                Value ones = inner.create<arith::ConstantOp>(
                    at, DenseElementsAttr::get(flags, inner.getBoolAttr(true)));
                Value bad = inner.create<arith::XOrIOp>(at, ok, ones);
                inner.create<scf::YieldOp>(at,
                    inner.create<arith::OrIOp>(at, bad, old.front()).getResult());
              });
          nested.create<scf::YieldOp>(at, columns.getResults());
        });
    return rows.getResult(0);
  };
  Value excluded = scan(hi, end, scan(zero, lo, empty));
  Value any;
  if (native) {
    any = b.create<vector::ReductionOp>(loc, vector::CombiningKind::OR, excluded);
  } else {
    auto bytes = flags.clone(b.getI8Type());
    Value bits = b.create<arith::ExtUIOp>(loc, bytes, excluded);
    Value maximum = b.create<vector::ReductionOp>(
        loc, vector::CombiningKind::MAXUI, bits);
    Value zeroByte = b.create<arith::ConstantIntOp>(loc, 0, 8);
    any = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, maximum, zeroByte);
  }
  b.create<scf::YieldOp>(loc, any);
  b.setInsertionPointAfter(check);
  Value first = b.create<arith::SelectOp>(loc, check.getResult(0), zero, lo);
  Value limit = b.create<arith::SelectOp>(loc, check.getResult(0), end, hi);
  b.create<scf::YieldOp>(loc, ValueRange{first, limit});

  first = group.getResult(0);
  limit = group.getResult(1);
  if (!native) {
    // Expose the bounds needed to prove that the complete replay fits.
    b.setInsertionPointAfter(group);
    first = b.create<arith::MaxSIOp>(loc, first, index(0));
    limit = b.create<arith::MinSIOp>(loc, limit, index(score.tokens));
    for (Value bound : {first, limit})
      bound.getDefiningOp()->setAttr("cpu.owner_common", b.getUnitAttr());
  }
  for (auto loop : {peak, replay, outside}) {
    loop.setLowerBound(first);
    loop.setUpperBound(limit);
  }
  for (auto offset : offsets)
    offset->setOperand(1, first);
  span->setOperands(ValueRange{limit, first});
}

namespace {
// Without a retained score tile, narrow the authored loops directly and keep
// the omitted zero products as a separate reduction. Task invariant value
// lowering shares that reduction across the logical owner plane.
void narrowUnbufferedReplay(OrderedOwnerSpace space, const CallFacts &facts,
                            const RowMachine &machine) {
  auto axis = space->getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  auto batch = space->getAttrOfType<IntegerAttr>("cpu.owner_batch");
  if (!axis || !batch || batch.getInt() < 2 ||
      space->hasAttr("cpu.owner_pitch") || space->hasAttr("cpu.score_cache") ||
      space->hasAttr("cpu.batch_score_window") || space->hasAttr("cpu.fold_tile"))
    return;
  auto reuse = sharedInterval(space, facts, machine);
  if (!reuse || reuse->axis != axis.getInt() || reuse->extent % batch.getInt())
    return;
  auto scores = orderedDotPanel(*space, facts, reuse->axis, batch.getInt(), false);
  auto values = scores ? orderedValuePanel(*space, facts, *scores, false) : std::nullopt;
  if (!values || values->separate)
    return;
  auto peak = dyn_cast<scf::ForOp>(scores->dot->getParentOp());
  auto replay = dyn_cast<scf::ForOp>(values->add->getParentOp());
  auto &body = space->getRegion(0).front();
  if (!peak || !replay || peak->getBlock() != &body || replay->getBlock() != &body ||
      peak.getNumResults() != 1 || peak.getLowerBound() != replay.getLowerBound() ||
      peak.getUpperBound() != replay.getUpperBound() ||
      getConstantIntValue(peak.getStep()) != 1 ||
      !matchPattern(peak.getLowerBound(), m_Zero()) ||
      getConstantIntValue(peak.getUpperBound()) != scores->tokens)
    return;
  auto update = peak.getBody()->getTerminator()->getOperand(0)
                    .getDefiningOp<arith::MaxNumFOp>();
  auto guardedPeak = update ? update.getRhs().getDefiningOp<arith::SelectOp>()
                            : arith::SelectOp{};
  auto guardedWeight = values->weight.getDefiningOp<arith::SelectOp>();
  FloatAttr absent;
  if (!guardedPeak || update.getLhs() != peak.getRegionIterArgs().front() ||
      !matchPattern(guardedPeak.getFalseValue(), m_Constant(&absent)) ||
      !absent.getValue().isNegInfinity() || !guardedWeight ||
      !matchPattern(guardedWeight.getFalseValue(), m_PosZeroFloat()))
    return;
  auto range = shared::guardedPredicateRange(guardedPeak.getCondition(), peak);
  Value owner = body.getArgument(reuse->axis);
  auto left = range.lower.value ? range.lower.value.getDefiningOp<arith::SubIOp>()
                                : arith::SubIOp{};
  if (!left || left.getLhs() != owner || range.upper.value != owner ||
      !(range == shared::guardedPredicateRange(guardedWeight.getCondition(), replay)) ||
      !invariantOwnerValue(left.getRhs(), *space, *reuse))
    return;
  auto cast = left.getRhs().getDefiningOp<arith::IndexCastOp>();
  auto widthType = cast ? dyn_cast<IntegerType>(cast.getIn().getType()) : IntegerType{};
  auto widthConstant = getConstantIntValue(left.getRhs());
  if ((!widthType || widthType.getWidth() > 32) &&
      (!widthConstant || !llvm::isInt<32>(*widthConstant)))
    return;
  auto valueUpdate = mlir::cast<arith::AddFOp>(values->add);
  auto product = valueUpdate.getRhs().getDefiningOp<arith::MulFOp>();
  if (!product || valueUpdate.getLhs() != replay.getRegionIterArgs().back())
    return;
  unsigned weightOperand = product.getLhs() == values->weightSplat->getResult(0) ? 0 : 1;

  OpBuilder b(peak);
  auto *firstOp = peak->getPrevNode();
  Location loc = peak.getLoc();
  auto index = [&](int64_t n) -> Value { return b.create<arith::ConstantIndexOp>(loc, n); };
  Value width = index(batch.getInt());
  auto group = b.create<arith::FloorDivSIOp>(loc, owner, width);
  group->setAttr("cpu.owner_group_quotient", b.getUnitAttr());
  Value base = b.create<arith::MulIOp>(loc, group, width);
  range.lower.value = b.create<arith::SubIOp>(loc, base, left.getRhs());
  range.upper.value = b.create<arith::AddIOp>(loc, base, index(batch.getInt() - 1));
  Value end = peak.getUpperBound();
  auto [lo, hi] = shared::clampOwnerRange(b, loc, peak.getLowerBound(), end, range);
  lo = b.create<arith::MinSIOp>(loc, lo, end);
  hi = b.create<arith::MaxSIOp>(loc, lo, hi);
  for (auto *op = firstOp->getNextNode(); op != peak.getOperation(); op = op->getNextNode())
    op->setAttr("cpu.owner_common", b.getUnitAttr());
  shared::ScalarMaskedProduct omitted{unsigned(replay.getNumResults() - 1), weightOperand};
  if (narrowMaskedLoop(space, *reuse, replay, lo, hi, {omitted})) {
    peak.setLowerBound(lo);
    peak.setUpperBound(hi);
  }
}

struct NarrowGuardedReplay
    : PassWrapper<NarrowGuardedReplay, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NarrowGuardedReplay)
  explicit NarrowGuardedReplay(const CallFacts &facts, const RowMachine &machine)
      : facts(facts), machine(machine) {}

  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (!ownerTask(fn))
        continue;
      auto space = dyn_cast<OrderedOwnerSpace>(&fn.front().front().getRegion(0).front().front());
      if (space)
        narrowUnbufferedReplay(space, facts, machine);
    }
  }
  const CallFacts &facts;
  const RowMachine &machine;
};
} // namespace

void addGuardedReplayRanges(OpPassManager &pm, const compilerinfra::TargetProfile &profile) {
  auto *machine = profile.services.get<RowMachine>();
  auto *facts = profile.services.get<CallFacts>();
  if (machine && facts && machine->panelRowSweeps)
    pm.addPass(std::make_unique<NarrowGuardedReplay>(*facts, *machine));
}

} // namespace intentdsl::cpu
