#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/FoldAnalysis.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "ValueBounds.h"
#include "intentdsl/levels/execution/block/ir/RegisterTiles.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/structured/shared/ir/OnlinePair.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#include <cmath>

namespace intentdsl::block {
using namespace mlir;
using shared::OnlineLanes;
using shared::PresenceProjection;
namespace {
OnlineLanes::Kind laneKind(Operation *op) {
  if (isa<iblock::TileBroadcast>(op))
    return OnlineLanes::Broadcast;
  if (auto reduce = dyn_cast<iblock::TileReduce>(op);
      reduce && reduce.getAlgebra() == "sum")
    return OnlineLanes::Sum;
  if (auto dot = dyn_cast<iblock::TileDot>(op); dot && !dot.getAcc())
    return OnlineLanes::Dot;
  return OnlineLanes::Other;
}

// These shapes only expose the existing center along independent lanes.
bool isCenterView(Operation *op) {
  if (isa<iblock::TileBroadcast>(op))
    return true;
  if (auto r = dyn_cast<iblock::TileReduce>(op)) {
    auto ty = cast<RankedTensorType>(r.getFragment().getType());
    return ty.getDimSize(r.getAxis()) == 1;
  }
  return false;
}

Value broadcast(OpBuilder &b, Location loc, Value v, Type to, int axis = 0, Value = {}) {
  return v.getType() == to ? v
                           : fragment::broadcast(
                                 b, loc, to, v,
                                 isa<RankedTensorType>(v.getType()) ? axis : -1);
}

Value reduceAny(OpBuilder &b, Location loc, Value v, unsigned axis) {
  auto ty = cast<RankedTensorType>(v.getType());
  SmallVector<int64_t> shape(ty.getShape());
  shape.erase(shape.begin() + axis);
  Type type = shape.empty() ? Type(b.getI1Type())
                            : RankedTensorType::get(shape, b.getI1Type());
  return fragment::reduce(b, loc, type, v, "max", axis);
}

PresenceProjection projectPresence(Value term, Value input) {
  if (auto reduce = term.getDefiningOp<iblock::TileReduce>())
    return {reduce.getFragment(), int64_t(reduce.getAxis())};
  if (auto dot = term.getDefiningOp<iblock::TileDot>()) {
    bool lhs = input == dot.getA();
    return {input, lhs || dot.getTransposeRhs() ? 1 : 0, lhs ? 0u : 1u};
  }
  if (auto expand = term.getDefiningOp<iblock::TileBroadcast>())
    return {term, -1, unsigned(expand.getAxis())};
  return {term};
}

// Track the signed range and the direction of change along the loop and lane
// dimensions. A wrapped intermediate would invalidate the comparison proof.
struct IndexRange {
  __int128 low, high;
  int loopDirection = 0, laneDirection = 0;
};

class PrefixIndex {
public:
  explicit PrefixIndex(scf::ForOp loop) : loop(loop) {}
  std::optional<IndexRange> analyze(Value);
  Value first(OpBuilder &, Location, Value);

private:
  std::optional<IndexRange> infer(Value, IntegerType);
  scf::ForOp loop;
  DenseMap<Value, IndexRange> ranges;
  DenseMap<Value, Value> firstValues;
};

std::optional<IndexRange> PrefixIndex::analyze(Value value) {
  if (auto it = ranges.find(value); it != ranges.end())
    return it->second;
  auto type = dyn_cast<IntegerType>(getElementTypeOrSelf(value.getType()));
  if (!type || type.getWidth() > 64)
    return std::nullopt;
  auto range = infer(value, type);
  auto limit = __int128{1} << (type.getWidth() - 1);
  if (!range || range->low < -limit || range->high >= limit)
    return std::nullopt;
  ranges.try_emplace(value, *range);
  return range;
}

static IntegerAttr indexLiteral(Value value) {
  auto constant = value.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return {};
  if (auto splat = dyn_cast<SplatElementsAttr>(constant.getValue()))
    return dyn_cast<IntegerAttr>(splat.getSplatValue<Attribute>());
  return dyn_cast<IntegerAttr>(constant.getValue());
}

std::optional<IndexRange> PrefixIndex::infer(Value value, IntegerType type) {
  if (auto constant = indexLiteral(value))
    return IndexRange{constant.getInt(), constant.getInt()};
  auto limit = __int128{1} << (type.getWidth() - 1);
  if (value == loop.getInductionVar())
    return IndexRange{-limit, limit - 1, 1, 0};
  if (auto axis = value.getDefiningOp<iblock::TileAxis>()) {
    auto shape = cast<RankedTensorType>(axis.getType());
    if (shape.getRank() != 1 || shape.getDimSize(0) <= 0)
      return std::nullopt;
    return IndexRange{0, shape.getDimSize(0) - 1, 0, 1};
  }
  if (auto splat = value.getDefiningOp<iblock::TileBroadcast>();
      splat && splat.getAxis() == -1)
    return analyze(splat.getValue());
  if (loop.isDefinedOutsideOfLoop(value) && isa<IntegerType>(value.getType()))
    return IndexRange{-limit, limit - 1};
  if (auto ext = value.getDefiningOp<arith::ExtSIOp>())
    return analyze(ext.getIn());

  auto *op = value.getDefiningOp();
  if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op))
    return std::nullopt;
  auto a = analyze(op->getOperand(0)), b = analyze(op->getOperand(1));
  if (!a || !b)
    return std::nullopt;
  if (isa<arith::MulIOp>(op)) {
    if (b->low != b->high)
      std::swap(a, b);
    if (b->low != b->high)
      return std::nullopt;
    auto factor = b->low;
    auto [low, high] = std::minmax({a->low * factor, a->high * factor});
    int sign = (factor > 0) - (factor < 0);
    return IndexRange{low, high, sign * a->loopDirection, sign * a->laneDirection};
  }
  if (isa<arith::SubIOp>(op))
    *b = {-b->high, -b->low, -b->loopDirection, -b->laneDirection};
  if (a->loopDirection * b->loopDirection < 0 ||
      a->laneDirection * b->laneDirection < 0)
    return std::nullopt;
  return IndexRange{a->low + b->low, a->high + b->high,
                    a->loopDirection ? a->loopDirection : b->loopDirection,
                    a->laneDirection ? a->laneDirection : b->laneDirection};
}

Value PrefixIndex::first(OpBuilder &b, Location loc, Value value) {
  if (auto it = firstValues.find(value); it != firstValues.end())
    return it->second;
  auto type = cast<IntegerType>(getElementTypeOrSelf(value.getType()));
  Value result;
  if (auto constant = indexLiteral(value))
    result = b.create<arith::ConstantOp>(loc, constant);
  else if (value == loop.getInductionVar())
    result = loop.getLowerBound();
  else if (value.getDefiningOp<iblock::TileAxis>())
    result = b.create<arith::ConstantIntOp>(loc, 0, type);
  else if (auto splat = value.getDefiningOp<iblock::TileBroadcast>())
    result = first(b, loc, splat.getValue());
  else if (loop.isDefinedOutsideOfLoop(value))
    result = value;
  else {
    Operation *op = value.getDefiningOp();
    if (isa<arith::AddIOp>(op)) {
      // Projecting the member axis to lane zero often eliminates the add.
      for (auto [i, operand] : llvm::enumerate(op->getOperands()))
        if (operand.getDefiningOp<iblock::TileAxis>())
          return first(b, loc, op->getOperand(1 - i));
    }
    OperationState state(loc, op->getName());
    for (Value operand : op->getOperands())
      state.addOperands(first(b, loc, operand));
    state.addTypes(type);
    state.addAttributes(op->getAttrs());
    result = b.create(state)->getResult(0);
  }
  firstValues.try_emplace(value, result);
  return result;
}

// With a nondecreasing signed coordinate, the first loop iteration and lane
// together witness presence for a signed upper-bound guard.
Value prefixPresence(OpBuilder &b, Location loc, PresenceProjection projection,
                     scf::ForOp loop) {
  auto select = projection.source.getDefiningOp<arith::SelectOp>();
  if (!select ||
      getConstantIntValue(loop.getStep()).value_or(0) <= 0)
    return {};
  auto cmp = select.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!cmp)
    return {};
  using P = arith::CmpIPredicate;
  auto pred = cmp.getPredicate();
  Value index = cmp.getLhs(), bound = cmp.getRhs();
  if (pred == P::sge || pred == P::sgt) {
    std::swap(index, bound);
    pred = pred == P::sge ? P::sle : P::slt;
  }
  if (pred != P::sle && pred != P::slt)
    return {};
  auto indices = index.getDefiningOp<iblock::TileBroadcast>();
  auto limits = bound.getDefiningOp<iblock::TileBroadcast>();
  if (!indices || !limits || indices.getAxis() != projection.reduceAxis ||
      limits.getAxis() != 1 - projection.reduceAxis ||
      !loop.isDefinedOutsideOfLoop(limits.getValue()))
    return {};
  PrefixIndex analysis(loop);
  auto range = analysis.analyze(indices.getValue());
  if (!range || range->loopDirection < 0 || range->laneDirection < 0)
    return {};
  Value first = analysis.first(b, loc, indices.getValue());
  Value upper = limits.getValue();
  Value inside = b.create<arith::CmpIOp>(
      loc, pred, broadcast(b, loc, first, upper.getType()), upper);
  Value nonempty = b.create<arith::CmpIOp>(
      loc, P::slt, loop.getLowerBound(), loop.getUpperBound());
  return b.create<arith::AndIOp>(
      loc, inside, broadcast(b, loc, nonempty, inside.getType()));
}

constexpr OnlineLanes lanes{laneKind, isCenterView, broadcast, reduceAny,
                            projectPresence, prefixPresence};
constexpr StringRef marker = "block.online_normalization";
constexpr StringRef checked = "block.checked_online";

Value allowRescaledResult(OpBuilder &b, scf::ForOp peak) {
  auto loc = peak.getLoc();
  auto proof = peak->getAttrOfType<DictionaryAttr>(checked);
  if (proof && proof.getAs<BoolAttr>("fast_finite"))
    return b.create<arith::ConstantIntOp>(loc, 1, 1);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(peak);
  auto ty = cast<IntegerType>(peak.getUpperBound().getType());
  auto cap = cast<IntegerAttr>(proof.get("capacity")).getInt();
  Value zero = b.create<arith::ConstantIntOp>(loc, 0, ty);
  Value capacity = b.create<arith::ConstantIntOp>(loc, cap, ty);
  Value valid = b.create<arith::AndIOp>(
      loc, b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge,
                                   peak.getLowerBound(), zero),
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle,
                              peak.getUpperBound(), capacity));
  auto fn = peak->getParentOfType<func::FuncOp>();
  unsigned slot = fn.getNumArguments() - 1;
  auto blocks = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape")[1];
  auto ids = RankedTensorType::get({int64_t(llvm::PowerOf2Ceil(blocks))},
                                   b.getI64Type());
  auto lanes = fragment::axis(b, loc, ids);
  auto n = b.create<arith::ConstantIntOp>(loc, blocks, 64);
  auto mask = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, lanes,
                                     broadcast(b, loc, n, ids));
  auto f32 = b.getF32Type();
  auto address = fragment::address(
      b, loc, ids, fn.getArgument(slot), {zero, lanes}, {-1, 0},
      fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides"));
  auto maxima = fragment::read(b, loc, ids.clone(f32), fn.getArgument(slot),
                               address, mask);
  auto high = fragment::reduce(b, loc, f32, maxima, "max", 0);
  Value limit = b.create<arith::ConstantOp>(
      loc, cast<FloatAttr>(proof.get("limit")));
  return b.create<arith::AndIOp>(loc, valid, b.create<arith::CmpFOp>(
      loc, arith::CmpFPredicate::OLE, high, limit));
}

// normalizedValueLimit bounds the published quotient. In particular it does
// not authorize narrowing an unnormalized numerator or applying an arbitrary
// scale to it before publication.
bool publishesNormalizedValue(Value numerator, Value mass) {
  if (!numerator.hasOneUse())
    return false;
  auto mul = dyn_cast<arith::MulFOp>(*numerator.getUsers().begin());
  if (!mul || !mul->hasOneUse())
    return false;
  auto write = dyn_cast<kir::OwnerSlice>(*mul->getUsers().begin());
  if (!write || write.getStoredMember() != mul)
    return false;
  auto splat = (mul.getLhs() == numerator ? mul.getRhs() : mul.getLhs())
                   .getDefiningOp<kir::OwnerLaneSplat>();
  if (!splat)
    return false;
  Value inverse = splat.getSplatValue();
  if (auto branch = inverse.getDefiningOp<scf::IfOp>()) {
    if (branch.getNumResults() != 1 || !branch.elseBlock())
      return false;
    auto a = branch.thenYield().getOperand(0), b = branch.elseYield().getOperand(0);
    if (matchPattern(a, m_AnyZeroFloat()))
      std::swap(a, b);
    if (!matchPattern(b, m_AnyZeroFloat()))
      return false;
    inverse = a;
  }
  auto div = inverse.getDefiningOp<arith::DivFOp>();
  return div && div.getRhs() == mass && matchPattern(div.getLhs(), m_OneFloat());
}
} // namespace

void planCheckedOnlinePair(scf::ForOp peak, Operation &space) {
  auto pair = shared::matchOnlineScalarMass(peak, "block.");
  if (!pair || pair->mass.getNumResults() != 2 ||
      !publishesNormalizedValue(pair->mass.getResult(1 - pair->result),
                                pair->mass.getResult(pair->result)))
    return;
  auto fold = analyzeFold(pair->mass, /*paired=*/true);
  if (!fold || fold->carries.size() != 2 ||
      !fold->carries[1 - pair->result].combiner->hasAttr("block.masked_dot_update"))
    return;
  auto product = tileAccumulate(fold->carries[1 - pair->result].term, pair->mass);
  if (!product)
    return;
  auto castWeight = product->weights.getDefiningOp<arith::TruncFOp>();
  if (!castWeight || castWeight.getIn().getDefiningOp() != pair->exponent)
    return;
  auto read = product->values.getDefiningOp<kir::OwnerSlice>();
  auto type = dyn_cast<FloatType>(product->weights.getType());
  if (!read || !type || (!type.isF16() && !type.isBF16()))
    return;
  auto view = dyn_cast<MemRefType>(read.getOwnerView().getType());
  auto arg = dyn_cast<BlockArgument>(read.getOwnerView());
  auto fn = peak->getParentOfType<func::FuncOp>();
  if (!arg || arg.getOwner() != &fn.front() || !view || !view.hasStaticShape() ||
      view.getRank() < 2 || view.getShape().back() <= 0 ||
      read.getMemberAxis() != view.getRank() - 1 ||
      !readOnlyInRegion(arg, space.getRegion(0)))
    return;
  // Physical capacity supplies a useful bound even for indirect addressing.
  // The separate extent guard covers repeated page indices and longer runs.
  int64_t capacity = 1;
  for (auto d : view.getShape().drop_back())
    if (d <= 0 || __builtin_mul_overflow(d, capacity, &capacity))
      return;
  auto span = peak->getAttrOfType<IntegerAttr>("block.contribution_width");
  if (!span || span.getInt() < 1 || capacity > INT64_MAX - span.getInt())
    return;
  auto limit = shared::normalizedValueLimit(
      type, Float32Type::get(peak.getContext()),
      shared::narrowestPublication(space, type), capacity + span.getInt());
  if (limit <= 0)
    return;
  Builder b(peak.getContext());
  auto peakFold = analyzeFold(peak, /*paired=*/true);
  bool fastFinite =
      peakFold &&
      llvm::all_of(peakFold->carries,
                   [](const FoldCarry &c) {
                     return kir::hasFastMath(
                         c.combiner,
                         arith::FastMathFlags::nnan |
                             arith::FastMathFlags::ninf);
                   }) &&
      llvm::all_of(fold->carries, [](const FoldCarry &c) {
        return kir::hasFastMath(c.combiner, arith::FastMathFlags::nnan |
                                                arith::FastMathFlags::ninf);
      });
  SmallVector<NamedAttribute, 4> fields{
      b.getNamedAttr("slot", b.getI64IntegerAttr(arg.getArgNumber())),
      b.getNamedAttr("capacity", b.getI64IntegerAttr(capacity)),
      b.getNamedAttr("limit", b.getF32FloatAttr(
                                  std::nextafter(float(limit), -INFINITY)))};
  if (fastFinite)
    fields.push_back(b.getNamedAttr("fast_finite", b.getBoolAttr(true)));
  auto attr = b.getDictionaryAttr(fields);
  peak->setAttr(checked, attr);
  pair->mass->setAttr(checked, attr);
}

void prepareIndirectValueBounds(func::FuncOp fn, Operation &space, StringRef unit) {
  DictionaryAttr guard;
  for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>())
    if (auto attr = loop->getAttrOfType<DictionaryAttr>(checked)) {
      if (guard && guard != attr)
        return;
      guard = attr;
    }
  if (!guard)
    return;
  if (guard.getAs<BoolAttr>("fast_finite")) {
    space.setAttr("block.checked_online_summary", UnitAttr::get(fn.getContext()));
    return;
  }
  auto slot = unsigned(cast<IntegerAttr>(guard.get("slot")).getInt());
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
  if (!shape)
    return;
  int64_t capacity = cast<IntegerAttr>(guard.get("capacity")).getInt();
  // One CTA reduces up to 64 KiB of two-byte values. Unlike a scan of
  // logical keys this covers shared and repeated pages exactly once.
  auto rows = llvm::bit_floor(uint64_t(
      std::max<int64_t>(1, 32768 / shape.asArrayRef().back())));
  auto blocks = int64_t(llvm::divideCeil(capacity, rows));
  if (blocks > 8192)
    return;
  auto limit = cast<FloatAttr>(guard.get("limit")).getValueAsDouble();
  ValueBounds summary{slot, llvm::to_vector(shape.asArrayRef()), {}, 1, blocks,
                      int64_t(rows), float(limit)};
  materializeValueBounds(fn, unit, summary, true);
  space.setAttr("block.checked_online_summary", UnitAttr::get(fn.getContext()));
}

LogicalResult fuseOnlineOwnerStrips(Operation &scope) {
  if (scope.hasAttr("block.checked_online_summary")) {
    auto checkedLanes = lanes;
    checkedLanes.allowRescaledResult = allowRescaledResult;
    if (failed(shared::fuseOnlineOwnerStrips(scope, checkedLanes, checked)))
      return failure();
    SmallVector<scf::IfOp, 2> trivialBranches;
    scope.walk([&](scf::IfOp branch) {
      if (matchPattern(branch.getCondition(), m_One()))
        trivialBranches.push_back(branch);
    });
    for (scf::IfOp branch : trivialBranches) {
      auto yield = branch.thenYield();
      Block *parent = branch->getBlock();
      auto &thenOps = branch.thenBlock()->getOperations();
      parent->getOperations().splice(Block::iterator(branch), thenOps,
                                     thenOps.begin(), Block::iterator(yield));
      branch.replaceAllUsesWith(yield.getOperands());
      branch.erase();
    }
  }
  return shared::fuseOnlineOwnerStrips(scope, lanes, marker);
}

LogicalResult prepareOnlineOwnerStrips(
    Operation &scope, int64_t width, llvm::function_ref<bool(scf::ForOp)> canPlace) {
  return shared::prepareOnlineOwnerStrips(scope, width, canPlace, lanes,
                                          "block.stream_panel_width", marker);
}
} // namespace intentdsl::block
