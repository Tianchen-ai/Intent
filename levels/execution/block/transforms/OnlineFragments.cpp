#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/RegisterTiles.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/structured/shared/ir/OnlinePair.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#define GET_OP_CLASSES
#include "Ops.h.inc"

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
} // namespace

LogicalResult fuseOnlineOwnerStrips(Operation &scope) {
  return shared::fuseOnlineOwnerStrips(scope, lanes, marker);
}

LogicalResult prepareOnlineOwnerStrips(
    Operation &scope, int64_t width, llvm::function_ref<bool(scf::ForOp)> canPlace) {
  return shared::prepareOnlineOwnerStrips(scope, width, canPlace, lanes,
                                          "block.stream_panel_width", marker);
}
} // namespace intentdsl::block
