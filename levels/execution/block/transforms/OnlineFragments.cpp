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

// For a prefix guard on consecutive members, the first member witnesses
// presence whenever any member does. Counted i32 panels widened before
// scaling give an increasing signed i64 coordinate, including the lane offset.
Value prefixPresence(OpBuilder &b, Location loc, PresenceProjection projection,
                     scf::ForOp loop) {
  auto select = projection.source.getDefiningOp<arith::SelectOp>();
  if (!loop.getInductionVar().getType().isInteger(32) ||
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
  auto offset = indices.getValue().getDefiningOp<arith::AddIOp>();
  if (!offset)
    return {};
  auto lane = offset.getRhs().getDefiningOp<iblock::TileAxis>();
  auto base = offset.getLhs().getDefiningOp<iblock::TileBroadcast>();
  if (!lane || !base)
    return {};
  int64_t width = cast<RankedTensorType>(lane.getType()).getNumElements();
  if (!shared::isWidenedIncreasingIndex(base.getValue(), loop.getInductionVar(),
                                       width))
    return {};
  Value first = b.create<arith::ExtSIOp>(loc, b.getI64Type(), loop.getLowerBound());
  first = b.create<arith::MulIOp>(
      loc, first, b.create<arith::ConstantIntOp>(loc, width, 64));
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
