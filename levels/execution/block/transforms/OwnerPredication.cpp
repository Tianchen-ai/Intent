#include "OwnerPredication.h"
#include "OwnerConversion.h"
#include "OwnerTiles.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SetVector.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

using namespace mlir;

namespace intentdsl::block {
namespace {

class OwnerPredication {
public:
  OwnerPredication(Operation &space, UniformBranchCost cost)
      : rw(space.getContext()), space(space), cost(cost) {}
  LogicalResult run();

private:
  LogicalResult normalize(Block &body, Value predicate);
  LogicalResult convertIf(scf::IfOp branch, Value enclosing);
  LogicalResult normalizeFor(scf::ForOp loop, Value predicate);
  LogicalResult normalizeWhile(scf::WhileOp loop, Value predicate);
  LogicalResult guard(Operation &op, Value predicate);
  Value activeOwners();
  Value literal(Location loc, Type type, int64_t value);
  bool keepTilePredicate(scf::IfOp branch) const;

  IRRewriter rw;
  Operation &space;
  UniformBranchCost cost;
  llvm::SmallPtrSet<Operation *, 16> divergent;
  Value active;
  bool changed = false;
};

Value OwnerPredication::literal(Location loc, Type type, int64_t value) {
  return rw.create<arith::ConstantOp>(loc, rw.getIntegerAttr(type, value));
}

Value OwnerPredication::activeOwners() {
  if (!active) {
    OpBuilder::InsertionGuard save(rw);
    rw.setInsertionPointToStart(&space.getRegion(0).front());
    active = rw.create<iblock::OwnerActive>(space.getLoc(), rw.getI1Type());
  }
  return active;
}

bool OwnerPredication::keepTilePredicate(scf::IfOp branch) const {
  if (!cost.control || !branch.getNumResults() ||
      branch.getElseRegion().empty() ||
      !branch.elseBlock()->without_terminator().empty())
    return false;
  auto *compare = branch.getCondition().getDefiningOp();
  if (!isa_and_nonnull<arith::CmpFOp, arith::CmpIOp>(compare) ||
      llvm::none_of(compare->getOperands(), [](Value operand) {
        auto loop = operand.getDefiningOp<scf::ForOp>();
        return loop && memberStrip(loop);
      }))
    return false;
  // A member strip can return a physical tile for a uniform value. Keep
  // short read-only continuations on the tile to avoid extracting the
  // condition and operands just to re-enter tile computation.
  // Compare the continuation's issue cost with entering and leaving scalar
  // control, including the scalar/tile conversions at its boundaries.
  unsigned scalarCost = cost.control +
                        compare->getNumOperands() * cost.unpackOperand +
                        branch.getNumResults() * cost.repackResult;
  unsigned tileCost = 0, loads = 0;
  return llvm::all_of(branch.thenBlock()->without_terminator(), [&](Operation &op) {
    return ++tileCost <= scalarCost && !op.getNumRegions() &&
           (isa<memref::LoadOp>(op) ? ++loads <= 1 : isPure(&op));
  });
}

LogicalResult OwnerPredication::run() {
  do {
    changed = false;
    divergent.clear();
    shared::OwnerUniformity uniformity(space, classifyOwnerVariation);
    if (failed(uniformity.run()))
      return failure();
    // A load can be uniform inside its own branch but vary after that
    // branch is flattened and its inactive lanes acquire a padding value.
    space.walk([&](Operation *op) {
      bool varies = false;
      if (auto branch = dyn_cast<scf::IfOp>(op))
        varies = uniformity.varies(branch.getCondition());
      else if (auto loop = dyn_cast<scf::ForOp>(op))
        varies = llvm::any_of(loop->getOperands().take_front(3),
                             [&](Value bound) { return uniformity.varies(bound); });
      else if (auto loop = dyn_cast<scf::WhileOp>(op))
        varies = uniformity.varies(loop.getConditionOp().getCondition());
      if (varies)
        divergent.insert(op);
    });
    if (failed(normalize(space.getRegion(0).front(), {})))
      return failure();
  } while (changed);
  return success();
}

LogicalResult OwnerPredication::normalize(Block &body, Value predicate) {
  for (Operation &op : llvm::make_early_inc_range(body.without_terminator())) {
    rw.setInsertionPoint(&op);
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (failed(normalizeFor(loop, predicate)))
        return failure();
    } else if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      if (failed(normalizeWhile(loop, predicate)))
        return failure();
    } else if (auto branch = dyn_cast<scf::IfOp>(op)) {
      if (branch->hasAttr(ownerEffectGuard)) {
        if (predicate) {
          Value condition = intersectOwnerMasks(
              rw, branch.getLoc(), predicate, branch.getCondition());
          rw.modifyOpInPlace(branch, [&] { branch->setOperand(0, condition); });
        }
        continue;
      }
      if (divergent.contains(branch) || keepTilePredicate(branch) ||
          (predicate && guardedOwnerEffect(branch))) {
        if (failed(convertIf(branch, predicate)))
          return failure();
      } else if (failed(normalize(*branch.thenBlock(), predicate)) ||
                 (!branch.getElseRegion().empty() &&
                  failed(normalize(*branch.elseBlock(), predicate)))) {
        return failure();
      }
    } else if (predicate && failed(guard(op, predicate))) {
      return failure();
    }
  }
  return success();
}

LogicalResult OwnerPredication::convertIf(scf::IfOp branch, Value enclosing) {
  changed = true;
  Location loc = branch.getLoc();
  Value cond = branch.getCondition();
  Value positive = intersectOwnerMasks(rw, loc, enclosing, cond);
  Value negative;
  if (!branch.getElseRegion().empty()) {
    Value complement =
        rw.create<arith::XOrIOp>(loc, cond, literal(loc, rw.getI1Type(), 1));
    negative = intersectOwnerMasks(rw, loc, enclosing, complement);
  }
  auto lift = [&](Block *body, Value predicate,
                  SmallVectorImpl<Value> &results) {
    if (failed(normalize(*body, predicate)))
      return failure();
    Operation *yield = body->getTerminator();
    llvm::append_range(results, yield->getOperands());
    rw.eraseOp(yield);
    rw.inlineBlockBefore(body, branch);
    return success();
  };
  SmallVector<Value> yes, no, results;
  if (failed(lift(branch.thenBlock(), positive, yes)) ||
      (negative && failed(lift(branch.elseBlock(), negative, no))))
    return failure();
  rw.setInsertionPoint(branch);
  for (auto [t, f] : llvm::zip_equal(yes, no))
    results.push_back(rw.create<arith::SelectOp>(loc, cond, t, f));
  rw.replaceOp(branch, results);
  return success();
}

LogicalResult OwnerPredication::normalizeFor(scf::ForOp loop, Value predicate) {
  // The contribution projection already masks its varying interval using
  // the chosen panel geometry. Propagate enclosing predicates into the body.
  if (!divergent.contains(loop) || loop->hasAttr("block.contribution_width"))
    return normalize(*loop.getBody(), predicate);
  changed = true;
  Location loc = loop.getLoc();
  Value lower = loop.getLowerBound(), upper = loop.getUpperBound();
  Value step = loop.getStep();
  // Use an ordinal with unit step even if each owner has a different stride.
  // The source scf.for contract requires a positive stride.
  Type indexType = lower.getType();
  Value zero = literal(loc, indexType, 0), one = literal(loc, indexType, 1);
  Value domain = intersectOwnerMasks(rw, loc, predicate, activeOwners());
  bool unitStep = getConstantIntValue(step) == 1;
  bool zeroBased = unitStep && getConstantIntValue(lower) == 0;
  Value entered = domain, span = upper;
  if (!zeroBased) {
    Value nonempty =
        rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, lower, upper);
    entered = intersectOwnerMasks(rw, loc, domain, nonempty);
    span = rw.create<arith::SubIOp>(loc, upper, lower);
  }
  span = rw.create<arith::SelectOp>(loc, entered, span, zero);
  Value count = span;
  if (!unitStep) {
    step = rw.create<arith::SelectOp>(loc, domain, step, one);
    Value quotient = rw.create<arith::DivUIOp>(loc, span, step);
    Value remainder = rw.create<arith::RemUIOp>(loc, span, step);
    Value hasTail =
        rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, remainder, zero);
    Value tail = rw.create<arith::SelectOp>(loc, hasTail, one, zero);
    count = rw.create<arith::AddIOp>(loc, quotient, tail);
  }
  Value limit = rw.create<iblock::OwnerMax>(loc, indexType, count);
  auto replacement =
      rw.create<scf::ForOp>(loc, zero, limit, one, loop.getInitArgs());
  if (replacement.getNumResults() == 0)
    rw.eraseOp(replacement.getBody()->getTerminator());
  rw.setInsertionPointToStart(replacement.getBody());
  Value ordinal = replacement.getInductionVar();
  Value offset = unitStep ? ordinal
                          : Value(rw.create<arith::MulIOp>(loc, ordinal, step));
  Value index = zeroBased ? offset
                          : Value(rw.create<arith::AddIOp>(loc, lower, offset));
  // A signed comparison directly represents the source condition for a
  // zero-based unit-step range, including an empty range with upper < 0.
  Value live = rw.create<arith::CmpIOp>(
      loc, zeroBased ? arith::CmpIPredicate::slt : arith::CmpIPredicate::ult,
      ordinal, zeroBased ? upper : count);
  if (zeroBased)
    live = intersectOwnerMasks(rw, loc, domain, live);
  auto *body = loop.getBody();
  SmallVector<Value> args{index};
  llvm::append_range(args, replacement.getRegionIterArgs());
  rw.inlineBlockBefore(body, replacement.getBody(), replacement.getBody()->end(),
                       args);
  if (failed(normalize(*replacement.getBody(), live)))
    return failure();
  auto yield = cast<scf::YieldOp>(replacement.getBody()->getTerminator());
  rw.setInsertionPoint(yield);
  SmallVector<Value> next;
  for (auto [result, carry] :
       llvm::zip_equal(yield.getOperands(), replacement.getRegionIterArgs()))
    next.push_back(rw.create<arith::SelectOp>(loc, live, result, carry));
  rw.replaceOpWithNewOp<scf::YieldOp>(yield, next);
  rw.replaceOp(loop, replacement.getResults());
  return success();
}

LogicalResult OwnerPredication::normalizeWhile(scf::WhileOp loop,
                                               Value predicate) {
  if (!divergent.contains(loop) && !predicate)
    return normalize(loop.getAfter().front(), {});
  changed = true;
  auto condition = loop.getConditionOp();
  auto args = loop.getBeforeArguments();
  // Ordered KIR computes the condition in the incoming carry and after
  // each iteration. Its before region just forwards that carry.
  if (args.empty() || condition.getCondition() != args.front() ||
      !llvm::equal(condition.getArgs(), args) ||
      !llvm::hasSingleElement(loop.getBefore().front()))
    return loop.emitOpError("expected a loop-carried owner condition");

  Location loc = loop.getLoc();
  Value domain = intersectOwnerMasks(rw, loc, predicate, activeOwners());
  Value live = intersectOwnerMasks(rw, loc, domain, loop.getInits().front());
  Value any = rw.create<iblock::OwnerMax>(loc, rw.getI1Type(), live);
  SmallVector<Value> initial{any, live};
  llvm::append_range(initial, loop.getInits().drop_front());
  SmallVector<Type> types(ValueRange(initial).getTypes());
  auto replacement = rw.create<scf::WhileOp>(loc, types, initial);
  SmallVector<Location> locations(types.size(), loc);
  Block *before = rw.createBlock(&replacement.getBefore(), {}, types, locations);
  rw.create<scf::ConditionOp>(loc, before->getArgument(0), before->getArguments());
  Block *after = rw.createBlock(&replacement.getAfter(), {}, types, locations);
  auto carried = after->getArguments().drop_front();
  rw.inlineBlockBefore(&loop.getAfter().front(), after, after->end(), carried);
  live = carried.front();
  if (failed(normalize(*after, live)))
    return failure();
  auto yield = cast<scf::YieldOp>(after->getTerminator());
  rw.setInsertionPoint(yield);
  Value nextLive = intersectOwnerMasks(rw, loc, live, yield.getOperand(0));
  SmallVector<Value> next{
      rw.create<iblock::OwnerMax>(loc, rw.getI1Type(), nextLive), nextLive};
  for (auto [result, carry] :
       llvm::zip_equal(yield.getOperands().drop_front(), carried.drop_front()))
    next.push_back(rw.create<arith::SelectOp>(loc, live, result, carry));
  rw.replaceOpWithNewOp<scf::YieldOp>(yield, next);
  rw.replaceOp(loop, replacement.getResults().drop_front());
  return success();
}

LogicalResult OwnerPredication::guard(Operation &op, Value predicate) {
  Location loc = op.getLoc();
  if (isa<arith::DivSIOp, arith::DivUIOp, arith::CeilDivSIOp,
          arith::CeilDivUIOp, arith::FloorDivSIOp, arith::RemSIOp,
          arith::RemUIOp>(op)) {
    Value rhs = op.getOperand(1);
    // The floor/remainder ops in MLIR 20 also document invalid divisors,
    // although they advertise unconditional speculatability.
    if (auto divisor = getConstantIntValue(rhs); divisor && *divisor > 0)
      return success();
    Value safe = rw.create<arith::SelectOp>(
        loc, predicate, rhs, literal(loc, rhs.getType(), 1));
    rw.modifyOpInPlace(&op, [&] { op.setOperand(1, safe); });
    return success();
  }
  if (isPure(&op))
    return success();
  if (isa<tensor::ExtractOp, tensor::InsertOp>(op)) {
    unsigned first = isa<tensor::ExtractOp>(op) ? 1 : 2;
    for (OpOperand &operand : op.getOpOperands().drop_front(first)) {
      Value index = operand.get();
      Value safe = rw.create<arith::SelectOp>(
          loc, predicate, index, literal(loc, index.getType(), 0));
      rw.modifyOpInPlace(&op, [&] { operand.set(safe); });
    }
    return success();
  }
  if (!isa<memref::LoadOp, memref::StoreOp, kir::OwnerSlice,
           memref::AtomicRMWOp, kir::OwnerAtomicAccess>(op))
    return op.emitOpError("no safe owner predication for this operation");

  bool returnsValues = !op.use_empty();
  auto branch = rw.create<scf::IfOp>(
      loc, returnsValues ? TypeRange(op.getResultTypes()) : TypeRange{},
      predicate, returnsValues);
  branch->setAttr(ownerEffectGuard, rw.getUnitAttr());
  rw.moveOpBefore(&op, branch.thenBlock(), branch.thenBlock()->begin());
  if (returnsValues) {
    rw.setInsertionPointAfter(&op);
    auto yield = rw.create<scf::YieldOp>(loc, op.getResults());
    rw.setInsertionPointToStart(branch.elseBlock());
    SmallVector<Value> zeros;
    for (Type type : op.getResultTypes()) {
      auto slice = dyn_cast<kir::OwnerSlice>(op);
      if (slice && isa<RankedTensorType>(type)) {
        auto element = getElementTypeOrSelf(type);
        Value zero = rw.create<arith::ConstantOp>(loc, rw.getZeroAttr(element));
        auto name = (op.getName().getDialectNamespace() + ".lane_splat").str();
        OperationState splat(loc, name, ValueRange{zero, slice.getOwnerView()},
                             TypeRange{type}, {rw.getNamedAttr("axis", op.getAttr("axis"))});
        zeros.push_back(rw.create(splat)->getResult(0));
      } else {
        zeros.push_back(rw.create<arith::ConstantOp>(loc, rw.getZeroAttr(type)));
      }
    }
    rw.create<scf::YieldOp>(loc, zeros);
    rw.replaceUsesWithIf(op.getResults(), branch.getResults(),
                         [&](OpOperand &use) { return use.getOwner() != yield; });
  }
  return success();
}

} // namespace

Value intersectOwnerMasks(OpBuilder &builder, Location loc, Value lhs,
                          Value rhs) {
  if (!lhs || lhs == rhs)
    return rhs;
  if (!rhs)
    return lhs;
  auto contains = [](Value mask, Value part) {
    auto both = mask.getDefiningOp<arith::AndIOp>();
    return both && (both.getLhs() == part || both.getRhs() == part);
  };
  if (contains(lhs, rhs))
    return lhs;
  if (contains(rhs, lhs))
    return rhs;
  return builder.createOrFold<arith::AndIOp>(loc, lhs, rhs);
}

Operation *guardedOwnerEffect(scf::IfOp branch) {
  if (!branch || !llvm::hasSingleElement(branch.thenBlock()->without_terminator()))
    return nullptr;
  Operation &effect = branch.thenBlock()->front();
  if (!isa<memref::LoadOp, memref::StoreOp, kir::OwnerSlice,
           memref::AtomicRMWOp, kir::OwnerAtomicAccess>(effect))
    return nullptr;
  if (branch->hasAttr(ownerEffectGuard) ||
      (branch.getElseRegion().empty() && effect.use_empty()))
    return &effect;
  return nullptr;
}

LogicalResult normalizeOwnerControl(Operation &space,
                                    UniformBranchCost cost) {
  // Use SCF's canonicalization to merge adjacent branches with the same
  // condition before conversion adds materializations between them.
  llvm::SetVector<Operation *> adjacent;
  space.walk([&](scf::IfOp branch) {
    auto next = dyn_cast_or_null<scf::IfOp>(branch->getNextNode());
    if (!next || branch.getCondition() != next.getCondition() ||
        branch->hasAttr(ownerEffectGuard) || next->hasAttr(ownerEffectGuard))
      return;
    adjacent.insert(branch);
    adjacent.insert(next);
  });
  if (!adjacent.empty()) {
    RewritePatternSet patterns(space.getContext());
    scf::IfOp::getCanonicalizationPatterns(patterns, space.getContext());
    GreedyRewriteConfig config;
    config.strictMode = GreedyRewriteStrictness::ExistingAndNewOps;
    if (failed(applyOpPatternsGreedily(adjacent.getArrayRef(),
                                       std::move(patterns), config)))
      return failure();
  }
  return OwnerPredication(space, cost).run();
}

} // namespace intentdsl::block
