#include "OwnerTiles.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

namespace intentdsl::block {
namespace {
enum class Axis { Scalar, Owner, Member, Both };
struct Fragment {
  Value value;
  Axis axis;
};

// A pointwise conversion changes SSA uses in the source block. Each leaf
// chooses its own projection; a mixed gather alone needs a flattened address.
struct MemberTile {
  OwnerTiles &t;
  const OwnerTiles::Values &captures;
  int64_t width;
  Value active, inside;
  bool reduction;
  DenseMap<Value, Fragment> placements{};

  Fragment get(Value source) {
    if (auto it = placements.find(source); it != placements.end())
      return it->second;
    Value v = t.at(source, captures);
    return {v, isa<ShapedType>(v.getType()) ? Axis::Owner : Axis::Scalar};
  }
  Type type(Axis axis, Type element) {
    if (element.isIndex())
      element = t.b.getI64Type();
    switch (axis) {
    case Axis::Scalar:
      return element;
    case Axis::Owner:
      return t.shaped({t.rows}, element);
    case Axis::Member:
      return t.shaped({width}, element);
    case Axis::Both:
      return t.shaped({t.rows, width}, element);
    }
    llvm_unreachable("unknown member projection");
  }
  Axis join(Axis a, Axis b) {
    return a == b || b == Axis::Scalar ? a : a == Axis::Scalar ? b : Axis::Both;
  }
  Value expand(Fragment x, Axis axis) {
    return t.broadcast(x.value, type(axis, t.elem(x.value.getType())),
                       x.axis == Axis::Member ? 1 : 0);
  }
  void replace(Operation *op, Value value, Axis axis, PatternRewriter &rw) {
    placements[value] = {value, axis};
    rw.replaceOp(op, value);
  }
  Value address(Value base, ValueRange indices, Axis axis, bool &flat) {
    SmallVector<Value> coords;
    SmallVector<int64_t> projection;
    flat = llvm::any_of(indices,
                        [&](Value v) { return get(v).axis == Axis::Both; });
    // A single-owner reduction can gather directly along its reduced axis.
    // Independent maps keep the rectangle for their matching stores.
    if (axis == Axis::Both &&
        ((reduction && t.rows == 1) || !llvm::any_of(indices, [&](Value v) {
           return get(v).axis == Axis::Owner;
         })))
      flat = true;
    for (Value v : indices) {
      Fragment x = get(v);
      x.value = t.widen(x.value);
      coords.push_back(
          flat ? t.reshapeTile(expand(x, Axis::Both), {t.rows * width})
               : x.value);
      projection.push_back(flat                                           ? 0
                           : x.axis == Axis::Scalar                       ? -1
                           : axis == Axis::Both && x.axis == Axis::Member ? 1
                                                                          : 0);
    }
    return t.address(base, coords, projection);
  }
  Value mask(Axis axis) {
    if (!inside) {
      if (axis == Axis::Owner || axis == Axis::Both)
        return expand({active, Axis::Owner}, axis);
      return t.like(t.reduce(active, "max", 0), type(axis, t.b.getI1Type()));
    }
    if (axis == Axis::Both)
      return t.b.create<arith::AndIOp>(t.loc,
                                       expand({active, Axis::Owner}, axis),
                                       expand({inside, Axis::Member}, axis));
    Value owners = axis == Axis::Owner ? active : t.reduce(active, "max", 0);
    Value members = axis == Axis::Member ? inside : t.reduce(inside, "max", 0);
    auto ty = type(axis, t.b.getI1Type());
    return t.b.create<arith::AndIOp>(t.loc, t.like(owners, ty),
                                     t.like(members, ty));
  }
};
template <class Op> struct MemberAccess : OpRewritePattern<Op> {
  MemberAccess(MLIRContext *ctx, MemberTile &tile)
      : OpRewritePattern<Op>(ctx), s(tile) {}
  LogicalResult matchAndRewrite(Op op, PatternRewriter &rw) const override {
    OpBuilder::InsertionGuard guard(s.t.b);
    s.t.b.setInsertionPoint(op);
    Axis axis = Axis::Scalar;
    for (Value v : op.getIndices())
      axis = s.join(axis, s.get(v).axis);
    if constexpr (std::is_same_v<Op, memref::StoreOp>)
      axis = Axis::Both;
    bool flat = false;
    Value addr = s.address(op.getMemRef(), op.getIndices(), axis, flat);
    Value valid = s.mask(axis);
    // A store broadcasts its owner coordinate even when the address has only
    // a member axis (the dependence proof excluded cross-owner conflicts).
    if constexpr (std::is_same_v<Op, memref::StoreOp>) {
      auto value = s.expand(s.get(op.getValue()), axis);
      if (addr.getType() != s.type(axis, s.t.b.getI64Type()) && !flat)
        addr = s.t.broadcast(addr, s.type(axis, s.t.b.getI64Type()), 1);
      if (flat) {
        valid = s.t.reshapeTile(valid, {s.t.rows * s.width});
        value = s.t.reshapeTile(value, {s.t.rows * s.width});
      }
      s.t.write(op.getMemRef(), addr, value, valid);
      rw.eraseOp(op);
    } else {
      if (flat)
        valid = s.t.reshapeTile(valid, {s.t.rows * s.width});
      Value value = s.t.read(op.getMemRef(), addr, valid);
      if (flat)
        value = s.t.reshapeTile(value, {s.t.rows, s.width});
      s.replace(op, value, axis, rw);
    }
    return success();
  }
  MemberTile &s;
};
struct MemberMath : RewritePattern {
  MemberMath(MLIRContext *ctx, MemberTile &tile)
      : RewritePattern(MatchAnyOpTypeTag(), 1, ctx), s(tile) {}
  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rw) const override {
    if (op->getNumResults() != 1 || !op->hasTrait<OpTrait::Elementwise>() ||
        op->getNumRegions())
      return failure();
    OpBuilder::InsertionGuard guard(s.t.b);
    s.t.b.setInsertionPoint(op);
    Axis axis = Axis::Scalar;
    for (auto v : op->getOperands())
      axis = s.join(axis, s.get(v).axis);
    SmallVector<Value> args;
    for (auto v : op->getOperands())
      args.push_back(s.expand(s.get(v), axis));
    s.replace(op,
              s.t.apply(*op, args,
                        s.type(axis, getElementTypeOrSelf(op->getResult(0)))),
              axis, rw);
    return success();
  }
  MemberTile &s;
};
struct MemberConstant : OpRewritePattern<arith::ConstantOp> {
  MemberConstant(MLIRContext *ctx, MemberTile &s)
      : OpRewritePattern(ctx), s(s) {}
  LogicalResult matchAndRewrite(arith::ConstantOp op,
                                PatternRewriter &rw) const override {
    if (!op.getType().isIndex())
      return failure();
    OpBuilder::InsertionGuard guard(s.t.b);
    s.t.b.setInsertionPoint(op);
    s.replace(op, s.t.constant(op), Axis::Scalar, rw);
    return success();
  }
  MemberTile &s;
};
struct MemberSelect : OpRewritePattern<scf::IfOp> {
  MemberSelect(MLIRContext *ctx, MemberTile &s) : OpRewritePattern(ctx), s(s) {}
  LogicalResult matchAndRewrite(scf::IfOp op,
                                PatternRewriter &rw) const override {
    OpBuilder::InsertionGuard guard(s.t.b);
    s.t.b.setInsertionPoint(op);
    auto cond = s.get(op.getCondition());
    SmallVector<Value> values;
    auto yes = op.thenYield(), no = op.elseYield();
    SmallVector<Value> ys(yes.getOperands()), ns(no.getOperands());
    rw.eraseOp(yes);
    rw.eraseOp(no);
    rw.inlineBlockBefore(op.thenBlock(), op);
    rw.inlineBlockBefore(op.elseBlock(), op);
    for (auto [a, b] : llvm::zip_equal(ys, ns)) {
      auto x = s.get(a), y = s.get(b);
      auto axis = s.join(cond.axis, s.join(x.axis, y.axis));
      auto v = s.t.select(s.expand(cond, axis), s.expand(x, axis),
                          s.expand(y, axis));
      s.placements[v] = {v, axis};
      values.push_back(v);
    }
    rw.replaceOp(op, values);
    return success();
  }
  MemberTile &s;
};
// Reduce positions first. Recovering the winning bits preserves signed zero
// and NaN payloads even on targets without a native gather primitive.
static SmallVector<Value> reduceWinners(MemberTile &s, Fragment candidate,
                                        Value positions, scf::ForOp strip,
                                        ExtremeCarry carry) {
  auto &t = s.t;
  Axis domain = candidate.axis == Axis::Owner || candidate.axis == Axis::Both
                    ? Axis::Both
                    : Axis::Member;
  unsigned axis = domain == Axis::Both ? 1 : 0;
  Value x = s.expand(candidate, domain),
        live = s.expand({s.inside, Axis::Member}, domain);
  Value index = s.expand({positions, Axis::Member}, domain);
  auto cmp = [&](arith::CmpFPredicate pred, Value a, Value b) -> Value {
    return t.b.create<arith::CmpFOp>(t.loc, pred, a, b);
  };
  auto broadcastResult = [&](Value v) { return t.broadcast(v, x.getType()); };
  auto element = cast<FloatType>(t.elem(x.getType()));
  Value nan = cmp(arith::CmpFPredicate::UNO, x, x);
  Value invalid = t.b.create<arith::AndIOp>(t.loc, nan, live);
  Value neutral = t.b.create<arith::ConstantOp>(
      t.loc,
      t.b.getFloatAttr(element, APFloat::getInf(element.getFloatSemantics(),
                                                carry.maximum)));
  Value clean = t.select(live, t.select(nan, t.like(neutral, x.getType()), x),
                         t.like(neutral, x.getType()));
  Value peak = t.reduce(clean, carry.maximum ? "max" : "min", axis);
  Value equal = t.b.create<arith::AndIOp>(
      t.loc, live, cmp(arith::CmpFPredicate::OEQ, x, broadcastResult(peak)));
  Value anyNan = t.reduce(invalid, "max", axis);
  Value eligible =
      t.select(t.broadcast(anyNan, live.getType()), invalid, equal);
  Value position = t.reduce(
      t.select(eligible, index, t.like(t.integer(INT64_MAX), index.getType())),
      "min", axis);
  Value hit = t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::eq, index,
                                        t.broadcast(position, index.getType()));
  hit = t.b.create<arith::AndIOp>(t.loc, hit, live);
  Type bitsType = s.type(domain, t.b.getIntegerType(element.getWidth()));
  Value bits = t.b.create<arith::BitcastOp>(t.loc, bitsType, x);
  Value zero = t.b.create<arith::ConstantIntOp>(t.loc, 0, element.getWidth());
  Value selected = t.select(hit, bits, t.like(zero, bitsType));
  if (element.getWidth() < 32)
    selected = t.b.create<arith::ExtUIOp>(
        t.loc, s.type(domain, t.b.getI32Type()), selected);
  Value one = t.reduce(selected, "sum", axis);
  if (element.getWidth() < 32)
    one = t.b.create<arith::TruncIOp>(
        t.loc,
        domain == Axis::Both
            ? s.type(Axis::Owner, t.b.getIntegerType(element.getWidth()))
            : Type(t.b.getIntegerType(element.getWidth())),
        one);
  Value winner = t.b.create<arith::BitcastOp>(
      t.loc,
      domain == Axis::Both ? s.type(Axis::Owner, element) : Type(element), one);
  SmallVector<Value> next(strip.getRegionIterArgs());
  Value prev = next[carry.value], pi = next[carry.index];
  position = t.like(position, pi.getType());
  winner = t.like(winner, prev.getType());
  Value leftNan = cmp(arith::CmpFPredicate::UNO, prev, prev),
        rightNan = cmp(arith::CmpFPredicate::UNO, winner, winner);
  Value earlier =
      t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::sle, pi, position);
  Value better =
      cmp(carry.maximum ? arith::CmpFPredicate::OGT : arith::CmpFPredicate::OLT,
          prev, winner);
  Value tie = t.b.create<arith::AndIOp>(
      t.loc, earlier, cmp(arith::CmpFPredicate::OEQ, prev, winner));
  Value prefer =
      t.select(leftNan,
               t.select(rightNan, earlier,
                        t.like(t.b.create<arith::ConstantIntOp>(t.loc, 1, 1),
                               earlier.getType())),
               t.b.create<arith::OrIOp>(t.loc, better, tie));
  next[carry.value] = t.select(prefer, prev, winner);
  next[carry.index] = t.select(prefer, pi, position);
  return next;
}
} // namespace

SmallVector<Value> OwnerTiles::tileMembers(scf::ForOp source, const Values &env,
                                           Value mask, MemberStrip plan) {
  int64_t width = plan.width;
  SmallVector<Value> init;
  for (Value v : source.getInitArgs())
    init.push_back(broadcast(at(v, env), lifted(v)));
  Value limit = widen(at(source.getUpperBound(), env));
  if (isa<RankedTensorType>(limit.getType()))
    limit = reduce(limit, "max", 0);
  auto strip = b.create<scf::ForOp>(loc, widen(at(source.getLowerBound(), env)),
                                    limit, integer(width), init);
  strip->setAttr(symbol("runtime_range"), b.getUnitAttr());
  memberStrips.push_back(strip);
  b.setInsertionPointToStart(strip.getBody());
  Value indices = stepped(strip.getInductionVar(), width);
  auto lo = getConstantIntValue(source.getLowerBound());
  auto hi = getConstantIntValue(source.getUpperBound());
  bool full = plan.reduction && lo && hi && *lo >= 0 && *hi >= *lo &&
              (*hi - *lo) % width == 0;
  Value inside;
  if (!full || plan.extreme)
    inside = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, indices,
                                     like(limit, indices.getType()));
  if (!full && plan.reduction)
    indices = select(inside, indices,
                     like(b.create<arith::SubIOp>(loc, limit, integer(1)),
                          indices.getType()));
  MemberTile s{*this, env, width, mask, inside, plan.reduction};
  auto scope = b.create<scf::ExecuteRegionOp>(loc, TypeRange{});
  scope.getRegion().takeBody(source.getRegion());
  Block &points = scope.getRegion().front();
  s.placements[points.getArgument(0)] = {indices, Axis::Member};
  auto yield = cast<scf::YieldOp>(points.getTerminator());
  // Reassociate only the single-use combiners proved by matchReduction.
  if (plan.extreme) {
    Value candidate = yield.getOperand(plan.extreme->value)
                          .getDefiningOp<arith::SelectOp>()
                          .getFalseValue();
    yield->setOperands(candidate);
    for (auto *op = yield->getPrevNode(); op;) {
      auto *prev = op->getPrevNode();
      if (isOpTriviallyDead(op))
        op->erase();
      op = prev;
    }
  } else
    for (auto [i, state] : llvm::enumerate(strip.getRegionIterArgs())) {
      auto comb = cast<arith::AddIOp>(yield.getOperand(i).getDefiningOp());
      Value arg = points.getArgument(i + 1);
      yield->setOperand(i,
                        comb.getLhs() == arg ? comb.getRhs() : comb.getLhs());
      comb.erase();
    }
  RewritePatternSet patterns(fn.getContext());
  patterns.add<MemberAccess<memref::LoadOp>, MemberAccess<memref::StoreOp>,
               MemberMath, MemberSelect, MemberConstant>(fn.getContext(), s);
  walkAndApplyPatterns(scope, FrozenRewritePatternSet(std::move(patterns)));
  SmallVector<Value> next;
  if (plan.extreme)
    next = reduceWinners(s, s.get(yield.getOperand(0)), indices, strip,
                         *plan.extreme);
  else
    for (auto [term, acc] :
         llvm::zip_equal(yield.getOperands(), strip.getRegionIterArgs())) {
      auto fragment = s.get(term);
      Axis axis = s.join(fragment.axis, Axis::Member);
      Value v = s.expand(fragment, axis);
      if (inside) {
        Value zero = like(b.create<arith::ConstantIntOp>(loc, 0, 32), v.getType());
        v = select(s.expand({inside, Axis::Member}, axis), v, zero);
      }
      auto sum = reduce(v, "sum", axis == Axis::Both ? 1 : 0);
      next.push_back(b.create<arith::AddIOp>(loc, acc, like(sum, acc.getType())));
    }
  IRRewriter rw(b);
  rw.eraseOp(yield);
  // Uses of all bound block arguments have been converted at their uses.
  rw.inlineBlockBefore(&points, scope,
                       SmallVector<Value>(points.getNumArguments()));
  rw.eraseOp(scope);
  if (!init.empty())
    b.create<scf::YieldOp>(loc, next);
  b.setInsertionPointAfter(strip);
  return SmallVector<Value>(strip.getResults());
}
} // namespace intentdsl::block
