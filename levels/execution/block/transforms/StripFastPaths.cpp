#include "StripPrefix.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block {
namespace {
struct UnitCounts {
  Value keys, activity;
};

Value unbroadcast(Value v) {
  while (auto broadcast = v.getDefiningOp<iblock::TileBroadcast>())
    v = broadcast.getValue();
  return v;
}

std::optional<UnitCounts> matchUnitCounts(Value term) {
  auto counts = term.getDefiningOp<arith::SelectOp>();
  auto type = dyn_cast<RankedTensorType>(term.getType());
  if (!counts || !type || type.getRank() != 2 ||
      !type.getElementType().isInteger(32) ||
      !matchPattern(unbroadcast(counts.getFalseValue()), m_Zero()))
    return std::nullopt;
  auto same = counts.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!same || same.getPredicate() != arith::CmpIPredicate::eq)
    return std::nullopt;
  auto keys = same.getLhs().getDefiningOp<iblock::TileBroadcast>();
  auto bins = same.getRhs().getDefiningOp<iblock::TileBroadcast>();
  if (!keys || keys.getAxis() != 1 || !bins || bins.getAxis() != 0 ||
      !bins.getValue().getDefiningOp<iblock::TileAxis>())
    return std::nullopt;
  Value contribution = unbroadcast(counts.getTrueValue());
  if (matchPattern(contribution, m_One()))
    return UnitCounts{keys.getValue(), {}};
  auto mask = contribution.getDefiningOp<arith::SelectOp>();
  if (mask && matchPattern(unbroadcast(mask.getTrueValue()), m_One()) &&
      matchPattern(unbroadcast(mask.getFalseValue()), m_Zero()))
    return UnitCounts{keys.getValue(), mask.getCondition()};
  return std::nullopt;
}

struct NativeHistogram : OpRewritePattern<iblock::TileReduce> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(iblock::TileReduce op,
                                PatternRewriter &rw) const override {
    if (op.getAlgebra() != "sum" || op.getAxis() != 1)
      return failure();
    Value term = op.getFragment(), live;
    auto counts = matchUnitCounts(term);
    if (!counts) {
      auto tail = term.getDefiningOp<arith::SelectOp>();
      if (!tail || !matchPattern(unbroadcast(tail.getFalseValue()), m_Zero()))
        return failure();
      counts = matchUnitCounts(tail.getTrueValue());
      if (!counts)
        return failure();
      auto splat = tail.getCondition().getDefiningOp<iblock::TileBroadcast>();
      if (!splat || splat.getAxis() != 1)
        return failure();
      live = splat.getValue();
    }
    Location loc = op.getLoc();
    auto type = cast<RankedTensorType>(counts->keys.getType());
    Value valid = counts->activity;
    if (!valid || !isa<RankedTensorType>(valid.getType())) {
      if (!valid)
        valid = rw.create<arith::ConstantOp>(loc, rw.getBoolAttr(true));
      valid = rw.create<iblock::TileBroadcast>(loc, type.clone(rw.getI1Type()),
                                               valid, -1);
    }
    if (live)
      valid = rw.create<arith::AndIOp>(loc, valid, live);
    int64_t bins = cast<RankedTensorType>(op.getType()).getDimSize(0);
    auto bound = rw.create<arith::ConstantOp>(
        loc, DenseElementsAttr::get(type, rw.getI64IntegerAttr(bins)));
    Value inRange = rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                              counts->keys, bound);
    valid = rw.create<arith::AndIOp>(loc, valid, inRange);
    Value keys = rw.create<arith::TruncIOp>(loc, type.clone(rw.getI32Type()),
                                           counts->keys);
    rw.replaceOpWithNewOp<iblock::TileHistogram>(
        op, op.getType(), keys, valid, bins);
    return success();
  }
};

struct SortPrefix : RewritePattern {
  SortPrefix(MLIRContext *ctx, StripProjection &s, Value carry, Value seed,
             PrefixCarry prefix)
      : RewritePattern(MatchAnyOpTypeTag(), 4, ctx), s(s), carry(carry),
        seed(seed), prefix(prefix) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rw) const override {
    if (op != prefix.combine)
      return failure();
    auto counts = matchUnitCounts(s.get(op->getOperand(
        op->getOperand(0) == carry ? 1 : 0)).value);
    if (!counts || counts->activity)
      return failure();
    auto &t = s.t;
    auto &b = t.b;
    auto loc = op->getLoc();
    OpBuilder::InsertionGuard guard(b);
    s.setInsertionPoint(op);
    int64_t width = s.width;
    auto half64 = t.shaped({width}, b.getI64Type());
    auto wide64 = t.shaped({2 * width}, b.getI64Type());
    auto wide32 = t.shaped({2 * width}, b.getI32Type());
    Value lanes = t.lanes(width);
    Value keys = counts->keys;
    auto cmp = [&](arith::CmpIPredicate pred, Value x, Value y) -> Value {
      return b.create<arith::CmpIOp>(loc, pred, x, y);
    };
    Value valid = cmp(arith::CmpIPredicate::ult, keys, t.like(t.integer(width), half64));
    if (s.inside)
      valid = b.create<arith::AndIOp>(loc, valid, s.inside);
    keys = t.select(valid, keys, t.like(t.integer(width), half64));
    auto splat = [&](Value x, int64_t n) { return t.like(t.integer(n), x.getType()); };
    auto add = [&](Value x, Value y) -> Value {
      return b.create<arith::AddIOp>(loc, x, y);
    };
    auto shiftLeft = [&](Value x, int64_t n) -> Value {
      return b.create<arith::ShLIOp>(loc, x, splat(x, n));
    };
    auto shiftRight = [&](Value x, int64_t n) -> Value {
      return b.create<arith::ShRUIOp>(loc, x, splat(x, n));
    };
    auto pack = [&](Value tag, Value data) -> Value {
      auto type = cast<RankedTensorType>(tag.getType());
      Value payload = b.create<arith::ExtUIOp>(loc, type, data);
      return b.create<arith::OrIOp>(loc, shiftLeft(tag, 32), payload);
    };
    // Tag the resident value before the strip's points in each bucket. This
    // makes the starting cursor available in the scan without an indexed read
    // of a register tile or a [bucket, member] intermediate.
    auto bits = llvm::Log2_64(2 * width);
    Value seedTag = shiftLeft(lanes, bits);
    Value pointTag = add(shiftLeft(keys, bits), add(lanes, splat(lanes, 1)));
    Value initial = t.reshapeTile(seed, {width});
    Value point = b.create<arith::ExtUIOp>(loc, initial.getType(), valid);
    Value input = b.create<iblock::TileCat>(loc, wide64, pack(seedTag, initial),
                                          pack(pointTag, point));
    Value ordered = t.access.sortKeys(t, input);
    Value tags = shiftRight(ordered, 32);
    Value bin64 = shiftRight(tags, bits);
    Value bin = b.create<arith::TruncIOp>(loc, wide32, bin64);
    Value lane = b.create<arith::AndIOp>(loc, tags, splat(tags, 2 * width - 1));
    Value isSeed = cmp(arith::CmpIPredicate::eq, lane, splat(lane, 0));
    Value delta = b.create<arith::TruncIOp>(loc, wide32, ordered);
    auto scan = [&](bool reverse) -> Value {
      return b.create<iblock::TileRunSum>(loc, wide32, bin, delta, int64_t(reverse));
    };
    Value before = b.create<arith::SubIOp>(loc, scan(false), delta);
    Value values = t.select(isSeed, scan(true), before);
    // Restore the point order and collect the updated cursors in a second
    // half. Each bin has a seed even if this strip has no point with that key.
    Value positions = t.select(isSeed, add(bin64, splat(bin64, width)),
                               b.create<arith::SubIOp>(loc, lane, splat(lane, 1)));
    Value restored = t.access.sortKeys(t, pack(positions, values));
    Value narrow = b.create<arith::TruncIOp>(loc, wide32, restored);
    s.sortedTickets = b.create<iblock::TileHalf>(loc, initial.getType(), narrow, 0, width);
    Value final = b.create<iblock::TileHalf>(loc, initial.getType(), narrow, 1, width);
    Value next = t.reshapeTile(final, {1, width});
    auto *yield = op->getBlock()->getTerminator();
    rw.modifyOpInPlace(yield, [&] { yield->setOperand(0, next); });
    rw.eraseOp(op);
    return success();
  }
  StripProjection &s;
  Value carry, seed;
  PrefixCarry prefix;
};

template <typename Div> struct ShiftDivision : OpRewritePattern<Div> {
  ShiftDivision(MLIRContext *ctx, StripProjection &s)
      : OpRewritePattern<Div>(ctx, 2), s(s) {}
  LogicalResult matchAndRewrite(Div op, PatternRewriter &rw) const override {
    auto rhs = s.get(op.getRhs());
    auto lhs = s.get(op.getLhs());
    auto elem = dyn_cast<IntegerType>(op.getType());
    if (!s.memberAnchor || rhs.axis != Axis::Scalar || lhs.axis == Axis::Scalar ||
        !elem || (elem.getWidth() != 32 && elem.getWidth() != 64) ||
        !cast<scf::ForOp>(s.memberAnchor).isDefinedOutsideOfLoop(rhs.value) ||
        getConstantIntValue(rhs.value))
      return failure();
    // The divisor and its shift calculation dominate the strip. Keep them
    // out of the member loop, including any dynamic non-power-of-two case.
    auto &t = s.t;
    auto &b = t.b;
    Location loc = op.getLoc();
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(s.memberAnchor);
    auto constant = [&](int64_t i) -> Value {
      return b.create<arith::ConstantIntOp>(loc, i, elem);
    };
    Value d = rhs.value, zero = constant(0), one = constant(1);
    Value lessOne = b.create<arith::SubIOp>(loc, d, one);
    Value excess = b.create<arith::AndIOp>(loc, d, lessOne);
    Value positive = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, d, zero);
    Value single = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, excess, zero);
    Value useShift = b.create<arith::AndIOp>(loc, positive, single);
    Value x = d, shift = zero;
    for (unsigned step = elem.getWidth() / 2; step; step /= 2) {
      Value high = b.create<arith::ShRUIOp>(loc, x, constant(step));
      Value nonzero = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, high, zero);
      x = t.select(nonzero, high, x);
      shift = b.create<arith::AddIOp>(loc, shift, t.select(nonzero, constant(step), zero));
    }
    s.setInsertionPoint(op);
    SmallVector<Fragment> operands{lhs, rhs};
    Axis axis = s.lift(op.getResult(), operands);
    Value numerator = s.expand(operands.front(), axis);
    Type result = numerator.getType();
    auto test = b.create<scf::IfOp>(loc, result, useShift, true);
    b.setInsertionPointToStart(test.thenBlock());
    if constexpr (std::is_same_v<Div, arith::DivSIOp>) {
      Value negative = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                               numerator, t.like(zero, result));
      numerator = b.create<arith::AddIOp>(
          loc, numerator, t.select(negative, t.like(lessOne, result), t.like(zero, result)));
    }
    Value quotient = b.create<arith::ShRSIOp>(loc, numerator, t.like(shift, result));
    b.create<scf::YieldOp>(loc, quotient);
    b.setInsertionPointToStart(test.elseBlock());
    Value regular = b.create<Div>(loc, s.expand(operands.front(), axis),
                                   t.like(d, result));
    b.create<scf::YieldOp>(loc, regular);
    s.replace(op, test.getResult(0), axis, rw);
    return success();
  }
  StripProjection &s;
};
} // namespace

void populateSortedPrefix(RewritePatternSet &patterns, StripProjection &s,
                          Value carry, Value seed, PrefixCarry prefix) {
  if (s.sortedPrefix)
    patterns.add<SortPrefix>(patterns.getContext(), s, carry, seed, prefix);
}

void useNativeHistograms(scf::ForOp loop) {
  RewritePatternSet patterns(loop.getContext());
  patterns.add<NativeHistogram>(loop.getContext());
  walkAndApplyPatterns(loop, FrozenRewritePatternSet(std::move(patterns)));
}

void populateShiftDivision(RewritePatternSet &patterns, StripProjection &s) {
  if (s.memberAnchor)
    patterns.add<ShiftDivision<arith::DivSIOp>, ShiftDivision<arith::FloorDivSIOp>>(
        patterns.getContext(), s);
}
} // namespace intentdsl::block
