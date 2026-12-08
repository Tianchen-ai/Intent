#include "StripPrefix.h"
#include "IndexedCarries.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block {
namespace {
DenseSet<Operation *> termDependencies(Value term, Block &points) {
  DenseSet<Operation *> operations;
  SmallVector<Value> work{term};
  while (!work.empty()) {
    auto *op = work.pop_back_val().getDefiningOp();
    if (!op || op->getBlock() != &points || !operations.insert(op).second)
      continue;
    llvm::append_range(work, op->getOperands());
  }
  return operations;
}
} // namespace

std::optional<PrefixCarry> matchPrefixCarry(scf::ForOp loop) {
  if (loop.getNumRegionIterArgs() != 1)
    return std::nullopt;
  Value carry = loop.getRegionIterArgs().front();
  auto *yield = loop.getBody()->getTerminator();
  Value next = yield->getOperand(0);
  auto *combine = next.getDefiningOp();
  if (!combine || combine->getBlock() != loop.getBody() ||
      !isReorderableSum(combine, loop))
    return std::nullopt;
  unsigned carried = combine->getOperand(0) == carry ? 0 : 1;
  Value term = combine->getOperand(1 - carried);
  if (combine->getOperand(carried) != carry || term == carry)
    return std::nullopt;
  bool indexed = indexedCarryExtent(loop);
  if (!indexed && !carry.getType().isInteger(32) && !carry.getType().isF32())
    return std::nullopt;
  auto dependencies = termDependencies(term, *loop.getBody());
  auto observed = [&](Value value, Operation *normal) -> std::optional<bool> {
    bool result = false;
    for (Operation *user : value.getUsers()) {
      if (user == normal)
        continue;
      if (user->getBlock() != loop.getBody() || dependencies.contains(user))
        return std::nullopt;
      if (indexed) {
        auto extract = dyn_cast<tensor::ExtractOp>(user);
        if (!extract || extract.getTensor() != value ||
            extract.getIndices().size() != 1)
          return std::nullopt;
      }
      result = true;
    }
    return result;
  };
  auto old = observed(carry, combine), updated = observed(next, yield);
  if (!old || !updated || (!*old && !*updated))
    return std::nullopt;
  return PrefixCarry{combine, term, *old, *updated};
}

void stagePrefixPoints(scf::ForOp loop, PrefixCarry prefix) {
  // A prefix depends on the full strip of contributions. The planner has
  // established that moving the contribution reads across publications is safe.
  auto &points = *loop.getBody();
  auto dependencies = termDependencies(prefix.term, points);
  auto *first = &points.front();
  for (Operation &op : llvm::make_early_inc_range(points.without_terminator())) {
    if (!dependencies.contains(&op))
      continue;
    if (&op == first)
      first = first->getNextNode();
    else
      op.moveBefore(first);
  }
  if (prefix.combine != first)
    prefix.combine->moveBefore(first);
}

namespace {
struct ProjectPrefix : RewritePattern {
  ProjectPrefix(MLIRContext *ctx, StripProjection &strip, Value carry,
                Value seed, PrefixCarry prefix)
      : RewritePattern(MatchAnyOpTypeTag(), 3, ctx), s(strip),
        carry(carry), seed(seed), prefix(prefix) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rw) const override {
    if (op != prefix.combine)
      return failure();
    auto &t = s.t;
    auto loc = op->getLoc();
    OpBuilder::InsertionGuard guard(t.b);
    s.setInsertionPoint(op);
    Value term = s.expand(s.get(op->getOperand(op->getOperand(0) == carry ? 1 : 0)),
                          Axis::Member, s.memberPayload);
    if (!s.memberPayload)
      term = t.reshapeTile(term, {1, s.width});
    auto add = [&](Value a, Value b) -> Value {
      if (auto fp = dyn_cast<arith::AddFOp>(op))
        return t.b.create<arith::AddFOp>(loc, a, b, fp.getFastmath());
      return t.b.create<arith::AddIOp>(loc, a, b);
    };
    if (s.inside) {
      Value live = t.broadcast(s.inside, cast<RankedTensorType>(term.getType())
                                            .clone(t.b.getI1Type()), 1);
      auto neutral = *arith::getNeutralElement(op);
      if (auto splat = dyn_cast<SplatElementsAttr>(neutral))
        neutral = splat.getSplatValue<TypedAttr>();
      Value zero = t.b.create<arith::ConstantOp>(loc, neutral);
      term = t.select(live, term, t.like(zero, term.getType()));
    }
    Value initial = s.memberPayload
                        ? t.reshapeTile(seed, {s.memberPayload})
                        : seed;
    Value acc = t.broadcast(initial, term.getType(), 0);
    Value inclusive = t.b.create<iblock::Dialect_ScanSum>(loc, term.getType(), term);
    auto fragment = [&](Value tile) {
      return s.memberPayload ? tile : t.reshapeTile(tile, {s.width});
    };
    if (prefix.observesOld) {
      Value exclusive;
      if (auto fp = dyn_cast<arith::AddFOp>(op))
        exclusive = t.b.create<arith::SubFOp>(loc, inclusive, term,
                                              fp.getFastmath());
      else
        exclusive = t.b.create<arith::SubIOp>(loc, inclusive, term);
      s.placements[carry] = {fragment(add(acc, exclusive)), Axis::Member};
    }
    Value sum = t.reduce(term, "sum", 1);
    if (s.memberPayload)
      sum = t.reshapeTile(sum, {1, s.memberPayload});
    Value next = add(seed, sum);
    auto yield = cast<scf::YieldOp>(op->getBlock()->getTerminator());
    rw.modifyOpInPlace(yield, [&] { yield->setOperand(0, next); });
    if (prefix.observesNext)
      s.replace(op, fragment(add(acc, inclusive)), Axis::Member, rw);
    else
      rw.eraseOp(op);
    return success();
  }

  StripProjection &s;
  Value carry, seed;
  PrefixCarry prefix;
};

struct ProjectPrefixExtract : OpRewritePattern<tensor::ExtractOp> {
  ProjectPrefixExtract(MLIRContext *ctx, StripProjection &strip)
      : OpRewritePattern(ctx), s(strip) {}
  LogicalResult matchAndRewrite(tensor::ExtractOp op,
                                PatternRewriter &rw) const override {
    if (s.sortedTickets) {
      s.replace(op, s.sortedTickets, Axis::Member, rw);
      return success();
    }
    auto it = s.placements.find(op.getTensor());
    if (it == s.placements.end() || !s.memberPayload)
      return failure();
    auto &t = s.t;
    OpBuilder::InsertionGuard guard(t.b);
    s.setInsertionPoint(op);
    Value tile = it->second.value;
    auto type = cast<RankedTensorType>(tile.getType());
    Value key = s.expand(s.uniform(s.get(op.getIndices().front())), Axis::Member);
    auto indices = type.clone(t.b.getI64Type());
    Value axis = t.broadcast(t.lanes(s.memberPayload), indices, 0);
    Value hit = t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::eq, axis,
                                          t.broadcast(t.widen(key), indices, 1));
    Type elem = type.getElementType();
    auto bitsType = type.clone(t.b.getI32Type());
    Value bits = elem.isF32() ? Value(t.b.create<arith::BitcastOp>(t.loc, bitsType, tile))
                              : tile;
    Value zero = t.b.create<arith::ConstantIntOp>(t.loc, 0, 32);
    Value selected = t.reduce(t.select(hit, bits, t.like(zero, bitsType)), "sum", 0);
    if (elem.isF32())
      selected = t.b.create<arith::BitcastOp>(t.loc, t.shaped({s.width}, elem),
                                             selected);
    s.replace(op, selected, Axis::Member, rw);
    return success();
  }
  StripProjection &s;
};
} // namespace

void populateStripPrefixes(RewritePatternSet &patterns, StripProjection &s,
                           Value carry, Value seed, PrefixCarry prefix) {
  auto *ctx = patterns.getContext();
  patterns.add<ProjectPrefix>(ctx, s, carry, seed, prefix);
  patterns.add<ProjectPrefixExtract>(ctx, s);
  populateSortedPrefix(patterns, s, carry, seed, prefix);
}
} // namespace intentdsl::block
