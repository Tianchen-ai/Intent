#include "StripPrefix.h"
#include "GroupReads.h"
#include "IndexedCarries.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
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

void stagePrefixPoints(scf::ForOp loop, PrefixCarry prefix, Value carriedView,
                       bool hoistExtraReads) {
  // A prefix depends on the full strip of contributions. The planner has
  // established that moving the contribution reads across publications is safe.
  auto &points = *loop.getBody();
  auto dependencies = termDependencies(prefix.term, points);
  auto fn = loop->getParentOfType<func::FuncOp>();
  Value carry = loop.getRegionIterArgs().front();
  if (!hoistExtraReads) {
    bool sharedWithContinuation =
        llvm::any_of(dependencies, [&](Operation *dep) {
          return llvm::any_of(dep->getUsers(), [&](Operation *user) {
            return user != prefix.combine && !dependencies.contains(user);
          });
        });
    if (sharedWithContinuation) {
      SmallVector<Operation *> orderedDeps;
      for (Operation &op : points.without_terminator())
        if (dependencies.contains(&op))
          orderedDeps.push_back(&op);
      OpBuilder cloner(&points, points.begin());
      IRMapping cloned;
      for (Operation *dep : orderedDeps)
        cloner.clone(*dep, cloned);
      unsigned termIdx = prefix.combine->getOperand(0) == carry ? 1 : 0;
      prefix.combine->setOperand(termIdx, cloned.lookupOrDefault(prefix.term));
      prefix.combine->moveBefore(&*cloner.getInsertionPoint());
      return;
    }
  }
  // Move a read with its address slice only if the slice is independent of
  // both the recurrence and any writes, including a materialized carry.
  if (hoistExtraReads)
    for (auto load : points.getOps<memref::LoadOp>()) {
      auto inputs = termDependencies(load.getResult(), points);
      auto independent = [&](Operation *op) {
        if (op == prefix.combine || llvm::is_contained(op->getOperands(), carry))
          return false;
        if (auto read = dyn_cast<memref::LoadOp>(op)) {
          Value view = read.getMemRef();
          return readOnlyInLoop(view, loop) &&
                 (!carriedView || orderedViewsDisjoint(fn, nullptr, view, carriedView));
        }
        return !op->getNumRegions() && isMemoryEffectFree(op);
      };
      if (llvm::all_of(inputs, independent))
        dependencies.insert(inputs.begin(), inputs.end());
    }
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
bool canGatherPrefix(StripProjection &s, tensor::ExtractOp op) {
  return s.t.access.nativeTileGather && s.memberPayload > 0 &&
         s.memberPayload <= INT32_MAX && op->hasAttrOfType<UnitAttr>(inBoundsPrefixKey);
}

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
    bool pairwise = s.indexedPrefix == IndexedPrefix::Pairwise || s.memoryPrefix;
    if (pairwise) {
      // The planner matched select(key == bin, delta, 0). Pull its key and
      // delta back out of the broadcasts before masking the carry reduction.
      auto select = term.getDefiningOp<arith::SelectOp>();
      auto same = select.getCondition().getDefiningOp<arith::CmpIOp>();
      auto member = [&](Value v) {
        auto splat = v.getDefiningOp<iblock::TileBroadcast>();
        assert(splat && (splat.getAxis() == -1 || splat.getAxis() == 1));
        return s.expand({splat.getValue(),
                         splat.getAxis() < 0 ? Axis::Scalar : Axis::Member},
                        Axis::Member);
      };
      s.prefixKeys = member(same.getLhs());
      s.prefixDeltas = member(select.getTrueValue());
    }
    if (s.memoryPrefix) {
      auto *yield = op->getBlock()->getTerminator();
      rw.modifyOpInPlace(yield, [&] { yield->setOperands(ValueRange()); });
      rw.eraseOp(op);
      return success();
    }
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
    auto yieldNext = [&](Value next) {
      auto yield = cast<scf::YieldOp>(op->getBlock()->getTerminator());
      rw.modifyOpInPlace(yield, [&] { yield->setOperand(0, next); });
    };
    if (pairwise) {
      Value sum = t.reduce(term, "sum", 1);
      s.prefixNext = add(seed, sum);
      yieldNext(s.prefixNext);
      if (prefix.observesNext)
        s.replace(op, s.prefixNext, Axis::Owner, rw);
      else
        rw.eraseOp(op);
      return success();
    }
    Value acc = t.broadcast(seed, term.getType(), 0);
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
    Value next = add(seed, sum);
    yieldNext(next);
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

struct ProjectPairwisePrefixExtract : OpRewritePattern<tensor::ExtractOp> {
  ProjectPairwisePrefixExtract(MLIRContext *ctx, StripProjection &s,
                               Value carry, Value seed, PrefixCarry prefix)
      : OpRewritePattern(ctx, 2), s(s), carry(carry), seed(seed) {
    identity = *arith::getNeutralElement(prefix.combine);
    if (auto splat = dyn_cast<SplatElementsAttr>(identity))
      identity = splat.getSplatValue<TypedAttr>();
    if (auto fp = dyn_cast<arith::AddFOp>(prefix.combine))
      fastmath = fp.getFastmath();
  }
  LogicalResult matchAndRewrite(tensor::ExtractOp op,
                                PatternRewriter &rw) const override {
    bool exclusive = op.getTensor() == carry;
    if (!exclusive && op.getTensor() != s.prefixNext)
      return failure();
    if (s.memoryPrefix && s.prefixTicket) {
      s.replace(op, s.prefixTicket, Axis::Member, rw);
      return success();
    }
    auto &t = s.t;
    auto &b = t.b;
    OpBuilder::InsertionGuard guard(b);
    s.setInsertionPoint(op);
    auto cmp = [&](arith::CmpIPredicate pred, Value lhs, Value rhs) -> Value {
      return b.create<arith::CmpIOp>(t.loc, pred, lhs, rhs);
    };
    Value key = s.expand(s.uniform(s.get(op.getIndices().front())), Axis::Member);
    Type elem = op.getType();
    Type keyType = s.memberPayload <= INT32_MAX ? b.getI32Type() : b.getI64Type();
    Value query = t.castElement(key, keyType);
    Value start;
    if (s.memoryPrefix) {
      auto slice = cast<kir::OwnerSlice>(s.memoryPrefix);
      SmallVector<Value> coords;
      for (Value index : slice.getOwnerIndices())
        coords.push_back(t.widen(s.uniform(s.get(index)).value));
      coords.insert(coords.begin() + slice.getMemberAxis(), t.widen(query));
      SmallVector<int64_t> axes(coords.size(), -1);
      axes[slice.getMemberAxis()] = 0;
      Value view = slice.getOwnerView();
      s.prefixAddress = t.address(view, coords, axes);
      Value mask = t.exactOwners && s.active == t.active ? s.inside : s.mask(Axis::Member);
      start = t.read(view, s.prefixAddress, mask);
    } else if (canGatherPrefix(s, op)) {
      start = t.tileGather(seed, query, 0);
    } else {
      // Keep the selected bins contiguous so the lookup reduces a row.
      auto keys = RankedTensorType::get({s.width, s.memberPayload}, keyType);
      Value bins = t.castElement(t.lanes(s.memberPayload), keyType);
      Value match = cmp(arith::CmpIPredicate::eq,
                        t.broadcast(bins, keys, 1),
                        t.broadcast(query, keys, 0));
      // Reducing the selected bits preserves the exact seed, including -0.
      Value initial = seed;
      if (elem.isF32())
        initial = b.create<arith::BitcastOp>(
            t.loc, t.shaped({s.memberPayload}, b.getI32Type()), seed);
      Value seeds = t.broadcast(initial, keys.clone(b.getI32Type()), 1);
      Value empty = b.create<arith::ConstantIntOp>(t.loc, 0, 32);
      start = t.reduce(t.select(match, seeds, t.like(empty, seeds.getType())),
                       "sum", 1);
      if (elem.isF32())
        start = b.create<arith::BitcastOp>(t.loc, t.shaped({s.width}, elem), start);
    }
    auto matrix = [&](Type type) { return t.shaped({s.width, s.width}, type); };
    // Positions are local to this strip. Indexed carries refer to a bounded
    // slice, so its valid keys also fit when the payload fits in i32.
    Value lanes = t.castElement(t.lanes(s.width), b.getI32Type());
    Type positions = matrix(b.getI32Type());
    // Row i observes key_i. Column j contributes iff its key matches and
    // it precedes i (or equals i for an inclusive observation).
    Value precedes = cmp(exclusive ? arith::CmpIPredicate::sgt
                                   : arith::CmpIPredicate::sge,
                         t.broadcast(lanes, positions, 0),
                         t.broadcast(lanes, positions, 1));
    Type pairs = matrix(keyType);
    Value updates = t.castElement(s.prefixKeys, keyType);
    Value same = cmp(arith::CmpIPredicate::eq, t.broadcast(query, pairs, 0),
                     t.broadcast(updates, pairs, 1));
    if (s.inside)
      same = b.create<arith::AndIOp>(
          t.loc, same, t.broadcast(s.inside, matrix(b.getI1Type()), 1));
    Value valid = b.create<arith::AndIOp>(t.loc, precedes, same);
    Value zero = b.create<arith::ConstantOp>(t.loc, identity);
    Value contributions;
    Value delta = s.prefixDeltas;
    while (auto broadcast = delta.getDefiningOp<iblock::TileBroadcast>())
      delta = broadcast.getValue();
    if (elem.isInteger(32) && matchPattern(delta, m_One())) {
      contributions = b.create<arith::ExtUIOp>(t.loc, matrix(elem), valid);
    } else {
      delta = t.broadcast(s.prefixDeltas, matrix(elem), 1);
      contributions = t.select(valid, delta, t.like(zero, delta.getType()));
    }
    Value rank = t.reduce(contributions, "sum", 1);
    Value ticket = elem.isF32()
                       ? Value(b.create<arith::AddFOp>(t.loc, start, rank, fastmath))
                       : Value(b.create<arith::AddIOp>(t.loc, start, rank));
    if (s.memoryPrefix) {
      Value matches = b.create<arith::ExtUIOp>(t.loc, matrix(elem), same);
      Value count = t.reduce(matches, "sum", 1);
      s.prefixFinal = b.create<arith::AddIOp>(t.loc, start, count);
      s.prefixLeader = cmp(arith::CmpIPredicate::eq, rank, t.like(zero, rank.getType()));
      s.prefixTicket = ticket;
    }
    s.replace(op, ticket, Axis::Member, rw);
    return success();
  }
  StripProjection &s;
  Value carry, seed;
  TypedAttr identity;
  arith::FastMathFlags fastmath = arith::FastMathFlags::none;
};

struct ProjectNativePrefixExtract : OpRewritePattern<tensor::ExtractOp> {
  ProjectNativePrefixExtract(MLIRContext *ctx, StripProjection &s)
      : OpRewritePattern(ctx, 2), s(s) {}
  LogicalResult matchAndRewrite(tensor::ExtractOp op,
                                PatternRewriter &rw) const override {
    auto it = s.placements.find(op.getTensor());
    if (s.sortedTickets || !canGatherPrefix(s, op) ||
        it == s.placements.end() || it->second.axis != Axis::Member)
      return failure();
    auto &t = s.t;
    OpBuilder::InsertionGuard guard(t.b);
    s.setInsertionPoint(op);
    Value key = s.expand(s.uniform(s.get(op.getIndices().front())), Axis::Member);
    Value indices = t.reshapeTile(t.castElement(key, t.b.getI32Type()), {1, s.width});
    Value value = t.tileGather(it->second.value, indices, 0);
    s.replace(op, t.reshapeTile(value, {s.width}), Axis::Member, rw);
    return success();
  }
  StripProjection &s;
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

void writeMemoryPrefix(StripProjection &s) {
  auto &t = s.t;
  Value live = t.exactOwners && s.active == t.active ? s.inside : s.mask(Axis::Member);
  Value leaders = s.prefixLeader;
  if (live)
    leaders = t.b.create<arith::AndIOp>(t.loc, leaders, live);
  // Rank zero designates one writer per bin. On ordered tile memory the
  // following strip's gather observes this publication through the loop token.
  t.write(cast<kir::OwnerSlice>(s.memoryPrefix).getOwnerView(),
          s.prefixAddress, s.prefixFinal, leaders);
}

void populateStripPrefixes(RewritePatternSet &patterns, StripProjection &s,
                           Value carry, Value seed, PrefixCarry prefix) {
  auto *ctx = patterns.getContext();
  patterns.add<ProjectPrefix>(ctx, s, carry, seed, prefix);
  if (s.indexedPrefix == IndexedPrefix::Pairwise ||
      s.indexedPrefix == IndexedPrefix::Memory)
    patterns.add<ProjectPairwisePrefixExtract>(ctx, s, carry, seed, prefix);
  else {
    if (s.t.access.nativeTileGather)
      patterns.add<ProjectNativePrefixExtract>(ctx, s);
    patterns.add<ProjectPrefixExtract>(ctx, s);
  }
  populateSortedPrefix(patterns, s, carry, seed, prefix);
}
} // namespace intentdsl::block
