#include "StripProjection.h"
#include "OwnerConversion.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include <limits>

#define GET_OP_CLASSES
#include "intentdsl/levels/algorithm/kir/Ops.h.inc"

namespace intentdsl::block {
namespace {
struct Choice {
  Value condition, take, keep;
};

Choice choice(Value value) {
  if (auto select = value.getDefiningOp<arith::SelectOp>())
    return {select.getCondition(), select.getTrueValue(), select.getFalseValue()};
  if (auto branch = value.getDefiningOp<scf::IfOp>();
      branch && !branch.getElseRegion().empty()) {
    unsigned result = cast<OpResult>(value).getResultNumber();
    return {branch.getCondition(), branch.thenYield().getOperand(result),
            branch.elseYield().getOperand(result)};
  }
  return {};
}

Value withoutWidening(Value value) {
  if (auto ext = value.getDefiningOp<arith::ExtFOp>())
    return ext.getIn();
  return value;
}

bool indexComparison(Value condition, arith::CmpIPredicate predicate,
                     Value lhs, Value rhs, StringRef mapOpcode) {
  if (auto cmp = condition.getDefiningOp<arith::CmpIOp>())
    return cmp.getPredicate() == predicate && cmp.getLhs() == lhs &&
           (rhs ? cmp.getRhs() == rhs : getConstantIntValue(cmp.getRhs()) == 0);
  auto map = condition.getDefiningOp<kir::Map>();
  return map && map.getOpcode() == mapOpcode && map->getNumOperands() == 2 &&
         map->getOperand(0) == lhs &&
         (rhs ? map->getOperand(1) == rhs
              : getConstantIntValue(map->getOperand(1)) == 0);
}

bool comparesValues(arith::CmpFOp cmp, Value lhs, Value rhs) {
  return cmp && withoutWidening(cmp.getLhs()) == lhs &&
         withoutWidening(cmp.getRhs()) == rhs;
}

bool emptyIndex(Value value) {
  if (auto constant = getConstantIntValue(value))
    return *constant == -1;
  if (auto map = value.getDefiningOp<kir::Map>();
      map && map.getOpcode() == "negate" && map->getNumOperands() == 1)
    return getConstantIntValue(map->getOperand(0)) == 1;
  auto sub = value.getDefiningOp<arith::SubIOp>();
  return sub && getConstantIntValue(sub.getLhs()) == 0 &&
         getConstantIntValue(sub.getRhs()) == 1;
}

// The outgoing candidate must be the item that did not win this slot.
bool displaced(Value next, Value condition, Value old, Value candidate) {
  auto c = choice(next);
  return c.condition == condition && c.take == old && c.keep == candidate;
}
} // namespace

std::optional<SelectionOrder> analyzeSelectionOrder(scf::ForOp loop) {
  auto n = getConstantIntValue(loop.getUpperBound());
  unsigned k = loop.getNumRegionIterArgs() / 2;
  if (!n || *n < 1 || *n > INT32_MAX || !k || k > 16 ||
      loop.getNumRegionIterArgs() != 2 * k ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1)
    return {};
  auto args = loop.getRegionIterArgs();
  auto yielded = loop.getBody()->getTerminator()->getOperands();
  Value candidate = choice(yielded.front()).take;
  Value index = choice(yielded[k]).take;
  if (!candidate || !index || !index.getType().isInteger(32) ||
      !(candidate.getType().isF32() || candidate.getType().isF16() ||
        candidate.getType().isBF16()))
    return {};
  if (auto cast = index.getDefiningOp<arith::IndexCastOp>()) {
    if (cast.getIn() != loop.getInductionVar())
      return {};
  } else {
    auto map = index.getDefiningOp<kir::Map>();
    if (!map || map.getOpcode() != "cast" || map->getNumOperands() != 1 ||
        map->getOperand(0) != loop.getInductionVar())
      return {};
  }

  using IP = arith::CmpIPredicate;
  using FP = arith::CmpFPredicate;
  SelectionOrder result{k, candidate, {}, false, false};
  for (unsigned slot = 0; slot < k; ++slot) {
    auto value = choice(yielded[slot]), position = choice(yielded[k + slot]);
    Value old = args[slot], oldIndex = args[k + slot];
    if (!value.condition || value.condition != position.condition ||
        value.take != candidate || position.take != index ||
        value.keep != old || position.keep != oldIndex ||
        old.getType() != result.candidate.getType() ||
        !oldIndex.getType().isInteger(32) || !emptyIndex(loop.getInitArgs()[k + slot]))
      return {};

    // Live candidate wins an empty slot or wins the lexicographic comparison.
    auto live = value.condition.getDefiningOp<arith::AndIOp>();
    auto win = live ? live.getRhs().getDefiningOp<arith::OrIOp>() : arith::OrIOp();
    auto greaterOrEmpty =
        win ? win.getLhs().getDefiningOp<arith::OrIOp>() : arith::OrIOp();
    auto tie = win ? win.getRhs().getDefiningOp<arith::AndIOp>() : arith::AndIOp();
    if (!greaterOrEmpty || !tie ||
        !indexComparison(live.getLhs(), IP::sge, index, {}, "ge") ||
        !indexComparison(greaterOrEmpty.getLhs(), IP::slt, oldIndex, {}, "lt") ||
        !indexComparison(tie.getRhs(), IP::slt, index, oldIndex, "lt"))
      return {};
    auto strict = greaterOrEmpty.getRhs().getDefiningOp<arith::CmpFOp>();
    auto equal = tie.getLhs().getDefiningOp<arith::CmpFOp>();
    if (!comparesValues(strict, candidate, old) ||
        !comparesValues(equal, candidate, old) || equal.getPredicate() != FP::OEQ ||
        (strict.getPredicate() != FP::OGT && strict.getPredicate() != FP::OLT))
      return {};
    bool descending = strict.getPredicate() == FP::OGT;
    if (slot && result.descending != descending)
      return {};
    result.descending = descending;
    auto nnan = arith::FastMathFlags::nnan;
    result.replayUnordered |= !bitEnumContainsAll(strict.getFastmath(), nnan) ||
                              !bitEnumContainsAll(equal.getFastmath(), nnan);
    if (slot + 1 < k) {
      Value next = choice(yielded[slot + 1]).take;
      Value nextIndex = choice(yielded[k + slot + 1]).take;
      if (!next || !nextIndex ||
          !displaced(next, value.condition, old, candidate) ||
          !displaced(nextIndex, value.condition, oldIndex, index))
        return {};
      candidate = next;
      index = nextIndex;
    }
  }

  auto effects = getEffectsRecursively(loop);
  if (!effects || !llvm::all_of(*effects, [](const auto &effect) {
        return isa<MemoryEffects::Read>(effect.getEffect());
      }))
    return {};

  // Project only the candidate's backward slice. The network and independent
  // computations have no effect on the packed key.
  BackwardSliceOptions options;
  options.inclusive = true;
  options.omitBlockArguments = true;
  options.filter = [&](Operation *op) { return op->getBlock() == loop.getBody(); };
  if (!loop.isDefinedOutsideOfLoop(result.candidate) &&
      result.candidate.getParentBlock() != loop.getBody())
    return {};
  if (llvm::is_contained(args, result.candidate))
    return {};
  SetVector<Operation *> slice;
  if (!loop.isDefinedOutsideOfLoop(result.candidate))
    getBackwardSlice(result.candidate, &slice, options);
  for (Operation *op : slice) {
    // These are the scalar values projected by StripProjection.
    if (!isa<memref::LoadOp, arith::ConstantOp>(op) &&
        !(op->hasTrait<OpTrait::Elementwise>() && isMemoryEffectFree(op) &&
          !op->getNumRegions() && op->getNumOperands() && op->getNumResults() == 1))
      return {};
    if (auto load = dyn_cast<memref::LoadOp>(op);
        load && !loop.isDefinedOutsideOfLoop(load.getMemRef()))
      return {};
    if (llvm::any_of(op->getOperands(), [&](Value value) {
          return llvm::is_contained(args, value);
        }))
      return {};
  }
  llvm::append_range(result.producers, slice);
  return result;
}

namespace {
struct PlanSelectionStrip : OpRewritePattern<scf::ForOp> {
  PlanSelectionStrip(MLIRContext *ctx, const OwnerMachine &machine)
      : OpRewritePattern(ctx), machine(machine) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    if (loop->hasAttr("block.member_strip") ||
        loop->hasAttr("block.contribution_width"))
      return failure();
    if (!analyzeSelectionOrder(loop))
      return failure();
    if (machine.parallelMembers <= 1)
      return failure();
    // Keep one row of register keys per owner in the strip. Use the
    // target's parallel member budget in warp-sized groups.
    int64_t capacity = machine.warpSize * machine.parallelMembers;
    rw.modifyOpInPlace(loop, [&] {
      loop->setAttr("block.selection_capacity", rw.getI64IntegerAttr(capacity));
    });
    return success();
  }

  const OwnerMachine &machine;
};

// A signed key packs the normalized value rank and the inverse index. Keep
// the original zero sign in the low bit, below the unique index's tie break.
struct SelectionKeys {
  OwnerTiles &t;
  bool descending;

  Value literal(int64_t n, Type type) {
    auto elem = t.elem(type);
    return t.like(t.b.create<arith::ConstantOp>(t.loc, t.b.getIntegerAttr(elem, n)),
                  type);
  }

  Value flipNegative(Value bits) {
    Value sign = t.b.create<arith::ShRSIOp>(t.loc, bits, literal(31, bits.getType()));
    Value flip = t.b.create<arith::AndIOp>(t.loc, sign,
                                         literal(INT32_MAX, bits.getType()));
    return t.b.create<arith::XOrIOp>(t.loc, bits, flip);
  }

  Value encode(Value value, Value pos) {
    auto &b = t.b;
    auto loc = t.loc;
    auto type = cast<RankedTensorType>(value.getType());
    auto i32 = type.clone(b.getI32Type());
    auto i64 = type.clone(b.getI64Type());
    Value bits = b.create<arith::BitcastOp>(loc, i32, value);
    Value sign = b.create<arith::ShRUIOp>(loc, bits, literal(31, i32));
    Value zero = literal(0, i32);
    Value isZero = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                         value, t.like(t.scalar(0), value.getType()));
    Value rank = t.select(isZero, zero, flipNegative(bits));
    if (!descending)
      rank = b.create<arith::SubIOp>(loc, zero, rank);
    Value high = b.create<arith::ExtSIOp>(loc, i64, rank);
    high = b.create<arith::ShLIOp>(loc, high, literal(32, i64));
    Value index = t.castElement(pos, b.getI32Type());
    Value inverse = b.create<arith::SubIOp>(loc, literal(INT32_MAX, i32), index);
    inverse = b.create<arith::ShLIOp>(loc, inverse, literal(1, i32));
    Value low = b.create<arith::OrIOp>(loc, inverse, sign);
    Value extended = b.create<arith::ExtUIOp>(loc, i64, low);
    return b.create<arith::OrIOp>(loc, high, extended);
  }

  std::pair<Value, Value> decode(Value key, Value seed, Value emptyIndex) {
    auto &b = t.b;
    auto loc = t.loc;
    auto i64 = cast<RankedTensorType>(key.getType());
    auto i32 = i64.clone(b.getI32Type());
    Value high = b.create<arith::ShRSIOp>(loc, key, literal(32, i64));
    Value rank = b.create<arith::TruncIOp>(loc, i32, high);
    Value low = b.create<arith::TruncIOp>(loc, i32, key);
    Value inverse = b.create<arith::ShRUIOp>(loc, low, literal(1, i32));
    Value index = b.create<arith::SubIOp>(loc, literal(INT32_MAX, i32), inverse);
    Value zero = literal(0, i32);
    auto eq = arith::CmpIPredicate::eq;
    Value isZero = b.create<arith::CmpIOp>(loc, eq, rank, zero);
    if (!descending)
      rank = b.create<arith::SubIOp>(loc, zero, rank);
    Value sign = b.create<arith::ShLIOp>(loc, low, literal(31, i32));
    Value bits = t.select(isZero, sign, flipNegative(rank));
    Value value = b.create<arith::BitcastOp>(
        loc, i64.clone(b.getF32Type()), bits);
    value = t.castElement(value, t.elem(seed.getType()));
    Value empty = b.create<arith::CmpIOp>(
        loc, eq, key, literal(std::numeric_limits<int64_t>::min(), i64));
    return {t.select(empty, seed, value), t.select(empty, emptyIndex, index)};
  }
};
} // namespace

void planSelectionStrips(Operation &scope, const OwnerMachine &machine) {
  RewritePatternSet patterns(scope.getContext());
  patterns.add<PlanSelectionStrip>(scope.getContext(), machine);
  walkAndApplyPatterns(&scope, FrozenRewritePatternSet(std::move(patterns)));
}

int64_t selectionStripWidth(scf::ForOp loop, int64_t owners) {
  auto capacity = loop->getAttrOfType<IntegerAttr>("block.selection_capacity");
  if (!capacity)
    return 0;
  auto extent = getConstantIntValue(loop.getUpperBound());
  if (!extent || *extent <= 0)
    return 0;
  int64_t width = std::min(llvm::bit_floor<uint64_t>(capacity.getInt() / owners),
                           llvm::PowerOf2Ceil(*extent));
  return width >= loop.getNumRegionIterArgs() / 2 ? width : 0;
}

PackedOwnerSelection OwnerTiles::packSelection(
    scf::ForOp source, const SelectionOrder &order,
    llvm::function_ref<Value(Value)> capture,
    Value mask, int64_t width) {
  bool version = order.replayUnordered;
  SelectionKeys keys{*this, order.descending};
  auto keyType = shaped({rows}, b.getI64Type());
  constexpr auto empty = std::numeric_limits<int64_t>::min();
  Value emptyKey = keys.literal(empty, keyType);
  SmallVector<Value> init(order.k, emptyKey);
  if (version)
    init.push_back(keys.literal(0, shaped({rows}, b.getI1Type())));
  int64_t extent = *getConstantIntValue(source.getUpperBound());
  auto tile = b.create<scf::ForOp>(loc, integer(0), integer(extent),
                                   integer(width), init);
  tile->setAttr(symbol("runtime_range"), b.getUnitAttr());
  memberStrips.push_back(tile);
  b.setInsertionPointToStart(tile.getBody());

  Value positions = stepped(tile.getInductionVar(), width);
  auto lt = arith::CmpIPredicate::slt;
  Value inside;
  if (extent % width)
    inside = b.create<arith::CmpIOp>(loc, lt, positions,
                                      like(integer(extent), positions.getType()));
  StripProjection strip{*this, capture, width, mask, inside, true};
  strip.full = exactOwners && mask == active && !inside;
  strip.placements[source.getInductionVar()] = {positions, Axis::Member};
  auto points = b.create<scf::ExecuteRegionOp>(loc, TypeRange{});
  auto *block = new Block;
  points.getRegion().push_back(block);
  b.setInsertionPointToStart(block);
  IRMapping mapping;
  for (Operation *producer : order.producers)
    b.clone(*producer, mapping);
  auto use = b.create<scf::YieldOp>(loc, mapping.lookupOrDefault(order.candidate));
  RewritePatternSet patterns(fn.getContext());
  populateStripProjection(patterns, strip);
  walkAndApplyPatterns(points, FrozenRewritePatternSet(std::move(patterns)));
  Value values = strip.expand(strip.get(use.getOperand(0)), Axis::Both);
  values = castElement(values, b.getF32Type());
  Value pos = strip.expand({positions, Axis::Member}, Axis::Both);
  Value live = strip.full ? Value() : strip.mask(Axis::Both);
  Value nextInvalid;
  if (version) {
    Value invalid = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNO,
                                            values, values);
    if (live)
      invalid = b.create<arith::AndIOp>(loc, invalid, live);
    nextInvalid = b.create<arith::OrIOp>(
        loc, tile.getRegionIterArgs().back(), reduce(invalid, "max", 1));
    Value ordered = b.create<arith::XOrIOp>(loc, invalid, keys.literal(1, invalid.getType()));
    live = live ? Value(b.create<arith::AndIOp>(loc, live, ordered)) : ordered;
  }
  Value panel = keys.encode(values, pos);
  if (live)
    panel = select(live, panel, keys.literal(empty, panel.getType()));
  SmallVector<Value> next(tile.getRegionIterArgs().take_front(order.k));
  for (unsigned i = 0; i < order.k; ++i) {
    Value winner = reduce(panel, "max", 1);
    if (i + 1 < order.k) {
      Value selected = b.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::eq, panel, broadcast(winner, panel.getType()));
      panel = select(selected, keys.literal(empty, panel.getType()), panel);
    }
    if (extent <= width) {
      next[i] = winner;
      continue;
    }
    // Earlier panel winners already precede this one in the combined list.
    for (unsigned j = i; j < order.k; ++j) {
      Value old = next[j];
      next[j] = b.create<arith::MaxSIOp>(loc, old, winner);
      if (j + 1 < order.k)
        winner = b.create<arith::MinSIOp>(loc, old, winner);
    }
  }
  if (version)
    next.push_back(nextInvalid);
  IRRewriter rw(b);
  rw.eraseOp(use);
  rw.inlineBlockBefore(block, points);
  rw.eraseOp(points);
  b.setInsertionPointToEnd(tile.getBody());
  b.create<scf::YieldOp>(loc, next);
  b.setInsertionPointAfter(tile);

  SmallVector<Value> results(source.getNumResults());
  for (unsigned i = 0; i < order.k; ++i) {
    Value seed = broadcast(capture(source.getInitArgs()[i]), lifted(source.getResult(i)));
    unsigned index = i + order.k;
    Value emptyIndex = broadcast(capture(source.getInitArgs()[index]),
                                 lifted(source.getResult(index)));
    auto [value, pos] = keys.decode(tile.getResult(i), seed, emptyIndex);
    results[i] = value;
    results[index] = pos;
  }
  return PackedOwnerSelection{std::move(results),
                              version ? tile.getResults().back() : Value()};
}


namespace {
struct ConvertSelection : OpConversionPattern<scf::ForOp> {
  ConvertSelection(MLIRContext *ctx, OwnerConversion &c)
      : OpConversionPattern(ctx, /*benefit=*/3), c(c) {}

  LogicalResult matchAndRewrite(scf::ForOp source, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto &t = c.tiles;
    auto width = selectionStripWidth(source, t.rows);
    auto plan = c.selections.find(source);
    if (!width || plan == c.selections.end())
      return failure();
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(source);
    auto capture = [&](Value value) { return rw.getRemappedValue(value); };
    auto packed = t.packSelection(source, plan->second, capture, t.active, width);
    if (!packed.unordered) {
      rw.replaceOp(source, packed.values);
      return success();
    }

    Location loc = source.getLoc();
    Value any = t.reduce(packed.unordered, "max", 0);
    auto types = ValueRange(packed.values).getTypes();
    auto replay = rw.create<scf::IfOp>(loc, types, any, true);
    rw.setInsertionPointToStart(replay.thenBlock());
    auto slow = convertOwnerForRegion(c, source, adaptor, types, rw);
    rw.setInsertionPointAfter(slow);
    t.b.setInsertionPointAfter(slow);
    SmallVector<Value> results;
    for (auto [serial, fast] : llvm::zip_equal(slow.getResults(), packed.values))
      results.push_back(t.rows == 1 ? serial : t.select(packed.unordered, serial, fast));
    rw.create<scf::YieldOp>(loc, results);
    rw.setInsertionPointToStart(replay.elseBlock());
    rw.create<scf::YieldOp>(loc, packed.values);
    rw.replaceOp(source, replay.getResults());
    return success();
  }
  OwnerConversion &c;
};
} // namespace

void populateOwnerSelectionConversion(RewritePatternSet &patterns,
                                      OwnerConversion &conversion) {
  patterns.add<ConvertSelection>(patterns.getContext(), conversion);
}
} // namespace intentdsl::block
