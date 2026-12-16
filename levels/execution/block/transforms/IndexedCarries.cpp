#include "IndexedCarries.h"
#include "StripPrefix.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "intentdsl/levels/execution/block/ir/PanelBounds.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block {
using namespace mlir;

int64_t indexAxisExtent(arith::ConstantOp op) {
  auto labels = dyn_cast<DenseIntElementsAttr>(op.getValue());
  if (!labels || !labels.getElementType().isIndex() || labels.getType().getRank() != 1)
    return 0;
  for (auto [i, label] : llvm::enumerate(labels.getValues<APInt>()))
    if (label != i)
      return 0;
  return labels.getNumElements();
}

tensor::InsertOp indexedMemberUpdate(scf::ForOp loop) {
  if (loop.getNumRegionIterArgs() != 1 ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1)
    return {};
  Value carry = loop.getRegionIterArgs().front();
  auto type = dyn_cast<RankedTensorType>(carry.getType());
  if (!type || type.getRank() != 1 || !type.hasStaticShape() ||
      getConstantIntValue(loop.getUpperBound()) != type.getDimSize(0))
    return {};
  auto put = loop.getBody()->getTerminator()->getOperand(0)
                 .getDefiningOp<tensor::InsertOp>();
  if (!put || put.getDest() != carry || put->getBlock() != loop.getBody() ||
      !put->hasOneUse() || put.getIndices() != ValueRange{loop.getInductionVar()})
    return {};
  for (Operation *user : carry.getUsers()) {
    if (user == put)
      continue;
    auto read = dyn_cast<tensor::ExtractOp>(user);
    if (!read || read->getBlock() != loop.getBody() ||
        read.getIndices() != put.getIndices())
      return {};
  }
  return put;
}

int64_t indexedCarryExtent(scf::ForOp loop) {
  if (loop.getNumRegionIterArgs() != 1)
    return 0;
  Value seed = loop.getInitArgs().front();
  auto slice = seed.getDefiningOp<kir::OwnerSlice>();
  auto type = dyn_cast<RankedTensorType>(seed.getType());
  if (!type || !type.hasStaticShape())
    return 0;
  auto zero = seed.getDefiningOp<kir::OwnerLaneSplat>();
  bool counters = zero && type.getElementType().isInteger(32) &&
                  matchPattern(zero.getSplatValue(), m_Zero());
  if ((!slice || slice.getStoredMember()) && !counters)
    return 0;
  return llvm::PowerOf2Ceil(type.getDimSize(0));
}

// Native strides also have to make distinct logical cells distinct in memory.
// The owner verifier already establishes who owns each logical coordinate.
static bool injectiveLayout(func::FuncOp fn, BlockArgument view,
                            const CallFacts *facts) {
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                    "block.shape");
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(),
                                                      "block.strides");
  SmallVector<int64_t> shapeValues, strideValues;
  if (shape && strides) {
    llvm::append_range(shapeValues, shape.asArrayRef());
    llvm::append_range(strideValues, strides.asArrayRef());
  } else if (facts && view.getArgNumber() < facts->arguments.size()) {
    auto *desc = facts->arguments[view.getArgNumber()].getAsObject();
    if (desc && desc->getArray("shape") && desc->getArray("strides")) {
      for (const auto &dim : *desc->getArray("shape"))
        shapeValues.push_back(dim.getAsInteger().value_or(0));
      for (const auto &stride : *desc->getArray("strides"))
        strideValues.push_back(stride.getAsInteger().value_or(-1));
    }
  }
  auto type = cast<MemRefType>(view.getType());
  if (shapeValues.size() != unsigned(type.getRank()) ||
      shapeValues.size() != strideValues.size())
    return type.getLayout().isIdentity();
  SmallVector<std::pair<int64_t, int64_t>> dimensions;
  for (auto [extent, stride] : llvm::zip_equal(shapeValues, strideValues)) {
    if (extent <= 0 || stride < 0)
      return false;
    if (extent > 1)
      dimensions.emplace_back(stride, extent);
  }
  llvm::sort(dimensions);
  __int128 span = 1;
  for (auto [stride, extent] : dimensions) {
    if (stride < span)
      return false;
    span += __int128(stride) * (extent - 1);
  }
  return true;
}

bool injectiveSliceLayout(func::FuncOp fn, BlockArgument view,
                          const CallFacts *facts) {
  return injectiveLayout(fn, view, facts);
}

namespace {
// Move the contribution of a publication to every future consumer. The
// expanded carry gives each consumer its own accumulator across publications.
struct ExpandRecurrenceCarry : OpRewritePattern<scf::ForOp> {
  ExpandRecurrenceCarry(MLIRContext *ctx, Operation &space,
                        const CallFacts &facts, const OwnerMachine &machine)
      : OpRewritePattern(ctx), space(space), facts(facts),
        machine(machine) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    auto fn = loop->getParentOfType<func::FuncOp>();
    auto extent = orderedStaticLoopExtent(loop, fn, &facts);
    if (!extent || *extent < 2 || *extent > machine.residentElements ||
        llvm::PowerOf2Ceil(*extent) > uint64_t(machine.residentRegisters) ||
        loop.getNumResults() || getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1)
      return failure();
    auto folds = loop.getBody()->getOps<scf::ForOp>();
    auto stores = loop.getBody()->getOps<memref::StoreOp>();
    if (!llvm::hasSingleElement(folds) || !llvm::hasSingleElement(stores))
      return failure();
    auto fold = *folds.begin();
    auto publish = *stores.begin();
    Value row = loop.getInductionVar(), previous = fold.getInductionVar();
    Value state = publish.getMemRef();
    auto view = dyn_cast<BlockArgument>(state);
    if (!view || view.getOwner() != &fn.front() ||
        !injectiveLayout(fn, view, &facts) || !fold->isBeforeInBlock(publish) ||
        fold.getNumRegionIterArgs() != 1 || fold.getUpperBound() != row ||
        getConstantIntValue(fold.getLowerBound()) != 0 ||
        getConstantIntValue(fold.getStep()) != 1 ||
        !loop.isDefinedOutsideOfLoop(fold.getInitArgs().front()))
      return failure();
    Type element = fold.getResult(0).getType();
    if (!element.isF32() && !element.isInteger(32))
      return failure();
    SmallVector<Operation *> combiners;
    Value contribution = matchReduction(fold.getRegionIterArgs(), 0, combiners);
    if (!contribution || combiners.size() != 1 ||
        !isReorderableSum(combiners.front(), fold))
      return failure();
    auto access = publish.getIndices();
    if (llvm::count(access, row) != 1 ||
        !llvm::all_of(space.getRegion(0).front().getArguments(),
                      [&](Value owner) { return llvm::is_contained(access, owner); }))
      return failure();
    for (Value idx : access)
      if (idx != row && !loop.isDefinedOutsideOfLoop(idx))
        return failure();
    auto axis = std::distance(access.begin(), llvm::find(access, row));
    if (orderedArgDim(fn, &facts, state, axis).value_or(0) < *extent)
      return failure();
    SmallVector<Value> predecessor(access);
    predecessor[axis] = previous;
    auto check = [&](Operation &op, bool inFold) {
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        if (load.getMemRef() == state)
          return load.getIndices() == (inFold ? ValueRange(predecessor)
                                              : ValueRange(access));
        if (!orderedViewsDisjoint(fn, &facts, state, load.getMemRef()))
          return false;
        if (inFold)
          for (auto [dim, idx] : llvm::enumerate(load.getIndices())) {
            if (idx == row || idx == previous) {
              if (orderedArgDim(fn, &facts, load.getMemRef(), dim).value_or(0) <
                  *extent)
                return false;
            } else if (!loop.isDefinedOutsideOfLoop(idx)) {
              return false;
            }
          }
        return true;
      }
      return !op.getNumRegions() && isPure(&op);
    };
    bool hasPredecessor = false;
    for (Operation &op : fold.getBody()->without_terminator()) {
      if (!check(op, true) ||
          llvm::any_of(op.getOperands(), [&](Value operand) {
            return operand != row && operand.getParentBlock() != fold.getBody() &&
                   !loop.isDefinedOutsideOfLoop(operand);
          }))
        return failure();
      if (auto load = dyn_cast<memref::LoadOp>(op))
        hasPredecessor |= load.getMemRef() == state;
    }
    if (!hasPredecessor)
      return failure();
    for (Operation &op : loop.getBody()->without_terminator())
      if (&op != fold && &op != publish && !check(op, false))
        return failure();

    auto type = RankedTensorType::get({*extent}, element);
    auto seed = fold.getInitArgs().front().getDefiningOp<arith::ConstantOp>();
    if (!seed || !isa<IntegerAttr, FloatAttr>(seed.getValue()))
      return failure();
    auto loc = loop.getLoc();
    Value init = rw.create<iblock::OrderedLaneSplat>(
        loc, type, seed.getResult(), state, axis);
    auto columns = rw.create<scf::ForOp>(
        loc, loop.getLowerBound(), loop.getUpperBound(), loop.getStep(), init,
        [&](OpBuilder &b, Location loc, Value col, ValueRange carry) {
          IRMapping column;
          column.map(row, col);
          Value sum = b.create<tensor::ExtractOp>(loc, carry[0], col);
          column.map(fold.getResult(0), sum);
          for (Operation &op : loop.getBody()->without_terminator())
            if (&op != fold)
              b.clone(op, column);
          auto rows = b.create<scf::ForOp>(
              loc, loop.getLowerBound(), loop.getUpperBound(), loop.getStep(),
              carry, [&](OpBuilder &b, Location loc, Value consumer, ValueRange state) {
                Value old = b.create<tensor::ExtractOp>(loc, state[0], consumer);
                IRMapping cell;
                cell.map(row, consumer);
                cell.map(previous, col);
                cell.map(fold.getRegionIterArgs().front(), old);
                for (Operation &op : fold.getBody()->without_terminator()) {
                  auto load = dyn_cast<memref::LoadOp>(op);
                  if (load && load.getMemRef() == view)
                    cell.map(load.getResult(), column.lookupOrDefault(publish.getValue()));
                  else
                    b.clone(op, cell);
                }
                Value live = b.create<arith::CmpIOp>(
                    loc, arith::CmpIPredicate::sgt, consumer, col);
                Value next = b.create<arith::SelectOp>(
                    loc, live,
                    cell.lookup(fold.getBody()->getTerminator()->getOperand(0)), old);
                Value updated = b.create<tensor::InsertOp>(loc, next, state[0], consumer);
                b.create<scf::YieldOp>(loc, updated);
              });
          b.create<scf::YieldOp>(loc, rows.getResults());
        });
    columns->setAttr("block.expanded_carry", rw.getI64IntegerAttr(*extent));
    rw.eraseOp(loop);
    return success();
  }

  Operation &space;
  const CallFacts &facts;
  const OwnerMachine &machine;
};

struct IndexedSlice {
  SmallVector<memref::LoadOp> loads;
  memref::StoreOp store;
  scf::IfOp guard;
  Operation *sum;
  Value delta;
  unsigned axis;
  int64_t extent;
  bool unitCounts = false;
};

std::optional<IndexedSlice> matchIndexedSlice(
    scf::ForOp loop, memref::StoreOp store, func::FuncOp fn, Operation &space,
    const CallFacts &facts, int64_t budget) {
  auto view = dyn_cast<BlockArgument>(store.getMemRef());
  if (!view || view.getOwner() != &fn.front() ||
      !injectiveLayout(fn, view, &facts) ||
      llvm::any_of(fn.getArguments(), [&](BlockArgument other) {
        return other != view && isa<MemRefType>(other.getType()) &&
               !orderedViewsDisjoint(fn, &facts, view, other);
      }))
    return std::nullopt;
  Type elem = store.getValue().getType();
  if (!elem.isInteger(32) && !elem.isF32())
    return std::nullopt;
  std::optional<unsigned> axis;
  for (auto [i, index] : llvm::enumerate(store.getIndices())) {
    auto extent = orderedArgDim(fn, &facts, view, i);
    if (!extent)
      return std::nullopt;
    if (loop.isDefinedOutsideOfLoop(index)) {
      auto range = panelRange(index, space, facts);
      if (!range || range->lo < 0 || range->hi >= *extent)
        return std::nullopt;
      continue;
    }
    if (axis || index == loop.getInductionVar() || *extent <= 0 ||
        uint64_t(*extent) > uint64_t(budget) ||
        llvm::PowerOf2Ceil(*extent) > uint64_t(budget))
      return std::nullopt;
    axis = i;
  }
  if (!axis)
    return std::nullopt;
  scf::IfOp guard;
  Operation *sum = nullptr;
  Value delta;
  if (store->getBlock() != loop.getBody()) {
    // A guarded modular increment can use a zero term on the inactive arm.
    // This permits a pure contribution without speculating any guarded read.
    guard = dyn_cast<scf::IfOp>(store->getParentOp());
    sum = store.getValue().getDefiningOp();
    if (!guard || guard->getBlock() != loop.getBody() ||
        guard.thenBlock() != store->getBlock() || !guard.getElseRegion().empty() ||
        guard.getNumResults() || !elem.isInteger(32) ||
        store.getIndices()[*axis].getParentBlock() != loop.getBody() ||
        !isReorderableSum(sum, loop) || sum->getBlock() != store->getBlock() ||
        !sum->hasOneUse())
      return std::nullopt;
  }
  SmallVector<memref::LoadOp> loads;
  bool observable = loop.getRegion().walk([&](Operation *op) {
    if (op == store || op == guard || isa<scf::YieldOp>(op))
      return WalkResult::advance();
    if (auto load = dyn_cast<memref::LoadOp>(op);
        load && load.getMemRef() == view) {
      if (load->getBlock() != store->getBlock() ||
          load.getIndices() != store.getIndices())
        return WalkResult::interrupt();
      loads.push_back(load);
      return WalkResult::advance();
    }
    if (guard && op->getBlock() == guard.thenBlock() && op != sum &&
        (!isMemoryEffectFree(op) || !isSpeculatable(op)))
      return WalkResult::interrupt();
    if (op->getNumRegions())
      return WalkResult::interrupt();
    Value other;
    if (auto rd = dyn_cast<memref::LoadOp>(op))
      other = rd.getMemRef();
    if (auto wr = dyn_cast<memref::StoreOp>(op))
      other = wr.getMemRef();
    return (other ? orderedViewsDisjoint(fn, &facts, view, other)
                  : isMemoryEffectFree(op))
               ? WalkResult::advance()
               : WalkResult::interrupt();
  }).wasInterrupted();
  if (observable || loads.empty())
    return std::nullopt;
  if (guard) {
    auto load = loads.front();
    if (loads.size() != 1 || !load.getResult().hasOneUse() ||
        !llvm::is_contained(sum->getOperands(), load.getResult()))
      return std::nullopt;
    delta = sum->getOperand(sum->getOperand(0) == load.getResult() ? 1 : 0);
    if (delta == load.getResult())
      return std::nullopt;
  }
  bool unitCounts = false;
  if (elem.isInteger(32) && loads.size() == 1 &&
      loads.front().getResult().hasOneUse()) {
    Operation *comb = sum ? sum : store.getValue().getDefiningOp();
    if (comb && comb->getBlock() == store->getBlock() && comb->hasOneUse() &&
        isReorderableSum(comb, loop) &&
        llvm::is_contained(comb->getOperands(), loads.front().getResult())) {
      Value term = comb->getOperand(
          comb->getOperand(0) == loads.front().getResult() ? 1 : 0);
      if (matchPattern(term, m_One())) {
        unitCounts = true;
      } else if (auto sel = term.getDefiningOp<arith::SelectOp>();
                 sel && matchPattern(sel.getTrueValue(), m_One()) &&
                 matchPattern(sel.getFalseValue(), m_Zero())) {
        unitCounts = true;
      }
    }
  }
  return IndexedSlice{std::move(loads), store, guard, sum, delta, *axis,
                      *orderedArgDim(fn, &facts, view, *axis), unitCounts};
}

// Replace a single indexed store with a carried SSA update, keeping the
// original SCF body and preserving all other observations of the loaded cell.
struct PromoteIndexedSlice : OpRewritePattern<scf::ForOp> {
  PromoteIndexedSlice(MLIRContext *ctx, func::FuncOp fn, Operation &space,
                      const CallFacts &facts, int64_t budget)
      : OpRewritePattern(ctx), fn(fn), space(space), facts(facts),
        budget(budget) {}
  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    auto lo = panelRange(loop.getLowerBound(), space, facts);
    auto hi = panelRange(loop.getUpperBound(), space, facts);
    if (!lo || !hi || lo->hi >= hi->lo ||
        loop->hasAttr("block.contribution_width") ||
        loop->hasAttr("block.memory_atomic_strip"))
      return failure();
    std::optional<IndexedSlice> slice;
    loop.getRegion().walk([&](memref::StoreOp store) {
      slice = matchIndexedSlice(loop, store, fn, space, facts, budget);
      return slice ? WalkResult::interrupt() : WalkResult::advance();
    });
    if (!slice)
      return failure();
    auto &[loads, store, guard, sum, delta, axis, extent, unitCounts] = *slice;
    Location loc = store.getLoc();
    Value view = store.getMemRef(), key = store.getIndices()[axis];
    SmallVector<Value> coords(store.getIndices());
    coords.erase(coords.begin() + axis);
    auto type = RankedTensorType::get({extent}, store.getValue().getType());
    Value seed = rw.create<iblock::OrderedSliceRead>(loc, type, view, coords,
                                                      axis);
    auto rewrite = [&](OpBuilder &, Location, ArrayRef<BlockArgument> args) {
      Value carry = args.front();
      if (guard) {
        auto load = loads.front();
        for (Operation &op : llvm::make_early_inc_range(
                 guard.thenBlock()->without_terminator()))
          op.moveBefore(guard);
        rw.setInsertionPoint(load);
        key = rw.create<arith::SelectOp>(
            loc, guard.getCondition(), key,
            rw.create<arith::ConstantIndexOp>(loc, 0));
        rw.setInsertionPoint(sum);
        Value neutral = rw.create<arith::ConstantIntOp>(loc, 0, 32);
        Value masked = rw.create<arith::SelectOp>(loc, guard.getCondition(),
                                                 delta, neutral);
        rw.modifyOpInPlace(sum, [&] {
          sum->setOperand(sum->getOperand(0) == load.getResult() ? 1 : 0,
                          masked);
        });
        rw.eraseOp(guard);
      }
      for (auto &op : llvm::make_early_inc_range(*store->getBlock())) {
        if (&op == store) {
          rw.setInsertionPoint(store);
          carry = rw.create<tensor::InsertOp>(loc, store.getValue(), carry,
                                              ValueRange{key});
          rw.eraseOp(store);
        } else if (llvm::is_contained(loads, dyn_cast<memref::LoadOp>(op))) {
          rw.setInsertionPoint(&op);
          rw.replaceOpWithNewOp<tensor::ExtractOp>(&op, carry, ValueRange{key});
        }
      }
      return SmallVector<Value>{carry};
    };
    auto promoted = loop.replaceWithAdditionalYields(rw, seed, false, rewrite);
    auto newLoop = cast<scf::ForOp>(promoted->getOperation());
    rw.setInsertionPointAfter(newLoop);
    rw.create<iblock::OrderedSliceWrite>(loc, newLoop.getResults().back(), view, coords,
                                        axis);
    return success();
  }
  func::FuncOp fn;
  Operation &space;
  const CallFacts &facts;
  int64_t budget;
};

struct NormalizeIndexedSum : OpRewritePattern<tensor::InsertOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tensor::InsertOp insert,
                                PatternRewriter &rw) const override {
    auto loop = insert->getParentOfType<scf::ForOp>();
    auto sum = insert.getScalar().getDefiningOp();
    if (!loop || !isReorderableSum(sum, loop) || insert.getIndices().size() != 1)
      return failure();
    Value carry = insert.getDest(), key = insert.getIndices().front();
    Value delta;
    for (unsigned i : {0u, 1u}) {
      auto old = sum->getOperand(i).getDefiningOp<tensor::ExtractOp>();
      if (old && old.getTensor() == carry && old.getIndices() == insert.getIndices())
        delta = sum->getOperand(1 - i);
    }
    auto seed = dyn_cast<BlockArgument>(carry);
    if (!delta || !seed || seed.getOwner() != loop.getBody() ||
        seed.getArgNumber() == 0)
      return failure();
    auto slice = loop.getInitArgs()[seed.getArgNumber() - 1]
                     .getDefiningOp<iblock::OrderedSliceRead>();
    if (!slice)
      return failure();
    Location loc = insert.getLoc();
    auto type = insert.getType();
    int64_t extent = type.getDimSize(0);
    auto indices = type.clone(rw.getIndexType());
    auto bins = llvm::to_vector(llvm::seq<int64_t>(0, extent));
    Value labels = rw.create<arith::ConstantOp>(
        loc, DenseIntElementsAttr::get(indices, bins));
    auto splat = [&](Value value, Type result) {
      return rw.create<iblock::OrderedLaneSplat>(loc, result, value,
                                                 slice.getView(), slice.getAxis());
    };
    Value same = rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                        splat(key, indices), labels);
    Value neutral = rw.create<arith::ConstantOp>(loc, *arith::getNeutralElement(sum));
    Value term = rw.create<arith::SelectOp>(loc, same, splat(delta, type),
                                           splat(neutral, type));
    if (auto add = dyn_cast<arith::AddFOp>(sum)) {
      auto flags = add.getFastmath() | arith::FastMathFlags::reassoc;
      rw.replaceOpWithNewOp<arith::AddFOp>(insert, carry, term, flags);
    } else {
      rw.replaceOpWithNewOp<arith::AddIOp>(insert, carry, term);
    }
    if (isOpTriviallyDead(sum)) {
      Value a = sum->getOperand(0), b = sum->getOperand(1);
      rw.eraseOp(sum);
      auto eraseDeadExtract = [&](Value value) {
        if (auto old = value.getDefiningOp<tensor::ExtractOp>();
            old && old->use_empty())
          rw.eraseOp(old);
      };
      eraseDeadExtract(a);
      if (a != b)
        eraseDeadExtract(b);
    }
    return success();
  }
};

struct PromoteIndexedCarries
    : PassWrapper<PromoteIndexedCarries, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PromoteIndexedCarries)
  explicit PromoteIndexedCarries(const compilerinfra::TargetProfile &profile)
      : profile(profile) {}
  compilerinfra::TargetProfile profile;
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<tensor::TensorDialect>();
  }
  void runOnOperation() override {
    auto fn = getOperation();
    auto *machine = profile.services.get<OwnerMachine>();
    auto *facts = profile.services.get<CallFacts>();
    if (!kir::orderedOwners(fn) || !machine || machine->residentRegisters <= 0 ||
        !facts)
      return;
    auto &space = fn.front().front();
    auto width = space.getAttrOfType<IntegerAttr>("block.matrix_rows");
    if (!width)
      width = space.getAttrOfType<IntegerAttr>("block.owner_tile");
    if (!width || width.getInt() != 1 || space.hasAttr("block.fold_split"))
      return;
    auto *ctx = fn.getContext();
    RewritePatternSet promotion(ctx);
    promotion.add<PromoteIndexedSlice>(ctx, fn, space, *facts,
                                       machine->residentRegisters);
    walkAndApplyPatterns(&space, FrozenRewritePatternSet(std::move(promotion)));
    RewritePatternSet normalization(ctx);
    normalization.add<NormalizeIndexedSum>(ctx);
    walkAndApplyPatterns(&space, FrozenRewritePatternSet(std::move(normalization)));
  }
};
} // namespace

void expandRecurrenceCarries(func::FuncOp fn, const compilerinfra::TargetProfile &p) {
  auto *machine = p.services.get<OwnerMachine>();
  auto *facts = p.services.get<CallFacts>();
  if (!kir::orderedOwners(fn) || !facts || !machine || machine->residentRegisters <= 0)
    return;
  auto &space = fn.front().front();
  RewritePatternSet patterns(fn.getContext());
  patterns.add<ExpandRecurrenceCarry>(fn.getContext(), space, *facts, *machine);
  walkAndApplyPatterns(&space, FrozenRewritePatternSet(std::move(patterns)));
}

void planIndexedCarries(func::FuncOp fn, const compilerinfra::TargetProfile &profile) {
  auto *machine = profile.services.get<OwnerMachine>();
  auto *facts = profile.services.get<CallFacts>();
  if (!kir::orderedOwners(fn) || !machine || !facts || machine->residentRegisters <= 0)
    return;
  auto &space = fn.front().front();
  proveDistinctMemberStores(fn, space, facts);
  Builder builder(fn);
  for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>()) {
    if (matchPrefixCarry(loop))
      loop->setAttr("block.prefix_candidate", builder.getUnitAttr());
    bool hasPrivateAtomics =
        !loop.getNumResults() && !space.hasAttr("block.atomic_fold_extent") &&
        loop.getRegion()
            .walk([](memref::AtomicRMWOp) { return WalkResult::interrupt(); })
            .wasInterrupted();
    std::optional<IndexedSlice> indexed;
    loop.getRegion().walk([&](memref::StoreOp store) {
      indexed = matchIndexedSlice(loop, store, fn, space, *facts,
                                  machine->residentRegisters);
      return indexed ? WalkResult::interrupt() : WalkResult::advance();
    });
    auto tripCount = orderedStaticLoopExtent(loop, fn, facts);
    int64_t payload =
        indexed ? int64_t(llvm::PowerOf2Ceil(indexed->extent)) : 0;
    bool denseFits =
        indexed && indexed->unitCounts && tripCount && *tripCount > 0 &&
        payload > 0 && machine->residentRegisters > payload &&
        __int128(*tripCount) * payload <=
            __int128(2) * machine->residentRegisters &&
        (machine->residentRegisters - payload) / (payload + 4) >= 2;
    if (machine->blockAtomicMemoryBins && !machine->nativeTileHistogram &&
        !loop->hasAttr("block.prefix_candidate") &&
        (hasPrivateAtomics ||
         (!denseFits &&
          canFormAtomicUpdates(loop, fn, *facts, /*early=*/false)))) {
      loop->setAttr("block.memory_atomic_strip", builder.getUnitAttr());
      continue;
    }
    if (indexed) {
      loop->setAttr("block.carry_payload", builder.getI64IntegerAttr(payload));
      if (indexed->unitCounts)
        loop->setAttr("block.unit_count_carry", builder.getUnitAttr());
    }
  }
}

void registerIndexedCarries(compilerinfra::Unit &unit) {
  unit.contributions.push_back(
      {{"promote-indexed-carries", "block@normalized",
        [](OpPassManager &pm, const compilerinfra::TargetProfile &profile) {
          pm.addNestedPass<func::FuncOp>(
              std::make_unique<PromoteIndexedCarries>(profile));
          return llvm::Error::success();
        }}, COMPILERINFRA_SOURCE});
}
} // namespace intentdsl::block
