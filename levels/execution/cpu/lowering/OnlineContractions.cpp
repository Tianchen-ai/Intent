#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/cpu/ir/OrderedGeometry.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/RepeatedScore.h"
#include "intentdsl/levels/structured/shared/ir/GuardedRange.h"
#include "intentdsl/levels/structured/shared/ir/OnlinePair.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
constexpr StringLiteral scoreGuardMarker = "cpu.scalar_score_guard";

using MaskedProducts =
    DenseMap<Operation *, SmallVector<shared::ScalarMaskedProduct>>;

// Outside the envelope every owner's weight is zero. Accumulate the
// original zero products in a separate, owner-invariant traversal so Inf
// and NaN in those operands still poison the corresponding output lane.
bool narrowMaskedLoop(OrderedOwnerSpace space, const OwnerReuse &reuse,
                      scf::ForOp loop, Value lower, Value upper,
                      ArrayRef<shared::ScalarMaskedProduct> products) {
  struct Residual {
    unsigned carry;
    Value operand;
    OrderedSliceRead read;
    arith::ExtFOp extend;
    arith::FastMathFlags flags;
  };
  SmallVector<Residual> residuals;
  for (auto product : products) {
    auto update = loop.getBody()->getTerminator()->getOperand(product.carry)
                      .getDefiningOp<arith::AddFOp>();
    auto mul = update.getRhs().getDefiningOp<arith::MulFOp>();
    Value operand = mul->getOperand(1 - product.weightOperand);
    auto extend = operand.getDefiningOp<arith::ExtFOp>();
    auto read = (extend ? extend.getIn() : operand).getDefiningOp<OrderedSliceRead>();
    if (!read || read->getBlock() != loop.getBody() ||
        !invariantOwnerValue(operand, *space, reuse) ||
        llvm::any_of(read.getIndices(), [&](Value index) {
          return index != loop.getInductionVar() &&
                 !loop.isDefinedOutsideOfLoop(index);
        }))
      return false;
    residuals.push_back({product.carry, operand, read, extend, mul.getFastmath()});
  }
  Value first = loop.getLowerBound(), end = loop.getUpperBound();
  loop.setLowerBound(lower);
  loop.setUpperBound(upper);
  IRRewriter b(space.getContext());
  b.setInsertionPoint(loop);
  Location loc = loop.getLoc();
  auto emit = [&](Value first, Value end, Value initial, const Residual &term) {
    auto tail = b.create<scf::ForOp>(
        loc, first, end, loop.getStep(), ValueRange{initial},
        [&](OpBuilder &body, Location at, Value iv, ValueRange carry) {
          IRMapping map;
          map.map(loop.getInductionVar(), iv);
          body.clone(*term.read, map);
          if (term.extend)
            body.clone(*term.extend, map);
          Value seed = loop.getInitArgs()[term.carry];
          Value product = body.create<arith::MulFOp>(
              at, seed, map.lookup(term.operand), term.flags);
          Value sum = body.create<arith::AddFOp>(at, carry.front(), product);
          body.create<scf::YieldOp>(at, sum);
        });
    return tail.getResult(0);
  };
  for (const Residual &term : residuals) {
    Value seed = loop.getInitArgs()[term.carry];
    Value prefix = emit(first, lower, seed, term);
    Value outside = emit(upper, end, prefix, term);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointAfter(loop);
    Value inside = loop.getResult(term.carry);
    auto sum = b.create<arith::AddFOp>(loc, inside, outside);
    sum->setAttr("cpu.masked_product_tail", b.getUnitAttr());
    b.replaceAllUsesExcept(inside, sum, sum);
  }
  return true;
}

// Project the scalar guard across aligned owners. Each owner keeps its
// point predicate even when the group shares the traversal or score reads.
void groupScoreGuards(OrderedOwnerSpace space, const OwnerReuse &reuse,
                      int64_t batch, const RowMachine &machine,
                      const MaskedProducts &masked) {
  BlockArgument owner = space->getRegion(0).front().getArgument(reuse.axis);
  SmallVector<scf::IfOp> guards;
  space.walk([&](scf::IfOp guard) {
    if (guard->removeAttr(scoreGuardMarker))
      guards.push_back(guard);
  });
  if (batch < 2 || reuse.extent % batch)
    return;
  for (scf::IfOp guard : guards) {
    auto loop = dyn_cast<scf::ForOp>(guard->getParentOp());
    if (!loop || getConstantIntValue(loop.getStep()) != 1)
      continue;
    auto range = shared::guardedPredicateRange(guard.getCondition(), loop);
    if (!range.lower.value && !range.upper.value)
      continue;
    if (llvm::none_of(guard.thenBlock()->getOps<OrderedSliceRead>(),
                      [&](OrderedSliceRead read) {
                        return invariantOwnerValue(read.getResult(), *space, reuse);
                      }))
      continue;

    OpBuilder b(loop);
    Location loc = guard.getLoc();
    llvm::SetVector<Operation *> slice;
    auto collect = [&](auto &self, Value value) -> bool {
      if (!value || value == owner || invariantOwnerValue(value, *space, reuse))
        return true;
      auto *op = value.getDefiningOp();
      if (!op || !isa<arith::AddIOp, arith::SubIOp>(op) ||
          !llvm::all_of(op->getOperands(), [&](Value in) { return self(self, in); }))
        return false;
      slice.insert(op);
      return true;
    };
    if (!collect(collect, range.lower.value) ||
        !collect(collect, range.upper.value) ||
        (slice.empty() && range.lower.value != owner && range.upper.value != owner))
      continue;

    Value width = b.create<arith::ConstantIndexOp>(loc, batch);
    Value ordinal = b.create<arith::FloorDivSIOp>(loc, owner, width);
    ordinal.getDefiningOp()->setAttr("cpu.owner_group_quotient", b.getUnitAttr());
    Value base = b.create<arith::MulIOp>(loc, ordinal, width);
    shared::OwnerGuardRange envelope = range;
    for (int64_t i = 0; i < batch; ++i) {
      IRMapping map;
      Value offset = b.create<arith::ConstantIndexOp>(loc, i);
      map.map(owner, b.create<arith::AddIOp>(loc, base, offset).getResult());
      for (Operation *op : slice)
        b.clone(*op, map);
      if (range.lower.value) {
        Value bound = map.lookupOrDefault(range.lower.value);
        envelope.lower.value = i ? b.create<arith::MinSIOp>(
                                        loc, envelope.lower.value, bound).getResult()
                                 : bound;
      }
      if (range.upper.value) {
        Value bound = map.lookupOrDefault(range.upper.value);
        envelope.upper.value = i ? b.create<arith::MaxSIOp>(
                                        loc, envelope.upper.value, bound).getResult()
                                 : bound;
      }
    }
    auto [lower, upper] = shared::clampOwnerRange(
        b, loc, loop.getLowerBound(), loop.getUpperBound(), envelope);
    if (auto it = masked.find(loop); it != masked.end()) {
      Value end = b.create<arith::MaxSIOp>(loc, loop.getLowerBound(),
                                          loop.getUpperBound());
      Value first = b.create<arith::MinSIOp>(loc, lower, end);
      Value clipped = b.create<arith::MinSIOp>(loc, upper, end);
      Value last;
      // For an aligned prefix, a half-full vector strip replaces one
      // scalar QK reduction and one row update per remaining owner/key.
      // Round only within the original extent and keep per-key masks and
      // the excluded-value reduction in narrowMaskedLoop.
      int64_t strip = machine.orderedDotTokens;
      auto length = getConstantIntValue(loop.getUpperBound());
      if (machine.panelRowSweeps && (strip == batch || strip == 2 * batch) &&
          getConstantIntValue(loop.getLowerBound()) == 0 && length &&
          *length % strip == 0 && reuse.extent <= *length &&
          *length <= INT64_MAX - strip &&
          range.upper.value == owner && range.upper.inclusive &&
          !range.lower.value) {
        Value tile = b.create<arith::ConstantIndexOp>(loc, strip);
        Value pad = b.create<arith::ConstantIndexOp>(loc, strip - 1);
        Value padded = b.create<arith::AddIOp>(loc, clipped, pad);
        Value rounded = b.create<arith::DivSIOp>(loc, padded, tile);
        first = loop.getLowerBound();
        last = b.create<arith::MinSIOp>(
            loc, b.create<arith::MulIOp>(loc, rounded, tile),
            loop.getUpperBound());
      } else
        last = b.create<arith::MaxSIOp>(loc, first, clipped);
      if (narrowMaskedLoop(space, reuse, loop, first, last, it->second)) {
        IRRewriter rw(space.getContext());
        Value score = guard.thenYield().getOperand(0);
        Value absent = guard.elseYield().getOperand(0);
        Value condition = guard.getCondition();
        rw.eraseOp(guard.thenYield());
        rw.inlineBlockBefore(guard.thenBlock(), guard);
        rw.setInsertionPoint(guard);
        rw.replaceOpWithNewOp<arith::SelectOp>(guard, condition, score, absent);
        continue;
      }
    }
    b.setInsertionPoint(guard);
    Value point = loop.getInductionVar();
    Value atLeast = b.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::sge, point, lower);
    Value before = b.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::slt, point, upper);
    Value mask = guard.getCondition();
    guard.getConditionMutable().assign(b.create<arith::AndIOp>(loc, atLeast, before));
    auto yield = guard.thenYield();
    b.setInsertionPoint(yield);
    Value score = b.create<arith::SelectOp>(loc, mask, yield.getOperand(0),
                                           guard.elseYield().getOperand(0));
    yield->setOperand(0, score);
  }
}

shared::OnlineLanes::Kind laneKind(Operation *op) {
  return isa<OrderedLaneSplat>(op) ? shared::OnlineLanes::Broadcast
                                  : shared::OnlineLanes::Other;
}

Value broadcastWeight(OpBuilder &b, Location loc, Value value, Type type,
                      int, Value shape) {
  auto splat = shape.getDefiningOp<OrderedLaneSplat>();
  return b.create<OrderedLaneSplat>(loc, type, value, splat.getShapeView(),
                                    splat.getAxisAttr());
}

// A contiguous memory-fed score needs only a load and arithmetic. Its peak
// and mass are independent SIMD reductions. Fusing them here introduces a
// scalar dependent exponential and rescales the running mass at every point.
bool useIndependentSimdReductions(OrderedOwnerSpace space, func::FuncOp fn,
                                  const RowMachine &machine) {
  if (!space->hasAttr("cpu.row_projection"))
    return false;
  auto loops = space.getBody().front().getOps<scf::ForOp>();
  auto first = loops.begin();
  if (first == loops.end())
    return false;
  auto peak = *first;
  auto hi = getConstantIntValue(peak.getUpperBound());
  if (!hi || *hi < machine.vectorBits / 32 ||
      getConstantIntValue(peak.getLowerBound()) != 0 ||
      getConstantIntValue(peak.getStep()) != 1)
    return false;
  auto loads = peak.getBody()->getOps<memref::LoadOp>();
  if (!llvm::hasSingleElement(loads))
    return false;
  auto load = *loads.begin();
  auto buffer = dyn_cast<BlockArgument>(load.getMemref());
  if (!buffer || buffer.getOwner() != &fn.front() || load.getIndices().empty() ||
      load.getIndices().back() != peak.getInductionVar() ||
      llvm::is_contained(load.getIndices().drop_back(), peak.getInductionVar()))
    return false;
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(
      buffer.getArgNumber(), "cpu.strides");
  if (!strides || strides.empty() || strides.asArrayRef().back() != 1)
    return false;
  return llvm::all_of(peak.getBody()->without_terminator(), [&](Operation &op) {
    return &op == load.getOperation() ||
           op.getName().getDialectNamespace() == "arith";
  });
}

// Express the lanes of a pointwise slice expression as a reduction loop.
// MemberVectors uses the ordinary access and register-pressure checks on it.
struct LowerLaneSum : OpRewritePattern<OrderedLaneSum> {
  LowerLaneSum(MLIRContext *ctx, const CallFacts &facts)
      : OpRewritePattern(ctx), facts(facts) {}

  LogicalResult matchAndRewrite(OrderedLaneSum sum,
                                PatternRewriter &rw) const override {
    using Flags = arith::FastMathFlags;
    if (sum->hasAttr("cpu.score_product") ||
        !kir::hasFastMath(sum, Flags::reassoc))
      return failure();
    int64_t extent = -1;
    llvm::SetVector<Operation *> slice;
    auto inspect = [&](auto &self, Value value) -> bool {
      Operation *op = value.getDefiningOp();
      if (!op)
        return false;
      if (slice.contains(op))
        return true;
      if (auto read = dyn_cast<OrderedSliceRead>(op)) {
        auto *shape = facts.shapeOf(read.getView());
        if (!shape || read.getAxis() >= shape->size())
          return false;
        auto dim = (*shape)[read.getAxis()].getAsInteger();
        if (!dim || *dim <= 0 || (extent >= 0 && extent != *dim))
          return false;
        extent = *dim;
      } else if (!isa<OrderedLaneSplat>(op) &&
                 (!op->hasTrait<OpTrait::Elementwise>() || !isPure(op) ||
                  op->getNumResults() != 1 || op->getNumOperands() == 0 ||
                  !llvm::all_of(op->getOperands(), [&](Value v) {
                    return isa<RankedTensorType>(v.getType()) && self(self, v);
                  }))) {
        return false;
      }
      slice.insert(op);
      return true;
    };
    if (!inspect(inspect, sum.getValues()) || extent <= 0)
      return failure();

    auto loc = sum.getLoc();
    auto lo = rw.create<arith::ConstantIndexOp>(loc, 0);
    auto hi = rw.create<arith::ConstantIndexOp>(loc, extent);
    auto step = rw.create<arith::ConstantIndexOp>(loc, 1);
    auto zero = rw.create<arith::ConstantFloatOp>(loc, APFloat(0.f), rw.getF32Type());
    auto loop = rw.create<scf::ForOp>(
        loc, lo, hi, step, ValueRange{zero},
        [&](OpBuilder &b, Location loc, Value lane, ValueRange carry) {
          IRMapping projected;
          for (Operation *op : slice) {
            if (auto read = dyn_cast<OrderedSliceRead>(op)) {
              SmallVector<Value> indices(read.getIndices());
              indices.insert(indices.begin() + read.getAxis(), lane);
              projected.map(read.getResult(),
                            b.create<memref::LoadOp>(read.getLoc(), read.getView(),
                                                     indices).getResult());
            } else if (auto splat = dyn_cast<OrderedLaneSplat>(op)) {
              projected.map(splat.getResult(), splat.getScalar());
            } else {
              auto *scalar = b.clone(*op, projected);
              scalar->getResult(0).setType(getElementTypeOrSelf(op->getResult(0)));
            }
          }
          Value partial = b.create<arith::AddFOp>(
              loc, carry[0], projected.lookup(sum.getValues()),
              kir::getFastMathFlags(sum));
          b.create<scf::YieldOp>(loc, partial);
        });
    rw.replaceOp(sum, loop.getResults());
    for (Operation *op : llvm::reverse(slice))
      if (op->use_empty())
        rw.eraseOp(op);
    return success();
  }

  const CallFacts &facts;
};

struct OnlineContractions
    : PassWrapper<OnlineContractions, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OnlineContractions)
  explicit OnlineContractions(const compilerinfra::TargetProfile &profile)
      : profile(profile) {}
  const compilerinfra::TargetProfile &profile;

  void runOnOperation() final {
    shared::OnlineLanes lanes;
    lanes.kind = laneKind;
    lanes.broadcast = broadcastWeight;
    lanes.scalarWeights = true;
    lanes.scalarScoreGuardMarker = scoreGuardMarker;
    if (auto *machine = profile.services.get<RowMachine>();
        machine && machine->panelRowSweeps)
      lanes.scalarStrip = [](scf::ForOp loop, Value alpha) {
        auto marker = UnitAttr::get(loop.getContext());
        loop->setAttr("cpu.online_pair", marker);
        alpha.getDefiningOp()->setAttr("cpu.online_alpha", marker);
      };
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      auto mode = fn->getAttrOfType<StringAttr>("kir.normalization");
      if (!mode || mode.getValue() != "online-eligible")
        continue;
      auto result = fn.walk([&](OrderedOwnerSpace space) {
        // Decisions can choose a matrix contraction with a retained score
        // strip. Its PV is tiled independently of the scalar recurrence.
        auto *machine = profile.services.get<RowMachine>();
        auto *facts = profile.services.get<CallFacts>();
        auto batch = space->getAttrOfType<IntegerAttr>("cpu.owner_batch");
        if (!machine || !facts || useIndependentSimdReductions(space, fn, *machine) ||
            space->hasAttr("cpu.score_tile") ||
            space->hasAttr("cpu.fold_tile") ||
            space->hasAttr("cpu.owner_pitch") ||
            (batch && batch.getInt() > machine->packedOwners))
          return WalkResult::advance();
        if (auto window = space->getAttrOfType<IntegerAttr>("cpu.batch_score_window")) {
          // Prefer the selected score window when the whole interval fits and
          // several reductions consume it. Pairwise fusion can only remove
          // one replay and would discard the scores needed by the next fold.
          auto loops = space.getBody().front().getOps<scf::ForOp>();
          if (!loops.empty()) {
            auto peak = *loops.begin();
            auto lo = detail::staticIndexValue(peak.getLowerBound(), *facts);
            auto hi = detail::staticIndexValue(peak.getUpperBound(), *facts);
            if (lo && hi && *lo >= 0 && *hi > *lo &&
                *hi - *lo <= window.getInt()) {
              auto replay = repeatedScore(*space);
              if (replay && replay->record->getParentOp() == peak &&
                  llvm::any_of(loops, [&](scf::ForOp next) {
                    return replay->second->isBeforeInBlock(next) &&
                           detail::staticIndexValue(next.getLowerBound(), *facts) == lo &&
                           detail::staticIndexValue(next.getUpperBound(), *facts) == hi &&
                           repeatedScore(*space, next).has_value();
                  }))
                return WalkResult::advance();
            }
          }
        }
        auto scalarLanes = lanes;
        if (machine->panelRowSweeps && machine->ownerStackBytes) {
          auto geometry = space->getAttrOfType<DictionaryAttr>("cpu.vector_panel");
          auto slots = geometry ? geometry.getAs<IntegerAttr>("score_slots")
                                : IntegerAttr{};
          auto loops = space.getBody().front().getOps<scf::ForOp>();
          if (slots && !loops.empty())
            if (auto span = detail::staticIndexValue((*loops.begin()).getUpperBound(), *facts);
                span && slots.getInt() >= *span)
              scalarLanes.versionRuntimeScale = false;
        }
        SmallVector<std::tuple<Operation *, StringRef, Attribute>> scoreUses;
        space.walk([&](Operation *op) {
          for (StringRef name : {"cpu.record_score", "cpu.replay_score"})
            if (auto attr = op->removeAttr(name))
              scoreUses.emplace_back(op, name, attr);
        });
        bool changed = false;
        MaskedProducts masked;
        auto record =
            [&](scf::ForOp loop, ArrayRef<shared::ScalarMaskedProduct> products) {
              auto &stored = masked[loop];
              llvm::append_range(stored, products);
            };
        shared::MaskedScalarRange recordMaskedProducts(record);
        scalarLanes.maskedScalarRange = &recordMaskedProducts;
        if (failed(shared::fuseOnlineOwnerStrips(*space, scalarLanes, {}, &changed)))
          return WalkResult::interrupt();
        if (!changed) {
          for (auto &[op, name, attr] : scoreUses)
            op->setAttr(name, attr);
          return WalkResult::advance();
        }
        space->removeAttr("cpu.score_cache");
        space->removeAttr("cpu.batch_score_window");
        std::optional<OwnerReuse> reuse;
        if (auto axis = space->getAttrOfType<IntegerAttr>("cpu.innermost_owner")) {
          reuse = sharedInterval(space, *facts, *machine);
          if (!reuse || reuse->axis != axis.getInt()) {
            reuse.reset();
            space->removeAttr("cpu.innermost_owner");
            space->setAttr("cpu.owner_batch", Builder(space.getContext()).getI64IntegerAttr(1));
          }
        }
        if (reuse && batch)
          groupScoreGuards(space, *reuse, batch.getInt(), *machine, masked);
        else
          space.walk([](scf::IfOp guard) { guard->removeAttr(scoreGuardMarker); });
        if (auto geometry = orderedGeometry(*space, profile)) {
          space->setAttr("cpu.vector_panel", geometry);
          if (reuse && batch && machine->panelRowSweeps) {
            auto dot = orderedDotPanel(*space, *facts, reuse->axis, batch.getInt(),
                                       /*requiresFtz=*/false, /*allowClamped=*/true);
            auto tokens = geometry.getAs<IntegerAttr>("token_tile").getInt();
            if (dot && preferOutputVectorizedDot(*dot, *machine, batch.getInt(), tokens))
              bindScoreProjection(*space, *dot);
          }
        } else {
          space->removeAttr("cpu.vector_panel");
        }
        RewritePatternSet patterns(space.getContext());
        patterns.add<LowerLaneSum>(space.getContext(), *facts);
        walkAndApplyPatterns(space, FrozenRewritePatternSet(std::move(patterns)));
        space.walk([&](Operation *op) {
          if (reuse && op->getNumResults() == 1 &&
              invariantOwnerValue(op->getResult(0), *space, *reuse))
            op->setAttr("cpu.owner_common", UnitAttr::get(space.getContext()));
          else
            op->removeAttr("cpu.owner_common");
        });
        return WalkResult::advance();
      });
      if (result.wasInterrupted())
        return signalPassFailure();
    }
  }
};
} // namespace

void addOnlineContractions(OpPassManager &pm, const compilerinfra::TargetProfile &profile) {
  pm.addPass(std::make_unique<OnlineContractions>(profile));
}
} // namespace intentdsl::cpu
