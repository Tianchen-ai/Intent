#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/cpu/ir/InnerSimd.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "intentdsl/levels/structured/shared/ir/OwnerStrip.h"
#include "llvm/ADT/bit.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

namespace intentdsl::cpu {
using namespace mlir;

namespace {
enum class Lane { Uniform, Ramp, Varying };

struct Reduction {
  vector::CombiningKind kind;
  Operation *combiner;
  Value term;
  TypedAttr identity;
};

struct StripPlan {
  int64_t width;
  bool full;
  DenseMap<Value, Lane> lanes;
  SmallVector<Reduction> reductions;

  Lane lane(Value value) const { return lanes.lookup(value); }
};

unsigned elementBits(Type type) {
  if (type.isIndex())
    return 64;
  if (type.isIntOrFloat())
    return type.getIntOrFloatBitWidth();
  return 0;
}

int64_t stripWidth(scf::ForOp loop, const RowMachine &machine,
                   std::optional<int64_t> tripCount) {
  unsigned widest = 8;
  unsigned peakLive = 0;
  DenseSet<Value> live;
  Block &body = *loop.getBody();
  for (Operation &op : llvm::reverse(body)) {
    for (Value v : op.getResults())
      live.erase(v);
    for (Value v : op.getOperands()) {
      if (loop.isDefinedOutsideOfLoop(v) || v.getType().isIndex())
        continue;
      live.insert(v);
      widest = std::max(widest, elementBits(v.getType()));
    }
    peakLive = std::max<unsigned>(peakLive, live.size());
  }
  const int64_t native = machine.vectorBits / widest;
  if (native < 2 || machine.ownerRegisters <= 0)
    return 1;
  // A normalized strip's live values must fit the target's vector file.
  // Narrow strips reduce pressure when several owners share the task.
  int64_t width = native;
  while (width >= 2 && (std::max(peakLive, 1u) * width + native - 1) /
                             native > machine.ownerRegisters)
    width /= 2;
  if (tripCount)
    width = std::min<int64_t>(width, *tripCount);
  if (width < 2)
    return 1;
  return llvm::bit_floor(static_cast<uint64_t>(width));
}

Lane addressLane(Operation &op, const StripPlan &plan) {
  auto mode = [&](unsigned i) { return plan.lane(op.getOperand(i)); };
  if (llvm::all_of(op.getOperands(),
                   [&](Value v) { return plan.lane(v) == Lane::Uniform; }))
    return Lane::Uniform;
  if (isa<arith::AddIOp>(op) &&
      ((mode(0) == Lane::Ramp && mode(1) == Lane::Uniform) ||
       (mode(1) == Lane::Ramp && mode(0) == Lane::Uniform)))
    return Lane::Ramp;
  if (isa<arith::SubIOp>(op) && mode(0) == Lane::Ramp &&
      mode(1) == Lane::Uniform)
    return Lane::Ramp;
  return Lane::Varying;
}

bool scalarElementwise(Operation &op) {
  return op.getNumRegions() == 0 && op.getNumResults() == 1 &&
         op.hasTrait<OpTrait::Vectorizable>() && isMemoryEffectFree(&op) &&
         elementBits(op.getResult(0).getType()) &&
         llvm::all_of(op.getOperandTypes(), elementBits);
}

std::optional<int64_t> aliasGroup(func::FuncOp fn, const CallFacts &facts, Value v) {
  auto arg = dyn_cast<BlockArgument>(v);
  if (!arg || arg.getOwner() != &fn.front())
    return std::nullopt;
  unsigned slot = arg.getArgNumber();
  if (auto source = fn.getArgAttrOfType<IntegerAttr>(slot, "kir.source"))
    slot = source.getInt();
  if (slot >= facts.arguments.size())
    return std::nullopt;
  auto *record = facts.arguments[slot].getAsObject();
  return record ? record->getInteger("alias_group") : std::nullopt;
}

struct Access {
  Value view;
  ValueRange indices;
  bool write;
};

bool independentAccesses(ArrayRef<Access> accesses, func::FuncOp fn,
                         const CallFacts &facts) {
  for (const auto &writer : accesses) {
    if (!writer.write)
      continue;
    for (const auto &other : accesses) {
      if (writer.view == other.view) {
        if (!llvm::equal(writer.indices, other.indices))
          return false;
        continue;
      }
      auto a = aliasGroup(fn, facts, writer.view);
      auto b = aliasGroup(fn, facts, other.view);
      if (!a || !b || *a < 0 || *b < 0 || a == b)
        return false;
    }
  }
  return true;
}

std::optional<StripPlan> planStrip(scf::ForOp loop, func::FuncOp fn,
                                   const RowMachine &machine,
                                   const CallFacts &facts) {
  auto lo = staticCpuIndexVal(fn, loop.getLowerBound());
  auto hi = staticCpuIndexVal(fn, loop.getUpperBound());
  if (loop->hasAttr("cpu.panel_engine") ||
      !loop.getInductionVar().getType().isIndex() ||
      staticCpuIndexVal(fn, loop.getStep()) != 1 || !lo || *lo < 0 ||
      (hi && *hi <= *lo))
    return std::nullopt;

  auto count = hi ? std::optional<int64_t>(*hi - *lo) : std::nullopt;
  int64_t width = stripWidth(loop, machine, count);
  if (width < 2)
    return std::nullopt;
  StripPlan plan;
  plan.width = width;
  plan.full = count && *count % width == 0;
  DenseSet<Operation *> combiners;
  for (unsigned i = 0; i < loop.getNumRegionIterArgs(); ++i) {
    SmallVector<Operation *, 2> chain;
    Value term = matchReduction(loop.getRegionIterArgs(), i, chain);
    if (!term || chain.size() != 1 || !term.getType().isIntOrFloat())
      return std::nullopt;
    auto kind = shared::reorderableReduction(chain.front(), loop);
    auto identity = arith::getNeutralElement(chain.front());
    if (!kind || !identity)
      return std::nullopt;
    if (isa<arith::AddFOp>(chain.front())) {
      // Adding +0 can change -0 even when reordering additions is permitted.
      auto type = cast<FloatType>(term.getType());
      identity = FloatAttr::get(type, APFloat::getZero(type.getFloatSemantics(), true));
    }
    if (auto attr = dyn_cast<FloatAttr>(*identity);
        attr && attr.getValue().isNaN() &&
        kir::hasFastMath(chain.front(), arith::FastMathFlags::nnan)) {
      auto type = cast<FloatType>(term.getType());
      bool negative = *kind == vector::CombiningKind::MAXNUMF;
      const auto &sem = type.getFloatSemantics();
      auto pad = kir::hasFastMath(chain.front(), arith::FastMathFlags::ninf)
                     ? APFloat::getLargest(sem, negative)
                     : APFloat::getInf(sem, negative);
      identity = FloatAttr::get(type, pad);
    }
    plan.reductions.push_back({*kind, chain.front(), term, *identity});
    combiners.insert(chain.front());
  }

  plan.lanes[loop.getInductionVar()] = Lane::Ramp;
  SmallVector<Access> accesses;
  bool hasTransfer = false;
  bool hasWrite = false;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (combiners.contains(&op))
      continue;
    if (op.getNumRegions() || op.hasAttr("cpu.panel_engine"))
      return std::nullopt;
    Value view;
    ValueRange indices;
    bool write = false;
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      view = load.getMemref();
      indices = load.getIndices();
    } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
      view = store.getMemref();
      indices = store.getIndices();
      write = true;
    }
    if (view) {
      bool uniform = llvm::all_of(indices,
          [&](Value v) { return plan.lane(v) == Lane::Uniform; });
      // A transfer is a contiguous stream. Invariant loads remain scalar.
      if ((!uniform || write) &&
          (indices.empty() || plan.lane(indices.back()) != Lane::Ramp ||
           dimOfCpuView(fn, view, "cpu.strides", indices.size() - 1) != 1 ||
           !llvm::all_of(indices.drop_back(),
               [&](Value v) { return plan.lane(v) == Lane::Uniform; })))
        return std::nullopt;
      if (!uniform && !elementBits(cast<MemRefType>(view.getType()).getElementType()))
        return std::nullopt;
      accesses.push_back({view, indices, write});
      hasTransfer |= !uniform;
      hasWrite |= write;
      if (auto load = dyn_cast<memref::LoadOp>(op))
        plan.lanes[load.getResult()] = uniform ? Lane::Uniform : Lane::Varying;
      continue;
    }
    if (isa<arith::ConstantOp>(op))
      continue;
    Lane lane = addressLane(op, plan);
    // A partition boundary aligned to the strip leaves the quotient uniform
    // and the remainder a ramp (e.g. the packed bytes in a quantized dot).
    if (*lo % width == 0 &&
        isa<arith::DivUIOp, arith::DivSIOp, arith::FloorDivSIOp,
            arith::RemUIOp, arith::RemSIOp>(op) &&
        op.getOperand(0) == loop.getInductionVar()) {
      auto divisor = staticCpuIndexVal(fn, op.getOperand(1));
      if (divisor && *divisor > 0 && *divisor % width == 0)
        lane = isa<arith::RemUIOp, arith::RemSIOp>(op) ? Lane::Ramp
                                                    : Lane::Uniform;
    }
    if (lane != Lane::Uniform &&
        (!scalarElementwise(op) || (!plan.full && !isSpeculatable(&op))))
      return std::nullopt;
    if (lane == Lane::Uniform && !isMemoryEffectFree(&op))
      return std::nullopt;
    for (Value v : op.getResults())
      plan.lanes[v] = lane;
  }
  if (!hasTransfer || (!hasWrite && plan.reductions.empty()) ||
      (hasWrite && !independentAccesses(accesses, fn, facts)))
    return std::nullopt;
  return plan;
}

struct PointProjection {
  const StripPlan &plan;
  scf::ForOp points;
  Value mask;
  IRMapping scalar;
  DenseMap<Value, Value> vectors;

  VectorType type(Type element) const { return VectorType::get({plan.width}, element); }

  Value vectorize(OpBuilder &b, Location loc, Value v) {
    if (Value mapped = vectors.lookup(v))
      return mapped;
    Value first = scalar.lookupOrDefault(v);
    Value result = b.create<vector::BroadcastOp>(loc, type(v.getType()), first);
    if (plan.lane(v) == Lane::Ramp) {
      auto indexType = type(b.getIndexType());
      Value offset = b.create<vector::StepOp>(loc, indexType);
      if (!v.getType().isIndex())
        offset = b.create<arith::IndexCastOp>(loc, type(v.getType()), offset);
      result = b.create<arith::AddIOp>(loc, result, offset);
    }
    vectors[v] = result;
    return result;
  }
};

template <typename MemoryOp>
struct ProjectTransfer : OpRewritePattern<MemoryOp> {
  ProjectTransfer(MLIRContext *ctx, PointProjection &projection)
      : OpRewritePattern<MemoryOp>(ctx, 2), projection(projection) {}
  LogicalResult matchAndRewrite(MemoryOp op, PatternRewriter &rw) const override {
    OpBuilder::InsertionGuard guard(rw);
    rw.setInsertionPoint(projection.points);
    auto loc = op.getLoc();
    auto mem = projection.scalar.lookupOrDefault(op.getMemRef());
    SmallVector<Value> idx;
    for (Value v : op.getIndices())
      idx.push_back(projection.scalar.lookupOrDefault(v));
    if constexpr (std::is_same_v<MemoryOp, memref::LoadOp>) {
      if (projection.plan.lane(op.getResult()) == Lane::Uniform) {
        auto load = cast<memref::LoadOp>(rw.clone(*op, projection.scalar));
        projection.scalar.map(op.getResult(), load.getResult());
        return success();
      }
    }
    auto map = AffineMap::get(idx.size(), 0, rw.getAffineDimExpr(idx.size() - 1));
    auto inBounds = rw.getBoolArrayAttr({projection.plan.full});
    if constexpr (std::is_same_v<MemoryOp, memref::LoadOp>) {
      Type element = op.getResult().getType();
      Value pad = rw.create<arith::ConstantOp>(loc, rw.getZeroAttr(element));
      Value out = rw.create<vector::TransferReadOp>(
          loc, projection.type(element), mem, idx, map, pad, projection.mask,
          inBounds);
      projection.vectors[op.getResult()] = out;
    } else {
      Value value = projection.vectorize(rw, loc, op.getValue());
      rw.create<vector::TransferWriteOp>(loc, Type{}, value, mem, idx, map,
                                         projection.mask, inBounds);
    }
    return success();
  }
  PointProjection &projection;
};

struct ProjectElementwise : RewritePattern {
  ProjectElementwise(MLIRContext *ctx, PointProjection &projection)
      : RewritePattern(MatchAnyOpTypeTag(), 1, ctx), projection(projection) {}
  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rw) const override {
    if (op->hasTrait<OpTrait::IsTerminator>() ||
        llvm::any_of(projection.plan.reductions,
                     [&](const Reduction &r) { return r.combiner == op; }))
      return failure();
    OpBuilder::InsertionGuard guard(rw);
    rw.setInsertionPoint(projection.points);
    if (op->getNumResults() == 1 &&
        projection.plan.lane(op->getResult(0)) == Lane::Varying) {
      SmallVector<Value> operands;
      for (Value v : op->getOperands())
        operands.push_back(projection.vectorize(rw, op->getLoc(), v));
      auto *vector = rw.clone(*op);
      vector->setOperands(operands);
      vector->getResult(0).setType(projection.type(op->getResult(0).getType()));
      projection.vectors[op->getResult(0)] = vector->getResult(0);
    } else {
      rw.clone(*op, projection.scalar);
    }
    return success();
  }
  PointProjection &projection;
};

struct VectorizeMemberStrip : OpRewritePattern<scf::ForOp> {
  VectorizeMemberStrip(MLIRContext *ctx, const RowMachine &machine,
                       const CallFacts &facts)
      : OpRewritePattern(ctx), machine(machine), facts(facts) {}

  LogicalResult matchAndRewrite(scf::ForOp loop, PatternRewriter &rw) const override {
    auto fn = loop->getParentOfType<func::FuncOp>();
    if (!ownerTask(fn) || !fn.front().front().isAncestor(loop))
      return failure();
    auto plan = planStrip(loop, fn, machine, facts);
    if (!plan)
      return rw.notifyMatchFailure(loop, "requires independent contiguous reads/writes or a reorderable carry");

    shared::hoistOwnerScalars(loop, [](Operation *op) {
      return op->hasAttr("cpu.owner_inv_j");
    });
    Location loc = loop.getLoc();
    auto strip = shared::stripMineOwner(rw, loop, plan->width);
    for (StringRef attr : {"cpu.simd_inner_loop", "cpu.simd_exact_multiple",
                           "cpu.inner_vector", "cpu.group_inner_vector"})
      strip.tiles->removeAttr(attr);
    auto points = strip.points;
    // Carries outside the strip retain their original types. The points
    // region only determines the parallel contribution to one strip.
    rw.setInsertionPoint(points);
    Value base = points.getLowerBound();
    PointProjection projection{*plan, points, Value(), IRMapping(),
                               DenseMap<Value, Value>()};
    projection.scalar.map(points.getInductionVar(), base);
    if (!plan->full) {
      Value count = rw.create<arith::SubIOp>(loc, points.getUpperBound(), base);
      projection.mask = rw.create<vector::CreateMaskOp>(
          loc, projection.type(rw.getI1Type()), ValueRange{count});
    }

    RewritePatternSet patterns(rw.getContext());
    patterns.add<ProjectTransfer<memref::LoadOp>, ProjectTransfer<memref::StoreOp>,
                 ProjectElementwise>(rw.getContext(), projection);
    walkAndApplyPatterns(points, FrozenRewritePatternSet(std::move(patterns)));

    rw.setInsertionPoint(points);
    SmallVector<Value> yields;
    for (auto [reduction, initial] :
         llvm::zip_equal(plan->reductions, points.getInitArgs())) {
      Value term = projection.vectorize(rw, loc, reduction.term);
      if (projection.mask) {
        Value identity = rw.create<arith::ConstantOp>(loc, reduction.identity);
        Value neutral = rw.create<vector::BroadcastOp>(loc, term.getType(), identity);
        term = rw.create<arith::SelectOp>(loc, projection.mask, term, neutral);
      }
      auto flags = kir::getFastMathFlags(reduction.combiner);
      if (isa<FloatType>(initial.getType()))
        flags = flags | arith::FastMathFlags::reassoc;
      yields.push_back(
          rw.create<vector::ReductionOp>(loc, reduction.kind, term, initial, flags));
    }
    rw.replaceOp(points, yields);
    return success();
  }

  const RowMachine &machine;
  const CallFacts &facts;
};
} // namespace

void addMemberVectorPattern(RewritePatternSet &patterns,
                            const compilerinfra::TargetProfile &profile) {
  auto *machine = profile.services.get<RowMachine>();
  auto *facts = profile.services.get<CallFacts>();
  if (machine && facts)
    patterns.add<VectorizeMemberStrip>(patterns.getContext(), *machine, *facts);
}
} // namespace intentdsl::cpu
