#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "compilerinfra/Proofs.h"
#include "intentdsl/levels/structured/shared/ir/Moments.h"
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
  Operation *prefix = nullptr;
  Value prefixTerm;
  Value momentSample;
  DenseSet<Operation *> momentInputs;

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
  DenseSet<Value> varying(body.getArguments().begin(), body.getArguments().end());
  for (Operation &op : body)
    if (llvm::any_of(op.getOperands(), [&](Value v) { return varying.contains(v); }))
      varying.insert(op.getResults().begin(), op.getResults().end());
  for (Operation &op : llvm::reverse(body)) {
    for (Value v : op.getResults())
      live.erase(v);
    for (Value v : op.getOperands()) {
      if (!varying.contains(v) || v.getType().isIndex())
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
  if (loop.getNumRegionIterArgs() == 0 &&
      machine.narrowOwnerVectorLanes > width) {
    unsigned transferBits = 0;
    for (Operation &op : body) {
      if (auto load = dyn_cast<memref::LoadOp>(op);
          load && varying.contains(load.getResult()))
        transferBits = std::max(transferBits, elementBits(load.getType()));
      if (auto store = dyn_cast<memref::StoreOp>(op))
        transferBits = std::max(transferBits, elementBits(store.getValue().getType()));
    }
    // Widening a narrow transfer for arithmetic can use several registers.
    // Keep the full memory packet when its intermediates fit the register file.
    if (transferBits && transferBits < widest)
      width = std::min<int64_t>(machine.narrowOwnerVectorLanes,
                                machine.vectorBits / transferBits);
  }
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

bool isWidthMultiple(func::FuncOp fn, Value value, int64_t width) {
  if (auto n = staticCpuIndexVal(fn, value))
    return *n % width == 0;
  if (auto mul = value.getDefiningOp<arith::MulIOp>())
    return isWidthMultiple(fn, mul.getLhs(), width) ||
           isWidthMultiple(fn, mul.getRhs(), width);
  return false;
}

bool scalarElementwise(Operation &op) {
  return op.getNumRegions() == 0 && op.getNumResults() == 1 &&
         op.hasTrait<OpTrait::Vectorizable>() && isMemoryEffectFree(&op) &&
         elementBits(op.getResult(0).getType()) &&
         llvm::all_of(op.getOperandTypes(), elementBits);
}

bool projectableBranch(Block &block) {
  for (Operation &op : block.without_terminator()) {
    // Every load and store receives its own mask. The same access analysis
    // used for straight-line points checks their relative ordering.
    if (isa<memref::LoadOp, memref::StoreOp>(op))
      continue;
    if (!scalarElementwise(op) || !isSpeculatable(&op))
      return false;
  }
  return true;
}

std::optional<unsigned> argumentSlot(func::FuncOp fn, Value v) {
  auto arg = dyn_cast<BlockArgument>(v);
  if (!arg || arg.getOwner() != &fn.front())
    return std::nullopt;
  unsigned slot = arg.getArgNumber();
  if (auto source = fn.getArgAttrOfType<IntegerAttr>(slot, "kir.source"))
    slot = source.getInt();
  return slot;
}

std::optional<int64_t> aliasGroup(const CallFacts &facts, unsigned slot) {
  auto *record = slot < facts.arguments.size()
                     ? facts.arguments[slot].getAsObject()
                     : nullptr;
  return record ? record->getInteger("alias_group") : std::nullopt;
}

struct Access {
  Value view;
  ValueRange indices;
  bool write;
};

// Peel constant shifts while keeping the remaining coordinate as an SSA value.
// Use unsigned arithmetic to model wrapping index arithmetic.
std::pair<Value, uint64_t> offsetFromBase(func::FuncOp fn, Value index) {
  uint64_t offset = 0;
  while (index) {
    if (auto constant = staticCpuIndexVal(fn, index))
      return {Value(), offset + uint64_t(*constant)};
    if (auto add = index.getDefiningOp<arith::AddIOp>()) {
      if (auto rhs = staticCpuIndexVal(fn, add.getRhs())) {
        offset += uint64_t(*rhs);
        index = add.getLhs();
        continue;
      }
      if (auto lhs = staticCpuIndexVal(fn, add.getLhs())) {
        offset += uint64_t(*lhs);
        index = add.getRhs();
        continue;
      }
    }
    if (auto sub = index.getDefiningOp<arith::SubIOp>())
      if (auto rhs = staticCpuIndexVal(fn, sub.getRhs())) {
        offset -= uint64_t(*rhs);
        index = sub.getLhs();
        continue;
      }
    break;
  }
  return {index, offset};
}

bool independentStreams(const Access &a, const Access &b, func::FuncOp fn,
                        const StripPlan &plan) {
  if (plan.lane(a.indices.back()) != Lane::Ramp ||
      plan.lane(b.indices.back()) != Lane::Ramp)
    return false;
  uint64_t delta = 0;
  for (auto [axis, indices] : llvm::enumerate(llvm::zip_equal(a.indices, b.indices))) {
    auto [lhs, rhs] = indices;
    if (lhs == rhs)
      continue;
    auto [left, leftOffset] = offsetFromBase(fn, lhs);
    auto [right, rightOffset] = offsetFromBase(fn, rhs);
    if (left != right)
      return false;
    delta += (leftOffset - rightOffset) *
             uint64_t(dimOfCpuView(fn, a.view, "cpu.strides", axis));
  }
  // Equal starts alias only within a lane. Otherwise disjoint streams
  // need at least one strip between their physical starts.
  return delta == 0 ||
         std::min(delta, uint64_t(0) - delta) >= uint64_t(plan.width);
}

bool independentAccesses(ArrayRef<Access> accesses, func::FuncOp fn,
                         const CallFacts &facts, const StripPlan &plan) {
  auto attr = fn->getAttrOfType<StringAttr>("kir.abi");
  auto abi = llvm::json::parse(attr ? attr.getValue() : "[]");
  if (!abi)
    llvm::consumeError(abi.takeError());
  auto *slots = abi ? abi->getAsArray() : nullptr;
  auto independentOutput = [&](unsigned slot) {
    auto *entry = slots && slot < slots->size() ? (*slots)[slot].getAsObject()
                                               : nullptr;
    return entry && entry->getString("direction") == "Out";
  };
  for (const auto &writer : accesses) {
    if (!writer.write)
      continue;
    for (const auto &other : accesses) {
      if (writer.view == other.view) {
        if (!llvm::equal(writer.indices, other.indices) &&
            (other.indices.empty() || !independentStreams(writer, other, fn, plan)))
          return false;
        continue;
      }
      if (isTaskPrivateBuffer(writer.view) || isTaskPrivateBuffer(other.view))
        continue;
      auto a = argumentSlot(fn, writer.view);
      auto b = argumentSlot(fn, other.view);
      if (!a || !b || a == b)
        return false;
      auto groupA = aliasGroup(facts, *a);
      auto groupB = aliasGroup(facts, *b);
      if (groupA && groupB && *groupA >= 0 && *groupB >= 0) {
        if (groupA == groupB)
          return false;
        continue;
      }
      // Binding checks that independent Out views do not overlap any
      // other argument, even when a compile-only caller supplies no groups.
      if (!independentOutput(*a) && !independentOutput(*b))
        return false;
    }
  }
  return true;
}

std::optional<StripPlan> planStrip(scf::ForOp loop, func::FuncOp fn,
                                   const RowMachine &machine,
                                   const CallFacts &facts,
                                   PatternRewriter &rw) {
  auto reject = [&](Operation *op, StringRef reason) -> std::optional<StripPlan> {
    (void)rw.notifyMatchFailure(op, [&](Diagnostic &d) {
      d << op->getName() << ": " << reason;
    });
    return std::nullopt;
  };
  auto lo = staticCpuIndexVal(fn, loop.getLowerBound());
  auto hi = staticCpuIndexVal(fn, loop.getUpperBound());
  if (loop->hasAttr("cpu.panel_engine") || loop->hasAttr("cpu.scalar_tail") ||
      !loop.getInductionVar().getType().isIndex() ||
      staticCpuIndexVal(fn, loop.getStep()) != 1 ||
      (!lo && !loop->hasAttr("cpu.segment_member")) ||
      (lo && (*lo < 0 || (hi && *hi <= *lo))))
    return reject(loop, "requires a nonnegative unit-step index range outside panel engines");

  auto count = hi && lo ? std::optional<int64_t>(*hi - *lo) : std::nullopt;
  auto estimatedCount = count;
  if (!estimatedCount && loop->hasAttr("cpu.segment_member")) {
    Value lower = loop.getLowerBound();
    if (auto index = lower.getDefiningOp<arith::IndexCastOp>())
      lower = index.getIn();
    if (auto offset = lower.getDefiningOp<memref::LoadOp>()) {
      int64_t owners = dimOfCpuView(fn, offset.getMemref(), "cpu.shape", 0) - 1;
      if (owners > 0)
        for (auto load : loop.getBody()->getOps<memref::LoadOp>()) {
          if (load.getIndices().size() != 1 ||
              load.getIndices().front() != loop.getInductionVar())
            continue;
          int64_t items = dimOfCpuView(fn, load.getMemref(), "cpu.shape", 0);
          if (items > 0) {
            int64_t average = items / owners;
            estimatedCount = estimatedCount ? std::min(*estimatedCount, average)
                                            : average;
          }
        }
    }
  }
  int64_t width = stripWidth(loop, machine, estimatedCount);
  if (width < 2)
    return reject(loop, "fewer than two points fit the target vector registers");
  StripPlan plan;
  plan.width = width;
  plan.full = count && *count % width == 0;
  if (loop->hasAttr("cpu.moments") && loop.getNumRegionIterArgs() == 3) {
    for (auto delta : loop.getBody()->getOps<arith::SubFOp>())
      if (delta->hasAttr("cpu.moment_sample") &&
          delta.getRhs() == loop.getRegionIterArgs()[1])
        plan.momentSample = delta.getLhs();
    auto dependencies = [&](auto &self, Value value) -> void {
      auto *def = value.getDefiningOp();
      if (!def || def->getBlock() != loop.getBody() ||
          !plan.momentInputs.insert(def).second)
        return;
      for (Value input : def->getOperands())
        self(self, input);
    };
    if (plan.momentSample)
      dependencies(dependencies, plan.momentSample);
    if (!plan.momentSample ||
        llvm::any_of(loop.getBody()->without_terminator(), [&](Operation &op) {
          return !plan.momentInputs.contains(&op) && !isMemoryEffectFree(&op);
        }))
      return reject(loop, "expected a Welford update over one read-only sample");
  }
  if (loop.getNumRegionIterArgs() == 1) {
    Value carry = loop.getRegionIterArgs().front();
    Value next = loop.getBody()->getTerminator()->getOperand(0);
    Operation *update = next.getDefiningOp();
    if (carry.hasOneUse() && update && update->getBlock() == loop.getBody() &&
        !next.hasOneUse() && shared::isReorderableSum(update, loop) &&
        carry.getType().isIntOrFloat()) {
      unsigned carried = update->getOperand(0) == carry ? 0 : 1;
      if (update->getOperand(carried) == carry &&
          update->getOperand(1 - carried) != carry) {
        plan.prefix = update;
        plan.prefixTerm = update->getOperand(1 - carried);
      }
    }
  }
  DenseSet<Operation *> combiners;
  for (unsigned i = 0; i < loop.getNumRegionIterArgs(); ++i) {
    if (plan.prefix || plan.momentSample)
      break;
    SmallVector<Operation *, 2> chain;
    Value term = matchReduction(loop.getRegionIterArgs(), i, chain);
    if (!term || chain.size() != 1 || !term.getType().isIntOrFloat())
      return reject(loop, "carry is not a single scalar reduction");
    auto kind = shared::reorderableReduction(chain.front(), loop);
    auto identity = arith::getNeutralElement(chain.front());
    if (!kind || !identity)
      return reject(chain.front(), "carry has no permitted reduction or neutral element");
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
  DenseSet<Value> alignedRamps;
  DenseSet<Value> nonnegativeRamps;
  std::optional<compilerinfra::IntegerRangeContext> ranges;
  if (lo && *lo % width == 0)
    alignedRamps.insert(loop.getInductionVar());
  if (lo && *lo >= 0)
    nonnegativeRamps.insert(loop.getInductionVar());
  SmallVector<Access> accesses;
  bool hasTransfer = false;
  bool hasWrite = false;
  SmallVector<Operation *> points;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (plan.momentSample && !plan.momentInputs.contains(&op))
      continue;
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      if (!llvm::all_of(branch.getResultTypes(), elementBits) ||
          !projectableBranch(*branch.thenBlock()) ||
          (branch.elseBlock() && !projectableBranch(*branch.elseBlock())))
        return reject(&op, "branch requires speculatable elementwise operations and isolated memory effects");
      for (Region &region : branch->getRegions())
        if (!region.empty())
          for (Operation &nested : region.front().without_terminator())
            points.push_back(&nested);
    }
    points.push_back(&op);
  }
  for (size_t i = 0; i < points.size(); ++i) {
    Operation &op = *points[i];
    if (&op == plan.prefix) {
      plan.lanes[op.getResult(0)] = Lane::Varying;
      continue;
    }
    if (combiners.contains(&op))
      continue;
    if (isa<scf::IfOp>(op)) {
      for (Value v : op.getResults())
        plan.lanes[v] = Lane::Varying;
      continue;
    }
    if (auto inner = dyn_cast<scf::ForOp>(op)) {
      if (inner->getParentOp() != loop || inner->hasAttr("cpu.panel_engine") ||
          inner.getNumRegionIterArgs() != 1 ||
          !inner.getResult(0).getType().isIntOrFloat() ||
          llvm::any_of(inner.getOperands().take_front(3), [&](Value v) {
            return plan.lane(v) != Lane::Uniform;
          }) ||
          !llvm::all_of(inner.getBody()->without_terminator(), [](Operation &op) {
            return isa<memref::LoadOp>(op) || scalarElementwise(op);
          }))
        return reject(inner, "nested loop needs uniform bounds and a read-only scalar body");
      // Each lane advances its own carry in the original iteration order.
      plan.lanes[inner.getRegionIterArgs().front()] = Lane::Varying;
      plan.lanes[inner.getResult(0)] = Lane::Varying;
      SmallVector<Operation *> body;
      for (Operation &nested : inner.getBody()->without_terminator())
        body.push_back(&nested);
      points.insert(points.begin() + i + 1, body.begin(), body.end());
      continue;
    }
    if (op.getNumRegions() || op.hasAttr("cpu.panel_engine"))
      return reject(&op, "points operation has a region or a panel engine");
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
      bool guarded = isa<scf::IfOp>(op.getParentOp());
      if (uniform && guarded)
        return reject(&op, "guarded uniform access requires a scalar branch");
      if (guarded && count &&
          (*count < 4 || (*count < 2 * width && !machine.maskedContiguousLoads)))
        return reject(&op, "a short guarded range would scalarize memory in every strip");
      if (machine.scalarizesMaskedReads && loop->hasAttr("cpu.segment_member") &&
          !plan.full && !plan.reductions.empty() && !indices.empty() &&
          plan.lane(indices.back()) == Lane::Varying)
        return reject(&op, "a masked segment gather would reconstruct the reduction vector lane by lane");
      // Transfers and gathers vary only along the last dimension. Stores
      // require a ramp so distinct lanes cannot publish to the same element.
      if ((!uniform || write) &&
          (indices.empty() || plan.lane(indices.back()) == Lane::Uniform ||
           (write && plan.lane(indices.back()) != Lane::Ramp) ||
           dimOfCpuView(fn, view, "cpu.strides", indices.size() - 1) != 1 ||
           !llvm::all_of(indices.drop_back(),
               [&](Value v) { return plan.lane(v) == Lane::Uniform; })))
        return reject(&op, "access requires a unit-stride last dimension and independent stores");
      if (!uniform && !elementBits(cast<MemRefType>(view.getType()).getElementType()))
        return reject(&op, "memory element type cannot be projected");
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
    if (lane == Lane::Ramp && isa<arith::AddIOp>(op)) {
      auto x = op.getOperand(0), y = op.getOperand(1);
      if (plan.lane(y) == Lane::Ramp)
        std::swap(x, y);
      if (alignedRamps.contains(x) && isWidthMultiple(fn, y, width))
        alignedRamps.insert(op.getResult(0));
    }
    // A partition boundary aligned to the strip leaves the quotient uniform
    // and the remainder a ramp (e.g. the packed bytes in a quantized dot).
    if (isa<arith::DivUIOp, arith::DivSIOp, arith::FloorDivSIOp,
            arith::RemUIOp, arith::RemSIOp>(op) &&
        alignedRamps.contains(op.getOperand(0))) {
      auto divisor = staticCpuIndexVal(fn, op.getOperand(1));
      Value numerator = op.getOperand(0);
      bool nonnegative = nonnegativeRamps.contains(numerator);
      bool unsignedOp = isa<arith::DivUIOp, arith::RemUIOp>(op);
      if (divisor && *divisor > 0 && *divisor % width == 0 &&
          !unsignedOp && !nonnegative) {
        if (!ranges)
          ranges.emplace(fn);
        auto range = ranges->query(numerator);
        nonnegative = range && !range->smin().isNegative();
      }
      if (divisor && *divisor > 0 && *divisor % width == 0 &&
          (unsignedOp || nonnegative)) {
        if (isa<arith::RemUIOp, arith::RemSIOp>(op)) {
          lane = Lane::Ramp;
          alignedRamps.insert(op.getResult(0));
          nonnegativeRamps.insert(op.getResult(0));
        } else {
          lane = Lane::Uniform;
        }
      }
    }
    if (lane != Lane::Uniform && !scalarElementwise(op))
      return reject(&op, "varying operation has no scalar elementwise vector form");
    if (lane != Lane::Uniform && !plan.full && !isSpeculatable(&op))
      return reject(&op, "operation cannot be speculated on inactive tail lanes");
    if (lane == Lane::Uniform && !isMemoryEffectFree(&op))
      return reject(&op, "uniform operation has memory effects");
    for (Value v : op.getResults())
      plan.lanes[v] = lane;
  }
  if (!hasTransfer || (!hasWrite && plan.reductions.empty() && !plan.momentSample))
    return reject(loop, "no varying memory access with a store or reduction");
  if (plan.prefix && plan.lane(plan.prefixTerm) == Lane::Uniform)
    return reject(plan.prefix, "prefix requires lane contributions");
  if (hasWrite && !independentAccesses(accesses, fn, facts, plan))
    return reject(loop, "cannot prove memory accesses independent across points");
  return plan;
}

struct PointProjection {
  const StripPlan &plan;
  scf::ForOp points;
  Operation *insertionPoint;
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
    if (op->getParentOp() != projection.points ||
        (projection.plan.momentSample && !projection.plan.momentInputs.contains(op)))
      return failure();
    return project(op, rw);
  }
  LogicalResult project(MemoryOp op, PatternRewriter &rw) const {
    OpBuilder::InsertionGuard guard(rw);
    rw.setInsertionPoint(projection.insertionPoint);
    auto loc = op.getLoc();
    auto mem = projection.scalar.lookupOrDefault(op.getMemRef());
    if constexpr (std::is_same_v<MemoryOp, memref::LoadOp>) {
      if (projection.plan.lane(op.getResult()) == Lane::Uniform) {
        auto load = cast<memref::LoadOp>(rw.clone(*op, projection.scalar));
        projection.scalar.map(op.getResult(), load.getResult());
        return success();
      }
    }
    SmallVector<Value> idx;
    for (Value v : op.getIndices().drop_back())
      idx.push_back(projection.scalar.lookupOrDefault(v));
    if constexpr (std::is_same_v<MemoryOp, memref::LoadOp>) {
      if (projection.plan.lane(op.getIndices().back()) == Lane::Varying) {
        Type element = op.getResult().getType();
        auto type = projection.type(element);
        idx.push_back(rw.create<arith::ConstantIndexOp>(loc, 0));
        Value points = projection.vectorize(rw, loc, op.getIndices().back());
        Value mask = projection.mask;
        if (!mask) {
          Value active = rw.create<arith::ConstantOp>(loc, rw.getBoolAttr(true));
          mask = rw.create<vector::BroadcastOp>(
              loc, projection.type(rw.getI1Type()), active);
        }
        Value zero = rw.create<arith::ConstantOp>(loc, rw.getZeroAttr(element));
        Value pad = rw.create<vector::BroadcastOp>(loc, type, zero);
        auto gather = rw.create<vector::GatherOp>(loc, type, mem, idx, points,
                                                  mask, pad);
        if (auto common = op->getAttr("cpu.owner_common"))
          gather->setAttr("cpu.owner_common", common);
        projection.vectors[op.getResult()] = gather;
        return success();
      }
    }
    idx.push_back(projection.scalar.lookupOrDefault(op.getIndices().back()));
    auto map = AffineMap::get(idx.size(), 0, rw.getAffineDimExpr(idx.size() - 1));
    auto inBounds = rw.getBoolArrayAttr({projection.plan.full});
    if constexpr (std::is_same_v<MemoryOp, memref::LoadOp>) {
      Type element = op.getResult().getType();
      Value pad = rw.create<arith::ConstantOp>(loc, rw.getZeroAttr(element));
      auto out = rw.create<vector::TransferReadOp>(
          loc, projection.type(element), mem, idx, map, pad, projection.mask,
          inBounds);
      if (auto common = op->getAttr("cpu.owner_common"))
        out->setAttr("cpu.owner_common", common);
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
    if (op->getParentOp() != projection.points || isa<scf::IfOp>(op) ||
        (projection.plan.momentSample && !projection.plan.momentInputs.contains(op)))
      return failure();
    return project(op, rw);
  }
  LogicalResult project(Operation *op, PatternRewriter &rw) const {
    if (op->hasTrait<OpTrait::IsTerminator>() ||
        llvm::any_of(projection.plan.reductions,
                     [&](const Reduction &r) { return r.combiner == op; }))
      return failure();
    OpBuilder::InsertionGuard guard(rw);
    rw.setInsertionPoint(projection.insertionPoint);
    if (op == projection.plan.prefix) {
      auto loc = op->getLoc();
      Value term = projection.vectorize(rw, loc, projection.plan.prefixTerm);
      auto type = projection.type(op->getResult(0).getType());
      Value carry = projection.points.getInitArgs().front();
      TypedAttr identity = rw.getZeroAttr(type.getElementType());
      if (auto fp = dyn_cast<FloatType>(type.getElementType()))
        identity = FloatAttr::get(fp, APFloat::getZero(fp.getFloatSemantics(), true));
      Value zero = rw.create<arith::ConstantOp>(loc, identity);
      Value zeros = rw.create<vector::BroadcastOp>(loc, type, zero);
      if (projection.mask)
        term = rw.create<arith::SelectOp>(loc, projection.mask, term, zeros);
      auto add = [&](Value x, Value y) -> Value {
        if (auto fp = dyn_cast<arith::AddFOp>(op))
          return rw.create<arith::AddFOp>(loc, x, y, fp.getFastmath());
        return rw.create<arith::AddIOp>(loc, x, y);
      };
      int64_t width = type.getNumElements();
      // Hillis--Steele: after each round, double the number of consecutive
      // contributors represented by each lane.
      for (int64_t distance = 1; distance < width; distance *= 2) {
        SmallVector<int64_t> lanes;
        for (int64_t i = 0; i < width; ++i)
          lanes.push_back(i < distance ? width : i - distance);
        Value before = rw.create<vector::ShuffleOp>(loc, term, zeros, lanes);
        term = add(before, term);
      }
      Value base = rw.create<vector::BroadcastOp>(loc, type, carry);
      projection.vectors[op->getResult(0)] = add(base, term);
      return success();
    }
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

struct ProjectFor : OpRewritePattern<scf::ForOp> {
  ProjectFor(MLIRContext *ctx, PointProjection &projection)
      : OpRewritePattern(ctx, 2), projection(projection) {}

  LogicalResult matchAndRewrite(scf::ForOp op, PatternRewriter &rw) const override {
    if (op->getParentOp() != projection.points || op.getNumResults() != 1 ||
        projection.plan.lane(op.getResult(0)) != Lane::Varying)
      return failure();
    OpBuilder::InsertionGuard guard(rw);
    rw.setInsertionPoint(projection.points);
    auto loc = op.getLoc();
    Value init = projection.vectorize(rw, loc, op.getInitArgs().front());
    auto scalar = [&](Value v) { return projection.scalar.lookupOrDefault(v); };
    auto projected = rw.create<scf::ForOp>(
        loc, scalar(op.getLowerBound()), scalar(op.getUpperBound()),
        scalar(op.getStep()), init,
        [&](OpBuilder &b, Location loc, Value iv, ValueRange carry) {
          b.create<scf::YieldOp>(loc, carry);
        });
    projection.scalar.map(op.getInductionVar(), projected.getInductionVar());
    projection.vectors[op.getRegionIterArgs().front()] =
        projected.getRegionIterArgs().front();
    auto yield = cast<scf::YieldOp>(projected.getBody()->getTerminator());
    projection.insertionPoint = yield;
    for (Operation &nested : op.getBody()->without_terminator()) {
      LogicalResult result = failure();
      if (auto load = dyn_cast<memref::LoadOp>(nested))
        result = ProjectTransfer<memref::LoadOp>(rw.getContext(), projection)
                     .project(load, rw);
      else
        result = ProjectElementwise(rw.getContext(), projection).project(&nested, rw);
      assert(succeeded(result) && "validated nested loop operation");
      (void)result;
    }
    rw.setInsertionPoint(yield);
    Value next = projection.vectorize(rw, loc, op.getYieldedValues().front());
    rw.modifyOpInPlace(yield, [&] { yield->setOperand(0, next); });
    projection.insertionPoint = projection.points;
    projection.vectors[op.getResult(0)] = projected.getResult(0);
    return success();
  }

  PointProjection &projection;
};

struct ProjectIf : OpRewritePattern<scf::IfOp> {
  ProjectIf(MLIRContext *ctx, PointProjection &projection)
      : OpRewritePattern(ctx, 2), projection(projection) {}

  LogicalResult matchAndRewrite(scf::IfOp op, PatternRewriter &rw) const override {
    auto loc = op.getLoc();
    OpBuilder::InsertionGuard guard(rw);
    rw.setInsertionPoint(projection.points);
    Value condition = projection.vectorize(rw, loc, op.getCondition());
    Value originalMask = projection.mask;
    auto projectBranch = [&](Block *block, Value active) {
      SmallVector<Value> results;
      if (!block)
        return results;
      projection.mask = originalMask ? rw.create<arith::AndIOp>(
                                           loc, originalMask, active).getResult()
                                     : active;
      for (Operation &nested : block->without_terminator()) {
        LogicalResult projected = failure();
        if (auto load = dyn_cast<memref::LoadOp>(nested))
          projected = ProjectTransfer<memref::LoadOp>(rw.getContext(), projection)
                          .project(load, rw);
        else if (auto store = dyn_cast<memref::StoreOp>(nested))
          projected = ProjectTransfer<memref::StoreOp>(rw.getContext(), projection)
                          .project(store, rw);
        else
          projected = ProjectElementwise(rw.getContext(), projection).project(&nested, rw);
        assert(succeeded(projected) && "validated points operation");
        (void)projected;
      }
      for (Value result : block->getTerminator()->getOperands())
        results.push_back(projection.vectorize(rw, loc, result));
      projection.mask = originalMask;
      return results;
    };
    auto whenTrue = projectBranch(op.thenBlock(), condition);
    SmallVector<Value> whenFalse;
    if (op.elseBlock()) {
      Value ones = rw.create<arith::ConstantOp>(loc, rw.getBoolAttr(true));
      Value all = rw.create<vector::BroadcastOp>(loc, condition.getType(), ones);
      Value inverse = rw.create<arith::XOrIOp>(loc, condition, all);
      whenFalse = projectBranch(op.elseBlock(), inverse);
    }
    for (auto [result, yes, no] : llvm::zip_equal(op.getResults(), whenTrue, whenFalse))
      projection.vectors[result] = rw.create<arith::SelectOp>(loc, condition, yes, no);
    return success();
  }

  PointProjection &projection;
};

struct TransposeMemberTile : OpRewritePattern<scf::ForOp> {
  TransposeMemberTile(MLIRContext *ctx, const RowMachine &machine,
                      const CallFacts &facts)
      : OpRewritePattern(ctx, 2), machine(machine), facts(facts) {}

  LogicalResult matchAndRewrite(scf::ForOp loop, PatternRewriter &rw) const override {
    auto fn = loop->getParentOfType<func::FuncOp>();
    Operation *owner = loop->getParentOp();
    if (!ownerTask(fn) || owner->getName().getStringRef() != "cpu.owner_space" ||
        owner->getRegion(0).front().getNumArguments() != 1 ||
        loop.getNumRegionIterArgs() != 0 ||
        std::distance(loop.getBody()->begin(), loop.getBody()->end()) != 3 ||
        staticCpuIndexVal(fn, loop.getLowerBound()) != 0 ||
        staticCpuIndexVal(fn, loop.getStep()) != 1)
      return failure();
    auto read = dyn_cast<memref::LoadOp>(loop.getBody()->front());
    auto write = dyn_cast<memref::StoreOp>(loop.getBody()->front().getNextNode());
    Value row = owner->getRegion(0).front().getArgument(0);
    Value column = loop.getInductionVar();
    if (!read || !write || write.getValue() != read ||
        dimOfCpuView(fn, read.getMemref(), "cpu.strides", 1) != 1 ||
        dimOfCpuView(fn, write.getMemref(), "cpu.strides", 1) != 1)
      return failure();
    bool outputRows = llvm::equal(read.getIndices(), ValueRange{column, row}) &&
                      llvm::equal(write.getIndices(), ValueRange{row, column});
    if (!outputRows &&
        (!llvm::equal(read.getIndices(), ValueRange{row, column}) ||
         !llvm::equal(write.getIndices(), ValueRange{column, row})))
      return failure();
    auto input = argumentSlot(fn, read.getMemref());
    auto output = argumentSlot(fn, write.getMemref());
    if (!input || !output || input == output)
      return failure();
    auto sourceGroup = aliasGroup(facts, *input), outputGroup = aliasGroup(facts, *output);
    if (!sourceGroup || !outputGroup || *sourceGroup < 0 || *outputGroup < 0 ||
        sourceGroup == outputGroup)
      return failure();
    int64_t rows = dimOfCpuView(fn, outputRows ? write.getMemref() : read.getMemref(),
                               "cpu.shape", 0);
    auto columns = staticCpuIndexVal(fn, loop.getUpperBound());
    auto element = read.getType();
    if (!columns || rows <= 0 || !element.isIntOrFloat())
      return failure();
    unsigned bits = elementBits(element);
    int64_t budget = std::min({int64_t(8), machine.vectorBits / bits,
                               int64_t(machine.ownerRegisters / 2), rows, *columns});
    if (budget < 4)
      return rw.notifyMatchFailure(loop, "a register tile needs four contiguous lanes");
    int64_t tile = llvm::bit_floor(static_cast<uint64_t>(budget));
    int64_t fullRows = rows / tile * tile, fullColumns = *columns / tile * tile;
    Location loc = loop.getLoc();
    Value step = rw.create<arith::ConstantIndexOp>(loc, tile);
    Value columnsEnd = rw.create<arith::ConstantIndexOp>(loc, fullColumns);
    Value remainder = rw.create<arith::RemUIOp>(loc, row, step);
    Value head = rw.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::eq, remainder, loop.getLowerBound());
    scf::IfOp region;
    if (fullRows != rows) {
      Value rowsEnd = rw.create<arith::ConstantIndexOp>(loc, fullRows);
      Value active =
          rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, row, rowsEnd);
      region = rw.create<scf::IfOp>(loc, active, /*withElseRegion=*/true);
      rw.setInsertionPoint(region.thenYield());
    }
    auto leader = rw.create<scf::IfOp>(loc, head, /*withElseRegion=*/false);
    rw.setInsertionPoint(leader.thenYield());
    auto blocks = rw.create<scf::ForOp>(loc, loop.getLowerBound(), columnsEnd, step);
    rw.setInsertionPoint(blocks.getBody()->getTerminator());
    auto type = VectorType::get({tile, tile}, element);
    auto map = rw.getMultiDimIdentityMap(2);
    auto inBounds = rw.getBoolArrayAttr({true, true});
    Value pad = rw.create<arith::ConstantOp>(loc, rw.getZeroAttr(element));
    Value col = blocks.getInductionVar();
    SmallVector<Value> src = outputRows ? SmallVector<Value>{col, row}
                                        : SmallVector<Value>{row, col};
    SmallVector<Value> dst{src[1], src[0]};
    Value packet = rw.create<vector::TransferReadOp>(
        loc, type, read.getMemref(), src, map, pad, Value(), inBounds);
    Value transposed =
        rw.create<vector::TransposeOp>(loc, packet, ArrayRef<int64_t>{1, 0});
    transposed.getDefiningOp()->setAttr("cpu.register_transpose", rw.getUnitAttr());
    rw.create<vector::TransferWriteOp>(loc, Type{}, transposed, write.getMemref(),
                                       dst, map, Value(), inBounds);
    if (fullColumns != *columns) {
      rw.setInsertionPoint(leader.thenYield());
      Value end = rw.create<arith::AddIOp>(loc, row, step);
      auto fringe = rw.create<scf::ForOp>(loc, row, end, loop.getStep());
      rw.setInsertionPoint(fringe.getBody()->getTerminator());
      IRMapping remap;
      remap.map(row, fringe.getInductionVar());
      remap.map(loop.getLowerBound(), columnsEnd);
      rw.clone(*loop, remap);
    }
    if (region) {
      rw.setInsertionPoint(region.elseYield());
      rw.clone(*loop);
    }
    rw.eraseOp(loop);
    return success();
  }
  const RowMachine &machine;
  const CallFacts &facts;
};

struct VectorizeMemberStrip : OpRewritePattern<scf::ForOp> {
  VectorizeMemberStrip(MLIRContext *ctx, const RowMachine &machine,
                       const CallFacts &facts)
      : OpRewritePattern(ctx), machine(machine), facts(facts) {}

  void emitMoments(PatternRewriter &rw, shared::OwnerStrip strip,
                   PointProjection &projection, Value samples) const {
    using shared::Moments;
    Location loc = strip.tiles.getLoc();
    auto like = [&](Value value, Type type) -> Value {
      return rw.create<vector::BroadcastOp>(loc, type, value);
    };
    auto select = [&](Value mask, Value yes, Value no) -> Value {
      return rw.create<arith::SelectOp>(loc, mask, yes, no);
    };
    auto merge = [&](Moments x, Moments y) {
      return shared::mergeMoments(rw, loc, x, y, like, select);
    };
    rw.setInsertionPoint(strip.tiles);
    SmallVector<Value> seeds;
    for (Value seed : strip.tiles.getInitArgs())
      seeds.push_back(like(seed, projection.type(seed.getType())));
    auto carries = rw.create<scf::ForOp>(
        loc, strip.tiles.getLowerBound(), strip.tiles.getUpperBound(),
        strip.tiles.getStep(), seeds);
    rw.setInsertionPoint(strip.points);
    auto counts = projection.type(rw.getI32Type());
    Value one = rw.create<arith::ConstantIntOp>(loc, 1, 32);
    Value size = like(one, counts);
    if (projection.mask)
      size = select(projection.mask, size, seeds[0]);

    rw.eraseOp(strip.tiles.getBody()->getTerminator());
    rw.eraseOp(strip.points);
    SmallVector<Value> args{carries.getInductionVar()};
    llvm::append_range(args, strip.tiles.getInitArgs());
    rw.mergeBlocks(strip.tiles.getBody(), carries.getBody(), args);
    rw.setInsertionPointToEnd(carries.getBody());
    auto acc = carries.getRegionIterArgs();
    auto updated = merge({acc[0], acc[1], acc[2]}, {size, samples, seeds[2]});
    rw.create<scf::YieldOp>(loc, updated);

    rw.setInsertionPoint(strip.tiles);
    Moments lanes{carries.getResult(0), carries.getResult(1), carries.getResult(2)};
    int64_t width = counts.getNumElements();
    for (int64_t distance = 1; distance < width; distance *= 2) {
      SmallVector<int64_t> positions;
      for (int64_t i = 0; i < width; ++i)
        positions.push_back(i ^ distance);
      Moments neighbor;
      for (auto [target, lane] : llvm::zip_equal(neighbor, lanes))
        target = rw.create<vector::ShuffleOp>(loc, lane, lane, positions);
      lanes = merge(lanes, neighbor);
    }
    SmallVector<Value> results;
    for (Value value : lanes)
      results.push_back(rw.create<vector::ExtractOp>(loc, value, 0));
    rw.replaceOp(strip.tiles, results);
  }

  LogicalResult matchAndRewrite(scf::ForOp loop, PatternRewriter &rw) const override {
    auto fn = loop->getParentOfType<func::FuncOp>();
    if (!ownerTask(fn) || !fn.front().front().isAncestor(loop))
      return failure();
    auto plan = planStrip(loop, fn, machine, facts, rw);
    if (!plan)
      return failure();

    if (!plan->reductions.empty()) {
      SmallVector<arith::MulIOp> candidateMuls;
      for (Operation &op : loop.getBody()->without_terminator())
        if (auto mul = dyn_cast<arith::MulIOp>(op);
            mul && mul.getType().isInteger(32) &&
            plan->lane(mul.getResult()) == Lane::Varying)
          candidateMuls.push_back(mul);
      if (!candidateMuls.empty()) {
        auto intInterval = [](auto &self, Value v,
                              unsigned depth) -> std::optional<std::pair<int64_t, int64_t>> {
          if (depth > 12 || !v.getType().isSignlessInteger())
            return std::nullopt;
          unsigned bw = v.getType().getIntOrFloatBitWidth();
          if (bw > 32)
            return std::nullopt;
          if (auto cst = v.getDefiningOp<arith::ConstantIntOp>()) {
            int64_t c = cst.getValue()
                            ? cast<IntegerAttr>(cst.getValue()).getValue().getSExtValue()
                            : 0;
            return std::make_pair(c, c);
          }
          Operation *op = v.getDefiningOp();
          if (!op)
            return std::nullopt;
          if (auto ext = dyn_cast<arith::ExtSIOp>(op)) {
            unsigned sbw = ext.getIn().getType().getIntOrFloatBitWidth();
            if (sbw >= 1 && sbw <= 16)
              return std::make_pair(-(int64_t(1) << (sbw - 1)),
                                    (int64_t(1) << (sbw - 1)) - 1);
            return std::nullopt;
          }
          if (auto ext = dyn_cast<arith::ExtUIOp>(op)) {
            unsigned sbw = ext.getIn().getType().getIntOrFloatBitWidth();
            if (sbw >= 1 && sbw <= 16)
              return std::make_pair(int64_t(0), (int64_t(1) << sbw) - 1);
            return std::nullopt;
          }
          if (auto andOp = dyn_cast<arith::AndIOp>(op)) {
            auto a = self(self, andOp.getLhs(), depth + 1);
            auto b = self(self, andOp.getRhs(), depth + 1);
            if (a && b && a->first >= 0 && b->first >= 0)
              return std::make_pair(int64_t(0), std::min(a->second, b->second));
            if (b && b->first >= 0)
              return std::make_pair(int64_t(0), b->second);
            if (a && a->first >= 0)
              return std::make_pair(int64_t(0), a->second);
            return std::nullopt;
          }
          if (auto orOp = dyn_cast<arith::OrIOp>(op)) {
            auto a = self(self, orOp.getLhs(), depth + 1);
            auto b = self(self, orOp.getRhs(), depth + 1);
            if (a && b && a->first >= 0 && b->first >= 0 &&
                a->second <= 32767 && b->second <= 32767)
              return std::make_pair(std::max(a->first, b->first),
                                    a->second + b->second);
            return std::nullopt;
          }
          if (auto shl = dyn_cast<arith::ShLIOp>(op)) {
            auto a = self(self, shl.getLhs(), depth + 1);
            auto b = self(self, shl.getRhs(), depth + 1);
            if (a && b && a->first >= 0 && b->first >= 0 && b->second < 16 &&
                a->second <= (32767 >> b->second))
              return std::make_pair(a->first << b->first,
                                    a->second << b->second);
            return std::nullopt;
          }
          if (auto shr = dyn_cast<arith::ShRUIOp>(op)) {
            auto a = self(self, shr.getLhs(), depth + 1);
            auto b = self(self, shr.getRhs(), depth + 1);
            if (a && b && a->first >= 0 && b->first >= 0 && b->second < 32)
              return std::make_pair(a->first >> b->second,
                                    a->second >> b->first);
            return std::nullopt;
          }
          if (auto add = dyn_cast<arith::AddIOp>(op)) {
            auto a = self(self, add.getLhs(), depth + 1);
            auto b = self(self, add.getRhs(), depth + 1);
            if (a && b && std::abs(a->first) <= (1LL << 29) &&
                std::abs(a->second) <= (1LL << 29) &&
                std::abs(b->first) <= (1LL << 29) &&
                std::abs(b->second) <= (1LL << 29))
              return std::make_pair(a->first + b->first, a->second + b->second);
            return std::nullopt;
          }
          if (auto sub = dyn_cast<arith::SubIOp>(op)) {
            auto a = self(self, sub.getLhs(), depth + 1);
            auto b = self(self, sub.getRhs(), depth + 1);
            if (a && b && std::abs(a->first) <= (1LL << 29) &&
                std::abs(a->second) <= (1LL << 29) &&
                std::abs(b->first) <= (1LL << 29) &&
                std::abs(b->second) <= (1LL << 29))
              return std::make_pair(a->first - b->second, a->second - b->first);
            return std::nullopt;
          }
          if (auto mul = dyn_cast<arith::MulIOp>(op)) {
            auto a = self(self, mul.getLhs(), depth + 1);
            auto b = self(self, mul.getRhs(), depth + 1);
            if (a && b && std::abs(a->first) <= 65536 &&
                std::abs(a->second) <= 65536 && std::abs(b->first) <= 65536 &&
                std::abs(b->second) <= 65536) {
              int64_t p0 = a->first * b->first, p1 = a->first * b->second;
              int64_t p2 = a->second * b->first, p3 = a->second * b->second;
              return std::make_pair(std::min({p0, p1, p2, p3}),
                                    std::max({p0, p1, p2, p3}));
            }
            return std::nullopt;
          }
          if (auto sel = dyn_cast<arith::SelectOp>(op)) {
            auto t = self(self, sel.getTrueValue(), depth + 1);
            auto f = self(self, sel.getFalseValue(), depth + 1);
            if (t && f)
              return std::make_pair(std::min(t->first, f->first),
                                    std::max(t->second, f->second));
            return std::nullopt;
          }
          return std::nullopt;
        };
        auto fitsSignedI16 = [&](Value v) {
          auto r = intInterval(intInterval, v, 0);
          return r && r->first >= -32768 && r->second <= 32767;
        };
        struct MulNarrow {
          arith::MulIOp op;
          bool resultFitsI16;
        };
        SmallVector<MulNarrow> toNarrow;
        for (arith::MulIOp mul : candidateMuls)
          if (fitsSignedI16(mul.getLhs()) && fitsSignedI16(mul.getRhs()))
            toNarrow.push_back({mul, fitsSignedI16(mul.getResult())});
        auto isAlreadyExt16 = [](Value v) {
          if (auto s = v.getDefiningOp<arith::ExtSIOp>())
            return s.getIn().getType().getIntOrFloatBitWidth() <= 16;
          if (auto u = v.getDefiningOp<arith::ExtUIOp>())
            return u.getIn().getType().getIntOrFloatBitWidth() < 16;
          return false;
        };
        Type i16 = rw.getI16Type();
        for (auto [mul, resFits] : toNarrow) {
          OpBuilder::InsertionGuard guard(rw);
          rw.setInsertionPoint(mul);
          Location mloc = mul.getLoc();
          if (resFits) {
            Value lhs = mul.getLhs(), rhs = mul.getRhs();
            Lane lhsLane = plan->lane(lhs), rhsLane = plan->lane(rhs);
            Value lhs16 = rw.create<arith::TruncIOp>(mloc, i16, lhs);
            Value rhs16 = rw.create<arith::TruncIOp>(mloc, i16, rhs);
            Value prod16 = rw.create<arith::MulIOp>(mloc, lhs16, rhs16);
            Value ext = rw.create<arith::ExtSIOp>(mloc, mul.getType(), prod16);
            plan->lanes[lhs16] = lhsLane;
            plan->lanes[rhs16] = rhsLane;
            plan->lanes[prod16] = Lane::Varying;
            plan->lanes[ext] = Lane::Varying;
            Value oldRes = mul.getResult();
            for (auto &red : plan->reductions)
              if (red.term == oldRes)
                red.term = ext;
            rw.replaceOp(mul, ext);
          } else {
            for (unsigned idx = 0; idx < 2; ++idx) {
              Value opnd = mul->getOperand(idx);
              if (isAlreadyExt16(opnd))
                continue;
              Lane opLane = plan->lane(opnd);
              Value t16 = rw.create<arith::TruncIOp>(mloc, i16, opnd);
              Value e32 = rw.create<arith::ExtSIOp>(mloc, mul.getType(), t16);
              plan->lanes[t16] = opLane;
              plan->lanes[e32] = opLane;
              rw.modifyOpInPlace(mul, [&] { mul->setOperand(idx, e32); });
            }
          }
        }
      }
    }

    shared::hoistOwnerScalars(loop, [](Operation *) { return false; });
    Location loc = loop.getLoc();
    bool splitSegmentTail =
        !machine.maskedContiguousLoads && !machine.scalarizesMaskedReads &&
        !plan->full && loop->hasAttr("cpu.segment_member") &&
        !plan->reductions.empty() && !plan->momentSample && !plan->prefix;
    if (splitSegmentTail) {
      std::optional<int64_t> minRampExtent;
      loop.walk([&](memref::LoadOp load) {
        auto indices = load.getIndices();
        if (!indices.empty() && plan->lane(indices.back()) == Lane::Ramp) {
          int64_t ext = dimOfCpuView(fn, load.getMemref(), "cpu.shape",
                                     indices.size() - 1);
          if (ext > 0)
            minRampExtent =
                minRampExtent ? std::min(*minRampExtent, ext) : ext;
        }
      });
      rw.setInsertionPoint(loop);
      Value loVal = loop.getLowerBound(), hiVal = loop.getUpperBound();
      Value zeroIdx = rw.create<arith::ConstantIndexOp>(loc, 0);
      Value stepW = rw.create<arith::ConstantIndexOp>(loc, plan->width);
      Value hasPosSpan = rw.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::sgt, hiVal, loVal);
      Value rawSpan = rw.create<arith::SubIOp>(loc, hiVal, loVal);
      Value span = rw.create<arith::SelectOp>(loc, hasPosSpan, rawSpan, zeroIdx);
      Value fullTrips = rw.create<arith::DivUIOp>(loc, span, stepW);
      Value fullSpan = rw.create<arith::MulIOp>(loc, fullTrips, stepW);
      if (minRampExtent) {
        Value nonneg = rw.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::sge, loVal, zeroIdx);
        Value lim = rw.create<arith::ConstantIndexOp>(loc, *minRampExtent);
        Value within = rw.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::sle, hiVal, lim);
        Value safe = rw.create<arith::AndIOp>(loc, nonneg, within);
        fullSpan = rw.create<arith::SelectOp>(loc, safe, fullSpan, zeroIdx);
      }
      Value fullEnd = rw.create<arith::AddIOp>(loc, loVal, fullSpan);

      rw.setInsertionPointAfter(loop);
      auto tailLoop = rw.create<scf::ForOp>(loc, fullEnd, hiVal, loop.getStep(),
                                            loop.getResults());
      tailLoop->setAttr("cpu.scalar_tail", rw.getUnitAttr());
      if (auto reassoc = loop->getAttr("kir.reassociate"))
        tailLoop->setAttr("kir.reassociate", reassoc);
      if (!tailLoop.getBody()->empty() &&
          tailLoop.getBody()->back().hasTrait<OpTrait::IsTerminator>())
        rw.eraseOp(&tailLoop.getBody()->back());
      IRMapping tailMap;
      tailMap.map(loop.getBody()->getArguments(),
                  tailLoop.getBody()->getArguments());
      rw.setInsertionPointToStart(tailLoop.getBody());
      for (Operation &bodyOp : *loop.getBody())
        rw.clone(bodyOp, tailMap);
      for (auto [oldRes, tailRes] :
           llvm::zip_equal(loop.getResults(), tailLoop.getResults()))
        rw.replaceAllUsesExcept(oldRes, tailRes, tailLoop);
      rw.modifyOpInPlace(loop, [&] { loop.getUpperBoundMutable().assign(fullEnd); });
      plan->full = true;
    }
    auto strip = shared::stripMineOwner(rw, loop, plan->width);
    auto points = strip.points;
    // Carries outside the strip retain their original types. The points
    // region only determines the parallel contribution to one strip.
    rw.setInsertionPoint(points);
    Value base = points.getLowerBound();
    PointProjection projection{*plan, points, points, Value(), IRMapping(),
                               DenseMap<Value, Value>()};
    projection.scalar.map(points.getInductionVar(), base);
    if (!plan->full) {
      Value count = rw.create<arith::SubIOp>(loc, points.getUpperBound(), base);
      projection.mask = rw.create<vector::CreateMaskOp>(
          loc, projection.type(rw.getI1Type()), ValueRange{count});
    }

    RewritePatternSet patterns(rw.getContext());
    patterns.add<ProjectTransfer<memref::LoadOp>, ProjectTransfer<memref::StoreOp>,
                 ProjectElementwise, ProjectFor, ProjectIf>(rw.getContext(), projection);
    walkAndApplyPatterns(points, FrozenRewritePatternSet(std::move(patterns)));
    if (plan->momentSample) {
      // Only the slice producing the sample is projected. The three-state
      // update is emitted by the same Chan merge used by block's strips.
      rw.setInsertionPoint(points);
      Value value = projection.vectorize(rw, loc, plan->momentSample);
      emitMoments(rw, strip, projection, value);
      return success();
    }

    if (plan->prefix) {
      rw.setInsertionPoint(points);
      Value vector = projection.vectors.lookup(plan->prefix->getResult(0));
      OpFoldResult last = rw.getIndexAttr(plan->width - 1);
      if (projection.mask) {
        Value count = rw.create<arith::SubIOp>(loc, points.getUpperBound(), base);
        Value one = rw.create<arith::ConstantIndexOp>(loc, 1);
        last = rw.create<arith::SubIOp>(loc, count, one).getResult();
      }
      Value next = rw.create<vector::ExtractOp>(loc, vector, ArrayRef<OpFoldResult>{last});
      rw.modifyOpInPlace(strip.tiles.getBody()->getTerminator(), [&] {
        strip.tiles.getBody()->getTerminator()->setOperand(0, next);
      });
      rw.eraseOp(points);
      return success();
    }

    if (plan->reductions.empty()) {
      rw.eraseOp(points);
      return success();
    }

    // Keep independent lane carries live across strips. Horizontal reduction
    // is required only after the strip loop completes.
    auto tiles = strip.tiles;
    SmallVector<Value> initial(tiles.getInitArgs());
    SmallVector<Value> vectors;
    rw.setInsertionPoint(tiles);
    for (const auto &reduction : plan->reductions) {
      Value neutral = rw.create<arith::ConstantOp>(loc, reduction.identity);
      vectors.push_back(rw.create<vector::BroadcastOp>(
          loc, projection.type(neutral.getType()), neutral));
    }
    auto carries = rw.create<scf::ForOp>(loc, tiles.getLowerBound(),
                                        tiles.getUpperBound(), tiles.getStep(),
                                        vectors);
    for (NamedAttribute attr : tiles->getDiscardableAttrs())
      carries->setAttr(attr.getName(), attr.getValue());
    rw.setInsertionPoint(points);
    SmallVector<Value> terms;
    SmallVector<arith::FastMathFlagsAttr> flags;
    for (auto [reduction, neutral] : llvm::zip_equal(plan->reductions, vectors)) {
      Value term = projection.vectorize(rw, loc, reduction.term);
      if (projection.mask)
        term = rw.create<arith::SelectOp>(loc, projection.mask, term, neutral);
      terms.push_back(term);
      auto math = kir::getFastMathFlags(reduction.combiner);
      if (isa<FloatType>(reduction.identity.getType()))
        math = math | arith::FastMathFlags::reassoc;
      flags.push_back(arith::FastMathFlagsAttr::get(rw.getContext(), math));
    }
    rw.eraseOp(tiles.getBody()->getTerminator());
    rw.eraseOp(points);
    SmallVector<Value> args{carries.getInductionVar()};
    llvm::append_range(args, initial);
    rw.mergeBlocks(tiles.getBody(), carries.getBody(), args);
    rw.setInsertionPointToEnd(carries.getBody());
    SmallVector<Value> next;
    for (auto [reduction, term, carry, math] :
         llvm::zip_equal(plan->reductions, terms, carries.getRegionIterArgs(), flags)) {
      next.push_back(vector::makeArithReduction(rw, loc, reduction.kind, term,
                                               carry, math));
    }
    rw.create<scf::YieldOp>(loc, next);

    rw.setInsertionPoint(tiles);
    Value nonempty;
    if (!staticCpuIndexVal(fn, carries.getUpperBound()))
      nonempty = rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                         carries.getLowerBound(), carries.getUpperBound());
    SmallVector<Value> results;
    for (auto [reduction, accum, init, math] :
         llvm::zip_equal(plan->reductions, carries.getResults(), initial, flags)) {
      Value value = rw.create<vector::ReductionOp>(loc, reduction.kind, accum,
                                                    init, math.getValue());
      if (nonempty)
        value = rw.create<arith::SelectOp>(loc, nonempty, value, init);
      results.push_back(value);
    }
    rw.replaceOp(tiles, results);
    return success();
  }

  const RowMachine &machine;
  const CallFacts &facts;
};

struct VectorizeColumnPackets : OpRewritePattern<scf::ForOp> {
  VectorizeColumnPackets(MLIRContext *ctx, const RowMachine &machine,
                         const CallFacts &facts)
      : OpRewritePattern(ctx, 3), machine(machine), facts(facts) {}

  LogicalResult matchAndRewrite(scf::ForOp op,
                                PatternRewriter &rw) const override {
    auto lanes = op->getAttrOfType<IntegerAttr>("cpu.column_packets");
    auto fn = op->getParentOfType<func::FuncOp>();
    if (!ownerTask(fn) || op->getParentOp()->getName().getStringRef() !=
                              "cpu.owner_space" ||
        op->getBlock()->getNumArguments() || op.getNumResults() || !lanes ||
        lanes.getInt() < 4 ||
        lanes.getInt() != machine.vectorBits / 32)
      return failure();
    auto inner = op.getBody()->getOps<scf::ForOp>();
    auto stores = op.getBody()->getOps<memref::StoreOp>();
    if (!llvm::hasSingleElement(inner) || !llvm::hasSingleElement(stores))
      return failure();
    auto fold = *inner.begin();
    auto store = *stores.begin();
    if (fold.getNumRegionIterArgs() != 1)
      return failure();
    auto convert = store.getValue().getDefiningOp<arith::SIToFPOp>();
    auto load = dyn_cast<memref::LoadOp>(fold.getBody()->front());
    auto sum = fold.getBody()->getTerminator()->getOperand(0)
                   .getDefiningOp<arith::AddIOp>();
    auto total = staticCpuIndexVal(fn, op.getUpperBound());
    auto height = staticCpuIndexVal(fn, fold.getUpperBound());
    if (!load || !sum || !total || *total <= 0 || *total % lanes.getInt() ||
        !height || *height <= 0 ||
        !fold.getResult(0).getType().isInteger(32) ||
        std::distance(fold.getBody()->begin(), fold.getBody()->end()) != 3 ||
        std::distance(op.getBody()->begin(), op.getBody()->end()) !=
            (convert ? 4 : 3) ||
        staticCpuIndexVal(fn, op.getLowerBound()) != 0 ||
        staticCpuIndexVal(fn, op.getStep()) != 1 ||
        staticCpuIndexVal(fn, fold.getLowerBound()) != 0 ||
        staticCpuIndexVal(fn, fold.getStep()) != 1 ||
        (convert ? convert.getIn() : store.getValue()) != fold.getResult(0) ||
        sum.getLhs() != fold.getRegionIterArgs().front() || sum.getRhs() != load ||
        !llvm::equal(load.getIndices(),
                     ValueRange{fold.getInductionVar(), op.getInductionVar()}) ||
        !llvm::equal(store.getIndices(), ValueRange{op.getInductionVar()}) ||
        dimOfCpuView(fn, load.getMemref(), "cpu.strides", 1) != 1 ||
        dimOfCpuView(fn, store.getMemref(), "cpu.strides", 0) != 1 ||
        dimOfCpuView(fn, load.getMemref(), "cpu.shape", 0) < *height ||
        dimOfCpuView(fn, load.getMemref(), "cpu.shape", 1) < *total ||
        dimOfCpuView(fn, store.getMemref(), "cpu.shape", 0) < *total)
      return failure();
    auto sourceSlot = argumentSlot(fn, load.getMemref());
    auto destSlot = argumentSlot(fn, store.getMemref());
    if (!sourceSlot || !destSlot)
      return failure();
    auto sourceAlias = aliasGroup(facts, *sourceSlot);
    auto destAlias = aliasGroup(facts, *destSlot);
    if (!sourceAlias || !destAlias || *sourceAlias < 0 || *destAlias < 0 ||
        sourceAlias == destAlias)
      return failure();
    Location loc = op.getLoc();
    auto packet = VectorType::get({lanes.getInt()}, rw.getI32Type());
    Value stride = rw.create<arith::ConstantIndexOp>(loc, lanes.getInt());
    Value initial = rw.create<vector::BroadcastOp>(loc, packet, fold.getInitArgs().front());
    auto columns = rw.create<scf::ForOp>(loc, op.getLowerBound(),
                                         op.getUpperBound(), stride);
    rw.setInsertionPoint(columns.getBody()->getTerminator());
    Value col = columns.getInductionVar();
    Value zero = rw.create<arith::ConstantIntOp>(loc, 0, 32);
    auto map = AffineMap::get(2, 0, rw.getAffineDimExpr(1));
    auto inBounds = rw.getBoolArrayAttr({true});
    auto rows = rw.create<scf::ForOp>(
        loc, fold.getLowerBound(), fold.getUpperBound(), fold.getStep(), initial,
        [&](OpBuilder &b, Location loc, Value row, ValueRange carry) {
          Value counts = b.create<vector::TransferReadOp>(
              loc, packet, load.getMemref(), ValueRange{row, col}, map, zero,
              Value(), inBounds);
          Value sum = b.create<arith::AddIOp>(loc, carry.front(), counts);
          b.create<scf::YieldOp>(loc, sum);
        });
    Value result = rows.getResult(0);
    if (convert)
      result = rw.create<arith::SIToFPOp>(loc, packet.clone(convert.getType()), result);
    rw.create<vector::TransferWriteOp>(
        loc, Type{}, result, store.getMemref(), ValueRange{col},
        rw.getMultiDimIdentityMap(1), Value(), inBounds);
    rw.eraseOp(op);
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
  if (machine && facts) {
    patterns.add<VectorizeMemberStrip, TransposeMemberTile>(
        patterns.getContext(), *machine, *facts);
    patterns.add<VectorizeColumnPackets>(patterns.getContext(), *machine, *facts);
  }
}
} // namespace intentdsl::cpu
