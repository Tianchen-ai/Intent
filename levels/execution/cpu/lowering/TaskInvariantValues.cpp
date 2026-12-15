#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/ir/GuardedRange.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/RegionUtils.h"
#include <cmath>
#include <limits>

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
int64_t tripCount(func::FuncOp fn, scf::ForOp loop) {
  if (staticCpuIndexVal(fn, loop.getLowerBound()) != 0 ||
      staticCpuIndexVal(fn, loop.getStep()) != 1)
    return 0;
  return staticCpuIndexVal(fn, loop.getUpperBound()).value_or(0);
}

} // namespace

// The binding's alias groups describe the actual views. Only direct,
// read-only arguments are admitted, including every alias of each read.
DenseSet<Value> immutableOwnerViews(func::FuncOp fn, Operation &task,
                                   Operation &space, const CallFacts &facts) {
  DenseSet<int64_t> writes;
  DenseMap<Value, int64_t> groups;
  for (auto arg : fn.getArguments()) {
    if (!isa<MemRefType>(arg.getType()))
      continue;
    unsigned slot = arg.getArgNumber();
    if (auto source = fn.getArgAttrOfType<IntegerAttr>(slot, "kir.source"))
      slot = source.getInt();
    auto *fact = slot < facts.arguments.size()
                     ? facts.arguments[slot].getAsObject()
                     : nullptr;
    auto group = fact ? fact->getInteger("alias_group") : std::nullopt;
    if (!group || *group < 0)
      return {};
    groups[arg] = *group;
    if (llvm::any_of(arg.getUsers(), [&](Operation *op) {
          return op != &task && op != &space &&
                 !isa<memref::LoadOp, memref::DimOp, OrderedSliceRead>(op);
        }))
      writes.insert(*group);
  }
  DenseSet<Value> immutable;
  for (auto [view, group] : groups)
    if (!writes.contains(group))
      immutable.insert(view);
  return immutable;
}

namespace {
// For a fold over [lo, i + 1), the previous iteration already computed the
// state at i. Clone just the last point, retaining the original arithmetic
// and publication, including any rounding between them.
struct CarryGrowingPrefix : OpRewritePattern<scf::ForOp> {
  CarryGrowingPrefix(MLIRContext *ctx, const CallFacts &facts)
      : OpRewritePattern(ctx), facts(facts) {}

  LogicalResult matchAndRewrite(scf::ForOp loop, PatternRewriter &rw) const override {
    auto space = dyn_cast<OrderedOwnerSpace>(loop->getParentOp());
    auto folds = loop.getBody()->getOps<scf::ForOp>();
    if (!space || loop.getNumResults() || !llvm::hasSingleElement(folds))
      return failure();
    auto fold = *folds.begin();
    auto end = fold.getUpperBound().getDefiningOp<arith::AddIOp>();
    if (fold.getNumResults() != 1 ||
        !fold.getResult(0).getType().isIntOrFloat() || !end ||
        end.getLhs() != loop.getInductionVar() || !matchPattern(end.getRhs(), m_One()) ||
        fold.getLowerBound() != loop.getLowerBound() ||
        !matchPattern(fold.getStep(), m_One()) || !matchPattern(loop.getStep(), m_One()) ||
        !loop.isDefinedOutsideOfLoop(fold.getInitArgs().front()))
      return failure();
    auto fn = loop->getParentOfType<func::FuncOp>();
    if (!ownerTask(fn))
      return failure();
    SetVector<Value> captures;
    getUsedValuesDefinedAbove(fold.getRegion(), captures);
    if (llvm::any_of(captures, [&](Value v) { return !loop.isDefinedOutsideOfLoop(v); }))
      return rw.notifyMatchFailure(fold, "fold body depends on the prefix endpoint");
    auto immutable = immutableOwnerViews(fn, *space->getParentOp(), *space, facts);
    for (Operation &op : fold.getBody()->without_terminator()) {
      if (auto load = dyn_cast<memref::LoadOp>(op); load && immutable.contains(load.getMemref()))
        continue;
      if (op.getNumRegions() || !isMemoryEffectFree(&op))
        return rw.notifyMatchFailure(fold, "prefix reads must be invariant across publications");
    }
    rw.setInsertionPoint(loop);
    auto scan = rw.create<scf::ForOp>(
        loop.getLoc(), loop.getLowerBound(), loop.getUpperBound(), loop.getStep(),
        fold.getInitArgs(), [&](OpBuilder &b, Location loc, Value iv, ValueRange state) {
          IRMapping map;
          map.map(loop.getInductionVar(), iv);
          map.map(fold.getInductionVar(), iv);
          map.map(fold.getRegionIterArgs(), state);
          for (Operation &op : loop.getBody()->without_terminator()) {
            if (&op != fold.getOperation()) {
              b.clone(op, map);
              continue;
            }
            for (Operation &point : fold.getBody()->without_terminator())
              b.clone(point, map);
            Value next = fold.getBody()->getTerminator()->getOperand(0);
            map.map(fold.getResult(0), map.lookupOrDefault(next));
          }
          b.create<scf::YieldOp>(loc, map.lookup(fold.getResult(0)));
        });
    scan->setAttrs(loop->getAttrs());
    rw.eraseOp(loop);
    return success();
  }
  const CallFacts &facts;
};

// Reuse an immutable point stream across dependent reductions and writeback.
// A native packet stays in SSA. A wider row is staged once per owner.
void retainRowValues(func::FuncOp fn, Operation &space,
                     const RowMachine &machine,
                     const DenseSet<Value> &immutable) {
  auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  if (!space.hasAttr("cpu.row_projection") || !batch || batch.getInt() != 1)
    return;
  auto &owner = space.getRegion(0).front();
  SmallVector<scf::ForOp> sweeps(owner.getOps<scf::ForOp>());
  if (sweeps.size() != 3 ||
      llvm::any_of(owner.without_terminator(), [](Operation &op) {
        return !isa<scf::ForOp>(op) && !isMemoryEffectFree(&op);
      }))
    return;
  auto [first, second, write] = std::tuple{sweeps[0], sweeps[1], sweeps[2]};
  int64_t count = tripCount(fn, first);
  if (count <= 0 || tripCount(fn, second) != count ||
      tripCount(fn, write) != count || first.getNumResults() != 1 ||
      second.getNumResults() != 1 || write.getNumResults() != 0)
    return;
  auto load = [&](scf::ForOp loop) -> memref::LoadOp {
    auto reads = loop.getBody()->getOps<memref::LoadOp>();
    if (!llvm::hasSingleElement(reads))
      return {};
    auto read = *reads.begin();
    if (!immutable.contains(read.getMemref()) || read.getIndices().empty() ||
        read.getIndices().back() != loop.getInductionVar() ||
        dimOfCpuView(fn, read.getMemref(), "cpu.strides",
                     read.getIndices().size() - 1) != 1 ||
        llvm::any_of(read.getIndices().drop_back(), [&](Value index) {
          return !loop.isDefinedOutsideOfLoop(index);
        }))
      return {};
    return read;
  };
  auto input = load(first), replay = load(second), remap = load(write);
  if (!input || !replay || !remap || input.getMemref() != replay.getMemref() ||
      input.getMemref() != remap.getMemref() ||
      !llvm::equal(input.getIndices().drop_back(), replay.getIndices().drop_back()) ||
      !llvm::equal(input.getIndices().drop_back(), remap.getIndices().drop_back()))
    return;
  auto straightLine = [](scf::ForOp loop, bool stores) {
    return llvm::all_of(loop.getBody()->without_terminator(), [&](Operation &op) {
      return op.getNumRegions() == 0 &&
             (isa<memref::LoadOp>(op) || (stores && isa<memref::StoreOp>(op)) ||
              isMemoryEffectFree(&op));
    });
  };
  if (!straightLine(first, false) || !straightLine(second, false) ||
      !straightLine(write, true))
    return;
  DenseMap<Value, Value> corresponding{{replay, remap},
                                        {second.getInductionVar(), write.getInductionVar()}};
  Operation *exp = nullptr, *repeatedExp = nullptr;
  for (auto &op : second.getBody()->without_terminator()) {
    if (op.getNumResults() != 1 || !isMemoryEffectFree(&op))
      continue;
    for (auto &peer : write.getBody()->without_terminator()) {
      if (!OperationEquivalence::isEquivalentTo(
              &op, &peer,
              [&](Value lhs, Value rhs) {
                auto it = corresponding.find(lhs);
                return success(it != corresponding.end()
                                   ? it->second == rhs
                                   : lhs == rhs &&
                                         second.isDefinedOutsideOfLoop(lhs));
              },
              nullptr, OperationEquivalence::IgnoreLocations))
        continue;
      corresponding.try_emplace(op.getResult(0), peer.getResult(0));
      if (isa<math::ExpOp, math::Exp2Op>(op)) {
        exp = &op;
        repeatedExp = &peer;
      }
      break;
    }
  }
  if (!exp || !exp->getResult(0).getType().isIntOrFloat())
    return;
  auto elem = exp->getResult(0).getType();
  int64_t bits = std::max(elem.getIntOrFloatBitWidth(),
                          input.getType().getIntOrFloatBitWidth());
  if (llvm::isPowerOf2_64(count) && count > 1 &&
      count <= machine.vectorBits / bits && machine.ownerRegisters >= 4) {
    space.setAttr("cpu.reuse_row_packet", UnitAttr::get(space.getContext()));
    return;
  }
  int64_t bytes = llvm::divideCeil(elem.getIntOrFloatBitWidth(), 8) +
                  llvm::divideCeil(input.getType().getIntOrFloatBitWidth(), 8);
  int64_t available = machine.l1CacheBytes;
  if (machine.ownerStackBytes > 0)
    available = std::min(available, machine.ownerStackBytes);
  if (count > available / bytes)
    return;

  OpBuilder b(first);
  auto save = [&](scf::ForOp loop, Value value) {
    b.setInsertionPointToStart(&owner);
    auto buffer = b.create<memref::AllocaOp>(
        loop.getLoc(), MemRefType::get({count}, value.getType()));
    buffer->setAttr("cpu.task_private", b.getUnitAttr());
    b.setInsertionPointAfter(value.getDefiningOp());
    b.create<memref::StoreOp>(loop.getLoc(), value, buffer,
                             ValueRange{loop.getInductionVar()});
    return buffer.getResult();
  };
  auto reuse = [&](scf::ForOp loop, Operation *op, Value storage) {
    b.setInsertionPoint(op);
    Value loaded = b.create<memref::LoadOp>(op->getLoc(), storage,
                                           ValueRange{loop.getInductionVar()});
    op->getResult(0).replaceAllUsesWith(loaded);
    op->erase();
  };
  reuse(second, replay, save(first, input));
  reuse(write, repeatedExp, save(second, exp->getResult(0)));
  for (Operation &op :
       llvm::make_early_inc_range(llvm::reverse(*write.getBody())))
    if (isOpTriviallyDead(&op))
      op.erase();
}

// The projected window body still carries its authored weighted product.
// Materialize prefixes once for the immutable source plane and let each
// group query its two endpoints instead of reloading the excluded rows.
void materializeMaskedPrefixes(func::FuncOp fn, Operation &space,
                               const RowMachine &machine,
                               const DenseSet<Value> &immutable) {
  auto inner = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  auto owners = space.getAttrOfType<IntegerAttr>("cpu.owners");
  auto grain = space.getAttrOfType<IntegerAttr>("cpu.grain");
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  Block &body = space.getRegion(0).front();
  SmallVector<arith::AddFOp> repairs;
  for (auto add : body.getOps<arith::AddFOp>())
    if (add->removeAttr("cpu.masked_product_tail"))
      repairs.push_back(add);
  if (!inner || !owners || !grain || repairs.size() != 1)
    return;
  auto repair = repairs.front();
  Value owner = body.getArgument(inner.getInt());
  int64_t taskSpan = dimOfCpuView(fn, space.getOperand(inner.getInt()),
                                  "cpu.shape", axes[inner.getInt()]);
  if (taskSpan < grain.getInt() || taskSpan % grain.getInt() ||
      owners.getInt() / taskSpan < machine.workers)
    return;

  auto valueLoop = repair.getLhs().getDefiningOp<scf::ForOp>();
  auto suffix = repair.getRhs().getDefiningOp<scf::ForOp>();
  if (!valueLoop || !suffix || suffix.getNumRegionIterArgs() != 1)
    return;
  auto prefix = suffix.getInitArgs().front().getDefiningOp<scf::ForOp>();
  if (!prefix)
    return;
  auto reads = prefix.getBody()->getOps<OrderedSliceRead>();
  if (!llvm::hasSingleElement(reads))
    return;
  auto read = *reads.begin();
  Value view = read.getView();
  auto viewType = mlir::cast<MemRefType>(view.getType());
  int64_t axis = read.getAxis();
  auto coordinates = read.getIndices();
  auto rows = staticCpuIndexVal(fn, suffix.getUpperBound());
  int64_t cols = dimOfCpuView(fn, view, "cpu.shape", axis);
  if (!rows || *rows <= 0 || *rows > UINT16_MAX || cols <= 0 ||
      !llvm::isPowerOf2_64(cols) ||
      (machine.maxVectorElements && cols > machine.maxVectorElements) ||
      staticCpuIndexVal(fn, prefix.getLowerBound()) != 0 ||
      axis < 1 || axis != viewType.getRank() - 1 || coordinates.empty() ||
      coordinates.back() != prefix.getInductionVar() ||
      dimOfCpuView(fn, view, "cpu.strides", axis) != 1 ||
      dimOfCpuView(fn, view, "cpu.shape", axis - 1) < *rows ||
      !immutable.contains(view) ||
      cols > (machine.l2CacheBytes - machine.l2CacheBytes / 4) /
                 (int64_t(sizeof(uint16_t)) * (*rows + 1)))
    return;

  // Only coordinates independent of the full owner axis can be evaluated
  // using the first owner of a task. Do not use the weaker packet proof here.
  llvm::SetVector<Operation *> projection;
  auto collect = [&](auto &self, Value v) -> bool {
    if (auto arg = dyn_cast<BlockArgument>(v))
      return v != owner &&
             (arg.getOwner() == &body || arg.getOwner() == &fn.front());
    auto *op = v.getDefiningOp();
    if (projection.contains(op))
      return true;
    if (op->getBlock() != &body || op->getName().getDialectNamespace() != "arith" ||
        op->getNumRegions() || !isPure(op) ||
        !llvm::all_of(op->getOperands(), [&](Value in) { return self(self, in); }))
      return false;
    projection.insert(op);
    return true;
  };
  if (!llvm::all_of(coordinates.drop_back(),
                    [&](Value v) { return collect(collect, v); }))
    return;
  auto seed = valueLoop.getInitArgs()[mlir::cast<OpResult>(repair.getLhs()).getResultNumber()]
                  .getDefiningOp<OrderedLaneSplat>();
  if (!seed)
    return;

  IRRewriter b(space.getContext());
  Location loc = repair.getLoc();
  b.setInsertionPointToStart(&body);
  auto countsType = VectorType::get({cols}, b.getI16Type());
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value step = b.create<arith::ConstantIndexOp>(loc, 1);
  Value end = b.create<arith::ConstantIndexOp>(loc, *rows);
  Value width = b.create<arith::ConstantIndexOp>(loc, cols);
  Value none = b.create<arith::ConstantIntOp>(loc, 0, b.getI16Type());
  Value empty = b.create<vector::BroadcastOp>(loc, countsType, none);
  const bool inBounds[] = {true};
  IRMapping setupMap;
  for (Operation *op : projection)
    b.clone(*op, setupMap);
  auto increment = [&](OpBuilder &body, Location at, Value k) {
        auto elem = mlir::cast<FloatType>(viewType.getElementType());
        auto valuesType = VectorType::get({cols}, elem);
        SmallVector<Value> indices;
        for (Value v : coordinates.drop_back())
          indices.push_back(setupMap.lookupOrDefault(v));
        indices.append({k, zero});
        Value pad = body.create<arith::ConstantFloatOp>(at, APFloat::getZero(
                     elem.getFloatSemantics()), elem);
        Value values = body.create<vector::TransferReadOp>(
            at, valuesType, view, indices, pad, ArrayRef<bool>(inBounds));
        if (!elem.isF32())
          values = body.create<arith::ExtFOp>(
              at, VectorType::get({cols}, body.getF32Type()), values);
        return shared::nonfiniteIncrement(body, at, values, countsType);
  };
  space.setAttr("cpu.task_owner_span", b.getI64IntegerAttr(taskSpan));

  Value outside;
  if (taskSpan == grain.getInt() && *rows <= taskSpan &&
      cols <= machine.l1CacheBytes / ((*rows + 1) * int64_t(sizeof(uint16_t))) &&
      cols * 2 * int64_t(sizeof(uint16_t)) * 8 <=
          machine.ownerRegisters * machine.vectorBits) {
    // A short plane needs no table. The excluded ranges are outside one
    // interval, so their existence depends only on the first and last hit.
    auto position = [&](OpBuilder &builder, Location at, Value row) {
      Value index = builder.create<arith::IndexCastOp>(at, builder.getI16Type(), row);
      return builder.create<vector::BroadcastOp>(at, countsType, index).getResult();
    };
    Value absent = position(b, loc, end);
    auto scan = b.create<scf::ForOp>(
        loc, zero, end, step, ValueRange{absent, empty},
        [&](OpBuilder &body, Location at, Value k, ValueRange range) {
          Value nonfinite = body.create<arith::CmpIOp>(
              at, arith::CmpIPredicate::ne, increment(body, at, k), empty);
          Value first = body.create<arith::MinUIOp>(at, range[0], position(body, at, k));
          Value next = body.create<arith::AddIOp>(at, k, step);
          Value lower = body.create<arith::SelectOp>(at, nonfinite, first, range[0]);
          Value upper = body.create<arith::SelectOp>(
              at, nonfinite, position(body, at, next), range[1]);
          body.create<scf::YieldOp>(at, ValueRange{lower, upper});
        });
    scan->setAttr("cpu.task_setup", b.getUnitAttr());
    b.setInsertionPoint(repair);
    Value before = b.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ult, scan.getResult(0),
        position(b, loc, valueLoop.getLowerBound()));
    Value after = b.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ugt, scan.getResult(1),
        position(b, loc, valueLoop.getUpperBound()));
    outside = b.create<arith::OrIOp>(loc, before, after);
  } else {
    auto storage = b.create<memref::AllocaOp>(
        loc, MemRefType::get({(*rows + 1) * cols}, countsType.getElementType()));
    storage->setAttr("cpu.task_private", b.getUnitAttr());
    auto init = b.create<vector::TransferWriteOp>(
        loc, empty, storage, ValueRange{zero}, ArrayRef<bool>(inBounds));
    init->setAttr("cpu.task_setup", b.getUnitAttr());
    auto scan = b.create<scf::ForOp>(
        loc, zero, end, step, ValueRange{empty},
        [&](OpBuilder &body, Location at, Value k, ValueRange old) {
          Value next = body.create<arith::AddIOp>(at, old.front(), increment(body, at, k));
          Value afterRow = body.create<arith::AddIOp>(at, k, step);
          Value offset = body.create<arith::MulIOp>(at, afterRow, width);
          body.create<vector::TransferWriteOp>(at, next, storage, ValueRange{offset},
                                               ArrayRef<bool>(inBounds));
          body.create<scf::YieldOp>(at, next);
        });
    scan->setAttr("cpu.task_setup", b.getUnitAttr());
    b.setInsertionPoint(repair);
    auto readCount = [&](Value row) -> Value {
      Value offset = b.create<arith::MulIOp>(loc, row, width);
      auto read = b.create<vector::TransferReadOp>(
          loc, countsType, storage, ValueRange{offset}, none, ArrayRef<bool>(inBounds));
      read->setAttr("cpu.owner_common", b.getUnitAttr());
      return read;
    };
    Value before = readCount(valueLoop.getLowerBound());
    Value through = readCount(valueLoop.getUpperBound());
    Value total = readCount(end);
    outside = shared::nonfiniteOutside(b, loc, before, through, total);
  }
  auto bad = VectorType::get({cols}, b.getF32Type());
  Value nan = b.create<arith::ConstantFloatOp>(
      loc, APFloat::getNaN(APFloat::IEEEsingle()), b.getF32Type());
  Value nanRow = b.create<vector::BroadcastOp>(loc, bad, nan);
  Value zeroRow = b.create<vector::BroadcastOp>(loc, bad, seed.getSplatValue());
  Value poison = b.create<arith::SelectOp>(loc, outside, nanRow, zeroRow);
  auto member = b.create<LaneVectorOp>(
      loc, repair.getType(), poison, seed.getShapeView(), seed.getAxis());
  member->setAttr("cpu.owner_common", b.getUnitAttr());
  repair.getRhsMutable().assign(member);
  b.eraseOp(suffix);
  b.eraseOp(prefix);
}

struct Slice {
  DenseSet<Operation *> ops;
  bool reads = false;
};

bool collect(Value value, func::FuncOp fn, scf::ForOp group, scf::ForOp points,
             const DenseSet<Value> &immutable, Slice &slice) {
  if (auto arg = dyn_cast<BlockArgument>(value))
    return arg.getOwner() == &fn.front() || value == group.getInductionVar() ||
           (points && value == points.getInductionVar());
  Operation *op = value.getDefiningOp();
  if (slice.ops.contains(op))
    return true;
  if (op->getBlock() != group->getBlock() && op->getBlock() != group.getBody() &&
      (!points || op->getBlock() != points.getBody()))
    return false;
  auto safe = [&](Operation *child) {
    if (auto load = dyn_cast<memref::LoadOp>(child)) {
      slice.reads = true;
      return immutable.contains(load.getMemref());
    }
    if (auto loop = dyn_cast<scf::ForOp>(child)) {
      auto lower = staticCpuIndexVal(fn, loop.getLowerBound());
      auto upper = staticCpuIndexVal(fn, loop.getUpperBound());
      auto step = staticCpuIndexVal(fn, loop.getStep());
      return lower && upper && step && *lower >= 0 && *upper >= *lower && *step > 0;
    }
    return isa<scf::IfOp, scf::YieldOp>(child) ||
           (child->getNumRegions() == 0 && isMemoryEffectFree(child));
  };
  if (op->walk([&](Operation *child) {
          return safe(child) ? WalkResult::advance() : WalkResult::interrupt();
        }).wasInterrupted())
    return false;
  llvm::SetVector<Value> captures;
  getUsedValuesDefinedAbove(op->getRegions(), captures);
  captures.insert(op->operand_begin(), op->operand_end());
  if (!llvm::all_of(captures, [&](Value input) {
        return collect(input, fn, group, points, immutable, slice);
      }))
    return false;
  slice.ops.insert(op);
  return true;
}

struct CachedValue {
  Value value;
  Slice slice;
  Value storage;
  Type storageType;
  bool unsignedStorage = false;
};

std::optional<std::pair<double, double>> floatInterval(Value v,
                                                       unsigned depth = 0) {
  if (depth > 8)
    return std::nullopt;
  if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto fa = dyn_cast<FloatAttr>(cst.getValue())) {
      if (!fa.getValue().isNaN() && !fa.getValue().isInfinity()) {
        double c = fa.getValue().convertToDouble();
        return std::make_pair(c, c);
      }
    }
    return std::nullopt;
  }
  Operation *op = v.getDefiningOp();
  if (!op)
    return std::nullopt;
  auto isMap = [&](StringRef code) {
    return op->getName().getStringRef() == "kir.map" &&
           op->getAttrOfType<StringAttr>("opcode") == code;
  };
  if (isa<arith::NegFOp>(op) || isMap("negate")) {
    if (auto sub = floatInterval(op->getOperand(0), depth + 1))
      return std::make_pair(-sub->second, -sub->first);
    return std::nullopt;
  }
  constexpr double inf = std::numeric_limits<double>::infinity();
  if (isa<arith::MaximumFOp, arith::MaxNumFOp>(op) || isMap("maximum")) {
    auto lhs = floatInterval(op->getOperand(0), depth + 1);
    auto rhs = floatInterval(op->getOperand(1), depth + 1);
    if (!lhs && !rhs)
      return std::nullopt;
    double lo = (lhs && rhs) ? std::max(lhs->first, rhs->first)
                             : (lhs ? lhs->first : rhs->first);
    double hi = (lhs && rhs) ? std::max(lhs->second, rhs->second) : inf;
    return std::make_pair(lo, hi);
  }
  if (isa<arith::MinimumFOp, arith::MinNumFOp>(op) || isMap("minimum")) {
    auto lhs = floatInterval(op->getOperand(0), depth + 1);
    auto rhs = floatInterval(op->getOperand(1), depth + 1);
    if (!lhs && !rhs)
      return std::nullopt;
    double lo = (lhs && rhs) ? std::min(lhs->first, rhs->first) : -inf;
    double hi = (lhs && rhs) ? std::min(lhs->second, rhs->second)
                             : (lhs ? lhs->second : rhs->second);
    return std::make_pair(lo, hi);
  }
  return std::nullopt;
}

void inferNarrowStorageType(Value v, Type &storageType, bool &unsignedStorage) {
  storageType = v.getType();
  unsignedStorage = false;
  if (!storageType.isSignlessInteger())
    return;
  unsigned bw = storageType.getIntOrFloatBitWidth();
  if (bw <= 8)
    return;
  std::optional<std::pair<int64_t, int64_t>> bounds;
  Operation *op = v.getDefiningOp();
  if (isa_and_nonnull<arith::FPToSIOp>(op) ||
      (op && op->getName().getStringRef() == "kir.map" &&
       op->getAttrOfType<StringAttr>("opcode") == "cast" &&
       isa<FloatType>(op->getOperand(0).getType()) &&
       !op->hasAttr("unsigned"))) {
    if (auto fb = floatInterval(op->getOperand(0));
        fb && std::isfinite(fb->first) && std::isfinite(fb->second) &&
        fb->first >= -32768.0 && fb->second <= 32767.0)
      bounds = {static_cast<int64_t>(std::trunc(fb->first)),
                static_cast<int64_t>(std::trunc(fb->second))};
  } else if (auto ext = dyn_cast_or_null<arith::ExtSIOp>(op)) {
    unsigned srcBw = ext.getIn().getType().getIntOrFloatBitWidth();
    if (srcBw == 8)
      bounds = {-128, 127};
    else if (srcBw == 16)
      bounds = {-32768, 32767};
  } else if (auto ext = dyn_cast_or_null<arith::ExtUIOp>(op)) {
    unsigned srcBw = ext.getIn().getType().getIntOrFloatBitWidth();
    if (srcBw == 8)
      bounds = {0, 255};
    else if (srcBw == 16)
      bounds = {0, 65535};
  }
  if (!bounds)
    return;
  if (bounds->first >= -128 && bounds->second <= 127 && bw > 8) {
    storageType = IntegerType::get(v.getContext(), 8);
    unsignedStorage = false;
  } else if (bounds->first >= 0 && bounds->second <= 255 && bw > 8) {
    storageType = IntegerType::get(v.getContext(), 8);
    unsignedStorage = true;
  } else if (bounds->first >= -32768 && bounds->second <= 32767 && bw > 16) {
    storageType = IntegerType::get(v.getContext(), 16);
    unsignedStorage = false;
  } else if (bounds->first >= 0 && bounds->second <= 65535 && bw > 16) {
    storageType = IntegerType::get(v.getContext(), 16);
    unsignedStorage = true;
  }
}

SmallVector<CachedValue> findValues(func::FuncOp fn, scf::ForOp group,
                                    scf::ForOp points,
                                    const DenseSet<Value> &immutable) {
  Block &body = *(points ? points.getBody() : group.getBody());
  DenseMap<Value, Slice> invariant;
  for (Operation &op : body.without_terminator())
    for (Value value : op.getResults()) {
      if (!value.getType().isIntOrFloat())
        continue;
      Slice slice;
      if (collect(value, fn, group, points, immutable, slice))
        invariant.insert({value, std::move(slice)});
    }
  SmallVector<CachedValue> result;
  for (Operation &op : body.without_terminator())
    for (Value value : op.getResults()) {
      auto it = invariant.find(value);
      if (it == invariant.end() || !it->second.reads)
        continue;
      // Reading a value or extending its element type costs less than
      // writing an intermediate and loading it again.
      if (llvm::count_if(it->second.ops, [](Operation *node) {
            return !isa<memref::LoadOp, arith::ConstantOp>(node) &&
                   llvm::any_of(node->getResultTypes(), [](Type type) {
                     return type.isIntOrFloat();
                   });
          }) < 2)
        continue;
      if (llvm::any_of(value.getUsers(), [&](Operation *user) {
            return user->getBlock() == &body &&
                   (user->getNumResults() != 1 ||
                    !invariant.contains(user->getResult(0)));
          })) {
        Type storageType;
        bool unsignedStorage = false;
        inferNarrowStorageType(value, storageType, unsignedStorage);
        result.push_back(
            {value, std::move(it->second), {}, storageType, unsignedStorage});
      }
    }
  return result;
}

Value flatIndex(OpBuilder &b, Location loc, Value group, Value point,
                int64_t points) {
  if (!point)
    return group;
  Value width = b.create<arith::ConstantIndexOp>(loc, points);
  Value offset = b.create<arith::MulIOp>(loc, group, width);
  return b.create<arith::AddIOp>(loc, offset, point);
}

int64_t cacheGroup(func::FuncOp fn, scf::ForOp group,
                   const DenseSet<Value> &immutable, int64_t registerBytes,
                   int64_t available) {
  int64_t groups = tripCount(fn, group);
  if (groups <= 0 || groups > available)
    return 0;
  struct Panel {
    scf::ForOp loop;
    int64_t points;
    SmallVector<CachedValue> values;
  };
  SmallVector<Panel> panels;
  int64_t bytes = 0;
  for (auto loop : group.getBody()->getOps<scf::ForOp>()) {
    int64_t points = tripCount(fn, loop);
    if (points <= 0 || points > available / groups)
      continue;
    Panel panel{loop, points, findValues(fn, group, loop, immutable)};
    llvm::erase_if(panel.values, [&](const CachedValue &value) {
      int64_t logicalSize =
          groups * points *
          llvm::divideCeil(value.value.getType().getIntOrFloatBitWidth(), 8);
      int64_t storageSize =
          groups * points *
          llvm::divideCeil(value.storageType.getIntOrFloatBitWidth(), 8);
      if (logicalSize <= registerBytes || storageSize > available - bytes)
        return true;
      bytes += storageSize;
      return false;
    });
    if (!panel.values.empty())
      panels.push_back(std::move(panel));
  }
  if (panels.empty())
    return 0;
  auto scalars = findValues(fn, group, {}, immutable);
  llvm::erase_if(scalars, [&](const CachedValue &value) {
    int64_t size = groups *
                   llvm::divideCeil(value.storageType.getIntOrFloatBitWidth(), 8);
    if (size > available - bytes)
      return true;
    bytes += size;
    return false;
  });
  OpBuilder b(group);
  Location loc = group.getLoc();
  DenseSet<Operation *> needed;
  auto allocate = [&](MutableArrayRef<CachedValue> values, int64_t elements) {
    for (auto &value : values) {
      auto alloc = b.create<memref::AllocaOp>(
          loc, MemRefType::get({elements}, value.storageType));
      alloc->setAttr("cpu.task_private", b.getUnitAttr());
      value.storage = alloc;
      needed.insert(value.slice.ops.begin(), value.slice.ops.end());
    }
  };
  b.setInsertionPointToStart(group->getBlock());
  allocate(scalars, groups);
  for (auto &panel : panels)
    allocate(panel.values, groups * panel.points);
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value extent = b.create<arith::ConstantIndexOp>(loc, groups);
  auto setup = b.create<scf::ForOp>(loc, zero, extent, one);
  setup->setAttr("cpu.task_setup", b.getUnitAttr());
  IRMapping base;
  base.map(group.getInductionVar(), setup.getInductionVar());
  b.setInsertionPoint(setup);
  for (Operation &op : group->getBlock()->without_terminator()) {
    if (&op == group)
      break;
    if (needed.contains(&op))
      b.clone(op, base);
  }
  auto store = [&](ArrayRef<CachedValue> values, IRMapping &mapping,
                   Value point, int64_t points) {
    Value index = flatIndex(b, loc, setup.getInductionVar(), point, points);
    for (auto &value : values) {
      Value val = mapping.lookup(value.value);
      if (val.getType() != value.storageType)
        val = b.create<arith::TruncIOp>(loc, value.storageType, val);
      b.create<memref::StoreOp>(loc, val, value.storage, ValueRange{index});
    }
  };
  b.setInsertionPoint(setup.getBody()->getTerminator());
  for (Operation &op : group.getBody()->without_terminator())
    if (needed.contains(&op))
      b.clone(op, base);
  if (!scalars.empty())
    store(scalars, base, {}, 1);
  for (auto &panel : panels) {
    Value end = b.create<arith::ConstantIndexOp>(loc, panel.points);
    auto copy = b.create<scf::ForOp>(loc, zero, end, one);
    IRMapping mapping = base;
    mapping.map(panel.loop.getInductionVar(), copy.getInductionVar());
    b.setInsertionPoint(copy.getBody()->getTerminator());
    for (Operation &op : panel.loop.getBody()->without_terminator())
      if (needed.contains(&op))
        b.clone(op, mapping);
    store(panel.values, mapping, copy.getInductionVar(), panel.points);
    b.setInsertionPointAfter(copy);
  }
  auto replace = [&](ArrayRef<CachedValue> values, Value point, int64_t points) {
    for (auto &value : values) {
      b.setInsertionPoint(value.value.getDefiningOp());
      Value index = flatIndex(b, loc, group.getInductionVar(), point, points);
      auto reload = b.create<memref::LoadOp>(loc, value.storage, ValueRange{index});
      reload->setAttr("cpu.owner_common", b.getUnitAttr());
      Value restored = reload.getResult();
      if (restored.getType() != value.value.getType()) {
        Operation *ext =
            value.unsignedStorage
                ? b.create<arith::ExtUIOp>(loc, value.value.getType(), restored)
                      .getOperation()
                : b.create<arith::ExtSIOp>(loc, value.value.getType(), restored)
                      .getOperation();
        ext->setAttr("cpu.owner_common", b.getUnitAttr());
        restored = ext->getResult(0);
      }
      Value original = value.value;
      original.replaceAllUsesWith(restored);
    }
  };
  replace(scalars, {}, 1);
  for (auto &panel : panels)
    replace(panel.values, panel.loop.getInductionVar(), panel.points);
  group->walk<WalkOrder::PostOrder>([&](Block *body) {
    for (Operation &op : llvm::make_early_inc_range(llvm::reverse(*body)))
      if (needed.contains(&op) && op.use_empty())
        op.erase();
  });
  return bytes;
}

struct TaskInvariantValues
    : PassWrapper<TaskInvariantValues, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TaskInvariantValues)
  TaskInvariantValues(const RowMachine &machine, const CallFacts &facts)
      : machine(machine), facts(facts) {}
  const RowMachine &machine;
  const CallFacts &facts;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<vector::VectorDialect>();
  }

  void runOnOperation() final {
    int64_t registerBytes = machine.ownerRegisters * machine.vectorBits / 8;
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (!ownerTask(fn))
        continue;
      Operation &task = fn.front().front();
      Operation &space = task.getRegion(0).front().front();
      fuseReadOnlyIntegerPointLoops(space, machine);
      auto immutable = immutableOwnerViews(fn, task, space, facts);
      materializeMaskedPrefixes(fn, space, machine, immutable);
      retainRowValues(fn, space, machine, immutable);
      if (registerBytes <= 0 || machine.l1CacheBytes <= registerBytes)
        continue;
      auto owners = space.getAttrOfType<IntegerAttr>("cpu.owners");
      auto grain = space.getAttrOfType<IntegerAttr>("cpu.grain");
      auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
      if (!owners || !grain || !batch ||
          std::min(owners.getInt(), grain.getInt()) <= batch.getInt())
        continue;
      int64_t available = machine.l1CacheBytes;
      if (machine.ownerStackBytes > 0)
        available = std::min(available, machine.ownerStackBytes);
      for (auto loop : llvm::make_early_inc_range(
               space.getRegion(0).front().getOps<scf::ForOp>()))
        available -= cacheGroup(fn, loop, immutable, registerBytes, available);
    }
  }
};
std::optional<Value> matchCompleteMux(Value root, ValueRange slots) {
  int64_t count = slots.size();
  if (count < 2)
    return std::nullopt;
  Value cur = root, indexVal;
  for (int64_t k = count - 1; k >= 1; --k) {
    auto sel = cur.getDefiningOp<arith::SelectOp>();
    if (!sel || sel.getTrueValue() != slots[k])
      return std::nullopt;
    auto cmp = sel.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::eq)
      return std::nullopt;
    Value lhs = cmp.getLhs(), rhs = cmp.getRhs();
    if (getConstantIntValue(lhs))
      std::swap(lhs, rhs);
    if (getConstantIntValue(rhs) != k)
      return std::nullopt;
    if (auto add = lhs.getDefiningOp<arith::AddIOp>();
        add && getConstantIntValue(add.getRhs()) == 0)
      lhs = add.getLhs();
    if (!lhs.getType().isIndex() || (indexVal && indexVal != lhs))
      return std::nullopt;
    indexVal = lhs;
    cur = sel.getFalseValue();
  }
  if (cur != slots[0])
    return std::nullopt;
  return indexVal;
}

bool provenInBoundsIndex(Value idx, int64_t extent) {
  if (auto c = getConstantIntValue(idx))
    return *c >= 0 && *c < extent;
  auto arg = dyn_cast<BlockArgument>(idx);
  if (!arg)
    return false;
  auto loop = dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
  if (!loop || arg != loop.getInductionVar() ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1)
    return false;
  auto upper = getConstantIntValue(loop.getUpperBound());
  return upper && *upper >= 0 && *upper <= extent;
}

void eraseDeadMuxSlice(ArrayRef<Operation *> roots, RewriterBase &rw) {
  SmallVector<Operation *> worklist(roots.begin(), roots.end());
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    if (!op || !op->use_empty() || !isMemoryEffectFree(op))
      continue;
    for (Value operand : op->getOperands())
      if (Operation *def = operand.getDefiningOp();
          def && isa<arith::SelectOp, arith::CmpIOp, arith::AddIOp>(def))
        worklist.push_back(def);
    rw.eraseOp(op);
  }
}

// Promote a large vector of homogeneous loop carries accessed via full
// index-dispatch mux trees into per-owner private buffer storage. Owner group
// projection can then interleave slots across SIMD lanes without register spills.
struct BufferizeMuxedCarries : OpRewritePattern<scf::ForOp> {
  BufferizeMuxedCarries(MLIRContext *ctx, const RowMachine &machine)
      : OpRewritePattern(ctx, 2), machine(machine) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    Operation *space = loop->getParentOp();
    auto fn = loop->getParentOfType<func::FuncOp>();
    if (!space || space->getName().getStringRef() != "cpu.owner_space" ||
        !ownerTask(fn) || machine.vectorBits <= 0)
      return failure();
    int64_t count = loop.getNumRegionIterArgs();
    if (count <= machine.vectorBits / 32 || count > 1024)
      return failure();
    Type elemTy = loop.getResultTypes().front();
    if (!elemTy.isF32() ||
        !llvm::all_of(loop.getResultTypes(),
                      [&](Type t) { return t == elemTy; }))
      return failure();
    int64_t stackBudget =
        machine.ownerStackBytes > 0 ? machine.ownerStackBytes / 16 : 4096;
    if (count * int64_t(sizeof(float)) > std::max<int64_t>(4096, stackBudget))
      return failure();

    auto oldArgs = loop.getRegionIterArgs();
    bool hasNestedMux = false;
    loop.getBody()->walk([&](arith::SelectOp sel) {
      if (sel->getParentOfType<scf::ForOp>() != loop &&
          matchCompleteMux(sel.getResult(), oldArgs))
        hasNestedMux = true;
    });
    if (!hasNestedMux)
      return failure();

    Location loc = loop.getLoc();
    rw.setInsertionPoint(loop);
    auto buf =
        rw.create<memref::AllocaOp>(loc, MemRefType::get({count}, elemTy));
    Value c0 = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = rw.create<arith::ConstantIndexOp>(loc, 1);
    Value cCount = rw.create<arith::ConstantIndexOp>(loc, count);

    SmallVector<Value> slotIndices(count);
    slotIndices[0] = c0;
    if (count > 1)
      slotIndices[1] = c1;
    auto slotIndex = [&](int64_t k) -> Value {
      if (!slotIndices[k]) {
        OpBuilder::InsertionGuard g(rw);
        rw.setInsertionPoint(buf);
        slotIndices[k] = rw.create<arith::ConstantIndexOp>(loc, k);
      }
      return slotIndices[k];
    };

    Value firstInit = loop.getInitArgs().front();
    if (llvm::all_of(loop.getInitArgs(),
                     [&](Value v) { return v == firstInit; })) {
      rw.create<scf::ForOp>(
          loc, c0, cCount, c1, ValueRange{},
          [&](OpBuilder &b, Location at, Value iv, ValueRange) {
            b.create<BufferStore>(at, firstInit, buf, ValueRange{iv});
            b.create<scf::YieldOp>(at);
          });
    } else {
      for (int64_t k = 0; k < count; ++k)
        rw.create<BufferStore>(loc, loop.getInitArgs()[k], buf,
                               ValueRange{slotIndex(k)});
    }

    auto replaceMuxesIn = [&](Operation *scope, ValueRange slots,
                              SmallVectorImpl<Operation *> &dynamicAnchors) {
      SmallVector<std::pair<arith::SelectOp, Value>> matches;
      scope->walk([&](arith::SelectOp sel) {
        if (auto idx = matchCompleteMux(sel.getResult(), slots))
          matches.emplace_back(sel, *idx);
      });
      SmallVector<Operation *> deadRoots;
      for (auto [sel, idx] : matches) {
        OpBuilder::InsertionGuard g(rw);
        rw.setInsertionPoint(sel);
        Value safeIdx = idx;
        if (!provenInBoundsIndex(idx, count)) {
          Value ok = rw.create<arith::CmpIOp>(sel.getLoc(),
                                              arith::CmpIPredicate::ult, idx,
                                              cCount);
          safeIdx = rw.create<arith::SelectOp>(sel.getLoc(), ok, idx, c0);
        }
        auto ld = rw.create<BufferLoad>(sel.getLoc(), elemTy, buf,
                                        ValueRange{safeIdx});
        rw.replaceAllUsesWith(sel.getResult(), ld.getResult());
        deadRoots.push_back(sel.getOperation());
        dynamicAnchors.push_back(ld.getOperation());
      }
      eraseDeadMuxSlice(deadRoots, rw);
    };

    auto newLoop = rw.create<scf::ForOp>(loc, loop.getLowerBound(),
                                         loop.getUpperBound(), loop.getStep());
    newLoop->setAttrs(loop->getAttrs());
    Block &newBody = *newLoop.getBody();
    rw.eraseOp(newBody.getTerminator());

    Block &oldBody = *loop.getBody();
    SmallVector<Value> yielded(oldBody.getTerminator()->getOperands());
    rw.eraseOp(oldBody.getTerminator());
    oldBody.getArgument(0).replaceAllUsesWith(newBody.getArgument(0));
    newBody.getOperations().splice(newBody.end(), oldBody.getOperations());

    auto topInNewBody = [&](Operation *op) -> Operation * {
      while (op && op->getBlock() != &newBody)
        op = op->getParentOp();
      return op;
    };

    SmallVector<Operation *> dynamicReads;
    replaceMuxesIn(newLoop.getOperation(), oldArgs, dynamicReads);

    Operation *lastDynamicTop = nullptr;
    for (Operation *rd : dynamicReads) {
      if (Operation *top = topInNewBody(rd))
        if (!lastDynamicTop || lastDynamicTop->isBeforeInBlock(top))
          lastDynamicTop = top;
    }

    SmallVector<Operation *> slotLoadTop(count, nullptr);
    for (int64_t k = 0; k < count; ++k) {
      Value arg = oldArgs[k];
      if (arg.use_empty())
        continue;
      Operation *earliest = nullptr;
      for (Operation *user : arg.getUsers()) {
        Operation *top = topInNewBody(user);
        if (top && (!earliest || top->isBeforeInBlock(earliest)))
          earliest = top;
      }
      OpBuilder::InsertionGuard g(rw);
      if (earliest)
        rw.setInsertionPoint(earliest);
      else
        rw.setInsertionPointToStart(&newBody);
      auto ld = rw.create<BufferLoad>(loc, elemTy, buf,
                                      ValueRange{slotIndex(k)});
      rw.replaceAllUsesWith(arg, ld.getResult());
      slotLoadTop[k] = ld.getOperation();
    }

    rw.setInsertionPointToEnd(&newBody);
    auto term = rw.create<scf::YieldOp>(loc);

    for (int64_t k = 0; k < count; ++k) {
      Value nextVal = yielded[k];
      Operation *anchor = lastDynamicTop;
      if (Operation *ld = slotLoadTop[k])
        if (!anchor || anchor->isBeforeInBlock(ld))
          anchor = ld;
      if (Operation *def = nextVal.getDefiningOp()) {
        if (Operation *top = topInNewBody(def))
          if (!anchor || anchor->isBeforeInBlock(top))
            anchor = top;
      }
      OpBuilder::InsertionGuard g(rw);
      if (anchor)
        rw.setInsertionPointAfter(anchor);
      else
        rw.setInsertionPoint(term);
      rw.create<BufferStore>(loc, nextVal, buf, ValueRange{slotIndex(k)});
    }

    SmallVector<Operation *> postReads;
    replaceMuxesIn(space, loop.getResults(), postReads);

    rw.setInsertionPointAfter(newLoop);
    for (int64_t k = 0; k < count; ++k) {
      if (loop.getResult(k).use_empty())
        continue;
      auto ld = rw.create<BufferLoad>(loc, elemTy, buf,
                                      ValueRange{slotIndex(k)});
      rw.replaceAllUsesWith(loop.getResult(k), ld.getResult());
    }
    rw.eraseOp(loop);
    return success();
  }

  const RowMachine &machine;
};
} // namespace

void addMuxedCarryBufferizePattern(RewritePatternSet &patterns,
                                   const compilerinfra::TargetProfile &profile) {
  if (auto *machine = profile.services.get<RowMachine>())
    patterns.add<BufferizeMuxedCarries>(patterns.getContext(), *machine);
}

void addGrowingPrefixPattern(RewritePatternSet &patterns,
                             const compilerinfra::TargetProfile &profile) {
  auto *machine = profile.services.get<RowMachine>();
  auto *facts = profile.services.get<CallFacts>();
  if (machine && machine->scalarizesMaskedReads && facts)
    patterns.add<CarryGrowingPrefix>(patterns.getContext(), *facts);
}

void addTaskInvariantValuesPass(OpPassManager &pm,
                                const compilerinfra::TargetProfile &profile) {
  auto *machine = profile.services.get<RowMachine>();
  auto *facts = profile.services.get<CallFacts>();
  if (machine && facts)
    pm.addPass(std::make_unique<TaskInvariantValues>(*machine, *facts));
}
} // namespace intentdsl::cpu
