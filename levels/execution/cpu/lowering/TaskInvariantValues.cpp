#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/RegionUtils.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
int64_t tripCount(func::FuncOp fn, scf::ForOp loop) {
  if (staticCpuIndexVal(fn, loop.getLowerBound()) != 0 ||
      staticCpuIndexVal(fn, loop.getStep()) != 1)
    return 0;
  return staticCpuIndexVal(fn, loop.getUpperBound()).value_or(0);
}

// The binding's alias groups describe the actual views. Only direct,
// read-only arguments are admitted, including every alias of each read.
DenseSet<Value> immutableViews(func::FuncOp fn, Operation &task,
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
                 !isa<memref::LoadOp, memref::DimOp>(op);
        }))
      writes.insert(*group);
  }
  DenseSet<Value> immutable;
  for (auto [view, group] : groups)
    if (!writes.contains(group))
      immutable.insert(view);
  return immutable;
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
};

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
          }))
        result.push_back({value, std::move(it->second), {}});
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
  if (groups <= 0 || groups > available || group.getNumRegionIterArgs())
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
      int64_t size = groups * points *
                     llvm::divideCeil(value.value.getType().getIntOrFloatBitWidth(), 8);
      if (size <= registerBytes || size > available - bytes)
        return true;
      bytes += size;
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
                   llvm::divideCeil(value.value.getType().getIntOrFloatBitWidth(), 8);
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
          loc, MemRefType::get({elements}, value.value.getType()));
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
    for (auto &value : values)
      b.create<memref::StoreOp>(loc, mapping.lookup(value.value), value.storage,
                                ValueRange{index});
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
      Value original = value.value;
      original.replaceAllUsesWith(reload);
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

  void runOnOperation() final {
    int64_t registerBytes = machine.ownerRegisters * machine.vectorBits / 8;
    if (registerBytes <= 0 || machine.l1CacheBytes <= registerBytes)
      return;
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (!ownerTask(fn))
        continue;
      Operation &task = fn.front().front();
      Operation &space = task.getRegion(0).front().front();
      auto owners = space.getAttrOfType<IntegerAttr>("cpu.owners");
      auto grain = space.getAttrOfType<IntegerAttr>("cpu.grain");
      auto batch = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
      if (!owners || !grain || !batch ||
          std::min(owners.getInt(), grain.getInt()) <= batch.getInt())
        continue;
      auto immutable = immutableViews(fn, task, space, facts);
      int64_t available = machine.l1CacheBytes;
      if (machine.ownerStackBytes > 0)
        available = std::min(available, machine.ownerStackBytes);
      for (auto loop : llvm::make_early_inc_range(
               space.getRegion(0).front().getOps<scf::ForOp>()))
        available -= cacheGroup(fn, loop, immutable, registerBytes, available);
    }
  }
};
} // namespace

void addTaskInvariantValuesPass(OpPassManager &pm,
                                const compilerinfra::TargetProfile &profile) {
  auto *machine = profile.services.get<RowMachine>();
  auto *facts = profile.services.get<CallFacts>();
  if (machine && facts)
    pm.addPass(std::make_unique<TaskInvariantValues>(*machine, *facts));
}
} // namespace intentdsl::cpu
