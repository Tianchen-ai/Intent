#include "intentdsl/levels/execution/cpu/ir/OwnerCodegen.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
using OwnerBindings = MutableArrayRef<IRMapping>;

bool isShared(Value value, OwnerBindings members) {
  Value first = members.front().lookupOrDefault(value);
  return llvm::all_of(llvm::drop_begin(members), [&](IRMapping &member) {
    return member.lookupOrDefault(value) == first;
  });
}

SmallVector<Value> projectValues(ValueRange values, OwnerBindings members) {
  SmallVector<Value> projected;
  for (auto &member : members)
    for (Value value : values)
      projected.push_back(member.lookupOrDefault(value));
  return projected;
}

void bindResults(ValueRange source, ValueRange projected, OwnerBindings members) {
  for (auto [lane, member] : llvm::enumerate(members))
    member.map(source, projected.slice(lane * source.size(), source.size()));
}

void projectMembers(OpBuilder &b, ArrayRef<Operation *> ops, OwnerBindings members);

void projectRegion(OpBuilder &b, Block &source, OwnerBindings members) {
  SmallVector<Operation *> ops;
  for (Operation &inst : source.without_terminator())
    ops.push_back(&inst);
  projectMembers(b, ops, members);
  auto *yield = source.getTerminator();
  b.create<scf::YieldOp>(yield->getLoc(), projectValues(yield->getOperands(), members));
}

void projectMembers(OpBuilder &b, ArrayRef<Operation *> ops, OwnerBindings members) {
  auto &first = members.front();
  auto shared = [&](Value value) { return isShared(value, members); };
  for (auto *op : ops) {
    bool common = !op->getNumRegions() && isMemoryEffectFree(op) &&
                  llvm::all_of(op->getOperands(), shared);
    if (common || uniformOwnerInputs(*op, shared)) {
      auto *inst = b.clone(*op, first);
      for (auto &member : llvm::drop_begin(members))
        member.map(op->getResults(), inst->getResults());
      continue;
    }
    Location loc = op->getLoc();
    if (auto loop = dyn_cast<scf::ForOp>(op);
        loop && shared(loop.getLowerBound()) && shared(loop.getUpperBound()) &&
        shared(loop.getStep()) && !loop->hasAttr("cpu.serial_member_stores")) {
      auto projected = b.create<scf::ForOp>(loc, first.lookupOrDefault(loop.getLowerBound()),
          first.lookupOrDefault(loop.getUpperBound()), first.lookupOrDefault(loop.getStep()),
          projectValues(loop.getInitArgs(), members),
          [&](OpBuilder &nested, Location, Value iv, ValueRange carry) {
            SmallVector<IRMapping> body(members.begin(), members.end());
            for (auto &member : body)
              member.map(loop.getInductionVar(), iv);
            bindResults(loop.getRegionIterArgs(), carry, body);
            projectRegion(nested, *loop.getBody(), body);
          });
      projected->setAttrs(loop->getAttrs());
      bindResults(loop.getResults(), projected.getResults(), members);
      continue;
    }
    for (auto &member : members)
      b.clone(*op, member);
  }
}

void projectOwnerGroup(func::FuncOp fn, Operation &space, const RowMachine &machine) {
  auto width = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  if (auto workerWidth = space.getAttrOfType<IntegerAttr>("cpu.worker_batch"))
    width = workerWidth;
  auto axis = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  auto grain = space.getAttrOfType<IntegerAttr>("cpu.grain");
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!width || width.getInt() < 2 || !axis || !grain || !axes ||
      grain.getInt() % width.getInt() ||
      space.hasAttr("cpu.explicit_owner_group") || space.hasAttr("cpu.fold_tile") ||
      space.hasAttr("cpu.owner_packet") ||
      space.hasAttr("cpu.owner_pitch") || space.hasAttr("cpu.column_partitions") ||
      space.hasAttr("cpu.owner_vector_lanes"))
    return;
  unsigned pos = axis.getInt();
  int64_t lanes = width.getInt();
  int64_t extent = dimOfCpuView(fn, space.getOperand(pos), "cpu.shape", axes[pos]);
  if (extent <= 0 || extent % lanes || ownerRadices(space).front() != pos)
    return;
  bool unsupported = space.walk([&](Operation *op) {
    if (op->hasAttr("cpu.task_setup") || op->hasAttr("cpu.group_once") ||
        op->hasAttr("cpu.prefix_bound") || op->hasAttr("cpu.score_product") ||
        op->getName().getStringRef() == "cpu.local_buffer" ||
        op->getName().getStringRef() == "cpu.owner_lane")
      return WalkResult::interrupt();
    for (Value value : op->getResults()) {
      if (auto type = dyn_cast<VectorType>(value.getType()); type && type.getRank() > 1)
        return WalkResult::interrupt();
      if (machine.materializeMatrixScores && isa<RankedTensorType>(value.getType())) {
        auto member = kir::memberAxis(value);
        if (!member || kir::memberExtent(fn, value, "cpu.shape") >= 64)
          return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  }).wasInterrupted();
  if (unsupported)
    return;

  Block &body = space.getRegion(0).front();
  SmallVector<Operation *> ops;
  for (Operation &op : body.without_terminator())
    ops.push_back(&op);
  OpBuilder b(&body.front());
  SmallVector<IRMapping> members(lanes);
  Value start = body.getArgument(pos);
  auto loc = space.getLoc();
  for (int64_t lane = 1; lane < lanes; ++lane) {
    Value offset = b.create<arith::ConstantIndexOp>(loc, lane);
    members[lane].map(start, b.create<arith::AddIOp>(loc, start, offset).getResult());
  }
  projectMembers(b, ops, members);
  for (auto *op : llvm::reverse(ops))
    op->erase();
  space.setAttr("cpu.explicit_owner_group", b.getUnitAttr());
}

struct ProjectOwnerGroups : PassWrapper<ProjectOwnerGroups, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ProjectOwnerGroups)
  explicit ProjectOwnerGroups(const RowMachine &machine) : machine(machine) {}
  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>())
      if (ownerTask(fn))
        projectOwnerGroup(fn, fn.front().front().getRegion(0).front().front(), machine);
  }
  const RowMachine &machine;
};
} // namespace

void addOwnerGroupProjection(OpPassManager &pm, const compilerinfra::TargetProfile &profile) {
  if (auto *machine = profile.services.get<RowMachine>())
    pm.addPass(std::make_unique<ProjectOwnerGroups>(*machine));
}
} // namespace intentdsl::cpu
