#include "intentdsl/levels/algorithm/kir/ir/Segment.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/cpu/ir/RowSchedule.h"
#include "intentdsl/levels/execution/cpu/ir/IndexedEffects.h"
#include "intentdsl/levels/execution/cpu/ir/Pack.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"

namespace intentdsl::cpu {
using namespace mlir;
static int64_t laneCount(mlir::Operation *task, int64_t vectorBits) {
  if (task->hasAttr("cpu.member_tasks")) {
    bool hasSegSize = task->walk([](mlir::Operation *o) {
                            auto n = o->getName().stripDialect();
                            return n == "segment_size"
                                       ? mlir::WalkResult::interrupt()
                                       : mlir::WalkResult::advance();
                          })
                          .wasInterrupted();
    if (hasSegSize)
      return 1;
  }
  // Keep the mixed-precision accumulation width. Uniform half arithmetic
  // and half copies can occupy all the lanes in the same register.
  bool half = true;
  bool hasUniform = false;
  task->walk([&](mlir::Operation *op) {
    if (op->getName().stripDialect() == "uniform")
      hasUniform = true;
    for (auto type : op->getResultTypes()) {
      auto shape = mlir::dyn_cast<mlir::ShapedType>(type);
      if (shape && !mlir::isa<mlir::MemRefType>(type))
        half &= shape.getElementType().isF16();
    }
  });
  if (hasUniform && vectorBits >= 512)
    return 32;
  return vectorBits / (half ? 16 : 32);
}

bool isRowReduction(Operation *op) {
  auto kind = op->getName().stripDialect();
  return kind == "sum" || kind == "max_num" || kind == "welford";
}

static DenseSet<Operation *> producers(Block &bb, ArrayRef<Value> roots,
                                       const DenseSet<Operation *> &stop) {
  DenseSet<Operation *> found;
  SmallVector<Value> work(roots);
  while (!work.empty()) {
    Operation *op = work.pop_back_val().getDefiningOp();
    if (op && op->getBlock() == &bb && !stop.contains(op) &&
        found.insert(op).second)
      llvm::append_range(work, op->getOperands());
  }
  return found;
}

namespace {
bool dependsOn(Value v, Value target) {
  if (v == target)
    return true;
  if (Operation *def = v.getDefiningOp()) {
    for (Value opnd : def->getOperands())
      if (dependsOn(opnd, target))
        return true;
  }
  return false;
}

bool featureLanes(Operation &task, Operation *opPtr) {
  int64_t domArg = task.getAttrOfType<IntegerAttr>("domain_arg").getInt();
  if (cast<MemRefType>(task.getOperand(domArg).getType()).getRank() < 2)
    return false;

  if (opPtr->getNumRegions() != 1 || opPtr->getRegion(0).empty())
    return false;
  Block &segBb = opPtr->getRegion(0).front();
  if (segBb.getNumArguments() != 2)
    return false;
  Value colArg = segBb.getArgument(1);
  for (Operation *user : colArg.getUsers())
    if (user->getBlock() != &segBb ||
        user->getName().stripDialect() != "member_load")
      return false;
  for (Operation &scOp : segBb) {
    if (scOp.getName().stripDialect() != "member_load")
      continue;
    auto vt = cast<MemRefType>(scOp.getOperand(0).getType());
    auto coords = scOp.getOperands().drop_front();
    if (coords.empty())
      return false;
    if (coords.back() == colArg) {
      if (vt.getRank() != 2)
        return false;
      for (Value c : coords.drop_back())
        if (dependsOn(c, colArg))
          return false;
    } else {
      for (Value c : coords)
        if (dependsOn(c, colArg))
          return false;
    }
  }
  return true;
}

bool gatherLanes(func::FuncOp fn, const CallFacts &facts, Operation &segOp,
                 int64_t width) {
  if (segOp.getName().stripDialect() != "ordered_sum" ||
      segOp.getNumRegions() != 1 || segOp.getRegion(0).empty())
    return false;
  auto &segBb = segOp.getRegion(0).front();
  llvm::DenseSet<Value> vecVals;
  vecVals.insert(segBb.getArgument(0));
  for (Operation &scOp : segBb) {
    StringRef scCode = scOp.getName().stripDialect();
    if (scCode == "term")
      return vecVals.contains(scOp.getOperand(0));
    if (scCode == "member_load") {
      if (scOp.getNumOperands() != 2)
        return false;
      auto vt = dyn_cast<MemRefType>(scOp.getOperand(0).getType());
      auto ba = dyn_cast<BlockArgument>(scOp.getOperand(0));
      if (!vt || vt.getRank() != 1 || !ba)
        return false;
      unsigned slot = ba.getArgNumber() - 1;
      if (auto src = fn.getArgAttrOfType<IntegerAttr>(slot, "kir.source"))
        slot = src.getInt();
      auto *record = slot < facts.arguments.size()
                         ? facts.arguments[slot].getAsObject()
                         : nullptr;
      auto *shape = record ? record->getArray("shape") : nullptr;
      if (!shape || shape->size() != 1 ||
          shape->front().getAsInteger().value_or(0) <= width)
        return false;
      Value cVal = scOp.getOperand(1);
      if (cVal != segBb.getArgument(0) && !vecVals.contains(cVal))
        return false;
      if (cVal != segBb.getArgument(0) && !cVal.getType().isInteger(32) &&
          !cVal.getType().isInteger(64))
        return false;
      vecVals.insert(scOp.getResult(0));
    } else if (scCode == "cast") {
      if (!vecVals.contains(scOp.getOperand(0)))
        return false;
      vecVals.insert(scOp.getResult(0));
    } else if (scCode == "mul" || scCode == "add") {
      if (!scOp.getResult(0).getType().isF32())
        return false;
      vecVals.insert(scOp.getResult(0));
    } else {
      return false;
    }
  }
  return false;
}
} // namespace

void scheduleRows(func::FuncOp fn, const CallFacts &facts,
                  const RowMachine &machine) {
  auto &task = fn.front().front();
  if (task.getName().getStringRef() != "cpu.task")
    return;
  Builder b(fn.getContext());
  auto &bb = task.getRegion(0).front();
  const int64_t lanes = laneCount(&task, machine.vectorBits);
  task.setAttr("cpu.row_lanes", b.getI64IntegerAttr(lanes));
  auto walk = task.getAttrOfType<StringAttr>("cpu.walk").getValue();
  unsigned slot = task.getAttrOfType<IntegerAttr>("domain_arg").getInt();
  auto owner = fn->getAttrOfType<IntegerAttr>("kir.owner_axis");
  int64_t cols = -1;
  if (!task.hasAttr("cpu.member_tasks") && walk != "destination") {
    if (auto *shape = facts.shapeOf(fn.getArgument(slot));
        shape && !shape->empty()) {
      if (walk == "source") {
        int64_t rows = 1;
        if (owner && owner.getInt() >= 0 &&
            size_t(owner.getInt()) < shape->size())
          rows = (*shape)[owner.getInt()].getAsInteger().value_or(-1);
        else
          for (size_t axis = 0; axis + 1 < shape->size(); ++axis) {
            auto dim = (*shape)[axis].getAsInteger();
            if (!dim || *dim < 0 || __builtin_mul_overflow(rows, *dim, &rows)) {
              rows = -1;
              break;
            }
          }
        if (rows > 0)
          task.setAttr("cpu.row_count", b.getI64IntegerAttr(rows));
      }
      cols = shape->back().getAsInteger().value_or(-1);
      if (cols > 0)
        task.setAttr("cpu.row_columns", b.getI64IntegerAttr(cols));
    }
  }
  auto rows = task.getAttrOfType<ArrayAttr>("rows");
  int64_t width =
      cast<DictionaryAttr>(rows[0]).getAs<IntegerAttr>("columns").getInt();
  if (!llvm::all_of(rows, [&](Attribute a) {
        return cast<DictionaryAttr>(a).getAs<IntegerAttr>("columns").getInt() ==
               width;
      }))
    width = 0;
  if (!owner && cols > 0 && width > 0 && cols % width == 0)
    task.setAttr("cpu.full_panels", b.getUnitAttr());
  if (walk == "tile") {
    int64_t tile = task.getAttrOfType<IntegerAttr>("cpu.tile").getInt();
    int64_t tail = std::clamp<int64_t>(machine.vectorBits / 32, 1, tile);
    if (cols > 0 && cols % tile == 0)
      task.setAttr("cpu.full_tiles", b.getUnitAttr());
    else if (cols > 0 && tile % tail == 0 && cols % tail == 0 && tail > 1)
      task.setAttr("cpu.full_tail_vectors", b.getUnitAttr());
    return;
  }
  if (reservations(bb) || atomicMembers(bb) || packed(bb))
    return;
  // Group independent reductions of the same algebra without crossing any
  // dependency. A Welford state already consumes several accumulators.
  const bool panels = machine.panelRowSweeps;
  const unsigned limit =
      panels ? (machine.boundWidening && bb.getOperations().size() > 33 ? 2 : 4)
             : (lanes >= 16 ? 16 : 8);
  SmallVector<Operation *> reductions;
  SmallVector<Value> writes;
  bool irregular = false, ownerStore = false, random = false;
  for (auto &op : bb.without_terminator()) {
    auto n = op.getName().stripDialect();
    if (n == "ordered_sum") {
      if (featureLanes(task, &op))
        op.setAttr("cpu.feature_lanes", b.getUnitAttr());
      if (kir::contiguousFeatureRead(&op))
        op.setAttr("cpu.contiguous_feature", b.getUnitAttr());
      int64_t gatherWidth = 8;
      if (kir::hasFastMath(&op, arith::FastMathFlags::reassoc))
        if (auto width = task.getAttrOfType<IntegerAttr>("cpu.segment_width"))
          gatherWidth = width.getInt();
      if (gatherLanes(fn, facts, op, gatherWidth))
        op.setAttr("cpu.gather_lanes", b.getI64IntegerAttr(gatherWidth));
    }
    if (isRowReduction(&op))
      reductions.push_back(&op);
    if (n == "write")
      writes.push_back(op.getOperand(2));
    ownerStore |= n == "write_owner";
    random |= n == "uniform";
    irregular |= n == "ordered_sum" || n == "segment_length" ||
                 n == "scan_sum" || n == "count_keys" || n == "column_sum" ||
                 n == "gather_row";
  }
  DenseSet<Operation *> done, prior;
  SmallVector<Value> lastInputs;
  unsigned stages = 0;
  bool moments = false;
  for (auto *first : reductions) {
    if (done.contains(first))
      continue;
    prior = done;
    lastInputs.clear();
    auto kind = first->getName().stripDialect();
    moments |= kind == "welford";
    for (auto *r : reductions) {
      if (done.contains(r) || r->getName() != first->getName())
        continue;
      if (r != first && llvm::any_of(producers(bb, {r->getOperand(0)}, prior),
                                     isRowReduction))
        continue;
      done.insert(r);
      r->setAttr("cpu.sweep", b.getI64IntegerAttr(stages));
      lastInputs.push_back(r->getOperand(0));
      if (lastInputs.size() >= limit || kind == "welford" ||
          (!panels && kind != "sum"))
        break;
    }
    ++stages;
  }
  // A publication may follow the last sweep on which it depends. Preserve
  // source order inside each group and issue the owner stores exactly once.
  unsigned nOps = bb.getOperations().size() - 1;
  size_t limitStores = !panels || irregular ? std::max<size_t>(1, writes.size())
                       : nOps > 128         ? 1
                       : machine.boundWidening && nOps > 32 ? 2
                                                            : 4;
  SmallVector<SmallVector<Operation *>> groups(stages + 1);
  for (auto &op : bb.without_terminator()) {
    if (op.getName().stripDialect() != "write")
      continue;
    size_t after = stages;
    if (stages > 1 && writes.size() > limitStores) {
      // Stage zero is the first reduction. The last bucket is the final
      // publication, including stores with no reduction dependency.
      std::optional<size_t> latest;
      for (Operation *producer : producers(bb, {op.getOperand(2)}, {}))
        if (auto sweep = producer->getAttrOfType<IntegerAttr>("cpu.sweep"))
          latest = std::max(latest.value_or(0), size_t(sweep.getInt()));
      after = latest.value_or(stages);
    }
    groups[after].push_back(&op);
    if (nOps == 2) {
      auto *src = op.getOperand(2).getDefiningOp();
      if (src && src->getBlock() == &bb) {
        auto n = src->getName().stripDialect();
        if (n == "count_keys" || n == "gather_row")
          op.setAttr("cpu.store_range",
                     b.getStringAttr(n == "count_keys" ? "private_bins"
                                                       : "indexed_copy"));
        else if (n == "read") {
          auto input = cast<MemRefType>(src->getOperand(0).getType());
          auto out = cast<MemRefType>(op.getOperand(0).getType());
          if (input.getRank() == 2 && out.getRank() == 2 &&
              input.getElementType() == out.getElementType())
            op.setAttr("cpu.store_range", b.getStringAttr("copy"));
        }
      }
    }
  }
  SmallVector<int64_t> afterSweep;
  for (auto [phase, ready] : llvm::enumerate(groups)) {
    if (phase == stages) {
      task.setAttr("cpu.owner_publication",
                   b.getI64IntegerAttr(afterSweep.size()));
      if (ready.empty() || ready.size() > limitStores)
        afterSweep.push_back(stages);
    }
    for (auto [i, op] : llvm::enumerate(ready)) {
      if (i % limitStores == 0)
        afterSweep.push_back(std::min<size_t>(phase + 1, stages));
      op->setAttr("cpu.publication",
                  b.getI64IntegerAttr(afterSweep.size() - 1));
    }
  }
  task.setAttr("cpu.publish_after", b.getDenseI64ArrayAttr(afterSweep));
  if (irregular)
    task.setAttr("cpu.irregular_sweep", b.getUnitAttr());
  if (!stages || irregular || writes.empty() || ownerStore)
    return;
  if (panels && (owner || !width || stages > 2 || moments))
    return;
  // Retain the cut from the final reduction to publication. Recompute a
  // widening cast on reload so the scratch keeps its narrow representation.
  auto from = producers(bb, lastInputs, prior),
       to = producers(bb, writes, done);
  if (!panels && !(random ? stages == 1 : llvm::any_of(from, [](Operation *op) {
        return op->getName().stripDialect() == "exp";
      })))
    return;
  DenseSet<Value> direct(writes.begin(), writes.end());
  DenseSet<Operation *> recast;
  auto crosses = [&](Value v) {
    return direct.contains(v) || llvm::any_of(v.getUsers(), [&](Operation *u) {
             return (to.contains(u) && !from.contains(u)) || recast.contains(u);
           });
  };
  for (auto &op : llvm::reverse(bb.without_terminator())) {
    if (!from.contains(&op) || op.getName().stripDialect() != "cast" ||
        !from.contains(op.getOperand(0).getDefiningOp()) ||
        !crosses(op.getResult(0)))
      continue;
    auto in = dyn_cast<RankedTensorType>(op.getOperand(0).getType());
    auto out = dyn_cast<RankedTensorType>(op.getResult(0).getType());
    if (in && out &&
        (in.getElementType().isBF16() || in.getElementType().isF16()) &&
        in.getElementTypeBitWidth() < out.getElementTypeBitWidth())
      recast.insert(&op);
  }
  SmallVector<Operation *> cut;
  int64_t bytes = 0;
  for (auto &op : bb.without_terminator()) {
    if (!from.contains(&op) || recast.contains(&op) || op.getNumResults() != 1)
      continue;
    auto n = op.getName().stripDialect();
    auto type = dyn_cast<RankedTensorType>(op.getResult(0).getType());
    if (panels && (!type || n == "read" || n == "uniform" || n == "constant"))
      continue;
    if (!crosses(op.getResult(0)))
      continue;
    if (!type ||
        !(type.getElementType().isF16() || type.getElementType().isBF16() ||
          type.getElementType().isF32()))
      return;
    cut.push_back(&op);
    bytes += type.getElementTypeBitWidth() / 8;
  }
  if (cut.empty() || cut.size() > 4)
    return;
  int64_t cap = 8192;
  if (panels)
    cap = std::min(
        cap,
        (std::max<int64_t>(16384, machine.ownerStackBytes * 3 / 4) / bytes) &
            ~int64_t(63));
  else if (owner)
    cols = -1;
  else if (cols > cap)
    return;
  if (cols > 0)
    cap = std::min<int64_t>(cap, llvm::alignTo(cols, 64));
  if (panels && cap < std::max<int64_t>(64, width))
    return;
  task.setAttr("cpu.cache_columns", b.getI64IntegerAttr(cap));
  for (auto *op : cut)
    op->setAttr("cpu.cache_member", b.getUnitAttr());
}

FailureOr<RowSchedule> readRowSchedule(Operation &task) {
  RowSchedule result;
  if (auto c = task.getAttrOfType<IntegerAttr>("cpu.cache_columns"))
    result.cacheColumns = c.getInt();
  if (auto c = task.getAttrOfType<IntegerAttr>("cpu.row_columns"))
    result.columns = c.getInt();
  if (auto phases =
          task.getAttrOfType<DenseI64ArrayAttr>("cpu.publish_after")) {
    auto owners = task.getAttrOfType<IntegerAttr>("cpu.owner_publication");
    for (auto [i, phase] : llvm::enumerate(phases.asArrayRef()))
      result.publications.push_back(
          {{}, size_t(phase), owners && i == size_t(owners.getInt())});
  }
  for (auto &op : task.getRegion(0).front().without_terminator()) {
    if (op.getName().stripDialect() == "write") {
      result.writes.push_back(&op);
      if (auto group = op.getAttrOfType<IntegerAttr>("cpu.publication")) {
        if (size_t(group.getInt()) >= result.publications.size())
          return op.emitError("invalid CPU publication");
        result.publications[group.getInt()].writes.push_back(&op);
      }
    } else if (op.getName().stripDialect() == "write_owner") {
      result.ownerWrites.push_back(&op);
    }
    if (isRowReduction(&op)) {
      auto stage = op.getAttrOfType<IntegerAttr>("cpu.sweep");
      if (!stage || stage.getInt() < 0 ||
          uint64_t(stage.getInt()) > result.stages.size())
        return op.emitError("invalid or missing CPU reduction sweep");
      if (size_t(stage.getInt()) == result.stages.size())
        result.stages.emplace_back();
      result.stages[stage.getInt()].push_back(&op);
    }
    if (op.hasAttr("cpu.cache_member"))
      result.cached.push_back(op.getResult(0));
  }
  if (llvm::any_of(result.publications, [&](auto &p) {
        return p.afterSweep > result.stages.size();
      }))
    return task.emitError(
        "publication refers to a missing CPU reduction sweep");
  return result;
}
} // namespace intentdsl::cpu
