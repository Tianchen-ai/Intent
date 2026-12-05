#include "intentdsl/levels/storage/dsa/ir/Transfers.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "mlir/IR/TypeUtilities.h"
#include <numeric>
namespace intentdsl::dsa {
using namespace mlir;
namespace {
bool isFilterPrefix(Operation *scan) {
  if (!scan || scan->getName().getStringRef() != "block.scan_sum" ||
      !scan->hasOneUse())
    return false;
  auto *op = *scan->getUsers().begin();
  if (op->getName().getStringRef() != "dsa.scatter_fragment" ||
      op->getOperand(6) != scan->getResult(0))
    return false;
  auto *cast = scan->getOperand(0).getDefiningOp();
  return cast && cast->getName().getStringRef() == "block.cast" &&
         cast->getOperand(0) == op->getOperand(5) &&
         getElementTypeOrSelf(scan->getResult(0).getType()).isInteger(32) &&
         getElementTypeOrSelf(op->getOperand(7).getType()).isInteger(32);
}

Value filterNonzeroInput(Operation *scan) {
  if (!isFilterPrefix(scan))
    return {};
  auto cast = scan->getOperand(0).getDefiningOp();
  auto pred = cast->getOperand(0).getDefiningOp();
  if (!cast->hasOneUse() || !pred ||
      pred->getName().getStringRef() != "block.ne" ||
      std::distance(pred->use_begin(), pred->use_end()) != 2)
    return {};
  auto src = pred->getOperand(0);
  auto zero = pred->getOperand(1).getDefiningOp();
  auto v = zero ? zero->getAttrOfType<FloatAttr>("value") : FloatAttr{};
  if (!v || !v.getValue().isZero() ||
      !getElementTypeOrSelf(src.getType()).isF32() || !src.getDefiningOp() ||
      src.getDefiningOp()->getName().getStringRef() != "dsa.await")
    return {};
  return src;
}

int rankOf(Type t) {
  auto shape = dyn_cast<RankedTensorType>(t);
  return shape ? shape.getRank() : 0;
}
bool isSum(Operation &op) {
  return op.getName().getStringRef() == "dsa.reduce" &&
         op.getAttr("algebra") == StringAttr::get(op.getContext(), "sum");
}
constexpr int64_t reductionSlotElements = 32;
LogicalResult planPhase(Operation &phase, int64_t maxStageSlots, bool wide,
                        bool install) {
  auto &body = phase.getRegion(1).front();
  auto transpose = [&](Operation &o) {
    return wide &&
           !phase.getParentOfType<func::FuncOp>()->hasAttr("kir.owner_axis") &&
           projectsTransposed2D(&o);
  };
  auto numRowSums = llvm::count_if(body, isSum);
  DenseSet<Operation *> direct, writes, after, flush;
  SmallVector<Operation *> stagedSums, deferredRank1Ops;
  DenseMap<Operation *, IntegerAttr> slots;
  Builder b(phase.getContext());
  bool transposed = false, fullPitch = false;
  for (auto &op : body) {
    auto n = op.getName().stripDialect();
    transposed |= transpose(op);
    fullPitch |= n == "reduce" || n == "exp" || n == "div" || n == "sqrt" ||
                 ((n == "mul" || n == "cast") &&
                  getElementTypeOrSelf(op.getResult(0)).isBF16());
    if (n != "write_back" || transpose(op) ||
        !op.getAttrOfType<BoolAttr>("async").getValue())
      continue;
    auto src = op.getOperand(1).getDefiningOp();
    if (src && src->getBlock() == &body &&
        src->getName().stripDialect() != "await" &&
        rankOf(src->getResult(0).getType()) == 2 && direct.insert(src).second)
      writes.insert(&op);
  }
  llvm::DenseSet<Operation *> skipOps;
  llvm::DenseSet<Operation *> casts;
  for (auto &inst : body) {
    auto code = inst.getName().getStringRef();
    if (filterNonzeroInput(&inst)) {
      auto *cast = inst.getOperand(0).getDefiningOp();
      skipOps.insert(cast);
      skipOps.insert(cast->getOperand(0).getDefiningOp());
    }
    if (code == "block.linear_index" && inst.hasOneUse() &&
        inst.use_begin()->getOwner()->getName().getStringRef() ==
            "block.uniform" &&
        inst.use_begin()->getOwner()->getBlock() == &body)
      skipOps.insert(&inst);
    if (code == "block.gt" && inst.hasOneUse()) {
      auto *user = inst.use_begin()->getOwner();
      int r0 = rankOf(inst.getOperand(0).getType()),
          r1 = rankOf(inst.getOperand(1).getType());
      if (user->getBlock() == &body &&
          user->getName().getStringRef() == "block.cast" &&
          rankOf(inst.getResult(0).getType()) == 2 &&
          getElementTypeOrSelf(inst.getOperand(0).getType()).isF32() &&
          getElementTypeOrSelf(inst.getOperand(1).getType()).isF32() &&
          getElementTypeOrSelf(user->getResult(0).getType()).isF32() &&
          ((r0 == 2 && (r1 == 2 || r1 == 0)) || (r0 == 0 && r1 == 2))) {
        skipOps.insert(&inst);
        casts.insert(user);
      }
    }
  }

  for (auto &inst : body) {
    auto n = inst.getName().stripDialect();
    if (skipOps.contains(&inst) || n == "window" || n == "member_axis" ||
        n == "slab_axis")
      continue;
    if (!stagedSums.empty()) {
      if (inst.getNumResults() == 1 &&
          rankOf(inst.getResult(0).getType()) == 1 &&
          (n == "add" || n == "sub" || n == "mul")) {
        deferredRank1Ops.push_back(&inst);
        after.insert(&inst);
        continue;
      }
      bool needFlush = false;
      for (Value opnd : inst.getOperands()) {
        for (auto &sr : stagedSums)
          if (opnd == sr->getResult(0))
            needFlush = true;
        for (Operation *defOp : deferredRank1Ops)
          if (opnd == defOp->getResult(0))
            needFlush = true;
      }
      if (!needFlush) {
        if (n == "await") {
          needFlush = false;
        } else if (n == "reduce" && isSum(inst)) {
          if (static_cast<int64_t>(stagedSums.size()) >= maxStageSlots)
            needFlush = true;
        } else if ((n == "add" || n == "sub" || n == "mul" || n == "cast") &&
                   inst.getNumResults() == 1 &&
                   rankOf(inst.getResult(0).getType()) == 2) {
          Type dEl = getElementTypeOrSelf(inst.getResult(0).getType());
          bool pureVec = false;
          if (n == "cast") {
            Type sEl = getElementTypeOrSelf(inst.getOperand(0).getType());
            pureVec = (((dEl.isF16() && sEl.isF32()) ||
                        (dEl.isF32() && sEl.isF16())));
          } else {
            int r0 = rankOf(inst.getOperand(0).getType());
            int r1 = rankOf(inst.getOperand(1).getType());
            pureVec = (dEl.isF32() || dEl.isF16() || dEl.isInteger(32)) &&
                      ((r0 == 2 && r1 == 2) || (r0 == 2 && r1 == 0) ||
                       (r0 == 0 && r1 == 2) || (r0 == 2 && r1 == 1) ||
                       (r0 == 1 && r1 == 2 && (n == "add" || n == "mul")));
          }
          if (!pureVec) {
            needFlush = true;
          } else if (!direct.contains(&inst)) {
            Attribute dstOff = inst.getAttr("dsa.offset");
            for (auto &sr : stagedSums)
              if (auto *in = sr->getOperand(0).getDefiningOp();
                  in && in->getAttr("dsa.offset") &&
                  dstOff == in->getAttr("dsa.offset"))
                needFlush = true;
          }
        } else {
          needFlush = true;
        }
      }
      if (needFlush) {
        flush.insert(&inst);
        stagedSums.clear();
        deferredRank1Ops.clear();
      }
    }

    if (isSum(inst) && numRowSums >= 2 && maxStageSlots >= 2) {
      slots[&inst] =
          b.getI64IntegerAttr(stagedSums.size() * reductionSlotElements);
      stagedSums.push_back(&inst);
    }
  }
  auto field = [&](Operation &op, StringRef name, Attribute a) {
    if (install && a)
      op.setAttr(name, a);
    return op.getAttr(name) == a;
  };
  if (!field(phase, "dsa.padded_members",
             transposed && !fullPitch ? b.getUnitAttr() : UnitAttr{}))
    return failure();
  for (auto &op : body) {
    auto flag = [&](StringRef name, bool enabled) {
      return field(op, name, enabled ? b.getUnitAttr() : UnitAttr{});
    };
    if (!flag("dsa.folded_member", skipOps.contains(&op)) ||
        !flag("dsa.cast_comparison", casts.contains(&op)) ||
        !flag("dsa.filter_prefix", isFilterPrefix(&op)) ||
        !flag("dsa.filter_nonzero", bool(filterNonzeroInput(&op))) ||
        !flag("dsa.stage_direct", writes.contains(&op)) ||
        !flag("dsa.after_reductions", after.contains(&op)) ||
        !flag("dsa.finish_reductions", flush.contains(&op)) ||
        !field(op, "dsa.sum_offset", slots.lookup(&op)))
      return op.emitError("invalid row reduction or publication schedule");
  }
  return success();
}
} // namespace
LogicalResult rowSweeps(func::FuncOp fn, const CallFacts &facts, bool install) {
  Builder b(fn.getContext());
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.layout");
  bool resident = fn->getAttrOfType<StringAttr>("block.topology") == "resident";
  int64_t batch = layout.getAs<IntegerAttr>("batch").getInt();
  int64_t minPitch = INT64_MAX, boundRows = 0, boundColumns = 0,
          widthMultiple = 0;
  bool fullMembers = false, fullColumns = false, multiMember = false;
  int64_t maxRows = 1;
  auto slot = intentdsl::domainSlot(fn);
  int64_t m = 1, n = 1;
  if (slot >= 0 && slot < fn.getNumArguments()) {
    auto domain = fn.getArgument(slot);
    auto shape = dyn_cast<MemRefType>(domain.getType());
    auto owner = fn->getAttrOfType<IntegerAttr>("kir.owner_axis");
    for (int64_t i = 0; shape && i < shape.getRank(); ++i) {
      auto extent = intentdsl::dsa::boundViewField(domain, i, facts, false);
      bool outer = owner ? i == owner.getInt() : i + 1 < shape.getRank();
      auto &size = outer ? m : n;
      if (!extent || *extent <= 0 ||
          __builtin_mul_overflow(size, *extent, &size)) {
        m = n = 0;
        break;
      }
    }
    fullMembers = shape && m > 0 && (resident || batch == 1);
    fullColumns = shape && n > 0;
    if (shape) {
      boundRows = m;
      boundColumns = n;
    }
  }
  if (auto rowsAttr = layout.getAs<ArrayAttr>("rows")) {
    for (auto a : rowsAttr) {
      auto alloc = cast<DictionaryAttr>(a);
      auto id = alloc.getAs<IntegerAttr>("id");
      minPitch = std::min(minPitch, alloc.getAs<IntegerAttr>("pitch").getInt());
      for (auto cfg : fn->getAttrOfType<ArrayAttr>("block.configs")) {
        auto row = cast<DictionaryAttr>(cfg);
        if (row.get("id") == id) {
          maxRows = std::max(maxRows, row.getAs<IntegerAttr>("rows").getInt());
          int64_t members = row.getAs<IntegerAttr>("rows").getInt() * batch;
          widthMultiple =
              std::gcd(widthMultiple, row.getAs<IntegerAttr>("width").getInt());
          fullMembers &= m % members == 0;
          fullColumns &= n % row.getAs<IntegerAttr>("width").getInt() == 0;
        }
      }
    }
  }
  if (minPitch == INT64_MAX)
    minPitch = 0;
  multiMember = (maxRows * batch) > 1;
  NamedAttrList attrs;
  attrs.set("rows", b.getI64IntegerAttr(boundRows));
  attrs.set("columns", b.getI64IntegerAttr(boundColumns));
  attrs.set("width_multiple", b.getI64IntegerAttr(widthMultiple));
  if (fullMembers)
    attrs.set("full_members", b.getUnitAttr());
  if (fullColumns)
    attrs.set("full_columns", b.getUnitAttr());
  if (multiMember)
    attrs.set("multiple_members", b.getUnitAttr());
  auto shape = attrs.getDictionary(fn.getContext());
  if (install)
    fn->setAttr("dsa.row_domain", shape);
  if (fn->getAttr("dsa.row_domain") != shape)
    return fn.emitError("invalid row iteration domain");
  bool wide = layout.getAs<BoolAttr>("group_temporaries").getValue();
  auto walk = fn.walk([&](Operation *op) {
    if (op->getName().getStringRef() == "dsa.phase" &&
        failed(planPhase(*op, minPitch / reductionSlotElements, wide, install)))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return success(!walk.wasInterrupted());
}
} // namespace intentdsl::dsa
