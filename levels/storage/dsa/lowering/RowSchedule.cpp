#include "intentdsl/levels/storage/dsa/ir/Broadcast.h"
#include "intentdsl/levels/storage/dsa/ir/Transfers.h"
#include "intentdsl/levels/algorithm/kir/ir/Segment.h"
#include "mlir/IR/TypeUtilities.h"
namespace intentdsl::dsa {
using namespace mlir;
namespace {
// Offset in bytes is pitch * (perGroup * R * slots + perMember).
// The same formula describes every admitted specialization of this phase.
LogicalResult phaseOffsets(func::FuncOp f, const LocalSupply &supply,
                           bool install) {
  Builder b(f.getContext());
  auto phases = f.walk([&](Operation *p) {
    if (p->getName().getStringRef() != "dsa.phase")
      return WalkResult::advance();
    int64_t grouped = 0, local = 0;
    auto attach = [&](Operation &o, StringRef attr, int64_t g, int64_t l) {
      auto address = b.getDenseI64ArrayAttr({g, l});
      if (install)
        o.setAttr(attr, address);
      return o.getAttr(attr) == address;
    };
    auto &compute = p->getRegion(1).front();
    for (auto &o : p->getRegion(0).front().without_terminator()) {
      if (o.getName().getStringRef() == "dsa.window" ||
          o.getName().getStringRef() == "dsa.member_axis" ||
          o.getName().getStringRef() == "dsa.slab_axis" ||
          o.getName().getStringRef() == "dsa.lookup_axis" ||
          o.hasAttr("dsa.shared"))
        continue;
      if (o.getName().getStringRef() != "dsa.copy_in" ||
          !attach(o, "dsa.offset", grouped, 0))
        return WalkResult::interrupt();
      grouped +=
          cast<MemRefType>(o.getOperand(0).getType()).getElementTypeBitWidth() /
          8;
    }
    for (auto &o : compute) {
      if (o.getName().getStringRef() != "dsa.write_back")
        continue;
      auto asyncAttr = o.getAttrOfType<BoolAttr>("async");
      if (!asyncAttr || !asyncAttr.getValue())
        continue;
      if (!attach(o, "dsa.write_offset", grouped, 0))
        return WalkResult::interrupt();
      grouped +=
          cast<MemRefType>(o.getOperand(0).getType()).getElementTypeBitWidth() /
          8;
    }
    for (auto &o : p->getRegion(0).front().without_terminator()) {
      if (o.getName().getStringRef() != "dsa.copy_in" ||
          !o.hasAttr("dsa.shared"))
        continue;
      if (!attach(o, "dsa.offset", grouped, local))
        return WalkResult::interrupt();
      local +=
          cast<MemRefType>(o.getOperand(0).getType()).getElementTypeBitWidth() /
          8;
    }
    bool reuse = f->getAttrOfType<DictionaryAttr>("dsa.layout")
                     .contains("reuse_temporaries");
    auto temporaries = reuse ? intentdsl::dsa::placeTemporaries(compute)
                             : intentdsl::dsa::TemporaryLayout();
    int64_t tempBase = local;
    for (auto &o : compute) {
      if (o.getNumResults() != 1 || o.getName().getStringRef() == "dsa.await")
        continue;
      auto t = dyn_cast<RankedTensorType>(o.getResult(0).getType());
      if (!t || t.getRank() != 2)
        continue;
      if (reuse && !temporaries.offsets.count(&o))
        return WalkResult::interrupt();
      if (!attach(o, "dsa.offset", grouped,
                  reuse ? tempBase + temporaries.offsets.lookup(&o) : local))
        return WalkResult::interrupt();
      local += (t.getElementTypeBitWidth() + 7) / 8;
    }
    if (reuse)
      local = tempBase + temporaries.peak;
    for (auto &o : compute)
      if (o.getName().getStringRef() == "dsa.reduce" &&
          !attach(o, "dsa.offset", grouped, local))
        return WalkResult::interrupt();
    bool wideGroup = f->getAttrOfType<DictionaryAttr>("dsa.layout")
                         .getAs<BoolAttr>("group_temporaries")
                         .getValue();
    for (auto &o : compute) {
      auto code = o.getName().getStringRef();
      auto resTy = o.getNumResults() == 1
                       ? dyn_cast<RankedTensorType>(o.getResult(0).getType())
                       : RankedTensorType{};
      int64_t tail = tailScratchPerColumn(o, supply);
      if (tail) {
        auto width = b.getI64IntegerAttr(tail);
        if (install)
          o.setAttr("dsa.scratch_tail", width);
        if (o.getAttr("dsa.scratch_tail") != width)
          return WalkResult::interrupt();
      }
      if (supply.approxScratch &&
          f->getAttrOfType<DictionaryAttr>("dsa.layout")
              .contains("approximate_math") &&
          supply.approxScratch(&o) == 0)
        continue;
      if (code == "block.scan_sum") {
        auto addr = b.getDenseI64ArrayAttr({grouped, local});
        if (install)
          o.setAttr("dsa.scan_scratch", addr);
        if (o.getAttr("dsa.scan_scratch") != addr)
          return WalkResult::interrupt();
      }
      if (code == "block.gt" && resTy && resTy.getRank() == 2 &&
          o.getOperand(1).getType().isF32() &&
          !attach(o, "dsa.compare_scratch", grouped, local + sizeof(int32_t)))
        return WalkResult::interrupt();
      if ((code == "block.gt" && resTy && resTy.getRank() == 2 &&
           o.getOperand(1).getType().isF32()) ||
          (code == "block.select" && resTy && resTy.getRank() == 2 &&
           resTy.getElementType().isF16()) ||
          (code == "block.mul" && resTy && resTy.getRank() == 2 &&
           resTy.getElementType().isBF16()) ||
          (code == "block.cast" && resTy && resTy.getRank() == 2 &&
           resTy.getElementType().isBF16()) ||
          (code == "block.div" && resTy && resTy.getRank() == 2 &&
           resTy.getElementType().isF32()) ||
          (code == "block.sqrt" && resTy && resTy.getRank() == 2 &&
           resTy.getElementType().isF32()) ||
          (code == "block.exp" && resTy && resTy.getRank() == 2 &&
           resTy.getElementType().isF32()) ||
          code == "block.summary_reduce" ||
          (wideGroup && intentdsl::dsa::projectsTransposed2D(&o))) {
        auto addr = b.getDenseI64ArrayAttr({grouped, local});
        if (install)
          o.setAttr("dsa.scratch", addr);
        if (o.getAttr("dsa.scratch") != addr)
          return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  if (phases.wasInterrupted())
    return f.emitError("private slot byte binding disagrees with its phase");
  return success();
}
IntegerAttr emptyCountSlot(Operation *phase) {
  if (phase->getName().getStringRef() != "dsa.phase" || phase->getNumResults())
    return {};
  BlockArgument count;
  for (auto &v : phase->getRegion(1).front()) {
    auto n = v.getName().getStringRef();
    if (n == "dsa.scatter_fragment") {
      if (count)
        return {};
      count = dyn_cast<BlockArgument>(v.getOperand(1));
    } else if (!llvm::is_contained(
                   ArrayRef<StringRef>{
                       "dsa.await", "block.constant", "block.ne", "block.cast",
                       "block.scan_sum", "block.member_tile", "dsa.active",
                       "dsa.window", "dsa.complete", "dsa.drain", "dsa.yield",
                       "block.active", "block.rows", "block.columns",
                       "dsa.end"},
                   n))
      return {};
  }
  return count ? Builder(phase->getContext())
                     .getI32IntegerAttr(count.getArgNumber())
               : IntegerAttr{};
}
static bool sameCopyInSpec(Operation &a, Operation &b) {
  if (a.getOperand(0) != b.getOperand(0) ||
      a.getNumOperands() != b.getNumOperands() ||
      projectsConsecutiveRows(&a, 1) != projectsConsecutiveRows(&b, 1) ||
      a.hasAttr("dsa.shared") || b.hasAttr("dsa.shared"))
    return false;
  for (unsigned i = 2; i < a.getNumOperands(); ++i) {
    auto ra = cast<OpResult>(a.getOperand(i));
    auto rb = cast<OpResult>(b.getOperand(i));
    Operation *da = ra.getOwner(), *db = rb.getOwner();
    if (da->getName() != db->getName() ||
        ra.getResultNumber() != rb.getResultNumber())
      return false;
    StringRef dn = da->getName().getStringRef();
    if (dn == "dsa.lookup_axis")
      return false;
    if ((dn == "dsa.member_axis" || dn == "dsa.slab_axis") &&
        (da->getOperand(1) != db->getOperand(1) ||
         da->getAttr("axis") != db->getAttr("axis")))
      return false;
  }
  return true;
}

static bool isPureReductionPhase(Operation &phaseOp, int64_t &outGrouped,
                                 int64_t &outMaxLocal) {
  if (phaseOp.getName().getStringRef() != "dsa.phase" ||
      phaseOp.getNumResults() != 1 ||
      isa<TupleType>(phaseOp.getResult(0).getType()) ||
      phaseOp.hasAttr("dsa.empty_count_slot"))
    return false;
  auto &fetch = phaseOp.getRegion(0).front();
  auto &body = phaseOp.getRegion(1).front();
  outGrouped = 0;
  for (auto &c : fetch.without_terminator()) {
    StringRef cn = c.getName().getStringRef();
    if (cn == "dsa.window" || cn == "dsa.member_axis" || cn == "dsa.slab_axis")
      continue;
    if (cn != "dsa.copy_in" || c.hasAttr("dsa.shared"))
      return false;
    outGrouped += llvm::divideCeil(
        cast<MemRefType>(c.getOperand(0).getType()).getElementTypeBitWidth(),
        8u);
  }
  outMaxLocal = 0;
  for (auto &inst : body) {
    StringRef n = inst.getName().stripDialect();
    if (n == "window" || n == "member_axis" || n == "slab_axis" ||
        n == "await" || n == "complete" || n == "combine")
      continue;
    if (n == "drain") {
      if (inst.getNumOperands() != 0)
        return false;
      continue;
    }
    if (n == "reduce") {
      if (auto off = inst.getAttrOfType<DenseI64ArrayAttr>("dsa.offset"))
        outMaxLocal = std::max<int64_t>(outMaxLocal, off[1] + 4);
      continue;
    }
    if (n == "add" || n == "sub" || n == "mul" || n == "cast" ||
        n == "constant") {
      if ((n == "mul" || n == "cast") &&
          getElementTypeOrSelf(inst.getResult(0)).isBF16())
        return false;
      if (auto off = inst.getAttrOfType<DenseI64ArrayAttr>("dsa.offset")) {
        int64_t eb =
            llvm::divideCeil(getElementTypeOrSelf(inst.getResult(0).getType())
                                 .getIntOrFloatBitWidth(),
                             8u);
        outMaxLocal = std::max<int64_t>(outMaxLocal, off[1] + eb);
      }
      continue;
    }
    return false;
  }
  return outGrouped > 0;
}

static bool blockHasCompute(Block &body) {
  for (auto &inst : body) {
    StringRef n = inst.getName().stripDialect();
    if (n != "window" && n != "member_axis" && n != "slab_axis" &&
        n != "await" && n != "write_back" && n != "drain" && n != "complete")
      return true;
  }
  return false;
}
} // namespace
LogicalResult rowSchedule(func::FuncOp fn,
                          const compilerinfra::TargetProfile &p, bool install) {
  auto &supply = *p.services.get<LocalSupply>();
  auto &facts = *p.services.get<CallFacts>();
  if (failed(phaseOffsets(fn, supply, install)))
    return failure();
  Builder b(fn.getContext());
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.layout");
  int64_t depth = layout.getAs<IntegerAttr>("depth").getInt();
  auto spans = broadcastSpans(fn, facts, supply, layout);
  for (auto arg : fn.getArguments()) {
    auto entry =
        llvm::find_if(spans, [&](const auto &s) { return s.first == arg; });
    auto count = entry == spans.end() ? IntegerAttr{}
                                      : b.getI64IntegerAttr(entry->second);
    if (install && count)
      fn.setArgAttr(arg.getArgNumber(), "dsa.resident_span", count);
    if (fn.getArgAttr(arg.getArgNumber(), "dsa.resident_span") != count)
      return fn.emitError("invalid resident broadcast span");
  }
  DenseMap<Operation *, IntegerAttr> expected;
  if (fn->getAttrOfType<StringAttr>("block.topology") != "resident" &&
      !layout.contains("independent_columns"))
    fn.walk([&](Block *block) {
      SmallVector<Operation *> ops;
      for (auto &op : *block)
        ops.push_back(&op);
      for (size_t idx = 0; idx < ops.size(); ++idx) {
        Operation &op = *ops[idx];
        int64_t g0 = 0, l0 = 0;
        if (isPureReductionPhase(op, g0, l0)) {
          int64_t leaderUnits = g0 * depth + l0;
          SmallVector<Value, 4> fusedResults{op.getResult(0)};
          SmallVector<Value, 4> fusedCarries{op.getOperand(0)};
          while (idx + 1 < ops.size()) {
            Operation &cand = *ops[idx + 1];
            if (cand.getName().getStringRef() == "block.identity") {
              ++idx;
              continue;
            }
            int64_t gc = 0, lc = 0;
            if (!isPureReductionPhase(cand, gc, lc) || gc > g0)
              break;
            if (llvm::is_contained(fusedCarries, cand.getOperand(0)))
              break;
            bool usesPrior = false;
            cand.walk([&](Operation *uOp) {
              for (Value v : uOp->getOperands())
                if (llvm::is_contained(fusedResults, v))
                  usesPrior = true;
            });
            if (usesPrior)
              break;
            if ((g0 - gc) * depth + lc > leaderUnits)
              break;
            SmallVector<std::pair<Operation *, int64_t>> reuse;
            bool allCopiesMatch = true;
            for (auto &fCopy : cand.getRegion(0).front().without_terminator()) {
              if (fCopy.getName().getStringRef() != "dsa.copy_in")
                continue;
              bool matched = false;
              for (auto &lCopy : op.getRegion(0).front().without_terminator()) {
                if (lCopy.getName().getStringRef() == "dsa.copy_in" &&
                    sameCopyInSpec(lCopy, fCopy)) {
                  reuse.emplace_back(
                      &fCopy, std::distance(op.getRegion(0).front().begin(),
                                            lCopy.getIterator()));
                  matched = true;
                  break;
                }
              }
              if (!matched) {
                allCopiesMatch = false;
                break;
              }
            }
            if (!allCopiesMatch)
              break;
            for (auto [copy, index] : reuse)
              expected[copy] = b.getI64IntegerAttr(index);
            expected[&cand] = b.getI64IntegerAttr(g0 - gc);
            fusedResults.push_back(cand.getResult(0));
            fusedCarries.push_back(cand.getOperand(0));
            ++idx;
          }
        }
      }
    });
  auto status = fn.walk([&](Operation *op) {
    auto code = op->getName().getStringRef();
    bool phase = code == "dsa.phase", read = code == "dsa.copy_in",
         write = code == "dsa.write_back";
    auto field = [&](StringRef name, Attribute value) {
      if (install && value)
        op->setAttr(name, value);
      return op->getAttr(name) == value;
    };
    bool valid = true;
    if (phase) {
      auto &body = op->getRegion(1).front();
      bool compute = blockHasCompute(body);
      bool async = llvm::any_of(body, [](Operation &o) {
        auto flag = o.getAttrOfType<BoolAttr>("async");
        return o.getName().getStringRef() == "dsa.write_back" && flag &&
               flag.getValue();
      });
      bool copies = llvm::all_of(
          op->getRegion(0).front().without_terminator(), [](Operation &o) {
            return llvm::is_contained(
                ArrayRef<StringRef>{"dsa.window", "dsa.member_axis",
                                    "dsa.slab_axis", "dsa.lookup_axis",
                                    "dsa.copy_in"},
                o.getName().getStringRef());
          });
      auto slot = emptyCountSlot(op);
      bool pipeline = async && compute && !layout.contains("ticket_panel") &&
                      !slot && copies;
      valid =
          field("dsa.compute_phase", compute ? b.getUnitAttr() : UnitAttr{}) &&
          field("dsa.pipeline_writes",
                pipeline ? b.getUnitAttr() : UnitAttr{}) &&
          field("dsa.empty_count_slot", slot) &&
          field("dsa.follow_phase", expected.lookup(op));
    }
    if (read || write) {
      bool indexed =
          read && op->getNumOperands() == 4 &&
          op->getOperand(2).getDefiningOp()->getName().getStringRef() ==
              "dsa.lookup_axis";
      valid =
          field("dsa.slab_loop", !indexed && fn->hasAttr("kir.owner_axis")
                                     ? slabLoop(op, read, facts)
                                     : DictionaryAttr{}) &&
          field("dsa.indexed_loop",
                indexed ? indexedLoop(b, depth, supply.indexScratchPerMember,
                                      supply.alignment)
                        : DictionaryAttr{}) &&
          field("dsa.reuse_fetch", expected.lookup(op));
    }
    if (code == "block.segment_fold" && kir::contiguousFeatureRead(op))
      valid = field("dsa.panel_members",
                    b.getI64IntegerAttr(supply.featurePanelMembers));
    bool approximate = layout.contains("approximate_math") &&
                       supply.approxScratch &&
                       supply.approxScratch(op).has_value();
    valid &= field("dsa.approximate_math",
                   approximate ? b.getUnitAttr() : UnitAttr{});
    if (!valid) {
      op->emitError("invalid supplied row schedule");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (status.wasInterrupted())
    return failure();
  if (failed(rowSweeps(fn, facts, install)))
    return failure();
  return bindRowTransfers(fn, facts, install);
}
} // namespace intentdsl::dsa
