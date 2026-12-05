#include "intentdsl/levels/execution/cpu/ir/RowSchedule.h"
#include "intentdsl/levels/execution/cpu/ir/Traversal.h"
#include "intentdsl/levels/execution/cpu/ir/IndexedEffects.h"
#include "intentdsl/levels/execution/cpu/ir/Pack.h"

namespace intentdsl::cpu {
using namespace mlir;

void scheduleRowDispatch(func::FuncOp fn, const RowMachine &machine) {
  auto &task = fn.front().front();
  if (task.getName().getStringRef() != "cpu.task")
    return;
  auto &body = task.getRegion(0).front();
  Builder b(fn.getContext());
  auto walk = task.getAttrOfType<StringAttr>("cpu.walk");
  auto domain = task.getAttrOfType<IntegerAttr>("domain_arg").getInt();
  auto view = cast<MemRefType>(fn.getArgument(domain).getType());
  int64_t projectedRank = 0;
  bool scalarViews = true;
  for (Type t : fn.getArgumentTypes())
    if (auto v = dyn_cast<MemRefType>(t))
      scalarViews &= v.getRank() == 1;
  if (view.getRank() > 2 && !fn->hasAttr("kir.owner_axis") &&
      (machine.panelRowSweeps || fn->hasAttr("kir.iteration")))
    projectedRank = view.getRank();
  bool members = task.hasAttr("cpu.member_tasks"),
       single = task.hasAttr("cpu.single_dispatcher");
  // A flat column chunk can be launched independently only when its writes
  // need neither owner coordinates, cross-column state nor irregular reads.
  bool columns = machine.columnWorksharing && scalarViews && walk == "source" &&
                 !fn->hasAttr("kir.owner_axis") && !single && !members &&
                 !task.hasAttr("cpu.cache_columns") &&
                 !task.hasAttr("cpu.batch_extent") && !packed(body) &&
                 !atomicMembers(body) && !reservations(body);
  bool writes = false, featureFold = false;
  for (Operation &op : body.without_terminator()) {
    auto n = op.getName().stripDialect();
    writes |= n == "write";
    columns &= !isRowReduction(&op) && !op.hasAttr("cpu.store_range") &&
               n != "ordered_sum" && n != "segment_length" &&
               n != "count_keys" && n != "column_sum" && n != "gather_row" &&
               n != "read_owner" && n != "write_owner" && n != "ordinal" &&
               n != "scan_sum" && n != "uniform";
    featureFold |= op.hasAttr("cpu.contiguous_feature");
  }

  NamedAttrList plan;
  StringRef mode = task.hasAttr("cpu.key_extent") ? "key"
                   : walk == "tile"               ? "tile"
                   : columns && writes            ? "flat_cols"
                   : projectedRank                ? "projected"
                   : members                      ? "members"
                                                  : "standard";
  plan.set("mode", b.getStringAttr(mode));
  plan.set("projected_rank", b.getI64IntegerAttr(projectedRank));
  if (mode == "flat_cols")
    plan.set(
        "column_grain",
        b.getI64IntegerAttr(std::max<int64_t>(
            256,
            16 * task.getAttrOfType<IntegerAttr>("cpu.row_lanes").getInt())));
  if (walk != "source")
    if (auto dst = transposeDestination(task))
      plan.set("transpose", b.getI64IntegerAttr(*dst));
  if (machine.columnWorksharing && featureFold && mode == "standard" &&
      !single) {
    auto rows = task.getAttrOfType<IntegerAttr>("cpu.row_count");
    auto configs = task.getAttrOfType<ArrayAttr>("rows");
    auto grain =
        cast<DictionaryAttr>(configs[0]).getAs<IntegerAttr>("grain").getInt();
    plan.set(
        "dynamic_chunk",
        b.getI64IntegerAttr(rows && grain > 0 &&
                                    llvm::divideCeil(rows.getInt(), grain) > 256
                                ? 8
                                : 1));
  }
  task.setAttr("cpu.dispatch", plan.getDictionary(fn.getContext()));
}

FailureOr<RowDispatch> readRowDispatch(Operation &task) {
  auto plan = task.getAttrOfType<DictionaryAttr>("cpu.dispatch");
  auto walk = task.getAttrOfType<StringAttr>("cpu.walk");
  if (!plan || !plan.getAs<StringAttr>("mode") ||
      !plan.getAs<IntegerAttr>("projected_rank"))
    return task.emitError("expected CPU row dispatch schedule");
  RowDispatch d{plan.getAs<StringAttr>("mode").getValue(),
                task.getAttrOfType<IntegerAttr>("domain_arg").getInt(),
                plan.getAs<IntegerAttr>("projected_rank").getInt(),
                0,
                0,
                {}};
  if (auto a = plan.getAs<IntegerAttr>("column_grain"))
    d.columnGrain = a.getInt();
  if (auto a = plan.getAs<IntegerAttr>("dynamic_chunk"))
    d.chunk = a.getInt();
  if (auto a = plan.getAs<IntegerAttr>("transpose");
      a && a.getInt() >= 0 && uint64_t(a.getInt()) < task.getNumOperands())
    d.transpose = unsigned(a.getInt());
  if (walk != "source" && !d.transpose)
    return task.emitError("missing transposed destination");
  return d;
}
} // namespace intentdsl::cpu
