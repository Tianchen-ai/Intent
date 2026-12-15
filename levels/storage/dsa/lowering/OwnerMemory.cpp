#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
using namespace mlir;
namespace intentdsl::dsa {
static int64_t argNumber(Value v) {
  return cast<BlockArgument>(v).getArgNumber();
}
static Type element(Value v) {
  return cast<MemRefType>(v.getType()).getElementType();
}
static int64_t extent(Operation &op, StringRef name) {
  auto value = op.getAttrOfType<IntegerAttr>(name);
  return value ? value.getInt() : 0;
}

// Copy a seeded row into successive non-overlapping runs, doubling the
// initialized prefix after each DMA. The last run may be shorter.
static void broadcastRows(LocalMemory &b, int64_t rows) {
  SmallVector<Attribute> runs;
  for (int64_t start = 1; start < rows;) {
    int64_t count = std::min(start, rows - start);
    runs.push_back(b.getDenseI64ArrayAttr({start, count}));
    start += count;
  }
  b.layout.set("broadcast_runs", b.getArrayAttr(runs));
}
LogicalResult ownerMemory(LocalMemory &b, func::FuncOp fn,
                          const compilerinfra::TargetProfile &profile) {
  auto &s = fn.front().front();
  auto f32 = b.getF32Type();
  auto i32 = b.getI32Type();
  if (auto group = s.getAttrOfType<DenseI64ArrayAttr>("dsa.key_group")) {
    b.privateBuffer("keys", i32, group[1]);
    b.privateBuffer("matching_indices", i32, group[1]);
  }
  if (auto tile=s.getAttrOfType<DenseI64ArrayAttr>("dsa.product_tile")) {
    auto m=tile[5],n=tile[6],k=tile[7];
    auto input = cast<MemRefType>(fn.getArgument(tile[0]).getType()).getElementType();
    auto output = cast<MemRefType>(fn.getArgument(tile[1]).getType()).getElementType();
    if (s.hasAttr("dsa.shared_activation"))
      b.add("shared_activation", "shared", input, m * tile[4]);
    b.privateBuffer("activation",input,m*k);
    b.privateBuffer("filter_source",input,n*k);
    if (auto bytes = extent(s, "dsa.filter_bytes"))
      b.privateBuffer("filter_fragments", b.getI8Type(), bytes);
    b.add("filter","weights",input,n*k);
    b.privateBuffer("accumulator",b.getF32Type(),m*n);
    b.privateBuffer("output",output,m*n);
    s.walk([&](memref::LoadOp read) {
      if (auto w=read->getAttrOfType<DenseI64ArrayAttr>("dsa.filter_cache"))
        b.privateBuffer("filter_input_"+std::to_string(w[0]),read.getType(),w[3]*w[4]);
    });
    return success();
  }
  auto memberBytes = extent(s, "dsa.member_bytes");
  if (memberBytes)
    b.privateBuffer("members", b.getI8Type(), memberBytes);
  if (auto scratchElems = extent(s, "dsa.member_scratch"))
    b.privateBuffer("member_scratch", f32, scratchElems);
  if (auto accumLanes = extent(s, "dsa.async_accum_lanes")) {
    b.privateBuffer("accum_stage", f32, 16 * accumLanes);
    b.privateBuffer("accum_partial", f32, accumLanes);
  }
  auto panel = s.getAttrOfType<DenseI64ArrayAttr>("dsa.panel_scratch");
  if (panel) {
    auto t = s.getAttrOfType<TypeAttr>("dsa.panel_element").getValue();
    if (auto bytes = extent(s, "dsa.wram_bytes"))
      b.add("filter", "weights", t, bytes / (t.getIntOrFloatBitWidth() / 8));
    auto rows = extent(s, "dsa.panel_rows"), span = extent(s, "dsa.panel_span");
    broadcastRows(b, rows);
    b.extent("guard_elements", 4096);
    b.privateBuffer("panel_work", f32, rows * span);
    b.privateBuffer("panel_padding", f32, rows * span);
    // A core visits several query packets from the same value plane. Keep
    // one magnitude per key strip, plus the source plane offset, across
    // packets.
    llvm::DenseSet<unsigned> planned;
    auto costs = s.getAttrOfType<DictionaryAttr>("dsa.value_bounds_cost");
    s.walk([&](Operation *op) {
      if (!op->hasAttr("dsa.weight_partner") ||
          (costs && costs.getAs<StringAttr>("selected") != "plane"))
        return;
      auto view = cast<BlockArgument>(op->getOperand(0));
      auto slot = view.getArgNumber();
      if (!planned.insert(slot).second ||
          !block::readOnlyInRegion(view, s.getRegion(0)))
        return;
      auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
      int64_t blocks = llvm::divideCeil(dims[dims.size() - 2], span);
      // Bound the private cache working set; larger planes stream panels.
      if (blocks > 1024)
        return;
      b.privateBuffer("value_bounds_" + std::to_string(slot), b.getI32Type(),
                      blocks);
      b.privateBuffer("value_plane_" + std::to_string(slot), b.getI64Type(), 1);
    });
    b.privateBuffer("panel_reduction", f32, std::max<int64_t>(rows, 64));
    if (s.hasAttr("dsa.strip_indices"))
      b.privateBuffer("panel_iota", f32, rows * span);
    b.extent("reduction_offset", panel[2] + 128);
    b.extent("lower_bound_offset", panel[2] + 512);
    b.extent("upper_bound_offset", panel[2] + 1024);
    b.extent("conversion_offset", panel[2] + 1536);
    return success();
  }
  auto streamBytes = extent(s, "dsa.stream_bytes");
  if (s.hasAttr("dsa.stream_scratch") && streamBytes)
    b.privateBuffer("streams", b.getI8Type(), streamBytes);
  if (auto deferredBytes = extent(s, "dsa.deferred_bytes"))
    b.privateBuffer("deferred", f32, deferredBytes / 4);
  if (s.hasAttr("dsa.reduce_scratch"))
    b.privateBuffer("pool_scratch", f32, 32, 2);
  if (auto bytes = extent(s, "dsa.owner_bytes")) {
    auto t = element(fn.getArgument(0));
    b.privateBuffer("slab", t, bytes / (t.getIntOrFloatBitWidth() / 8));
  }
  if (auto cache = s.getAttrOfType<DenseI64ArrayAttr>("dsa.cached_row")) {
    if (cache[2] && !s.hasAttr("dsa.owner_batch"))
      b.privateBuffer("cached_raw", element(fn.getArgument(cache[0])),
                      cache[1]);
    b.privateBuffer("cached_f32", f32, cache[1]);
  }
  if (auto philoxLen = extent(s, "dsa.cached_philox"))
    b.privateBuffer("cached_philox", f32, philoxLen);
  if (auto pool = s.getAttrOfType<DenseI64ArrayAttr>("dsa.vector_pool")) {
    b.privateBuffer("vector_pool", b.getI8Type(), pool[0]);
    b.extent("vector_scratch_offset", pool[1]);
    b.extent("vector_scalar_offset", pool[2]);
  }
  if (auto plan = readOwnerBatch(s))
    for (auto view : plan->views)
      b.privateBuffer("owner_batch_" + std::to_string(argNumber(view.value)),
                      element(view.value),
                      view.width * (view.invariant ? 1 : plan->batch) *
                          (view.invariant && plan->shared ? 1 : plan->depth));
  if (s.getAttrOfType<OwnerSupplyModeAttr>("dsa.owner_supply").getValue() == OwnerSupplyMode::Tickets) {
    auto plan = ownerTicketBatch(fn, profile);
    if (!plan)
      return s.emitError("missing ticket workspace");
    b.privateBuffer("ticket_keys", i32, plan->rows * plan->width);
    b.privateBuffer("ticket_values", i32, plan->rows * plan->width);
    b.privateBuffer("ticket_counts", i32, plan->bins);
    b.privateBuffer("ticket_bases", i32, plan->bins);
  }
  if (auto r = readPrivateRows(fn)) {
    auto tile = r->lanes;
    for (auto v : r->views) {
      auto slot = argNumber(v);
      auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
      b.privateBuffer("row_" + std::to_string(slot), element(v),
                      shape.asArrayRef().back());
    }
    if (r->windowFold) {
      b.privateBuffer("folded", f32, tile);
      b.privateBuffer("samples", element(r->windowFold->samples),
                      tile + r->windowFold->taps - 1);
      b.privateBuffer("products", f32, tile);
    }
    for (auto [i, v] : llvm::enumerate(r->inputs))
      b.privateBuffer("input_" + std::to_string(i), v.getType(), tile);
    for (auto [i, v] : llvm::enumerate(r->temporaries))
      b.privateBuffer("temporary_" + std::to_string(i),
                      v.getType().isInteger(1) ? i32 : v.getType(), tile);
    if (r->workArrays)
      b.privateBuffer("row_scratch", f32, tile * r->workArrays);
  }
  return success();
}
} // namespace intentdsl::dsa
