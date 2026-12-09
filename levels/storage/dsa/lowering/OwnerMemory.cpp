#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/PlaneStencil.h"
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
static void stencilMemory(LocalMemory &b, const PlaneStencilPlan &p) {
  auto h = p.H, w = p.W;
  broadcastRows(b, h);
  int64_t inputPitch = llvm::alignTo(128 + (h + 2 * p.padH) * w, 64),
          outputPitch = llvm::alignTo(h * w + 64, 64);
  const int64_t center = 64 + p.padH * w;
  b.extent("plane_center", center);
  b.extent("input_pitch", inputPitch);
  b.extent("output_pitch", outputPitch);
  b.extent("plane_lanes", llvm::alignTo(h * w, 64));
  auto f32 = b.getF32Type();
  auto i32 = b.getI32Type();
  b.privateBuffer("input_planes", f32, 2 * inputPitch);
  b.privateBuffer("output_planes", f32, 2 * outputPitch);
  b.privateBuffer("products", f32, outputPitch);
  b.privateBuffer("mask_scratch", i32, outputPitch);
  SmallVector<std::pair<int64_t, int64_t>> windows;
  SmallVector<int64_t> remainders;
  SmallVector<Attribute> masks, lanes;
  for (auto &tap : p.taps) {
    int64_t length = std::max<int64_t>(0, tap.ohHi - tap.ohLo) * w;
    auto rem = length % 64;
    lanes.push_back(b.getDenseI64ArrayAttr(
        {length - rem, rem, int64_t(llvm::alignTo(length, 64)),
         length ? center + (tap.ohLo + tap.dh) * w + tap.dw : 0,
         length ? tap.ohLo * w : 0}));
    if (tap.ohLo >= tap.ohHi || tap.owLo >= tap.owHi)
      continue;
    auto win = std::make_pair(tap.owLo, tap.owHi);
    if ((win.first || win.second != w) && !llvm::is_contained(windows, win)) {
      windows.push_back(win);
      masks.push_back(b.getDenseI64ArrayAttr({win.first, win.second}));
    }
    if (rem && !llvm::is_contained(remainders, rem)) {
      remainders.push_back(rem);
      masks.push_back(b.getDenseI64ArrayAttr({rem}));
    }
  }
  b.layout.set("mask_ranges", b.getArrayAttr(masks));
  b.layout.set("tap_lanes", b.getArrayAttr(lanes));
  if (!windows.empty()) {
    b.privateBuffer("window_mask", i32, outputPitch, windows.size());
    b.privateBuffer("window_accumulator", f32, outputPitch);
  }
  if (!remainders.empty())
    b.privateBuffer("tail_mask", i32, 64, remainders.size());
  for (auto [v, count] : p.parameters)
    b.privateBuffer("parameter_" + std::to_string(argNumber(v)), element(v),
                    llvm::alignTo(count, 64));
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
  if (s.hasAttr("dsa.plane_shape")) {
    auto p = readStencil(s);
    if (failed(p))
      return failure();
    stencilMemory(b, *p);
    return success();
  }
  if (auto p = readIndexedRows(fn)) {
    b.privateBuffer("keys", i32, p->batch);
    b.privateBuffer("source_rows", element(p->source), p->batch * p->width);
    b.privateBuffer("old_row", element(p->source), p->width);
    return success();
  }
  if (auto p = readGather(fn)) {
    auto stride = p->outBatch > 1 ? p->width : p->pitch;
    b.extent("output_stride", stride);
    if (p->width < p->pitch)
      b.layout.set("pad_gather", b.getUnitAttr());
    b.privateBuffer("offsets", i32, p->offChunk + 1);
    b.privateBuffer("index_cache", i32, std::max<int64_t>(1, p->idxCap));
    b.privateBuffer("index_tile", i32, p->gatherBatch);
    b.privateBuffer("accumulator", f32, p->pitch);
    b.privateBuffer("stage", f32, 2 * p->gatherBatch * p->pitch);
    b.privateBuffer("output", f32, p->outBatch * stride);
    return success();
  }
  if (auto tile=s.getAttrOfType<DenseI64ArrayAttr>("dsa.product_tile")) {
    auto m=tile[5],n=tile[6],k=tile[7];
    auto input = cast<MemRefType>(fn.getArgument(tile[0]).getType()).getElementType();
    auto output = cast<MemRefType>(fn.getArgument(tile[1]).getType()).getElementType();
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
    b.privateBuffer("panel_reduction", f32, std::max<int64_t>(rows, 64));
    if (s.hasAttr("dsa.strip_indices"))
      b.privateBuffer("panel_iota", f32, rows * span);
    b.extent("reduction_offset", panel[2] + 128);
    b.extent("lower_bound_offset", panel[2] + 512);
    b.extent("upper_bound_offset", panel[2] + 1024);
    b.extent("conversion_offset", panel[2] + 1536);
    return success();
  }
  auto packed = s.getAttrOfType<DenseI64ArrayAttr>("dsa.packed_panel");
  auto streamBytes = extent(s, "dsa.stream_bytes"),
       deferredBytes = extent(s, "dsa.deferred_bytes");
  if (packed || (s.hasAttr("dsa.stream_scratch") && streamBytes))
    b.privateBuffer("streams", b.getI8Type(), streamBytes);
  if (packed) {
    if (deferredBytes)
      b.privateBuffer("deferred", f32,
                      packed[1] * extent(s, "dsa.owner_pack") * packed[0]);
    b.privateBuffer("work", f32, packed[3]);
    b.privateBuffer("scalar", f32, 32);
    return success();
  }
  if (deferredBytes)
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
  if (s.getAttrOfType<StringAttr>("dsa.transfers") == "reserved-owner-tickets") {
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
    if (r->scanWidth)
      b.privateBuffer("scan", i32, r->scanWidth, 2);
    if (r->k) {
      b.privateBuffer("selected_values", f32, r->k);
      b.privateBuffer("selected_indices", i32, r->k);
      b.privateBuffer("select_scratch", i32, 3 * r->selectionWidth);
    }
    if (r->windowFold) {
      b.privateBuffer("folded", f32, tile);
      b.privateBuffer("samples", b.getF16Type(),
                      tile + r->windowFold->taps - 1);
      b.privateBuffer("products", f32, tile);
    }
    for (auto [i, v] : llvm::enumerate(r->inputs))
      b.privateBuffer("input_" + std::to_string(i), v.getType(), tile);
    for (auto [i, v] : llvm::enumerate(r->temporaries))
      b.privateBuffer("temporary_" + std::to_string(i), v.getType(), tile);
    if (r->workArrays)
      b.privateBuffer("row_scratch", f32, tile * r->workArrays);
  }
  return success();
}
} // namespace intentdsl::dsa
