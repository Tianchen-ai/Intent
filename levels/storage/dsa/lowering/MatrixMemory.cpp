#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/ScaledPanels.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/PanelMap.h"
#include "intentdsl/levels/algorithm/kir/ir/StorageLayout.h"
using namespace mlir;
namespace intentdsl::dsa {
LogicalResult matrixMemory(LocalMemory &b, block::MatrixAccess &p) {
  auto &setup = p.fold.getRegion(0).front().front();

  auto m = p.tile[0], n = p.tile[1], k = p.tile[2];
  auto mt = llvm::divideCeil(uint64_t(p.shape[0]), uint64_t(m));
  auto nt = llvm::divideCeil(uint64_t(p.shape[1]), uint64_t(n));
  b.extent("launch_tiles", mt * nt * p.shape[3]);
  if (setup.hasAttr("library_impl"))
    return success();
  b.extent("row_tiles", std::max<uint64_t>(1, mt));
  b.extent("column_tiles", std::max<uint64_t>(1, nt));
  auto flag = [&](StringRef role, bool present) {
    if (present)
      b.layout.set(role, b.getUnitAttr());
  };
  auto elem = cast<MemRefType>(p.dot.getOperand(0).getType()).getElementType();
  Type f32 = b.getF32Type(), half = b.getF16Type();
  auto i32 = b.getI32Type(), i8 = b.getI8Type();
  auto kind = p.dot.getName().stripDialect();
  if (kind == "q4k_dot") {
    b.privateBuffer("accumulators", f32, m);
    b.privateBuffer("records", i8, m * kir::Q4KRecord::bytes);
    b.privateBuffer("activation", f32, kir::Q8KRecord::elements);
    b.privateBuffer("codes", i32, kir::Q8KRecord::elements);
    b.privateBuffer("group_sums", i32, 32);
    // The reusable scratch arrays in packed_nibble_dot.
    b.privateBuffer("record_scratch", i32, 512 + 3 * 2048 + 256 + 3 * 64);
    return success();
  }
  bool quant = kind == "quant_contract", sparse = kind == "sparse_matrix",
       mx = kind == "scaled_contract", window = kind == "window_contract";
  bool intDot = !quant && !sparse && !mx && elem.isInteger(8);
  bool checked = elem.isBF16() && !kir::permitsBf16Dot(&p.dot);
  Type acc = intDot ? Type(i32) : Type(f32);
  auto core = setup.getAttrOfType<DenseI64ArrayAttr>("dsa.core_tile");
  auto priv = [&](StringRef role, Type t, int64_t elements,
                  int64_t copies = 1) {
    b.privateBuffer(role, t, elements, copies);
  };
  auto shared = [&](StringRef role, Type t, int64_t elements,
                    int64_t copies = 1) {
    b.add(role, "shared", t, elements, copies);
  };
  auto filter = [&](StringRef role, Type t, int64_t elements,
                    int64_t copies = 1) {
    b.add(role, "weights", t, elements, copies);
  };
  flag("diagonal_order", core && nt > 1 && !p.offsets());
  int64_t banks =
      core ? setup.getAttrOfType<IntegerAttr>("dsa.filter_banks").getInt() : 1;
  int64_t inputRows =
      core ? setup.getAttrOfType<IntegerAttr>("dsa.input_stage_rows").getInt()
           : m;
  int64_t columns = core ? core[1] / banks : n;
  priv("accumulators", acc, (core ? core[0] : m) * columns, banks);
  if (setup.getAttrOfType<StringAttr>("dsa.writeback") == "pitched-dma") {
    llvm::DenseMap<Value, int64_t> uses;
    for (auto &op : p.domain.getRegion(0).front())
      if (op.getName().stripDialect() == "add_columns")
        ++uses[op.getOperand(1)];
    for (auto [bias, count] : uses) {
      flag("linear_bias_" + std::to_string(p.slot(bias)),
           p.stride(bias, 0) == 1);
      priv("bias_" + std::to_string(p.slot(bias)),
           cast<MemRefType>(bias.getType()).getElementType(), columns, count);
    }
  }
  if (quant) {
    auto spec = kir::quantFormatSpec(p.dot);
    if (spec && spec->roleLayout == kir::QuantRoleLayout::RecordGemv &&
        spec->q8kActivation && spec->numBitPlanes == 2 &&
        spec->blockElements == 256 && spec->subBlockElements == 16) {
      int64_t recordPitch = llvm::alignTo(spec->recordBytes, 64);
      int64_t groups = p.shape[2] / spec->blockElements;
      int64_t resident =
          setup.getAttrOfType<IntegerAttr>("dsa.resident_groups").getInt();
      bool preencode = resident >= 2 && groups <= 128 && p.shape[0] > m;
      flag("preencode_q8", preencode);
      Type i16 = b.getI16Type();
      priv("records", i8, m * recordPitch);
      if (resident >= 2)
        priv("records_slab", i8, m * resident * spec->recordBytes);
      priv("records_transposed", i8, m * recordPitch);
      priv("activation", f32, spec->blockElements);
      priv("codes", i32, (preencode ? groups : 1) * spec->blockElements);
      if (preencode)
        priv("q8_scales", f32, groups);
      priv("group_sums", i32, 32);
      priv("q8_scratch", i32, spec->blockElements);
      priv("lut", i16, 6 * 256);
      priv("plane_indices", i16, 1024);
      priv("plane_low", i16, 1024);
      priv("plane_high", i16, 1024);
      priv("plane_weights", f32, 1024);
      return success();
    }
    if (!spec || spec->roleLayout != kir::QuantRoleLayout::BlockScaledPair)
      return p.dot.emitError("no DSA panel layout for this quantized format");
    auto g = setup.getAttrOfType<IntegerAttr>("dsa.groups_per_panel").getInt();
    if (!g || (core && (p.offsets() || p.routed())))
      return p.dot.emitError(
          "no cooperative panel supply for this group layout");
    auto pitch = g * spec->recordBytes,
         depth = std::max<int64_t>(64, g * spec->blockElements);
    auto total = p.shape[2] / spec->blockElements;
    auto lhs = p.dot.getOperand(0), sa = p.dot.getOperand(1),
         rhs = p.dot.getOperand(2);
    kir::RightScale rs(p.dot);
    flag("linear_records",
         p.stride(lhs, 2) == 1 && p.stride(lhs, 1) == spec->recordBytes);
    flag("pitched_records",
         p.stride(rhs, 2) == 1 &&
             p.stride(rhs, 0) == spec->recordBytes * p.stride(rhs, 1));
    flag("linear_left_scales", p.stride(sa, 1) == 1);
    flag("linear_right_scales", rs.column == 0 && p.stride(rs.view, 1) == 1);
    flag("pitched_right_scales", rs.column == 1 && p.stride(rs.view, 1) == 1);
    flag("single_record_row", pitch == 1);
    flag("single_scale_row", g == 1);
    flag("padded_decode", depth != g * spec->blockElements);
    b.extent("decoded_lanes", g * spec->blockElements);
    b.extent("record_pitch", pitch);
    b.extent("convolution_depth", depth);
    b.extent("reduction_pitch", total * spec->recordBytes);
    priv("packed_left", i8, llvm::alignTo(inputRows * pitch, 64));
    priv("packed_right", i8, llvm::alignTo(columns * pitch, 64));
    priv("left_scales", i8, llvm::alignTo(inputRows * g, 64));
    priv("right_scales", i8, llvm::alignTo(columns * g, 64));
    filter(core ? "filters" : "decode_filter", half, columns * depth, banks);
    priv("decoded_row", f32, spec->blockElements * columns);
    priv("scale_tmp", f32, columns);
    priv("lut", i32, 256);
    bool vector =
        spec->packBits == 4 && spec->packFactor == 2 && columns == 64;
    if (core || vector) {
      auto rows = core ? inputRows : std::max(inputRows, columns);
      priv("decode_indices", i32, llvm::alignTo(rows * pitch, 64));
      priv("decode_scales", half,
           std::max<int64_t>(8192, llvm::alignTo(rows * g * 2, 64)));
      priv("decode_transpose", half, rows * depth);
      if (!core && depth != g * spec->blockElements)
        priv("decode_dense", half, rows * g * spec->blockElements);
    }
    if (core) {
      shared("shared_left", half, m * depth);
      shared("shared_right", half, n * depth);
      shared("shared_flag", i32, 32);
      priv("left", half, inputRows * depth, 2);
      if (setup.getAttrOfType<IntegerAttr>("dsa.resident_groups").getInt()) {
        auto rectangle = [&](StringRef role, int64_t rows, int64_t width,
                             int64_t dst, int64_t src) {
          auto run = rows == 1 || (dst == width && src == width)
                         ? b.getDenseI64ArrayAttr({rows * width})
                         : b.getDenseI64ArrayAttr({width, dst, src, rows - 1});
          b.layout.set(role, run);
        };
        int64_t recordWidth = total * spec->recordBytes;
        rectangle("stage_left", inputRows, pitch, pitch, recordWidth);
        rectangle("stage_left_scales", inputRows, g, g, total);
        rectangle("stage_right", pitch, columns, columns, n);
        rectangle("stage_right_scales", g, columns, columns, n);
        rectangle("fetch_left", m, recordWidth, recordWidth, p.stride(lhs, 0));
        rectangle("fetch_left_scales", m, total, total, p.stride(sa, 0));
        rectangle("fetch_right", recordWidth, n, n, p.stride(rhs, 1));
        rectangle("fetch_right_scales", total, n, n, p.stride(rs.view, 0));
        shared("resident_left", i8, m * total * spec->recordBytes);
        shared("resident_right", i8, n * total * spec->recordBytes);
        shared("resident_left_scales", i8, m * total);
        shared("resident_right_scales", i8, n * total);
      }
    } else {
      priv("left_half", half, m * depth);
      priv("decode_transposed", half, n * depth);
    }
    return success();
  }
  if (core) {
    if (kind != "contract" || !(elem.isF16() || elem.isBF16() || intDot))
      return p.dot.emitError(
          "no cooperative storage layout for this contraction");
    int slots = setup.getAttrOfType<IntegerAttr>("dsa.panel_lookahead").getInt() ? 2 : 1;
    if (setup.getRegion(0).front().front().getAttrOfType<StringAttr>("dsa.transfer") ==
        "segmented-gather-dma")
      priv("route_segment", i32, m);
    shared("shared_left", elem, m * k, slots);
    shared("shared_right", elem, n * k, slots);
    auto &rhs = *setup.getRegion(0).front().front().getNextNode();
    if (rhs.getAttrOfType<StringAttr>("dsa.transfer") != "filter-major-dma")
      shared("shared_transpose", elem, n * k);
    filter("filters", elem, columns * k, banks);
    priv("left", elem, inputRows * k, 2);
    if (intDot)
      priv("partial", f32, inputRows * columns);
    if (checked) {
      priv("magnitude", elem, 4096);
      priv("guard", elem, 4096);
      priv("transpose_guard", elem, columns * k);
    }
    return success();
  }
  if (checked)
    priv("guard", elem, k * n);
  if (sparse) {
    priv("sparse_left", elem, m * k);
    priv("sparse_right", elem, n * k);
    filter("sparse_filter", elem, n * k);
  } else if (mx) {
    auto st = p.dot.getAttrOfType<TypeAttr>("kir.storage");
    auto fmt = st ? dyn_cast<kir::MX8Type>(st.getValue()) : kir::MX8Type{};
    if (!fmt)
      return p.dot.emitError("no native DSA buffer layout for MX8 format");
    priv("decoded_row", f32, fmt.getLayout().group * n);
    priv("scale_tmp", f32, n);
  } else {
    priv("left", elem, m * k);
    priv("right", elem, n * k);
    // Each RHS panel row is contiguous, including zero padding in its tail.
    // Supply a product row when it spans complete 128-byte vector blocks.
    if (kind == "contract" && elem.isF32() && n % 32 == 0)
      priv("outer_product", f32, n);
    if (elem.isBF16() || elem.isF16() || intDot) {
      priv("transposed", elem, k * n);
      filter("filters", elem, k * n);
    }
    if (intDot)
      priv("partial", f32, m * n);
  }
  if (window) {
    auto &rhs = *setup.getRegion(0).front().front().getNextNode();
    if (rhs.getAttrOfType<StringAttr>("dsa.transfer") ==
        "mapped-filter-major-dma") {
      priv("mapped", f32, k * n);
      priv("steps", f32, k);
      priv("prefix", f32, k);
      priv("scales", f32, k);
      priv("exp_scratch", f32, std::max<int64_t>(k, 64));
      auto &map = p.dot.getRegion(0).front();
      auto stop = kir::rowScale(p.dot);
      DenseSet<Value> vectors{map.getArgument(1), map.getArgument(2)};
      if (!isa<BlockArgument>(stop)) {
        int64_t intermediates = 0;
        DenseSet<Value> available{map.getArgument(1), map.getArgument(2),
                                  map.getArgument(3)};
        for (auto &op : map.without_terminator()) {
          if (op.getResult(0) == stop)
            break;
          if (!llvm::all_of(op.getOperands(),
                            [&](Value v) { return available.contains(v); }))
            continue;
          available.insert(op.getResult(0));
          if (llvm::any_of(op.getOperands(),
                           [&](Value v) { return vectors.contains(v); })) {
            vectors.insert(op.getResult(0));
            ++intermediates;
          }
        }
        if (intermediates)
          priv("scale_intermediate", f32, k, intermediates);
      }
    }
  }
  return success();
}
} // namespace intentdsl::dsa
