#include "intentdsl/levels/storage/dsa/ir/ScaledPanels.h"
#include "intentdsl/levels/algorithm/kir/ir/PanelMap.h"
namespace intentdsl::dsa {
using namespace mlir;
// Number of reduction groups to bring on chip per outer transfer. Retain the
// streaming plan when the view cannot be coalesced or the larger rectangle
// would exceed the capacity of its physical owner. Count alignment per slot.
static int64_t residentQuantGroups(intentdsl::block::MatrixAccess &a,
                                   llvm::StringRef placement,
                                   const MatrixStorage &ms,
                                   int64_t privateBudget) {
  using namespace intentdsl::kir;
  auto *fmt = quantFormatSpec(a.dot);
  if (!fmt || a.shape[2] <= 0)
    return 0;
  int64_t m = a.tile[0], n = a.tile[1], k = a.tile[2];
  int64_t groups = a.shape[2] / fmt->blockElements;
  if (fmt->roleLayout == QuantRoleLayout::RecordGemv) {
    if (placement != "private" || !fmt->q8kActivation ||
        fmt->numBitPlanes != 2 || fmt->blockElements != 256 ||
        fmt->subBlockElements != 16 || m > 128 ||
        a.stride(a.dot.getOperand(0), 2) != 1 ||
        a.stride(a.dot.getOperand(0), 1) != fmt->recordBytes)
      return 0;
    int64_t recordPitch = llvm::alignTo(fmt->recordBytes, 64);
    int64_t codeGroups = (groups <= 128 && a.shape[0] > m) ? groups : 1;
    int64_t occupied = m * 4 + 2 * m * recordPitch + fmt->blockElements * 4 +
                       codeGroups * fmt->blockElements * 4 +
                       (codeGroups > 1 ? codeGroups * 4 : 0) + 32 * 4 +
                       fmt->blockElements * 4 + 6 * 256 * 2 + 3 * 1024 * 2 +
                       1024 * 4 + 16 * 128;
    int64_t available = privateBudget - occupied;
    int64_t slab =
        available > 128
            ? std::min(groups, (available - 127) / (m * fmt->recordBytes))
            : 0;
    return slab >= 2 ? slab : 0;
  }
  auto fits = [&](int64_t steps, int64_t widthBytes, int64_t occupied,
                  int slots) {
    auto remaining = ms.sramBytes - occupied - slots * 127;
    return remaining > 0 && steps <= remaining / widthBytes;
  };
  if (a.shape[0] % m || a.shape[1] % n)
    return 0;
  if (fmt->roleLayout == QuantRoleLayout::BlockScaledPair &&
      placement == "shared-tile") {
    int64_t step = sharedDecodeGroups(fmt, groups, k);
    auto lhs = a.dot.getOperand(0), sa = a.dot.getOperand(1),
         rhs = a.dot.getOperand(2);
    RightScale scale(a.dot);
    int64_t occupied =
        (m + n) * std::max<int64_t>(64, step * fmt->blockElements) * 2 + 128;
    if (step && groups > step && a.stride(lhs, 2) == 1 &&
        a.stride(lhs, 1) == fmt->recordBytes && a.stride(sa, 1) == 1 &&
        a.stride(rhs, 2) == 1 && a.stride(rhs, 1) > 0 &&
        a.stride(rhs, 0) / fmt->recordBytes == a.stride(rhs, 1) &&
        a.stride(rhs, 0) % fmt->recordBytes == 0 && scale.column == 1 &&
        a.stride(scale.view, 1) == 1 &&
        fits(groups, (m + n) * (fmt->recordBytes + 1), occupied, 4))
      return groups;
  }
  return 0;
}

LogicalResult scheduleMatrixPanels(block::MatrixAccess &p, Operation &setup,
                                   const MatrixStorage &ms,
                                   int64_t privateBudget, bool install) {
  if (setup.hasAttr("library_impl"))
    return success();
  Builder b(setup.getContext());
  auto placement = setup.getAttrOfType<StringAttr>("placement");
  if (!placement)
    return setup.emitError("expected native panel placement");
  auto field = [&](Operation &op, StringRef name, Attribute a) {
    if (install)
      op.setAttr(name, a);
    return op.getAttr(name) == a;
  };
  auto type = cast<MemRefType>(p.dot.getOperand(0).getType()).getElementType();
  if (placement == "shared-tile") {
    const auto grid = ms.coreGrid;
    if (grid.rows <= 0 || grid.columns <= 0 || grid.filterColumns <= 0 ||
        grid.leftStages <= 0 ||
        grid.rows * grid.columns != ms.coresPerCluster ||
        p.tile[0] % grid.rows || p.tile[1] % grid.columns)
      return setup.emitError(
          "matrix tile does not partition over the core grid");
    auto m = p.tile[0] / grid.rows, n = p.tile[1] / grid.columns;
    if (m % grid.leftStages || n % grid.filterColumns)
      return setup.emitError(
          "core panel cannot be divided into filter banks and input stages");
    if (!field(setup, "dsa.core_tile", b.getDenseI64ArrayAttr({m, n})) ||
        !field(setup, "dsa.input_stage_rows",
               b.getI64IntegerAttr(m / grid.leftStages)) ||
        !field(setup, "dsa.filter_banks",
               b.getI64IntegerAttr(n / grid.filterColumns)))
      return setup.emitError("invalid cooperative panel partition");
  } else if (setup.hasAttr("dsa.core_tile") ||
             setup.hasAttr("dsa.filter_banks") ||
             setup.hasAttr("dsa.input_stage_rows"))
    return setup.emitError(
        "private panel cannot carry a cooperative partition");
  auto *spec = kir::quantFormatSpec(p.dot);
  if (spec) {
    int64_t groups = p.shape[2] / spec->blockElements;
    if (!field(
            setup, "dsa.groups_per_panel",
            b.getI64IntegerAttr(sharedDecodeGroups(spec, groups, p.tile[2]))) ||
        !field(setup, "dsa.resident_groups",
               b.getI64IntegerAttr(residentQuantGroups(
                   p, placement.getValue(), ms, privateBudget))))
      return setup.emitError("inconsistent reduction group residency");
  }
  auto dst = p.domain.getOperand(0);
  auto *convert = p.fold.getNextNode();
  auto *publish = convert ? convert->getNextNode() : nullptr;
  bool routedNarrow =
      p.routed() && p.stride(dst, p.rank(dst) - 1) == 1 && convert &&
      convert->getName().stripDialect() == "convert_matrix" &&
      convert->getOperand(0) == p.fold.getResult(0) && publish &&
      mlir::cast<mlir::ShapedType>(p.fold.getResult(0).getType())
          .getElementType()
          .isF32() &&
      publish->getName().stripDialect() == "publish_matrix" &&
      (mlir::cast<mlir::MemRefType>(dst.getType()).getElementType().isBF16() ||
       mlir::cast<mlir::MemRefType>(dst.getType()).getElementType().isF16());
  for (auto &op : setup.getRegion(0).front().without_terminator()) {
    auto v = op.getOperand(0);
    auto role = op.getAttrOfType<StringAttr>("access").getValue();
    bool linear = false;
    StringRef mode = "record";
    if (role == "window-left")
      mode = p.stride(v, 3) == 1 && p.tile[0] <= p.tile[1]
                 ? "transpose-window-dma"
                 : "window-pack";
    else if (role == "window-right")
      mode = p.stride(v, 3) == 1 && intentdsl::kir::rowScale(p.dot)
                 ? "mapped-filter-major-dma"
                 : "mapped-row-pack";
    else if (role == "row-coefficient" || role == "row-prefix")
      mode = "shared-k-value";
    else if (role == "left-panel" || role == "right-panel") {
      bool lhs = role == "left-panel";
      auto k = p.axis(lhs ? "lhs_k" : "rhs_k"),
           batch = p.axis(lhs ? "lhs_batch" : "rhs_batch"),
           f = p.freeAxis(v, k, batch);
      auto inner = lhs ? k : f;
      if (lhs && p.routed() && p.stride(v, k) == 1)
        mode = routedNarrow && placement == "shared-tile" &&
                       p.stride(p.routes(), 0) == 1
                   ? "segmented-gather-dma"
                   : "routed-row-dma";
      else if (!lhs && p.stride(v, k) == 1 &&
               (type.isF16() || type.isBF16() || type.isInteger(8)))
        mode = "filter-major-dma";
      else
        mode = p.stride(v, inner) == 1 ? "pitched-dma" : "indexed-pack";
      if (mode == "filter-major-dma")
        linear = p.stride(v, f) == p.tile[2];
      if (mode == "pitched-dma")
        linear = p.stride(v, lhs ? f : k) == p.tile[lhs ? 2 : 1];
    } else if (role == "quant-left")
      mode = p.stride(v, 1) == 1 ? "pitched-dma" : "indexed-pack";
    else if (role.starts_with("left-") || role.starts_with("right-"))
      mode = "group-scale";
    if (linear && !field(op, "dsa.linear_panel", b.getUnitAttr()))
      return op.emitError("missing contiguous panel transfer");
    if (!linear && op.hasAttr("dsa.linear_panel"))
      return op.emitError("invalid contiguous panel transfer");
    if (!field(op, "dsa.transfer", b.getStringAttr(mode)))
      return op.emitError("invalid matrix panel projection");
  }
  if (setup.hasAttr("dsa.core_tile") &&
      p.dot.getName().stripDialect() == "contract") {
    auto &reads = setup.getRegion(0).front();
    auto lhs = reads.front().getAttrOfType<StringAttr>("dsa.transfer");
    auto rhs =
        reads.front().getNextNode()->getAttrOfType<StringAttr>("dsa.transfer");
    bool full = p.shape[2] > 0 && p.shape[2] % p.tile[2] == 0 &&
                lhs == "pitched-dma" &&
                (rhs == "filter-major-dma" || rhs == "pitched-dma");
    if (!field(setup, "dsa.panel_lookahead", b.getI64IntegerAttr(full ? 1 : 0)))
      return setup.emitError("invalid panel lookahead");
  }
  bool contiguous = p.stride(dst, p.rank(dst) - 1) == 1 && !p.routed();
  if (p.rank(dst) == 1 &&
      llvm::any_of(p.domain.getRegion(0).front(), [](Operation &op) {
        return op.getName().stripDialect() == "add_columns";
      }))
    contiguous = false;
  // The transfer conversion fuses a single final narrowing only. A later
  // bias consumes the rounded value and must retain its scalar SSA type.
  for (auto &step : p.domain.getRegion(0).front())
    if (step.getName().stripDialect() == "convert_matrix") {
      auto type = mlir::cast<mlir::ShapedType>(step.getOperand(0).getType())
                      .getElementType();
      auto result = mlir::cast<mlir::ShapedType>(step.getResult(0).getType())
                        .getElementType();
      contiguous &=
          step.getNextNode() &&
          step.getNextNode()->getName().stripDialect() == "publish_matrix" &&
          type.isF32() && (result.isF16() || result.isBF16());
    }
  auto writeback = contiguous     ? "pitched-dma"
                   : routedNarrow ? "routed-row-dma"
                                  : "indexed-store";
  if (!field(setup, "dsa.writeback", b.getStringAttr(writeback)))
    return setup.emitError("output projection disagrees with native transfer");
  return success();
}
} // namespace intentdsl::dsa
