#include "intentdsl/levels/storage/dsa/ir/Transfers.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include <map>
namespace intentdsl::dsa {
using namespace mlir;
static ArrayAttr projectedRuns(func::FuncOp fn, Block &fetch, int64_t depth,
                               const CallFacts &facts, Builder &b) {
  struct Slice {
    Operation *copy;
    int64_t start, dst;
  };

  std::map<int64_t, SmallVector<Slice>> groups;
  auto coordEqual = [](Value a, Value c) {
    if (a == c)
      return true;
    auto *x = a.getDefiningOp(), *y = c.getDefiningOp();
    return x && y && x->getName().getStringRef() == "dsa.member_axis" &&
           x->getName() == y->getName() &&
           x->getAttr("axis") == y->getAttr("axis") &&
           llvm::equal(x->getOperands(), y->getOperands());
  };
  for (auto &op : fetch.without_terminator()) {
    if (op.getName().getStringRef() != "dsa.copy_in" ||
        op.hasAttr("dsa.shared"))
      continue;
    auto arg = dyn_cast<BlockArgument>(op.getOperand(0));
    if (!arg || fn->hasAttr("kir.owner_axis") ||
        !projectsConsecutiveRows(&op, 1) ||
        op.getOperand(2).getDefiningOp()->getName().getStringRef() ==
            "dsa.lookup_axis")
      continue;
    unsigned i = arg.getArgNumber();
    auto src = fn.getArgAttrOfType<IntegerAttr>(i, "kir.source");
    auto map = fn.getArgAttrOfType<AffineMapAttr>(i, "kir.indexing");
    auto layout = intentdsl::projectedLayout(fn, i, facts, false);
    if (!src || !map || !layout || layout.empty() ||
        layout.asArrayRef().back() != 1 ||
        op.getNumOperands() != 2 + layout.size() || src.getInt() < 0 ||
        size_t(src.getInt()) >= facts.arguments.size())
      continue;
    auto last = dyn_cast<OpResult>(op.getOperands().back());
    if (!last ||
        last.getDefiningOp()->getName().getStringRef() != "dsa.window" ||
        last.getResultNumber() != 1)
      continue;
    auto *record = facts.arguments[src.getInt()].getAsObject();
    auto *st = record ? record->getArray("strides") : nullptr;
    if (!st || st->size() != map.getValue().getNumResults())
      continue;
    int64_t offset = 0;
    bool valid = true;
    for (auto [axis, expr] : llvm::enumerate(map.getValue().getResults())) {
      SmallVector<int64_t> coeff(map.getValue().getNumDims() + 1, 0);
      int64_t term;
      auto stride = (*st)[axis].getAsInteger();
      if (!stride || !intentdsl::coefficients(expr, coeff) ||
          __builtin_mul_overflow(coeff.back(), *stride, &term) ||
          __builtin_add_overflow(offset, term, &offset)) {
        valid = false;
        break;
      }
    }
    auto addr = op.getAttrOfType<DenseI64ArrayAttr>("dsa.offset");
    if (valid && addr && addr[1] == 0 && offset >= 0)
      groups[src.getInt()].push_back({&op, offset, addr[0]});
  }
  SmallVector<Attribute> runs;
  DenseMap<Operation *, int64_t> ordinals;
  int64_t ordinal = 0;
  for (auto &op : fetch)
    ordinals[&op] = ordinal++;
  for (auto &[source, slices] : groups) {
    llvm::sort(slices,
               [](const auto &a, const auto &c) { return a.start < c.start; });
    for (size_t i = 0; i + 2 < slices.size();) {
      auto head = slices[i];
      auto *first = head.copy;
      auto arg = cast<BlockArgument>(first->getOperand(0));
      auto strides =
          intentdsl::projectedLayout(fn, arg.getArgNumber(), facts, false);
      int64_t elem =
          cast<MemRefType>(arg.getType()).getElementTypeBitWidth() / 8;
      int64_t srcStep = slices[i + 1].start - head.start,
              dstStep = slices[i + 1].dst - head.dst;
      if (!elem || srcStep <= 0 || dstStep <= 0 || dstStep % elem ||
          srcStep > INT32_MAX / elem) {
        ++i;
        continue;
      }
      size_t j = i + 1;
      for (; j < slices.size(); ++j) {
        auto *next = slices[j].copy;
        auto v = cast<BlockArgument>(next->getOperand(0));
        if (slices[j].start - slices[j - 1].start != srcStep ||
            slices[j].dst - slices[j - 1].dst != dstStep ||
            arg.getType() != v.getType() ||
            intentdsl::projectedLayout(fn, v.getArgNumber(), facts, false) !=
                strides ||
            !std::equal(first->operand_begin() + 1, first->operand_end(),
                        next->operand_begin() + 1, next->operand_end(),
                        coordEqual))
          break;
      }
      if (j - i < 3) {
        ++i;
        continue;
      }
      SmallVector<int64_t> row{depth * (dstStep / elem), srcStep};
      for (size_t k = i; k < j; ++k)
        row.push_back(ordinals[slices[k].copy]);
      runs.push_back(b.getDenseI64ArrayAttr(row));
      i = j;
    }
  }
  return b.getArrayAttr(runs);
}
LogicalResult bindRowTransfers(func::FuncOp fn, const CallFacts &facts,
                               bool install) {
  Builder b(fn.getContext());
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.layout");
  auto domain = fn->getAttrOfType<DictionaryAttr>("dsa.row_domain");
  auto width = domain.getAs<IntegerAttr>("width_multiple").getInt();
  auto walk = fn.walk([&](Operation *op) {
    auto n = op->getName().getStringRef();
    if (n == "dsa.phase") {
      auto runs =
          projectedRuns(fn, op->getRegion(0).front(),
                        layout.getAs<IntegerAttr>("depth").getInt(), facts, b);
      if (install)
        op->setAttr("dsa.dma_runs", runs);
      if (op->getAttr("dsa.dma_runs") != runs)
        return WalkResult::interrupt();
    }
    if (n == "dsa.copy_in" || n == "dsa.write_back") {
      bool read = n == "dsa.copy_in";
      StringRef mode = "row";
      if (op->hasAttr("dsa.indexed_loop"))
        mode = "indexed";
      else if (fn->hasAttr("kir.owner_axis"))
        mode = "slab";
      else if (!read &&
               layout.getAs<BoolAttr>("group_temporaries").getValue() &&
               projectsTransposed2D(op))
        mode = "transpose";
      else if (projectsConsecutiveRows(op, read ? 1 : 2))
        mode = "group";
      if (install)
        op->setAttr("dsa.transfer", b.getStringAttr(mode));
      if (op->getAttr("dsa.transfer") != b.getStringAttr(mode))
        return WalkResult::interrupt();
      auto width =
          llvm::divideCeil(cast<MemRefType>(op->getOperand(0).getType())
                               .getElementTypeBitWidth(),
                           8u);
      auto pitch = b.getI64IntegerAttr(INT32_MAX / width);
      if (install)
        op->setAttr("dsa.max_dma_pitch", pitch);
      if (op->getAttr("dsa.max_dma_pitch") != pitch)
        return WalkResult::interrupt();
      if (op->hasAttr("dsa.indexed_loop")) {
        auto span = b.getI64IntegerAttr(UINT32_MAX / width);
        if (install)
          op->setAttr("dsa.max_index_span", span);
        if (op->getAttr("dsa.max_index_span") != span)
          return WalkResult::interrupt();
      }
    }
    auto slab = op->getAttrOfType<DictionaryAttr>("dsa.slab_loop");
    StringAttr mode;
    if (slab && domain.contains("full_columns") && width > 0) {
      auto get = [&](StringRef k) {
        return slab.getAs<IntegerAttr>(k).getInt();
      };
      auto slot = get("extent_slot"), outer = get("outer_pitch"),
           inner = get("inner_stride");
      if (slot >= 0 && outer >= 0) {
        Value view = op->getOperand(0);
        auto length = boundViewField(fn.getArgument(slot), get("extent_axis"),
                                     facts, false);
        auto stride = inner < 0 ? std::optional<int64_t>(0)
                                : boundViewField(view, inner, facts, true);
        auto pitch = boundViewField(view, outer, facts, true);
        int64_t bytes = llvm::divideCeil(
            cast<MemRefType>(view.getType()).getElementTypeBitWidth(), 8u);
        if (length && *length > 0 && width % *length == 0 && stride && pitch &&
            *pitch >= 0 && *pitch <= INT32_MAX / bytes &&
            *length <= INT32_MAX / bytes) {
          if (*stride == 1 && *pitch >= *length)
            mode = b.getStringAttr("pitched");
          else if (*stride == 0 && n == "dsa.copy_in")
            mode = b.getStringAttr("broadcast");
        }
      }
    }
    if (install && mode)
      op->setAttr("dsa.full_transfer", mode);
    return op->getAttr("dsa.full_transfer") == mode ? WalkResult::advance()
                                                    : WalkResult::interrupt();
  });
  if (walk.wasInterrupted())
    return fn.emitError("invalid row DMA layout");
  return success();
}
} // namespace intentdsl::dsa
