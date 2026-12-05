#include "intentdsl/levels/algorithm/kir/ir/Segment.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "mlir/IR/TypeUtilities.h"
using namespace mlir;
namespace intentdsl::dsa {
int64_t tailScratchPerColumn(Operation &op, const LocalSupply &supply) {
  auto name = op.getName().stripDialect();
  if (name == "atomic_add_at")
    return 2 * sizeof(int32_t);
  if (name == "scatter_fragment")
    return sizeof(int32_t);
  if (name == "key_counts" || name == "sum_columns")
    return llvm::divideCeil(
        cast<MemRefType>(op.getOperand(0).getType()).getElementTypeBitWidth(),
        8u);
  if (name == "segment_fold" && kir::contiguousFeatureRead(&op))
    return supply.featurePanelMembers * sizeof(float);
  return 0;
}
LogicalResult rowMemory(LocalMemory &b, func::FuncOp fn,
                        const compilerinfra::TargetProfile &p) {
  auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.layout");
  if (layout.contains("library_impl"))
    return success();
  for (auto arg : fn.getArguments()) {
    if (auto span = fn.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(),
                                                     "dsa.resident_span")) {
      auto elem = cast<MemRefType>(arg.getType()).getElementType();
      b.privateBuffer("broadcast_" + std::to_string(arg.getArgNumber()), elem,
                      span.getInt());
    }
  }
  if (auto s = layout.getAs<DenseI64ArrayAttr>("segment_gather")) {
    b.privateBuffer("segment_table", b.getF32Type(), llvm::alignTo(s[0], 64));
    b.privateBuffer("segment_offsets", b.getI32Type(), s[1] + 1);
    b.privateBuffer("segment_scratch", b.getI32Type(), s[2] * 3);
  }
  if (auto t = layout.getAs<DenseI64ArrayAttr>("ticket_panel")) {
    b.privateBuffer("ticket_counts", b.getI32Type(), t[0], 2);
    b.privateBuffer("ticket_values", b.getI32Type(), t[1]);
  }
  if (auto h = layout.getAs<DenseI64ArrayAttr>("histogram_panel")) {
    Type elem;
    fn.walk([&](Operation *op) {
      if (op->getName().getStringRef() == "block.key_counts")
        elem = getElementTypeOrSelf(op->getOperand(0));
    });
    if (!elem)
      return fn.emitError("histogram panel has no key source");
    b.privateBuffer("histogram_raw", elem, h[0]);
    if (elem.isBF16())
      b.privateBuffer("histogram_widened", b.getF32Type(), h[0]);
    b.privateBuffer("histogram_keys", b.getI16Type(),
                    h[0] * (elem.isInteger(64) ? 4 : 1));
    b.add("histogram_filters", "weights", b.getI16Type(), 64 * 32);
    b.privateBuffer("histogram_bins", b.getI16Type(), h[1] * 32);
  }
  auto local = p.services.get<LocalSupply>();
  if (fn.walk([](Operation *op) {
          return op->getName().getStringRef() == "block.uniform"
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        }).wasInterrupted())
    b.extent("random_scratch",
             llvm::alignTo(local->randomScratchBytes, local->alignment));
  return success();
}
} // namespace intentdsl::dsa
