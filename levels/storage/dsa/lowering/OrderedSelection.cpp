#include "OwnerRewrite.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "intentdsl/levels/structured/shared/analysis/SelectionOrder.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/MathExtras.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
namespace {
using namespace mlir;

struct MaterializeSelection : RewritePattern {
  MaterializeSelection(MLIRContext *context, const compilerinfra::TargetProfile &profile)
      : RewritePattern("block.owner_space", 1, context), profile(profile) {}

  LogicalResult matchAndRewrite(Operation *space, PatternRewriter &b) const override {
    auto caps = profile.services.get<LocalSupply>();
    auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
    auto ownersAttr = space->getAttrOfType<IntegerAttr>("block.owners");
    auto choice = space->getAttrOfType<OwnerChoiceAttr>("dsa.owner_choice");
    if (!caps || caps->alignment <= 0 || caps->consumers <= 0 ||
        !axes || axes.asArrayRef() != ArrayRef<int64_t>{0} ||
        !choice || choice.getMode() != OwnerSupplyMode::Direct ||
        !ownersAttr || ownersAttr.getInt() <= 0)
      return failure();
    auto fn = space->getParentOfType<func::FuncOp>();
    Block &owner = space->getRegion(0).front();
    scf::ForOp selection;
    std::optional<shared::SelectionOrder> order;
    for (auto loop : owner.getOps<scf::ForOp>()) {
      if (auto proof = shared::analyzeSelectionOrder(loop); proof && proof->descending &&
          proof->candidate.getType().isF32()) {
        selection = loop;
        order = std::move(proof);
        break;
      }
    }
    if (!order)
      return b.notifyMatchFailure(space, "no proven descending insertion order");
    auto read = order->candidate.getDefiningOp<memref::LoadOp>();
    if (!read || !llvm::equal(read.getIndices(),
                             ValueRange{owner.getArgument(0), selection.getInductionVar()}))
      return b.notifyMatchFailure(selection, "candidate is not a contiguous row load");
    auto arg = dyn_cast<BlockArgument>(read.getMemRef());
    if (!arg || arg.getOwner() != &fn.front())
      return failure();
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.strides");
    int64_t owners = ownersAttr.getInt();
    int64_t length = *getConstantIntValue(selection.getUpperBound());
    if (!shape || shape.asArrayRef() != ArrayRef<int64_t>{owners, length} ||
        !strides || strides.size() != 2 || strides[1] != 1 ||
        strides[0] < length || length < std::max<int64_t>(32, order->k))
      return b.notifyMatchFailure(selection, "candidate row has no dense private placement");
    if (auto error = profile.checkImplementation("exits/bangc::ordered-selection")) {
      llvm::consumeError(std::move(error));
      if (auto scalar = profile.checkImplementation("exits/bangc::ordered-selection-scalar")) {
        llvm::consumeError(std::move(scalar));
        return failure();
      }
    }
    int64_t alignment = caps->alignment / 4;
    if (alignment < 1)
      return failure();
    int64_t rowSize = llvm::alignTo(length, alignment);
    int64_t width = llvm::alignTo(std::min<int64_t>(length, 512), alignment);
    int64_t outputSize = llvm::alignTo(order->k, alignment);
    if (rowSize + 2 * width + 2 * outputSize >
        std::min(caps->capacity, caps->budget) / 4)
      return b.notifyMatchFailure(selection, "row and selection scratch exceed local supply");

    Location loc = space->getLoc();
    LocalMemory layout(fn);
    auto number = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 64);
    };
    auto index = [&](Value v) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
    };
    auto allocate = [&](StringRef name, Type element, int64_t count) -> Value {
      layout.privateBuffer(name, element, count);
      auto type = MemRefType::get({count}, element, AffineMap{}, b.getStringAttr("private"));
      return b.create<LocalAllocOp>(loc, type, count);
    };
    b.setInsertionPoint(space);
    auto schedule = b.create<OwnerScheduleOp>(loc, owners, 1, caps->consumers, 0, 0);
    b.createBlock(&schedule.getBody());
    Type i64 = b.getI64Type(), f32 = b.getF32Type(), i32 = b.getI32Type();
    auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
    Value row = allocate("selection_row", f32, rowSize);
    Value values = allocate("selection_values", f32, outputSize);
    Value indices = allocate("selection_indices", i32, outputSize);
    Value scratch = allocate("selection_scratch", i32, 2 * width);
    auto job = b.create<scf::ForOp>(loc, index(range.getId()), index(range.getLimit()),
                                   index(range.getStride()));
    b.setInsertionPoint(job.getBody()->getTerminator());
    IRMapping map;
    map.map(owner.getArgument(0), job.getInductionVar());
    for (Operation &op : owner.without_terminator()) {
      if (&op != selection.getOperation()) {
        b.clone(op, map);
        continue;
      }
      Value rowId = b.create<arith::IndexCastOp>(loc, i64, job.getInductionVar());
      auto external = MemRefType::get({ShapedType::kDynamic}, f32, AffineMap{},
                                     b.getStringAttr("external"));
      Value source = b.create<LinearAddressOp>(loc, external, arg, ValueRange{rowId},
                                              ValueRange{number(strides[0])});
      b.create<TransferOp>(loc, row, source, number(length), false);
      b.create<FenceOp>(loc, FenceScope::Transfer);
      b.create<OrderedSelectionOp>(loc, values, indices, row, scratch,
                                   number(length), number(order->k), number(width));
      for (unsigned i = 0; i < order->k; ++i) {
        Value slot = number(i);
        map.map(selection.getResult(i),
                b.create<LoadElementOp>(loc, f32, values, slot).getResult());
        map.map(selection.getResult(order->k + i),
                b.create<LoadElementOp>(loc, i32, indices, slot).getResult());
      }
    }
    b.modifyOpInPlace(fn, [&] { (void)layout.bind(fn, true); });
    b.eraseOp(space);
    return success();
  }
  const compilerinfra::TargetProfile &profile;
};
} // namespace
} // namespace intentdsl::dsa

namespace CI_UNIT_NAMESPACE {
void orderedSelection(compilerinfra::Unit &unit) {
  unit.contributions.push_back({
      intentdsl::dsa::ownerRewrite<intentdsl::dsa::MaterializeSelection>("private-ordered-selection"),
      COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
