#include "OwnerRewrite.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/MathExtras.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
namespace {
using namespace mlir;

struct Slot {
  Value base;
  DenseI64ArrayAttr shape;
  int64_t alias;
};

std::optional<Slot> packedSlot(func::FuncOp fn, Value base, Type element,
                               int rank) {
  auto arg = dyn_cast<BlockArgument>(base);
  auto type = dyn_cast<MemRefType>(base.getType());
  if (!arg || arg.getOwner() != &fn.front() || !type ||
      type.getElementType() != element || type.getRank() != rank)
    return {};
  unsigned i = arg.getArgNumber();
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(i, "block.shape");
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(i, "block.strides");
  auto alias = fn.getArgAttrOfType<IntegerAttr>(i, "block.alias_group");
  if (!shape || shape.size() != size_t(rank) || !strides ||
      strides.size() != shape.size() || !alias || alias.getInt() < 0)
    return {};
  int64_t stride = 1;
  for (int axis = rank - 1; axis >= 0; --axis)
    if (shape[axis] <= 0 || strides[axis] != stride ||
        llvm::MulOverflow(stride, shape[axis], stride))
      return {};
  return Slot{base, shape, alias.getInt()};
}

struct IndexedRows {
  Slot keys, data, destination;
  int64_t batch;
};

std::optional<IndexedRows>
planUpdates(Operation *space, const compilerinfra::TargetProfile &profile) {
  auto caps = profile.services.get<LocalSupply>();
  auto selected = space->getAttrOfType<DictionaryAttr>("dsa.owner_choice");
  auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!caps || caps->consumers <= 0 || caps->alignment <= 0 ||
      !profile.features.count("row_atomic_add") || !selected ||
      selected.getAs<StringAttr>("mode") != "direct" ||
      !axes || axes.asArrayRef() != ArrayRef<int64_t>{1} ||
      space->getNumOperands() != 1)
    return {};
  if (auto error = profile.checkImplementation("exits/bangc::native-row-atomic-add")) {
    llvm::consumeError(std::move(error));
    return {};
  }
  auto fn = space->getParentOfType<func::FuncOp>();
  Block &owner = space->getRegion(0).front();
  Value lane = owner.getArgument(0);
  auto loops = owner.getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops))
    return {};
  auto loop = *loops.begin();
  if (!loop->hasAttr("block.scatter_fold") || loop.getNumResults() ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()) ||
      llvm::any_of(owner.without_terminator(), [&](Operation &op) {
        return &op != loop.getOperation() && !isa<arith::ConstantOp>(op);
      }))
    return {};
  auto conditional = loop.getBody()->getOps<scf::IfOp>();
  if (!llvm::hasSingleElement(conditional))
    return {};
  auto guard = *conditional.begin();
  auto test = guard.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!test || test.getPredicate() != arith::CmpIPredicate::ult ||
      guard.getNumResults() || !guard.getElseRegion().empty())
    return {};
  Value key = test.getLhs(), update = loop.getInductionVar();
  auto cast = key.getDefiningOp<arith::IndexCastOp>();
  auto keyRead = cast ? cast.getIn().getDefiningOp<memref::LoadOp>()
                      : memref::LoadOp();
  if (!keyRead || !llvm::equal(keyRead.getIndices(), ValueRange{update}))
    return {};
  auto writes = guard.thenBlock()->getOps<memref::StoreOp>();
  if (!llvm::hasSingleElement(writes))
    return {};
  auto write = *writes.begin();
  auto add = write.getValue().getDefiningOp<arith::AddFOp>();
  if (!add || !kir::hasFastMath(add, arith::FastMathFlags::reassoc) ||
      !llvm::equal(write.getIndices(), ValueRange{key, lane}) ||
      write.getMemRef() != space->getOperand(0))
    return {};
  auto ld0 = add.getLhs().getDefiningOp<memref::LoadOp>();
  auto ld1 = add.getRhs().getDefiningOp<memref::LoadOp>();
  if (!ld0 || !ld1)
    return {};
  if (ld1.getMemRef() == write.getMemRef())
    std::swap(ld0, ld1);
  if (ld0.getMemRef() != write.getMemRef() ||
      !llvm::equal(ld0.getIndices(), write.getIndices()) ||
      !llvm::equal(ld1.getIndices(), ValueRange{update, lane}) ||
      llvm::any_of(loop.getBody()->without_terminator(), [&](Operation &op) {
        return !llvm::is_contained(
            ArrayRef<Operation *>{keyRead, cast, test, guard, ld1}, &op);
      }) ||
      llvm::any_of(guard.thenBlock()->without_terminator(), [&](Operation &op) {
        return !llvm::is_contained(ArrayRef<Operation *>{ld0, add, write}, &op);
      }))
    return {};
  Builder b(space->getContext());
  auto keys = packedSlot(fn, keyRead.getMemRef(), b.getI32Type(), 1);
  auto data = packedSlot(fn, ld1.getMemRef(), b.getF32Type(), 2);
  auto dest = packedSlot(fn, write.getMemRef(), b.getF32Type(), 2);
  if (!keys || !data || !dest || dest->alias == data->alias ||
      dest->alias == keys->alias || getConstantIntValue(test.getRhs()) != dest->shape[0] ||
      getConstantIntValue(loop.getUpperBound()) != keys->shape[0] ||
      data->shape[0] != keys->shape[0] || data->shape[1] != dest->shape[1] ||
      dest->shape[0] > INT32_MAX)
    return {};
  int64_t columns = dest->shape[1];
  int64_t limit = std::min(caps->capacity, caps->budget);
  if (columns < 2 || columns >= limit / 4)
    return {};
  int64_t batch = std::min<int64_t>(llvm::divideCeil(keys->shape[0], caps->consumers),
                           (limit - 2 * caps->alignment) / (4 * (columns + 1)));
  if (batch < 1)
    return {};
  return IndexedRows{*keys, *data, *dest, batch};
}

struct MaterializeIndexedUpdates : RewritePattern {
  MaterializeIndexedUpdates(MLIRContext *context,
                            const compilerinfra::TargetProfile &profile)
      : RewritePattern("block.owner_space", 1, context), profile(profile) {}

  LogicalResult matchAndRewrite(Operation *space, PatternRewriter &b) const override {
    auto plan = planUpdates(space, profile);
    if (!plan)
      return b.notifyMatchFailure(space, "no independent contiguous atomic lanes");
    auto fn = space->getParentOfType<func::FuncOp>();
    LocalMemory layout(fn);
    Location loc = space->getLoc();
    int64_t updates = plan->keys.shape[0], columns = plan->data.shape[1];
    int64_t batch = plan->batch;
    Type i64 = b.getI64Type(), i32 = b.getI32Type(), f32 = b.getF32Type();
    auto number = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 64);
    };
    auto toIndex = [&](Value v) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
    };
    auto toWide = [&](Value v) -> Value {
      return b.create<arith::IndexCastOp>(loc, i64, v);
    };
    auto allocate = [&](StringRef name, Type element, int64_t count) -> Value {
      layout.privateBuffer(name, element, count);
      auto type = MemRefType::get({count}, element, AffineMap{},
                                  b.getStringAttr("private"));
      return b.create<LocalAllocOp>(loc, type, count);
    };
    auto pointer = [&](Value base, Value offset, Value stride, StringRef memory) -> Value {
      auto element = cast<MemRefType>(base.getType()).getElementType();
      auto address = MemRefType::get({ShapedType::kDynamic}, element, AffineMap{},
                                    b.getStringAttr(memory));
      return b.create<LinearAddressOp>(loc, address, base,
                                        ValueRange{offset}, ValueRange{stride});
    };
    b.setInsertionPoint(space);
    auto schedule = b.create<OwnerScheduleOp>(
        loc, updates, batch, profile.services.get<LocalSupply>()->consumers, 0, 0);
    b.createBlock(&schedule.getBody());
    auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
    Value keys = allocate("update_keys", i32, batch);
    Value data = allocate("update_values", f32, batch * columns);
    Value zero = number(0), one = number(1), width = number(columns);
    auto job = b.create<scf::ForOp>(loc, toIndex(range.getId()), toIndex(range.getLimit()),
                                   toIndex(range.getStride()));
    b.setInsertionPoint(job.getBody()->getTerminator());
    Value start = b.create<arith::MulIOp>(loc, toWide(job.getInductionVar()), number(batch));
    Value remaining = b.create<arith::SubIOp>(loc, number(updates), start);
    Value count = b.create<arith::MinUIOp>(loc, remaining, number(batch));
    Value sourceKeys = pointer(plan->keys.base, start, one, "external");
    Value sourceData = pointer(plan->data.base, start, width, "external");
    Value elements = b.create<arith::MulIOp>(loc, count, width);
    b.create<TransferOp>(loc, keys, sourceKeys, count, false);
    b.create<TransferOp>(loc, data, sourceData, elements, false);
    b.create<FenceOp>(loc, FenceScope::Transfer);
    auto publish = b.create<scf::ForOp>(loc, toIndex(zero), toIndex(count), toIndex(one));
    b.setInsertionPoint(publish.getBody()->getTerminator());
    Value member = toWide(publish.getInductionVar());
    Value key = b.create<arith::ExtSIOp>(
        loc, i64, b.create<LoadElementOp>(loc, i32, keys, member).getResult());
    Value valid = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, key,
                                        number(plan->destination.shape[0]));
    auto active = b.create<scf::IfOp>(loc, valid, false);
    b.setInsertionPoint(active.thenBlock()->getTerminator());
    Value target = pointer(plan->destination.base, key, width, "external");
    Value values = pointer(data, member, width, "private");
    b.create<AtomicAddSliceOp>(loc, target, values, width);
    b.setInsertionPointAfter(publish);
    b.create<FenceOp>(loc, FenceScope::Transfer);
    b.modifyOpInPlace(fn, [&] { (void)layout.bind(fn, true); });
    b.eraseOp(space);
    return success();
  }
  const compilerinfra::TargetProfile &profile;
};
} // namespace
} // namespace intentdsl::dsa

namespace CI_UNIT_NAMESPACE {
void indexedUpdates(compilerinfra::Unit &unit) {
  unit.contributions.push_back({
      intentdsl::dsa::ownerRewrite<intentdsl::dsa::MaterializeIndexedUpdates>("indexed-atomic-rows"),
      COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
