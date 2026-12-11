#include "OwnerRewrite.h"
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
#include <numeric>

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
namespace {
using namespace mlir;

struct DenseVector {
  Value base;
  int64_t length, alias;
};

std::optional<DenseVector> vectorSlot(func::FuncOp fn, Value base) {
  auto arg = dyn_cast<BlockArgument>(base);
  if (!arg || arg.getOwner() != &fn.front())
    return {};
  unsigned slot = arg.getArgNumber();
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides");
  auto alias = fn.getArgAttrOfType<IntegerAttr>(slot, "block.alias_group");
  if (!shape || shape.size() != 1 || shape[0] <= 0 || shape[0] >= INT32_MAX ||
      !strides || strides.asArrayRef() != ArrayRef<int64_t>{1} ||
      !alias || alias.getInt() < 0)
    return {};
  return DenseVector{base, shape[0], alias.getInt()};
}

struct Segment {
  DenseVector offsets, coefficients, keys, table, output;
};

std::optional<Segment> matchSegmentedProduct(Operation *space) {
  auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
  auto choice = space->getAttrOfType<OwnerChoiceAttr>("dsa.owner_choice");
  if (!axes || axes.asArrayRef() != ArrayRef<int64_t>{0} ||
      !choice || choice.getMode() != OwnerSupplyMode::Direct ||
      space->getNumOperands() != 1)
    return {};
  auto fn = space->getParentOfType<func::FuncOp>();
  Block &owner = space->getRegion(0).front();
  Value row = owner.getArgument(0);
  auto loops = owner.getOps<scf::ForOp>();
  auto stores = owner.getOps<memref::StoreOp>();
  if (!llvm::hasSingleElement(loops) || !llvm::hasSingleElement(stores))
    return {};
  auto loop = *loops.begin();
  auto store = *stores.begin();
  if (loop.getNumResults() != 1 || loop.getResult(0) != store.getValue() ||
      !loop.getResult(0).getType().isF32() ||
      !matchPattern(loop.getInitArgs()[0], m_PosZeroFloat()) ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()) ||
      !llvm::equal(store.getIndices(), ValueRange{row}) ||
      store.getMemRef() != space->getOperand(0))
    return {};
  auto count = loop.getUpperBound().getDefiningOp<arith::MaxSIOp>();
  auto difference = count && matchPattern(count.getRhs(), m_Zero())
      ? count.getLhs().getDefiningOp<arith::SubIOp>() : arith::SubIOp();
  if (!difference)
    return {};
  auto first = difference.getRhs().getDefiningOp<arith::IndexCastOp>();
  auto last = difference.getLhs().getDefiningOp<arith::IndexCastOp>();
  auto start = first ? first.getIn().getDefiningOp<memref::LoadOp>() : memref::LoadOp();
  auto end = last ? last.getIn().getDefiningOp<memref::LoadOp>() : memref::LoadOp();
  if (!start || !end || start.getMemRef() != end.getMemRef() ||
      !start.getType().isInteger(32) ||
      !llvm::equal(start.getIndices(), ValueRange{row}) || end.getIndices().size() != 1)
    return {};
  auto next = end.getIndices()[0].getDefiningOp<arith::AddIOp>();
  if (!next || next.getLhs() != row || !matchPattern(next.getRhs(), m_One()))
    return {};

  auto sum = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
  auto mul = sum && sum.getLhs() == loop.getRegionIterArgs()[0]
      ? sum.getRhs().getDefiningOp<arith::MulFOp>() : arith::MulFOp();
  if (!mul)
    return {};
  auto coefficient = mul.getLhs().getDefiningOp<memref::LoadOp>();
  auto lookup = mul.getRhs().getDefiningOp<memref::LoadOp>();
  if (!coefficient || coefficient.getIndices().size() != 1 ||
      !lookup || lookup.getIndices().size() != 1)
    return {};
  Value member = coefficient.getIndices()[0];
  auto position = member.getDefiningOp<arith::AddIOp>();
  auto index = lookup.getIndices()[0].getDefiningOp<arith::IndexCastOp>();
  auto key = index ? index.getIn().getDefiningOp<memref::LoadOp>() : memref::LoadOp();
  if (!position || position.getLhs() != loop.getInductionVar() ||
      position.getRhs() != first.getResult() || !key ||
      !key.getType().isInteger(32) || !llvm::equal(key.getIndices(), ValueRange{member}))
    return {};
  for (Operation &op : loop.getBody()->without_terminator())
    if (!llvm::is_contained(
            ArrayRef<Operation *>{position, coefficient, key, index, lookup, mul, sum}, &op))
      return {};
  for (Operation &op : owner.without_terminator())
    if (!isa<arith::ConstantOp>(op) &&
        !llvm::is_contained(ArrayRef<Operation *>{
            start, end, first, last, next, difference, count, loop, store}, &op))
      return {};

  auto output = vectorSlot(fn, store.getMemRef());
  auto offsets = vectorSlot(fn, start.getMemRef());
  auto coefficients = vectorSlot(fn, coefficient.getMemRef());
  auto keys = vectorSlot(fn, key.getMemRef());
  auto table = vectorSlot(fn, lookup.getMemRef());
  if (!output || !offsets || !coefficients || !keys || !table ||
      offsets->length != output->length + 1 || coefficients->length != keys->length)
    return {};
  for (const DenseVector &input : {*offsets, *coefficients, *keys, *table})
    if (input.alias == output->alias)
      return {};
  return Segment{*offsets, *coefficients, *keys, *table, *output};
}

struct MaterializeSegmentedProducts : RewritePattern {
  MaterializeSegmentedProducts(MLIRContext *ctx, const compilerinfra::TargetProfile &profile)
      : RewritePattern("block.owner_space", 1, ctx), profile(profile) {}

  LogicalResult matchAndRewrite(Operation *space, PatternRewriter &b) const override {
    auto segment = matchSegmentedProduct(space);
    auto caps = profile.services.get<LocalSupply>();
    if (!segment || !caps || caps->alignment < 4 || caps->consumers < 1)
      return b.notifyMatchFailure(space, "no disjoint segmented product of dense vectors");
    if (auto native = profile.checkImplementation("exits/bangc::segmented-indexed-product")) {
      llvm::consumeError(std::move(native));
      if (auto scalar = profile.checkImplementation("exits/bangc::segmented-indexed-product-scalar")) {
        llvm::consumeError(std::move(scalar));
        return failure();
      }
    }
    // CNCC bang_device_functions_decls.h requires a 64-entry multiple for
    // NRAM LUT tables. Pad the staging buffer and copy only the live entries.
    int64_t granule = std::lcm<int64_t>(64, caps->alignment / 4);
    int64_t limit = std::min(caps->capacity, caps->budget) / 4;
    int64_t tableSize = llvm::alignTo(segment->table.length, granule);
    int64_t available = limit - tableSize;
    if (available < 6 * granule)
      return b.notifyMatchFailure(space, "resident lookup table exceeds local supply");
    int64_t rows = segment->output.length;
    int64_t batch = std::min<int64_t>(llvm::divideCeil(rows, caps->consumers),
                                     llvm::alignDown(available / 4, granule));
    int64_t span = std::min<int64_t>(llvm::alignTo(segment->keys.length, granule),
        llvm::alignDown((available - llvm::alignTo(batch, granule) -
                         llvm::alignTo(batch + 1, granule)) / 3, granule));
    if (batch < 1 || span < granule)
      return failure();

    auto fn = space->getParentOfType<func::FuncOp>();
    LocalMemory layout(fn);
    Location loc = space->getLoc();
    Type i64 = b.getI64Type(), i32 = b.getI32Type(), f32 = b.getF32Type();
    auto number = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 64);
    };
    auto index = [&](Value v) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
    };
    auto allocate = [&](StringRef name, Type element, int64_t count) -> Value {
      layout.privateBuffer(name, element, count);
      return b.create<LocalAllocOp>(loc, MemRefType::get(
          {count}, element, AffineMap{}, b.getStringAttr("private")), count);
    };
    auto external = [&](Value base, Value first) -> Value {
      auto type = MemRefType::get({ShapedType::kDynamic},
          cast<MemRefType>(base.getType()).getElementType(), AffineMap{},
          b.getStringAttr("external"));
      return b.create<LinearAddressOp>(loc, type, base, ValueRange{first},
                                      ValueRange{number(1)});
    };
    b.setInsertionPoint(space);
    auto schedule = b.create<OwnerScheduleOp>(loc, rows, batch, caps->consumers, 0, 0);
    b.createBlock(&schedule.getBody());
    auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
    Value table = allocate("segment_table", f32, tableSize);
    Value output = allocate("segment_results", f32, batch);
    Value edges = allocate("segment_edges", i32, batch + 1);
    Value scratch = allocate("segment_members", i32, 3 * span);
    Value zero = number(0);
    if (tableSize != segment->table.length) {
      Value fill = b.create<arith::ConstantFloatOp>(loc, APFloat(0.0f), b.getF32Type());
      b.create<LocalFillOp>(loc, table, number(tableSize), fill);
      b.create<FenceOp>(loc, FenceScope::Compute);
    }
    b.create<TransferOp>(loc, table, external(segment->table.base, zero),
                         number(segment->table.length), false);
    b.create<FenceOp>(loc, FenceScope::Transfer);
    auto job = b.create<scf::ForOp>(loc, index(range.getId()), index(range.getLimit()),
                                   index(range.getStride()));
    b.setInsertionPoint(job.getBody()->getTerminator());
    Value id = b.create<arith::IndexCastOp>(loc, i64, job.getInductionVar());
    Value first = b.create<arith::MulIOp>(loc, id, number(batch));
    Value remaining = b.create<arith::SubIOp>(loc, number(rows), first);
    Value live = b.create<arith::MinUIOp>(loc, remaining, number(batch));
    b.create<SegmentedProductOp>(loc, output,
        external(segment->offsets.base, first),
        external(segment->coefficients.base, zero),
        external(segment->keys.base, zero), table, edges, scratch, live,
        number(span), number(tableSize));
    b.create<TransferOp>(loc, external(segment->output.base, first), output, live, false);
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
void segmentedProducts(compilerinfra::Unit &unit) {
  unit.contributions.push_back({
      intentdsl::dsa::ownerRewrite<intentdsl::dsa::MaterializeSegmentedProducts>("resident-segmented-products"),
      COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
