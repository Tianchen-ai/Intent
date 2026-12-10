#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/MathExtras.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
LogicalResult stageIndexedRowLoops(func::FuncOp, scf::ForOp, Value,
                                   int64_t, const compilerinfra::TargetProfile &,
                                   RewriterBase &);
namespace {
struct PrivateHistogram {
  Value keys, counters;
  int64_t bins, tile;
};

std::optional<PrivateHistogram>
privateHistogram(func::FuncOp fn, Block &owner, ArrayRef<int64_t> axes,
                 ArrayRef<int64_t> extents, int64_t owners, const LocalSupply &caps) {
  if (!caps.supportsTicketBatches || caps.consumers <= 0 || caps.alignment <= 0)
    return {};
  using intentdsl::iblock::OrderedOwnerAtomic;
  OrderedOwnerAtomic update;
  auto effects = owner.walk([&](Operation *op) {
    if (auto atomic = dyn_cast<OrderedOwnerAtomic>(op); atomic && !update) {
      update = atomic;
      return WalkResult::advance();
    }
    return op == owner.getTerminator() ||
                   isa<scf::IfOp, scf::YieldOp, memref::LoadOp>(op) ||
                   isPure(op)
               ? WalkResult::advance()
               : WalkResult::interrupt();
  });
  if (effects.wasInterrupted() || !update || !update.getOld().use_empty() ||
      update.getKind() != "add" || update.getOrdering() != "relaxed" ||
      update.getCoordinatesAndData().size() != 2 ||
      !matchPattern(update.getCoordinatesAndData().back(), m_One()))
    return {};
  Value index = update.getCoordinatesAndData().front();
  auto castKey = index.getDefiningOp<arith::IndexCastOp>();
  auto key = castKey ? castKey.getIn().getDefiningOp<memref::LoadOp>() : memref::LoadOp();
  if (!key || !key.getType().isInteger(32) ||
      !llvm::equal(key.getIndices(), owner.getArguments()))
    return {};
  auto source = dyn_cast<BlockArgument>(key.getMemref());
  auto dest = dyn_cast<BlockArgument>(update.getBase());
  if (!source || !dest || source.getOwner() != &fn.front() ||
      dest.getOwner() != &fn.front())
    return {};
  auto srcGroup = fn.getArgAttrOfType<IntegerAttr>(source.getArgNumber(), "block.alias_group");
  auto dstGroup = fn.getArgAttrOfType<IntegerAttr>(dest.getArgNumber(), "block.alias_group");
  if (!srcGroup || !dstGroup || srcGroup.getInt() < 0 || dstGroup.getInt() < 0 ||
      srcGroup == dstGroup)
    return {};
  auto layout = [&](BlockArgument arg, StringRef name) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), name);
  };
  auto counterShape = layout(dest, "block.shape");
  auto counterStrides = layout(dest, "block.strides");
  auto keyShape = layout(source, "block.shape");
  auto keyStrides = layout(source, "block.strides");
  if (!counterShape || counterShape.size() != 1 || !counterStrides ||
      counterStrides.asArrayRef() != ArrayRef<int64_t>{1} || !keyShape ||
      keyShape.asArrayRef() != extents || !keyStrides || keyStrides.size() != axes.size())
    return {};
  int64_t pitch = 1;
  for (unsigned i = axes.size(); i-- > 0;) {
    if (axes[i] != int64_t(i) || keyStrides[i] != pitch)
      return {};
    pitch *= extents[i];
  }
  if (pitch != owners)
    return {};
  int64_t bins = counterShape[0];
  if (bins <= 0 || bins > INT32_MAX)
    return {};

  // The scatter's unsigned guard supplies both bounds, including negative
  // keys. The count-only reservation must apply that same guard locally.
  bool bounded = false;
  for (Operation *parent = update->getParentOp(), *child = update;
       parent != owner.getParentOp(); child = parent, parent = parent->getParentOp()) {
    auto branch = dyn_cast<scf::IfOp>(parent);
    if (!branch || child->getParentRegion() != &branch.getThenRegion())
      return {};
    if (matchPattern(branch.getCondition(), m_One()))
      continue;
    auto cmp = branch.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ult ||
        cmp.getLhs() != index || getConstantIntValue(cmp.getRhs()) != bins)
      return {};
    bounded = true;
  }
  if (!bounded)
    return {};
  bool otherRead = false;
  owner.walk([&](memref::LoadOp read) { otherRead |= read != key; });
  if (otherRead)
    return {};

  int64_t limit = std::min(caps.capacity, caps.budget);
  int64_t scratch = 2 * llvm::alignTo(bins * 4, caps.alignment);
  if (scratch >= limit)
    return {};
  int64_t tile = std::min<int64_t>(
      llvm::divideCeil(owners, caps.consumers),
      llvm::alignDown(limit - scratch, caps.alignment) / 4);
  // The merge may issue one atomic per touched bin. Keep the per-key
  // lowering when batching cannot reduce that worst-case count.
  if (tile <= bins || tile > INT32_MAX)
    return {};
  return PrivateHistogram{source, dest, bins, tile};
}
} // namespace

LogicalResult materializeScalarOwnerSchedule(
    func::FuncOp fn, const compilerinfra::TargetProfile &profile,
    RewriterBase &b) {
  auto &space = fn.front().front();
  if (space.hasAttr("dsa.product_tile") || space.hasAttr("dsa.key_group") ||
      space.hasAttr("dsa.cached_row") || space.hasAttr("dsa.vector_pool"))
    return success();
  auto &owner = space.getRegion(0).front();
  auto special = owner.walk([&](Operation *op) {
    bool placed = op->hasAttr("dsa.stream") || op->hasAttr("dsa.vector_stream") ||
                  op->hasAttr("dsa.member_offsets") ||
                  llvm::any_of(op->getOperandTypes(), llvm::IsaPred<TensorType>) ||
                  llvm::any_of(op->getResultTypes(), llvm::IsaPred<TensorType>);
    return placed ? WalkResult::interrupt() : WalkResult::advance();
  });
  if (special.wasInterrupted())
    return success();
  auto launch = space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch");
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto caps = profile.services.get<LocalSupply>();
  if (!launch || launch.size() != 2 || launch[1] != 1 || !axes || !caps)
    return space.emitError("invalid scalar owner launch");
  SmallVector<int64_t> extents;
  for (auto [axis, view] : llvm::zip_equal(axes.asArrayRef(), space.getOperands())) {
    auto arg = dyn_cast<BlockArgument>(view);
    auto shape = arg && arg.getOwner() == &fn.front()
                     ? fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),
                                                             "block.shape")
                     : DenseI64ArrayAttr();
    if (!shape || axis < 0 || size_t(axis) >= shape.size() || shape[axis] < 1)
      return space.emitError("invalid scalar owner extent");
    extents.push_back(shape[axis]);
  }
  auto span = space.getAttrOfType<IntegerAttr>("dsa.dispatch_span");
  auto histogram = privateHistogram(fn, owner, axes.asArrayRef(), extents,
                                    launch[0], *caps);
  Location loc = space.getLoc();
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(&space);
  auto schedule = b.create<OwnerScheduleOp>(
      loc, launch[0], histogram ? histogram->tile : launch[1], caps->consumers,
      0, span ? span.getInt() : 0);
  b.createBlock(&schedule.getBody());
  Type i64 = b.getI64Type();
  auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, bool(span));
  auto index = [&](Value value) -> Value {
    return b.create<arith::IndexCastOp>(loc, b.getIndexType(), value);
  };
  if (histogram) {
    LocalMemory layout(fn);
    auto local = [&](StringRef name, int64_t n) -> Value {
      layout.privateBuffer(name, b.getI32Type(), n);
      auto type = MemRefType::get({n}, b.getI32Type(), AffineMap{},
                                  b.getStringAttr("private"));
      return b.create<LocalAllocOp>(loc, type, n);
    };
    Value keys = local("histogram_keys", histogram->tile);
    Value counts = local("histogram_counts", histogram->bins);
    Value bases = local("histogram_bases", histogram->bins);
    b.create<scf::ForOp>(
        loc, index(range.getId()), index(range.getLimit()), index(range.getStride()),
        ValueRange{}, [&](OpBuilder &at, Location loc, Value job, ValueRange) {
          auto number = [&](int64_t n) -> Value {
            return at.create<arith::ConstantIntOp>(loc, n, 64);
          };
          Value job64 = at.create<arith::IndexCastOp>(loc, i64, job);
          Value first = at.create<arith::MulIOp>(loc, job64, number(histogram->tile));
          Value remaining = at.create<arith::SubIOp>(loc, number(launch[0]), first);
          Value live = at.create<arith::MinUIOp>(loc, remaining, number(histogram->tile));
          auto type = MemRefType::get({ShapedType::kDynamic}, at.getI32Type(),
                                      AffineMap{}, at.getStringAttr("external"));
          Value pointer = at.create<LinearAddressOp>(
              loc, type, histogram->keys, ValueRange{first}, ValueRange{number(1)});
          at.create<TransferOp>(loc, keys, pointer, live, false);
          at.create<FenceOp>(loc, FenceScope::Transfer);
          Value noReplay = at.create<arith::ConstantIntOp>(loc, 0, 1);
          at.create<ReserveTicketBatchOp>(loc, histogram->counters, keys, counts,
                                          bases, bases, number(1), live, live,
                                          number(histogram->bins), noReplay);
          at.create<scf::YieldOp>(loc);
        });
    b.eraseOp(&space);
    return layout.bind(fn, true);
  }
  Value row;
  auto jobs = b.create<scf::ForOp>(
      loc, index(range.getId()), index(range.getLimit()), index(range.getStride()),
      ValueRange{}, [&](OpBuilder &at, Location loc, Value id, ValueRange) {
        auto number = [&](int64_t n) -> Value {
          return at.create<arith::ConstantIndexOp>(loc, n);
        };
        IRMapping map;
        int64_t pitch = 1;
        for (unsigned i = extents.size(); i-- > 0;) {
          Value scaled = id;
          if (pitch > 1)
            scaled = llvm::isPowerOf2_64(pitch)
                         ? at.create<arith::ShRUIOp>(loc, id, number(llvm::Log2_64(pitch))).getResult()
                         : at.create<arith::DivSIOp>(loc, id, number(pitch)).getResult();
          int64_t extent = extents[i];
          Value coord = number(0);
          if (extent > 1)
            coord = llvm::isPowerOf2_64(extent)
                        ? at.create<arith::AndIOp>(loc, scaled, number(extent - 1)).getResult()
                        : at.create<arith::RemSIOp>(loc, scaled, number(extent)).getResult();
          map.map(owner.getArgument(i), coord);
          if (extents.size() == 1)
            row = coord;
          pitch *= extent;
        }
        for (auto &op : owner.without_terminator())
          at.clone(op, map);
        at.create<scf::YieldOp>(loc);
      });
  b.eraseOp(&space);
  if (row)
    return stageIndexedRowLoops(fn, jobs, row, extents.front(), profile, b);
  return success();
}
} // namespace intentdsl::dsa
