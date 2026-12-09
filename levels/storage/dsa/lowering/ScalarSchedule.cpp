#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/MathExtras.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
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
  Location loc = space.getLoc();
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(&space);
  auto schedule = b.create<OwnerScheduleOp>(
      loc, launch[0], launch[1], caps->consumers,
      0, span ? span.getInt() : 0);
  b.createBlock(&schedule.getBody());
  Type i64 = b.getI64Type();
  auto range = b.create<ParticipantRangeOp>(loc, i64, i64, i64, bool(span));
  auto index = [&](Value value) -> Value {
    return b.create<arith::IndexCastOp>(loc, b.getIndexType(), value);
  };
  b.create<scf::ForOp>(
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
          pitch *= extent;
        }
        for (auto &op : owner.without_terminator())
          at.clone(op, map);
        at.create<scf::YieldOp>(loc);
      });
  b.eraseOp(&space);
  return success();
}
} // namespace intentdsl::dsa
