#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/KeyedIteration.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"

using namespace mlir;

namespace intentdsl::dsa {
LogicalResult bindKeyedIterations(func::FuncOp fn,
                                  const compilerinfra::TargetProfile &p,
                                  int64_t &launchTile, bool install) {
  Operation &space = fn.front().front();
  Block &body = space.getRegion(0).front();
  auto caps = p.services.get<LocalSupply>();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto attr = [&](Value v, StringRef name) -> Attribute {
    auto arg = dyn_cast<BlockArgument>(v);
    return arg && arg.getOwner() == &fn.front() ? fn.getArgAttr(arg.getArgNumber(), name) : Attribute{};
  };
  DenseI64ArrayAttr layout;
  scf::ForOp selected;
  if (caps && body.getNumArguments() == 2 && axes.size() == 2 &&
      space.getAttrOfType<OwnerSupplyModeAttr>("dsa.owner_supply").getValue() == OwnerSupplyMode::Direct &&
      space.getAttrOfType<IntegerAttr>("dsa.member_bytes").getInt() == 0) {
    for (auto loop : body.getOps<scf::ForOp>()) {
      auto fold = block::keyedIteration(loop);
      if (!fold || fold->bucket != body.getArgument(0) ||
          !fold->keys.getType().isInteger(32) ||
          !matchPattern(loop.getLowerBound(), m_Zero()) ||
          !matchPattern(loop.getStep(), m_One()))
        continue;
      APInt ub;
      if (!matchPattern(loop.getUpperBound(), m_ConstantInt(&ub)))
        continue;
      int64_t count = ub.getSExtValue();
      auto keys = fold->keys.getMemRef();
      auto keyShape = dyn_cast_or_null<DenseI64ArrayAttr>(attr(keys, "block.shape"));
      auto strides = dyn_cast_or_null<DenseI64ArrayAttr>(attr(keys, "block.strides"));
      auto alias = dyn_cast_or_null<IntegerAttr>(attr(keys, "block.alias_group"));
      auto cols = dyn_cast_or_null<DenseI64ArrayAttr>(attr(space.getOperand(1), "block.shape"));
      if (!cols || !keyShape || !strides || !alias || alias.getInt() < 0 ||
          strides.asArrayRef() != ArrayRef<int64_t>{1} || count <= 0 ||
          count > INT32_MAX || count > keyShape[0] || cols[axes[1]] <= 1 ||
          2 * int64_t(llvm::alignTo(count * 4, caps->alignment)) > std::min(caps->budget, caps->capacity))
        continue;
      // The shared key snapshot must survive every owner in the row.
      if (body.walk([&](Operation *op) {
            if (auto write = dyn_cast<memref::StoreOp>(op)) {
              auto group = dyn_cast_or_null<IntegerAttr>(attr(write.getMemref(), "block.alias_group"));
              if (group && group.getInt() >= 0 && group != alias)
                return WalkResult::advance();
            } else if (op->getNumRegions() || isa<memref::LoadOp>(op) ||
                       isMemoryEffectFree(op) || op->getName().stripDialect() == "end")
              return WalkResult::advance();
            return WalkResult::interrupt();
          }).wasInterrupted())
        continue;
      selected = loop;
      launchTile = cols[axes[1]];
      layout = Builder(fn.getContext()).getDenseI64ArrayAttr(
          {cast<BlockArgument>(keys).getArgNumber(), count, launchTile});
      break;
    }
  }
  if (install && layout) {
    selected->setAttr("dsa.key_iteration", UnitAttr::get(fn.getContext()));
    space.setAttr("dsa.key_group", layout);
    OpBuilder b(fn);
    b.setInsertionPointAfter(fn);
    Block &filter = createKeyFilter(b, fn.getLoc());
    auto l = fn.getLoc();
    auto slot = MemRefType::get({ShapedType::kDynamic}, b.getI32Type());
    auto keys = filter.addArgument(slot, l), indices = filter.addArgument(slot, l);
    auto bucket = filter.addArgument(b.getI64Type(), l);
    auto size = filter.addArgument(b.getI64Type(), l);
    auto zero = filter.addArgument(b.getI64Type(), l);
    auto unit = filter.addArgument(b.getI64Type(), l);
    b.setInsertionPointToStart(&filter);
    auto index = [&](Value v) { return b.create<arith::IndexCastOp>(l, b.getIndexType(), v); };
    auto compact = b.create<scf::ForOp>(l, index(zero), index(size), index(unit),
        ValueRange{zero}, [&](OpBuilder &at, Location loc, Value iv, ValueRange carry) {
          auto key = at.create<memref::LoadOp>(loc, keys, iv);
          auto wide = at.create<arith::ExtSIOp>(loc, at.getI64Type(), key);
          auto hit = at.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, wide, bucket);
          at.create<scf::IfOp>(loc, hit, [&](OpBuilder &then, Location site) {
            auto src = then.create<arith::IndexCastOp>(site, then.getI32Type(), iv);
            auto pos = then.create<arith::IndexCastOp>(site, then.getIndexType(), carry[0]);
            then.create<memref::StoreOp>(site, src, indices, ValueRange{pos});
            then.create<scf::YieldOp>(site);
          });
          auto inc = at.create<arith::ExtUIOp>(loc, at.getI64Type(), hit);
          at.create<scf::YieldOp>(loc, at.create<arith::AddIOp>(loc, carry[0], inc).getResult());
        });
    OperationState end(l, "dsa.yield");
    end.addOperands(compact.getResults());
    b.create(end);
  }
  auto filters = keyFilters(fn->getParentOp()->getRegion(0).front());
  if (llvm::range_size(filters) != (layout ? 1 : 0))
    return space.emitError("expected one stable compaction schedule per key group");
  if (space.getAttr("dsa.key_group") != layout ||
      body.walk([&](Operation *op) {
        return op->hasAttr("dsa.key_iteration") == (op == selected.getOperation())
                   ? WalkResult::advance() : WalkResult::interrupt();
      }).wasInterrupted())
    return space.emitError("invalid local key iteration group");
  return success();
}
} // namespace intentdsl::dsa
