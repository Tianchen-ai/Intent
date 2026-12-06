#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/execution/block/ir/KeyedIteration.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"

using namespace mlir;

namespace intentdsl::dsa {
std::optional<IndexedRowAdd>
indexedRowAdd(func::FuncOp fn, const compilerinfra::TargetProfile &p) {
  auto caps = p.services.get<LocalSupply>();
  if (!caps || !p.features.count("row_atomic_add"))
    return {};
  auto &space = fn.front().front();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!axes || axes.asArrayRef() != ArrayRef<int64_t>{1})
    return {};
  auto &body = space.getRegion(0).front();
  if (body.getNumArguments() != 1)
    return {};
  auto col = body.getArgument(0);
  scf::ForOp fold;
  for (auto &v : body.without_terminator()) {
    if (auto loop = dyn_cast<scf::ForOp>(v); loop && !fold)
      fold = loop;
    else if (!isa<arith::ConstantOp, memref::DimOp>(v))
      return {};
  }
  if (!fold || !fold->hasAttr("kir.reassociate") || fold.getNumResults() ||
      !matchPattern(fold.getLowerBound(), m_Zero()) ||
      !matchPattern(fold.getStep(), m_One()))
    return {};
  memref::StoreOp store;
  for (auto &v : fold.getBody()->without_terminator()) {
    if (auto s = dyn_cast<memref::StoreOp>(v); s && !store)
      store = s;
    else if (!isa<memref::LoadOp, arith::AddFOp, arith::AddIOp,
                  arith::IndexCastOp>(v))
      return {};
  }
  if (!store || store.getIndices().size() != 2 ||
      store.getIndices()[1] != col || store.getMemref() != space.getOperand(0))
    return {};
  auto add = store.getValue().getDefiningOp();
  if (!add || !isa<arith::AddFOp, arith::AddIOp>(add) ||
      (isa<arith::AddFOp>(add) &&
       !compilerinfra::hasFastMath(add, arith::FastMathFlags::reassoc)))
    return {};
  auto old = add->getOperand(0).getDefiningOp<memref::LoadOp>();
  auto src = add->getOperand(1).getDefiningOp<memref::LoadOp>();
  if (!old || !src)
    return {};
  if (src.getMemref() == store.getMemref())
    std::swap(src, old);
  if (old.getMemref() != store.getMemref() ||
      old.getIndices() != store.getIndices() || src.getIndices().size() != 2 ||
      src.getIndices()[0] != fold.getInductionVar() ||
      src.getIndices()[1] != col)
    return {};
  auto indexCast = old.getIndices()[0].getDefiningOp<arith::IndexCastOp>();
  auto key = indexCast ? indexCast.getIn().getDefiningOp<memref::LoadOp>()
                       : memref::LoadOp{};
  if (!key || !key.getType().isInteger(32) || key.getIndices().size() != 1 ||
      key.getIndices()[0] != fold.getInductionVar())
    return {};
  auto dst = store.getMemref();
  auto source = src.getMemref();
  auto keys = key.getMemref();
  if (!llvm::all_of(ArrayRef<Value>{keys, source, dst}, [&](Value v) {
        auto arg = dyn_cast<BlockArgument>(v);
        return arg && arg.getOwner() == &fn.front();
      }))
    return {};
  auto attr = [&](Value v, StringRef name) {
    return fn.getArgAttr(mlir::cast<BlockArgument>(v).getArgNumber(), name);
  };
  auto shape = [&](Value v) {
    return mlir::cast<DenseI64ArrayAttr>(attr(v, "block.shape")).asArrayRef();
  };
  auto strides = [&](Value v) {
    return mlir::cast<DenseI64ArrayAttr>(attr(v, "block.strides")).asArrayRef();
  };
  auto group = attr(dst, "block.alias_group");
  auto knownGroup = [&](Value v) {
    auto value = dyn_cast_or_null<IntegerAttr>(attr(v, "block.alias_group"));
    return value && value.getInt() >= 0;
  };
  if (!knownGroup(dst) || !knownGroup(keys) || !knownGroup(source))
    return {};
  if (group == attr(keys, "block.alias_group") ||
      group == attr(source, "block.alias_group"))
    return {};
  auto width = shape(dst)[1], rows = shape(source)[0];
  if (rows <= 0 || shape(keys)[0] != rows || shape(source)[1] != width ||
      width <= 0 || width > caps->budget / 4 ||
      strides(keys) != ArrayRef<int64_t>{1} ||
      strides(source) != ArrayRef<int64_t>{width, 1} ||
      strides(dst) != ArrayRef<int64_t>{width, 1} ||
      (!old.getType().isF32() && !old.getType().isInteger(32)))
    return {};
  auto ub = fold.getUpperBound().getDefiningOp<memref::DimOp>();
  llvm::APInt boundAP;
  if (!(ub && (ub.getSource() == source || ub.getSource() == keys) &&
        ub.getConstantIndex() == 0) &&
      !(matchPattern(fold.getUpperBound(), m_ConstantInt(&boundAP)) &&
        boundAP.getSExtValue() == rows))
    return {};
  // One NRAM result row receives the old atomic values. Keep independent
  // batches on all IPUs and amortize DMA over adjacent source rows.
  int64_t bytes = std::min(caps->capacity, caps->budget);
  int64_t batch = std::min<int64_t>(
      llvm::divideCeil(rows, caps->consumers),
      (bytes - int64_t(llvm::alignTo(width * 4, caps->alignment)) -
       2 * caps->alignment) /
          (width * 4 + 4));
  if (batch < 1)
    return {};
  return IndexedRowAdd{keys, source, dst, rows, width, batch};
}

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
      space.getAttrOfType<StringAttr>("dsa.transfers") == "direct" &&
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
    OperationState schedule(fn.getLoc(), "dsa.key_filter");
    schedule.addRegion();
    Block &filter = b.create(schedule)->getRegion(0).emplaceBlock();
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
  auto filters = llvm::make_filter_range(fn->getParentOp()->getRegion(0).front(),
      [](Operation &op) { return op.getName().getStringRef() == "dsa.key_filter"; });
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
