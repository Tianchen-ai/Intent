#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "OwnerTiles.h"
#include "ValueBounds.h"
#include "OwnerConversion.h"
#include "compilerinfra/Proofs.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
using namespace mlir;
namespace intentdsl::block {
namespace {
Type retype(Type t, Type elem) {
  if (auto shaped = dyn_cast<RankedTensorType>(t))
    return shaped.clone(elem);
  return elem;
}
} // namespace
OwnerTiles::OwnerTiles(func::FuncOp f, Operation &s, StringRef unit,
                       OwnerAccess access)
    : Tiles(f, "owners", unit), space(s), access(access) {
  logical = s.getAttrOfType<IntegerAttr>("block.owner_tile").getInt();
  auto native = s.getAttrOfType<IntegerAttr>("block.matrix_rows");
  rows = native ? native.getInt() : logical;
  if (auto pair = s.getAttrOfType<IntegerAttr>("block.pair_axis"))
    pairOwner = s.getRegion(0).front().getArgument(pair.getInt());
}
Type OwnerTiles::lifted(Value v) {
  auto typ = v.getType(), e = elem(typ);
  if (e.isIndex())
    e = b.getI64Type();
  if (isa<RankedTensorType>(typ)) {
    int64_t w = std::max<int64_t>(
        1,
        llvm::PowerOf2Ceil(intentdsl::kir::memberExtent(fn, v, "block.shape")));
    return shaped({rows, w}, e);
  }
  return shaped({rows}, e);
}
Value OwnerTiles::castElement(Value v, Type to) {
  if (to.isIndex())
    to = b.getI64Type();
  Type from = elem(v.getType()), dst = retype(v.getType(), to);
  if (from == to)
    return v;
  if (from.isIndex())
    return b.createOrFold<arith::IndexCastOp>(loc, dst, v);
  if (isa<FloatType>(from) && isa<FloatType>(to)) {
    if (from.getIntOrFloatBitWidth() < to.getIntOrFloatBitWidth())
      return b.create<arith::ExtFOp>(loc, dst, v);
    return b.create<arith::TruncFOp>(loc, dst, v);
  }
  if (from.getIntOrFloatBitWidth() > to.getIntOrFloatBitWidth())
    return b.create<arith::TruncIOp>(loc, dst, v);
  if (from.isInteger(1))
    return b.create<arith::ExtUIOp>(loc, dst, v);
  return b.create<arith::ExtSIOp>(loc, dst, v);
}
Value OwnerTiles::widen(Value v) { return castElement(v, b.getI64Type()); }
Value OwnerTiles::broadcast(Value v, Type dest, int axis) {
  return like(v, dest, isa<ShapedType>(v.getType()) ? axis : -1);
}
static std::optional<int64_t> constIntVal(Value v) {
  Operation *op = v.getDefiningOp();
  while (op && op->getName().stripDialect() == "tile_broadcast") {
    v = op->getOperand(0);
    op = v.getDefiningOp();
  }
  auto c = dyn_cast_or_null<arith::ConstantOp>(op);
  if (!c)
    return std::nullopt;
  if (auto ia = dyn_cast<IntegerAttr>(c.getValue());
      ia && (ia.getType().isIndex() ||
             (ia.getType().isIntOrFloat() &&
              ia.getType().getIntOrFloatBitWidth() <= 64)))
    return ia.getInt();
  if (auto da = dyn_cast<DenseIntElementsAttr>(c.getValue());
      da && da.isSplat() && da.getElementType().getIntOrFloatBitWidth() <= 64)
    return da.getSplatValue<APInt>().getSExtValue();
  return std::nullopt;
}
Value OwnerTiles::select(Value mask, Value yes, Value no) {
  Value condBool = broadcast(mask, retype(yes.getType(), b.getI1Type()));
  if (auto inner = yes.getDefiningOp<arith::SelectOp>()) {
    auto kF1 = constIntVal(inner.getFalseValue());
    auto kF2 = constIntVal(no);
    if ((inner.getFalseValue() == no || (kF1 && kF2 && *kF1 == *kF2)) &&
        inner.getCondition().getType() == condBool.getType()) {
      Value both =
          b.create<arith::AndIOp>(loc, inner.getCondition(), condBool);
      return b.create<arith::SelectOp>(loc, both, inner.getTrueValue(), no);
    }
  }
  return b.create<arith::SelectOp>(loc, condBool, yes, no);
}
Value OwnerTiles::constant(arith::ConstantOp c) {
  if (auto i = dyn_cast<IntegerAttr>(c.getValue())) {
    auto t = c.getType().isIndex() ? Type(b.getI64Type()) : c.getType();
    return b.create<arith::ConstantOp>(loc, b.getIntegerAttr(t, i.getInt()));
  }
  return b.create<arith::ConstantOp>(loc, c.getValue());
}
Value OwnerTiles::slice(Operation &old, ArrayRef<Value> outerCoords, Value mask,
                        Value stored) {
  auto view = old.getOperand(stored ? 1 : 0);
  int axis = old.getAttrOfType<IntegerAttr>("axis").getInt();
  int64_t n = shape(view)[axis],
          w = std::max<int64_t>(1, llvm::PowerOf2Ceil(n));
  Value result;
  if (mask == active && access.rectangle &&
      access.rectangle(*this, old, outerCoords, rows, stored, result))
    return result;
  auto lanesK = lanes(w);
  if ((outerCoords.empty() || old.hasAttr("block.broadcast_read")) && !stored) {
    // The block verifier proved equality of every owner's source coordinates.
    SmallVector<Value> ix;
    for (auto coord : outerCoords)
      ix.push_back(isa<RankedTensorType>(coord.getType())
                       ? reduce(coord, "min", 0)
                       : coord);
    ix.insert(ix.begin() + axis, lanesK);
    SmallVector<int64_t> axes(ix.size(), -1);
    axes[axis] = 0;
    auto ownersAttr = program->getAttrOfType<IntegerAttr>("block.owners");
    bool guaranteedActive =
        mask == active && ownersAttr && ownersAttr.getInt() > 0;
    Value keep;
    if (!guaranteedActive || n != w) {
      Value inside =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, lanesK,
                                  like(integer(n), lanesK.getType()));
      if (guaranteedActive) {
        keep = inside;
      } else {
        auto anyActive = reduce(mask, "max", 0);
        keep = b.create<arith::AndIOp>(loc, like(anyActive, inside.getType()),
                                       inside);
      }
    }
    auto v = read(view, address(view, ix, axes), keep);
    return like(v, lifted(old.getResult(0)), 1);
  }
  SmallVector<Value> coords(outerCoords);
  coords.insert(coords.begin() + axis, lanesK);
  SmallVector<int64_t> projections;
  for (auto [i, c] : llvm::enumerate(coords)) {
    if (i != size_t(axis) && !isa<ShapedType>(c.getType()))
      c = broadcast(c, shaped({rows}, b.getI64Type()));
    projections.push_back(i == size_t(axis) ? 1 : 0);
  }
  auto ptr = address(view, coords, projections);
  auto maskType = shaped({rows, w}, b.getI1Type());
  auto valid = broadcast(mask, maskType);
  if (n != w) {
    auto k = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, lanesK,
                                     like(integer(n), lanesK.getType()));
    valid = b.create<arith::AndIOp>(loc, valid, broadcast(k, maskType, 1));
  }
  if (stored) {
    write(view, ptr, stored, valid);
    return {};
  }
  return read(view, ptr, valid);
}
int ownerPanelTraversal(Operation &space) {
  if (auto pair = space.getAttrOfType<IntegerAttr>("block.pair_axis")) {
    auto &bb = space.getRegion(0).front();
    auto pairArg = bb.getArgument(pair.getInt());
    bool relaxed = hasReassociativeNormalization(space);
    bool suffix = false, prefix = false;
    for (auto loop : bb.getOps<scf::ForOp>())
      if (loop->hasAttr("kir.reassociate")) {
        auto range = guardedOwnerRange(loop);
        suffix |=
            loop.getLowerBound() == pairArg || range.lower.value == pairArg;
        prefix |= causalPrefixOwner(loop) == pairArg ||
                  range.upper.value == pairArg ||
                  (relaxed && causalMaskOwner(loop) == pairArg);
        if (auto branch = loop.getUpperBound().getDefiningOp<scf::IfOp>();
            branch && branch.getNumResults() == 1 &&
            !branch.getElseRegion().empty())
          if (auto cmp = branch.getCondition().getDefiningOp<arith::CmpIOp>();
              cmp && cmp.getPredicate() == arith::CmpIPredicate::slt &&
              cmp.getLhs() == pairArg)
            prefix = true;
      }
    return int(suffix) - int(prefix);
  }
  return 0;
}

LogicalResult OwnerTiles::build(const ValueBounds *bounds, bool literal) {
  Value blockId = pid(0);
  int64_t count = space.getAttrOfType<IntegerAttr>("block.owners").getInt();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  SmallVector<Value> coordinates(axes.size());
  int64_t pairTail = 0;
  if (auto pair = space.getAttrOfType<IntegerAttr>("block.pair_axis")) {
    int traversal = bounds && bounds->commonDispatch
                        ? bounds->traversal
                        : ownerPanelTraversal(space);
    int64_t pairExtent =
        std::max<int64_t>(1, shape(space.getOperand(pair.getInt()))[axes[pair.getInt()]]);
    pairTail = pairExtent % logical ? pairExtent : 0;
    if (traversal && pairExtent >= logical && count > pairExtent &&
        count % pairExtent == 0) {
      int64_t rowTiles = llvm::divideCeil(pairExtent, logical), outerGroups = count / pairExtent;
      Value outerIdx =
          b.create<arith::RemUIOp>(loc, blockId, integer(outerGroups));
      Value tileRank =
          b.create<arith::DivUIOp>(loc, blockId, integer(outerGroups));
      Value rowTile = traversal < 0 ? Value(b.create<arith::SubIOp>(
                                          loc, integer(rowTiles - 1), tileRank))
                                    : tileRank;
      blockId = b.create<arith::AddIOp>(
          loc, b.create<arith::MulIOp>(loc, outerIdx, integer(rowTiles)),
          rowTile);
    }
  }
  Value start = b.create<arith::MulIOp>(loc, blockId, integer(logical));
  exactOwners = !pairTail && (rows == logical) && (count > 0) && (count % rows == 0);
  if (rows == 1 && logical == 1 &&
      space.getRegion(0).front().getNumArguments() == 1)
    singleOwnerScalar = blockId;
  auto r = lanes(rows);
  auto lane = rows == logical
                  ? r
                  : Value(b.create<arith::RemUIOp>(
                        loc, r, like(integer(logical), r.getType())));
  auto owner =
      b.create<arith::AddIOp>(loc, broadcast(start, r.getType()), lane);
  active = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, owner,
                                   broadcast(integer(count), r.getType()));
  if (rows != logical)
    active = b.create<arith::AndIOp>(
        loc, active,
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, r,
                                like(integer(logical), r.getType())));
  auto group = space.getAttrOfType<IntegerAttr>("block.pair_axis");
  if (!group)
    group = space.getAttrOfType<IntegerAttr>("block.group_axis");
  SmallVector<int> order;
  if (group)
    order.push_back(group.getInt());
  for (int i = axes.size() - 1; i >= 0; --i)
    if (!group || i != group.getInt())
      order.push_back(i);
  int64_t pitch = 1;
  Value outerGroup;
  for (int i : order) {
    auto size = std::max<int64_t>(1, shape(space.getOperand(i))[axes[i]]);
    if (pairTail && i == group.getInt()) {
      Value tiles = integer(llvm::divideCeil(size, logical));
      outerGroup = b.create<arith::DivUIOp>(loc, blockId, tiles);
      Value tile = b.create<arith::RemUIOp>(loc, blockId, tiles);
      Value first = b.create<arith::MulIOp>(loc, tile, integer(logical));
      Value member = b.create<arith::AddIOp>(loc, like(first, lane.getType()), lane);
      active = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, member,
                                       like(integer(size), member.getType()));
      if (rows != logical)
        active = b.create<arith::AndIOp>(loc, active, b.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::ult, r, like(integer(logical), r.getType())));
      coordinates[i] =
          select(active, member, like(integer(size - 1), member.getType()));
      continue;
    }
    if (!outerGroup && pitch == 1 && rows == logical && count > 0 && size % logical == 0) {
      int64_t rowTiles = size / logical;
      Value tileIdx =
          count == size
              ? blockId
              : Value(b.create<arith::RemUIOp>(loc, blockId, integer(rowTiles)));
      Value tileStart =
          b.create<arith::MulIOp>(loc, tileIdx, integer(logical));
      coordinates[i] =
          b.create<arith::AddIOp>(loc, broadcast(tileStart, r.getType()), lane);
      pitch *= size;
      continue;
    }
    // The first owner is aligned to logical. Dividing its consecutive
    // lanes by a multiple of logical gives one shared outer coordinate.
    Value base = outerGroup ? outerGroup : (pitch % logical == 0 ? start : Value(owner));
    if (count > 0 && count <= INT32_MAX && pitch <= INT32_MAX &&
        size <= INT32_MAX) {
      Value base32 = castElement(base, b.getI32Type());
      auto c32 = [&](int64_t val) {
        return like(b.create<arith::ConstantIntOp>(loc, val, 32),
                    base32.getType());
      };
      Value coord32 =
          pitch == 1
              ? base32
              : Value(b.create<arith::DivUIOp>(loc, base32, c32(pitch)));
      coord32 = b.create<arith::RemUIOp>(loc, coord32, c32(size));
      coordinates[i] =
          b.create<arith::ExtUIOp>(loc, retype(coord32.getType(), b.getI64Type()),
                                   coord32);
    } else {
      auto coord =
          pitch == 1
              ? base
              : Value(b.create<arith::DivUIOp>(loc, base,
                                               like(integer(pitch), base.getType())));
      coordinates[i] =
          b.create<arith::RemUIOp>(loc, coord,
                                   like(integer(size), base.getType()));
    }
    pitch *= size;
  }
  blockFragments = true;
  scf::IfOp version;
  if (bounds && (!literal || !bounds->commonDispatch)) {
    Value safe = readValueBounds(*this, *bounds, coordinates);
    if (literal)
      safe = b.create<arith::XOrIOp>(loc, safe,
                                     b.create<arith::ConstantIntOp>(loc, 1, 1));
    version = b.create<scf::IfOp>(loc, safe, bounds->commonDispatch);
    if (bounds->commonDispatch)
      version->setAttr("block.value_guard", b.getUnitAttr());
  }
  if (failed(convertOwnerRegion(*this, coordinates)))
    return failure();
  if (version) {
    auto &body = program->getRegion(0).front();
    auto *fast = version.thenBlock();
    fast->getOperations().splice(fast->getTerminator()->getIterator(),
                                 body.getOperations(),
                                 std::next(version->getIterator()), body.end());
    b.setInsertionPointToEnd(&body);
  }
  blockFragments = false;
  op("end");
  IRRewriter rw(fn.getContext());
  for (auto strip : memberStrips)
    (void)strip.promoteIfSingleIteration(rw);
  forwardTileReads();
  // Fold redundant zero-selects over zero-padded tile_read ops and eliminate
  // dead pure operations left behind by folded guards or unrolled bodies.
  auto isZeroVal = [](Value v) -> bool {
    if (auto bc = v.getDefiningOp();
        bc && bc->getName().stripDialect() == "tile_broadcast")
      v = bc->getOperand(0);
    if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
      if (auto fa = dyn_cast<FloatAttr>(c.getValue()))
        return fa.getValue().isPosZero();
      if (auto ia = dyn_cast<IntegerAttr>(c.getValue()))
        return ia.getInt() == 0;
      if (auto df = dyn_cast<DenseFPElementsAttr>(c.getValue());
          df && df.isSplat())
        return df.getSplatValue<APFloat>().isPosZero();
      if (auto di = dyn_cast<DenseIntElementsAttr>(c.getValue());
          di && di.isSplat())
        return di.getSplatValue<APInt>().isZero();
    }
    return false;
  };
  auto maskImplies = [](Value loadMask, Value cond) -> bool {
    if (loadMask == cond)
      return true;
    if (auto a = loadMask.getDefiningOp<arith::AndIOp>())
      return a.getLhs() == cond || a.getRhs() == cond;
    return false;
  };
  program->walk([&](arith::SelectOp sel) {
    if (!isZeroVal(sel.getFalseValue()))
      return;
    Operation *rd = sel.getTrueValue().getDefiningOp();
    if (!rd || rd->getName().stripDialect() != "tile_read" ||
        rd->getNumOperands() != 3)
      return;
    if (maskImplies(rd->getOperand(2), sel.getCondition()))
      sel.replaceAllUsesWith(sel.getTrueValue());
  });
  bool dceChanged = true;
  while (dceChanged) {
    dceChanged = false;
    program->walk<WalkOrder::PostOrder>([&](Operation *inst) {
      if (inst == program || inst->getNumRegions() != 0 ||
          inst->hasTrait<OpTrait::IsTerminator>())
        return;
      if (inst->use_empty() && isMemoryEffectFree(inst)) {
        inst->erase();
        dceChanged = true;
      }
    });
  }
  return success();
}
} // namespace intentdsl::block
