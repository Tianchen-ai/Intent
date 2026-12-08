#include "OwnerTiles.h"
#include "intentdsl/levels/execution/block/ir/MappedProduct.h"

namespace intentdsl::block {
namespace {
Type retype(Type type, Type element) {
  if (auto shaped = dyn_cast<RankedTensorType>(type))
    return shaped.clone(element);
  return element;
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
} // namespace

Value OwnerTiles::mappedProductElementwise(Operation &old, ValueRange args, Type dst) {
  auto code = old.getName().stripDialect();
  if (code == "index_cast" || code == "extf" || code == "truncf")
    return castElement(args[0], elem(dst));
  if (!isa<ShapedType>(dst) && args.size() == 2) {
    auto c0 = args[0].getDefiningOp<arith::ConstantOp>();
    auto c1 = args[1].getDefiningOp<arith::ConstantOp>();
    auto i0 = c0 ? dyn_cast<IntegerAttr>(c0.getValue()) : IntegerAttr();
    auto i1 = c1 ? dyn_cast<IntegerAttr>(c1.getValue()) : IntegerAttr();
    if (i0 && i1 && i0.getType().isInteger(64) && i1.getType().isInteger(64)) {
      int64_t a = i0.getInt(), rhsVal = i1.getInt();
      auto floorDiv64 = [](int64_t x, int64_t d) -> int64_t {
        int64_t q = x / d, r = x % d;
        return (r != 0 && ((r < 0) != (d < 0))) ? q - 1 : q;
      };
      if (dst.isInteger(64)) {
        if (code == "addi")
          return integer(a + rhsVal);
        if (code == "subi")
          return integer(a - rhsVal);
        if (code == "muli")
          return integer(a * rhsVal);
        if (code == "divui" && a >= 0 && rhsVal > 0)
          return integer(a / rhsVal);
        if (code == "remui" && a >= 0 && rhsVal > 0)
          return integer(a % rhsVal);
        if (code == "floordivsi" && rhsVal > 0)
          return integer(floorDiv64(a, rhsVal));
        if (code == "remsi" && rhsVal > 0)
          return integer(a % rhsVal);
      } else if (dst.isInteger(1) && isa<arith::CmpIOp>(old)) {
        auto pred = cast<arith::CmpIOp>(old).getPredicate();
        bool res = false;
        switch (pred) {
        case arith::CmpIPredicate::eq: res = (a == rhsVal); break;
        case arith::CmpIPredicate::ne: res = (a != rhsVal); break;
        case arith::CmpIPredicate::slt: res = (a < rhsVal); break;
        case arith::CmpIPredicate::sle: res = (a <= rhsVal); break;
        case arith::CmpIPredicate::sgt: res = (a > rhsVal); break;
        case arith::CmpIPredicate::sge: res = (a >= rhsVal); break;
        default: res = false; break;
        }
        if (pred == arith::CmpIPredicate::eq || pred == arith::CmpIPredicate::ne ||
            pred == arith::CmpIPredicate::slt || pred == arith::CmpIPredicate::sle ||
            pred == arith::CmpIPredicate::sgt || pred == arith::CmpIPredicate::sge)
          return b.create<arith::ConstantOp>(loc, b.getBoolAttr(res));
      }
    }
  }
  if (args.size() == 2 && elem(dst).isIntOrIndex()) {
    auto c0Val = constIntVal(args[0]);
    auto c1Val = constIntVal(args[1]);
    if (code == "addi") {
      if (c1Val && *c1Val == 0)
        return broadcast(args[0], dst);
      if (c0Val && *c0Val == 0)
        return broadcast(args[1], dst);
    } else if (code == "subi" && c1Val && *c1Val == 0) {
      return broadcast(args[0], dst);
    } else if (elem(dst).isInteger(1) && isa<arith::CmpIOp>(old)) {
      auto pred = cast<arith::CmpIOp>(old).getPredicate();
      if ((pred == arith::CmpIPredicate::eq ||
           pred == arith::CmpIPredicate::ne) &&
          c1Val) {
        if (auto sel = args[0].getDefiningOp<arith::SelectOp>()) {
          auto kT = constIntVal(sel.getTrueValue());
          auto kF = constIntVal(sel.getFalseValue());
          if (kT && kF && *kT != *kF) {
            bool isEq = pred == arith::CmpIPredicate::eq;
            if ((*c1Val == *kT && isEq) || (*c1Val == *kF && !isEq))
              return broadcast(sel.getCondition(), dst);
            if ((*c1Val == *kF && isEq) || (*c1Val == *kT && !isEq)) {
              Value cB = broadcast(sel.getCondition(), dst);
              Value one = like(b.create<arith::ConstantOp>(loc, b.getBoolAttr(true)),
                               dst);
              return b.create<arith::XOrIOp>(loc, cB, one);
            }
          }
        }
      }
    }
  }
  OperationState st(loc, old.getName());
  st.addAttributes(old.getAttrs());
  st.addTypes(dst);
  for (auto arg : args)
    st.addOperands(broadcast(arg, retype(dst, elem(arg.getType()))));
  return b.create(st)->getResult(0);
}
LogicalResult OwnerTiles::buildMappedProduct(Value blockId,
                                             DenseI64ArrayAttr tile,
                                             const MappedProduct &product) {
  auto sourceLoop = product.loop;
  auto destination = product.store;
  int64_t bm = tile[0], bn = tile[1], bk = tile[2];
  auto cols = integer(product.n / bn);
  Value row = stepped(b.create<arith::MulIOp>(loc, b.create<arith::DivUIOp>(loc, blockId, cols), integer(bm)), bm);
  Value col = stepped(b.create<arith::MulIOp>(loc, b.create<arith::RemUIOp>(loc, blockId, cols), integer(bn)), bn);
  Type tileType = shaped({bm, bn}, b.getF32Type());
  auto accum = b.create<scf::ForOp>(loc, integer(0), integer(product.k), integer(bk),
                                    ValueRange{broadcast(scalar(0), tileType)});
  accum->setAttr(symbol("runtime_range"), b.getUnitAttr());
  b.setInsertionPointToStart(accum.getBody());
  Value depth = stepped(accum.getInductionVar(), bk);
  auto panel = [&](Value root, unsigned side) {
    int64_t h = side ? bk : bm, w = side ? bn : bk;
    auto &body = space.getRegion(0).front();
    DenseMap<Value, Value> values;
    auto flatten = [&](Value v, int axis) {
      return reshapeTile(broadcast(v, shaped({h, w}, elem(v.getType())), axis), {h*w});
    };
    values[body.getArgument(side)] = flatten(side ? col : row, side);
    values[sourceLoop.getInductionVar()] = flatten(depth, 1-side);
    // Each side owns a different pair of coordinates. Flatten for
    // indexed reads, restoring the two matrix axes at the dot.
    std::function<Value(Value)> emit = [&](Value v) -> Value {
      if (auto it = values.find(v); it != values.end()) return it->second;
      if (isa<BlockArgument>(v)) return v;
      Operation *op = v.getDefiningOp();
      Value result;
      if (auto c = dyn_cast<arith::ConstantOp>(op)) result = constant(c);
      else if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        SmallVector<Value> coords;
        SmallVector<int64_t> axes;
        for (Value i : ld.getIndices()) {
          Value at = emit(i);
          coords.push_back(at);
          axes.push_back(isa<ShapedType>(at.getType()) ? 0 : -1);
        }
        result = read(ld.getMemRef(), address(ld.getMemRef(), coords, axes));
      } else {
        SmallVector<Value> args;
        bool varies = false;
        for (Value x : op->getOperands()) {
          Value a = emit(x);
          args.push_back(a);
          varies |= isa<ShapedType>(a.getType());
        }
        Type t = v.getType().isIndex() ? b.getI64Type() : v.getType();
        result = mappedProductElementwise(*op, args, varies ? shaped({h*w}, t) : t);
      }
      return values[v] = result;
    };
    auto v = emit(root);
    return reshapeTile(v, {h,w});
  };
  Value a = panel(product.left, 0), rhs = panel(product.right, 1);
  b.create<scf::YieldOp>(loc, dot(a, rhs, false, accum.getRegionIterArgs()[0]));
  b.setInsertionPointAfter(accum);
  auto dst = destination.getMemRef();
  Value out = castElement(accum.getResult(0), cast<MemRefType>(dst.getType()).getElementType());
  write(dst, address(dst, {row, col}, {0, 1}), out);
  op("end");
  return success();
}
} // namespace intentdsl::block
