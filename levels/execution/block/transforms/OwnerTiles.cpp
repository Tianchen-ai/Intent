#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "OwnerTiles.h"
#include "OwnerConversion.h"
#include "compilerinfra/Proofs.h"
#include "intentdsl/levels/execution/block/ir/FoldPanel.h"
#include "intentdsl/levels/execution/block/ir/MappedProduct.h"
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
Value OwnerTiles::at(Value old, const Values &env) {
  auto it = env.find(old);
  return it == env.end() ? old : it->second;
}
Value OwnerTiles::apply(Operation &old, ValueRange args, Type dst) {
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
Value OwnerTiles::slice(Operation &old, ArrayRef<Value> outerCoords, Value mask,
                        Value stored) {
  auto view = old.getOperand(stored ? 1 : 0);
  int axis = old.getAttrOfType<IntegerAttr>("axis").getInt();
  int64_t n = shape(view)[axis],
          w = std::max<int64_t>(1, llvm::PowerOf2Ceil(n));
  Value result;
  if (access.rectangle &&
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
// Broadcast an owner-invariant fill directly into one row publication.
bool OwnerTiles::uniformRowPublication(scf::ForOp loop, const Values &parent, Value mask) {
  if (rows != 1 || loop->getParentOp() != &space || mask != active) return false;
  auto n = getConstantIntValue(loop.getUpperBound());
  if (!n || *n <= 0 || *n > 512) return false;
  int64_t width = llvm::PowerOf2Ceil(*n);
  auto stores = loop.getBody()->getOps<memref::StoreOp>();
  if (!llvm::hasSingleElement(stores)) return false;
  auto st = *stores.begin();
  auto iv = loop.getInductionVar();
  if (st.getIndices().empty() || st.getIndices().back() != iv) return false;
  auto type = shaped({width}, st.getValue().getType());
  if (!loop.isDefinedOutsideOfLoop(st.getValue()) ||
      llvm::any_of(st.getIndices().drop_back(), [&](Value v) { return !loop.isDefinedOutsideOfLoop(v); }) ||
      llvm::any_of(loop.getBody()->without_terminator(), [&](Operation &op) {
        return &op != st && (op.getNumRegions() || !isPure(&op));
      }))
    return false;
  Value scalar = at(st.getValue(), parent);
  if (isa<ShapedType>(scalar.getType()))
    return false;
  Value result = like(scalar, type);
  SmallVector<Value> coords;
  for (Value i : st.getIndices().drop_back()) {
    Value index = widen(at(i, parent));
    if (isa<ShapedType>(index.getType())) index = reduce(index, "max", 0);
    coords.push_back(like(index, shaped({width}, b.getI64Type())));
  }
  Value offsets = lanes(width);
  coords.push_back(offsets);
  Value keep = exactOwners ? Value() : like(reduce(mask, "max", 0), shaped({width}, b.getI1Type()));
  if (width != *n) {
    Value tail = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, offsets,
                                         like(integer(*n), offsets.getType()));
    keep = keep ? Value(b.create<arith::AndIOp>(loc, keep, tail)) : tail;
  }
  write(st.getMemRef(), address(st.getMemRef(), coords, SmallVector<int64_t>(coords.size(), 0)), result, keep);
  return true;
}

SmallVector<Value> OwnerTiles::serialLoop(scf::ForOp loop, const Values &parent,
                                          Value mask) {
  auto lo = at(loop.getLowerBound(), parent),
       hi = at(loop.getUpperBound(), parent), step = at(loop.getStep(), parent);
  bool ragged = isa<RankedTensorType>(lo.getType()) ||
                isa<RankedTensorType>(hi.getType());
  auto ownerType = shaped({rows}, b.getI64Type());
  Value start = lo, limit = hi;
  if (ragged) {
    lo = broadcast(lo, ownerType);
    hi = broadcast(hi, ownerType);
    start = integer(0);
    auto span = b.create<arith::SubIOp>(loc, hi, lo);
    limit = reduce(select(mask, span, broadcast(start, ownerType)), "max", 0);
  }
  SmallVector<Value> init;
  for (Value v : loop.getInitArgs())
    init.push_back(broadcast(at(v, parent), lifted(v)));
  auto l = b.create<scf::ForOp>(loc, start, limit, step, init);
  l->setAttr(symbol("runtime_range"), b.getUnitAttr());
  b.setInsertionPointToStart(l.getBody());
  Values env = parent;
  Value iv = l.getInductionVar(), live = mask;
  if (ragged) {
    iv = b.create<arith::AddIOp>(loc, lo, broadcast(iv, ownerType));
    live = b.create<arith::AndIOp>(
        loc, mask,
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, iv, hi));
  }
  env[loop.getInductionVar()] = iv;
  for (auto [a, v] : llvm::zip(loop.getRegionIterArgs(), l.getRegionIterArgs()))
    env[a] = v;
  auto next = lowerBody(*loop.getBody(), env, live);
  for (auto [i, arg] : llvm::enumerate(l.getRegionIterArgs())) {
    next[i] = broadcast(next[i], arg.getType());
    if (ragged)
      next[i] = select(live, next[i], arg);
  }
  if (!next.empty())
    b.create<scf::YieldOp>(loc, next);
  b.setInsertionPointAfter(l);
  return SmallVector<Value>(l.getResults());
}
SmallVector<Value> OwnerTiles::lowerBody(Block &body, Values env, Value mask) {
  for (auto it = body.begin(); it != body.end();) {
    Operation &op = *it++;
    auto arg = [&](unsigned i) { return at(op.getOperand(i), env); };
    if (auto y = dyn_cast<scf::YieldOp>(op)) {
      SmallVector<Value> values;
      for (auto a : y.getOperands())
        values.push_back(at(a, env));
      return values;
    }
    if (op.hasTrait<OpTrait::IsTerminator>())
      break;
    if (!op.getNumRegions() || isOwnerStrip(op)) {
      SmallVector<Operation *> sites{&op};
      while (it != body.end() && (!it->getNumRegions() || isOwnerStrip(*it)) &&
             !it->hasTrait<OpTrait::IsTerminator>())
        sites.push_back(&*it++);
      bool transfer = op.getBlock() == &space.getRegion(0).front() &&
                      it == body.getTerminator()->getIterator();
      if (failed(projectMap(sites, transfer, env, mask))) {
        projectionFailed = true;
        return {};
      }
      continue;
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      auto values = serialLoop(loop, env, mask);
      for (auto [old, val] : llvm::zip(op.getResults(), values))
        env[old] = val;
      continue;
    } else if (auto branch = dyn_cast<scf::IfOp>(op)) {
      Value rawCond = arg(0);
      if (!isa<ShapedType>(rawCond.getType())) {
        if (auto cst = rawCond.getDefiningOp<arith::ConstantOp>())
          if (auto ba = dyn_cast<BoolAttr>(cst.getValue())) {
            SmallVector<Value> chosen;
            if (ba.getValue())
              chosen = lowerBody(*branch.thenBlock(), env, mask);
            else if (!branch.getElseRegion().empty())
              chosen = lowerBody(*branch.elseBlock(), env, mask);
            for (auto [ret, val] : llvm::zip(op.getResults(), chosen))
              env[ret] = broadcast(val, lifted(ret));
            continue;
          }
      }
      auto hasEffects = [](Region &reg) {
        return reg
            .walk([](Operation *inst) {
              return (!isa<scf::YieldOp>(inst) && !isMemoryEffectFree(inst))
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
            .wasInterrupted();
      };
      auto cond = broadcast(rawCond, mask.getType());
      bool thenEff = hasEffects(branch.getThenRegion());
      bool elseEff = !branch.getElseRegion().empty() &&
                     hasEffects(branch.getElseRegion());
      bool trivialMask = exactOwners && mask == active;
      Value pos = thenEff
                      ? (trivialMask
                             ? cond
                             : Value(b.create<arith::AndIOp>(loc, mask, cond)))
                      : mask;
      Value neg =
          elseEff
              ? (trivialMask
                     ? Value(b.create<arith::XOrIOp>(
                           loc, cond,
                           like(b.create<arith::ConstantIntOp>(loc, 1, 1),
                                cond.getType())))
                     : Value(b.create<arith::XOrIOp>(
                           loc, mask,
                           thenEff
                               ? pos
                               : Value(b.create<arith::AndIOp>(loc, mask,
                                                               cond)))))
              : mask;
      auto yes = lowerBody(*branch.thenBlock(), env, pos);
      SmallVector<Value> no;
      if (!branch.getElseRegion().empty())
        no = lowerBody(*branch.elseBlock(), env, neg);
      for (auto [ret, t, f] : llvm::zip(op.getResults(), yes, no)) {
        auto type = lifted(ret);
        env[ret] = select(cond, broadcast(t, type), broadcast(f, type));
      }
      continue;
    } else if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      SmallVector<Value> init;
      for(auto [i,x]:llvm::enumerate(loop.getInits())){
        auto v=broadcast(at(x,env),lifted(loop.getResult(i)));
        if(i==0)v=b.create<arith::AndIOp>(loc,mask,v);
        init.push_back(v);
      }
      init.insert(init.begin(),reduce(init.front(),"max",0));
      SmallVector<Type> types(ValueRange(init).getTypes());
      auto next=b.create<scf::WhileOp>(loc,types,init);
      {
        OpBuilder::InsertionGuard g(b);
        SmallVector<Location> locs(types.size(),loc);
        auto *test=b.createBlock(&next.getBefore(),{},types,locs);
        b.create<scf::ConditionOp>(loc,test->getArgument(0),test->getArguments());
        auto *block=b.createBlock(&next.getAfter(),{},types,locs);
        auto &src=loop.getAfter().front();Values inner=env;
        for(auto [arg,val]:llvm::zip_equal(src.getArguments(),block->getArguments().drop_front()))inner[arg]=val;
        Value live=block->getArgument(1);auto out=lowerBody(src,inner,live);
        for(auto [i,v]:llvm::enumerate(out)){
          auto wide=broadcast(v,types[i+1]);
          out[i]=i==0?Value(b.create<arith::AndIOp>(loc,live,wide)):select(live,wide,block->getArgument(i+1));
        }
        out.insert(out.begin(),reduce(out.front(),"max",0));
        b.create<scf::YieldOp>(loc,out);
      }
      for(auto [x,y]:llvm::zip_equal(op.getResults(),next.getResults().drop_front()))env[x]=y;
      continue;
    }
    op.emitError("unsupported owner control region");
    projectionFailed=true;
    return {};
  }
  return {};
}
LogicalResult OwnerTiles::build() {
  Value blockId = pid(0);
  if (auto tile =
          space.getAttrOfType<DenseI64ArrayAttr>("block.product_tile")) {
    if (auto product = mappedProduct(&space, nullptr)) {
      int64_t bm = tile[0], bn = tile[1], bk = tile[2];
      auto cols = integer(product->n / bn);
      Value row = stepped(b.create<arith::MulIOp>(loc, b.create<arith::DivUIOp>(loc, blockId, cols), integer(bm)), bm);
      Value col = stepped(b.create<arith::MulIOp>(loc, b.create<arith::RemUIOp>(loc, blockId, cols), integer(bn)), bn);
      Type tileType = shaped({bm, bn}, b.getF32Type());
      auto accum = b.create<scf::ForOp>(loc, integer(0), integer(product->k), integer(bk),
                                        ValueRange{broadcast(scalar(0), tileType)});
      accum->setAttr(symbol("runtime_range"), b.getUnitAttr());
      b.setInsertionPointToStart(accum.getBody());
      Value depth = stepped(accum.getInductionVar(), bk);
      auto panel = [&](Value root, unsigned side) {
        int64_t h = side ? bk : bm, w = side ? bn : bk;
        auto &body = space.getRegion(0).front();
        Values values;
        auto flatten = [&](Value v, int axis) {
          return reshapeTile(broadcast(v, shaped({h, w}, elem(v.getType())), axis), {h*w});
        };
        values[body.getArgument(side)] = flatten(side ? col : row, side);
        values[product->loop.getInductionVar()] = flatten(depth, 1-side);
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
            result = apply(*op, args, varies ? shaped({h*w}, t) : t);
          }
          return values[v] = result;
        };
        auto v = emit(root);
        return reshapeTile(v, {h,w});
      };
      Value a = panel(product->left, 0), rhs = panel(product->right, 1);
      b.create<scf::YieldOp>(loc, dot(a, rhs, false, accum.getRegionIterArgs()[0]));
      b.setInsertionPointAfter(accum);
      auto dst = product->store.getMemRef();
      Value out = castElement(accum.getResult(0), cast<MemRefType>(dst.getType()).getElementType());
      write(dst, address(dst, {row, col}, {0, 1}), out);
      op("end");
      return success();
    }
  }
  int64_t count = space.getAttrOfType<IntegerAttr>("block.owners").getInt();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  int64_t pairTail = 0;
  if (auto pair = space.getAttrOfType<IntegerAttr>("block.pair_axis")) {
    auto &bb = space.getRegion(0).front();
    auto pairArg = bb.getArgument(pair.getInt());
    bool relaxed = hasReassociativeNormalization(space);
    bool suffix = false, prefix = false;
    for (auto loop : bb.getOps<scf::ForOp>())
      if (loop->hasAttr("kir.reassociate")) {
        suffix |= loop.getLowerBound() == pairArg;
        prefix |= causalPrefixOwner(loop) == pairArg ||
                  (relaxed && causalMaskOwner(loop) == pairArg);
        if (auto branch = loop.getUpperBound().getDefiningOp<scf::IfOp>();
            branch && branch.getNumResults() == 1 &&
            !branch.getElseRegion().empty())
          if (auto cmp = branch.getCondition().getDefiningOp<arith::CmpIOp>();
              cmp && cmp.getPredicate() == arith::CmpIPredicate::slt &&
              cmp.getLhs() == pairArg)
            prefix = true;
      }
    int64_t pairExtent =
        std::max<int64_t>(1, shape(space.getOperand(pair.getInt()))[axes[pair.getInt()]]);
    pairTail = pairExtent % logical ? pairExtent : 0;
    if ((suffix != prefix) && pairExtent >= logical && count > pairExtent &&
        count % pairExtent == 0) {
      int64_t rowTiles = llvm::divideCeil(pairExtent, logical), outerGroups = count / pairExtent;
      Value outerIdx =
          b.create<arith::RemUIOp>(loc, blockId, integer(outerGroups));
      Value tileRank =
          b.create<arith::DivUIOp>(loc, blockId, integer(outerGroups));
      Value rowTile = prefix ? Value(b.create<arith::SubIOp>(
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
      outer[space.getRegion(0).front().getArgument(i)] =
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
      outer[space.getRegion(0).front().getArgument(i)] =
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
      outer[space.getRegion(0).front().getArgument(i)] =
          b.create<arith::ExtUIOp>(loc, retype(coord32.getType(), b.getI64Type()),
                                   coord32);
    } else {
      auto coord =
          pitch == 1
              ? base
              : Value(b.create<arith::DivUIOp>(loc, base,
                                               like(integer(pitch), base.getType())));
      outer[space.getRegion(0).front().getArgument(i)] =
          b.create<arith::RemUIOp>(loc, coord,
                                   like(integer(size), base.getType()));
    }
    pitch *= size;
  }
  SmallVector<Value> coordinates;
  for (auto argument : space.getRegion(0).front().getArguments())
    coordinates.push_back(outer.lookup(argument));
  blockFragments = true;
  if (failed(convertOwnerRegion(*this, coordinates)))
    return failure();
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
