#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "mlir/Transforms/RegionUtils.h"

#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include <map>

namespace intentdsl::kir {
using namespace mlir;
namespace {
using Coords = SmallVector<Value>;
int rank(Value v) {
  auto t = dyn_cast<RankedTensorType>(v.getType());
  return t ? t.getRank() : 0;
}
Value field(Operation *pack, Attribute key) {
  if (auto i = dyn_cast<IntegerAttr>(key))
    return pack->getOperand(i.getInt());
  auto names = pack->getAttrOfType<ArrayAttr>("names");
  for (auto [i, n] : llvm::enumerate(names))
    if (n == key)
      return pack->getOperand(i);
  return {};
}
// Flatten structural loop state into SSA iteration arguments. Keeping field
// names on the temporary pack makes the order independent of record layout.
void flattenState(Operation *program) {
  SmallVector<scf::ForOp> loops;
  program->walk([&](scf::ForOp l) { loops.push_back(l); });
  for (auto loop : loops) {
    SmallVector<Operation *> packs;
    Coords initial;
    for (Value v : loop.getInitArgs()) {
      auto *p = v.getDefiningOp();
      if (p && p->getName().getStringRef() == "kir.pack") {
        packs.push_back(p);
        llvm::append_range(initial, p->getOperands());
      } else {
        packs.push_back(nullptr);
        initial.push_back(v);
      }
    }
    if (!llvm::any_of(packs, [](Operation *p) { return p; }))
      continue;
    OpBuilder b(loop);
    auto l = loop.getLoc();
    auto pack = [&](OpBuilder &at, Operation *model, ValueRange pieces) {
      OperationState s(l, "kir.pack");
      s.addAttributes(model->getAttrs());
      s.addOperands(pieces);
      s.addTypes(model->getResultTypes());
      return at.create(s)->getResult(0);
    };
    auto rebuild = [&](OpBuilder &at, ValueRange flat) {
      Coords v;
      for (auto *p : packs) {
        unsigned n = p ? p->getNumOperands() : 1;
        v.push_back(p ? pack(at, p, flat.take_front(n)) : flat.front());
        flat = flat.drop_front(n);
      }
      return v;
    };
    auto next = b.create<scf::ForOp>(
        l, loop.getLowerBound(), loop.getUpperBound(), loop.getStep(), initial,
        [&](OpBuilder &at, Location l, Value i, ValueRange args) {
          IRMapping m;
          m.map(loop.getInductionVar(), i);
          m.map(loop.getRegionIterArgs(), rebuild(at, args));
          for (auto &op : loop.getBody()->without_terminator())
            at.clone(op, m);
          Coords results;
          for (auto [v, p] : llvm::zip(
                   loop.getBody()->getTerminator()->getOperands(), packs)) {
            Value term = m.lookupOrDefault(v);
            if (!p) {
              results.push_back(term);
              continue;
            }
            auto names = p->getAttrOfType<ArrayAttr>("names");
            for (unsigned j = 0; j < p->getNumOperands(); ++j) {
              OperationState s(l, "kir.project");
              s.addOperands(term);
              s.addAttribute("key", names ? names[j]
                                          : Attribute(at.getI64IntegerAttr(j)));
              s.addTypes(p->getOperand(j).getType());
              results.push_back(at.create(s)->getResult(0));
            }
          }
          at.create<scf::YieldOp>(l, results);
        });
    loop.replaceAllUsesWith(rebuild(b, next.getResults()));
    loop.erase();
  }
  program->walk([](Operation *op) {
    if (op->getName().getStringRef() != "kir.project")
      return;
    auto *p = op->getOperand(0).getDefiningOp();
    if (p && p->getName().getStringRef() == "kir.pack") {
      op->getResult(0).replaceAllUsesWith(field(p, op->getAttr("key")));
      op->erase();
    }
  });
}

struct Element {
  OpBuilder b;
  Location loc;
  func::FuncOp fn;
  const CallFacts *facts;
  bool invalid = false;
  struct Binding {
    Value scalar;
    Coords coords;
  };
  DenseMap<Value, Binding> env;
  // SCF builds a region before its enclosing operation is inserted. Keep its
  // logical parent for reuse of values already emitted at a dominating point.
  DenseMap<Block *, Block *> parent;
  void enter(OpBuilder &nested, Block *enclosing) {
    parent[nested.getInsertionBlock()] = enclosing;
    b.restoreInsertionPoint(nested.saveInsertionPoint());
  }

  using ElementKey = std::tuple<Block *, void *, std::vector<void *>>;
  std::map<ElementKey, Value> cache;
  static ElementKey key(Block *block, Value v, ArrayRef<Value> coords) {
    std::vector<void *> ids;
    for (Value x : coords)
      ids.push_back(x.getAsOpaquePointer());
    return {block, v.getAsOpaquePointer(), std::move(ids)};
  }
  Element(Operation *root, func::FuncOp fn, const CallFacts *facts)
      : b(root), loc(root->getLoc()), fn(fn), facts(facts) {}
  Value index(int64_t n) { return b.create<arith::ConstantIndexOp>(loc, n); }
  Value error(Value v, StringRef msg) {
    if (!invalid)
      emitError(v.getLoc(), msg) << " for " << v;
    invalid = true;
    Type t = getElementTypeOrSelf(v.getType());
    if (!t.isIntOrIndexOrFloat())
      t = b.getIndexType();
    return b.create<arith::ConstantOp>(loc, b.getZeroAttr(t));
  }
  Value viewDim(Value base, unsigned axis) {
    auto arg = dyn_cast<BlockArgument>(base);
    if (arg && facts && arg.getArgNumber() < facts->arguments.size())
      if (auto *obj = facts->arguments[arg.getArgNumber()].getAsObject())
        if (auto *s = obj->getArray("shape"); s && axis < s->size())
          if (auto n = (*s)[axis].getAsInteger())
            return index(*n);
    return b.create<memref::DimOp>(loc, base, axis);
  }
  Value folded(OpFoldResult f) {
    if (auto a = dyn_cast<Attribute>(f))
      return index(cast<IntegerAttr>(a).getInt());
    return get(cast<Value>(f), {});
  }
  static bool equivalent(Value x, Value y) {
    if (x == y)
      return true;
    APInt a, d;
    return matchPattern(x, m_ConstantInt(&a)) &&
           matchPattern(y, m_ConstantInt(&d)) && a == d;
  }
  Value choose(Value condition, Value yes, Value no) {
    if (equivalent(yes, no))
      return yes;
    return b.createOrFold<arith::SelectOp>(loc, condition, yes, no);
  }
  Value unit(Value size) {
    return b.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, size,
                                         index(1));
  }
  static SmallVector<int64_t> axes(Operation *op, StringRef name) {
    return llvm::to_vector(
        op->getAttrOfType<DenseI64ArrayAttr>(name).asArrayRef());
  }
  // For each input coordinate, record either an output dimension, or the
  // negative ordinal of its contracted dimension.
  static std::pair<SmallVector<int>, SmallVector<int>>
  projectProduct(Operation *op) {
    int next = axes(op, "batch_lhs").size();
    auto mapping = [&](int side) {
      SmallVector<int> m(rank(op->getOperand(side)), INT_MIN);
      for (auto [i, d] :
           llvm::enumerate(axes(op, side ? "batch_rhs" : "batch_lhs")))
        m[d] = i;
      for (auto [i, d] :
           llvm::enumerate(axes(op, side ? "axes_rhs" : "axes_lhs")))
        m[d] = -int(i) - 1;
      for (int &j : m)
        if (j == INT_MIN)
          j = next++;
      return m;
    };
    auto left = mapping(0);
    return {left, mapping(1)};
  }
  DenseSet<Value> nonnegative;
  struct Range {Value start,stop,step;};
  Range range(Value domain) {
    auto *op=domain.getDefiningOp();
    if(!op){error(domain,"expected a domain definition");return {index(0),index(0),index(1)};}
    auto arg=[&](unsigned i){return get(op->getOperand(i),{});};
    if(op->getName().getStringRef()=="kir.domain")return {arg(0),arg(1),arg(2)};
    if(op->getName().getStringRef()!="kir.slice_domain"){error(domain,"unsupported index domain");return {index(0),index(0),index(1)};}
    Value size=arg(0),lo=index(0),hi=size,step=index(1);unsigned p=1;
    auto clip=[&](Value x){
      auto neg=b.createOrFold<arith::CmpIOp>(loc,arith::CmpIPredicate::slt,x,index(0));
      Value v=choose(neg,b.createOrFold<arith::AddIOp>(loc,size,x),x);
      return b.createOrFold<arith::MinSIOp>(loc,size,b.createOrFold<arith::MaxSIOp>(loc,index(0),v));
    };
    for(char ch:op->getAttrOfType<StringAttr>("bounds").getValue()){
      Value v=arg(p++);if(ch=='l')lo=clip(v);else if(ch=='u')hi=clip(v);else step=v;
    }
    return {lo,hi,step};
  }
  Value length(Value domain) {
    auto [lo,hi,step]=range(domain);APInt s;
    if(!matchPattern(step,m_ConstantInt(&s)) || !s.isStrictlyPositive()){
      error(domain,"expected a statically positive range step");return index(0);
    }
    auto delta=b.createOrFold<arith::SubIOp>(loc,hi,lo);
    return b.createOrFold<arith::CeilDivSIOp>(loc,b.createOrFold<arith::MaxSIOp>(loc,delta,index(0)),step);
  }
  Value coordinate(Value domain,Value pos) {
    auto [lo,hi,step]=range(domain);
    return b.createOrFold<arith::AddIOp>(loc,lo,b.createOrFold<arith::MulIOp>(loc,pos,step));
  }
  Value sliceExtent(Operation *op,int axis) {
    int out=0,src=0,operand=1;
    Value base=op->getOperand(0);
    for(char ch:op->getAttrOfType<StringAttr>("layout").getValue()){
      if(ch!='i' && out++==axis){
        if(ch=='n')return index(1);
        if(ch=='d')return length(op->getOperand(operand));
        return isa<MemRefType>(base.getType())?viewDim(base,src):extent(base,src);
      }
      src+=ch!='n';operand+=ch=='i'||ch=='d';
    }
    error(base,"invalid slice axis");return index(0);
  }
  Coords address(Operation *op,ArrayRef<Value> c,unsigned first) {
    Coords addr;unsigned d=0;
    for(char ch:op->getAttrOfType<StringAttr>("layout").getValue()){
      if(ch=='i')addr.push_back(get(op->getOperand(first++),{}));
      else if(ch=='a')addr.push_back(c[d++]);
      else if(ch=='d')addr.push_back(coordinate(op->getOperand(first++),c[d++]));
      else ++d;
    }
    return addr;
  }
  Value extent(Value v, int axis) {
    auto type = cast<RankedTensorType>(v.getType());
    if (!type.isDynamicDim(axis))
      return index(type.getDimSize(axis));
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      if (auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
          loop && arg.getArgNumber())
        return extent(loop.getInitArgs()[arg.getArgNumber() - 1], axis);
      error(v, "unknown panel state extent");
      return index(0);
    }
    Operation *op = v.getDefiningOp();
    StringRef n = op->getName().getStringRef();
    Value a = op->getNumOperands() ? op->getOperand(0) : Value();
    if(n=="kir.view_load" || n=="kir.slice") return sliceExtent(op,axis);
    if(n=="kir.indices")return length(a);
    if(n=="kir.reduce_by_key")return get(op->getOperand(2),{});
    if (n == "kir.full" || n == "kir.broadcast")
      return get(op->getOperand(axis + 1), {});
    if (n == "kir.transpose")
      return extent(a, axes(op, "axes")[axis]);
    if (n == "kir.slice") {
      auto layout = op->getAttrOfType<StringAttr>("layout").getValue();
      return layout[axis] == 'n'
                 ? index(1)
                 : extent(a, llvm::count(layout.take_front(axis), 'a'));
    }
    if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op))
      return folded(slice.getMixedSizes()[axis]);
    if (auto insert = dyn_cast<tensor::InsertSliceOp>(op))
      return extent(insert.getDest(), axis);
    if (auto empty = dyn_cast<tensor::EmptyOp>(op))
      return folded(empty.getMixedSizes()[axis]);
    if (auto loop = dyn_cast<scf::ForOp>(op))
      return extent(loop.getInitArgs()[cast<OpResult>(v).getResultNumber()],
                    axis);
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      auto yield =
          branch.thenYield().getOperand(cast<OpResult>(v).getResultNumber());
      return extent(yield, axis);
    }
    if (n == "kir.reduce")
      return extent(
          a, axis + (axis >= op->getAttrOfType<IntegerAttr>("axis").getInt()));
    if (n == "kir.axis_indices" || n == "kir.scan")
      return extent(a, axis);
    if (n == "kir.tensor_contract") {
      auto [l, r] = projectProduct(op);
      auto i = llvm::find(l, axis);
      if (i != l.end())
        return extent(a, i - l.begin());
      return extent(op->getOperand(1), llvm::find(r, axis) - r.begin());
    }
    if (n == "kir.map") {
      Value dim = index(1);
      for (Value arg : op->getOperands()) {
        int d = axis + rank(arg) - rank(v);
        if (d >= 0)
          dim = choose(unit(dim), extent(arg, d), dim);
      }
      return dim;
    }
    error(v, "unsupported panel extent");
    return index(0);
  }
  Value get(Value v, ArrayRef<Value> coords) {
    if (rank(v) != int(coords.size()))
      return error(v, "panel rank and access coordinates disagree");
    auto k = key(b.getInsertionBlock(), v, coords);
    for (Block *scope = b.getInsertionBlock(); scope;
         scope = parent.lookup(scope)) {
      auto it = cache.find(key(scope, v, coords));
      if (it != cache.end())
        return it->second;
    }
    Value result = emit(v, coords);
    return cache[std::move(k)] = result;
  }
  Coords broadcast(Value v, ArrayRef<Value> coords) {
    Coords out;
    for (auto [i, c] : llvm::enumerate(coords.take_back(rank(v))))
      out.push_back(choose(unit(extent(v, i)), index(0), c));
    return out;
  }
  Value loopValue(scf::ForOp loop, unsigned result, ArrayRef<Value> coords) {
    auto *enclosing = b.getInsertionBlock();
    // Backward slice the yielded state: an LSE publication does not require a
    // value-channel coordinate, even when its extent is zero.
    llvm::SmallDenseSet<unsigned> needed;
    llvm::SmallDenseSet<Value> seen;
    std::function<void(Value)> visit = [&](Value v) {
      if (!seen.insert(v).second)
        return;
      if (auto arg = dyn_cast<BlockArgument>(v)) {
        if (arg.getOwner() == loop.getBody() && arg.getArgNumber()) {
          unsigned i = arg.getArgNumber() - 1;
          needed.insert(i);
          visit(loop.getBody()->getTerminator()->getOperand(i));
        }
        return;
      }
      auto *def = v.getDefiningOp();
      if (!loop->isAncestor(def))
        return;
      for (Value x : def->getOperands())
        visit(x);
      for (auto &r : def->getRegions())
        for (auto &bb : r)
          for (Value x : bb.getTerminator()->getOperands())
            visit(x);
    };
    needed.insert(result);
    visit(loop.getBody()->getTerminator()->getOperand(result));
    SmallVector<unsigned> live;
    Coords init;
    for (auto [i, v] : llvm::enumerate(loop.getInitArgs()))
      if (needed.contains(i)) {
        if (rank(v) > int(coords.size()))
          return error(loop.getResult(result),
                       "incompatible panel state projection");
        live.push_back(i);
        init.push_back(get(v, coords.take_front(rank(v))));
      }
    Value lb = get(loop.getLowerBound(), {}),
          ub = get(loop.getUpperBound(), {}), step = get(loop.getStep(), {});
    auto dest = b.create<scf::ForOp>(
        loc, lb, ub, step, init,
        [&](OpBuilder &at, Location l, Value i, ValueRange state) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, enclosing);
          env[loop.getInductionVar()] = {i, {}};
          for (auto [slot, s] : llvm::zip(live, state))
            env[loop.getRegionIterArgs()[slot]] = {
                s, llvm::to_vector(
                       coords.take_front(rank(loop.getInitArgs()[slot])))};
          Coords updates;
          for (auto slot : live)
            updates.push_back(
                get(loop.getBody()->getTerminator()->getOperand(slot),
                    coords.take_front(rank(loop.getInitArgs()[slot]))));
          b.create<scf::YieldOp>(l, updates);
          env.erase(loop.getInductionVar());
          for (auto slot : live)
            env.erase(loop.getRegionIterArgs()[slot]);
        });
    for (auto [i, slot] : llvm::enumerate(live))
      cache[key(b.getInsertionBlock(), loop.getResult(slot),
                coords.take_front(rank(loop.getResult(slot))))] =
          dest.getResult(i);
    for (auto [i, slot] : llvm::enumerate(live))
      if (slot == result)
        return dest.getResult(i);
    llvm_unreachable("requested result is live");
  }
  Value emit(Value v, ArrayRef<Value> c) {
    auto *enclosing = b.getInsertionBlock();
    if (auto it = env.find(v); it != env.end()) {
      if (c.size() != it->second.coords.size() ||
          !std::equal(c.begin(), c.end(), it->second.coords.begin(),
                      equivalent))
        return error(v, "loop state depends on another output coordinate");
      return it->second.scalar;
    }
    if (auto arg = dyn_cast<BlockArgument>(v))
      return arg.getOwner() == &fn.front() ? v
                                           : error(v, "unbound panel argument");
    auto *op = v.getDefiningOp();
    auto n = op->getName().getStringRef();
    auto a = [&](unsigned i) { return op->getOperand(i); };
    auto t = getElementTypeOrSelf(v.getType());
    if (n == "kir.constant" || n == "arith.constant")
      return b.create<arith::ConstantOp>(loc,
                                         cast<TypedAttr>(op->getAttr("value")));
    if (n == "kir.dim")
      return viewDim(a(0), op->getAttrOfType<IntegerAttr>("axis").getInt());
    if(n=="kir.view_load")return b.create<memref::LoadOp>(loc,a(0),address(op,c,1));
    if(n=="kir.slice")return get(a(0),address(op,c,1));
    if(n=="kir.indices")return coordinate(a(0),c[0]);
    if(n=="kir.reduce_by_key") {
      auto keys=a(0);
      Value val=get(a(4),{});
      Coords at;
      std::function<Value(int,Value)> reduce=[&](int d,Value carry)->Value{
        if(d==rank(keys)){
          Value key=get(keys,at);
          if(!key.getType().isIndex())key=b.create<arith::IndexCastOp>(loc,b.getIndexType(),key);
          Value selected=b.create<arith::CmpIOp>(loc,arith::CmpIPredicate::eq,key,c[0]);
          selected=b.create<arith::AndIOp>(loc,selected,get(a(3),broadcast(a(3),at)));
          auto &bb=op->getRegion(0).front();
          env[bb.getArgument(0)]={carry,{}};
          env[bb.getArgument(1)]={get(a(1),broadcast(a(1),at)),{}};
          auto next=get(bb.back().getOperand(0),{});env.erase(bb.getArgument(0));env.erase(bb.getArgument(1));
          return choose(selected,next,carry);
        }
        Block *parent=b.getInsertionBlock();
        return b.create<scf::ForOp>(loc,index(0),extent(keys,d),index(1),ValueRange{carry},
          [&](OpBuilder &nested,Location l,Value i,ValueRange state){
            OpBuilder::InsertionGuard guard(b);enter(nested,parent);at.push_back(i);
            auto r=reduce(d+1,state.front());at.pop_back();b.create<scf::YieldOp>(l,r);
          }).getResult(0);
      };
      return reduce(0,val);
    }
    if (n == "kir.full")
      return get(a(0), {});
    if (n == "kir.broadcast")
      return get(a(0), broadcast(a(0), c));
    if (n == "kir.axis_indices")
      return c[op->getAttrOfType<IntegerAttr>("axis").getInt()];
    if (n == "kir.transpose") {
      Coords inner(c.size());
      for (auto [i, axis] : llvm::enumerate(axes(op, "axes")))
        inner[axis] = c[i];
      return get(a(0), inner);
    }
    if (auto s = dyn_cast<tensor::ExtractSliceOp>(op)) {
      Coords src;
      for (auto [i, x] : llvm::enumerate(c))
        src.push_back(b.createOrFold<arith::AddIOp>(
            loc, folded(s.getMixedOffsets()[i]),
            b.createOrFold<arith::MulIOp>(loc, x,
                                          folded(s.getMixedStrides()[i]))));
      return get(s.getSource(), src);
    }
    if (isa<tensor::EmptyOp>(op))
      return b.create<arith::ConstantOp>(loc, b.getZeroAttr(t));
    if (auto s = dyn_cast<tensor::InsertSliceOp>(op)) {
      Coords local;
      Value inside = b.create<arith::ConstantIntOp>(loc, 1, 1);
      for (auto [i, x] : llvm::enumerate(c)) {
        if (!isConstantIntValue(s.getMixedStrides()[i], 1))
          return error(v, "non-unit panel insertion stride");
        Value offset = folded(s.getMixedOffsets()[i]),
              size = folded(s.getMixedSizes()[i]);
        Value delta = b.createOrFold<arith::SubIOp>(loc, x, offset);
        Value valid = b.createOrFold<arith::CmpIOp>(
            loc, arith::CmpIPredicate::ult, delta, size);
        inside = b.createOrFold<arith::AndIOp>(loc, inside, valid);
        local.push_back(delta);
      }
      auto arm = [&](OpBuilder &at, Location l, Value source,
                     ArrayRef<Value> indices) {
        OpBuilder::InsertionGuard guard(b);
        enter(at, enclosing);
        b.create<scf::YieldOp>(l, get(source, indices));
      };
      return b
          .create<scf::IfOp>(
              loc, inside,
              [&](OpBuilder &at, Location l) {
                arm(at, l, s.getSource(), local);
              },
              [&](OpBuilder &at, Location l) { arm(at, l, s.getDest(), c); })
          .getResult(0);
    }
    if (auto d = dyn_cast<tensor::DimOp>(op))
      return extent(d.getSource(), *d.getConstantIndex());
    if (auto l = dyn_cast<scf::ForOp>(op))
      return loopValue(l, cast<OpResult>(v).getResultNumber(), c);
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      Value test = get(branch.getCondition(), {});
      auto slot = cast<OpResult>(v).getResultNumber();
      auto arm = [&](bool yes, OpBuilder &at, Location l) {
        OpBuilder::InsertionGuard guard(b);
        enter(at, enclosing);
        b.create<scf::YieldOp>(
            l, get((yes ? branch.thenYield() : branch.elseYield())
                       .getOperand(slot),
                   c));
      };
      return b
          .create<scf::IfOp>(
              loc, test, [&](OpBuilder &at, Location l) { arm(true, at, l); },
              [&](OpBuilder &at, Location l) { arm(false, at, l); })
          .getResult(0);
    }
    if (n == "kir.reduce" || n == "kir.scan" || n == "kir.tensor_contract") {
      bool product = n == "kir.tensor_contract", scan = n == "kir.scan";
      auto reduction =
          product ? axes(op, "axes_lhs")
                  : SmallVector<int64_t>{
                        op->getAttrOfType<IntegerAttr>("axis").getInt()};
      if (reduction.size() != 1)
        return error(v, "expected single-axis panel contraction");
      if (product && (!isa<FloatType>(t) ||
                      !llvm::all_of(op->getOperandTypes(), [&](Type ty) {
                        Type elem = getElementTypeOrSelf(ty);
                        return elem == t || (isa<FloatType>(elem) &&
                                             elem.getIntOrFloatBitWidth() <
                                                 t.getIntOrFloatBitWidth());
                      })))
        return error(v, "unsupported panel product accumulation type");
      int k = reduction.front();
      Value init =
          product ? Value(b.create<arith::ConstantOp>(loc, b.getZeroAttr(t)))
                  : get(a(1), {});
      Value stop = extent(a(0), k);
      bool reverse = false;
      Value first = index(0);
      if (scan) {
        reverse = op->getAttrOfType<BoolAttr>("reverse").getValue();
        bool inclusive = op->getAttrOfType<BoolAttr>("inclusive").getValue();
        Value bound = b.createOrFold<arith::AddIOp>(
            loc, c[k], index(inclusive != reverse));
        if (reverse)
          first = bound;
        else
          stop = bound;
      }
      return b
          .create<scf::ForOp>(
              loc, first, stop, index(1), ValueRange{init},
              [&](OpBuilder &at, Location l, Value i, ValueRange carry) {
                OpBuilder::InsertionGuard guard(b);
                enter(at, enclosing);
                Value next;
                if (product) {
                  auto [lhs, rhs] = projectProduct(op);
                  auto project = [&](ArrayRef<int> p) {
                    Coords args;
                    for (int d : p)
                      args.push_back(d < 0 ? i : c[d]);
                    return args;
                  };
                  auto widen = [&](Value x) -> Value {
                    return x.getType() == t
                               ? x
                               : Value(b.create<arith::ExtFOp>(l, t, x));
                  };
                  Value x = widen(get(a(0), project(lhs))),
                        y = widen(get(a(1), project(rhs)));
                  auto flags =
                      op->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
                  if (!flags && !fn->hasAttr("kir.strict_numerics") &&
                      fn->getAttrOfType<StringAttr>("kir.fp_contract") != "off")
                    flags = arith::FastMathFlagsAttr::get(
                        b.getContext(), arith::FastMathFlags::contract);
                  auto mul = b.create<arith::MulFOp>(l, x, y);
                  auto add = b.create<arith::AddFOp>(l, carry.front(), mul);
                  if (flags) {
                    mul.setFastmathAttr(flags);
                    add.setFastmathAttr(flags);
                  }
                  next = add;
                } else {
                  Coords indices(c);
                  if (scan) {
                    indices[k] =
                        reverse
                            ? b.createOrFold<arith::SubIOp>(
                                  l,
                                  b.createOrFold<arith::SubIOp>(l, stop,
                                                                index(1)),
                                  b.createOrFold<arith::SubIOp>(l, i, first))
                            : i;
                  } else
                    indices.insert(indices.begin() + k, i);
                  auto &region = op->getRegion(0).front();
                  env[region.getArgument(0)] = {carry.front(), {}};
                  env[region.getArgument(1)] = {get(a(0), indices), {}};
                  next = get(region.back().getOperand(0), {});
                  env.erase(region.getArgument(0));
                  env.erase(region.getArgument(1));
                }
                b.create<scf::YieldOp>(l, next);
              })
          .getResult(0);
    }
    if (n == "kir.map" || op->getName().getDialectNamespace() == "arith") {
      Coords args;
      for (Value x : op->getOperands())
        args.push_back(get(x, broadcast(x, c)));
      if(n=="kir.map" && (args.front().getType().isIndex() || args.front().getType().isInteger(1))){
        auto k=op->getAttrOfType<StringAttr>("opcode").getValue();Value x=args[0],y=args.size()>1?args[1]:Value();
        if(k=="cast" && t==x.getType())return x;
        if(k=="add")return b.createOrFold<arith::AddIOp>(loc,x,y);
        if(k=="sub")return b.createOrFold<arith::SubIOp>(loc,x,y);
        if(k=="mul")return b.createOrFold<arith::MulIOp>(loc,x,y);
        if(k=="floordiv")return b.createOrFold<arith::FloorDivSIOp>(loc,x,y);
        if(k=="rem")return b.createOrFold<arith::RemSIOp>(loc,x,y);
        if(k=="select")return choose(x,y,args[2]);
        if(k=="bit_and" || k=="logical_and")return b.createOrFold<arith::AndIOp>(loc,x,y);
        auto pred=llvm::StringSwitch<std::optional<arith::CmpIPredicate>>(k)
          .Case("lt",arith::CmpIPredicate::slt).Case("le",arith::CmpIPredicate::sle)
          .Case("gt",arith::CmpIPredicate::sgt).Case("ge",arith::CmpIPredicate::sge)
          .Case("eq",arith::CmpIPredicate::eq).Case("ne",arith::CmpIPredicate::ne).Default({});
        if(pred){
          APInt z;
          if(k=="lt" && nonnegative.contains(x) && matchPattern(y,m_ConstantInt(&z)) && z.isZero())
            return b.create<arith::ConstantIntOp>(loc,0,1);
          return b.createOrFold<arith::CmpIOp>(loc,*pred,x,y);
        }
      }
      OperationState s(loc, n);
      s.addOperands(args);
      s.addTypes(t);
      s.addAttributes(op->getAttrs());
      SmallVector<Value> folded;
      auto *created = b.create(s);
      if (succeeded(b.tryFold(created, folded)) && !folded.empty()) {
        created->erase();
        return folded.front();
      }
      return created->getResult(0);
    }
    return error(v, "unsupported elemental panel operation");
  }
};

struct PanelOwners : PassWrapper<PanelOwners, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PanelOwners)
  std::string dialect;
  std::optional<CallFacts> facts;
  PanelOwners(StringRef d, const CallFacts *f) : dialect(d) {
    if (f)
      facts = *f;
  }
  LogicalResult forall(func::FuncOp fn,Operation *loop) {
    flattenState(fn);
    Coords bases;SmallVector<int64_t> axes;
    for(Value domain:loop->getOperands()){
      auto *r=domain.getDefiningOp();
      if(!r || r->getName().getStringRef()!="kir.domain")return loop->emitError("requires an iteration domain");
      auto literal=[](Value v,int64_t n){
        auto *op=v.getDefiningOp();
        auto a=op?op->getAttrOfType<IntegerAttr>("value"):IntegerAttr{};
        return a && a.getInt()==n;
      };
      auto *dim=r->getOperand(1).getDefiningOp();
      if(!dim || dim->getName().getStringRef()!="kir.dim" ||
         !literal(r->getOperand(0),0) || !literal(r->getOperand(2),1))return loop->emitError("owner range must span a bound view axis");
      bases.push_back(dim->getOperand(0));axes.push_back(dim->getAttrOfType<IntegerAttr>("axis").getInt());
    }
    if(bases.empty())return loop->emitError("empty forall domain");
    SmallVector<Operation*> old;for(auto &op:fn.front().without_terminator())old.push_back(&op);
    Element e(old.front(),fn,facts?&*facts:nullptr);auto &b=e.b;auto l=e.loc;
    OperationState owner(l,dialect+".owner_space");owner.addOperands(bases);
    owner.addAttribute("axes",b.getDenseI64ArrayAttr(axes));owner.addRegion();
    auto &bb=b.create(owner)->getRegion(0).emplaceBlock();b.setInsertionPointToStart(&bb);
    auto &body=loop->getRegion(0).front();
    for(auto iv:body.getArguments()){
      auto mapped=bb.addArgument(b.getIndexType(),l);e.env[iv]={mapped,{}};e.nonnegative.insert(mapped);
    }
    std::function<LogicalResult(Block&)> statements;
    auto publish=[&](Operation &op){
      Value dest=op.getOperand(0),value=op.getOperand(1);auto layout=op.getAttrOfType<StringAttr>("layout").getValue();
      Coords cs,logical;
      std::function<void(unsigned,unsigned)> nest=[&](unsigned d,unsigned p){
        if(d==layout.size()){
          auto val=e.get(value,e.broadcast(value,logical));b.create<memref::StoreOp>(l,val,dest,cs);return;
        }
        if(layout[d]=='i'){cs.push_back(e.get(op.getOperand(p),{}));nest(d+1,p+1);cs.pop_back();return;}
        if(layout[d]=='n'){logical.push_back(e.index(0));nest(d+1,p);logical.pop_back();return;}
        bool slice=layout[d]=='d';Value n=slice?e.length(op.getOperand(p)):e.viewDim(dest,cs.size());
        auto *outer=b.getInsertionBlock();
        b.create<scf::ForOp>(l,e.index(0),n,e.index(1),ValueRange{},[&](OpBuilder &at,Location loc,Value i,ValueRange){
          OpBuilder::InsertionGuard guard(b);e.enter(at,outer);e.nonnegative.insert(i);
          cs.push_back(slice?e.coordinate(op.getOperand(p),i):i);logical.push_back(i);
          nest(d+1,p+slice);logical.pop_back();cs.pop_back();b.create<scf::YieldOp>(loc);
        });
      };
      nest(0,2);
    };
    statements=[&](Block &block)->LogicalResult{
      for(auto &op:block.without_terminator()){
        auto n=op.getName().getStringRef();
        if(n=="kir.view_store"){publish(op);continue;}
        if(n=="kir.require"){
          APInt c;if(!matchPattern(e.get(op.getOperand(0),{}),m_ConstantInt(&c)) || c.isZero())
            return op.emitError("unproven bound call requirement");continue;
        }
        if(n=="kir.assume_in_bounds")continue;
        if(n=="kir.forall" || (isa<scf::ForOp>(op) && !op.getNumResults())){
          auto scfLoop=dyn_cast<scf::ForOp>(op);
          if(!scfLoop && op.getNumOperands()!=1)return op.emitError("expected a single nested domain");
          Element::Range r=scfLoop?Element::Range{e.get(scfLoop.getLowerBound(),{}),e.get(scfLoop.getUpperBound(),{}),e.get(scfLoop.getStep(),{})}:e.range(op.getOperand(0));
          auto *outer=b.getInsertionBlock();LogicalResult ok=success();
          b.create<scf::ForOp>(l,r.start,r.stop,r.step,ValueRange{},[&](OpBuilder &at,Location loc,Value i,ValueRange){
            OpBuilder::InsertionGuard g(b);e.enter(at,outer);
            auto &inner=op.getRegion(0).front();auto iv=inner.getArgument(0);e.env[iv]={i,{}};
            APInt lb;if(matchPattern(r.start,m_ConstantInt(&lb)) && !lb.isNegative())e.nonnegative.insert(i);
            ok=statements(inner);e.env.erase(iv);b.create<scf::YieldOp>(loc);
          });
          if(failed(ok))return failure();continue;
        }
        if(n=="kir.view_load"){
          auto base=dyn_cast<BlockArgument>(op.getOperand(0));
          if(!base || base.getOwner()!=&fn.front())return op.emitError("expected external input");
          // A deferred load can only be scalarized across stores when its
          // captured view is immutable over this execution.
          if(llvm::any_of(base.getUsers(),[](Operation *use){return use->getName().getStringRef()=="kir.view_store";}))
            return op.emitError("mutable view snapshot requires local storage");
          continue;
        }
        if(!isMemoryEffectFree(&op))return op.emitError("unsupported ordered side effect");
      }
      return success();
    };
    for(auto *op:old){
      auto n=op->getName().getStringRef();
      if(op==loop){if(failed(statements(body)))return failure();}
      else if(n=="kir.require"){APInt c;if(!matchPattern(e.get(op->getOperand(0),{}),m_ConstantInt(&c)) || c.isZero())return op->emitError("unproven bound call requirement");}
      else if(!isMemoryEffectFree(op) && n!="kir.view_load" && n!="kir.assume_in_bounds")return op->emitError("multiple effectful owner domains");
    }
    if(e.invalid)return failure();
    b.create(OperationState(l,dialect+".end"));
    fn->setAttr("kir.domain_arg",b.getI64IntegerAttr(cast<BlockArgument>(bases[0]).getArgNumber()));
    for(auto *op:llvm::reverse(old))op->erase();
    fn->removeAttr("kir.structured");
    IRRewriter rw(fn.getContext());DominanceInfo dom(fn);eliminateCommonSubExpressions(rw,dom,fn);
    return success();
  }
  LogicalResult lower(func::FuncOp fn, Operation *program) {
    flattenState(program);
    SmallVector<Operation *> stores;
    auto signature =
        llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
    if (!signature)
      return fn.emitError() << llvm::toString(signature.takeError());
    auto &args = *signature->getAsArray();
    auto dims = [&](Operation *store) -> const llvm::json::Array & {
      return *args[cast<BlockArgument>(store->getOperand(0)).getArgNumber()]
                  .getAsObject()
                  ->getArray("dims");
    };
    for (auto &op : program->getRegion(0).front().without_terminator()) {
      auto n = op.getName().getStringRef();
      if (n == "kir.view_store")
        stores.push_back(&op);
      else if (n == "kir.view_load") {
        auto base = dyn_cast<BlockArgument>(op.getOperand(0));
        if (!base || args[base.getArgNumber()].getAsObject()->getString(
                         "direction") != "In")
          return op.emitError("panel input must be read-only");
      } else if (n != "kir.require" && !isMemoryEffectFree(&op))
        return op.emitError(
            "panel execution requires pure values and explicit publications");
    }
    if (stores.empty())
      return fn.emitError("panel lacks an output domain");
    auto *domain = *llvm::min_element(stores, [&](Operation *a, Operation *b) {
      return dims(a).size() < dims(b).size();
    });
    unsigned shared = dims(domain).size();
    for (auto *s : stores) {
      auto layout = s->getAttrOfType<StringAttr>("layout").getValue();
      if (!llvm::all_of(layout, [](char ch) { return ch == 'a' || ch == 'i'; }))
        return s->emitError("unsupported output slice");
      if (layout.contains('i'))
        shared = 0;
      unsigned d = 0;
      while (d < shared && dims(s)[d] == dims(domain)[d])
        ++d;
      shared = d;
    }
    if (!shared) {
      auto it = llvm::find_if(stores, [&](Operation *store) {
        return dims(store).size() == 1 && dims(store)[0].getAsInteger() == 1;
      });
      if (it == stores.end())
        return domain->emitError("no shared independent publication axis");
      domain = *it;
    }
    Element e(program, fn, facts ? &*facts : nullptr);
    auto &b = e.b;
    auto l = e.loc;
    OperationState owner(l, dialect + ".owner_space");
    SmallVector<int64_t> axes;
    for (unsigned d = 0; d < std::max(1u, shared); ++d) {
      owner.addOperands(domain->getOperand(0));
      axes.push_back(d);
    }
    owner.addAttribute("axes", b.getDenseI64ArrayAttr(axes));
    owner.addRegion();
    auto &body = b.create(owner)->getRegion(0).emplaceBlock();
    for (auto d : axes)
      body.addArgument(b.getIndexType(), l);
    b.setInsertionPointToStart(&body);
    for (auto &op : program->getRegion(0).front().without_terminator())
      if (op.getName().getStringRef() == "kir.require") {
        Value pred = e.get(op.getOperand(0), {});
        APInt val;
        if (!matchPattern(pred, m_ConstantInt(&val)) || !val.getBoolValue())
          return op.emitError(
              "panel source extents must agree at the bound call");
      }
    for (auto *store : stores) {
      Value dest = store->getOperand(0);
      auto owners = body.getArguments().take_front(shared);
      Coords cs(owners.begin(), owners.end());
      auto layout = store->getAttrOfType<StringAttr>("layout").getValue();
      std::function<void()> publish = [&] {
        if (cs.size() == dims(store).size()) {
          Coords at;
          for (auto [i, x] : llvm::enumerate(cs))
            if (layout[i] == 'a') {
              auto d = dims(store)[i].getAsInteger();
              at.push_back(d && *d == 1 ? e.index(0) : x);
            }
          b.create<memref::StoreOp>(l, e.get(store->getOperand(1), at), dest,
                                    cs);
          return;
        }
        if (layout[cs.size()] == 'i') {
          auto pos = llvm::count(layout.take_front(cs.size()), 'i');
          cs.push_back(e.get(store->getOperand(2 + pos), {}));
          publish();
          cs.pop_back();
          return;
        }
        auto *enclosing = b.getInsertionBlock();
        Value ub = e.viewDim(dest, cs.size());
        b.create<scf::ForOp>(
            l, e.index(0), ub, e.index(1), ValueRange{},
            [&](OpBuilder &nested, Location l, Value i, ValueRange) {
              OpBuilder::InsertionGuard guard(b);
              e.enter(nested, enclosing);
              cs.push_back(i);
              publish();
              cs.pop_back();
              b.create<scf::YieldOp>(l);
            });
      };
      publish();
      if (e.invalid)
        return failure();
    }
    b.create(OperationState(l, dialect + ".end"));
    fn->setAttr("kir.domain_arg",
                b.getI64IntegerAttr(
                    cast<BlockArgument>(domain->getOperand(0)).getArgNumber()));
    program->erase();

    IRRewriter rw(fn.getContext());
    DominanceInfo dom(fn);
    eliminateCommonSubExpressions(rw, dom, fn);
    // A source-order peak or mass is invariant in the subsequent reduction.
    // Hoist read-only subreductions only from nonempty, store-free loops, so
    // a zero-trip loop and a guarded partial panel never speculate a load.
    fn.walk([&](scf::ForOp loop) {
      APInt lb, ub;
      bool nonempty = matchPattern(loop.getLowerBound(), m_ConstantInt(&lb)) &&
                      matchPattern(loop.getUpperBound(), m_ConstantInt(&ub)) &&
                      lb.slt(ub);
      if (!nonempty && matchPattern(loop.getLowerBound(), m_Zero())) {
        // Tile count = min(width, end - outerIV). In the body, outerIV < end.
        if (auto min = loop.getUpperBound().getDefiningOp<arith::MinSIOp>()) {
          APInt width;
          auto sub = min.getRhs().getDefiningOp<arith::SubIOp>();
          auto iv =
              sub ? dyn_cast<BlockArgument>(sub.getRhs()) : BlockArgument();
          auto outer = iv ? dyn_cast<scf::ForOp>(iv.getOwner()->getParentOp())
                          : scf::ForOp();
          nonempty = outer && outer.getInductionVar() == iv &&
                     outer.getUpperBound() == sub.getLhs() &&
                     matchPattern(min.getLhs(), m_ConstantInt(&width)) &&
                     width.isStrictlyPositive();
        }
      }
      bool hasWrites =
          loop.walk([](memref::StoreOp) { return WalkResult::interrupt(); })
              .wasInterrupted();
      moveLoopInvariantCode(
          {&loop.getRegion()},
          [&](Value x, Region *) { return loop.isDefinedOutsideOfLoop(x); },
          [&](Operation *inst, Region *) {
            if (inst->hasTrait<OpTrait::IsTerminator>())
              return false;
            llvm::SetVector<Value> captured;
            getUsedValuesDefinedAbove(inst->getRegions(), captured);
            if (!llvm::all_of(captured, [&](Value x) {
                  return loop.isDefinedOutsideOfLoop(x);
                }))
              return false;
            if (!inst->getNumRegions() && isPure(inst))
              return true;
            if (!nonempty || hasWrites)
              return false;
            return !inst->walk([](Operation *nested) {
                          return isa<memref::LoadOp, scf::ForOp, scf::IfOp,
                                     scf::YieldOp>(nested) ||
                                         isMemoryEffectFree(nested)
                                     ? WalkResult::advance()
                                     : WalkResult::interrupt();
                        })
                        .wasInterrupted();
          },
          [&](Operation *inst, Region *) { inst->moveBefore(loop); });
    });
    dom.invalidate();
    eliminateCommonSubExpressions(rw, dom, fn);
    return success();
  }
  void runOnOperation() final {
    getContext().getOrLoadDialect(dialect);
    getContext().loadDialect<memref::MemRefDialect,scf::SCFDialect,arith::ArithDialect>();
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if(fn->hasAttr("kir.structured")){
        Operation *parallel=nullptr;bool algebra=false;
        for(auto &op:fn.front().without_terminator()){
          if(op.getName().getStringRef()=="kir.forall")parallel=&op;
          if(llvm::is_contained(ArrayRef<StringRef>{"kir.reduce","kir.scan","kir.reduce_by_key","kir.gather","kir.sparse_contract","kir.philox_uniform","kir.random_bits"},op.getName().getStringRef())) algebra=true;
        }
        if(parallel){if(failed(forall(fn,parallel)))return signalPassFailure();continue;}
        if(algebra){
          OpBuilder b(&fn.front().front());OperationState st(fn.getLoc(),dialect+".panel_program");st.addRegion();
          auto *program=b.create(st);auto &body=program->getRegion(0).emplaceBlock();
          body.getOperations().splice(body.end(),fn.front().getOperations(),std::next(program->getIterator()),fn.front().back().getIterator());
          b.setInsertionPointToEnd(&body);b.create(OperationState(fn.getLoc(),dialect+".end"));fn->removeAttr("kir.structured");
        }
      }
      auto *root = &fn.front().front();
      if (root->getName().stripDialect() == "panel_program" &&
          failed(lower(fn, root)))
        return signalPassFailure();
    }
  }
};
} // namespace
void lowerPanelOwners(OpPassManager &pm, StringRef dialect,
                      const CallFacts *facts) {
  pm.addPass(std::make_unique<PanelOwners>(dialect, facts));
}
} // namespace intentdsl::kir
