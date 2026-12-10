#include "OwnerAssembly.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/Support/JSON.h"

namespace intentdsl::kir {
using namespace mlir;
namespace {
// Two independent rectangular nests may share their inner range even when
// their outer extents differ. Interchange that range out of each nest before
// fusion. Only literal inner bounds can move across both outer inductions.
void fuseCommonInnerAxis(Operation *left, Operation *right) {
  auto child = [](Operation *loop) -> Operation * {
    Operation *nested = nullptr;
    for (auto &op : loop->getRegion(0).front().without_terminator()) {
      if (op.getName().getStringRef() == "kir.forall" && !nested)
        nested = &op;
      else if (!isMemoryEffectFree(&op))
        return nullptr;
    }
    return nested;
  };
  auto *a = child(left), *b = child(right);
  if (!a || !b || a->getNumOperands() != 1 || b->getNumOperands() != 1)
    return;
  for (auto [outer, inner] : {std::pair{left, a}, std::pair{right, b}}) {
    DenseSet<Value> loads, stores;
    Value i = outer->getRegion(0).front().getArgument(0);
    Value j = inner->getRegion(0).front().getArgument(0);
    auto projects = [](Value coordinate, Value iv) {
      if (coordinate == iv)
        return true;
      auto *s = coordinate.getDefiningOp();
      if (!s || s->getName().getStringRef() != "kir.map" ||
          s->getAttrOfType<StringAttr>("opcode") != "select" || s->getOperand(2) != iv)
        return false;
      auto *cmp = s->getOperand(0).getDefiningOp();
      if (!cmp || cmp->getName().getStringRef() != "kir.map" ||
          cmp->getAttrOfType<StringAttr>("opcode") != "lt" || cmp->getOperand(0) != iv)
        return false;
      auto *zero = cmp->getOperand(1).getDefiningOp();
      return zero && zero->getName().getStringRef() == "kir.constant" &&
             cast<IntegerAttr>(zero->getAttr("value")).getValue().isZero();
    };
    auto unitRange = [](Operation *loop) {
      auto *r = loop->getOperand(0).getDefiningOp();
      if (!r || r->getName().getStringRef() != "kir.domain")
        return false;
      auto val = [](Value v, int64_t n) {
        auto *c = v.getDefiningOp();
        return c && c->getName().getStringRef() == "kir.constant" &&
               cast<IntegerAttr>(c->getAttr("value")).getInt() == n;
      };
      return val(r->getOperand(0), 0) && val(r->getOperand(2), 1);
    };
    if (!unitRange(outer) || !unitRange(inner) || outer->walk([&](Operation *op) {
          auto n = op->getName().getStringRef();
          if (n == "kir.view_load" || n == "kir.gather")
            loads.insert(op->getOperand(0));
          else if (n == "kir.view_store") {
            stores.insert(op->getOperand(0));
            bool p = false, q = false;
            unsigned slot = 2;
            for (char axis : op->getAttrOfType<StringAttr>("layout").getValue()) {
              if (axis == 'i') {
                p |= projects(op->getOperand(slot), i);
                q |= projects(op->getOperand(slot), j);
              }
              slot += axis == 'i' || axis == 'd';
            }
            if (!p || !q) return WalkResult::interrupt();
          } else if (n != "kir.forall" && !isMemoryEffectFree(op))
            return WalkResult::interrupt();
          return WalkResult::advance();
        }).wasInterrupted() ||
        llvm::any_of(stores, [&](Value v) { return loads.contains(v); }))
      return;
  }
  auto *ar = a->getOperand(0).getDefiningOp(), *br = b->getOperand(0).getDefiningOp();
  if (!ar || !br || ar->getName().getStringRef() != "kir.domain" ||
      br->getName() != ar->getName())
    return;
  for (auto [u, v] : llvm::zip(ar->getOperands(), br->getOperands())) {
    auto *x = u.getDefiningOp(), *y = v.getDefiningOp();
    if (!x || !y || x->getName().getStringRef() != "kir.constant" ||
        x->getName() != y->getName() || x->getAttr("value") != y->getAttr("value"))
      return;
  }
  OpBuilder at(right);
  IRMapping map;
  for (Value operand : ar->getOperands())
    if (!map.contains(operand))
      at.clone(*operand.getDefiningOp(), map);
  Value domain = at.clone(*ar, map)->getResult(0);
  auto common = at.create<Forall>(a->getLoc(), domain);
  Block &shared = common.getBody().emplaceBlock();
  Value iv = shared.addArgument(at.getIndexType(), a->getLoc());
  at.setInsertionPointToEnd(&shared);
  auto *end = at.create<Yield>(a->getLoc(), ValueRange{}).getOperation();
  for (auto [head, member] : {std::pair{left, a}, std::pair{right, b}}) {
    Block &body = member->getRegion(0).front();
    body.getArgument(0).replaceAllUsesWith(iv);
    member->getBlock()->getOperations().splice(member->getIterator(), body.getOperations(),
                                                body.begin(), body.back().getIterator());
    member->erase();
    head->moveBefore(end);
  }
}

} // namespace

// Fuse adjacent independent domains with identical bounds. Shared read-only
// inputs are fine; forwarding a store across owners would require a barrier.
void fuseIndependentDomains(func::FuncOp fn) {
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi) {
    llvm::consumeError(abi.takeError());
    return;
  }
  // Distinct Out views are disjoint by the binding ABI. InOut views may alias.
  if (llvm::any_of(*abi->getAsArray(), [](const llvm::json::Value &desc) {
        return desc.getAsObject()->getString("direction") == "InOut";
      }))
    return;
  Operation *previous = nullptr;
  for (auto &op : llvm::make_early_inc_range(fn.front().without_terminator())) {
    if (op.getName().getStringRef() != "kir.forall") {
      if (!isMemoryEffectFree(&op))
        previous = nullptr;
      continue;
    }
    Operation *prior = previous;
    previous = &op;
    if (!prior)
      continue;
    auto *a = prior->getOperand(0).getDefiningOp();
    auto *b = op.getOperand(0).getDefiningOp();
    auto equal = [](Value a, Value b) {
      if (a == b)
        return true;
      auto *x = a.getDefiningOp(), *y = b.getDefiningOp();
      return x && y && x->getName() == y->getName() &&
             (x->getName().getStringRef() == "kir.constant" ||
              x->getName().getStringRef() == "kir.dim") &&
             x->getAttrDictionary() == y->getAttrDictionary() &&
             x->getOperands() == y->getOperands();
    };
    if (!a || !b || a->getName().getStringRef() != "kir.domain" ||
        b->getName() != a->getName() ||
        !llvm::equal(a->getOperands(), b->getOperands(), equal))
      continue;
    DenseSet<Value> reads, writes;
    auto compatible = [&](Operation *root, bool first) {
      return !root->walk([&](Operation *inst) {
                    auto name = inst->getName().getStringRef();
                    bool store = name == "kir.view_store";
                    if (store || name == "kir.view_load" ||
                        name == "kir.gather") {
                      Value base = inst->getOperand(0);
                      if (first)
                        (store ? writes : reads).insert(base);
                      else if (writes.contains(base) ||
                               (store && reads.contains(base)))
                        return WalkResult::interrupt();
                    } else if (name != "kir.forall" &&
                               !isa<scf::IfOp, scf::ForOp>(inst) &&
                               !isMemoryEffectFree(inst)) {
                      return WalkResult::interrupt();
                    }
                    return WalkResult::advance();
                  })
                  .wasInterrupted();
    };
    if (!compatible(prior, true) || !compatible(&op, false))
      continue;
    Block &src = prior->getRegion(0).front(), &dst = op.getRegion(0).front();
    auto onlyParallel = [](Block &bb) -> Operation * {
      Operation *child = nullptr;
      for (auto &v : bb.without_terminator()) {
        if (v.getName().getStringRef() == "kir.forall" && !child)
          child = &v;
        else if (!isMemoryEffectFree(&v))
          return nullptr;
      }
      return child;
    };
    Operation *left = onlyParallel(src), *right = onlyParallel(dst);
    src.getArgument(0).replaceAllUsesWith(dst.getArgument(0));
    dst.getOperations().splice(dst.begin(), src.getOperations(), src.begin(),
                               src.back().getIterator());
    prior->erase();
    if (left && right)
      fuseCommonInnerAxis(left, right);
  }
}

// For an indirect row publication, different logical owners may choose the
// same row. A full trailing dimension still gives a disjoint physical owner:
// each column traverses the original domain and evaluates its original guards.
Operation *partitionIndirectStore(Operation *loop) {
  if (loop->getNumOperands() != 1)
    return loop;
  Operation *store = nullptr;
  if (loop->walk([&](Operation *op) {
            auto name = op->getName().getStringRef();
            if (name == "kir.view_store" && !store) {
              store = op;
              return WalkResult::advance();
            }
            if (name == "kir.forall" || name == "kir.view_load" ||
                name == "kir.gather" || isa<scf::ForOp, scf::IfOp>(op) ||
                isMemoryEffectFree(op))
              return WalkResult::advance();
            return WalkResult::interrupt();
          })
          .wasInterrupted() ||
      !store)
    return loop;
  Value dest = store->getOperand(0), values = store->getOperand(1);
  auto layout = store->getAttrOfType<StringAttr>("layout").getValue();
  if (layout.size() < 2 || layout.back() != 'a' ||
      !llvm::all_of(layout.drop_back(), [](char k) { return k == 'i'; }) ||
      !isa<RankedTensorType>(values.getType()) ||
      cast<RankedTensorType>(values.getType()).getRank() != 1 || !isa<BlockArgument>(dest) ||
      !isa<func::FuncOp>(dest.getParentBlock()->getParentOp()) ||
      llvm::any_of(dest.getUsers(), [&](Operation *u) {
        return u != store && u->getName().getStringRef() != "kir.dim";
      }))
    return loop;

  auto iv = loop->getRegion(0).front().getArgument(0);
  llvm::SmallVector<Value> work;
  for (Value c : store->getOperands().drop_front(2)) {
    auto *wrap = c.getDefiningOp();
    if (c == iv || (wrap && wrap->getName().getStringRef() == "kir.map" &&
                    wrap->getAttrOfType<StringAttr>("opcode") == "select" &&
                    wrap->getOperand(2) == iv))
      return loop;
    work.push_back(c);
  }
  DenseSet<Value> seen;
  bool indirect = false;
  while (!work.empty() && !indirect) {
    Value v = work.pop_back_val();
    auto *def = v.getDefiningOp();
    if (!def || !seen.insert(v).second)
      continue;
    auto n = def->getName().getStringRef();
    indirect = n == "kir.view_load" || n == "kir.gather";
    if (n == "kir.map")
      llvm::append_range(work, def->getOperands());
  }
  if (!indirect)
    return loop;

  OpBuilder b(loop);
  auto loc = loop->getLoc();
  auto integer = [&](int64_t n) {
    return b.create<Constant>(loc, b.getIndexType(), b.getIndexAttr(n))
        .getResult();
  };
  Value extent = b.create<Extent>(loc, b.getIndexType(), dest,
                                  layout.size() - 1);
  Value lower = integer(0), step = integer(1);
  Value range = b.create<Range>(loc, loop->getOperand(0).getType(), lower,
                                extent, step).getResult();
  auto *columns = b.create<Forall>(loc, range).getOperation();
  auto &body = columns->getRegion(0).emplaceBlock();
  auto col = body.addArgument(b.getIndexType(), loc);
  loop->moveBefore(&body, body.end());
  b.setInsertionPointToEnd(&body);
  b.create<Yield>(loc, ValueRange{});
  b.setInsertionPoint(store);
  Type element = getElementTypeOrSelf(values);
  Value broadcast = b.create<kir::broadcast>(
      loc, RankedTensorType::get({ShapedType::kDynamic}, element),
      ValueRange{values, extent});
  auto slice = b.create<kir::slice>(loc, element, broadcast, ValueRange{col},
                                    b.getStringAttr("i"));
  store->setOperand(1, slice.getResult());
  store->insertOperands(store->getNumOperands(), col);
  store->setAttr("layout", b.getStringAttr(std::string(layout.size(), 'i')));
  return columns;
}
} // namespace intentdsl::kir
