#include "Combine.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "BoundExtent.h"
#include "IntegerMap.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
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
#include <cmath>
#include <map>

namespace intentdsl::kir {
using namespace mlir;
void widenMemberLoops(func::FuncOp, StringRef, const CallFacts *, int64_t);
void fusePrivateReduction(func::FuncOp, Operation &, const CallFacts *);
namespace {
using Coords = SmallVector<Value>;

// Each owner visits rows congruent to its id modulo the owner count.
// Include reads from writable bindings in the proof of independence.
bool disjointCyclicRows(Operation *loop, func::FuncOp fn,
                        const CallFacts *facts) {
  auto named = [](Operation *op, StringRef n) {
    return op && op->getName().getStringRef() == n;
  };
  auto literal = [&](Value v) -> std::optional<int64_t> {
    auto *c = v.getDefiningOp();
    if (named(c, "kir.constant"))
      return c->getAttrOfType<IntegerAttr>("value").getInt();
    return {};
  };
  if (!facts || loop->getNumOperands() != 1)
    return false;
  auto *outer = loop->getOperand(0).getDefiningOp();
  if (!named(outer, "kir.domain") || literal(outer->getOperand(0)) != 0 ||
      literal(outer->getOperand(2)) != 1)
    return false;
  auto count = literal(outer->getOperand(1));
  if (!count || *count <= 1 || !llvm::isPowerOf2_64(*count))
    return false;
  Value owner = loop->getRegion(0).front().getArgument(0);
  auto row = [&](Value v, int64_t extent) {
    auto *s = v.getDefiningOp();
    if (named(s, "kir.map") &&
        s->getAttrOfType<StringAttr>("opcode") == "select") {
      auto *cmp = s->getOperand(0).getDefiningOp();
      v = s->getOperand(2);
      if (!named(cmp, "kir.map") ||
          cmp->getAttrOfType<StringAttr>("opcode") != "lt" ||
          cmp->getOperand(0) != v || literal(cmp->getOperand(1)) != 0)
        return false;
    }
    if (v == owner)
      return *count <= extent;
    auto *coord = v.getDefiningOp();
    if (!named(coord, "kir.coordinate"))
      return false;
    auto *range = coord->getOperand(0).getDefiningOp();
    auto i = dyn_cast<BlockArgument>(coord->getOperand(1));
    auto steps =
        i ? dyn_cast<scf::ForOp>(i.getOwner()->getParentOp()) : scf::ForOp{};
    if (!steps || i != steps.getInductionVar() ||
        literal(steps.getLowerBound()) != 0 || literal(steps.getStep()) != 1 ||
        !named(range, "kir.domain") || range->getOperand(0) != owner ||
        literal(range->getOperand(2)) != count ||
        literal(range->getOperand(1)) != extent || extent < 0)
      return false;
    // domain_size bounds the final partial round. Every visited row is
    // owner + i * count, so different owners remain disjoint in that round.
    auto *size = steps.getUpperBound().getDefiningOp();
    return named(size, "kir.domain_size") &&
           size->getOperand(0) == coord->getOperand(0);
  };
  DenseSet<Value> writes;
  SmallVector<Operation *> accesses;
  if (loop->walk([&](Operation *op) {
            if (named(op, "kir.view_load") || named(op, "kir.view_store")) {
              accesses.push_back(op);
              if (named(op, "kir.view_store"))
                writes.insert(op->getOperand(0));
            } else if (op != loop && !isa<scf::ForOp, scf::IfOp>(op) &&
                       !isMemoryEffectFree(op))
              return WalkResult::interrupt();
            return WalkResult::advance();
          })
          .wasInterrupted())
    return false;
  for (auto *access : accesses) {
    Value view = access->getOperand(0);
    if (!writes.contains(view))
      continue;
    auto arg = dyn_cast<BlockArgument>(view);
    if (!arg || arg.getOwner() != &fn.front() ||
        arg.getArgNumber() >= facts->arguments.size())
      return false;
    auto *desc = facts->arguments[arg.getArgNumber()].getAsObject();
    auto group = desc ? desc->getInteger("alias_group") : std::nullopt;
    if (!group || *group < 0)
      return false;
    for (auto other : fn.getArguments()) {
      if (other == view || !isa<MemRefType>(other.getType()))
        continue;
      if (other.getArgNumber() >= facts->arguments.size())
        return false;
      auto *d = facts->arguments[other.getArgNumber()].getAsObject();
      auto g = d ? d->getInteger("alias_group") : std::nullopt;
      if (!g || *g < 0 || g == group)
        return false;
    }
    auto sh = desc->getArray("shape"), st = desc->getArray("strides");
    auto layout = access->getAttrOfType<StringAttr>("layout");
    if (!sh || !st || sh->size() != 2 || st->size() != 2 || !layout ||
        !llvm::is_contained(ArrayRef<StringRef>{"id", "ia", "ii"},
                            layout.getValue()) ||
        (*st)[1].getAsInteger() != 1 || !(*sh)[1].getAsInteger() ||
        (*st)[0].getAsInteger().value_or(-1) < *(*sh)[1].getAsInteger() ||
        !row(access->getOperand(named(access, "kir.view_store") ? 2 : 1),
             (*sh)[0].getAsInteger().value_or(-1)))
      return false;
  }
  return !writes.empty();
}

// Interchange a pointwise carried vector with a full trailing-axis store.
// The sole carried use is pointwise and no intervening effect may observe
// either evaluation. The Out binding is disjoint from every input read.
bool independentMemberCarry(scf::ForOp loop, func::FuncOp fn) {
  if (!loop || loop.getNumResults() != 1 || !loop.getResult(0).hasOneUse())
    return false;
  auto tensor = dyn_cast<RankedTensorType>(loop.getResult(0).getType());
  auto *store = *loop.getResult(0).getUsers().begin();
  if (!tensor || tensor.getRank() != 1 || !tensor.getElementType().isF32() ||
      store->getName().getStringRef() != "kir.view_store" ||
      store->getBlock() != loop->getBlock() || !loop->isBeforeInBlock(store) ||
      store->getOperand(1) != loop.getResult(0) ||
      !store->getAttrOfType<StringAttr>("layout").getValue().ends_with("a"))
    return false;
  Value state = loop.getRegionIterArgs().front();
  auto *update = loop.getBody()->getTerminator()->getOperand(0).getDefiningOp();
  if (!state.hasOneUse() || !update || update->getNumOperands() != 2 ||
      update->getName().getStringRef() != "kir.map" ||
      update->getAttrOfType<StringAttr>("opcode") != "add" ||
      update->getOperand(0) != state)
    return false;
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi) {
    llvm::consumeError(abi.takeError());
    return false;
  }
  auto direction = [&](Value v, StringRef expected) {
    auto arg = dyn_cast<BlockArgument>(v);
    return arg && arg.getOwner() == &fn.front() &&
           (*abi->getAsArray())[arg.getArgNumber()].getAsObject()->getString("direction") == expected;
  };
  if (!direction(store->getOperand(0), "Out") ||
      !llvm::all_of(llvm::make_range(std::next(loop->getIterator()), store->getIterator()),
                    [](Operation &v) { return isMemoryEffectFree(&v); }))
    return false;
  return !loop.walk([&](Operation *v) {
    if (v == loop || isMemoryEffectFree(v))
      return WalkResult::advance();
    return v->getName().getStringRef() == "kir.view_load" && direction(v->getOperand(0), "In")
               ? WalkResult::advance() : WalkResult::interrupt();
  }).wasInterrupted();
}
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
  OperationState state(a->getLoc(), "kir.forall");
  state.addOperands(domain);
  state.addRegion();
  Block &shared = at.create(state)->getRegion(0).emplaceBlock();
  Value iv = shared.addArgument(at.getIndexType(), a->getLoc());
  at.setInsertionPointToEnd(&shared);
  auto *end = at.create(OperationState(a->getLoc(), "kir.yield"));
  for (auto [head, member] : {std::pair{left, a}, std::pair{right, b}}) {
    Block &body = member->getRegion(0).front();
    body.getArgument(0).replaceAllUsesWith(iv);
    member->getBlock()->getOperations().splice(member->getIterator(), body.getOperations(),
                                                body.begin(), body.back().getIterator());
    member->erase();
    head->moveBefore(end);
  }
}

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
int rank(Value v) {
  auto t = dyn_cast<RankedTensorType>(v.getType());
  return t ? t.getRank() : 0;
}
Value readView(Operation *op) {
  if (auto load = dyn_cast<memref::LoadOp>(op))
    return load.getMemref();
  if (op->getName().stripDialect() == "slice_read")
    return op->getOperand(0);
  return {};
}

// A chain ending in a scalar store is evaluated completely before that
// store. Its input slice can be read on demand if no other mutation crosses
// the chain. A tensor store can interleave individual reads and writes.
// A pointwise update of an injective slice reads each old element before
// overwriting that same element. Other views and remapped reads need a snapshot.
bool samePointwiseSlice(Operation &load, Operation &store, const CallFacts *facts) {
  if (!facts || load.getName().getStringRef() != "kir.view_load" ||
      load.getOperand(0) != store.getOperand(0))
    return false;
  auto layout = load.getAttrOfType<StringAttr>("layout");
  if (!layout || store.getAttr("layout") != layout ||
      layout.getValue().count('a') != 1 ||
      layout.getValue().find_first_not_of("ia") != StringRef::npos)
    return false;
  auto arg = dyn_cast<BlockArgument>(load.getOperand(0));
  if (!arg || arg.getArgNumber() >= facts->arguments.size())
    return false;
  auto *desc = facts->arguments[arg.getArgNumber()].getAsObject();
  auto *strides = desc ? desc->getArray("strides") : nullptr;
  size_t axis = layout.getValue().find('a');
  if (!strides || axis >= strides->size() || !(*strides)[axis].getAsInteger().value_or(0))
    return false;
  auto equal = [&](auto &self, Value a, Value b) -> bool {
    if (a == b) return true;
    auto *x = a.getDefiningOp(), *y = b.getDefiningOp();
    if (!x || !y || x->getNumResults() != 1 || y->getNumResults() != 1 ||
        x->getNumRegions() || y->getNumRegions() ||
        !isPure(x) || !isPure(y)) return false;
    return OperationEquivalence::isEquivalentTo(x, y,
        [&](Value l, Value r) { return success(self(self, l, r)); },
        nullptr, OperationEquivalence::IgnoreLocations);
  };
  auto reads = load.getOperands().drop_front(), writes = store.getOperands().drop_front(2);
  return llvm::equal(reads, writes, [&](Value a, Value b) { return equal(equal, a, b); });
}

bool consumedBeforeStore(Operation &load, const CallFacts *facts) {
  bool pointwise = true;
  DenseSet<Operation *> seen;
  SmallVector<Operation *> queue{&load};
  Operation *store = nullptr;
  while (!queue.empty()) {
    auto *op = queue.pop_back_val();
    for (auto *use : op->getUsers()) {
      if (use->getBlock() != load.getBlock()) return false;
      if (!seen.insert(use).second) continue;
      if (use->getName().getStringRef() == "kir.view_store") {
        if (store && store != use)
          return false;
        store = use;
      } else if (isMemoryEffectFree(use) && !use->hasTrait<OpTrait::IsTerminator>()) {
        pointwise &= use->getName().getStringRef() == "kir.map";
        queue.push_back(use);
      } else
        return false;
    }
  }
  if (!store || (isa<ShapedType>(store->getOperand(1).getType()) &&
                 !(pointwise && samePointwiseSlice(load, *store, facts))))
    return false;
  for (auto it = std::next(load.getIterator()); &*it != store; ++it) {
    auto name = it->getName().getStringRef();
    if (name != "kir.view_load" && name != "kir.gather" && !isMemoryEffectFree(&*it))
      return false;
  }
  return true;
}

// Parallelize the bucket axis of a pointwise keyed epilogue. An InOut
// epilogue is legal when each lane reads only its own previous element and
// no input aliases its publication.
bool independentBuckets(func::FuncOp fn, Operation &store, const CallFacts *facts) {
  auto layout = store.getAttrOfType<StringAttr>("layout").getValue();
  if (!facts || layout.count('a') != 1 || layout.find_first_not_of("ia") != StringRef::npos)
    return false;
  Value dst = store.getOperand(0);
  auto group = [&](Value v) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &fn.front() || arg.getArgNumber() >= facts->arguments.size())
      return {};
    auto *desc = facts->arguments[arg.getArgNumber()].getAsObject();
    return desc ? desc->getInteger("alias_group") : std::nullopt;
  };
  auto id = group(dst);
  if (!id || *id < 0)
    return false;
  for (auto arg : fn.getArguments()) {
    if (arg == dst || !isa<MemRefType>(arg.getType())) continue;
    auto other = group(arg);
    if (!other || *other < 0 || other == id) return false;
  }
  auto *desc = facts->arguments[cast<BlockArgument>(dst).getArgNumber()].getAsObject();
  auto strides = desc->getArray("strides"), shape = facts->shapeOf(dst);
  if (!strides || !shape || strides->size() != layout.size() || shape->size() != layout.size())
    return false;
  SmallVector<std::pair<int64_t, int64_t>> ordered;
  for (auto [s, n] : llvm::zip(*strides, *shape)) {
    auto stride = s.getAsInteger(), extent = n.getAsInteger();
    if (!stride || !extent || *extent <= 0) return false;
    if (*extent > 1) ordered.emplace_back(*stride, *extent);
  }
  llvm::sort(ordered);
  int64_t span = 1;
  for (auto [stride, extent] : ordered) {
    int64_t delta;
    if (stride < span || __builtin_mul_overflow(stride, extent - 1, &delta) ||
        __builtin_add_overflow(span, delta, &span)) return false;
  }
  return llvm::all_of(dst.getUsers(), [&](Operation *use) {
    return use == &store || use->getName().getStringRef() == "kir.dim" ||
           (samePointwiseSlice(*use, store, facts) && consumedBeforeStore(*use, facts));
  });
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
      rank(values) != 1 || !isa<BlockArgument>(dest) ||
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
    OperationState s(loc, "kir.constant");
    s.addTypes(b.getIndexType());
    s.addAttribute("value", b.getIndexAttr(n));
    return b.create(s)->getResult(0);
  };
  OperationState dim(loc, "kir.dim");
  dim.addTypes(b.getIndexType());
  dim.addOperands(dest);
  dim.addAttribute("axis", b.getI64IntegerAttr(layout.size() - 1));
  Value extent = b.create(dim)->getResult(0);
  OperationState range(loc, "kir.domain");
  range.addOperands({integer(0), extent, integer(1)});
  range.addTypes(loop->getOperand(0).getType());
  OperationState owner(loc, "kir.forall");
  owner.addOperands(b.create(range)->getResult(0));
  owner.addRegion();
  auto *columns = b.create(owner);
  auto &body = columns->getRegion(0).emplaceBlock();
  auto col = body.addArgument(b.getIndexType(), loc);
  loop->moveBefore(&body, body.end());
  b.setInsertionPointToEnd(&body);
  b.create(OperationState(loc, "kir.yield"));
  b.setInsertionPoint(store);
  OperationState broadcast(loc, "kir.broadcast");
  broadcast.addOperands({values, extent});
  broadcast.addTypes(RankedTensorType::get({ShapedType::kDynamic},
                                           getElementTypeOrSelf(values)));
  OperationState slice(loc, "kir.slice");
  slice.addOperands({b.create(broadcast)->getResult(0), col});
  slice.addTypes(getElementTypeOrSelf(values));
  slice.addAttribute("layout", b.getStringAttr("i"));
  store->setOperand(1, b.create(slice)->getResult(0));
  store->insertOperands(store->getNumOperands(), col);
  store->setAttr("layout", b.getStringAttr(std::string(layout.size(), 'i')));
  return columns;
}
// A short traversal over a fixed set of private slots can address each
// register statically. Unroll only when every memory effect is such an access
// and the induction selects the slot. Carries and conditional writes retain
// their source order.
void promoteSlotLoops(func::FuncOp fn) {
  SmallVector<scf::ForOp> loops;
  fn.walk([&](scf::ForOp loop) { loops.push_back(loop); });
  auto constant = [](Value v) -> std::optional<int64_t> {
    auto *op = v.getDefiningOp();
    auto a = op && op->getName().getStringRef() == "kir.constant"
                 ? op->getAttrOfType<IntegerAttr>("value") : IntegerAttr{};
    return a ? std::optional<int64_t>(a.getInt()) : std::nullopt;
  };
  for (auto loop : loops) {
    auto n = constant(loop.getUpperBound());
    if (!n || *n < 2 || *n > 16 || constant(loop.getLowerBound()) != 0 ||
        constant(loop.getStep()) != 1) continue;
    bool written = false;
    Value iv = loop.getInductionVar();
    auto *body = loop.getBody();
    unsigned ops = 0;
    if (loop.walk([&](Operation *op) {
          if (++ops > 64) return WalkResult::interrupt();
          if (op == loop || isa<scf::IfOp>(op)) return WalkResult::advance();
          StringRef name = op->getName().getStringRef();
          bool store = name == "kir.buffer_store";
          if (store || name == "kir.buffer_load") {
            auto *buf = op->getOperand(0).getDefiningOp();
            if (!buf || buf->getName().getStringRef() != "kir.buffer" || buf->getNumOperands() != 1 ||
                constant(buf->getOperand(0)) != n || op->getAttrOfType<StringAttr>("layout") != "i")
              return WalkResult::interrupt();
            Value index = op->getOperands().back();
            if (index != iv) {
              auto *s = index.getDefiningOp();
              if (!s || s->getName().getStringRef() != "kir.map" ||
                  s->getAttrOfType<StringAttr>("opcode") != "select" || s->getOperand(2) != iv)
                return WalkResult::interrupt();
            }
            written |= store;
            return WalkResult::advance();
          }
          return !op->getNumRegions() && isMemoryEffectFree(op) ? WalkResult::advance()
                                                                 : WalkResult::interrupt();
        }).wasInterrupted() || !written)
      continue;
    OpBuilder b(loop);
    SmallVector<Value> state(loop.getInitArgs());
    for (int64_t pos = 0; pos < *n; ++pos) {
      OperationState index(loop.getLoc(), "kir.constant");
      index.addTypes(iv.getType());
      index.addAttribute("value", b.getIndexAttr(pos));
      IRMapping map;
      map.map(iv, b.create(index)->getResult(0));
      map.map(loop.getRegionIterArgs(), state);
      for (Operation &op : body->without_terminator()) b.clone(op, map);
      state.clear();
      for (Value v : body->getTerminator()->getOperands()) state.push_back(map.lookupOrDefault(v));
    }
    loop.replaceAllUsesWith(state);
    loop.erase();
  }
}

// Flatten structural loop state into SSA iteration arguments. Keeping field
// names on the temporary pack makes the order independent of record layout.
void flattenState(Operation *program) {
  program->walk([](Operation *op) {
    if (op->getName().getStringRef() != "kir.reduce" ||
        op->getAttrOfType<IntegerAttr>("axis").getInt() != 0)
      return;
    auto *input = op->getOperand(0).getDefiningOp();
    auto *init = op->getOperand(1).getDefiningOp();
    if (!input || !init || input->getName().getStringRef() != "kir.pack" ||
        init->getName().getStringRef() != "kir.pack" ||
        input->getNumOperands() == 0 ||
        !llvm::all_of(input->getOperands(),
                      [](Value v) { return rank(v) == 1; }) ||
        !llvm::all_of(init->getOperands(), [](Value v) {
          return v.getType().isIntOrIndexOrFloat();
        }))
      return;
    OpBuilder b(op);
    Location l = op->getLoc();
    auto lower = b.create<arith::ConstantIndexOp>(l, 0),
         step = b.create<arith::ConstantIndexOp>(l, 1);
    auto upper = b.create<tensor::DimOp>(l, input->getOperand(0), lower);
    auto combine =
        [&](OpBuilder &at, Value i, Value carry) {
          OperationState st(l, "kir.pack");
          st.addTypes(carry.getType());
          st.addAttributes(input->getAttrs());
          for (Value v : input->getOperands())
            st.addOperands(
                at.create<tensor::ExtractOp>(l, v, ValueRange{i}).getResult());
          auto &bb = op->getRegion(0).front();
          IRMapping map;
          map.map(bb.getArgument(0), carry);
          map.map(bb.getArgument(1), at.create(st)->getResult(0));
          for (auto &nested : bb.without_terminator())
            at.clone(nested, map);
          return map.lookupOrDefault(bb.back().getOperand(0));
        };
    // Seed a nonempty aggregate reduction at its first actual coordinate.
    // This exposes identity comparisons to folding (including argmin/max
    // sentinels) without assuming the author's initial tuple is an identity.
    Value start = lower, seed = op->getOperand(1);
    if (cast<RankedTensorType>(input->getOperand(0).getType()).getDimSize(0) >
            0 &&
        llvm::any_of(init->getOperands(),
                     [](Value v) { return v.getType().isIndex(); })) {
      seed = combine(b, lower, seed);
      start = step;
    }
    auto loop = b.create<scf::ForOp>(
        l, start, upper, step, ValueRange{seed},
        [&](OpBuilder &at, Location l, Value i, ValueRange carry) {
          at.create<scf::YieldOp>(l, combine(at, i, carry.front()));
        });
    op->replaceAllUsesWith(loop);
    op->erase();
  });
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
  StringRef dialect;
  int64_t residentMembers;
  bool invalid = false;
  struct Binding {
    Value scalar;
    Coords coords;
  };
  DenseMap<Value, Binding> env;
  struct PublishedRow { Value view, owner; };
  DenseMap<Value, PublishedRow> published;
  // Projected tuple/record members at the current scalar iteration. Keys use
  // the source field identity, independent of dictionary ordering.
  DenseMap<std::pair<Value, Attribute>, Value> projected;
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
  Element(Operation *root, func::FuncOp fn, const CallFacts *facts,
          StringRef dialect, int64_t residentMembers = 0)
      : b(root), loc(root->getLoc()), fn(fn), facts(facts), dialect(dialect),
        residentMembers(residentMembers) {}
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
    if (auto it = locals.find(base); it != locals.end())
      return index(it->second.shape[axis]);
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
    if (auto lower = minimumTileLength(size, facts); lower && *lower > 1)
      return b.create<arith::ConstantIntOp>(loc, 0, 1);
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
  DenseSet<Operation *> memberCarries;
  DenseMap<Operation *, Value> carriedPublications;

  // Keep a bounded one-axis recurrence in registers, including when each
  // iteration publishes a scalar derived from the updated state. Scalarize
  // only the surrounding coordinates. The time dependence remains scf.for.
  bool vectorCarry(scf::ForOp loop) {
    if (!loop || dialect != "block" || !residentMembers ||
        fn->hasAttr("kir.strict_numerics") || loop.getNumResults() != 1 ||
        !loop.getResult(0).hasOneUse())
      return false;
    auto *store = *loop.getResult(0).getUsers().begin();
    auto *full = loop.getInitArgs().front().getDefiningOp();
    if (!full || full->getName().getStringRef() != "kir.full" ||
        full->getNumOperands() != 2 || store->getName().getStringRef() != "kir.view_store" ||
        store->getBlock() != loop->getBlock() || store->getOperand(1) != loop.getResult(0))
      return false;
    auto finalLayout = store->getAttrOfType<StringAttr>("layout").getValue();
    if (finalLayout.count('a') != 1 || finalLayout.find_first_not_of("ia") != StringRef::npos)
      return false;
    auto axis = finalLayout.find('a');
    Value dst = store->getOperand(0);
    auto n = boundExtent(dst, axis, facts);
    if (!n || *n < 2 || *n > residentMembers ||
        !cast<MemRefType>(dst.getType()).getElementType().isF32() ||
        !matchesExtent(full->getOperand(1), dst, axis, facts) ||
        !full->getOperand(0).getType().isF32())
      return false;

    auto &src = *loop.getBody();
    DenseSet<Value> vectors{loop.getRegionIterArgs().front()};
    bool publishes = false;
    for (Operation &op : src.without_terminator()) {
      StringRef name = op.getName().getStringRef();
      if (name == "kir.view_store") {
        if (op.getAttrOfType<StringAttr>("layout").getValue().find_first_not_of("i") != StringRef::npos ||
            rank(op.getOperand(1)) != 0 ||
            op.getOperand(1).getType() != cast<MemRefType>(op.getOperand(0).getType()).getElementType())
          return false;
        publishes = true;
        continue;
      }
      if (op.getNumResults() != 1)
        return false;
      Value v = op.getResult(0);
      if (name == "kir.reduce") {
        auto &merge = op.getRegion(0).front();
        auto *add = binaryCombine(merge, "add");
        auto *init = op.getOperand(1).getDefiningOp();
        auto zero = init ? init->getAttrOfType<FloatAttr>("value") : FloatAttr{};
        if (!vectors.contains(op.getOperand(0)) || !v.getType().isF32() ||
            !zero || !zero.getValue().isPosZero() || !add ||
            add->hasAttr("denormal-fp-math") ||
            (add->hasAttr("fastmath") && !hasFastMath(add, arith::FastMathFlags::reassoc)))
          return false;
      } else if (rank(v) == 0) {
        if (!v.getType().isIntOrIndexOrFloat() || op.getNumRegions() ||
            !llvm::is_contained(ArrayRef<StringRef>{"kir.constant", "kir.dim", "kir.map", "kir.view_load"}, name) ||
            llvm::any_of(op.getOperands(), [&](Value x) { return vectors.contains(x); }))
          return false;
      } else if (name == "kir.view_load") {
        auto layout = op.getAttrOfType<StringAttr>("layout").getValue();
        if (layout.count('a') != 1 || layout.find_first_not_of("ia") != StringRef::npos ||
            boundExtent(op.getOperand(0), layout.find('a'), facts) != n)
          return false;
        vectors.insert(v);
      } else if (name == "kir.map") {
        auto code = op.getAttrOfType<StringAttr>("opcode").getValue();
        auto elt = getElementTypeOrSelf(v);
        if (!(elt.isF32() || elt.isF16() || elt.isBF16()) || op.hasAttr("saturate") ||
            (code != "cast" && (!elt.isF32() || llvm::any_of(op.getOperands(),
               [&](Value x) { return getElementTypeOrSelf(x) != elt; }))) ||
            !llvm::is_contained(ArrayRef<StringRef>{"cast","add","sub","mul"}, code) ||
            llvm::any_of(op.getOperands(), [&](Value x) {
              return !(getElementTypeOrSelf(x).isF32() || getElementTypeOrSelf(x).isF16() ||
                       getElementTypeOrSelf(x).isBF16()) ||
                     (rank(x) && !vectors.contains(x));
            }))
          return false;
        vectors.insert(v);
      } else {
        return false;
      }
    }
    if (!publishes || !vectors.contains(src.back().getOperand(0)))
      return false;
    auto vectorType = [](Type t) {
      return RankedTensorType::get({ShapedType::kDynamic}, t);
    };
    auto make = [&](StringRef name, ValueRange args, Type type, unsigned d) {
      OperationState s(loop.getLoc(), ("block." + name).str());
      s.addOperands(args);
      s.addTypes(type);
      s.addAttribute("axis", b.getI64IntegerAttr(d));
      return b.create(s)->getResult(0);
    };
    auto splat = [&](Value x) {
      return make("lane_splat", {x, dst}, vectorType(x.getType()), axis);
    };
    Value init = splat(get(full->getOperand(0), {}));
    auto *outer = b.getInsertionBlock();
    auto carried = b.create<scf::ForOp>(
        loop.getLoc(), get(loop.getLowerBound(), {}), get(loop.getUpperBound(), {}),
        get(loop.getStep(), {}), init,
        [&](OpBuilder &at, Location l, Value i, ValueRange state) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, outer);
          env[loop.getInductionVar()] = {i, {}};
          APInt lower;
          if (matchPattern(get(loop.getLowerBound(), {}), m_ConstantInt(&lower)) &&
              !lower.isNegative())
            nonnegative.insert(i);
          DenseMap<Value, Value> values;
          values[loop.getRegionIterArgs().front()] = state.front();
          for (Operation &op : src.without_terminator()) {
            StringRef name = op.getName().getStringRef();
            if (name == "kir.view_store") {
              Coords ij;
              for (auto x : op.getOperands().drop_front(2))
                ij.push_back(get(x, {}));
              b.create<memref::StoreOp>(op.getLoc(), get(op.getOperand(1), {}),
                                        op.getOperand(0), ij);
              continue;
            }
            Value v = op.getResult(0);
            if (name == "kir.reduce") {
              OperationState s(op.getLoc(), "block.lane_sum");
              s.addOperands(values.lookup(op.getOperand(0)));
              s.addTypes(v.getType());
              auto *sum = b.create(s);
              auto *combine = op.getRegion(0).front().back().getOperand(0).getDefiningOp();
              setFastMathFlags(sum, getFastMathFlags(combine) | arith::FastMathFlags::reassoc);
              env[v] = {sum->getResult(0), {}};
            } else if (!rank(v)) {
              // Read in source order even if there is a subsequent store.
              env[v] = {get(v, {}), {}};
            } else if (name == "kir.view_load") {
              Coords args{op.getOperand(0)};
              for (auto x : op.getOperands().drop_front())
                args.push_back(get(x, {}));
              values[v] = make("slice_read", args, vectorType(getElementTypeOrSelf(v)),
                               op.getAttrOfType<StringAttr>("layout").getValue().find('a'));
            } else {
              Coords args;
              for (auto x : op.getOperands())
                args.push_back(rank(x) ? values.lookup(x) : splat(get(x, {})));
              auto code = op.getAttrOfType<StringAttr>("opcode").getValue();
              auto out = vectorType(getElementTypeOrSelf(v));
              if (code == "cast") {
                Value x = args.front();
                if (x.getType() != out) {
                  if (!getElementTypeOrSelf(x).isF32())
                    x = b.create<arith::ExtFOp>(op.getLoc(), vectorType(b.getF32Type()), x);
                  if (x.getType() != out)
                    x = b.create<arith::TruncFOp>(op.getLoc(), out, x);
                }
                values[v] = x;
              } else {
                auto name = code == "add" ? "arith.addf" :
                            code == "sub" ? "arith.subf" : "arith.mulf";
                OperationState s(op.getLoc(), name);
                s.addOperands(args);
                s.addTypes(out);
                for (StringRef key : {"fastmath", "denormal-fp-math"})
                  if (auto attr = op.getAttr(key))
                    s.addAttribute(key, attr);
                values[v] = b.create(s)->getResult(0);
              }
            }
          }
          b.create<scf::YieldOp>(l, values.lookup(src.back().getOperand(0)));
          env.erase(loop.getInductionVar());
          for (auto &op : src.without_terminator())
            for (auto result : op.getResults())
              env.erase(result);
        });
    carriedPublications[store] = carried.getResult(0);
    return true;
  }
  // SSA slots for owner-private buffers; loop and conditional yields carry
  // their contents alongside the source program's explicit state.
  struct Local {
    SmallVector<int64_t> shape;
    Coords slots;
    Value storage;
  };
  Value privateRead(Value storage, Value at) {
    OperationState s(loc, "cpu.buffer_load");
    s.addOperands({storage, at});
    s.addTypes(getElementTypeOrSelf(storage));
    return b.create(s)->getResult(0);
  }
  void privateWrite(Value storage, Value at, Value value) {
    OperationState s(loc, "cpu.buffer_store");
    s.addOperands({value, storage, at});
    b.create(s);
  }
  Value allocatePrivate(Block &owner, int64_t count, Type element, Value init) {
    Value storage;
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&owner);
      storage = b.create<memref::AllocaOp>(loc, MemRefType::get({count}, element));
    }
    auto fill = b.create<scf::ForOp>(loc, index(0), index(count), index(1));
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(fill.getBody());
    privateWrite(storage, fill.getInductionVar(), init);
    return storage;
  }

  // A final tensor read observes the last writer. Earlier scalar reads are
  // captured on the spot. Overlapping tensor snapshots retain the SSA path.
  static bool canBufferize(Value buf) {
    Block *scope = buf.getDefiningOp()->getBlock();
    SmallVector<Operation *> writes, reads;
    for (Operation *user : buf.getUsers()) {
      auto name = user->getName().getStringRef();
      if (name == "kir.buffer_store") {
        auto layout = user->getAttrOfType<StringAttr>("layout").getValue();
        if (layout.empty() || layout.find_first_not_of('i') != StringRef::npos)
          return false;
        writes.push_back(scope->findAncestorOpInBlock(*user));
      } else if (name == "kir.buffer_load") {
        if (rank(user->getResult(0))) {
          if (user->getBlock() != scope)
            return false;
          reads.push_back(user);
        }
      } else
        return false;
    }
    return !writes.empty() && llvm::all_of(writes, [&](Operation *store) {
      return store && llvm::all_of(reads, [&](Operation *read) {
        return store->isBeforeInBlock(read);
      });
    });
  }
  static bool nativePrivateElement(Type t) {
    return t.isF16() || t.isBF16() || t.isF32() || t.isF64() ||
           t.isInteger(8) || t.isInteger(16) || t.isInteger(32) || t.isInteger(64);
  }

  // A dense elementwise epilogue consumes every bucket. Visit the inputs
  // once and keep each bucket's accumulator in its original dtype and order.
  bool materializeKeys(Operation &op, Block &owner) {
    Value result = op.getResult(0), keys = op.getOperand(0);
    Type elem = getElementTypeOrSelf(result);
    if (dialect != "cpu" || rank(keys) != 1 || !nativePrivateElement(elem) ||
        result.use_empty() || !llvm::all_of(result.getUsers(), [](Operation *u) {
          return u->getName().getStringRef() == "kir.map";
        }))
      return false;
    Value size = get(op.getOperand(2), {});
    auto bins = getConstantIntValue(size);
    if (!bins || *bins <= 0 || *bins > 4096)
      return false;
    Value storage = allocatePrivate(owner, *bins, elem, get(op.getOperand(4), {}));
    auto *outer = b.getInsertionBlock();
    b.create<scf::ForOp>(loc, index(0), extent(keys, 0), index(1), ValueRange{},
        [&](OpBuilder &at, Location l, Value i, ValueRange) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, outer);
          Value key = get(keys, {i});
          if (!key.getType().isIndex())
            key = b.create<arith::IndexCastOp>(l, b.getIndexType(), key);
          Value valid = b.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult, key, size);
          Value mask = op.getOperand(3);
          valid = b.createOrFold<arith::AndIOp>(l, valid, get(mask, broadcast(mask, {i})));
          auto branch = b.create<scf::IfOp>(l, valid, false);
          {
            OpBuilder::InsertionGuard nested(b);
            parent[branch.thenBlock()] = b.getInsertionBlock();
            b.setInsertionPoint(branch.thenYield());
            Block &combine = op.getRegion(0).front();
            Value source = op.getOperand(1);
            env[combine.getArgument(0)] = {privateRead(storage, key), {}};
            env[combine.getArgument(1)] = {get(source, broadcast(source, {i})), {}};
            privateWrite(storage, key, get(combine.getTerminator()->getOperand(0), {}));
            for (Value arg : combine.getArguments())
              env.erase(arg);
          }
          b.create<scf::YieldOp>(l);
        });
    tensors[result] = Local{{*bins}, {}, storage};
    return true;
  }
  llvm::MapVector<Value, Local> locals;
  DenseMap<Value, Local> snapshots;
  DenseMap<Value, Local> tensors;
  // Preserve a computed vector at its defining iteration when a nested
  // parallel loop consumes it repeatedly. Shape-only operations continue
  // to project coordinates without allocating another copy.
  bool packLoopInput(Operation &op, Block &owner, ArrayRef<Operation *> distributed) {
    if (dialect != "cpu" || op.getNumResults() != 1 ||
        (op.getName().getStringRef() != "kir.map" &&
         op.getName().getStringRef() != "kir.reduce"))
      return false;
    Value result = op.getResult(0);
    auto ty = dyn_cast<RankedTensorType>(result.getType());
    if (!ty || ty.getRank() != 1 || !ty.hasStaticShape() ||
        ty.getDimSize(0) < 2 || ty.getDimSize(0) > residentMembers ||
        !nativePrivateElement(ty.getElementType()))
      return false;
    bool repeated = llvm::any_of(result.getUsers(), [&](Operation *user) {
      auto *nested = op.getBlock()->findAncestorOpInBlock(*user);
      return nested && nested->getName().getStringRef() == "kir.forall" &&
             !llvm::is_contained(distributed, nested);
    });
    if (!repeated)
      return false;
    Value storage;
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&owner);
      storage = b.create<memref::AllocaOp>(loc, MemRefType::get(ty.getShape(), ty.getElementType()));
    }
    auto *outer = b.getInsertionBlock();
    b.create<scf::ForOp>(loc, index(0), index(ty.getDimSize(0)), index(1), ValueRange{},
        [&](OpBuilder &at, Location l, Value i, ValueRange) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, outer);
          privateWrite(storage, i, get(result, {i}));
          b.create<scf::YieldOp>(l);
        });
    tensors[result] = Local{{ty.getDimSize(0)}, {}, storage};
    return true;
  }
  Coords elementCoords(const Local &t, int64_t flat) {
    Coords at;
    for (auto size : llvm::reverse(t.shape)) {
      at.push_back(index(flat % size));
      flat /= size;
    }
    std::reverse(at.begin(), at.end());
    return at;
  }
  // Interchange pointwise slice publications and their member loop when
  // separate lanes cannot observe one another's writes. Materialize all
  // values of a lane before publishing any of them, retaining lexical
  // snapshots without building a register array and a dynamic select chain.
  bool publishPointwiseSlices(Block &block) {
    bool canProjectMembers = dialect == "cpu" ||
                             (dialect == "block" && residentMembers);
    if (!canProjectMembers || !facts ||
        block.getParentOp()->getName().getStringRef() != "kir.forall")
      return false;
    SmallVector<Operation *> stores, reads;
    for (auto &op : block.without_terminator()) {
      auto name = op.getName().getStringRef();
      if (name == "kir.view_store") {
        stores.push_back(&op);
      } else if (name == "kir.view_load") {
        if (!stores.empty()) return false;
        reads.push_back(&op);
      } else if (name != "kir.map" && name != "kir.constant" &&
                 name != "kir.dim" && name != "kir.slice_domain" && name != "kir.domain") {
        return false;
      }
    }
    if (stores.size() < 2 || reads.empty()) return false;
    Value dst = stores.front()->getOperand(0);
    auto binding = dyn_cast<BlockArgument>(dst);
    if (!binding || binding.getOwner() != &fn.front() ||
        binding.getArgNumber() >= facts->arguments.size()) return false;
    auto *desc = facts->arguments[binding.getArgNumber()].getAsObject();
    auto *strides = desc ? desc->getArray("strides") : nullptr;
    if (!strides || strides->empty() || !strides->back().getAsInteger().value_or(0))
      return false;
    DenseSet<int64_t> groups;
    for (auto arg : fn.getArguments()) {
      if (!isa<MemRefType>(arg.getType())) continue;
      if (arg.getArgNumber() >= facts->arguments.size()) return false;
      auto *info = facts->arguments[arg.getArgNumber()].getAsObject();
      auto group = info ? info->getInteger("alias_group") : std::nullopt;
      if (!group || *group < 0 || !groups.insert(*group).second) return false;
    }
    DenseSet<Value> visited;
    auto pointwise = [&](auto &self, Value v) -> bool {
      if (!isa<ShapedType>(v.getType())) return true;
      if (rank(v) != 1) return false;
      if (!visited.insert(v).second) return true;
      auto *op = v.getDefiningOp();
      if (!op) return false;
      if (op->getName().getStringRef() == "kir.map")
        return llvm::all_of(op->getOperands(), [&](Value x) { return self(self, x); });
      if (op->getName().getStringRef() != "kir.view_load") return false;
      if (op->getBlock() != &block) {
        auto source = dyn_cast<BlockArgument>(op->getOperand(0));
        if (!source || source.getOwner() != &fn.front() || source == dst ||
            !llvm::all_of(source.getUsers(), [](Operation *user) {
              return isa<memref::LoadOp>(user) ||
                     user->getName().getStringRef() == "kir.view_load" ||
                     user->getName().getStringRef() == "kir.dim";
            })) return false;
        reads.push_back(op);
      }
      return true;
    };
    for (auto *store : stores)
      if (store->getOperand(0) != dst || rank(store->getOperand(1)) != 1 ||
          !pointwise(pointwise, store->getOperand(1))) return false;

    Coords prefix;
    SmallVector<int64_t> starts;
    SmallVector<int64_t> writeStarts;
    int64_t width = 0;
    SmallVector<Operation *> accesses(stores);
    llvm::append_range(accesses, reads);
    for (auto *op : accesses) {
      auto layout = op->getAttrOfType<StringAttr>("layout").getValue();
      if (!layout.ends_with("d") || layout.drop_back().find_first_not_of("i") != StringRef::npos)
        return false;
      auto domain = op->getOperands().back();
      auto *def = domain.getDefiningOp();
      if (!def || (def->getName().getStringRef() != "kir.slice_domain" &&
                   def->getName().getStringRef() != "kir.domain")) return false;
      auto source = dyn_cast<BlockArgument>(op->getOperand(0));
      if (!source || source.getOwner() != &fn.front()) return false;
      auto r = range(domain);
      auto lo = getConstantIntValue(r.start), hi = getConstantIntValue(r.stop);
      if (!lo || !hi || *lo < 0 || *hi <= *lo || getConstantIntValue(r.step) != 1 ||
          (width && *hi - *lo != width)) return false;
      width = *hi - *lo;
      if (op->getOperand(0) != dst) continue;
      bool store = op->getName().getStringRef() == "kir.view_store";
      Coords row;
      for (Value v : op->getOperands().drop_front(store ? 2 : 1).drop_back())
        row.push_back(get(v, {}));
      if (!starts.empty() && !llvm::equal(row, prefix, equivalent)) return false;
      for (int64_t other : starts)
        if (*lo != other && std::abs(*lo - other) < width) return false;
      prefix = std::move(row);
      starts.push_back(*lo);
      if (store) writeStarts.push_back(*lo);
    }
    auto *outer = b.getInsertionBlock();
    b.create<scf::ForOp>(loc, index(0), index(width), index(1), ValueRange{},
        [&](OpBuilder &at, Location loc, Value lane, ValueRange) {
      OpBuilder::InsertionGuard guard(b);
      enter(at, outer);
      Coords values;
      for (auto *store : stores)
        values.push_back(get(store->getOperand(1), {lane}));
      for (auto [value, start] : llvm::zip(values, writeStarts)) {
        Coords coordinates(prefix);
        coordinates.push_back(b.createOrFold<arith::AddIOp>(loc, index(start), lane));
        if (value.getType().isIndex() && !cast<MemRefType>(dst.getType()).getElementType().isIndex())
          value = b.create<arith::IndexCastOp>(loc, b.getI64Type(), value);
        b.create<memref::StoreOp>(loc, value, dst, coordinates);
      }
      b.create<scf::YieldOp>(loc);
    });
    return true;
  }

  FailureOr<Local> capture(Value v) {
    Local result;
    Coords sizes;
    int64_t count = 1;
    for (int axis = 0; axis < rank(v); ++axis) {
      Value size = extent(v, axis);
      sizes.push_back(size);
      APInt fixed;
      int64_t bound = -1;
      if (matchPattern(size, m_ConstantInt(&fixed))) {
        bound = fixed.getSExtValue();
      } else if (auto *read = v.getDefiningOp();
                 read && read->getName().getStringRef() == "kir.view_load") {
        int source = 0, logical = 0;
        for (char c : read->getAttrOfType<StringAttr>("layout").getValue()) {
          if (c != 'i' && logical++ == axis) {
            if (c == 'a' || c == 'd')
              bound =
                  boundExtent(read->getOperand(0), source, facts).value_or(-1);
            break;
          }
          source += c != 'n';
        }
      }
      if (bound < 0 || __builtin_mul_overflow(count, bound, &count) ||
          count > 4096)
        return failure();
      result.shape.push_back(bound);
    }
    for (int64_t i = 0; i < count; ++i) {
      Coords at = elementCoords(result, i);
      Value valid;
      for (auto [j, size] : llvm::enumerate(sizes)) {
        APInt known;
        if (matchPattern(size, m_ConstantInt(&known)))
          continue;
        Value in = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                           at[j], size);
        valid = valid ? Value(b.create<arith::AndIOp>(loc, valid, in)) : in;
      }
      if (!valid) {
        result.slots.push_back(get(v, at));
        continue;
      }
      auto *outer = b.getInsertionBlock();
      auto branch = b.create<scf::IfOp>(
          loc, valid,
          [&](OpBuilder &inner, Location l) {
            OpBuilder::InsertionGuard guard(b);
            enter(inner, outer);
            b.create<scf::YieldOp>(l, get(v, at));
          },
          [&](OpBuilder &inner, Location l) {
            auto zero = inner.create<arith::ConstantOp>(
                l, inner.getZeroAttr(getElementTypeOrSelf(v)));
            inner.create<scf::YieldOp>(l, zero.getResult());
          });
      result.slots.push_back(branch.getResult(0));
    }
    return result;
  }
  Coords slots() {
    Coords out;
    for (auto &it : locals)
      llvm::append_range(out, it.second.slots);
    return out;
  }
  void restoreSlots(ValueRange state) {
    for (auto &it : locals) {
      unsigned n = it.second.slots.size();
      it.second.slots.assign(state.begin(), state.begin() + n);
      state = state.drop_front(n);
    }
  }
  Value linear(Local &buf, ArrayRef<Value> coords) {
    Value off = index(0);
    for (auto [n, x] : llvm::zip(buf.shape, coords))
      off = b.createOrFold<arith::AddIOp>(
          loc, b.createOrFold<arith::MulIOp>(loc, off, index(n)), x);
    return off;
  }
  struct Range {
    Value start, stop, step;
  };
  // Upper bound for a nonnegative index built from rectangular owner axes.
  // Checked arithmetic keeps this proof valid even for full-width indices.
  static std::optional<int64_t> ownerMaximum(Value v, const CallFacts *facts,
                                             unsigned depth = 0) {
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c)) && !c.isNegative())
      return c.getSExtValue();
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      auto *space = arg.getOwner()->getParentOp();
      if (auto loop = dyn_cast_or_null<scf::ForOp>(space);
          loop && v == loop.getInductionVar() && depth < 8) {
        auto lo = ownerMaximum(loop.getLowerBound(), facts, depth + 1);
        auto hi = ownerMaximum(loop.getUpperBound(), facts, depth + 1);
        if (lo && hi && *hi > 0 && getConstantIntValue(loop.getStep()) == 1)
          return *hi - 1;
      }
      if (space && space->getName().stripDialect() == "owner_space") {
        unsigned i = arg.getArgNumber();
        auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
        if (axes && i < axes.size() && i < space->getNumOperands()) {
          auto n = boundExtent(space->getOperand(i), axes[i], facts);
          if (n && *n > 0)
            return *n - 1;
        }
      }
    }
    auto *op = v.getDefiningOp();
    if (depth >= 8 || !op || !isa<arith::AddIOp, arith::MulIOp>(op))
      return {};
    auto a = ownerMaximum(op->getOperand(0), facts, depth + 1);
    auto d = ownerMaximum(op->getOperand(1), facts, depth + 1);
    int64_t result;
    if (!a || !d || (isa<arith::AddIOp>(op) ? llvm::AddOverflow(*a, *d, result)
                                            : llvm::MulOverflow(*a, *d, result)))
      return {};
    return result;
  }
  // A clipped unit-stride tile has length min(width, extent - start).
  static std::optional<int64_t> minimumTileLength(Value size, const CallFacts *facts) {
    auto min = size.getDefiningOp<arith::MinSIOp>();
    if (!min)
      return {};
    for (unsigned i : {0u, 1u}) {
      auto rest = min->getOperand(i).getDefiningOp<arith::SubIOp>();
      APInt width, extent;
      if (!rest || !matchPattern(rest.getLhs(), m_ConstantInt(&extent)) ||
          extent.isNegative() ||
          !matchPattern(min->getOperand(1 - i), m_ConstantInt(&width)) ||
          width.isNegative())
        continue;
      auto start = ownerMaximum(rest.getRhs(), facts);
      if (start && *start <= extent.getSExtValue())
        return std::min(width.getSExtValue(), extent.getSExtValue() - *start);
    }
    return {};
  }
  static bool sameOwnerIndex(Value a, Value d, unsigned depth = 0) {
    if (equivalent(a, d))
      return true;
    auto *x = a.getDefiningOp(), *y = d.getDefiningOp();
    if (depth == 8 || !x || !y || x->getName() != y->getName() ||
        !isa<arith::AddIOp, arith::MulIOp>(x))
      return false;
    return sameOwnerIndex(x->getOperand(0), y->getOperand(0), depth + 1) &&
           sameOwnerIndex(x->getOperand(1), y->getOperand(1), depth + 1);
  }
  Range range(Value domain) {
    auto *op = domain.getDefiningOp();
    if (!op) {
      error(domain, "expected a domain definition");
      return {index(0), index(0), index(1)};
    }
    auto arg = [&](unsigned i) { return get(op->getOperand(i), {}); };
    if (op->getName().getStringRef() == "kir.domain")
      return {arg(0), arg(1), arg(2)};
    if (op->getName().getStringRef() != "kir.slice_domain") {
      error(domain, "unsupported index domain");
      return {index(0), index(0), index(1)};
    }
    Value size = arg(0), lo = index(0), hi = size, step = index(1);
    unsigned p = 1;
    auto clip = [&](Value x) {
      if (auto upper = ownerMaximum(x, facts)) {
        APInt n;
        if (matchPattern(size, m_ConstantInt(&n)) && *upper <= n.getSExtValue())
          return x;
        return Value(b.createOrFold<arith::MinSIOp>(loc, size, x));
      }
      auto neg = b.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                               x, index(0));
      Value v = choose(neg, b.createOrFold<arith::AddIOp>(loc, size, x), x);
      return b.createOrFold<arith::MinSIOp>(
          loc, size, b.createOrFold<arith::MaxSIOp>(loc, index(0), v));
    };
    for (char ch : op->getAttrOfType<StringAttr>("bounds").getValue()) {
      Value v = arg(p++);
      if (ch == 'l')
        lo = clip(v);
      else if (ch == 'u')
        hi = clip(v);
      else
        step = v;
    }
    return {lo, hi, step};
  }
  Value length(Value domain) {
    auto [lo, hi, step] = range(domain);
    APInt s;
    if (!matchPattern(step, m_ConstantInt(&s)) || !s.isStrictlyPositive()) {
      error(domain, "expected a statically positive range step");
      return index(0);
    }
    Value limit, candidate = hi;
    if (auto clipped = hi.getDefiningOp<arith::MinSIOp>()) {
      for (unsigned i : {0u, 1u})
        if (clipped->getOperand(i).getDefiningOp<arith::AddIOp>()) {
          candidate = clipped->getOperand(i);
          limit = clipped->getOperand(1 - i);
          break;
        }
    }
    if (auto end = candidate.getDefiningOp<arith::AddIOp>(); end && matchPattern(step, m_One())) {
      for (unsigned i : {0u, 1u})
        if (sameOwnerIndex(end->getOperand(i), lo) && ownerMaximum(end->getOperand(1 - i), facts) &&
            ownerMaximum(candidate, facts)) {
          Value width = end->getOperand(1 - i);
          if (!limit)
            return width;
          auto maxStart = ownerMaximum(lo, facts);
          APInt n;
          if (maxStart && matchPattern(limit, m_ConstantInt(&n)) && *maxStart <= n.getSExtValue()) {
            auto rest = b.createOrFold<arith::SubIOp>(loc, limit, lo);
            return b.createOrFold<arith::MinSIOp>(loc, width, rest);
          }
        }
    }
    if (s.isOne() && matchPattern(lo, m_Zero()) && ownerMaximum(hi, facts))
      return hi;
    auto delta = b.createOrFold<arith::SubIOp>(loc, hi, lo);
    return b.createOrFold<arith::CeilDivSIOp>(
        loc, b.createOrFold<arith::MaxSIOp>(loc, delta, index(0)), step);
  }
  Value coordinate(Value domain, Value pos, bool boundedPosition = false) {
    auto [lo, hi, step] = range(domain);
    Value delta = matchPattern(step, m_One())
                      ? pos
                      : b.createOrFold<arith::MulIOp>(loc, pos, step);
    Value coord = matchPattern(lo, m_Zero())
               ? delta
               : b.createOrFold<arith::AddIOp>(loc, delta, lo);
    APInt stride;
    if (boundedPosition && matchPattern(step, m_ConstantInt(&stride)) &&
        stride.isStrictlyPositive() && ownerMaximum(lo, facts) &&
        ownerMaximum(hi, facts))
      nonnegative.insert(coord);
    return coord;
  }
  Value sliceExtent(Operation *op, int axis) {
    int out = 0, src = 0, operand = 1;
    Value base = op->getOperand(0);
    for (char ch : op->getAttrOfType<StringAttr>("layout").getValue()) {
      if (ch != 'i' && out++ == axis) {
        if (ch == 'n')
          return index(1);
        if (ch == 'd')
          return length(op->getOperand(operand));
        return isa<MemRefType>(base.getType()) ? viewDim(base, src)
                                               : extent(base, src);
      }
      src += ch != 'n';
      operand += ch == 'i' || ch == 'd';
    }
    error(base, "invalid slice axis");
    return index(0);
  }
  Coords address(Operation *op, ArrayRef<Value> c, unsigned first) {
    Coords addr;
    unsigned d = 0;
    for (char ch : op->getAttrOfType<StringAttr>("layout").getValue()) {
      if (ch == 'i')
        addr.push_back(get(op->getOperand(first++), {}));
      else if (ch == 'a')
        addr.push_back(c[d++]);
      else if (ch == 'd')
        addr.push_back(coordinate(op->getOperand(first++), c[d++]));
      else
        ++d;
    }
    return addr;
  }
  Coords keys(Value v) {
    if (auto *p = v.getDefiningOp();
        p && p->getName().getStringRef() == "kir.pack")
      return llvm::to_vector(p->getOperands());
    return {v};
  }
  Value keyExtent(Value key, int axis, int resultRank) {
    Value dim = index(1);
    for (Value part : keys(key)) {
      int d = axis + rank(part) - resultRank;
      if (d >= 0)
        dim = choose(unit(dim), extent(part, d), dim);
    }
    return dim;
  }
  Value keyIndex(Value key, ArrayRef<Value> c) {
    Value v = get(key, broadcast(key, c));
    if (v.getType().isIndex())
      return v;
    return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
  }
  Value extent(Value v, int axis) {
    if (auto it = tensors.find(v);
        it != tensors.end() && !v.getDefiningOp<scf::ForOp>() &&
        (!v.getDefiningOp() ||
         v.getDefiningOp()->getName().getStringRef() != "kir.view_load"))
      return index(it->second.shape[axis]);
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
    if (n == "kir.project") {
      auto *producer = op->getOperand(0).getDefiningOp();
      if (producer && producer->getName().getStringRef() == "kir.reduce") {
        auto *pack = producer->getOperand(0).getDefiningOp();
        if (pack && pack->getName().getStringRef() == "kir.pack") {
          auto d = producer->getAttrOfType<IntegerAttr>("axis").getInt();
          return extent(field(pack, op->getAttr("key")), axis + (axis >= d));
        }
      }
    }
    Value a = op->getNumOperands() ? op->getOperand(0) : Value();
    if (n == "kir.view_load" || n == "kir.buffer_load" || n == "kir.slice")
      return sliceExtent(op, axis);
    if (n == "kir.indices")
      return length(a);
    if (n == "kir.gather")
      return keyExtent(op->getOperand(1), axis, rank(v));
    if (n == "kir.random_bits" || n == "kir.philox_uniform")
      return extent(op->getOperand(1), axis);
    if (n == "kir.sparse_contract" || n == "kir.tensor_scaled_contract")
      return axis == 0 ? extent(a, 0)
                       : extent(op->getOperand(2),
                                n == "kir.sparse_contract" ? 1 : 2);
    if (n == "kir.reduce_by_key")
      return get(op->getOperand(2), {});
    if (n == "kir.reshape")
      return get(op->getOperand(axis + 1), {});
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
    if (auto row = published.find(v); row != published.end())
      return b.create<memref::LoadOp>(loc, row->second.view,
                                      ValueRange{row->second.owner, coords.front()});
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
  // Histogram and prefix values frequently have an explicit public row.
  // Use that storage for subsequent publications only while all terminal
  // uses see the same contents. Alias facts are required even for InOut.
  bool publishReductionRow(Operation &store, Operation *parallel) {
    Value dest = store.getOperand(0), v = store.getOperand(1);
    auto *op = v.getDefiningOp();
    if (!op || !parallel || store.getParentOp() != parallel || !facts ||
        parallel->getName().getStringRef() != "kir.forall" ||
        store.getAttrOfType<StringAttr>("layout") != "ia" ||
        !getElementTypeOrSelf(v).isSignlessInteger(32))
      return false;
    auto kind = op->getName().getStringRef();
    bool keyed = kind == "kir.reduce_by_key";
    if (!(keyed || kind == "kir.scan") || rank(op->getOperand(0)) != 1 ||
        op->getBlock() != store.getBlock() || !op->isBeforeInBlock(&store))
      return false;
    auto &region = op->getRegion(0).front();
    if (!binaryCombine(region, "add"))
      return false;
    auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
    if (!abi) {
      llvm::consumeError(abi.takeError());
      return false;
    }
    auto destArg = dyn_cast<BlockArgument>(dest);
    if (!destArg || destArg.getOwner() != &fn.front() ||
        (*abi->getAsArray())[destArg.getArgNumber()].getAsObject()->getString("direction") != "InOut")
      return false;
    auto alias = [&](Value view) -> std::optional<int64_t> {
      auto arg = dyn_cast<BlockArgument>(view);
      if (!arg || arg.getOwner() != &fn.front() || arg.getArgNumber() >= facts->arguments.size())
        return {};
      auto *info = facts->arguments[arg.getArgNumber()].getAsObject();
      return info ? info->getInteger("alias_group") : std::nullopt;
    };
    auto group = alias(dest);
    if (!group || *group < 0) return false;
    for (auto arg : fn.getArguments()) {
      if (arg == dest || !isa<MemRefType>(arg.getType())) continue;
      auto other = alias(arg);
      if (!other || *other < 0 || *other == *group) return false;
    }
    Value owner = get(store.getOperand(2), {});
    auto mapped = env.find(parallel->getRegion(0).front().getArgument(0));
    if (mapped == env.end() || owner != mapped->second.scalar) return false;
    // Reading the destination to compute any source would make the
    // initialization below destructive. A read *after* the scan is fine.
    Block *bb = store.getBlock();
    for (auto *u : dest.getUsers()) {
      auto *ancestor = bb->findAncestorOpInBlock(*u);
      if (ancestor && ancestor != &store && ancestor->isBeforeInBlock(&store) &&
          u->getName().getStringRef() != "kir.dim")
        return false;
    }
    auto bins = boundExtent(dest, 1, facts);
    if (!bins || *bins <= 0 || getConstantIntValue(extent(v, 0)) != *bins)
      return false;
    if (keyed && !getElementTypeOrSelf(op->getOperand(0)).isIntOrIndex())
      return false;
    if (!keyed && (!published.count(op->getOperand(0)) ||
                   op->getAttrOfType<BoolAttr>("reverse").getValue()))
      return false;
    Operation *last = &store;
    DenseSet<Operation *> seen;
    SmallVector<Operation *> work{op};
    while (!work.empty()) {
      for (auto *u : work.pop_back_val()->getUsers()) {
        if (!seen.insert(u).second) continue;
        if (u->getBlock() != bb) return false;
        if (u->getName().getStringRef() == "kir.view_store") {
          if (last->isBeforeInBlock(u)) last = u;
        } else if (u->getName().getStringRef() == "kir.scan") work.push_back(u);
        else return false;
      }
    }
    for (auto *u : dest.getUsers()) {
      auto *ancestor = bb->findAncestorOpInBlock(*u);
      if (u != &store && ancestor && store.isBeforeInBlock(ancestor) &&
          !last->isBeforeInBlock(ancestor) && u->getName().getStringRef() != "kir.dim")
        return false;
    }
    // The input and output of the scan can be bufferized independently. The
    // lexical order of additions and the inclusive/exclusive choice are kept.
    Value zero = index(0), one = index(1), count = index(*bins);
    Block *outer = b.getInsertionBlock();
    Value init = get(op->getOperand(keyed ? 4 : 1), {});
    auto storeAt = [&](Value i, Value x) {
      b.create<memref::StoreOp>(loc, x, dest, ValueRange{owner, i});
    };
    if (!keyed) {
      bool inclusive = op->getAttrOfType<BoolAttr>("inclusive").getValue();
      b.create<scf::ForOp>(loc, zero, count, one, ValueRange{init},
        [&](OpBuilder &at, Location l, Value i, ValueRange carry) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, outer);
          Value next = b.create<arith::AddIOp>(l, carry[0], get(op->getOperand(0), {i}));
          storeAt(i, inclusive ? next : carry[0]);
          b.create<scf::YieldOp>(l, next);
        });
    } else {
      b.create<scf::ForOp>(loc, zero, count, one, ValueRange{},
        [&](OpBuilder &at, Location l, Value i, ValueRange) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, outer);
          storeAt(i, init);
          b.create<scf::YieldOp>(l);
        });
      Value keys = op->getOperand(0);
      b.create<scf::ForOp>(loc, zero, extent(keys, 0), one, ValueRange{},
        [&](OpBuilder &at, Location l, Value i, ValueRange) {
          OpBuilder::InsertionGuard guard(b);
          enter(at, outer);
          Value key = get(keys, {i});
          if (!key.getType().isIndex()) key = b.create<arith::IndexCastOp>(l, b.getIndexType(), key);
          auto inRange = b.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult, key, count);
          // The keyed reduction requires active keys to be in range. Keep
          // the defensive check separate from the author's activity mask.
          inRange->setAttr("kir.precondition", b.getUnitAttr());
          Value valid = inRange;
          Value mask = op->getOperand(3);
          valid = b.createOrFold<arith::AndIOp>(l, valid, get(mask, broadcast(mask, {i})));
          auto *enclosing = b.getInsertionBlock();
          b.create<scf::IfOp>(l, valid, [&](OpBuilder &nested, Location l) {
            OpBuilder::InsertionGuard guard(b);
            enter(nested, enclosing);
            Value source = op->getOperand(1);
            auto value = get(source, broadcast(source, {i}));
            auto prev = b.create<memref::LoadOp>(l, dest, ValueRange{owner, key});
            storeAt(key, b.create<arith::AddIOp>(l, prev, value));
            b.create<scf::YieldOp>(l);
          });
          b.create<scf::YieldOp>(l);
        });
    }
    published[v] = {dest, owner};
    return true;
  }
  Coords broadcast(Value v, ArrayRef<Value> coords) {
    Coords out;
    for (auto [i, c] : llvm::enumerate(coords.take_back(rank(v)))) {
      Value size = extent(v, i);
      auto arg = dyn_cast<BlockArgument>(c);
      auto loop = arg ? dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp()) : scf::ForOp{};
      if (loop && loop.getInductionVar() == c && matchPattern(loop.getLowerBound(), m_Zero()) &&
          matchPattern(loop.getStep(), m_One()) && equivalent(size, loop.getUpperBound()))
        out.push_back(c);
      else
        out.push_back(choose(unit(size), index(0), c));
    }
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
          APInt lower, stride;
          if (matchPattern(lb, m_ConstantInt(&lower)) && !lower.isNegative() &&
              matchPattern(step, m_ConstantInt(&stride)) && stride.isStrictlyPositive())
            nonnegative.insert(i);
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
    if (memberCarries.contains(loop))
      dest->setAttr("kir.ordered_members", b.getUnitAttr());
    for (auto [i, slot] : llvm::enumerate(live))
      cache[key(b.getInsertionBlock(), loop.getResult(slot),
                coords.take_front(rank(loop.getResult(slot))))] =
          dest.getResult(i);
    for (auto [i, slot] : llvm::enumerate(live))
      if (slot == result)
        return dest.getResult(i);
    llvm_unreachable("requested result is live");
  }
  // Keep an entire member axis in SSA when a sum consumes the product of
  // immutable full-axis reads. Only the sum may reassociate. An enclosing
  // ordered recurrence keeps its induction order and carry.
  Value memberDot(Operation &sum, ArrayRef<Value> output) {
    auto *mul = sum.getOperand(0).getDefiningOp();
    auto mode = fn->getAttrOfType<StringAttr>("kir.normalization");
    auto isMap = [](Operation *op, StringRef code) {
      return op && op->getName().getStringRef() == "kir.map" &&
             op->getAttrOfType<StringAttr>("opcode") == code;
    };
    if (!residentMembers || fn->hasAttr("kir.strict_numerics") ||
        mode == "source" || sum.getAttrOfType<IntegerAttr>("axis").getInt() != rank(sum.getOperand(0)) - 1 ||
        !getElementTypeOrSelf(sum.getResult(0)).isF32() || !isMap(mul, "mul") ||
        !getElementTypeOrSelf(mul->getResult(0)).isF32() ||
        !llvm::all_of(
            mul->getOperands(),
            [](Value v) { return getElementTypeOrSelf(v).isF32(); }) ||
        mul->hasAttr("denormal-fp-math"))
      return {};
    auto &merge = sum.getRegion(0).front();
    auto *add = binaryCombine(merge, "add");
    auto *init = sum.getOperand(1).getDefiningOp();
    if (!init || init->getName().getStringRef() != "kir.constant")
      return {};
    auto ident = init->getAttrOfType<FloatAttr>("value");
    if (!ident || !ident.getValue().isPosZero() || !add ||
        add->hasAttr("fastmath") || add->hasAttr("denormal-fp-math"))
      return {};
    SmallVector<Coords, 2> prefixes;
    for (Value v : mul->getOperands()) {
      if (!rank(v) || unsigned(rank(v) - 1) > output.size()) return {};
      auto *read = v.getDefiningOp();
      if (isMap(read, "cast")) read = read->getOperand(0).getDefiningOp();
      if (!read || (read->getName().getStringRef() != "kir.view_load" &&
                    read->getName().getStringRef() != "kir.gather"))
        return {};
      Coords prefix;
      for (auto [i, coord] : llvm::enumerate(output.take_back(rank(v) - 1)))
        prefix.push_back(choose(unit(extent(v, i)), index(0), coord));
      prefixes.push_back(std::move(prefix));
    }
    return readDot(*mul, mul->getOperands(), prefixes, true);
  }

  // Each prefix supplies the free coordinates of one operand; the complete
  // trailing axis is the contraction domain. Bounds of preceding slices are
  // evaluated with the same normalization as scalar owner loads.
  Value readDot(Operation &op, ValueRange inputs, ArrayRef<Coords> prefixes,
                bool explicitCasts) {
    if (!residentMembers || op.getNumOperands() != 2 ||
        op.hasAttr("denormal-fp-math") || fn->hasAttr("kir.strict_numerics") ||
        fn->getAttrOfType<StringAttr>("kir.normalization") == "source")
      return {};
    auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
    if (!abi) {
      llvm::consumeError(abi.takeError());
      return {};
    }
    if (llvm::any_of(*abi->getAsArray(), [](const llvm::json::Value &arg) {
          return arg.getAsObject()->getString("direction") == "InOut";
        }))
      return {};
    SmallVector<Operation *, 2> reads;
    const llvm::json::Array *memberShape = nullptr;
    for (auto [x, prefix] : llvm::zip(inputs, prefixes)) {
      auto *read = x.getDefiningOp();
      if (explicitCasts && read &&
          read->getName().getStringRef() == "kir.map" &&
          read->getAttrOfType<StringAttr>("opcode") == "cast" &&
          getElementTypeOrSelf(x).isF32() && !read->hasAttr("saturate") &&
          !read->hasAttr("denormal-fp-math"))
        read = read->getOperand(0).getDefiningOp();
      if (!read || tensors.count(read->getResult(0)))
        return {};
      bool gather = read->getName().getStringRef() == "kir.gather";
      if (!gather && read->getName().getStringRef() != "kir.view_load") return {};
      auto base = dyn_cast<BlockArgument>(read->getOperand(0));
      if (!base || base.getOwner() != &fn.front()) return {};
      if (gather) {
        auto ks = keys(read->getOperand(1));
        auto mem = cast<MemRefType>(base.getType());
        auto *valid = read->getOperand(2).getDefiningOp();
        auto mask = valid && valid->getName().getStringRef() == "kir.constant"
                        ? valid->getAttrOfType<IntegerAttr>("value") : IntegerAttr{};
        if (ks.empty() || ks.size() != size_t(mem.getRank()) || prefix.size() != 1 ||
            !mask || !mask.getType().isInteger(1) || !mask.getValue().isOne()) return {};
        auto slice = [](Value v, StringRef layout) -> Operation * {
          auto *s = v.getDefiningOp();
          return s && s->getName().getStringRef() == "kir.slice" &&
                 s->getAttrOfType<StringAttr>("layout") == layout ? s : nullptr;
        };
        auto *tail = slice(ks.back(), "na");
        auto *iota = tail ? tail->getOperand(0).getDefiningOp() : nullptr;
        auto *domain = iota && iota->getName().getStringRef() == "kir.indices"
                           ? iota->getOperand(0).getDefiningOp() : nullptr;
        auto literal = [](Value v, int64_t n) {
          auto *op = v.getDefiningOp();
          return op && op->getName().getStringRef() == "kir.constant" &&
                 cast<IntegerAttr>(op->getAttr("value")).getInt() == n;
        };
        if (!domain || domain->getName().getStringRef() != "kir.domain" ||
            !literal(domain->getOperand(0), 0) || !literal(domain->getOperand(2), 1) ||
            !matchesExtent(domain->getOperand(1), base, ks.size()-1, facts) ||
            !llvm::all_of(ArrayRef<Value>(ks).drop_back(), [&](Value v) {
              return !rank(v) || slice(v, "an") != nullptr;
            })) return {};
      } else {
        auto layout = read->getAttrOfType<StringAttr>("layout").getValue();
        if (!layout.ends_with("a") ||
          layout.find_first_not_of("iadn") != StringRef::npos ||
          layout.count('a') + layout.count('d') + layout.count('n') != prefix.size() + 1)
          return {};
      }
      auto type = getElementTypeOrSelf(base);
      auto *arg = (*abi->getAsArray())[base.getArgNumber()].getAsObject();
      auto *dims = arg->getArray("dims");
      auto extent = boundExtent(base, dims->size() - 1, facts);
      if ((!type.isF32() && !type.isF16() && !type.isBF16()) ||
          arg->getString("direction") != "In" || !extent || *extent <= 0 ||
          *extent > residentMembers ||
          (memberShape && (dialect == "block" ? memberShape->back() != dims->back()
                                               : !sameLastMember(*memberShape, *dims))))
        return {};
      memberShape = dims;
      reads.push_back(read);
    }
    auto f32 = RankedTensorType::get({ShapedType::kDynamic}, b.getF32Type());
    Coords values;
    for (auto [read, prefix] : llvm::zip(reads, prefixes)) {
      Value base = read->getOperand(0);
      OperationState state(read->getLoc(), (dialect + ".slice_read").str());
      state.addOperands(base);
      unsigned operand = 1, free = 0;
      if (read->getName().getStringRef() == "kir.gather") {
        Coords at = prefix;
        at.push_back(index(0));
        auto ks = keys(read->getOperand(1));
        for (Value key : ArrayRef<Value>(ks).drop_back())
          state.addOperands(keyIndex(key, at));
      } else {
        auto layout = read->getAttrOfType<StringAttr>("layout").getValue();
        for (char axis : layout.drop_back()) {
          if (axis == 'n')
            ++free;
          else if (axis == 'i')
            state.addOperands(get(read->getOperand(operand++), {}));
          else if (axis == 'd')
            state.addOperands(coordinate(read->getOperand(operand++), prefix[free++]));
          else
            state.addOperands(prefix[free++]);
        }
      }
      state.addAttribute("axis", b.getI64IntegerAttr(cast<MemRefType>(base.getType()).getRank() - 1));
      state.addTypes(f32.clone(getElementTypeOrSelf(base)));
      Value v = b.create(state)->getResult(0);
      values.push_back(
          v.getType() == f32 ? v : Value(b.create<arith::ExtFOp>(loc, f32, v)));
    }
    auto product = b.create<arith::MulFOp>(loc, values[0], values[1]);
    if (auto flags = op.getAttrOfType<arith::FastMathFlagsAttr>("fastmath"))
      product.setFastmathAttr(flags);
    OperationState state(op.getLoc(), (dialect + ".lane_sum").str());
    state.addOperands(product.getResult());
    state.addTypes(b.getF32Type());
    state.addAttribute("fastmath",
                       arith::FastMathFlagsAttr::get(
                           b.getContext(), arith::FastMathFlags::reassoc));
    return b.create(state)->getResult(0);
  }
  Value contract(Operation &dot, ArrayRef<Value> output) {
    auto type = getElementTypeOrSelf(dot.getResult(0));
    auto integer = dyn_cast<IntegerType>(type);
    if (integer)
      type = b.getIntegerType(integer.getWidth());
    for (Value operand : dot.getOperands().take_front(2)) {
      auto elem = getElementTypeOrSelf(operand);
      if (!(integer ? isa<IntegerType>(elem)
                    : isa<FloatType>(type) && isa<FloatType>(elem)) ||
          elem.getIntOrFloatBitWidth() > type.getIntOrFloatBitWidth())
        return error(dot.getResult(0),
                     "unsupported contraction accumulation type");
    }
    Value initializer = contractionInitializer(&dot);
    Value initial =
        initializer
            ? get(initializer, output)
            : Value(b.create<arith::ConstantOp>(loc, b.getZeroAttr(type)));
    auto [left, right] = projectProduct(&dot);
    auto reduction = axes(&dot, "axes_lhs");
    Coords bounds, members;
    auto checkPair = [&](int64_t l, int64_t r) {
      auto lhs = extent(dot.getOperand(0), l),
           rhs = extent(dot.getOperand(1), r);
      APInt a, b;
      if (matchPattern(lhs, m_ConstantInt(&a)) &&
          matchPattern(rhs, m_ConstantInt(&b)) && a != b)
        error(dot.getResult(0), "incompatible bound contraction dimensions");
      return lhs;
    };
    for (auto [l, r] : llvm::zip(reduction, axes(&dot, "axes_rhs")))
      bounds.push_back(checkPair(l, r));
    for (auto [l, r] :
         llvm::zip(axes(&dot, "batch_lhs"), axes(&dot, "batch_rhs")))
      checkPair(l, r);
    auto flags = dot.getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
    if (residentMembers && type.isF32() && !initializer &&
        reduction.size() == 1 &&
        (!flags || arith::bitEnumContainsAll(flags.getValue(),
                                             arith::FastMathFlags::reassoc))) {
      SmallVector<Coords, 2> prefixes;
      Coords inputs;
      for (unsigned side : {0u, 1u}) {
        Value input = dot.getOperand(side);
        auto mapping = side ? right : left;
        if (auto *tr = input.getDefiningOp();
            tr && tr->getName().getStringRef() == "kir.transpose") {
          auto original = mapping;
          for (auto [i, axis] : llvm::enumerate(axes(tr, "axes")))
            original[axis] = mapping[i];
          mapping = std::move(original);
          input = tr->getOperand(0);
        }
        if (mapping.back() != -1)
          break;
        Coords prefix;
        for (int axis : ArrayRef<int>(mapping).drop_back())
          prefix.push_back(output[axis]);
        prefixes.push_back(std::move(prefix));
        inputs.push_back(input);
      }
      if (inputs.size() == 2)
        if (auto v = readDot(dot, inputs, prefixes, false))
          return v;
    }
    auto load = [&](Value input, ArrayRef<int> projection) -> Value {
      Coords indices;
      for (int dim : projection)
        indices.push_back(dim < 0 ? members[-1 - dim] : output[dim]);
      Value val = get(input, indices);
      if (val.getType() == type)
        return val;
      if (!integer)
        return b.create<arith::ExtFOp>(loc, type, val);
      if (getElementTypeOrSelf(input).isUnsignedInteger())
        return b.create<arith::ExtUIOp>(loc, type, val);
      return b.create<arith::ExtSIOp>(loc, type, val);
    };
    std::function<Value(unsigned, Value)> fold = [&](unsigned axis,
                                                     Value acc) -> Value {
      if (axis == bounds.size()) {
        Value a = load(dot.getOperand(0), left),
              r = load(dot.getOperand(1), right);
        if (integer)
          return b.create<arith::AddIOp>(loc, acc,
                                         b.create<arith::MulIOp>(loc, a, r));
        auto mul = b.create<arith::MulFOp>(loc, a, r);
        auto add = b.create<arith::AddFOp>(loc, acc, mul);
        auto flags = dot.getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
        auto contract = fn->getAttrOfType<StringAttr>("kir.fp_contract");
        if (!flags && !fn->hasAttr("kir.strict_numerics") &&
            (!contract || contract != "off"))
          flags = arith::FastMathFlagsAttr::get(b.getContext(),
                                                arith::FastMathFlags::contract);
        if (residentMembers &&
            !fn->hasAttr("kir.strict_numerics") &&
            fn->getAttrOfType<StringAttr>("kir.normalization") != "source" &&
            !dot.hasAttr("fastmath")) {
          auto reassoc = arith::FastMathFlags::reassoc;
          flags = arith::FastMathFlagsAttr::get(
              b.getContext(), flags ? flags.getValue() | reassoc : reassoc);
        }
        if (flags) {
          mul.setFastmathAttr(flags);
          add.setFastmathAttr(flags);
        }
        if (auto mode = dot.getAttr("denormal-fp-math")) {
          mul->setAttr("denormal-fp-math", mode);
          add->setAttr("denormal-fp-math", mode);
        }
        return add;
      }
      auto outer = b.getInsertionBlock();
      auto loop = b.create<scf::ForOp>(
          loc, index(0), bounds[axis], index(1), ValueRange{acc},
          [&](OpBuilder &at, Location l, Value member, ValueRange carry) {
            OpBuilder::InsertionGuard guard(b);
            enter(at, outer);
            members.push_back(member);
            auto next = fold(axis + 1, carry.front());
            members.pop_back();
            b.create<scf::YieldOp>(l, next);
          });
      if (residentMembers && reduction.size() == 1 &&
          !integer && !fn->hasAttr("kir.strict_numerics") &&
          fn->getAttrOfType<StringAttr>("kir.normalization") != "source" &&
          (!flags || arith::bitEnumContainsAll(flags.getValue(),
                                               arith::FastMathFlags::reassoc)))
        loop->setAttr("kir.contract_fold", b.getUnitAttr());
      if (dialect == "block" && !integer && reduction.size() == 1 && type.isF32() &&
          !fn->hasAttr("kir.strict_numerics") && fn->getAttrOfType<StringAttr>("kir.normalization") != "source" &&
          !dot.hasAttr("fastmath") && !dot.hasAttr("denormal-fp-math"))
        loop->setAttr("block.native_product", b.getUnitAttr());
      return loop.getResult(0);
    };
    return fold(0, initial);
  }

  Value scaledProduct(Operation &dot, ArrayRef<Value> c) {
    auto i32 = [&](uint32_t x) -> Value {
      return b.create<arith::ConstantIntOp>(loc, x, 32);
    };
    auto number = [&](float x) -> Value {
      return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(x));
    };
    auto bits = [&](Value x) -> Value {
      return b.create<arith::BitcastOp>(loc, b.getF32Type(), x);
    };
    auto eq = [&](Value x, int n) {
      return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, x, i32(n));
    };
    auto byte = [&](Value x) -> Value {
      if (!x.getType().isInteger(8))
        x = b.create<arith::BitcastOp>(loc, b.getI8Type(), x);
      return b.create<arith::ExtUIOp>(loc, b.getI32Type(), x);
    };
    auto shift = [&](Value x, unsigned n) -> Value {
      return b.create<arith::ShLIOp>(loc, x, i32(n));
    };
    auto scale = [&](Value x) {
      Value e = byte(x);
      return bits(choose(eq(e, 255), i32(0x7fc00000),
                         choose(eq(e, 0), i32(0x00400000), shift(e, 23))));
    };
    auto decode = [&](Value x, Type format, Value k) {
      unsigned mb = isa<E2M1Type>(format) ? 1 : isa<E4M3Type>(format) ? 3 : 2;
      unsigned eb = mb == 1 ? 2 : mb == 3 ? 4 : 5;
      unsigned bias = (1u << (eb - 1)) - 1;
      Value raw = byte(x);
      if (mb == 1) {
        Value pair = b.create<arith::IndexCastOp>(loc, b.getI32Type(), k);
        Value count = shift(b.create<arith::AndIOp>(loc, pair, i32(1)), 2);
        raw = b.create<arith::AndIOp>(
            loc, b.create<arith::ShRUIOp>(loc, raw, count), i32(15));
      }
      Value magnitude =
          b.create<arith::AndIOp>(loc, raw, i32((1u << (mb + eb)) - 1));
      Value exp = b.create<arith::ShRUIOp>(loc, magnitude, i32(mb));
      Value mant = b.create<arith::AndIOp>(loc, magnitude, i32((1u << mb) - 1));
      Value sign =
          shift(b.create<arith::AndIOp>(loc, raw, i32(1u << (mb + eb))),
                31 - mb - eb);
      Value normal = b.create<arith::OrIOp>(
          loc, shift(b.create<arith::AddIOp>(loc, exp, i32(127 - bias)), 23),
          shift(mant, 23 - mb));
      if (mb == 2)
        normal = choose(
            eq(exp, 31),
            b.create<arith::OrIOp>(loc, i32(0x7f800000), shift(mant, 23 - mb)),
            normal);
      if (mb == 3)
        normal = choose(eq(magnitude, 127), i32(0x7fc00000), normal);
      Value sub = b.create<arith::MulFOp>(
          loc, b.create<arith::SIToFPOp>(loc, b.getF32Type(), mant),
          number(std::ldexp(1.f, 1 - int(bias) - int(mb))));
      return bits(b.create<arith::OrIOp>(
          loc, sign,
          choose(eq(exp, 0),
                 b.create<arith::BitcastOp>(loc, b.getI32Type(), sub),
                 normal)));
    };
    auto group = dot.getAttrOfType<IntegerAttr>("group_size").getInt();
    Type format[] = {dot.getAttrOfType<TypeAttr>("lhs_format").getValue(),
                     dot.getAttrOfType<TypeAttr>("rhs_format").getValue()};
    auto *parent = b.getInsertionBlock();
    return b
        .create<scf::ForOp>(
            loc, index(0), extent(dot.getOperand(0), 1), index(1),
            ValueRange{number(0)},
            [&](OpBuilder &at, Location l, Value g, ValueRange total) {
              OpBuilder::InsertionGuard guard(b);
              enter(at, parent);
              auto *body = b.getInsertionBlock();
              Value sa = scale(get(dot.getOperand(1), {c[0], g})),
                    sb = scale(get(dot.getOperand(3), {c[1], g}));
              Value acc =
                  b.create<scf::ForOp>(
                       l, index(0), index(group), index(1), total,
                       [&](OpBuilder &inner, Location l, Value k,
                           ValueRange state) {
                         OpBuilder::InsertionGuard guard(b);
                         enter(inner, body);
                         auto offset = [&](Type fmt) -> Value {
                           return isa<E2M1Type>(fmt)
                                      ? Value(b.create<arith::DivUIOp>(
                                            l, k, index(2)))
                                      : k;
                         };
                         Value lhs = decode(get(dot.getOperand(0),
                                                {c[0], g, offset(format[0])}),
                                            format[0], k);
                         Value rhs = decode(get(dot.getOperand(2),
                                                {g, offset(format[1]), c[1]}),
                                            format[1], k);
                         auto product = b.create<arith::MulFOp>(
                             l, b.create<arith::MulFOp>(l, lhs, sa),
                             b.create<arith::MulFOp>(l, rhs, sb));
                         b.create<scf::YieldOp>(
                             l, Value(b.create<arith::AddFOp>(l, state[0],
                                                              product)));
                       })
                      .getResult(0);
              b.create<scf::YieldOp>(l, acc);
            })
        .getResult(0);
  }
  FailureOr<Coords>
  whileState(scf::WhileOp loop,
             llvm::function_ref<LogicalResult(Block &)> statements) {
    if (!statements) {
      for (auto &region : loop->getRegions())
        if (region
                .walk([](Operation *p) {
                  return isMemoryEffectFree(p) || isa<scf::IfOp>(p) ||
                                 p->getName().getStringRef() == "kir.view_load"
                             ? WalkResult::advance()
                             : WalkResult::interrupt();
                })
                .wasInterrupted())
          return loop.emitError(
                     "top-level while needs an owner for memory effects"),
                 failure();
    }
    auto &before = loop.getBefore().front(), &after = loop.getAfter().front();
    Coords in;
    for (auto x : loop.getInits()) {
      if (rank(x))
        return loop.emitError(
                   "while tensor carry needs a bound scalar projection"),
               failure();
      in.push_back(get(x, {}));
    }
    auto compute = [&](Block &block, ValueRange binding) -> FailureOr<Coords> {
      cache.clear();
      block.walk([&](Operation *op) {
        for (auto v : op->getResults()) {
          env.erase(v);
          snapshots.erase(v);
        }
      });
      for (auto [arg, value] : llvm::zip_equal(block.getArguments(), binding))
        env[arg] = {value, {}};
      if (statements && failed(statements(block)))
        return failure();
      Coords out;
      for (auto value : block.back().getOperands())
        out.push_back(get(value, {}));
      for (auto arg : block.getArguments())
        env.erase(arg);
      return out;
    };
    auto initial = compute(before, in);
    if (failed(initial))
      return failure();
    auto visible = initial->size();
    llvm::append_range(*initial, slots());
    auto *enclosing = b.getInsertionBlock();
    auto result =
        b.create<scf::WhileOp>(loc, ValueRange(*initial).getTypes(), *initial);
    {
      OpBuilder::InsertionGuard g(b);
      SmallVector<Location> locations(initial->size(), loc);
      auto *test = b.createBlock(&result.getBefore(), {},
                                 result.getResultTypes(), locations);
      b.create<scf::ConditionOp>(loc, test->getArgument(0),
                                 test->getArguments());
      auto *body = b.createBlock(&result.getAfter(), {},
                                 result.getResultTypes(), locations);
      parent[body] = enclosing;
      restoreSlots(body->getArguments().drop_front(visible));
      auto next = compute(after, body->getArguments().slice(1, visible - 1));
      if (failed(next))
        return failure();
      auto update = compute(before, *next);
      if (failed(update))
        return failure();
      llvm::append_range(*update, slots());
      b.create<scf::YieldOp>(loc, *update);
    }
    cache.clear();
    restoreSlots(result.getResults().drop_front(visible));
    Coords out;
    for (auto [i, x] : llvm::enumerate(loop.getResults())) {
      out.push_back(result.getResult(i + 1));
      cache[key(enclosing, x, {})] = out.back();
      if (statements)
        env[x] = {out.back(), {}};
    }
    return out;
  }
  Value emit(Value v, ArrayRef<Value> c) {
    auto *enclosing = b.getInsertionBlock();
    if (auto it = tensors.find(v); it != tensors.end()) {
      auto &s = it->second;
      if (s.storage)
        return privateRead(s.storage, linear(s, c));
      if (s.slots.empty())
        return b.create<arith::ConstantOp>(
            loc, b.getZeroAttr(getElementTypeOrSelf(v)));
      Value off = linear(s, c), value = s.slots.front();
      for (unsigned i = 1; i < s.slots.size(); ++i)
        value = choose(b.createOrFold<arith::CmpIOp>(
                           loc, arith::CmpIPredicate::eq, off, index(i)),
                       s.slots[i], value);
      return value;
    }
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
    if (n == "kir.project") {
      Attribute name = op->getAttr("key");
      if (auto found = projected.lookup({a(0), name}))
        return found;
      auto *source = a(0).getDefiningOp();
      if (source && source->getName().getStringRef() == "kir.pack")
        return get(field(source, name), c);
      if (source && source->getName().getStringRef() == "kir.reduce") {
        auto *inputs = source->getOperand(0).getDefiningOp();
        auto *seed = source->getOperand(1).getDefiningOp();
        auto &region = source->getRegion(0).front();
        auto *result = region.back().getOperand(0).getDefiningOp();
        auto pack = [](Operation *p) {
          return p && p->getName().getStringRef() == "kir.pack";
        };
        if (!pack(inputs) || !pack(seed) || !pack(result))
          return error(v, "expected aggregate reduction fields");
        SmallVector<Attribute> keys;
        Coords init;
        auto names = inputs->getAttrOfType<ArrayAttr>("names");
        unsigned slot = 0;
        for (unsigned i = 0; i < inputs->getNumOperands(); ++i) {
          Attribute key = names ? names[i] : Attribute(b.getI64IntegerAttr(i));
          keys.push_back(key);
          if (key == name)
            slot = i;
          Value x = field(seed, key);
          init.push_back(get(x, broadcast(x, c)));
        }
        unsigned axis = source->getAttrOfType<IntegerAttr>("axis").getInt();
        auto loop = b.create<scf::ForOp>(
            loc, index(0), extent(inputs->getOperand(0), axis), index(1), init,
            [&](OpBuilder &at, Location l, Value iv, ValueRange carry) {
              OpBuilder::InsertionGuard guard(b);
              enter(at, enclosing);
              Coords pos(c);
              pos.insert(pos.begin() + axis, iv);
              for (auto [i, key] : llvm::enumerate(keys)) {
                projected[{region.getArgument(0), key}] = carry[i];
                projected[{region.getArgument(1), key}] =
                    get(field(inputs, key), pos);
              }
              Coords next;
              for (auto key : keys) {
                Value x = field(result, key);
                next.push_back(get(x, broadcast(x, c)));
              }
              for (auto key : keys)
                for (Value x : region.getArguments())
                  projected.erase({x, key});
              b.create<scf::YieldOp>(l, next);
            });
        for (auto *use : source->getUsers()) {
          if (use->getName().getStringRef() != "kir.project")
            continue;
          auto it = llvm::find(keys, use->getAttr("key"));
          if (it != keys.end())
            cache[key(enclosing, use->getResult(0), c)] =
                loop.getResult(it - keys.begin());
        }
        return loop.getResult(slot);
      }
    }
    auto t = getElementTypeOrSelf(v.getType());
    if (n == "kir.constant" || n == "arith.constant") {
      auto attr = cast<TypedAttr>(op->getAttr("value"));
      if (auto i = dyn_cast<IntegerAttr>(attr);
          i && i.getType().isUnsignedInteger())
        attr = b.getIntegerAttr(b.getIntegerType(i.getValue().getBitWidth()),
                                i.getValue());
      return b.create<arith::ConstantOp>(loc, attr);
    }
    if (n == "kir.dim") {
      unsigned axis=op->getAttrOfType<IntegerAttr>("axis").getInt();
      return isa<RankedTensorType>(a(0).getType())?extent(a(0),axis):viewDim(a(0),axis);
    }
    if (auto extract = dyn_cast<tensor::ExtractOp>(op)) {
      Coords indices;
      for (auto x : extract.getIndices())
        indices.push_back(get(x, {}));
      return get(extract.getTensor(), indices);
    }
    if (n == "kir.reshape") {
      Value linear = index(0);
      for (auto [d, i] : llvm::enumerate(c))
        linear = b.createOrFold<arith::AddIOp>(
            loc, b.createOrFold<arith::MulIOp>(loc, linear, extent(v, d)), i);
      Coords src(rank(a(0)));
      for (int d = src.size(); d-- > 0;) {
        auto n = extent(a(0), d);
        src[d] = d ? b.createOrFold<arith::RemUIOp>(loc, linear, n) : linear;
        if (d)
          linear = b.createOrFold<arith::DivUIOp>(loc, linear, n);
      }
      return get(a(0), src);
    }
    if (n == "kir.buffer_load") {
      auto snapshot = snapshots.find(v);
      if (snapshot == snapshots.end())
        return error(v, "missing lexical buffer snapshot");
      auto &buf = snapshot->second;
      if (buf.storage) {
        Value off = linear(buf, address(op, c, 1));
        auto size = index(cast<MemRefType>(buf.storage.getType()).getNumElements());
        Value valid = b.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, off, size);
        return privateRead(buf.storage, choose(valid, off, index(0)));
      }
      if (buf.slots.empty())
        return error(v, "read of an empty local buffer");
      Value off = linear(buf, address(op, c, 1)), val = buf.slots.front();
      for (unsigned i = 1; i < buf.slots.size(); ++i)
        val = choose(b.createOrFold<arith::CmpIOp>(
                         loc, arith::CmpIPredicate::eq, off, index(i)),
                     buf.slots[i], val);
      return val;
    }
    if (n == "kir.view_load") {
      Value val = b.create<memref::LoadOp>(loc, a(0), address(op, c, 1));
      return t.isIndex() && !val.getType().isIndex()
                 ? Value(b.create<arith::IndexCastOp>(loc, t, val))
                 : val;
    }
    if (n == "kir.slice")
      return get(a(0), address(op, c, 1));
    if (n == "kir.indices")
      return coordinate(a(0), c[0]);
    if (n == "kir.domain_size")
      return length(a(0));
    if (n == "kir.coordinate") {
      auto iv = dyn_cast<BlockArgument>(a(1));
      auto loop = iv ? dyn_cast<scf::ForOp>(iv.getOwner()->getParentOp())
                     : scf::ForOp{};
      // Only an induction over this domain's positions bounds lo + step * iv.
      // An arbitrary position passed to kir.coordinate has no such guarantee.
      auto *size = loop ? loop.getUpperBound().getDefiningOp() : nullptr;
      bool bounded = size && size->getName().getStringRef() == "kir.domain_size" &&
                     size->getOperand(0) == a(0) && iv == loop.getInductionVar() &&
                     matchPattern(get(loop.getLowerBound(), {}), m_Zero()) &&
                     matchPattern(get(loop.getStep(), {}), m_One());
      return coordinate(a(0), get(a(1), {}), bounded);
    }
    if (n == "kir.gather") {
      Value cond = get(a(2), broadcast(a(2), c));
      auto element = [&](bool load) -> Value {
        if (!load)
          return get(a(3), broadcast(a(3), c));
        Coords addr;
        for (Value key : keys(a(1)))
          addr.push_back(keyIndex(key, c));
        return b.create<memref::LoadOp>(loc, a(0), addr);
      };
      APInt known;
      if (matchPattern(cond, m_ConstantInt(&known)))
        return element(!known.isZero());
      auto arm = [&](OpBuilder &at, Location l, bool load) {
        OpBuilder::InsertionGuard g(b);
        enter(at, enclosing);
        b.create<scf::YieldOp>(l, element(load));
      };
      return b
          .create<scf::IfOp>(
              loc, cond, [&](OpBuilder &at, Location l) { arm(at, l, true); },
              [&](OpBuilder &at, Location l) { arm(at, l, false); })
          .getResult(0);
    }
    if (n == "kir.random_bits" || n == "kir.philox_uniform") {
      // Philox4x32-10: four consecutive logical indices share a counter block.
      auto word = [&](uint32_t v) -> Value {
        return b.create<arith::ConstantIntOp>(loc, v, 32);
      };
      auto shift64 = [&](Value x, unsigned s) -> Value {
        return b.create<arith::ShRUIOp>(
            loc, x, b.create<arith::ConstantIntOp>(loc, s, 64));
      };
      auto low = [&](Value x) -> Value {
        return b.create<arith::TruncIOp>(loc, b.getI32Type(), x);
      };
      Value seed = get(a(0), {}), idx = get(a(1), c), ctr = shift64(idx, 2);
      Value x = low(ctr), y = low(shift64(ctr, 32)), z = word(0), w = word(0),
            k0 = low(seed), k1 = low(shift64(seed, 32));
      for (unsigned round = 0; round < 10; ++round) {
        auto product = [&](Value n, uint32_t m) -> std::pair<Value, Value> {
          // Keep the high half exact on scalar ALUs with narrow multipliers.
          auto hi = [&](Value v) -> Value {
            return b.create<arith::ShRUIOp>(loc, v, word(16));
          };
          auto lo = [&](Value v) -> Value {
            return b.create<arith::AndIOp>(loc, v, word(65535));
          };
          auto mul = [&](Value a, uint32_t c) -> Value {
            return b.create<arith::MulIOp>(loc, a, word(c));
          };
          auto add = [&](Value a, Value c) -> Value {
            return b.create<arith::AddIOp>(loc, a, c);
          };
          Value a = hi(n), d = lo(n);
          Value cross = add(mul(a, m & 65535), hi(mul(d, m & 65535)));
          Value high = add(add(mul(a, m >> 16), hi(cross)),
                           hi(add(lo(cross), mul(d, m >> 16))));
          return {high, mul(n, m)};
        };
        auto left = product(x, 0xd2511f53), right = product(z, 0xcd9e8d57);
        x = b.create<arith::XOrIOp>(loc, right.first,
                                    b.create<arith::XOrIOp>(loc, y, k0));
        z = b.create<arith::XOrIOp>(loc, left.first,
                                    b.create<arith::XOrIOp>(loc, w, k1));
        y = right.second;
        w = left.second;
        k0 = b.create<arith::AddIOp>(loc, k0, word(0x9e3779b9));
        k1 = b.create<arith::AddIOp>(loc, k1, word(0xbb67ae85));
      }
      auto bit = [&](uint32_t m) -> Value {
        return b.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::ne,
            b.create<arith::AndIOp>(loc, low(idx), word(m)), word(0));
      };
      Value odd = bit(1),
            bits = choose(bit(2), choose(odd, w, z), choose(odd, y, x));
      if (n == "kir.random_bits")
        return bits;
      Value mant = b.create<arith::ShRUIOp>(loc, bits, word(8));
      return b.create<arith::MulFOp>(
          loc, b.create<arith::SIToFPOp>(loc, b.getF32Type(), mant),
          b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0x1p-24f)));
    }
    if (n == "kir.tensor_scaled_contract")
      return scaledProduct(*op, c);
    if (n == "kir.sparse_contract") {
      auto *pack = a(1).getDefiningOp();
      if (!pack || pack->getName().getStringRef() != "kir.pack" ||
          !isa<FloatType>(t))
        return error(v,
                     "requires a two-position record and floating accumulator");
      auto first = field(pack, b.getStringAttr("first")),
           second = field(pack, b.getStringAttr("second"));
      Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(t));
      return b
          .create<scf::ForOp>(
              loc, index(0), extent(a(0), 1), index(1), ValueRange{zero},
              [&](OpBuilder &at, Location l, Value i, ValueRange carry) {
                OpBuilder::InsertionGuard guard(b);
                enter(at, enclosing);
                Value g = b.create<arith::DivUIOp>(l, i, index(2)),
                      j = b.create<arith::RemUIOp>(l, i, index(2));
                Value pos =
                    choose(b.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq,
                                                   j, index(0)),
                           get(first, {c[0], g}), get(second, {c[0], g}));
                Value k = b.create<arith::AddIOp>(
                    l, b.create<arith::MulIOp>(l, g, index(4)), pos);
                Value x = get(a(0), {c[0], i}), y = get(a(2), {k, c[1]});
                auto widen = [&](Value x) -> Value {
                  if (x.getType() == t)
                    return x;
                  if (!isa<FloatType>(x.getType()) ||
                      x.getType().getIntOrFloatBitWidth() >=
                          t.getIntOrFloatBitWidth())
                    return error(v, "unsupported sparse product type");
                  return b.create<arith::ExtFOp>(l, t, x);
                };
                b.create<scf::YieldOp>(
                    l, Value(b.create<arith::AddFOp>(
                           l, carry[0],
                           b.create<arith::MulFOp>(l, widen(x), widen(y)))));
              })
          .getResult(0);
    }
    if (n == "kir.reduce_by_key") {
      auto keys = a(0);
      Value val = get(a(4), {});
      Coords at;
      std::function<Value(int, Value)> reduce = [&](int d,
                                                    Value carry) -> Value {
        if (d == rank(keys)) {
          Value key = get(keys, at);
          if (!key.getType().isIndex())
            key = b.create<arith::IndexCastOp>(loc, b.getIndexType(), key);
          Value selected =
              b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, key, c[0]);
          selected = b.create<arith::AndIOp>(loc, selected,
                                             get(a(3), broadcast(a(3), at)));
          auto &bb = op->getRegion(0).front();
          env[bb.getArgument(0)] = {carry, {}};
          env[bb.getArgument(1)] = {get(a(1), broadcast(a(1), at)), {}};
          auto next = get(bb.back().getOperand(0), {});
          env.erase(bb.getArgument(0));
          env.erase(bb.getArgument(1));
          return choose(selected, next, carry);
        }
        Block *parent = b.getInsertionBlock();
        return b
            .create<scf::ForOp>(
                loc, index(0), extent(keys, d), index(1), ValueRange{carry},
                [&](OpBuilder &nested, Location l, Value i, ValueRange state) {
                  OpBuilder::InsertionGuard guard(b);
                  enter(nested, parent);
                  at.push_back(i);
                  auto r = reduce(d + 1, state.front());
                  at.pop_back();
                  b.create<scf::YieldOp>(l, r);
                })
            .getResult(0);
      };
      return reduce(0, val);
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
    if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      auto out = whileState(loop, {});
      if (failed(out))
        return error(v, "invalid while state projection");
      return (*out)[cast<OpResult>(v).getResultNumber()];
    }
    if (auto l = dyn_cast<scf::ForOp>(op))
      return loopValue(l, cast<OpResult>(v).getResultNumber(), c);
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      Value test = get(branch.getCondition(), {});
      auto slot = cast<OpResult>(v).getResultNumber();
      APInt condition;
      if(matchPattern(test,m_ConstantInt(&condition)))
        return get((condition.isZero()?branch.elseYield():branch.thenYield()).getOperand(slot),c);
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
    if (n == "kir.tensor_contract")
      return contract(*op,c);
    if (n == "kir.reduce" || n == "kir.scan") {
      bool scan = n == "kir.scan";
      if (!scan)
        if (auto result = memberDot(*op, c))
          return result;
      int k = op->getAttrOfType<IntegerAttr>("axis").getInt();
      Value init = get(a(1), {});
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
      auto loop = b.create<scf::ForOp>(
          loc, first, stop, index(1), ValueRange{init},
          [&](OpBuilder &at, Location l, Value i, ValueRange carry) {
            OpBuilder::InsertionGuard guard(b);
            enter(at, enclosing);
            Coords indices(c);
            if (scan) {
              indices[k] =
                  reverse
                      ? b.createOrFold<arith::SubIOp>(
                            l, b.createOrFold<arith::SubIOp>(l, stop, index(1)),
                            b.createOrFold<arith::SubIOp>(l, i, first))
                      : i;
            } else
              indices.insert(indices.begin() + k, i);
            auto &region = op->getRegion(0).front();
            env[region.getArgument(0)] = {carry.front(), {}};
            env[region.getArgument(1)] = {get(a(0), indices), {}};
            Value next = get(region.back().getOperand(0), {});
            env.erase(region.getArgument(0));
            env.erase(region.getArgument(1));
            b.create<scf::YieldOp>(l, next);
          });
      // Only a reduction promises an associative combine. A scan or an
      // author's ordered iteration retains its specified evaluation order.
      auto mode = fn->getAttrOfType<StringAttr>("kir.normalization");
      if (!scan && (dialect == "cpu" || residentMembers) &&
          !fn->hasAttr("kir.strict_numerics") &&
          !(mode && mode == "source") && loop.getResult(0).getType().isF32()) {
        auto *yield = loop.getBody()->getTerminator();
        auto *combine = yield->getOperand(0).getDefiningOp();
        auto iter = loop.getRegionIterArgs()[0];
        if (combine && combine->getName().getStringRef() == "kir.map" &&
            combine->getOperand(0) == iter && iter.hasOneUse() &&
            combine->hasOneUse()) {
          auto code = combine->getAttrOfType<StringAttr>("opcode").getValue();
          auto flags =
              combine->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
          if ((code == "add" || code == "maximum_num") &&
              (!flags ||
               arith::bitEnumContainsAll(flags.getValue(),
                                         arith::FastMathFlags::reassoc))) {
            OpBuilder at(combine);
            OperationState s(combine->getLoc(),
                             code == "add" ? "arith.addf" : "arith.maxnumf");
            s.addOperands(combine->getOperands());
            s.addTypes(combine->getResultTypes());
            s.addAttribute(
                "fastmath",
                flags ? flags
                      : arith::FastMathFlagsAttr::get(
                            at.getContext(), arith::FastMathFlags::reassoc));
            if (auto denorm = combine->getAttr("denormal-fp-math"))
              s.addAttribute("denormal-fp-math", denorm);
            auto *replacement = at.create(s);
            combine->replaceAllUsesWith(replacement);
            combine->erase();
            loop->setAttr("kir.reduce_fold", at.getUnitAttr());
          }
        }
      }
      return loop.getResult(0);
    }
    if (n == "kir.map" || op->getName().getDialectNamespace() == "arith") {
      Coords args;
      for (Value x : op->getOperands())
        args.push_back(get(x, broadcast(x, c)));
      if (n == "kir.map")
        if (auto v = integerMap(b, op, args))
          return v;
      if (n == "kir.map" && isa<FloatType>(args.front().getType())) {
        auto code = op->getAttrOfType<StringAttr>("opcode");
        APFloat literal(0.f);
        if (matchPattern(args.front(), m_ConstantFloat(&literal))) {
          if (code == "isnan")
            return b.create<arith::ConstantIntOp>(loc, literal.isNaN(), 1);
          if (literal.isInfinity() && ((code == "gt" && literal.isNegative()) ||
                                       (code == "lt" && !literal.isNegative())))
            return b.create<arith::ConstantIntOp>(loc, 0, 1);
        }
      }
      if (n == "kir.map" && (args.front().getType().isIndex() ||
                             args.front().getType().isInteger(1))) {
        auto k = op->getAttrOfType<StringAttr>("opcode").getValue();
        Value x = args[0], y = args.size() > 1 ? args[1] : Value();
        if (k == "cast" && t == x.getType())
          return x;
        if (k == "add")
          return b.createOrFold<arith::AddIOp>(loc, x, y);
        if (k == "sub")
          return b.createOrFold<arith::SubIOp>(loc, x, y);
        if (k == "mul")
          return b.createOrFold<arith::MulIOp>(loc, x, y);
        if (k == "floordiv") {
          auto value = b.createOrFold<arith::FloorDivSIOp>(loc, x, y);
          APInt divisor;
          if (nonnegative.contains(x) &&
              matchPattern(y, m_ConstantInt(&divisor)) &&
              divisor.isStrictlyPositive())
            nonnegative.insert(value);
          return value;
        }
        if (k == "ceildiv")
          return b.createOrFold<arith::CeilDivSIOp>(loc, x, y);
        if (k == "rem")
          return b.createOrFold<arith::RemSIOp>(loc, x, y);
        if (k == "select")
          return choose(x, y, args[2]);
        if (k == "bit_and" || k == "logical_and")
          return b.createOrFold<arith::AndIOp>(loc, x, y);
        if (k == "bit_or" || k == "logical_or")
          return b.createOrFold<arith::OrIOp>(loc, x, y);
        auto pred = llvm::StringSwitch<std::optional<arith::CmpIPredicate>>(k)
                        .Case("lt", arith::CmpIPredicate::slt)
                        .Case("le", arith::CmpIPredicate::sle)
                        .Case("gt", arith::CmpIPredicate::sgt)
                        .Case("ge", arith::CmpIPredicate::sge)
                        .Case("eq", arith::CmpIPredicate::eq)
                        .Case("ne", arith::CmpIPredicate::ne)
                        .Default({});
        if (pred) {
          APInt z;
          if (k == "lt" && nonnegative.contains(x) &&
              matchPattern(y, m_ConstantInt(&z)) && z.isZero())
            return b.create<arith::ConstantIntOp>(loc, 0, 1);
          return b.createOrFold<arith::CmpIOp>(loc, *pred, x, y);
        }
      }
      if (n == "kir.map" && t.isUnsignedInteger())
        t = b.getIntegerType(t.getIntOrFloatBitWidth());
      if (n == "kir.map" &&
          op->getAttrOfType<StringAttr>("opcode") == "bitcast" &&
          args[0].getType() == t)
        return args[0];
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
  bool integerNarrowCarry;
  int64_t residentMembers;
  int64_t foldMembers;
  bool selectIndexed;
  PanelOwners(StringRef d, const CallFacts *f, bool integerNarrowCarry,
              int64_t residentMembers, int64_t foldMembers, bool selectIndexed)
      : dialect(d), integerNarrowCarry(integerNarrowCarry),
        residentMembers(residentMembers), foldMembers(foldMembers),
        selectIndexed(selectIndexed) {
    if (f)
      facts = *f;
  }
  void physicalIndices(func::FuncOp fn) {
    Builder b(fn.getContext());
    SmallVector<Type> types;
    for (auto a : fn.getArguments()) {
      auto mem = dyn_cast<MemRefType>(a.getType());
      if (mem && mem.getElementType().isIndex())
        a.setType(mem.clone(mem.getShape(), b.getI64Type()));
      else if (mem &&
               isa<Float8E4M3FNType, Float8E5M2Type>(mem.getElementType()) &&
               llvm::all_of(a.getUsers(), [](Operation *op) {
                 return op->getName().getStringRef() == "kir.dim" ||
                        (op->getName().getStringRef() == "kir.view_load" &&
                         llvm::all_of(op->getUsers(), [](Operation *v) {
                           return v->getName().getStringRef() ==
                                  "kir.tensor_scaled_contract";
                         }));
               }))
        a.setType(mem.clone(mem.getShape(), b.getI8Type()));
      else if (mem && mem.getElementType().isUnsignedInteger())
        a.setType(mem.clone(mem.getShape(),
                            b.getIntegerType(mem.getElementTypeBitWidth())));
      else if (a.getType().isUnsignedInteger())
        a.setType(b.getIntegerType(a.getType().getIntOrFloatBitWidth()));
      types.push_back(a.getType());
    }
    fn.setType(b.getFunctionType(types, {}));
  }
  // Fuse adjacent elementwise publications with the same iteration space.
  // Require that their reads are immutable across both loops, and that writes
  // to a common view cannot alias across different iterations.
  void fusePublications(func::FuncOp fn) {
    auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
    if (!abi) {
      llvm::consumeError(abi.takeError());
      return;
    }
    auto out = [&](Value v) {
      auto a = dyn_cast<BlockArgument>(v);
      return a && a.getOwner() == &fn.front() &&
             (*abi->getAsArray())[a.getArgNumber()].getAsObject()->getString(
                 "direction") == "Out";
    };
    auto publication = [&](scf::ForOp loop) -> memref::StoreOp {
      if (!loop || loop.getNumResults())
        return {};
      memref::StoreOp store;
      for (auto &op : loop.getBody()->without_terminator()) {
        if (auto st = dyn_cast<memref::StoreOp>(op);
            st && !store && out(st.getMemref()))
          store = st;
        else if (auto ld = dyn_cast<memref::LoadOp>(op);
                 ld && !out(ld.getMemref()))
          continue;
        else if (op.getNumRegions() || !isMemoryEffectFree(&op))
          return {};
      }
      return store;
    };
    auto shift = [](Value v, Value iv) -> std::optional<int64_t> {
      if (v == iv)
        return 0;
      auto add = v.getDefiningOp<arith::AddIOp>();
      if (!add)
        return {};
      APInt offset;
      for (unsigned i : {0u, 1u})
        if (add->getOperand(i) == iv &&
            matchPattern(add->getOperand(1 - i), m_ConstantInt(&offset)))
          return offset.getSExtValue();
      return {};
    };
    fn.walk([&](scf::ForOp next) {
      auto prev = dyn_cast_or_null<scf::ForOp>(next->getPrevNode());
      if (!prev || prev.getLowerBound() != next.getLowerBound() ||
          prev.getUpperBound() != next.getUpperBound() ||
          prev.getStep() != next.getStep())
        return;
      auto a = publication(prev), b = publication(next);
      if (!a || !b)
        return;
      if (a.getMemref() == b.getMemref()) {
        APInt hi;
        if (!matchPattern(next.getLowerBound(), m_Zero()) ||
            !matchPattern(next.getUpperBound(), m_ConstantInt(&hi)) ||
            hi.isNegative())
          return;
        bool disjoint = false;
        for (auto [x, y] : llvm::zip(a.getIndices(), b.getIndices())) {
          auto sx = shift(x, prev.getInductionVar()),
               sy = shift(y, next.getInductionVar());
          if (!sx || !sy || *sx < 0 || *sy < 0 ||
              std::max(*sx, *sy) > INT64_MAX - hi.getSExtValue())
            continue;
          disjoint |= *sx == *sy || std::max(*sx, *sy) - std::min(*sx, *sy) >=
                                        hi.getSExtValue();
        }
        if (!disjoint)
          return;
      }
      prev.getInductionVar().replaceAllUsesWith(next.getInductionVar());
      auto &ops = next.getBody()->getOperations();
      ops.splice(ops.begin(), prev.getBody()->getOperations(),
                 prev.getBody()->begin(),
                 prev.getBody()->getTerminator()->getIterator());
      a->moveBefore(b);
      prev.erase();
    });
  }
  void optimizeOwner(func::FuncOp fn) {
    auto foldEmptyBranches = [&] {
      fn.walk([&](scf::IfOp op) {
        if (!op.getNumResults() || !op.thenBlock() || !op.elseBlock() ||
            !op.thenBlock()->without_terminator().empty() || !op.elseBlock()->without_terminator().empty())
          return;
        OpBuilder b(op);
        for (auto [res, yes, no] : llvm::zip(op.getResults(), op.thenYield().getOperands(), op.elseYield().getOperands())) {
          Value v = yes == no ? yes : b.createOrFold<arith::SelectOp>(op.getLoc(), op.getCondition(), yes, no);
          res.replaceAllUsesWith(v);
        }
        op.erase();
      });
    };
    if (fn.walk([&](Operation *op) {
            auto outer = dyn_cast_or_null<scf::ForOp>(op->getParentOp());
            return (op->getName().stripDialect() == "lane_sum" ||
                    (dialect == "block" && op->hasAttr("kir.reduce_fold") && outer &&
                     !outer.getNumResults() &&
                     llvm::hasSingleElement(outer.getBody()->getOps<memref::StoreOp>())))
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          }).wasInterrupted())
      exposePanelArithmetic(fn);
    auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
    if (!abi)
      llvm::consumeError(abi.takeError());
    auto disjointWrites = [&](const DenseSet<Value> &written, Value read) {
      auto isOutput = [&](Value v) {
        auto arg = dyn_cast<BlockArgument>(v);
        return abi && arg && arg.getOwner() == &fn.front() &&
               (*abi->getAsArray())[arg.getArgNumber()]
                       .getAsObject()
                       ->getString("direction") == "Out";
      };
      if (llvm::all_of(written,
                       [&](Value v) { return v != read && isOutput(v); }))
        return true;
      auto group = [&](Value view) -> std::optional<int64_t> {
        auto arg = dyn_cast<BlockArgument>(view);
        if (!arg || !facts || arg.getArgNumber() >= facts->arguments.size())
          return {};
        auto *desc = facts->arguments[arg.getArgNumber()].getAsObject();
        return desc ? desc->getInteger("alias_group") : std::nullopt;
      };
      auto r = group(read);
      return r && *r >= 0 && llvm::all_of(written, [&](Value v) {
               auto w = group(v);
               return w && *w >= 0 && w != r;
             });
    };
    IRRewriter rw(fn.getContext());
    if (residentMembers)
      fn.walk([&](scf::ForOp loop) {
        if (!loop.getNumResults() &&
            matchPattern(loop.getLowerBound(), m_Zero()) &&
            matchPattern(loop.getUpperBound(), m_One()) &&
            matchPattern(loop.getStep(), m_One()))
          (void)loop.promoteIfSingleIteration(rw);
      });
    DominanceInfo dom(fn);
    eliminateCommonSubExpressions(rw, dom, fn);
    // SCF builds its body before attaching the loop to the parent. Resolve
    // slice clipping and singleton broadcasts once every induction has bounds.
    SmallVector<Operation *> indices;
    fn.walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isa<arith::CmpIOp, arith::SelectOp, arith::MaxSIOp, arith::MinSIOp>(op))
        indices.push_back(op);
    });
    for (auto *op : indices) {
      Value replacement;
      if (auto s = dyn_cast<arith::SelectOp>(op)) {
        auto c = getConstantIntValue(s.getCondition());
        if (c) replacement = *c != 0 ? s.getTrueValue() : s.getFalseValue();
        else if (s.getTrueValue() == s.getFalseValue()) replacement = s.getTrueValue();
        else if (auto eq = s.getCondition().getDefiningOp<arith::CmpIOp>();
                 eq && eq.getPredicate() == arith::CmpIPredicate::eq &&
                 ((eq.getLhs() == s.getFalseValue() && eq.getRhs() == s.getTrueValue()) ||
                  (eq.getRhs() == s.getFalseValue() && eq.getLhs() == s.getTrueValue())))
          replacement = s.getFalseValue();
        else if (auto nested = s.getFalseValue().getDefiningOp<arith::SelectOp>();
                 nested && nested.getCondition() == s.getCondition() && nested.getTrueValue() == s.getTrueValue())
          replacement = nested;
        else if (matchPattern(s.getTrueValue(), m_Zero()) && s.getType().isIndex()) {
          auto iv = dyn_cast<BlockArgument>(s.getFalseValue());
          auto loop = iv ? dyn_cast<scf::ForOp>(iv.getOwner()->getParentOp()) : scf::ForOp{};
          auto eq = s.getCondition().getDefiningOp<arith::CmpIOp>();
          if (loop && iv == loop.getInductionVar() && eq && eq.getPredicate() == arith::CmpIPredicate::eq &&
              matchPattern(loop.getLowerBound(), m_Zero()) && matchPattern(loop.getStep(), m_One()) &&
              ((eq.getLhs() == loop.getUpperBound() && matchPattern(eq.getRhs(), m_One())) ||
               (eq.getRhs() == loop.getUpperBound() && matchPattern(eq.getLhs(), m_One()))))
            replacement = iv;
        }
      } else if (auto c = dyn_cast<arith::CmpIOp>(op)) {
        if (c.getLhs().getType().isIndex() && c.getPredicate() == arith::CmpIPredicate::slt &&
            matchPattern(c.getRhs(), m_Zero()) && Element::ownerMaximum(c.getLhs(), facts ? &*facts : nullptr)) {
          rw.setInsertionPoint(op);
          replacement = rw.create<arith::ConstantIntOp>(op->getLoc(), 0, 1);
        }
      } else if (op->getResult(0).getType().isIndex()) {
        for (unsigned i : {0u, 1u}) {
          auto bound = getConstantIntValue(op->getOperand(1 - i));
          auto upper = Element::ownerMaximum(op->getOperand(i), facts ? &*facts : nullptr);
          if (bound && upper && (isa<arith::MinSIOp>(op) ? *upper <= *bound : *bound <= 0))
            replacement = op->getOperand(i);
        }
      }
      if (replacement) rw.replaceOp(op, replacement);
    }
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
        auto lower = Element::minimumTileLength(loop.getUpperBound(), facts ? &*facts : nullptr);
        if (lower && *lower > 0)
          nonempty = true;
      }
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
      DenseSet<Value> written;
      bool unknownWrite = loop.walk([&](Operation *op) {
                                if (auto st = dyn_cast<memref::StoreOp>(op))
                                  written.insert(st.getMemref());
                                else if (!readView(op) &&
                                         !isa<scf::ForOp, scf::IfOp,
                                              scf::WhileOp>(op) &&
                                         !isMemoryEffectFree(op))
                                  return WalkResult::interrupt();
                                return WalkResult::advance();
                              })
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
            auto inner = dyn_cast<scf::ForOp>(inst);
            bool sameTripRange = inner && inner.getLowerBound() == loop.getLowerBound() &&
                                 inner.getUpperBound() == loop.getUpperBound() && inner.getStep() == loop.getStep();
            if (unknownWrite)
              return false;
            if (!nonempty && !sameTripRange) {
              // A complete row of a bound input is readable on a zero-trip
              // path if its owner coordinates are within that input's shape.
              // Keep indirect reads and local allocations under their guards.
              if (dialect != "block" ||
                  inst->getName().stripDialect() != "slice_read")
                return false;
              Value view = inst->getOperand(0);
              auto arg = dyn_cast<BlockArgument>(view);
              auto axis = inst->getAttrOfType<IntegerAttr>("axis");
              auto mem = dyn_cast<MemRefType>(view.getType());
              if (!arg || arg.getOwner() != &fn.front() || !axis || !mem ||
                  axis.getInt() != mem.getRank() - 1 ||
                  inst->getNumOperands() != mem.getRank())
                return false;
              auto *bound = facts ? &*facts : nullptr;
              if (boundExtent(view, axis.getInt(), bound).value_or(0) <= 0)
                return false;
              for (auto [dim, coord] :
                   llvm::enumerate(inst->getOperands().drop_front())) {
                auto end = boundExtent(view, dim, bound);
                auto last = Element::ownerMaximum(coord, bound);
                if (!end || !last || *last >= *end)
                  return false;
              }
            }
            return !inst->walk([&](Operation *nested) {
                          if (auto view = readView(nested)) {
                            if (!written.empty() &&
                                (written.contains(view) ||
                                 !disjointWrites(written, view)))
                              return WalkResult::interrupt();
                            return WalkResult::advance();
                          }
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
    fusePublications(fn);
    dom.invalidate();
    eliminateCommonSubExpressions(rw, dom, fn);
    widenMemberLoops(fn, dialect, facts ? &*facts : nullptr,
                     std::max(residentMembers, foldMembers));
    if (dialect == "block" && residentMembers)
      foldEmptyBranches();
    fn.walk([](scf::ForOp loop) {
      loop->removeAttr("kir.contract_fold");
      loop->removeAttr("kir.ordered_members");
    });
    dom.invalidate();
    eliminateCommonSubExpressions(rw, dom, fn);
  }
  LogicalResult forall(func::FuncOp fn, Operation *loop) {
    if (loop && dialect == "block" && residentMembers && facts) {
      auto stores = loop->getRegion(0).front().without_terminator();
      for (Operation &op : llvm::make_early_inc_range(stores))
        if (op.getName().getStringRef() == "kir.view_store" &&
            independentBuckets(fn, op, &*facts))
          fusePrivateReduction(fn, op, &*facts);
    }
    if (dialect == "block" && residentMembers)
      promoteSlotLoops(fn);
    flattenState(fn);
    // If a publication does not retain the parallel induction coordinate,
    // execute the domain in source order until an injective map is proven.
    auto projected = [](Operation *region) {
      auto iv = region->getRegion(0).front().getArgument(0);
      return !region
                  ->walk([&](Operation *op) {
                    if (op->getName().getStringRef() != "kir.view_store")
                      return WalkResult::advance();
                    for (Value v : op->getOperands().drop_front(2)) {
                      if (v == iv)
                        return WalkResult::advance();
                      auto *sel = v.getDefiningOp();
                      if (sel && sel->getName().getStringRef() == "kir.map" &&
                          sel->getAttrOfType<StringAttr>("opcode") ==
                              "select" &&
                          sel->getOperand(2) == iv)
                        return WalkResult::advance();
                    }
                    return WalkResult::interrupt();
                  })
                  .wasInterrupted();
    };
    if (loop && loop->walk([](Operation *op) {
                      return op->getName().getStringRef() ==
                                     "kir.scatter_reduce"
                                 ? WalkResult::interrupt()
                                 : WalkResult::advance();
                    })
                    .wasInterrupted())
      loop = nullptr;
    if (loop && !projected(loop) &&
        !disjointCyclicRows(loop, fn, facts ? &*facts : nullptr))
      loop = nullptr;
    SmallVector<Operation *> parallelNest;
    if (loop) {
      auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
      if (!abi) return fn.emitError(llvm::toString(abi.takeError()));
      bool immutableInputs = llvm::none_of(*abi->getAsArray(), [](const llvm::json::Value &v) {
        return v.getAsObject()->getString("direction") == "InOut";
      });
      auto readOnlyInput = [&](Operation &op) {
        auto name = op.getName().getStringRef();
        if (!immutableInputs || (name != "kir.view_load" && name != "kir.gather"))
          return false;
        auto view = dyn_cast<BlockArgument>(op.getOperand(0));
        return view && view.getOwner() == &fn.front() &&
               (*abi->getAsArray())[view.getArgNumber()].getAsObject()->getString("direction") == "In";
      };
      parallelNest.push_back(loop);
      // A perfect nest of full independent axes can map to one Cartesian
      // owner space. Preserve the lexical prologue when emitting its body.
      while (true) {
        Operation *child = nullptr;
        bool pure = true;
        for (Operation &op :
             parallelNest.back()->getRegion(0).front().without_terminator()) {
          if (op.getName().getStringRef() == "kir.forall" && !child)
            child = &op;
          else if (!isMemoryEffectFree(&op) && !readOnlyInput(op))
            pure = false;
        }
        if (!pure || !child || !projected(child))
          break;
        auto *range = child->getOperand(0).getDefiningOp();
        if (!range || range->getName().getStringRef() != "kir.domain")
          break;
        auto isConst = [](Value v) {
          auto *c = v.getDefiningOp();
          return c && c->getName().getStringRef() == "kir.constant";
        };
        if (!llvm::all_of(range->getOperands(), isConst))
          break;
        auto number = [&](unsigned i) {
          return range->getOperand(i)
              .getDefiningOp()
              ->getAttrOfType<IntegerAttr>("value")
              .getInt();
        };
        if (number(0) != 0 || number(2) != 1)
          break;
        parallelNest.push_back(child);
      }
    }
    Coords bases;
    SmallVector<int64_t> axes;
    for (auto *axisLoop : parallelNest) {
      Value domain = axisLoop->getOperand(0);
      auto *r = domain.getDefiningOp();
      if (!r || r->getName().getStringRef() != "kir.domain")
        return loop->emitError("requires an iteration domain");
      auto literal = [](Value v, int64_t n) {
        auto *op = v.getDefiningOp();
        auto a = op ? op->getAttrOfType<IntegerAttr>("value") : IntegerAttr{};
        return a && a.getInt() == n;
      };
      auto *dim = r->getOperand(1).getDefiningOp();
      if (!dim || !literal(r->getOperand(0), 0) ||
          !literal(r->getOperand(2), 1)) {
        loop = nullptr;
        break;
      }
      if (dim->getName().getStringRef() == "kir.dim") {
        bases.push_back(dim->getOperand(0));
        axes.push_back(dim->getAttrOfType<IntegerAttr>("axis").getInt());
      } else {
        if (auto source = r->getAttrOfType<DenseI64ArrayAttr>("kir.bound_axis");
            source && source.size() == 2 && source[0] >= 0 &&
            source[0] < fn.getNumArguments() && source[1] >= 0 &&
            matchesExtent(r->getOperand(1), fn.getArgument(source[0]),
                          source[1], facts ? &*facts : nullptr)) {
          bases.push_back(fn.getArgument(source[0]));
          axes.push_back(source[1]);
          continue;
        }
        // Prefer the actual publication axis if several bound dimensions happen
        // to have the same size. Its ABI symbol also anchors disjoint stores.
        Value iv = axisLoop->getRegion(0).front().getArgument(0);
        bool found =
            loop->walk([&](Operation *store) {
                  if (store->getName().getStringRef() != "kir.view_store")
                    return WalkResult::advance();
                  Value dest = store->getOperand(0);
                  if (!isa<BlockArgument>(dest) ||
                      dest.getParentBlock() != &fn.front())
                    return WalkResult::advance();
                  unsigned axis = 0, slot = 2;
                  for (char kind :
                       store->getAttrOfType<StringAttr>("layout").getValue()) {
                    if (kind == 'n')
                      continue;
                    if (kind == 'i') {
                      Value coord = store->getOperand(slot);
                      // Python wraps a negative coordinate. An owner in [0,n)
                      // takes the unwrapped arm of that select on every
                      // iteration.
                      if (auto *sel = coord.getDefiningOp();
                          sel && sel->getName().getStringRef() == "kir.map" &&
                          sel->getAttrOfType<StringAttr>("opcode") ==
                              "select" &&
                          sel->getOperand(2) == iv) {
                        auto *cmp = sel->getOperand(0).getDefiningOp();
                        if (cmp && cmp->getName().getStringRef() == "kir.map" &&
                            cmp->getAttrOfType<StringAttr>("opcode") == "lt" &&
                            cmp->getOperand(0) == iv &&
                            literal(cmp->getOperand(1), 0))
                          coord = iv;
                      }
                      if (coord == iv &&
                          matchesExtent(r->getOperand(1), dest, axis,
                                        facts ? &*facts : nullptr)) {
                        bases.push_back(dest);
                        axes.push_back(axis);
                        return WalkResult::interrupt();
                      }
                    }
                    slot += (kind == 'i' || kind == 'd');
                    ++axis;
                  }
                  return WalkResult::advance();
                })
                .wasInterrupted();
        if (found)
          continue;
        for (Value arg : fn.getArguments()) {
          auto t = dyn_cast<MemRefType>(arg.getType());
          if (!t)
            continue;
          for (int64_t d = 0; d < t.getRank(); ++d)
            if (matchesExtent(r->getOperand(1), arg, d,
                              facts ? &*facts : nullptr)) {
              bases.push_back(arg);
              axes.push_back(d);
              found = true;
              break;
            }
          if (found)
            break;
        }
        if (!found) {
          loop = nullptr;
          break;
        }
      }
    }
    if (!loop) {
      // A sequential region still needs a nonempty launch anchor. Pick the
      // smallest proven nonempty axis, then execute the body only on owner 0.
      int64_t best = INT64_MAX;
      bases.clear();
      axes.clear();
      for (Value arg : fn.getArguments())
        if (auto m = dyn_cast<MemRefType>(arg.getType()))
          for (int d = 0; d < m.getRank(); ++d) {
            auto n = boundExtent(arg, d, facts ? &*facts : nullptr);
            if (n && *n > 0 && *n < best) {
              best = *n;
              bases.assign(1, arg);
              axes.assign(1, d);
            }
          }
    }
    if (bases.empty())
      return fn.emitError(
          "missing nonempty execution axis for sequential owners");
    // A rectangular, pure tensor publication can distribute its leading
    // free axes independently. Retain the final axis for a member vector.
    // Other effects could be duplicated or skipped on an empty output.
    Operation *tileStore = nullptr;
    SmallVector<unsigned> freeAxes;
    bool bucketFirst = false;
    if (loop) {
      Operation *inner = parallelNest.back();
      bool hasContraction = false;
      bool keyed = false;
      bool clean =
          !loop->walk([&](Operation *op) {
                 auto name = op->getName().getStringRef();
                 if (name == "kir.view_store") {
                   if (tileStore || op->getParentOp() != inner)
                     return WalkResult::interrupt();
                   tileStore = op;
                 } else if (name == "kir.tensor_contract") {
                   hasContraction = true;
                 } else if (name == "kir.reduce_by_key") {
                   keyed = true;
                 } else if (!llvm::is_contained(parallelNest, op) &&
                            name != "kir.view_load" && name != "kir.gather" &&
                            !isMemoryEffectFree(op)) {
                   return WalkResult::interrupt();
                 }
                 return WalkResult::advance();
               })
               .wasInterrupted();
      if (clean && hasContraction && tileStore) {
        auto layout = tileStore->getAttrOfType<StringAttr>("layout").getValue();
        Value out = tileStore->getOperand(0);
        if (layout.ends_with("aa") &&
            layout.find_first_not_of("ia") == StringRef::npos &&
            llvm::all_of(out.getUsers(), [&](Operation *op) {
              return op == tileStore ||
                     op->getName().getStringRef() == "kir.dim";
            })) {
          for (unsigned axis = 0; axis + 1 < layout.size(); ++axis) {
            if (layout[axis] != 'a' ||
                boundExtent(out, axis, facts ? &*facts : nullptr).value_or(0) <=
                    1)
              continue;
            freeAxes.push_back(axis);
            bases.push_back(out);
            axes.push_back(axis);
          }
        }
      }
      if (dialect == "block" && clean && keyed && tileStore && freeAxes.empty() &&
          llvm::all_of(fn.front().without_terminator(), [&](Operation &op) {
            return &op == loop || op.getName().getStringRef() == "kir.view_load" || isMemoryEffectFree(&op);
          }) && independentBuckets(fn, *tileStore, facts ? &*facts : nullptr)) {
        bucketFirst = true;
        unsigned axis = tileStore->getAttrOfType<StringAttr>("layout").getValue().find('a');
        freeAxes.push_back(axis);
        bases.insert(bases.begin(), tileStore->getOperand(0));
        axes.insert(axes.begin(), axis);
      }
    }
    SmallVector<Operation *> old;
    for (auto &op : fn.front().without_terminator())
      old.push_back(&op);
    Element e(old.front(), fn, facts ? &*facts : nullptr, dialect,
              residentMembers);
    auto &b = e.b;
    auto l = e.loc;
    physicalIndices(fn);
    OperationState owner(l, dialect + ".owner_space");
    owner.addOperands(bases);
    owner.addAttribute("axes", b.getDenseI64ArrayAttr(axes));
    owner.addRegion();
    auto *space = b.create(owner);
    auto &bb = space->getRegion(0).emplaceBlock();
    b.setInsertionPointToStart(&bb);
    auto &body = loop ? loop->getRegion(0).front() : fn.front();
    DenseMap<unsigned, Value> freeCoordinates;
    if (bucketFirst) {
      Value row = bb.addArgument(b.getIndexType(), l);
      freeCoordinates[freeAxes.front()] = row;
      e.nonnegative.insert(row);
    }
    if (loop)
      for (auto *axisLoop : parallelNest) {
        auto iv = axisLoop->getRegion(0).front().getArgument(0);
        auto mapped = bb.addArgument(b.getIndexType(), l);
        e.env[iv] = {mapped, {}};
        e.nonnegative.insert(mapped);
      }
    for (auto axis : freeAxes) {
      if (bucketFirst) break;
      Value v = bb.addArgument(b.getIndexType(), l);
      freeCoordinates[axis] = v;
      e.nonnegative.insert(v);
    }
    scf::IfOp leader;
    if (!loop) {
      auto iv = bb.addArgument(b.getIndexType(), l);
      Value first =
          b.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq, iv, e.index(0));
      leader = b.create<scf::IfOp>(l, first, false);
      b.setInsertionPoint(leader.thenYield());
    }
    std::function<LogicalResult(Block &)> statements;
    auto publish = [&](Operation &op) {
      if (e.publishReductionRow(op, loop))
        return;
      Value dest = op.getOperand(0), value = op.getOperand(1);
      auto layout = op.getAttrOfType<StringAttr>("layout").getValue();
      if (auto vector = e.carriedPublications.lookup(&op)) {
        OperationState s(op.getLoc(), "block.slice_write");
        s.addOperands({vector, dest});
        for (auto x : op.getOperands().drop_front(2))
          s.addOperands(e.get(x, {}));
        s.addAttribute("axis", b.getI64IntegerAttr(layout.find('a')));
        b.create(s);
        return;
      }
      Coords cs, logical;
      std::function<void(unsigned, unsigned)> nest = [&](unsigned d,
                                                         unsigned p) {
        if (d == layout.size()) {
          auto val = e.get(value, e.broadcast(value, logical));
          if (val.getType().isIndex() &&
              !cast<MemRefType>(dest.getType()).getElementType().isIndex())
            val = b.create<arith::IndexCastOp>(l, b.getI64Type(), val);
          b.create<memref::StoreOp>(l, val, dest, cs);
          return;
        }
        if (&op == tileStore && freeCoordinates.count(d)) {
          Value i = freeCoordinates.lookup(d);
          cs.push_back(i);
          logical.push_back(i);
          nest(d + 1, p);
          logical.pop_back();
          cs.pop_back();
          return;
        }
        if (layout[d] == 'i') {
          cs.push_back(e.get(op.getOperand(p), {}));
          nest(d + 1, p + 1);
          cs.pop_back();
          return;
        }
        if (layout[d] == 'n') {
          logical.push_back(e.index(0));
          nest(d + 1, p);
          logical.pop_back();
          return;
        }
        bool slice = layout[d] == 'd';
        Value n =
            slice ? e.length(op.getOperand(p)) : e.viewDim(dest, cs.size());
        auto *outer = b.getInsertionBlock();
        b.create<scf::ForOp>(
            l, e.index(0), n, e.index(1), ValueRange{},
            [&](OpBuilder &at, Location loc, Value i, ValueRange) {
              OpBuilder::InsertionGuard guard(b);
              e.enter(at, outer);
              e.nonnegative.insert(i);
              cs.push_back(slice ? e.coordinate(op.getOperand(p), i) : i);
              logical.push_back(i);
              nest(d + 1, p + slice);
              logical.pop_back();
              cs.pop_back();
              b.create<scf::YieldOp>(loc);
            });
      };
      nest(0, 2);
    };
    statements = [&](Block &block) -> LogicalResult {
      if (e.publishPointwiseSlices(block)) return success(!e.invalid);
      SmallVector<Value> allocated;
      for (auto &op : block.without_terminator()) {
        if (&op == space)
          continue;
        if (loop && llvm::is_contained(parallelNest, &op)) {
          if (failed(statements(op.getRegion(0).front())))
            return failure();
          continue;
        }
        auto n = op.getName().getStringRef();
        // Evaluate a scalar reduction where the author bound it, before
        // broadcasting it across later stores or reducing another tensor.
        if (n == "kir.reduce" && !op.use_empty() &&
            op.getResult(0).getType().isIntOrIndexOrFloat()) {
          e.get(op.getResult(0), {});
          continue;
        }
        if (n == "kir.buffer") {
          auto buf = op.getResult(0);
          auto &local = e.locals[buf];
          int64_t count = 1;
          for (auto dim : op.getOperands()) {
            APInt n;
            if (!matchPattern(e.get(dim, {}), m_ConstantInt(&n)) ||
                n.isNegative() ||
                __builtin_mul_overflow(count, n.getSExtValue(), &count) ||
                count > 4096)
              return op.emitError(
                  "private SSA buffer requires small bound extents");
            local.shape.push_back(n.getSExtValue());
          }
          auto zero = b.create<arith::ConstantOp>(
              l,
              b.getZeroAttr(cast<MemRefType>(buf.getType()).getElementType()));
          if (dialect == "cpu" && count > 1 && Element::nativePrivateElement(zero.getType()) &&
              Element::canBufferize(buf))
            local.storage = e.allocatePrivate(bb, count, zero.getType(), zero);
          else
            local.slots.assign(count, zero);
          allocated.push_back(buf);
          continue;
        }
        if (e.packLoopInput(op, bb, parallelNest))
          continue;
        if (n == "kir.reduce_by_key" && e.materializeKeys(op, bb))
          continue;
        if (n == "kir.buffer_load") {
          auto it = e.locals.find(op.getOperand(0));
          if (it == e.locals.end())
            return op.emitError("buffer is outside its lexical scope");
          e.snapshots[op.getResult(0)] = it->second;
          if (!rank(op.getResult(0))) {
            auto result = e.get(op.getResult(0), {});
            e.env[op.getResult(0)] = {result, {}};
          }
          continue;
        }
        if (n == "kir.buffer_store") {
          auto &local = e.locals[op.getOperand(0)];
          auto layout = op.getAttrOfType<StringAttr>("layout").getValue();
          if (local.storage) {
            Value at = e.linear(local, e.address(&op, {}, 2));
            auto size = e.index(cast<MemRefType>(local.storage.getType()).getNumElements());
            auto valid = b.createOrFold<arith::CmpIOp>(l, arith::CmpIPredicate::ult, at, size);
            Value value = e.get(op.getOperand(1), {});
            auto branch = b.create<scf::IfOp>(l, valid, false);
            OpBuilder::InsertionGuard guard(b);
            b.setInsertionPoint(branch.thenYield());
            e.privateWrite(local.storage, at, value);
            continue;
          }
          if (llvm::all_of(layout, [](char c) { return c == 'a'; })) {
            for (unsigned i = 0; i < local.slots.size(); ++i) {
              Coords cs;
              int64_t p = i;
              for (auto d : llvm::reverse(local.shape)) {
                cs.push_back(e.index(p % d));
                p /= d;
              }
              std::reverse(cs.begin(), cs.end());
              local.slots[i] =
                  e.get(op.getOperand(1), e.broadcast(op.getOperand(1), cs));
            }
          } else if (llvm::all_of(layout, [](char c) { return c == 'i'; })) {
            auto pos = e.linear(local, e.address(&op, {}, 2));
            auto val = e.get(op.getOperand(1), {});
            for (auto [i, slot] : llvm::enumerate(local.slots))
              slot = e.choose(b.createOrFold<arith::CmpIOp>(
                                  l, arith::CmpIPredicate::eq, pos, e.index(i)),
                              val, slot);
          } else {
            // Project each physical slot through the destination slice. The
            // guard dominates the RHS loads, including empty or clipped slices.
            for (auto [flat, slot] : llvm::enumerate(local.slots)) {
              SmallVector<int64_t> coords(local.shape.size());
              int64_t linear = flat;
              for (int d = int(coords.size()) - 1; d >= 0; --d) {
                coords[d] = linear % local.shape[d];
                linear /= local.shape[d];
              }
              Coords logical;
              Value active = b.create<arith::ConstantIntOp>(l, 1, 1);
              unsigned input = 0, p = 2;
              auto require = [&](arith::CmpIPredicate pred, Value a, Value c) {
                active = b.createOrFold<arith::AndIOp>(
                    l, active, b.createOrFold<arith::CmpIOp>(l, pred, a, c));
              };
              for (char dim : layout) {
                if (dim == 'n') {
                  logical.push_back(e.index(0));
                  continue;
                }
                auto coord = e.index(coords[input++]);
                if (dim == 'a') {
                  logical.push_back(coord);
                  continue;
                }
                auto bound = op.getOperand(p++);
                if (dim == 'i') {
                  require(arith::CmpIPredicate::eq, coord, e.get(bound, {}));
                  continue;
                }
                auto r = e.range(bound);
                APInt step;
                if (!matchPattern(r.step, m_ConstantInt(&step)) ||
                    !step.isStrictlyPositive())
                  return op.emitError("local slice requires a positive step");
                require(arith::CmpIPredicate::sge, coord, r.start);
                require(arith::CmpIPredicate::slt, coord, r.stop);
                auto offset = b.createOrFold<arith::SubIOp>(l, coord, r.start);
                require(arith::CmpIPredicate::eq,
                        b.createOrFold<arith::RemSIOp>(l, offset, r.step),
                        e.index(0));
                logical.push_back(
                    b.createOrFold<arith::DivSIOp>(l, offset, r.step));
              }
              auto value = [&]() {
                auto source = op.getOperand(1);
                return e.get(source, e.broadcast(source, logical));
              };
              APInt enabled;
              if (matchPattern(active, m_ConstantInt(&enabled))) {
                if (!enabled.isZero())
                  slot = value();
                continue;
              }
              auto *parent = b.getInsertionBlock();
              slot = b.create<scf::IfOp>(
                          l, active,
                          [&](OpBuilder &at, Location loc) {
                            OpBuilder::InsertionGuard guard(b);
                            e.enter(at, parent);
                            b.create<scf::YieldOp>(loc, value());
                          },
                          [&](OpBuilder &at, Location loc) {
                            at.create<scf::YieldOp>(loc, slot);
                          })
                         .getResult(0);
            }
          }
          continue;
        }
        if (auto cond = dyn_cast<scf::IfOp>(op);
            cond && (!e.locals.empty() || !isMemoryEffectFree(&op))) {
          auto test = e.get(cond.getCondition(), {});
          auto saved = e.slots();
          auto *outer = b.getInsertionBlock();
          LogicalResult ok = success();
          auto arm = [&](OpBuilder &at, Location loc, Block *src) {
            OpBuilder::InsertionGuard guard(b);
            e.enter(at, outer);
            e.restoreSlots(saved);
            Coords yield;
            if (src && succeeded(ok)) {
              ok = statements(*src);
              if (succeeded(ok))
                for (auto v : src->back().getOperands())
                  yield.push_back(e.get(v, {}));
            }
            llvm::append_range(yield, e.slots());
            b.create<scf::YieldOp>(loc, yield);
          };
          auto branch = b.create<scf::IfOp>(
              l, test,
              [&](OpBuilder &at, Location loc) {
                arm(at, loc, cond.thenBlock());
              },
              [&](OpBuilder &at, Location loc) {
                arm(at, loc,
                    cond.getElseRegion().empty() ? nullptr : cond.elseBlock());
              });
          if (failed(ok))
            return failure();
          for (auto [orig, v] : llvm::zip(op.getResults(), branch.getResults()))
            e.env[orig] = {v, {}};
          e.restoreSlots(branch.getResults().drop_front(op.getNumResults()));
          continue;
        }
        if (n.starts_with("kir.atomic.")) {
          auto base = op.getOperand(0);
          if (!getElementTypeOrSelf(base).isSignlessInteger(32))
            return op.emitError("owner atomic requires an i32 view");
          auto tuple = op.getOperand(1);
          auto keys = e.keys(tuple);
          unsigned dims = 0;
          for (auto k : keys)
            dims = std::max(dims, unsigned(rank(k)));
          Element::Local layout;
          int64_t count = 1;
          for (unsigned d = 0; d < dims; ++d) {
            APInt size;
            if (!matchPattern(e.keyExtent(tuple, d, dims),
                              m_ConstantInt(&size)) ||
                size.isNegative() ||
                __builtin_mul_overflow(count, size.getSExtValue(), &count) ||
                count > 4096)
              return op.emitError("owner-local atomic results require bound "
                                  "coordinate extents");
            layout.shape.push_back(size.getSExtValue());
          }
          auto kind = n.drop_front(StringRef("kir.atomic.").size());
          if (kind == "rmw")
            kind = op.getAttrOfType<StringAttr>("mode").getValue();
          SmallVector<std::pair<Value, bool>> results;
          if (kind == "compare_exchange") {
            for (auto *user : op.getUsers()) {
              if (user->getName().getStringRef() != "kir.project")
                return op.emitError("CAS record must be projected");
              auto key = user->getAttrOfType<StringAttr>("key");
              if (!key || (key != "success" && key != "old_value"))
                return op.emitError("invalid CAS projection");
              results.emplace_back(user->getResult(0), key == "success");
            }
          } else if (op.getNumResults())
            results.emplace_back(op.getResult(0), false);
          for (auto [result, flag] : results)
            if (rank(result))
              e.tensors[result] = layout;
          for (int64_t i = 0; i < count; ++i) {
            auto at = e.elementCoords(layout, i);
            Coords operands{base};
            for (Value k : keys)
              operands.push_back(e.keyIndex(k, at));
            for (Value data : op.getOperands().drop_front(2))
              operands.push_back(e.get(data, e.broadcast(data, at)));
            OperationState state(l, dialect + ".owner_atomic");
            state.addOperands(operands);
            state.addTypes(b.getI32Type());
            state.addAttribute("kind", b.getStringAttr(kind));
            state.addAttribute("ordering", op.getAttr("ordering"));
            Value old = b.create(state)->getResult(0);
            for (auto [result, flag] : results) {
              Value value = flag ? Value(b.create<arith::CmpIOp>(
                                       l, arith::CmpIPredicate::eq, old,
                                       operands[operands.size() - 2]))
                                 : old;
              if (rank(result))
                e.tensors[result].slots.push_back(value);
              else
                e.env[result] = {value, {}};
            }
          }
          continue;
        }
        if (n == "kir.scatter_reduce") {
          Value dest = op.getOperand(0);
          auto abi =
              llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
          if (!abi)
            return op.emitError() << llvm::toString(abi.takeError());
          bool inout =
              (*abi->getAsArray())[cast<BlockArgument>(dest).getArgNumber()]
                  .getAsObject()
                  ->getString("direction") == "InOut";
          Coords owners;
          auto rank = cast<MemRefType>(dest.getType()).getRank();
          std::function<void()> each = [&]() {
            if (owners.size() == rank) {
              scatterMember(e, &op, dest, owners, inout, true);
              return;
            }
            auto *outer = b.getInsertionBlock();
            b.create<scf::ForOp>(
                l, e.index(0), e.viewDim(dest, owners.size()), e.index(1),
                ValueRange{},
                [&](OpBuilder &at, Location loc, Value iv, ValueRange) {
                  OpBuilder::InsertionGuard guard(b);
                  e.enter(at, outer);
                  owners.push_back(iv);
                  each();
                  owners.pop_back();
                  b.create<scf::YieldOp>(loc);
                });
          };
          each();
          continue;
        }
        if (n == "kir.scatter_unique") {
          Value dest = op.getOperand(0), tuple = op.getOperand(1);
          auto keys = e.keys(tuple);
          unsigned dims = 0;
          for (Value k : keys)
            dims = std::max(dims, unsigned(rank(k)));
          Coords at;
          std::function<void(unsigned)> scatter = [&](unsigned d) {
            auto *outer = b.getInsertionBlock();
            if (d < dims) {
              auto size = e.keyExtent(tuple, d, dims);
              b.create<scf::ForOp>(
                  l, e.index(0), size, e.index(1), ValueRange{},
                  [&](OpBuilder &inner, Location loc, Value i, ValueRange) {
                    OpBuilder::InsertionGuard guard(b);
                    e.enter(inner, outer);
                    at.push_back(i);
                    scatter(d + 1);
                    at.pop_back();
                    b.create<scf::YieldOp>(loc);
                  });
              return;
            }
            auto valid = op.getOperand(2);
            b.create<scf::IfOp>(
                l, e.get(valid, e.broadcast(valid, at)),
                [&](OpBuilder &inner, Location loc) {
                  OpBuilder::InsertionGuard guard(b);
                  e.enter(inner, outer);
                  Coords indices;
                  for (Value k : keys)
                    indices.push_back(e.keyIndex(k, at));
                  auto src = op.getOperand(3);
                  auto x = e.get(src, e.broadcast(src, at));
                  if (x.getType().isIndex())
                    x = b.create<arith::IndexCastOp>(loc, b.getI64Type(), x);
                  b.create<memref::StoreOp>(loc, x, dest, indices);
                  b.create<scf::YieldOp>(loc);
                });
          };
          scatter(0);
          continue;
        }
        if (n == "kir.view_store") {
          publish(op);
          continue;
        }
        if (n == "kir.require") {
          APInt c;
          if (!matchPattern(e.get(op.getOperand(0), {}), m_ConstantInt(&c)) ||
              c.isZero())
            return op.emitError("unproven bound call requirement");
          continue;
        }
        if (n == "kir.assume_in_bounds")
          continue;
        if (n == "kir.forall" || isa<scf::ForOp>(op)) {
          auto scfLoop = dyn_cast<scf::ForOp>(op);
          if (e.vectorCarry(scfLoop))
            continue;
          if (dialect == "block" && residentMembers && independentMemberCarry(scfLoop, fn)) {
            e.memberCarries.insert(&op);
            continue;
          }
          if (!scfLoop && op.getNumOperands() != 1)
            return op.emitError("expected a single nested domain");
          Element::Range r =
              scfLoop ? Element::Range{e.get(scfLoop.getLowerBound(), {}),
                                       e.get(scfLoop.getUpperBound(), {}),
                                       e.get(scfLoop.getStep(), {})}
                      : e.range(op.getOperand(0));
          auto *outer = b.getInsertionBlock();
          LogicalResult ok = success();
          Coords init;
          SmallVector<Element::Local> layouts;
          // Carry narrow floating storage as raw bits. This preserves signed
          // zeros and NaN payloads across scalar loop-result transport.
          auto packBits = [&](Value x) -> Value {
            if (!integerNarrowCarry ||
                (!x.getType().isBF16() && !x.getType().isF16()))
              return x;
            return b.create<arith::ExtUIOp>(
                l, b.getI32Type(),
                b.create<arith::BitcastOp>(l, b.getI16Type(), x));
          };
          if (scfLoop)
            for (auto x : scfLoop.getInitArgs()) {
              auto t = e.capture(x);
              if (failed(t))
                return op.emitError(
                    "carried tensor requires a bound owner-local shape");
              for (Value slot : t->slots)
                init.push_back(packBits(slot));
              layouts.push_back(std::move(*t));
            }
          unsigned carried = init.size();
          auto bind = [&](ValueRange values, ValueRange state) {
            for (auto [x, t] : llvm::zip(values, layouts)) {
              unsigned size = t.slots.size();
              Coords slots;
              auto type = getElementTypeOrSelf(x);
              for (Value s : state.take_front(size))
                slots.push_back(
                    integerNarrowCarry && (type.isF16() || type.isBF16())
                        ? Value(b.create<arith::BitcastOp>(
                              l, type,
                              b.create<arith::TruncIOp>(l, b.getI16Type(), s)))
                        : s);
              if (rank(x)) {
                auto &snapshot = e.tensors[x];
                snapshot.shape = t.shape;
                snapshot.slots = std::move(slots);
              } else {
                e.env[x] = {slots.front(), {}};
              }
              state = state.drop_front(size);
            }
          };
          llvm::append_range(init, e.slots());
          auto loopOut = b.create<scf::ForOp>(
              l, r.start, r.stop, r.step, init,
              [&](OpBuilder &at, Location loc, Value i, ValueRange states) {
                OpBuilder::InsertionGuard g(b);
                e.enter(at, outer);
                if (scfLoop)
                  bind(scfLoop.getRegionIterArgs(), states);
                e.restoreSlots(states.drop_front(carried));
                auto &inner = op.getRegion(0).front();
                auto iv = inner.getArgument(0);
                e.env[iv] = {i, {}};
                APInt lb;
                if (matchPattern(r.start, m_ConstantInt(&lb)) &&
                    !lb.isNegative())
                  e.nonnegative.insert(i);
                ok = statements(inner);
                Coords yield;
                if (succeeded(ok))
                  for (auto [x, t] :
                       llvm::zip(inner.back().getOperands(), layouts))
                    for (unsigned j = 0; j < t.slots.size(); ++j)
                      yield.push_back(
                          packBits(e.get(x, e.elementCoords(t, j))));
                llvm::append_range(yield, e.slots());
                e.env.erase(iv);
                b.create<scf::YieldOp>(loc, yield);
              });
          if (failed(ok))
            return failure();
          bind(op.getResults(), loopOut.getResults());
          e.restoreSlots(loopOut.getResults().drop_front(carried));
          continue;
        }
        if (n == "kir.view_load" || n == "kir.gather") {
          auto base = dyn_cast<BlockArgument>(op.getOperand(0));
          if (!base || base.getOwner() != &fn.front())
            return op.emitError("expected external input");
          // A deferred load can only be scalarized across stores when its
          // captured view is immutable over this execution.
          if (!consumedBeforeStore(op, facts ? &*facts : nullptr) &&
              llvm::any_of(base.getUsers(), [](Operation *use) {
                auto n = use->getName().getStringRef();
                return n == "kir.view_store" || n.starts_with("kir.atomic.") ||
                       n.starts_with("kir.scatter_");
              })) {
            auto v = op.getResult(0);
            if (rank(v)) {
              auto copy = e.capture(v);
              if (failed(copy))
                return op.emitError(
                    "snapshot requires a bound owner-local shape");
              e.tensors[v] = std::move(*copy);
            } else {
              e.env[v] = {e.get(v, {}), {}};
            }
          }
          continue;
        }
        if (auto w = dyn_cast<scf::WhileOp>(op)) {
          if (failed(e.whileState(w, statements)) || e.invalid)
            return failure();
          continue;
        }
        if (!isMemoryEffectFree(&op))
          return op.emitError("unsupported ordered side effect");
      }
      for (Value buf : llvm::reverse(allocated))
        e.locals.pop_back();
      return success();
    };
    if (leader) {
      if (failed(statements(body)))
        return failure();
      b.setInsertionPointAfter(leader);
    } else
      for (auto *op : old) {
        auto n = op->getName().getStringRef();
        if (op == loop) {
          if (failed(statements(body)))
            return failure();
        } else if (n == "kir.require") {
          APInt c;
          if (!matchPattern(e.get(op->getOperand(0), {}), m_ConstantInt(&c)) ||
              c.isZero())
            return op->emitError("unproven bound call requirement");
        } else if (!isMemoryEffectFree(op) && n != "kir.view_load" &&
                   n != "kir.assume_in_bounds")
          return op->emitError("multiple effectful owner domains");
      }
    if (e.invalid)
      return failure();
    b.create(OperationState(l, dialect + ".end"));
    fn->setAttr(
        "kir.domain_arg",
        b.getI64IntegerAttr(cast<BlockArgument>(bases[0]).getArgNumber()));
    for (auto *op : llvm::reverse(old))
      op->erase();
    fn->removeAttr("kir.structured");
    optimizeOwner(fn);
    return success();
  }
  // A full key tensor supplies the parallel iteration domain for an associative
  // integer update. Read-only sources must remain independent of the writes.
  FailureOr<bool> scatterAtomics(func::FuncOp fn, Operation &scatter,
                                 ArrayRef<Operation *> originals) {
    auto dst = cast<BlockArgument>(scatter.getOperand(0));
    if (!facts || !getElementTypeOrSelf(dst).isSignlessInteger(32))
      return false;
    auto &combine = scatter.getRegion(0).front();
    auto *binary = binaryCombine(combine);
    if (!binary)
      return false;
    auto code = binary->getAttrOfType<StringAttr>("opcode").getValue();
    auto kind = llvm::StringSwitch<StringRef>(code)
                    .Case("add", "add")
                    .Case("minimum", "min")
                    .Case("maximum", "max")
                    .Case("bit_and", "and")
                    .Case("bit_or", "or")
                    .Case("bit_xor", "xor")
                    .Default("");
    if (kind.empty())
      return false;
    auto alias = [&](Value view) -> std::optional<int64_t> {
      auto arg = dyn_cast<BlockArgument>(view);
      if (!arg || arg.getArgNumber() >= facts->arguments.size())
        return {};
      auto *obj = facts->arguments[arg.getArgNumber()].getAsObject();
      return obj ? obj->getInteger("alias_group") : std::nullopt;
    };
    auto group = alias(dst);
    if (!group || *group < 0)
      return false;
    for (auto *op : originals) {
      if (op->getName().getStringRef() != "kir.view_load")
        continue;
      auto other = alias(op->getOperand(0));
      if (!other || *other < 0 || *other == *group)
        return false;
    }
    Element e(originals.front(), fn, &*facts, dialect);
    auto &b = e.b;
    auto loc = e.loc;
    auto keys = e.keys(scatter.getOperand(1));
    auto *source = keys.front().getDefiningOp();
    if (!source || source->getName().getStringRef() != "kir.view_load" ||
        !llvm::all_of(source->getAttrOfType<StringAttr>("layout").getValue(),
                      [](char c) { return c == 'a'; }))
      return false;
    Value base = source->getOperand(0);
    auto *shape = facts->shapeOf(base);
    if (!shape || shape->empty())
      return false;
    if (keys.size() != 1)
      return false;
    physicalIndices(fn);
    OperationState s(loc, dialect + ".owner_space");
    Coords captures(shape->size(), base);
    SmallVector<int64_t> axes;
    for (size_t i = 0; i < shape->size(); ++i)
      axes.push_back(i);
    s.addOperands(captures);
    s.addAttribute("axes", b.getDenseI64ArrayAttr(axes));
    s.addRegion();
    auto &body = b.create(s)->getRegion(0).emplaceBlock();
    Coords coords;
    for (size_t i = 0; i < shape->size(); ++i)
      coords.push_back(body.addArgument(b.getIndexType(), loc));
    b.setInsertionPointToStart(&body);
    auto valid = scatter.getOperand(2);
    auto mask = e.get(valid, e.broadcast(valid, coords));
    b.create<scf::IfOp>(loc, mask, [&](OpBuilder &at, Location l) {
      OpBuilder::InsertionGuard guard(b);
      e.enter(at, &body);
      auto key = e.keyIndex(keys.front(), coords);
      Value inside = b.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult, key,
                                             e.viewDim(dst, 0));
      auto *outer = b.getInsertionBlock();
      b.create<scf::IfOp>(l, inside, [&](OpBuilder &inner, Location l) {
        OpBuilder::InsertionGuard guard(b);
        e.enter(inner, outer);
        auto src = scatter.getOperand(3);
        OperationState rmw(l, dialect + ".owner_atomic");
        rmw.addOperands({dst, key, e.get(src, e.broadcast(src, coords))});
        rmw.addAttribute("ordering", b.getStringAttr("relaxed"));
        rmw.addAttribute("kind", b.getStringAttr(kind));
        rmw.addTypes(b.getI32Type());
        b.create(rmw);
        b.create<scf::YieldOp>(l);
      });
      b.create<scf::YieldOp>(l);
    });
    b.create(OperationState(loc, dialect + ".end"));
    if (e.invalid)
      return failure();
    fn->setAttr("kir.domain_arg",
                b.getI64IntegerAttr(cast<BlockArgument>(base).getArgNumber()));
    fn->removeAttr("kir.structured");
    for (auto *op : llvm::reverse(originals))
      op->erase();
    return true;
  }

  // Each destination owner combines its matching updates in source order.
  // A destination without a contribution is never written.
  void scatterMember(Element &e, Operation *op, Value dest,
                     ArrayRef<Value> owners, bool inout, bool accumulate) {
    auto &b = e.b;
    auto l = e.loc;
    auto mem = cast<MemRefType>(dest.getType());
    Value init = accumulate
                     ? (inout ? Value(b.create<memref::LoadOp>(l, dest, owners))
                              : e.get(op->getOperand(4), {}))
                     : Value(b.create<arith::ConstantOp>(
                           l, b.getZeroAttr(mem.getElementType())));
    Coords cs;
    auto key = op->getOperand(1);
    auto keys = e.keys(key);
    int dims = 0;
    for (Value k : keys)
      dims = std::max(dims, rank(k));
    // A complete iota key is injective along its source axis. For an
    // owner-computes scatter, only that owner's coordinate can contribute.
    SmallVector<Value> fixed(dims);
    for (auto [destAxis, part] : llvm::enumerate(keys)) {
      int sourceAxis = dims - rank(part);
      auto *indices = part.getDefiningOp();
      if (indices && indices->getName().getStringRef() == "kir.slice") {
        auto layout = indices->getAttrOfType<StringAttr>("layout").getValue();
        if (layout.count('a') != 1 ||
            layout.find_first_not_of("an") != StringRef::npos)
          continue;
        sourceAxis += layout.find('a');
        indices = indices->getOperand(0).getDefiningOp();
      }
      if (!indices || indices->getName().getStringRef() != "kir.indices")
        continue;
      auto *domain = indices->getOperand(0).getDefiningOp();
      if (!domain || domain->getName().getStringRef() != "kir.domain")
        continue;
      auto r = e.range(domain->getResult(0));
      auto size = boundExtent(dest, destAxis, e.facts);
      if (!size || *size <= 1 || !e.equivalent(r.start, e.index(0)) ||
          !e.equivalent(r.step, e.index(1)) ||
          !e.equivalent(r.stop, e.index(*size)) ||
          !e.equivalent(e.keyExtent(key, sourceAxis, dims), e.index(*size)))
        continue;
      fixed[sourceAxis] = owners[destAxis];
    }
    std::function<Coords(int, ValueRange)> fold = [&](int d,
                                                      ValueRange st) -> Coords {
      auto *parent = b.getInsertionBlock();
      if (d < dims) {
        if (fixed[d]) {
          cs.push_back(fixed[d]);
          auto next = fold(d + 1, st);
          cs.pop_back();
          return next;
        }
        auto loop = b.create<scf::ForOp>(
            l, e.index(0), e.keyExtent(key, d, dims), e.index(1), st,
            [&](OpBuilder &at, Location loc, Value i, ValueRange state) {
              OpBuilder::InsertionGuard guard(b);
              e.enter(at, parent);
              cs.push_back(i);
              auto next = fold(d + 1, state);
              cs.pop_back();
              b.create<scf::YieldOp>(loc, next);
            });
        return Coords(loop.getResults().begin(), loop.getResults().end());
      }
      Value valid =
          e.get(op->getOperand(2), e.broadcast(op->getOperand(2), cs));
      for (auto [k, owner] : llvm::zip(keys, owners))
        valid = b.create<arith::AndIOp>(
            l, valid,
            b.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq,
                                    e.keyIndex(k, cs), owner));
      auto update = b.create<scf::IfOp>(
          l, valid,
          [&](OpBuilder &at, Location loc) {
            OpBuilder::InsertionGuard guard(b);
            e.enter(at, parent);
            auto x = op->getOperand(3);
            Value val = e.get(x, e.broadcast(x, cs));
            if (accumulate) {
              auto &combine = op->getRegion(0).front();
              e.env[combine.getArgument(0)] = {st[0], {}};
              e.env[combine.getArgument(1)] = {val, {}};
              val = e.get(combine.back().getOperand(0), {});
            }
            b.create<scf::YieldOp>(loc, val);
          },
          [&](OpBuilder &at, Location loc) {
            at.create<scf::YieldOp>(loc, st[0]);
          });
      return {update.getResult(0), b.create<arith::OrIOp>(l, st[1], valid)};
    };
    auto result =
        fold(0, Coords{init, b.create<arith::ConstantIntOp>(l, 0, 1)});
    b.create<scf::IfOp>(l, result[1], [&](OpBuilder &at, Location loc) {
      at.create<memref::StoreOp>(loc, result[0], dest, owners);
      at.create<scf::YieldOp>(loc);
    });
  }
  // In a Cartesian scatter, an identity key is an independent output
  // partition. Traverse the indirect key once per feature, rather than
  // searching every key separately for each destination cell.
  bool featureScatter(func::FuncOp fn, Operation *op, ArrayRef<Operation *> old) {
    if (!facts || fn->hasAttr("kir.strict_numerics"))
      return false;
    Value dst = op->getOperand(0);
    auto *pair = op->getOperand(1).getDefiningOp();
    auto *valid = op->getOperand(2).getDefiningOp();
    auto *src = op->getOperand(3).getDefiningOp();
    auto is = [](Operation *v, StringRef n) { return v && v->getName().getStringRef() == n; };
    if (!is(pair, "kir.pack") || pair->getNumOperands() != 2 ||
        !is(valid, "kir.constant") || valid->getAttrOfType<IntegerAttr>("value") != BoolAttr::get(fn.getContext(), true) ||
        !is(src, "kir.view_load") || src->getAttrOfType<StringAttr>("layout") != "aa" ||
        !cast<MemRefType>(dst.getType()).getElementType().isF32())
      return false;
    auto &merge = op->getRegion(0).front();
    auto *add = binaryCombine(merge, "add");
    if (!add ||
        add->hasAttr("denormal-fp-math") ||
        (add->hasAttr("fastmath") && !hasFastMath(add, arith::FastMathFlags::reassoc)))
      return false;
    auto plane = [&](unsigned i, StringRef layout) -> Operation * {
      auto *s = pair->getOperand(i).getDefiningOp();
      return is(s, "kir.slice") && s->getAttrOfType<StringAttr>("layout") == layout
                 ? s->getOperand(0).getDefiningOp() : nullptr;
    };
    auto *keys = plane(0, "an"), *cols = plane(1, "na");
    if (!is(keys, "kir.view_load") || keys->getAttrOfType<StringAttr>("layout") != "a" ||
        !is(cols, "kir.indices"))
      return false;
    auto *range = cols->getOperand(0).getDefiningOp();
    auto lit = [&](Value v, int64_t i) {
      auto *def = v.getDefiningOp();
      return is(def, "kir.constant") && def->getAttrOfType<IntegerAttr>("value").getInt() == i;
    };
    Value values = src->getOperand(0), key = keys->getOperand(0);
    auto elem = cast<MemRefType>(key.getType()).getElementType();
    if (!is(range, "kir.domain") || !lit(range->getOperand(0), 0) ||
        !lit(range->getOperand(2), 1) ||
        !matchesExtent(range->getOperand(1), dst, 1, &*facts) ||
        !matchesExtent(range->getOperand(1), values, 1, &*facts) ||
        !cast<MemRefType>(values.getType()).getElementType().isF32() ||
        (!elem.isSignlessInteger(32) && !elem.isSignlessInteger(64)))
      return false;
    auto n = boundExtent(key, 0, &*facts);
    auto group = [&](Value v) -> std::optional<int64_t> {
      auto arg = dyn_cast<BlockArgument>(v);
      if (!arg || arg.getOwner() != &fn.front() || arg.getArgNumber() >= facts->arguments.size())
        return {};
      auto *desc = facts->arguments[arg.getArgNumber()].getAsObject();
      return desc ? desc->getInteger("alias_group") : std::nullopt;
    };
    if (!n || n != boundExtent(values, 0, &*facts) || !group(dst) || !group(key) ||
        !group(values) || group(key) == group(dst) || group(values) == group(dst))
      return false;
    OpBuilder b(old.front());
    Location loc = op->getLoc();
    OperationState owner(loc, dialect + ".owner_space");
    owner.addOperands(dst);
    owner.addAttribute("axes", b.getDenseI64ArrayAttr({1}));
    owner.addRegion();
    auto &body = b.create(owner)->getRegion(0).emplaceBlock();
    Value feature = body.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToStart(&body);
    Value rows = b.createOrFold<memref::DimOp>(loc, dst, 0);
    auto loop = b.create<scf::ForOp>(loc, b.create<arith::ConstantIndexOp>(loc, 0),
        b.create<arith::ConstantIndexOp>(loc, *n), b.create<arith::ConstantIndexOp>(loc, 1),
        ValueRange{}, [&](OpBuilder &at, Location l, Value i, ValueRange) {
          Value k = at.create<arith::IndexCastOp>(l, at.getIndexType(), at.create<memref::LoadOp>(l, key, i));
          Value x = at.create<memref::LoadOp>(l, values, ValueRange{i,feature});
          Value live = at.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult,k,rows);
          at.create<scf::IfOp>(l,live,[&](OpBuilder &nested, Location pos) {
            SmallVector<Value> address{k,feature};
            Value previous = nested.create<memref::LoadOp>(pos,dst,address);
            auto sum = nested.create<arith::AddFOp>(pos,previous,x,arith::FastMathFlags::reassoc);
            nested.create<memref::StoreOp>(pos,sum,dst,address);
            nested.create<scf::YieldOp>(pos);
          });
          at.create<scf::YieldOp>(l);
        });
    if (dialect == "block")
      loop->setAttr("block.scatter_fold", b.getUnitAttr());
    b.create(OperationState(loc, dialect + ".end"));
    fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(cast<BlockArgument>(dst).getArgNumber()));
    fn->removeAttr("kir.structured");
    for (auto *v : llvm::reverse(old)) v->erase();
    return true;
  }

  LogicalResult scatter(func::FuncOp fn, Operation *op) {
    auto dest = cast<BlockArgument>(op->getOperand(0));
    auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
    if (!abi)
      return op->emitError() << llvm::toString(abi.takeError());
    bool accumulate = op->getName().getStringRef() == "kir.scatter_reduce";
    bool inout =
        (*abi->getAsArray())[dest.getArgNumber()].getAsObject()->getString(
            "direction") == "InOut";
    SmallVector<Operation *> old;
    for (auto &i : fn.front().without_terminator()) {
      auto n = i.getName().getStringRef();
      if (&i != op && !isMemoryEffectFree(&i) && n != "kir.view_load" &&
          n != "kir.assume_in_bounds")
        return i.emitError("scatter ownership requires an isolated update");
      if ((n == "kir.view_load" || n == "kir.gather") &&
          i.getOperand(0) == dest)
        return i.emitError("scatter input aliases its publication");
      old.push_back(&i);
    }
    if (accumulate && inout) {
      if (featureScatter(fn, op, old))
        return success();
      auto selected = scatterAtomics(fn, *op, old);
      if (failed(selected))
        return failure();
      if (*selected)
        return success();
    }
    Element e(old.front(), fn, facts ? &*facts : nullptr, dialect);
    auto &b = e.b;
    Location l = e.loc;
    auto mem = cast<MemRefType>(dest.getType());
    Coords views(mem.getRank(), dest);
    SmallVector<int64_t> axes;
    for (int i = 0; i < mem.getRank(); ++i)
      axes.push_back(i);
    OperationState s(l, dialect + ".owner_space");
    s.addOperands(views);
    s.addAttribute("axes", b.getDenseI64ArrayAttr(axes));
    s.addRegion();
    auto &body = b.create(s)->getRegion(0).emplaceBlock();
    Coords owners;
    for (auto axis : axes)
      owners.push_back(body.addArgument(b.getIndexType(), l));
    b.setInsertionPointToStart(&body);
    scatterMember(e, op, dest, owners, inout, accumulate);
    b.create(OperationState(l, dialect + ".end"));
    if (e.invalid)
      return failure();
    fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(dest.getArgNumber()));
    fn->removeAttr("kir.structured");
    for (auto *i : llvm::reverse(old))
      i->erase();
    return success();
  }
  LogicalResult lower(func::FuncOp fn, Operation *program) {
    flattenState(program);
    physicalIndices(fn);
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
      else if (n == "kir.view_load" || n=="kir.gather") {
        auto base = dyn_cast<BlockArgument>(op.getOperand(0));
        if (!base || args[base.getArgNumber()].getAsObject()->getString(
                         "direction") != "In")
          return op.emitError("panel input must be read-only");
      } else if (n != "kir.require" && n!="kir.assume_in_bounds" && !isa<scf::WhileOp>(op) &&
                 !isMemoryEffectFree(&op))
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
    if (residentMembers && shared >= 3 && shared == dims(domain).size() &&
        llvm::all_of(stores, [&](Operation *s) {
          auto layout = s->getAttrOfType<StringAttr>("layout").getValue();
          auto bound = boundExtent(s->getOperand(0), shared - 1, facts ? &*facts : nullptr);
          if (!bound || *bound <= 1 || *bound > residentMembers ||
              dims(s).size() != shared || layout.find_first_not_of("a") != StringRef::npos)
            return false;
          // A full row of a contraction consuming another contraction shares
          // the inner product across its free output columns.
          DenseSet<Value> beforeProduct, insideProduct;
          std::function<bool(Value, bool)> chain = [&](Value v, bool product) {
            if (!(product ? insideProduct : beforeProduct).insert(v).second) return false;
            auto *def = v.getDefiningOp();
            if (!def) return false;
            auto name = def->getName().getStringRef();
            if (name == "kir.tensor_contract" && product) return true;
            if (name != "kir.tensor_contract" && name != "kir.map" && name != "kir.transpose" &&
                name != "kir.slice") return false;
            return llvm::any_of(def->getOperands(), [&](Value x) {
              return chain(x, product || name == "kir.tensor_contract");
            });
          };
          return chain(s->getOperand(1), false);
        }))
      --shared;
    if (!shared) {
      auto it = llvm::find_if(stores, [&](Operation *store) {
        return dims(store).size() == 1 && dims(store)[0].getAsInteger() == 1;
      });
      if (it == stores.end())
        return domain->emitError("no shared independent publication axis");
      domain = *it;
    }
    Element e(program, fn, facts ? &*facts : nullptr, dialect, residentMembers);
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
          Value val = e.get(store->getOperand(1), at);
          if (val.getType().isIndex() &&
              !cast<MemRefType>(dest.getType()).getElementType().isIndex())
            val = b.create<arith::IndexCastOp>(l, b.getI64Type(), val);
          b.create<memref::StoreOp>(l, val, dest, cs);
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

    optimizeOwner(fn);
    return success();
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<memref::MemRefDialect, scf::SCFDialect, arith::ArithDialect,
                    math::MathDialect, tensor::TensorDialect>();
  }

  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn->hasAttr("kir.structured")) {
        fuseIndependentDomains(fn);
        Operation *parallel = nullptr, *indirect = nullptr;
        bool algebra = false, sequence = false;
        for (auto &op : fn.front().without_terminator()) {
          if (op.getName().getStringRef().starts_with("kir.atomic.") ||
              op.getName().getStringRef() == "kir.buffer")
            sequence = true;
          if (isa<scf::WhileOp, scf::ForOp, scf::IfOp>(op)) {
            algebra = true;
            sequence |= !isMemoryEffectFree(&op) && op.walk([](Operation *nested) {
              if (auto effects = dyn_cast<MemoryEffectOpInterface>(nested);
                  effects && effects.hasEffect<MemoryEffects::Write>())
                return WalkResult::interrupt();
              return WalkResult::advance();
            }).wasInterrupted();
          }
          if (op.getName().getStringRef() == "kir.forall") {
            sequence |= parallel != nullptr;
            parallel = &op;
          }
          if (op.getName().getStringRef() == "kir.view_store" &&
              op.getAttrOfType<StringAttr>("layout").getValue().contains('d'))
            sequence = true;
          if (op.getName().getStringRef() == "kir.scatter_reduce" ||
              op.getName().getStringRef() == "kir.scatter_unique")
            indirect = &op;
          if (llvm::is_contained(
                  ArrayRef<StringRef>{"kir.reduce", "kir.scan",
                                      "kir.reduce_by_key", "kir.gather",
                                      "kir.tensor_contract", "kir.require",
                                      "kir.assume_in_bounds", "kir.sparse_contract",
                                      "kir.tensor_scaled_contract",
                                      "kir.philox_uniform", "kir.random_bits"},
                  op.getName().getStringRef()))
            algebra = true;
        }
        if (sequence) {
          if (failed(forall(fn, nullptr)))
            return signalPassFailure();
          continue;
        }
        if (parallel) {
          if (!(selectIndexed &&
                selectIndexedRows(fn, parallel, dialect, facts ? &*facts : nullptr)) &&
              failed(forall(fn, partitionIndirectStore(parallel))))
            return signalPassFailure();
          continue;
        }
        if (indirect) {
          if (failed(scatter(fn, indirect)))
            return signalPassFailure();
          continue;
        }
        if (algebra) {
          OpBuilder b(&fn.front().front());
          OperationState st(fn.getLoc(), dialect + ".panel_program");
          st.addRegion();
          auto *program = b.create(st);
          auto &body = program->getRegion(0).emplaceBlock();
          body.getOperations().splice(body.end(), fn.front().getOperations(),
                                      std::next(program->getIterator()),
                                      fn.front().back().getIterator());
          b.setInsertionPointToEnd(&body);
          b.create(OperationState(fn.getLoc(), dialect + ".end"));
          fn->removeAttr("kir.structured");
        }
      }
      auto *root = &fn.front().front();
      if (root->getName().stripDialect() == "panel_program" &&
          failed(lower(fn, root)))
        return signalPassFailure();
    }
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      auto &root = fn.front().front();
      if (root.getName().stripDialect() != "owner_space" ||
          !llvm::any_of(fn.getArgumentTypes(),
                        [](Type t) { return t.isIndex(); }))
        continue;
      OpBuilder b = OpBuilder::atBlockBegin(&root.getRegion(0).front());
      auto signature = fn->getAttrOfType<StringAttr>("kir.abi");
      auto physical = llvm::json::parse(signature);
      if (!physical) {
        fn.emitError() << llvm::toString(physical.takeError());
        return signalPassFailure();
      }
      for (auto arg : fn.getArguments()) {
        if (!arg.getType().isIndex())
          continue;
        arg.setType(b.getI64Type());
        auto asIndex =
            b.create<arith::IndexCastOp>(arg.getLoc(), b.getIndexType(), arg);
        arg.replaceAllUsesExcept(asIndex, asIndex);
        // CPU host frames have a full-width integer slot. Preserve the
        // author's signed index bits across that slot, including negatives.
        if (dialect == "cpu")
          (*(*physical->getAsArray())[arg.getArgNumber()]
                .getAsObject())["dtype"] = "u64";
      }
      if (dialect == "cpu") {
        fn->setAttr("kir.public_abi", signature);
        std::string encoded;
        llvm::raw_string_ostream(encoded) << *physical;
        fn->setAttr("kir.abi", b.getStringAttr(encoded));
      }
      fn.setType(b.getFunctionType(fn.front().getArgumentTypes(),
                                   fn.getResultTypes()));
    }
  }
};
} // namespace
void lowerPanelOwners(OpPassManager &pm, StringRef dialect,
                      const CallFacts *facts, bool integerNarrowCarry,
                      int64_t residentMembers, int64_t foldMembers,
                      bool selectIndexed) {
  pm.addPass(std::make_unique<PanelOwners>(dialect, facts, integerNarrowCarry,
                                           residentMembers, foldMembers,
                                           selectIndexed));
}
} // namespace intentdsl::kir
