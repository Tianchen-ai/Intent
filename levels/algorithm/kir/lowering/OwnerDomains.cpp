#include "OwnerDomains.h"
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
namespace {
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

std::optional<int64_t> domainLiteral(Value value) {
  auto op = value.getDefiningOp<Constant>();
  auto attr = op ? dyn_cast<IntegerAttr>(op.getValue()) : IntegerAttr{};
  return attr ? std::optional(attr.getInt()) : std::nullopt;
}

bool usesOwnerCoordinate(Value coord, Value iv, bool checkWrap) {
  if (coord == iv)
    return true;
  auto select = coord.getDefiningOp<Map>();
  if (!select || select.getOpcode() != "select" ||
      select.getInputs()[2] != iv)
    return false;
  if (!checkWrap)
    return true;
  auto lt = select.getInputs()[0].getDefiningOp<Map>();
  return lt && lt.getOpcode() == "lt" && lt.getInputs()[0] == iv &&
         domainLiteral(lt.getInputs()[1]) == 0;
}

bool retainsOwnerCoordinate(Forall loop) {
  Value iv = loop.getBody().front().getArgument(0);
  return !loop.walk([&](view_store store) {
    return llvm::any_of(store.getCoordinates(), [&](Value coord) {
      return usesOwnerCoordinate(coord, iv, false);
    }) ? WalkResult::advance() : WalkResult::interrupt();
  }).wasInterrupted();
}

std::optional<OwnerDomain::Axis>
findOwnerAxis(func::FuncOp fn, Forall root, Forall loop, Range domain,
              const CallFacts *facts) {
  Value end = domain.getHi();
  if (!end.getDefiningOp() || domainLiteral(domain.getLo()) != 0 ||
      domainLiteral(domain.getStep()) != 1)
    return {};
  if (auto dim = end.getDefiningOp<Extent>())
    return OwnerDomain::Axis{dim.getInput(), int64_t(dim.getAxis())};
  if (auto source = domain->getAttrOfType<DenseI64ArrayAttr>("kir.bound_axis");
      source && source.size() == 2 && source[0] >= 0 &&
      source[0] < fn.getNumArguments() && source[1] >= 0 &&
      matchesExtent(end, fn.getArgument(source[0]), source[1], facts))
    return OwnerDomain::Axis{fn.getArgument(source[0]), source[1]};

  // A matching publication axis retains the ABI binding when several
  // inputs happen to have the same extent.
  Value iv = loop.getBody().front().getArgument(0);
  std::optional<OwnerDomain::Axis> publication;
  root.walk([&](view_store store) {
    auto dest = dyn_cast<BlockArgument>(store.getBase());
    if (!dest || dest.getOwner() != &fn.front())
      return WalkResult::advance();
    unsigned axis = 0, slot = 0;
    for (char kind : store.getLayout()) {
      if (kind == 'n')
        continue;
      if (kind == 'i' && usesOwnerCoordinate(store.getCoordinates()[slot], iv, true) &&
          matchesExtent(end, dest, axis, facts)) {
        publication = OwnerDomain::Axis{dest, axis};
        return WalkResult::interrupt();
      }
      slot += kind == 'i' || kind == 'd';
      ++axis;
    }
    return WalkResult::advance();
  });
  if (publication)
    return publication;
  for (Value arg : fn.getArguments())
    if (auto mem = dyn_cast<MemRefType>(arg.getType()))
      for (int64_t axis = 0; axis < mem.getRank(); ++axis)
        if (matchesExtent(end, arg, axis, facts))
          return OwnerDomain::Axis{arg, axis};
  return {};
}

void addPublicationAxes(OwnerDomain &owner, func::FuncOp fn, bool block,
                        const CallFacts *facts) {
  Forall outer = owner.parallel.front(), inner = owner.parallel.back();
  bool hasContraction = false, keyed = false;
  view_store publication;
  if (outer.walk([&](Operation *op) {
        if (auto store = dyn_cast<view_store>(op)) {
          if (publication || store->getParentOp() != inner)
            return WalkResult::interrupt();
          publication = store;
        } else if (isa<tensor_contract>(op)) {
          hasContraction = true;
        } else if (isa<reduce_by_key>(op)) {
          keyed = true;
        } else if (!isa<view_load, Gather>(op) && !isMemoryEffectFree(op)) {
          auto loop = dyn_cast<Forall>(op);
          if (!loop || !llvm::is_contained(owner.parallel, loop))
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
      }).wasInterrupted() || !publication)
    return;

  auto layout = publication.getLayout();
  Value out = publication.getBase();
  // Distribute only a pure rectangular publication. Keep the last axis
  // local so it can be formed as a member vector.
  if (hasContraction && layout.ends_with("aa") &&
      layout.find_first_not_of("ia") == StringRef::npos &&
      llvm::all_of(out.getUsers(), [&](Operation *use) {
        return use == publication || isa<Extent>(use);
      })) {
    for (unsigned axis = 0; axis + 1 < layout.size(); ++axis) {
      if (layout[axis] != 'a' || boundExtent(out, axis, facts).value_or(0) <= 1)
        continue;
      owner.freeAxes.push_back(axis);
      owner.axes.push_back({out, axis});
    }
  }

  if (block && keyed && owner.freeAxes.empty() &&
      llvm::all_of(fn.front().without_terminator(), [&](Operation &op) {
        return &op == outer || isa<view_load>(op) || isMemoryEffectFree(&op);
      }) && independentBuckets(fn, *publication, facts)) {
    unsigned axis = layout.find('a');
    owner.bucketFirst = true;
    owner.freeAxes.push_back(axis);
    owner.axes.insert(owner.axes.begin(), {out, axis});
  }
  owner.tiledStore = publication;
}
} // namespace

// A chain ending in a scalar store is evaluated completely before that
// store. Its input slice can be read on demand if no other mutation crosses
// the chain. A tensor store can interleave individual reads and writes.
// A pointwise update of an injective slice reads each old element before
// overwriting that same element. Other views and remapped reads need a snapshot.
static bool samePointwiseSlice(Operation &load, Operation &store, const CallFacts *facts) {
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
static bool independentPublicationStorage(func::FuncOp fn, Operation &store,
                                          const CallFacts *facts) {
  auto layout = store.getAttrOfType<StringAttr>("layout").getValue();
  if (!facts)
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
  return true;
}

bool independentBuckets(func::FuncOp fn, Operation &store, const CallFacts *facts) {
  auto layout = store.getAttrOfType<StringAttr>("layout").getValue();
  if (layout.count('a') != 1 || layout.find_first_not_of("ia") != StringRef::npos ||
      !independentPublicationStorage(fn, store, facts))
    return false;
  Value dst = store.getOperand(0);
  return llvm::all_of(dst.getUsers(), [&](Operation *use) {
    return use == &store || use->getName().getStringRef() == "kir.dim" ||
           (samePointwiseSlice(*use, store, facts) && consumedBeforeStore(*use, facts));
  });
}

std::optional<int64_t> ownerSliceWidth(Value slice, Value owner) {
  auto *domain = slice.getDefiningOp();
  if (!domain || domain->getName().getStringRef() != "kir.slice_domain" ||
      domain->getNumOperands() != 3 ||
      domain->getAttrOfType<StringAttr>("bounds") != "lu")
    return {};
  Value lo = domain->getOperand(1);
  auto end = domain->getOperand(2).getDefiningOp<Map>();
  if (!end || end.getOpcode() != "add" || end.getInputs()[0] != lo)
    return {};
  auto width = domainLiteral(end.getInputs()[1]);
  if (!width || *width <= 0)
    return {};
  if (*width == 1 && lo == owner)
    return width;
  auto start = lo.getDefiningOp<Map>();
  if (start && start.getOpcode() == "mul" && start.getInputs()[0] == owner &&
      domainLiteral(start.getInputs()[1]) == width)
    return width;
  return {};
}

namespace {
bool retainsOwnerSlice(Forall loop, OwnerDomain &domain, const CallFacts *facts) {
  auto range = loop.getDomain().getDefiningOp<Range>();
  if (!range || domainLiteral(range.getLo()) != 0 || domainLiteral(range.getStep()) != 1)
    return false;
  auto count = domainLiteral(range.getHi());
  if (!count || *count <= 0)
    return false;
  Value owner = loop.getBody().front().getArgument(0);
  SmallVector<Operation *> publications;
  auto matched = !loop.walk([&](Operation *op) {
    auto store = dyn_cast<view_store>(op);
    if (!store)
      return isa<Forall, scf::ForOp, scf::IfOp, view_load, Gather>(op) ||
                     isMemoryEffectFree(op)
                 ? WalkResult::advance() : WalkResult::interrupt();
    auto dst = store.getBase();
    if (store.getLayout().find_first_not_of("iad") != StringRef::npos ||
        !llvm::all_of(dst.getUsers(), [&](Operation *use) {
          return use == store || isa<Extent>(use);
        }) || !independentPublicationStorage(
                   loop->getParentOfType<func::FuncOp>(), *store, facts))
      return WalkResult::interrupt();
    // Each enclosing owner also needs an independent coordinate in this
    // publication. The slice below proves separation on its own axis.
    for (auto outer : domain.parallel) {
      Value iv = outer.getBody().front().getArgument(0);
      if (!llvm::any_of(store.getCoordinates(),
                       [&](Value v) { return usesOwnerCoordinate(v, iv, true); }))
        return WalkResult::interrupt();
    }
    unsigned coordinate = 0;
    for (auto [axis, kind] : llvm::enumerate(store.getLayout())) {
      if (kind == 'i') {
        ++coordinate;
      } else if (kind == 'd') {
        Value range = store.getCoordinates()[coordinate++];
        auto width = ownerSliceWidth(range, owner);
        if (width && *count <= INT64_MAX / *width &&
            matchesExtent(range.getDefiningOp()->getOperand(0), dst, axis, facts) &&
            boundExtent(dst, axis, facts).value_or(0) >= *count * *width) {
          publications.push_back(store);
          return WalkResult::advance();
        }
      }
    }
    return WalkResult::interrupt();
  }).wasInterrupted();
  if (matched)
    domain.slicePublications.insert(publications.begin(), publications.end());
  return matched;
}
} // namespace

FailureOr<OwnerDomain> analyzeOwnerDomain(func::FuncOp fn, Forall root,
                                        bool block, const CallFacts *facts) {
  OwnerDomain owner;
  if (root && (root.walk([](scatter_reduce) {
                       return WalkResult::interrupt();
                     }).wasInterrupted() ||
               (!retainsOwnerCoordinate(root) && !disjointCyclicRows(root, fn, facts))))
    root = {};
  if (root) {
    auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
    if (!abi) {
      fn.emitError(llvm::toString(abi.takeError()));
      return failure();
    }
    bool immutableInputs = llvm::none_of(*abi->getAsArray(), [](const auto &v) {
      return v.getAsObject()->getString("direction") == "InOut";
    });
    auto readOnlyInput = [&](Operation &op) {
      if (!immutableInputs || !isa<view_load, Gather>(op))
        return false;
      auto view = dyn_cast<BlockArgument>(op.getOperand(0));
      return view && view.getOwner() == &fn.front() &&
             (*abi->getAsArray())[view.getArgNumber()]
                 .getAsObject()->getString("direction") == "In";
    };
    owner.parallel.push_back(root);
    // A perfect nest with a pure or read-only prologue can share the
    // Cartesian owner domain.
    while (true) {
      Forall child;
      bool pure = true;
      for (Operation &op : owner.parallel.back().getBody().front().without_terminator()) {
        if (isa<Forall>(op) && !child)
          child = cast<Forall>(op);
        else if (!isMemoryEffectFree(&op) && !readOnlyInput(op))
          pure = false;
      }
      if (!pure || !child ||
          (!retainsOwnerCoordinate(child) &&
           !(block && immutableInputs && retainsOwnerSlice(child, owner, facts))))
        break;
      auto range = child.getDomain().getDefiningOp<Range>();
      if (!range || domainLiteral(range.getLo()) != 0 ||
          !range.getHi().getDefiningOp<Constant>() ||
          domainLiteral(range.getStep()) != 1)
        break;
      owner.parallel.push_back(child);
    }
    for (Forall loop : owner.parallel) {
      auto range = loop.getDomain().getDefiningOp<Range>();
      if (!range) {
        root.emitError("requires an iteration domain");
        return failure();
      }
      auto axis = findOwnerAxis(fn, root, loop, range, facts);
      if (!axis)
        break;
      owner.axes.push_back(*axis);
    }
    if (owner.axes.size() == owner.parallel.size()) {
      addPublicationAxes(owner, fn, block, facts);
      return owner;
    }
    owner.axes.clear();
    owner.slicePublications.clear();
  }

  // Execute effects in source order on owner zero. The smallest known
  // nonempty view dimension supplies the launch domain.
  int64_t best = INT64_MAX;
  owner.serial = true;
  for (Value arg : fn.getArguments())
    if (auto mem = dyn_cast<MemRefType>(arg.getType()))
      for (int64_t axis = 0; axis < mem.getRank(); ++axis)
        if (auto n = boundExtent(arg, axis, facts); n && *n > 0 && *n < best) {
          best = *n;
          owner.axes.assign(1, {arg, axis});
        }
  if (owner.axes.empty()) {
    fn.emitError("missing nonempty execution axis for sequential owners");
    return failure();
  }
  return owner;
}

} // namespace intentdsl::kir
