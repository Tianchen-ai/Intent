// Collapse a specialized leading iteration space when all of its indexing
// maps project the same ordered prefix. As in linalg dimension collapsing,
// matching sizes alone are insufficient (consider a broadcast over one axis).
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/CheckedArithmetic.h"

using namespace mlir;
using namespace compilerinfra;
namespace {
bool named(Operation *op, StringRef name) {
  return op && op->getName().getStringRef() == name;
}
std::optional<int64_t> literal(Value value) {
  auto *op = value.getDefiningOp();
  if (named(op, "kir.constant"))
    if (auto attr = op->getAttrOfType<IntegerAttr>("value"))
      return attr.getInt();
  return {};
}

// A one-point domain whose induction variable is unused executes its body
// exactly once. Keep operations in place relative to the enclosing block.
bool inlineUnitOwner(Operation *op) {
  if (!named(op, "kir.forall"))
    return false;
  auto *range = op->getOperand(0).getDefiningOp();
  Block &body = op->getRegion(0).front();
  if (!named(range, "kir.domain") || literal(range->getOperand(0)) != 0 ||
      literal(range->getOperand(1)) != 1 ||
      literal(range->getOperand(2)) != 1 || !body.getArgument(0).use_empty())
    return false;
  op->getBlock()->getOperations().splice(op->getIterator(), body.getOperations(),
                                         body.begin(),
                                         body.getTerminator()->getIterator());
  op->erase();
  return true;
}

// Work on a private clone. Nothing is published unless all edges, including
// region yields and writes, agree on the new iteration space.
class Collapse {
public:
  explicit Collapse(func::FuncOp fn) : fn(fn), builder(fn.getContext()) {}

  bool run(const llvm::json::Array &facts) {
    if (facts.size() != fn.getNumArguments() || !fn->hasAttr("kir.structured"))
      return false;
    auto abiAttr = fn->getAttrOfType<StringAttr>("kir.abi");
    if (!abiAttr)
      return false;
    auto abi = llvm::json::parse(abiAttr);
    if (!abi) {
      llvm::consumeError(abi.takeError());
      return false;
    }
    auto *slots = abi->getAsArray();
    if (!slots || slots->size() != facts.size())
      return false;
    std::optional<int64_t> commonRank;
    for (auto [i, arg] : llvm::enumerate(fn.getArguments())) {
      const auto *fact = facts[i].getAsObject();
      auto n = fact ? fact->getInteger("batch_rank") : std::nullopt;
      if (!n)
        continue;
      if (commonRank && commonRank != n)
        return false;
      commonRank = n;
      auto view = dyn_cast<MemRefType>(arg.getType());
      if (!view || *n < 0 || *n == 1 || *n > view.getRank() ||
          !fact->getArray("shape") || !fact->getArray("strides"))
        return false;
      auto shape = view.getShape().take_front(*n);
      auto &actual = *fact->getArray("shape");
      auto &strides = *fact->getArray("strides");
      if (actual.size() != unsigned(view.getRank()) ||
          actual.size() != strides.size())
        return false;
      int64_t extent = 1;
      std::optional<int64_t> previous;
      for (auto [axis, size] : llvm::enumerate(shape)) {
        auto stride = strides[axis].getAsInteger();
        if (!stride || size <= 0 || actual[axis].getAsInteger() != size)
          return false;
        if (size == 1)
          continue;
        if (previous && llvm::checkedMul<int64_t>(size, *stride) != previous)
          return false;
        auto product = llvm::checkedMul<int64_t>(size, extent);
        if (!product)
          return false;
        extent = *product;
        previous = stride;
      }
      if (!prefix.empty() && ArrayRef<int64_t>(prefix) != shape)
        return false;
      prefix.assign(shape.begin(), shape.end());
      linearSize = extent;
      packed.insert(arg);
      auto *slot = (*slots)[i].getAsObject();
      if (!slot || !slot->getArray("dims") ||
          slot->getArray("dims")->size() != actual.size())
        return false;
      llvm::json::Array dims{linearSize};
      for (size_t axis = *n; axis < actual.size(); ++axis)
        dims.push_back((*slot->getArray("dims"))[axis]);
      (*slot)["dims"] = std::move(dims);
    }
    if (packed.empty())
      return false;
    bool scalarView = llvm::any_of(packed, [](Value v) {
      return cast<MemRefType>(v.getType()).getRank() == 0;
    });
    // Carry aggregate reductions unchanged inside a single owner. Their
    // component-wise state need not acquire a tensor dimension.
    auto aggregateReduction = [&] {
      return fn
          .walk([](Operation *op) {
            return named(op, "kir.reduce") &&
                           isa<TupleType, intentdsl::kir::RecordType>(
                               op->getResult(0).getType())
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          })
          .wasInterrupted();
    };
    if (prefix.empty() &&
        (inlineUnitOwners() || scalarView || aggregateReduction())) {
      if (!addSingleOwner())
        return false;
    } else if (!rewriteBlock(fn.front()))
      return false;
    // A coordinate or extent escaping its indexing map would expose the
    // original rank. Successful rewrites consume all such uses.
    for (auto it = loops.rbegin(); it != loops.rend(); ++it) {
      auto &nest = *it;
      for (auto *loop : llvm::reverse(ArrayRef(nest).drop_front())) {
        Block &body = loop->getRegion(0).front();
        eraseDead(body);
        if (!body.getArgument(0).use_empty())
          return false;
        body.getTerminator()->erase();
        loop->getBlock()->getOperations().splice(loop->getIterator(),
                                                 body.getOperations());
        loop->erase();
      }
    }
    eraseDead(fn.front());
    for (auto &nest : loops)
      for (auto &use :
           nest.front()->getRegion(0).front().getArgument(0).getUses())
        if (!indexedUses.contains({use.getOwner(), use.getOperandNumber()}))
          return false;
    for (Operation *dim : extentUses)
      if (!legalBounds.contains(dim))
        return false;
    for (Value v : packed) {
      auto shaped = dyn_cast<ShapedType>(v.getType());
      SmallVector<int64_t> shape{linearSize};
      if (shaped)
        llvm::append_range(shape, shaped.getShape().drop_front(prefix.size()));
      if (auto view = dyn_cast<MemRefType>(v.getType())) {
        SmallVector<int64_t> strides(shape.size(), ShapedType::kDynamic);
        v.setType(MemRefType::get(shape, view.getElementType(),
                                  StridedLayoutAttr::get(fn.getContext(),
                                                         ShapedType::kDynamic,
                                                         strides),
                                  view.getMemorySpace()));
      } else {
        v.setType(
            RankedTensorType::get(shape, getElementTypeOrSelf(v.getType())));
      }
    }
    fn.setType(builder.getFunctionType(fn.front().getArgumentTypes(), {}));
    fn->setAttr("kir.abi",
                builder.getStringAttr(llvm::formatv("{0}", *abi).str()));
    return true;
  }

private:
  func::FuncOp fn;
  OpBuilder builder;
  SmallVector<int64_t> prefix;
  int64_t linearSize = 0;
  DenseSet<Value> packed;
  DenseSet<Operation *> extentUses, legalBounds;
  DenseSet<std::pair<Operation *, unsigned>> indexedUses;
  SmallVector<SmallVector<Operation *>> loops;
  SmallVector<Operation *> coords;

  bool inlineUnitOwners() {
    // Keep the author's explicit single-owner computation when binding an
    // empty batch. Its physical coordinate is (), so the induction variable
    // has no uses. The logical owner introduced below indexes the new axis.
    bool found = false;
    for (Operation &op : llvm::make_early_inc_range(fn.front()))
      found |= inlineUnitOwner(&op);
    return found;
  }

  bool addSingleOwner() {
    // The empty Cartesian product has exactly one point. Make that owner
    // explicit for rank-zero row results, preserving the rank of every
    // intermediate value and evaluating the original body exactly once.
    Value owner;
    SmallVector<Operation *> accesses;
    for (auto arg : fn.getArguments()) {
      if (!packed.contains(arg))
        continue;
      if (!owner || cast<MemRefType>(arg.getType()).getRank() >
                        cast<MemRefType>(owner.getType()).getRank())
        owner = arg;
      for (auto &use : arg.getUses()) {
        auto *op = use.getOwner();
        if (use.getOperandNumber() != 0)
          return false;
        if (named(op, "kir.dim")) {
          auto axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
          op->setAttr("axis", builder.getI64IntegerAttr(axis + 1));
        } else if (named(op, "kir.view_load") || named(op, "kir.view_store")) {
          accesses.push_back(op);
        } else
          return false;
      }
    }
    if (!owner)
      return false;
    Block &entry = fn.front();
    auto first = entry.begin();
    builder.setInsertionPointToStart(&entry);
    auto create = [&](StringRef name, Type ty, ValueRange values,
                      NamedAttrList attrs = {}) {
      OperationState state(fn.getLoc(), name);
      state.addOperands(values);
      state.addTypes(ty);
      state.addAttributes(attrs);
      return builder.create(state)->getResult(0);
    };
    auto idx = builder.getIndexType();
    auto extent =
        create("kir.dim", idx, owner,
               {builder.getNamedAttr("axis", builder.getI64IntegerAttr(0))});
    auto zero =
        create("kir.constant", idx, {},
               {builder.getNamedAttr("value", builder.getIndexAttr(0))});
    auto one = create("kir.constant", idx, {},
                      {builder.getNamedAttr("value", builder.getIndexAttr(1))});
    auto domain =
        create("kir.domain", intentdsl::kir::DomainType::get(fn.getContext()),
               {zero, extent, one});
    OperationState loop(fn.getLoc(), "kir.forall");
    loop.addOperands(domain);
    loop.addRegion();
    auto *body = new Block;
    builder.create(loop)->getRegion(0).push_back(body);
    Value iv = body->addArgument(idx, fn.getLoc());
    body->getOperations().splice(body->end(), entry.getOperations(), first,
                                 entry.getTerminator()->getIterator());
    builder.setInsertionPointToEnd(body);
    builder.create(OperationState(fn.getLoc(), "kir.yield"));
    for (auto *op : accesses) {
      unsigned slot = named(op, "kir.view_store") ? 2 : 1;
      op->insertOperands(slot, iv);
      auto layout = op->getAttrOfType<StringAttr>("layout").getValue();
      op->setAttr("layout", builder.getStringAttr(("i" + layout).str()));
    }
    return true;
  }

  void eraseDead(Block &block) {
    for (auto &op : llvm::make_early_inc_range(llvm::reverse(block))) {
      for (auto &region : op.getRegions())
        for (auto &nested : region)
          eraseDead(nested);
      if (!op.getNumRegions() && isOpTriviallyDead(&op)) {
        for (auto v : op.getResults())
          packed.erase(v);
        extentUses.erase(&op);
        op.erase();
      }
    }
  }
  bool mark(Value value) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type && prefix.empty() && value.getType().isIntOrIndexOrFloat()) {
      packed.insert(value);
      return true;
    }
    if (!type || unsigned(type.getRank()) < prefix.size() ||
        type.getShape().take_front(prefix.size()) != ArrayRef<int64_t>(prefix))
      return false;
    packed.insert(value);
    return true;
  }
  bool isExtent(Value v, unsigned axis) {
    auto *op = v.getDefiningOp();
    return named(op, "kir.dim") && packed.contains(op->getOperand(0)) &&
           op->getAttrOfType<IntegerAttr>("axis").getInt() == axis;
  }
  bool loop(Operation *op) {
    auto *domain = op->getOperand(0).getDefiningOp();
    if (!named(domain, "kir.domain") || literal(domain->getOperand(0)) != 0 ||
        literal(domain->getOperand(2)) != 1 || coords.size() >= prefix.size() ||
        !isExtent(domain->getOperand(1), coords.size()))
      return rewriteBlock(op->getRegion(0).front());
    if (!domain->getResult(0).hasOneUse())
      return false;
    auto *dim = domain->getOperand(1).getDefiningOp();
    if (!llvm::all_of(dim->getUsers(),
                      [&](Operation *user) { return user == domain; }))
      return false;
    if (coords.empty())
      legalBounds.insert(dim);
    coords.push_back(op);
    Block &body = op->getRegion(0).front();
    if (coords.size() < prefix.size()) {
      // A write between two owner loops would be replicated by fusion.
      unsigned inner = 0;
      for (auto &nested : body.without_terminator()) {
        if (named(&nested, "kir.forall")) {
          auto *range = nested.getOperand(0).getDefiningOp();
          if (!named(range, "kir.domain") ||
              !isExtent(range->getOperand(1), coords.size()) ||
              literal(range->getOperand(0)) != 0 ||
              literal(range->getOperand(2)) != 1)
            return false;
          ++inner;
        } else if (!isMemoryEffectFree(&nested))
          return false;
      }
      if (inner != 1)
        return false;
    } else {
      loops.push_back(coords);
    }
    bool ok = rewriteBlock(body);
    coords.pop_back();
    return ok;
  }

  Value coordinate(Value v) {
    // Within a zero-based forall, Python's select(i < 0, extent+i, i)
    // evaluates to i. Other address computations are left alone.
    auto *sel = v.getDefiningOp();
    if (!named(sel, "kir.map") ||
        sel->getAttrOfType<StringAttr>("opcode") != "select")
      return v;
    auto *cmp = sel->getOperand(0).getDefiningOp();
    if (named(cmp, "kir.map") &&
        cmp->getAttrOfType<StringAttr>("opcode") == "lt" &&
        literal(cmp->getOperand(1)) == 0 &&
        cmp->getOperand(0) == sel->getOperand(2))
      return sel->getOperand(2);
    return v;
  }
  bool access(Operation *op, bool store) {
    auto layout = op->getAttrOfType<StringAttr>("layout").getValue();
    unsigned n = prefix.size(), start = store ? 2 : 1;
    if (layout.size() < n ||
        llvm::any_of(op->getOperands().drop_front(start),
                     [&](Value v) { return packed.contains(v); }))
      return false;
    auto leading = layout.take_front(n);
    if (leading == std::string(n, 'a')) {
      if (store) {
        auto value = op->getOperand(1);
        auto shape = dyn_cast<ShapedType>(value.getType());
        int64_t tail = llvm::count_if(layout.drop_front(n),
                                      [](char c) { return c != 'i'; });
        if (shape &&
            (packed.contains(value) ? shape.getRank() != int64_t(n) + tail
                                    : shape.getRank() > tail))
          return false;
      } else if (!mark(op->getResult(0)))
        return false;
    } else if (leading == std::string(n, 'i') && coords.size() == n) {
      for (unsigned i = 0; i < n; ++i)
        if (coordinate(op->getOperand(start + i)) !=
            coords[i]->getRegion(0).front().getArgument(0))
          return false;
      op->setOperand(start,
                     coords.front()->getRegion(0).front().getArgument(0));
      indexedUses.insert({op, start});
      op->eraseOperands(start + 1, n - 1);
      if (store && packed.contains(op->getOperand(1)))
        return false;
    } else
      return false;
    op->setAttr("layout",
                builder.getStringAttr(n ? layout.drop_front(n - 1).str()
                                        : ("a" + layout).str()));
    return true;
  }
  bool rewriteBlock(Block &block) {
    for (Operation &op : llvm::make_early_inc_range(block))
      if (!rewrite(&op))
        return false;
    return true;
  }
  bool rewrite(Operation *op) {
    unsigned n = prefix.size();
    if (!n && named(op, "kir.full")) {
      if (llvm::any_of(op->getOperands().drop_front(),
                       [&](Value v) { return packed.contains(v); }))
        return false;
      if (!packed.contains(op->getOperand(0))) {
        if (op->getNumOperands() != 1)
          return true;
        // A scalar-shaped identity becomes a one-element row identity.
        builder.setInsertionPoint(op);
        OperationState state(op->getLoc(), "kir.constant");
        state.addTypes(builder.getIndexType());
        state.addAttribute("value", builder.getIndexAttr(1));
        op->insertOperands(1, builder.create(state)->getResult(0));
        return mark(op->getResult(0));
      }
      // Appending singleton axes to a row scalar is an unsqueeze.
      auto sizes = op->getOperands().drop_front();
      if (!llvm::all_of(sizes, [](Value v) { return literal(v) == 1; }))
        return false;
      builder.setInsertionPoint(op);
      OperationState slice(op->getLoc(), "kir.slice");
      slice.addTypes(op->getResultTypes());
      slice.addOperands(op->getOperand(0));
      slice.addAttribute("layout", builder.getStringAttr(
                                       "a" + std::string(sizes.size(), 'n')));
      Value expanded = builder.create(slice)->getResult(0);
      op->getResult(0).replaceAllUsesWith(expanded);
      op->erase();
      return mark(expanded);
    }
    if (!n && named(op, "kir.slice") && packed.contains(op->getOperand(0)) &&
        op->getAttrOfType<StringAttr>("layout").getValue().empty()) {
      op->getResult(0).replaceAllUsesWith(op->getOperand(0));
      op->erase();
      return true;
    }
    if (named(op, "kir.forall"))
      return loop(op);
    bool full = named(op, "kir.full"), reshape = named(op, "kir.reshape");
    bool broadcast = named(op, "kir.broadcast");
    if (n && (full || reshape || broadcast) && op->getNumOperands() > n) {
      bool matches = true;
      for (unsigned i = 0; i < n; ++i)
        matches &= isExtent(op->getOperand(i + 1), i) ||
                   literal(op->getOperand(i + 1)) == prefix[i];
      if (matches) {
        Value source = op->getOperand(0);
        auto input = dyn_cast<RankedTensorType>(source.getType());
        auto result = cast<RankedTensorType>(op->getResult(0).getType());
        // Reshape preserves linear order; identical leading coordinates must
        // span equally sized trailing slices. Broadcast uses trailing
        // alignment.
        if (!mark(op->getResult(0)) || (full && packed.contains(source)) ||
            (reshape && (!packed.contains(source) || !input ||
                         !input.hasStaticShape() || !result.hasStaticShape() ||
                         input.getNumElements() != result.getNumElements())) ||
            (broadcast && input &&
             (packed.contains(source)
                  ? input.getRank() != result.getRank()
                  : input.getRank() > result.getRank() - int(n))) ||
            llvm::any_of(op->getOperands().drop_front(),
                         [&](Value v) { return packed.contains(v); }))
          return false;
        builder.setInsertionPoint(op);
        OperationState state(op->getLoc(), "kir.constant");
        state.addTypes(builder.getIndexType());
        state.addAttribute("value", builder.getIndexAttr(linearSize));
        op->setOperand(1, builder.create(state)->getResult(0));
        op->eraseOperands(2, n - 1);
        return true;
      }
    }
    bool any = llvm::any_of(op->getOperands(),
                            [&](Value v) { return packed.contains(v); });
    if (!any) {
      for (auto &region : op->getRegions())
        for (Block &nested : region)
          if (!rewriteBlock(nested))
            return false;
      return true;
    }
    if (named(op, "kir.yield"))
      return named(op->getParentOp(), "kir.region_fold");
    if (named(op, "kir.dim")) {
      auto axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
      if (axis < n)
        extentUses.insert(op);
      else
        op->setAttr("axis", builder.getI64IntegerAttr(axis - n + 1));
      return true;
    }
    if (named(op, "kir.view_load") || named(op, "kir.slice") ||
        named(op, "kir.view_store"))
      return packed.contains(op->getOperand(0)) &&
             access(op, named(op, "kir.view_store"));
    if (n && named(op, "kir.join")) {
      int64_t axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
      if (axis < n ||
          !llvm::all_of(
              op->getOperands(), [&](Value v) { return packed.contains(v); }) ||
          !mark(op->getResult(0)))
        return false;
      op->setAttr("axis", builder.getI64IntegerAttr(axis - n + 1));
      return true;
    }
    if (named(op, "kir.map")) {
      auto result = dyn_cast<RankedTensorType>(op->getResult(0).getType());
      if (!mark(op->getResult(0)))
        return false;
      int64_t rank = result ? result.getRank() : 0;
      for (Value v : op->getOperands()) {
        auto t = dyn_cast<RankedTensorType>(v.getType());
        int64_t operandRank = t ? t.getRank() : 0;
        if (packed.contains(v) ? operandRank != rank
                               : operandRank > rank - int(n))
          return false;
      }
      return true;
    }
    if (named(op, "kir.reduce") || named(op, "kir.scan") ||
        named(op, "kir.axis_indices") || named(op, "kir.region_fold")) {
      auto axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
      if (op->getNumResults() != 1 || axis < n ||
          !packed.contains(op->getOperand(0)) || !mark(op->getResult(0)))
        return false;
      op->setAttr("axis", builder.getI64IntegerAttr(axis - n + 1));
      if (named(op, "kir.region_fold")) {
        if (!llvm::all_of(op->getOperands(),
                          [&](Value v) { return packed.contains(v); }))
          return false;
        for (auto &region : op->getRegions()) {
          auto &body = region.front();
          if (!llvm::all_of(body.getArguments(),
                            [&](Value v) { return mark(v); }) ||
              !rewriteBlock(body) ||
              !llvm::all_of(body.getTerminator()->getOperands(),
                            [&](Value v) { return packed.contains(v); }))
            return false;
        }
      } else if (llvm::any_of(op->getOperands().drop_front(),
                              [&](Value v) { return packed.contains(v); }))
        return false;
      return true;
    }
    if (named(op, "kir.tensor_contract") || named(op, "kir.transpose")) {
      if (!llvm::all_of(op->getOperands(),
                        [&](Value v) {
                          return !isa<ShapedType>(v.getType()) ||
                                 packed.contains(v);
                        }) ||
          !mark(op->getResult(0)))
        return false;
      auto remap = [&](StringRef key, bool leading) {
        auto axes = op->getAttrOfType<DenseI64ArrayAttr>(key);
        if (!axes)
          return false;
        SmallVector<int64_t> result;
        auto list = axes.asArrayRef();
        if (leading) {
          if (list.size() < n)
            return false;
          for (unsigned i = 0; i < n; ++i)
            if (list[i] != i)
              return false;
          result.push_back(0);
          list = list.drop_front(n);
        }
        for (int64_t i : list) {
          if (i < int64_t(n))
            return false;
          result.push_back(i - n + 1);
        }
        op->setAttr(key, builder.getDenseI64ArrayAttr(result));
        return true;
      };
      if (named(op, "kir.transpose"))
        return remap("axes", true);
      return remap("batch_lhs", true) && remap("batch_rhs", true) &&
             remap("axes_lhs", false) && remap("axes_rhs", false);
    }
    return false;
  }
};

struct CollapseBatch : PassWrapper<CollapseBatch, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CollapseBatch)
  explicit CollapseBatch(const intentdsl::CallFacts *facts) : facts(facts) {}
  const intentdsl::CallFacts *facts;
  void runOnOperation() final {
    for (auto fn :
         llvm::make_early_inc_range(getOperation().getOps<func::FuncOp>())) {
      OwningOpRef<func::FuncOp> candidate(fn.clone());
      if (!Collapse(*candidate).run(facts->arguments))
        continue;
      fn->getBlock()->getOperations().insert(fn->getIterator(),
                                             candidate.release());
      fn.erase();
    }
  }
};
} // namespace

namespace intentdsl {
void foldUnitOwners(func::FuncOp fn) {
  fn.walk<WalkOrder::PostOrder>([](Operation *op) { inlineUnitOwner(op); });
}

void addBatchBinding(OpPassManager &pm, const TargetProfile &p,
                     bool emptyPack) {
  auto *facts = p.services.get<CallFacts>();
  if (!facts)
    return;
  bool negotiated = false, requiresOwner = false;
  for (const auto &arg : facts->arguments) {
    auto *view = arg.getAsObject();
    if (!view || !view->getInteger("batch_rank"))
      continue;
    negotiated = true;
    auto *shape = view->getArray("shape");
    requiresOwner |= shape && shape->empty();
  }
  if (negotiated && emptyPack == requiresOwner)
    pm.addPass(std::make_unique<CollapseBatch>(facts));
}
void registerCollapseBatch(compilerinfra::Unit &u) {
  // At import, the KIR still distinguishes an explicit zero-rank iteration
  // from an elementwise full-view program. Canonical KIR can then fold any
  // unbound, degenerate loops even when this contribution is disabled.
  u.contributions.push_back({{"collapse-batch", "kir@imported",
                              [](OpPassManager &pm, const TargetProfile &p) {
                                addBatchBinding(pm, p, false);
                                return llvm::Error::success();
                              }},
                             COMPILERINFRA_SOURCE});
}
} // namespace intentdsl
