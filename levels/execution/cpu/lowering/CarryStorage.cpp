#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
bool named(Operation *op, StringRef name) {
  return op && op->getName().getStringRef() == name;
}
bool literal(Value v, int64_t n) {
  auto *c = v.getDefiningOp();
  auto a = named(c, "kir.constant") ? c->getAttrOfType<IntegerAttr>("value")
                                    : IntegerAttr{};
  return a && a.getInt() == n;
}
bool code(Value v, StringRef kind) {
  auto *op = v.getDefiningOp();
  return op && named(op, "kir.map") &&
         op->getAttrOfType<StringAttr>("opcode") == kind;
}
bool ownerIndex(Value v, Value iv) {
  if (v == iv)
    return true;
  if (!code(v, "select"))
    return false;
  auto args = v.getDefiningOp()->getOperands();
  return args[2] == iv && code(args[0], "lt") &&
         args[0].getDefiningOp()->getOperand(0) == iv &&
         literal(args[0].getDefiningOp()->getOperand(1), 0);
}
struct Destination {
  Operation *load, *store;
  Value view, row;
};

// If the initial snapshot and the final publication name the same private
// row, that row can hold the ordered recurrence between iterations. Keep
// element casts in the update so every iteration rounds at the original point.
void bufferize(scf::ForOp loop, const CallFacts &facts) {
  auto *owner = loop->getParentOp();
  if (!named(owner, "kir.forall") || owner->getNumOperands() != 1 ||
      !loop.getNumResults())
    return;
  auto *range = owner->getOperand(0).getDefiningOp();
  if (!named(range, "kir.domain") || !literal(range->getOperand(0), 0) ||
      !literal(range->getOperand(2), 1))
    return;
  // A failing precondition must not expose partially updated carry storage.
  if (loop.walk([](Operation *op) {
        return named(op, "kir.require") ? WalkResult::interrupt()
                                        : WalkResult::advance();
      }).wasInterrupted())
    return;
  auto fn = loop->getParentOfType<func::FuncOp>();
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi || !abi->getAsArray()) {
    if (!abi)
      llvm::consumeError(abi.takeError());
    return;
  }
  Value iv = owner->getRegion(0).front().getArgument(0);
  SmallVector<Destination> dests;
  int64_t width = -1;
  for (auto [init, out] : llvm::zip(loop.getInitArgs(), loop.getResults())) {
    auto tensor = dyn_cast<RankedTensorType>(init.getType());
    auto *load = init.getDefiningOp();
    if (!tensor || tensor.getRank() != 1 || !init.hasOneUse() ||
        !out.hasOneUse() || !named(load, "kir.view_load") ||
        load->getBlock() != loop->getBlock())
      return;
    auto *store = *out.getUsers().begin();
    if (!named(store, "kir.view_store") ||
        store->getBlock() != loop->getBlock() || store->getOperand(1) != out ||
        load->getOperand(0) != store->getOperand(0))
      return;
    auto layout = load->getAttrOfType<StringAttr>("layout");
    if ((layout != "ia" && layout != "id") ||
        store->getAttr("layout") != layout ||
        !ownerIndex(load->getOperand(1), iv) ||
        !ownerIndex(store->getOperand(2), iv))
      return;
    auto view = dyn_cast<BlockArgument>(load->getOperand(0));
    if (!view || view.getOwner() != &fn.front() ||
        view.getArgNumber() >= facts.arguments.size())
      return;
    unsigned slot = view.getArgNumber();
    if (slot >= abi->getAsArray()->size() ||
        (*abi->getAsArray())[slot].getAsObject()->getString("direction") !=
        "InOut")
      return;
    auto *record = facts.arguments[slot].getAsObject();
    auto group = record ? record->getInteger("alias_group") : std::nullopt;
    auto *shape = facts.shapeOf(view);
    if (!group || *group < 0 || !shape || shape->size() != 2 ||
        !(*shape)[1].getAsInteger())
      return;
    for (auto arg : fn.getArguments()) {
      if (arg == view || !isa<MemRefType>(arg.getType()))
        continue;
      auto i = arg.getArgNumber();
      if (i >= facts.arguments.size())
        return;
      auto *other = facts.arguments[i].getAsObject();
      auto g = other ? other->getInteger("alias_group") : std::nullopt;
      if (!g || *g < 0 || g == group)
        return;
    }
    auto n = *(*shape)[1].getAsInteger();
    if (n < 0 || (!dests.empty() && n != width))
      return;
    // Different logical owners and members must name disjoint storage.
    auto *strides = record->getArray("strides");
    if (!strides || strides->size() != 2 || (*strides)[1].getAsInteger() != 1 ||
        (*strides)[0].getAsInteger().value_or(-1) < n)
      return;
    width = n;
    if (layout == "id") {
      auto span = load->getOperand(2);
      auto *dom = span.getDefiningOp();
      if (store->getOperand(3) != span || !named(dom, "kir.domain") ||
          !literal(dom->getOperand(0), 0) ||
          !literal(dom->getOperand(1), width) ||
          !literal(dom->getOperand(2), 1))
        return;
    }
    if (llvm::any_of(view.getUsers(), [&](Operation *op) {
          return op != load && op != store && !named(op, "kir.dim");
        }))
      return;
    dests.push_back({load, store, view, load->getOperand(1)});
  }

  DenseSet<Value> dependent;
  dependent.insert(loop.getRegionIterArgs().begin(),
                   loop.getRegionIterArgs().end());
  SmallVector<Operation *> maps;
  for (auto &op : loop.getBody()->without_terminator()) {
    if (!llvm::any_of(op.getOperands(),
                      [&](Value x) { return dependent.contains(x); }))
      continue;
    if (!named(&op, "kir.map") || op.getNumResults() != 1)
      return;
    for (Value v : op.getOperands())
      if (auto t = dyn_cast<ShapedType>(v.getType());
          t && (!isa<RankedTensorType>(t) || t.getRank() != 1))
        return;
    maps.push_back(&op);
    dependent.insert(op.getResult(0));
  }
  auto *yield = loop.getBody()->getTerminator();
  for (auto v : dependent)
    for (auto *user : v.getUsers())
      if (user != yield && (user->getBlock() != loop.getBody() ||
                            !llvm::is_contained(maps, user)))
        return;
  if (!llvm::all_of(yield->getOperands(),
                    [&](Value v) { return dependent.contains(v); }))
    return;

  OpBuilder b(loop);
  auto loc = loop.getLoc();
  auto constant = [&](int64_t value) {
    OperationState s(loc, "kir.constant");
    s.addTypes(b.getIndexType());
    s.addAttribute("value", b.getIndexAttr(value));
    return b.create(s)->getResult(0);
  };
  auto zero = constant(0), one = constant(1), end = constant(width);
  auto replacement = b.create<scf::ForOp>(loc, loop.getLowerBound(),
                                          loop.getUpperBound(), loop.getStep());
  replacement->setDiscardableAttrs(loop->getDiscardableAttrDictionary());
  b.setInsertionPointToStart(replacement.getBody());
  IRMapping remap;
  remap.map(loop.getInductionVar(), replacement.getInductionVar());
  for (auto &op : loop.getBody()->without_terminator())
    if (!llvm::is_contained(maps, &op))
      b.clone(op, remap);
  auto members = b.create<scf::ForOp>(loc, zero, end, one);
  b.setInsertionPointToStart(members.getBody());
  Value col = members.getInductionVar();
  auto make = [&](Operation *op, StringRef name, ValueRange args,
                  TypeRange result, StringRef layout) {
    OperationState s(op->getLoc(), name);
    s.addOperands(args);
    s.addTypes(result);
    s.addAttribute("layout", b.getStringAttr(layout));
    return b.create(s);
  };
  DenseMap<Value, Value> lanes;
  for (auto [arg, d] : llvm::zip(loop.getRegionIterArgs(), dests))
    lanes[arg] = make(d.load, "kir.view_load", {d.view, d.row, col},
                      getElementTypeOrSelf(arg), "ii")
                     ->getResult(0);
  for (auto *op : maps) {
    OperationState s(op->getLoc(), "kir.map");
    s.addAttributes(op->getAttrs());
    for (Value v : op->getOperands()) {
      Value val = lanes.lookup(v);
      if (!val) {
        val = remap.lookupOrDefault(v);
        if (auto t = dyn_cast<RankedTensorType>(v.getType())) {
          Value index = col;
          if (t.isDynamicDim(0)) {
            OperationState dim(op->getLoc(), "kir.dim");
            dim.addOperands(val);
            dim.addTypes(b.getIndexType());
            dim.addAttribute("axis", b.getI64IntegerAttr(0));
            auto size = b.create(dim)->getResult(0);
            auto unit = b.create<arith::CmpIOp>(
                op->getLoc(), arith::CmpIPredicate::eq, size, one);
            index = b.create<arith::SelectOp>(op->getLoc(), unit, zero, col);
          } else if (t.getDimSize(0) == 1)
            index = zero;
          val =
              make(op, "kir.slice", {val, index}, getElementTypeOrSelf(v), "i")
                  ->getResult(0);
          lanes[v] = val;
        }
      }
      s.addOperands(val);
    }
    s.addTypes(getElementTypeOrSelf(op->getResult(0)));
    lanes[op->getResult(0)] = b.create(s)->getResult(0);
  }
  for (auto [v, d] : llvm::zip(yield->getOperands(), dests)) {
    make(d.store, "kir.view_store", {d.view, lanes.lookup(v), d.row, col}, {},
         "ii");
    d.store->erase();
  }
  loop.erase();
  for (auto d : dests)
    d.load->erase();
}

struct CarryStorage : PassWrapper<CarryStorage, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CarryStorage)
  explicit CarryStorage(const CallFacts &f) : facts(f) {}
  CallFacts facts;
  void runOnOperation() final {
    getOperation().walk([&](scf::ForOp loop) { bufferize(loop, facts); });
  }
};
} // namespace
void useCarryStorage(OpPassManager &pm, const CallFacts &facts) {
  pm.addPass(std::make_unique<CarryStorage>(facts));
}
} // namespace intentdsl::cpu
