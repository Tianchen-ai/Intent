#include "Plan.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"

namespace intentdsl::dsa {
using namespace mlir;
namespace {

Operation *def(Value value, StringRef name) {
  auto *op = value ? value.getDefiningOp() : nullptr;
  return op && op->getName().getStringRef() == name ? op : nullptr;
}

bool fullMask(Operation *active, Operation *use, func::FuncOp fn,
              Value domain) {
  if (!active || active->getOperand(0) != domain)
    return false;
  auto *rows = def(active->getOperand(1), "block.rows");
  auto *cols = def(active->getOperand(2), "block.columns");
  if (!rows || !cols || rows->getAttrOfType<StringAttr>("step") != "rows")
    return false;
  auto *pid = def(rows->getOperand(0), "block.pid");
  if (!pid || pid->getAttrOfType<IntegerAttr>("axis").getInt() != 0)
    return false;
  if (use->getBlock() == &fn.front())
    return def(cols->getOperand(0), "block.zero") &&
           fn->getAttrOfType<StringAttr>("block.topology") == "resident";
  return use->getParentOp()->getName().getStringRef() == "block.tiles" &&
         cols->getOperand(0) == use->getBlock()->getArgument(0);
}

// The bridge covers a complete rectangular row domain. Check every access,
// including the mask and loop origin, before matching the stored SSA value.
Operation *publication(func::FuncOp fn, Value domain) {
  Operation *store = nullptr;
  auto result = fn.walk([&](Operation *op) {
    if (op == fn || isa<func::ReturnOp>(op))
      return WalkResult::advance();
    if (op->getName().getDialectNamespace() != "block")
      return WalkResult::interrupt();
    auto name = op->getName().stripDialect();
    if (name == "tiles") {
      if (op->getBlock() != &fn.front() || op->getOperand(0) != domain)
        return WalkResult::interrupt();
    } else if (name == "load" || name == "store" ||
               name == "indexed_tile_read") {
      unsigned first = name == "indexed_tile_read" ? 2 : 1;
      auto *active = def(op->getOperand(first + 2), "block.active");
      if (!fullMask(active, op, fn, domain) ||
          active->getOperands().drop_front() !=
              op->getOperands().slice(first, 2))
        return WalkResult::interrupt();
      if (name == "store") {
        if (store)
          return WalkResult::interrupt();
        store = op;
      }
    } else if (name == "reduce" || name == "summary_reduce") {
      auto *active = def(op->getOperand(1), "block.active");
      if (!fullMask(active, op, fn, domain))
        return WalkResult::interrupt();
    } else if (llvm::is_contained(ArrayRef<StringRef>{"add", "sub", "mul",
                                                      "div", "exp", "rsqrt"},
                                  name)) {
      if (!getElementTypeOrSelf(op->getResult(0)).isF32())
        return WalkResult::interrupt();
    } else if (name != "yield" &&
               (op->getNumRegions() || !isMemoryEffectFree(op))) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (result.wasInterrupted() || !store)
    return nullptr;
  DenseSet<Operation *> live;
  std::function<void(Operation *)> visit = [&](Operation *op) {
    if (!op || !live.insert(op).second)
      return;
    for (Value v : op->getOperands())
      visit(v.getDefiningOp());
    if (op->getName().getStringRef() == "block.tiles")
      visit(op->getRegion(0).front().getTerminator());
  };
  visit(store);
  if (fn.walk([&](Operation *op) {
          auto n = op->getName().getStringRef();
          return (n == "block.load" || n == "block.indexed_tile_read") &&
                         !live.contains(op)
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        }).wasInterrupted())
    return nullptr;
  return store;
}

Value load(Value v, unsigned rank) {
  if (auto *cast = def(v, "block.cast")) {
    if (!getElementTypeOrSelf(v).isF32())
      return {};
    v = cast->getOperand(0);
  }
  auto *op = def(v, "block.load");
  if (!op)
    return {};
  auto base = op->getOperand(0);
  auto axes = op->getAttrOfType<DenseI64ArrayAttr>("block.member_axes");
  if (axes && !(rank == 2 ? axes.asArrayRef() == ArrayRef<int64_t>({0, 1})
                          : axes.asArrayRef() == ArrayRef<int64_t>({1})))
    return {};
  return cast<MemRefType>(base.getType()).getRank() == rank ? base : Value();
}

// Unwrap a streamed reduction only if its identity, loop-carried value,
// combine, and returned partial implement the same algebra.
Value reductionInput(Value v, StringRef algebra, bool summary = false) {
  Block *partialBody = nullptr;
  if (auto *tiles = def(v, "block.tiles")) {
    if (tiles->getNumResults() != 1 || tiles->getNumOperands() != 2)
      return {};
    auto &body = tiles->getRegion(0).front();
    partialBody = &body;
    auto *init = def(tiles->getOperand(1),
                     summary ? "block.summary_identity" : "block.identity");
    auto *merge = def(body.back().getOperand(0),
                      summary ? "block.summary_merge" : "block.combine");
    if (!init || !merge || merge->getOperand(0) != body.getArgument(1) ||
        init->getAttrOfType<StringAttr>("algebra") != algebra ||
        merge->getAttrOfType<StringAttr>("algebra") != algebra)
      return {};
    v = merge->getOperand(1);
  }
  auto *op = def(v, summary ? "block.summary_reduce" : "block.reduce");
  if (!op || (!summary && op->getAttrOfType<StringAttr>("algebra") != algebra))
    return {};
  if (partialBody ? op->getBlock() != partialBody
                  : !isa<func::FuncOp>(op->getParentOp()))
    return {};
  return op->getOperand(0);
}

bool shiftedExp(Value v, Value &base, Value &peak) {
  auto *exp = def(v, "block.exp");
  auto *sub = exp ? def(exp->getOperand(0), "block.sub") : nullptr;
  if (!sub || !(base = load(sub->getOperand(0), 2)))
    return false;
  peak = sub->getOperand(1);
  return true;
}

bool field(Value v, int64_t position, Value &state) {
  auto *op = def(v, "block.summary_field");
  if (!op || op->getAttrOfType<IntegerAttr>("position").getInt() != position ||
      (state && state != op->getOperand(0)))
    return false;
  state = op->getOperand(0);
  return true;
}
struct Call {
  StringRef kind;
  SmallVector<Value> args;
};

std::optional<Call> ownerTranspose(Operation &space, Value domain, int64_t m,
                                   int64_t n) {
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto owners = space.getAttrOfType<IntegerAttr>("block.owners");
  if (!axes || axes.asArrayRef() != ArrayRef<int64_t>{0} ||
      !owners || owners.getInt() != m || space.getNumOperands() != 1 ||
      space.getOperand(0) != domain)
    return {};
  auto &body = space.getRegion(0).front();
  if (body.getNumArguments() != 1)
    return {};
  scf::ForOp strip;
  for (auto &op : body.without_terminator()) {
    if (isa<arith::ConstantOp>(op))
      continue;
    if (strip || !isa<scf::ForOp>(op))
      return {};
    strip = cast<scf::ForOp>(op);
  }
  if (!strip || strip.getNumResults() ||
      !matchPattern(strip.getLowerBound(), m_Zero()) ||
      !matchPattern(strip.getStep(), m_One()) ||
      getConstantIntValue(strip.getUpperBound()) != n)
    return {};
  auto &members = *strip.getBody();
  if (members.getOperations().size() != 3)
    return {};
  auto read = dyn_cast<memref::LoadOp>(members.front());
  auto write = dyn_cast<memref::StoreOp>(*std::next(members.begin()));
  Value row = body.getArgument(0), col = strip.getInductionVar();
  if (!read || !write || write.getValue() != read.getResult() ||
      read.getMemref() != domain ||
      !llvm::equal(read.getIndices(), ValueRange{row, col}) ||
      !llvm::equal(write.getIndices(), ValueRange{col, row}))
    return {};
  return Call{"transpose", {domain, write.getMemref()}};
}

std::optional<Call> matchCall(Operation &store) {
  Value out = store.getOperand(0), v = store.getOperand(4);
  auto axes = store.getAttrOfType<DenseI64ArrayAttr>("block.member_axes");
  if (cast<MemRefType>(out.getType()).getRank() == 2 && axes &&
      axes.asArrayRef() == ArrayRef<int64_t>({1, 0})) {
    if (def(v, "block.load"))
      if (Value x = load(v, 2))
        return Call{"transpose", {x, out}};
    return {};
  }
  if (axes && axes.asArrayRef() != ArrayRef<int64_t>({0, 1}))
    return {};
  if (auto *gather = def(v, "block.indexed_tile_read"))
    return Call{"gather_rows",
                {gather->getOperand(0), gather->getOperand(1), out}};
  auto elem = cast<MemRefType>(out.getType()).getElementType();
  if (!elem.isF32()) {
    auto *narrow = def(v, "block.cast");
    if (!narrow || !getElementTypeOrSelf(narrow->getOperand(0)).isF32())
      return {};
    v = narrow->getOperand(0);
  }
  if (!getElementTypeOrSelf(v).isF32())
    return {};
  if (auto *div = def(v, "block.div")) {
    Value x, peak, otherX, otherPeak;
    if (!shiftedExp(div->getOperand(0), x, peak) ||
        load(reductionInput(peak, "max_num"), 2) != x ||
        !shiftedExp(reductionInput(div->getOperand(1), "sum"), otherX,
                    otherPeak) ||
        otherX != x || otherPeak != peak)
      return {};
    return Call{"softmax", {x, out}};
  }
  auto *add = def(v, "block.add");
  if (!add)
    return {};
  Value scaled = add->getOperand(0), bias = load(add->getOperand(1), 1);
  if (!bias) {
    bias = load(add->getOperand(0), 1);
    scaled = add->getOperand(1);
  }
  if (!bias)
    return {};
  Value x, gain, eps, state;
  std::function<bool(Value)> factor = [&](Value term) {
    if (auto *mul = def(term, "block.mul"))
      return factor(mul->getOperand(0)) && factor(mul->getOperand(1));
    if (auto *sub = def(term, "block.sub"))
      return !x && (x = load(sub->getOperand(0), 2)) &&
             field(sub->getOperand(1), 1, state);
    if (auto *rsqrt = def(term, "block.rsqrt")) {
      auto *offset = def(rsqrt->getOperand(0), "block.add");
      if (eps || !offset)
        return false;
      for (unsigned i : {0u, 1u}) {
        auto *div = def(offset->getOperand(i), "block.div");
        if (!div)
          continue;
        auto *count = def(div->getOperand(1), "block.cast");
        eps = offset->getOperand(1 - i);
        return isa<BlockArgument>(eps) && eps.getType().isF32() && count &&
               field(div->getOperand(0), 2, state) &&
               field(count->getOperand(0), 0, state);
      }
      return false;
    }
    return !gain && (gain = load(term, 1));
  };
  if (!factor(scaled) || !x || !gain || !eps ||
      load(reductionInput(state, "welford", true), 2) != x)
    return {};
  return Call{"layer_norm", {x, gain, bias, out, eps}};
}

bool layoutMatches(func::FuncOp fn, const CallFacts &facts, const Call &call,
                   int64_t m, int64_t n) {
  bool gather = call.kind == "gather_rows",
       transpose = call.kind == "transpose";
  bool norm = call.kind == "layer_norm";
  if (call.args.size() != (norm ? 5u : gather ? 3u : 2u))
    return false;
  unsigned out = norm ? 3 : gather ? 2 : 1;
  SmallVector<int64_t> aliases;
  auto first = dyn_cast<MemRefType>(call.args.front().getType());
  if (!first)
    return false;
  Type elem = first.getElementType();
  if (!elem.isIntOrFloat())
    return false;
  unsigned bits = first.getElementTypeBitWidth();
  if (gather      ? (m * n > UINT32_MAX ||
                     (bits != 8 && bits != 16 && bits != 32 && bits != 64))
      : transpose ? (bits != 8 && bits != 16 && bits != 32)
                  : (!elem.isF16() && !elem.isBF16() && !elem.isF32()))
    return false;
  for (auto [i, v] : llvm::enumerate(call.args)) {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &fn.front())
      return false;
    unsigned slot = arg.getArgNumber();
    if (fn.getArgAttr(slot, "kir.indexing") ||
        fn.getArgAttr(slot, "kir.source"))
      return false;
    if (norm && i == 4)
      return v.getType().isF32();
    auto mr = dyn_cast<MemRefType>(v.getType());
    if (!mr || slot >= facts.arguments.size())
      return false;
    bool index = gather && i == 1;
    if (index ? (!mr.getElementType().isInteger(32) &&
                 !mr.getElementType().isInteger(64))
              : mr.getElementType() != elem)
      return false;
    auto *desc = facts.arguments[slot].getAsObject();
    auto *shape = desc ? desc->getArray("shape") : nullptr;
    auto *stride = desc ? desc->getArray("strides") : nullptr;
    auto alias = desc ? desc->getInteger("alias_group") : std::nullopt;
    if (!shape || !stride || !alias || *alias < 0)
      return false;
    if (i == out && llvm::is_contained(aliases, *alias))
      return false;
    aliases.push_back(*alias);
    SmallVector<int64_t> dims{m, n};
    if (index)
      dims = {m};
    if (norm && (i == 1 || i == 2))
      dims = {n};
    if (transpose && i == out)
      dims = {n, m};
    if (gather && i == 0) {
      if (shape->size() != 2)
        return false;
      dims[0] = (*shape)[0].getAsInteger().value_or(0);
      if (dims[0] <= 0 || dims[0] > INT32_MAX)
        return false;
    }
    if (size_t(mr.getRank()) != dims.size() || shape->size() != dims.size() ||
        stride->size() != dims.size())
      return false;
    int64_t pitch = 1;
    for (auto d : llvm::reverse(llvm::seq<size_t>(0, dims.size()))) {
      if ((*shape)[d].getAsInteger() != dims[d] ||
          (dims[d] > 1 && (*stride)[d].getAsInteger() != pitch))
        return false;
      pitch *= dims[d];
    }
  }
  return true;
}
} // namespace

std::optional<DictionaryAttr>
planLibrary(func::FuncOp fn, const compilerinfra::TargetProfile &p) {
  auto *caps = p.services.get<LocalSupply>();
  auto *facts = p.services.get<CallFacts>();
  if (p.reuse != compilerinfra::Reuse::Library || !caps || !facts ||
      caps->libraryEstimator.empty() ||
      (fn->hasAttr("kir.owner_axis") || fn->hasAttr("kir.iteration")))
    return std::nullopt;
  if (fn.empty() || fn.front().empty())
    return std::nullopt;

  auto [mD, nD] = facts->geometry(fn);
  int64_t m = int64_t(mD), n = int64_t(nD);
  if (m <= 0 || n <= 0 || m > INT32_MAX || n > INT32_MAX)
    return std::nullopt;

  auto domain = domainSlot(fn);
  if (domain < 0 || size_t(domain) >= fn.getNumArguments())
    return std::nullopt;
  std::optional<Call> call;
  auto &first = fn.front().front();
  if (first.getName().getStringRef() == "dsa.library_call") {
    auto kind = first.getAttrOfType<StringAttr>("kind");
    if (!kind || first.getNextNode() != fn.front().getTerminator())
      return std::nullopt;
    call = Call{kind.getValue(), SmallVector<Value>(first.getOperands())};
  } else if (kir::orderedOwners(fn)) {
    if (caps->ownerLibraryEstimator.empty())
      return {};
    call = ownerTranspose(first, fn.getArgument(domain), m, n);
  } else if (auto *store = publication(fn, fn.getArgument(domain))) {
    call = matchCall(*store);
  }
  if (!call || !layoutMatches(fn, *facts, *call, m, n))
    return std::nullopt;
  StringRef kind = call->kind;
  auto impl = llvm::StringSwitch<StringRef>(kind)
                  .Case("transpose", caps->libraryTransposeImpl)
                  .Case("gather_rows", caps->libraryGatherImpl)
                  .Case("softmax", caps->librarySoftmaxImpl)
                  .Case("layer_norm", caps->libraryLayerNormImpl)
                  .Default("");
  if (impl.empty() ||
      (first.getName().getStringRef() == "dsa.library_call" &&
       first.getAttrOfType<StringAttr>("implementation") != impl))
    return std::nullopt;
  SmallVector<int64_t> slots;
  for (Value arg : call->args)
    slots.push_back(cast<BlockArgument>(arg).getArgNumber());

  Builder b(fn.getContext());
  NamedAttrList rowAttrs;
  auto configs = fn->getAttrOfType<ArrayAttr>("block.configs");
  auto id = configs && !configs.empty()
                ? cast<DictionaryAttr>(configs[0]).getAs<IntegerAttr>("id")
                : b.getI64IntegerAttr(0);
  rowAttrs.set("id", id);
  rowAttrs.set("bytes", b.getI64IntegerAttr(0));
  rowAttrs.set("pitch", b.getI64IntegerAttr(64));

  NamedAttrList out;
  out.set("library_slots", b.getDenseI64ArrayAttr(slots));
  out.set("library_impl", b.getStringAttr(impl));
  out.set("library_kind", b.getStringAttr(kind));
  out.set("group_temporaries", b.getBoolAttr(false));
  out.set("persistent", b.getBoolAttr(false));
  out.set("participants", b.getI64IntegerAttr(1));
  out.set("batch", b.getI64IntegerAttr(1));
  out.set("budget",
          b.getI64IntegerAttr(std::min(caps->budget, caps->capacity)));
  out.set("depth", b.getI32IntegerAttr(1));
  out.set("rows", b.getArrayAttr({rowAttrs.getDictionary(fn.getContext())}));
  out.set("rejected", b.getArrayAttr({}));
  return out.getDictionary(fn.getContext());
}
} // namespace intentdsl::dsa
