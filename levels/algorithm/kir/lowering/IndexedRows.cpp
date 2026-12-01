#include "BoundExtent.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::kir {
using namespace mlir;
namespace {
bool named(Operation *op, StringRef name) {
  return op && op->getName().getStringRef() == name;
}
bool mapCode(Operation *op, StringRef code) {
  return named(op, "kir.map") &&
         op->getAttrOfType<StringAttr>("opcode") == code;
}
bool literal(Value v, int64_t n) {
  auto *op = v.getDefiningOp();
  auto i = named(op, "kir.constant") ? op->getAttrOfType<IntegerAttr>("value")
                                     : IntegerAttr{};
  return i && (i.getType().isInteger(1) ? int64_t(i.getValue().getBoolValue())
                                        : i.getInt()) == n;
}
Operation *unitDomain(Value range) {
  auto *op = range.getDefiningOp();
  return named(op, "kir.domain") && literal(op->getOperand(0), 0) &&
                 literal(op->getOperand(2), 1)
             ? op
             : nullptr;
}
struct Rows {
  OpBuilder b;
  StringRef dialect;
  Value domain, iv;
  const CallFacts *facts;
  Value row;
  DenseMap<Value, Value> mapped;
  struct Count {
    Operation *load, *reduce;
    int64_t span;
  };

  // The private-bin intrinsic counts unit contributions with modular i32 add.
  // A narrower key cast or an additional predicate must stay in the generic
  // fold.
  std::optional<Count> privateBins(Operation &op) {
    if (!named(&op, "kir.reduce_by_key") || !facts ||
        !getElementTypeOrSelf(op.getResult(0)).isInteger(32) ||
        op.getAttrOfType<IntegerAttr>("axis").getInt() != 0 ||
        !matchesExtent(op.getOperand(2), domain, 1, facts))
      return {};
    auto uncast = [](Value v) {
      auto *op = v.getDefiningOp();
      return mapCode(op, "cast") && v.getType() == op->getOperand(0).getType()
                 ? op->getOperand(0)
                 : v;
    };
    if (!literal(uncast(op.getOperand(1)), 1) ||
        !literal(uncast(op.getOperand(4)), 0))
      return {};
    auto &bb = op.getRegion(0).front();
    auto combine = bb.back().getOperand(0).getDefiningOp();
    if (bb.getOperations().size() != 2 || !mapCode(combine, "add") ||
        !(combine->getOperand(0) == bb.getArgument(0) &&
          combine->getOperand(1) == bb.getArgument(1)))
      return {};
    Value key = op.getOperand(0), data = key;
    auto *pred = op.getOperand(3).getDefiningOp();
    auto lower = [&](Value p) {
      auto *cmp = p.getDefiningOp();
      return mapCode(cmp, "ge") && cmp->getOperand(0) == key &&
             literal(cmp->getOperand(1), 0);
    };
    auto upper = [&](Value p) {
      auto *cmp = p.getDefiningOp();
      return mapCode(cmp, "lt") && cmp->getOperand(0) == key &&
             matchesExtent(cmp->getOperand(1), domain, 1, facts);
    };
    if (!literal(op.getOperand(3), 1) &&
        !(mapCode(pred, "bit_and") &&
          ((lower(pred->getOperand(0)) && upper(pred->getOperand(1))) ||
           (lower(pred->getOperand(1)) && upper(pred->getOperand(0))))))
      return {};
    if (auto *toIndex = data.getDefiningOp();
        mapCode(toIndex, "cast") && getElementTypeOrSelf(data).isIndex())
      data = toIndex->getOperand(0);
    if (auto *toInt = data.getDefiningOp();
        mapCode(toInt, "cast") && getElementTypeOrSelf(data).isInteger(32) &&
        getElementTypeOrSelf(toInt->getOperand(0)).isF32())
      data = toInt->getOperand(0);
    else if (!getElementTypeOrSelf(data).isInteger(32) &&
             !getElementTypeOrSelf(data).isInteger(64))
      return {};
    auto *read = data.getDefiningOp();
    if (!named(read, "kir.view_load") ||
        read->getAttrOfType<StringAttr>("layout") != "d")
      return {};
    auto view = read->getOperand(0);
    auto *slice = read->getOperand(1).getDefiningOp();
    if (!named(slice, "kir.slice_domain") ||
        slice->getAttrOfType<StringAttr>("bounds") != "lu" ||
        !matchesExtent(slice->getOperand(0), view, 0, facts))
      return {};
    // Prove disjoint, contiguous source spans [row*S, (row+1)*S).
    auto product = [&](Value v, bool next) -> std::optional<int64_t> {
      auto *mul = v.getDefiningOp();
      if (!mapCode(mul, "mul"))
        return {};
      for (unsigned i : {0u, 1u}) {
        Value x = mul->getOperand(i);
        auto *constant = mul->getOperand(1 - i).getDefiningOp();
        auto attr = named(constant, "kir.constant")
                        ? constant->getAttrOfType<IntegerAttr>("value")
                        : IntegerAttr();
        if (!attr || attr.getInt() <= 0)
          continue;
        auto *plus = x.getDefiningOp();
        if (next ? mapCode(plus, "add") && ((plus->getOperand(0) == iv &&
                                             literal(plus->getOperand(1), 1)) ||
                                            (plus->getOperand(1) == iv &&
                                             literal(plus->getOperand(0), 1)))
                 : x == iv)
          return attr.getInt();
      }
      return {};
    };
    auto span = product(slice->getOperand(1), false);
    if (!span || span != product(slice->getOperand(2), true))
      return {};
    auto *src = facts->shapeOf(view), *dst = facts->shapeOf(domain);
    if (!src || src->size() != 1 || !dst || dst->size() != 2)
      return {};
    auto n = src->front().getAsInteger(), p = dst->front().getAsInteger();
    if (!n || *n < 0 || !p || *p != (*n ? 1 + (*n - 1) / *span : 0))
      return {};
    return Count{read, &op, *span};
  }
  Type memberType(Type type) {
    if (auto t = dyn_cast<RankedTensorType>(type); t && t.getRank() == 1)
      return RankedTensorType::get({ShapedType::kDynamic}, t.getElementType());
    return type;
  }
  Operation *inst(Operation *source, StringRef kind, ValueRange args,
                  TypeRange results, ArrayRef<NamedAttribute> attrs = {}) {
    OperationState s(source->getLoc(), (dialect + "." + kind).str());
    s.addOperands(args);
    for (Type t : results)
      s.addTypes(memberType(t));
    s.addAttributes(attrs);
    return b.create(s);
  }
  // The source index wrapping select is redundant for a nonnegative owner.
  bool owner(Value index) {
    if (index == iv)
      return true;
    auto *op = index.getDefiningOp();
    if (!mapCode(op, "select") || op->getOperand(2) != iv)
      return false;
    auto *cmp = op->getOperand(0).getDefiningOp();
    return mapCode(cmp, "lt") && cmp->getOperand(0) == iv &&
           literal(cmp->getOperand(1), 0);
  }
  bool columns(Value v) {
    auto *op = v.getDefiningOp();
    auto *r =
        named(op, "kir.indices") ? unitDomain(op->getOperand(0)) : nullptr;
    return r && matchesExtent(r->getOperand(1), domain, 1, facts);
  }
  bool linearIndex(Value v) {
    auto *op = v.getDefiningOp();
    if (!mapCode(op, "add"))
      return false;
    for (unsigned i : {0u, 1u}) {
      auto *mul = op->getOperand(i).getDefiningOp();
      if (!mapCode(mul, "mul") || !columns(op->getOperand(1 - i)))
        continue;
      for (unsigned j : {0u, 1u})
        if (mul->getOperand(j) == iv &&
            matchesExtent(mul->getOperand(1 - j), domain, 1, facts))
          return true;
    }
    return false;
  }
  Value expr(Value v) {
    if (auto it = mapped.find(v); it != mapped.end())
      return it->second;
    auto *op = v.getDefiningOp();
    if (!op)
      return isa<BlockArgument>(v) &&
                     v.getParentBlock() == domain.getParentBlock()
                 ? v
                 : Value{};
    auto make = [&](StringRef n, ValueRange args,
                    ArrayRef<NamedAttribute> attrs = {}) -> Value {
      return mapped[v] = inst(op, n, args, v.getType(), attrs)->getResult(0);
    };
    if (named(op, "kir.constant") && v.getType().isInteger(32))
      return make("constant", {}, op->getAttrs());
    if (named(op, "kir.view_load") &&
        op->getAttrOfType<StringAttr>("layout") == "ia" &&
        owner(op->getOperand(1)) && op->getOperand(0) == domain)
      return make("read", {domain, row});
    if (mapCode(op, "cast")) {
      Value src = op->getOperand(0);
      if (v.getType() == src.getType())
        return mapped[v] = expr(src);
      if (getElementTypeOrSelf(v).isInteger(32) &&
          getElementTypeOrSelf(src).isIndex()) {
        if (linearIndex(src))
          return make("ordinal", {domain, row});
        if (columns(src))
          return make("member_index", {domain, row});
      }
    }
    if (mapCode(op, "add") && getElementTypeOrSelf(v).isInteger(32)) {
      Value a = expr(op->getOperand(0)), c = expr(op->getOperand(1));
      if (a && c)
        return make("add", {a, c});
    }
    if (named(op, "kir.gather") && literal(op->getOperand(2), 1)) {
      auto key = expr(op->getOperand(1));
      if (key && isa<RankedTensorType>(key.getType()) &&
          getElementTypeOrSelf(key).isInteger(32) &&
          key.getType() == memberType(v.getType()))
        return make("index_read", {op->getOperand(0), key},
                    {b.getNamedAttr("in_bounds", b.getUnitAttr())});
    }
    return {};
  }
  bool body(Block &source) {
    DenseMap<Operation *, Count> counts;
    for (auto &op : source.without_terminator())
      if (auto count = privateBins(op))
        counts.try_emplace(count->load, *count);
    for (auto &op : source.without_terminator()) {
      if (auto it = counts.find(&op); it != counts.end()) {
        auto &count = it->second;
        auto result = count.reduce->getResult(0);
        mapped[result] =
            inst(count.reduce, "count_keys", {op.getOperand(0), row},
                 result.getType(),
                 {b.getNamedAttr("span", b.getI64IntegerAttr(count.span))})
                ->getResult(0);
      } else if (named(&op, "kir.reduce_by_key")) {
        if (!mapped.count(op.getResult(0)))
          return false;
      } else if (named(&op, "kir.atomic.rmw")) {
        if (op.getAttrOfType<StringAttr>("ordering") != "relaxed" ||
            op.getAttrOfType<StringAttr>("mode") != "add")
          return false;
        auto key = expr(op.getOperand(1)), delta = expr(op.getOperand(2));
        if (!key || !delta || !isa<RankedTensorType>(key.getType()) ||
            !getElementTypeOrSelf(key).isInteger(32) ||
            !delta.getType().isInteger(32) ||
            key.getType() != memberType(op.getResult(0).getType()))
          return false;
        mapped[op.getResult(0)] =
            inst(&op, "atomic_add", {op.getOperand(0), key, delta},
                 key.getType(),
                 {b.getNamedAttr("in_bounds", b.getUnitAttr()),
                  b.getNamedAttr("ordering", op.getAttr("ordering"))})
                ->getResult(0);
      } else if (named(&op, "kir.scatter_unique")) {
        auto key = expr(op.getOperand(1)), v = expr(op.getOperand(3));
        if (!literal(op.getOperand(2), 1) || !key || !v ||
            key.getType() != v.getType() ||
            !isa<RankedTensorType>(v.getType()) ||
            !getElementTypeOrSelf(v).isInteger(32))
          return false;
        inst(&op, "unique_put", {op.getOperand(0), key, v}, {},
             {b.getNamedAttr("in_bounds", b.getUnitAttr())});
      } else if (named(&op, "kir.view_store") &&
                 (op.getAttrOfType<StringAttr>("layout") == "ia" ||
                  op.getAttrOfType<StringAttr>("layout") == "ai") &&
                 owner(op.getOperand(2))) {
        auto v = expr(op.getOperand(1));
        if (!v)
          return false;
        auto *write = inst(&op, "write", {op.getOperand(0), row, v}, {});
        if (op.getAttrOfType<StringAttr>("layout") == "ai")
          write->setAttr("axes", b.getDenseI64ArrayAttr({1, 0}));
      } else if (named(&op, "kir.view_load") || named(&op, "kir.gather")) {
        // Preserve the original read order relative to atomic updates.
        if (!op.use_empty() && !expr(op.getResult(0)))
          return false;
      } else if (!isMemoryEffectFree(&op))
        return false;
    }
    inst(&source.back(), "end", {}, {});
    return true;
  }
};
} // namespace
bool selectIndexedRows(func::FuncOp fn, Operation *loop, StringRef dialect,
                       const CallFacts *facts) {
  if (loop->getNumOperands() != 1)
    return false;
  bool supported =
      loop->walk([](Operation *op) {
            bool effect = named(op, "kir.atomic.rmw") ||
                          named(op, "kir.reduce_by_key") ||
                          (named(op, "kir.view_store") &&
                           op->getAttrOfType<StringAttr>("layout") == "ai");
            return effect ? WalkResult::interrupt() : WalkResult::advance();
          })
          .wasInterrupted();
  if (!supported)
    return false;
  for (auto &op : fn.front().without_terminator())
    if (&op != loop && !isMemoryEffectFree(&op))
      return false;
  auto *range = unitDomain(loop->getOperand(0));
  if (!range)
    return false;
  for (Value domain : fn.getArguments()) {
    auto type = dyn_cast<MemRefType>(domain.getType());
    if (!type || type.getRank() != 2 ||
        !matchesExtent(range->getOperand(1), domain, 0, facts))
      continue;
    Rows rows{OpBuilder(loop), dialect, domain,
              loop->getRegion(0).front().getArgument(0), facts};
    OperationState state(loop->getLoc(), (dialect + ".parallel").str());
    state.addOperands(domain);
    state.addRegion();
    auto *region = rows.b.create(state);
    auto &bb = region->getRegion(0).emplaceBlock();
    rows.row = bb.addArgument(rows.b.getIndexType(), loop->getLoc());
    rows.b.setInsertionPointToStart(&bb);
    if (!rows.body(loop->getRegion(0).front())) {
      region->erase();
      continue;
    }
    SmallVector<Operation *> old;
    for (auto &op : fn.front().without_terminator())
      if (&op != region)
        old.push_back(&op);
    for (auto *op : llvm::reverse(old))
      op->erase();
    fn->removeAttr("kir.structured");
    fn->setAttr(
        "kir.domain_arg",
        rows.b.getI64IntegerAttr(cast<BlockArgument>(domain).getArgNumber()));
    return true;
  }
  return false;
}
} // namespace intentdsl::kir
