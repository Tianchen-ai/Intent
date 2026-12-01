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
Value axisOf(Value dim, unsigned axis) {
  auto *op = dim.getDefiningOp();
  return named(op, "kir.dim") &&
                 op->getAttrOfType<IntegerAttr>("axis").getInt() == axis
             ? op->getOperand(0)
             : Value{};
}
Value domainOf(Value range, unsigned axis) {
  auto *op = range.getDefiningOp();
  return named(op, "kir.domain") && literal(op->getOperand(0), 0) &&
                 literal(op->getOperand(2), 1)
             ? axisOf(op->getOperand(1), axis)
             : Value{};
}
struct Rows {
  OpBuilder b;
  StringRef dialect;
  Value domain, iv, row;
  DenseMap<Value, Value> mapped;
  Operation *inst(Operation *source, StringRef kind, ValueRange args,
                  TypeRange results, ArrayRef<NamedAttribute> attrs = {}) {
    OperationState s(source->getLoc(), (dialect + "." + kind).str());
    s.addOperands(args);
    s.addTypes(results);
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
    return named(op, "kir.indices") && domainOf(op->getOperand(0), 1) == domain;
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
            axisOf(mul->getOperand(1 - j), 1) == domain)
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
          key.getType() == v.getType())
        return make("index_read", {op->getOperand(0), key},
                    {b.getNamedAttr("in_bounds", b.getUnitAttr())});
    }
    return {};
  }
  bool body(Block &source) {
    for (auto &op : source.without_terminator()) {
      if (named(&op, "kir.atomic.rmw")) {
        if (op.getAttrOfType<StringAttr>("ordering") != "relaxed" ||
            op.getAttrOfType<StringAttr>("mode") != "add")
          return false;
        auto key = expr(op.getOperand(1)), delta = expr(op.getOperand(2));
        if (!key || !delta || !isa<RankedTensorType>(key.getType()) ||
            !getElementTypeOrSelf(key).isInteger(32) ||
            !delta.getType().isInteger(32) ||
            key.getType() != op.getResult(0).getType())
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
                 op.getAttrOfType<StringAttr>("layout") == "ia" &&
                 owner(op.getOperand(2))) {
        auto v = expr(op.getOperand(1));
        if (!v)
          return false;
        inst(&op, "write", {op.getOperand(0), row, v}, {});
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
bool selectIndexedRows(func::FuncOp fn, Operation *loop, StringRef dialect) {
  if (loop->getNumOperands() != 1 || !loop->walk([](Operation *op) {
                                            return named(op, "kir.atomic.rmw")
                                                       ? WalkResult::interrupt()
                                                       : WalkResult::advance();
                                          })
                                          .wasInterrupted())
    return false;
  for (auto &op : fn.front().without_terminator())
    if (&op != loop && !isMemoryEffectFree(&op))
      return false;
  auto domain = domainOf(loop->getOperand(0), 0);
  if (!domain || !isa<BlockArgument>(domain) ||
      cast<MemRefType>(domain.getType()).getRank() != 2)
    return false;
  Rows rows{OpBuilder(loop), dialect, domain,
            loop->getRegion(0).front().getArgument(0)};
  OperationState state(loop->getLoc(), (dialect + ".parallel").str());
  state.addOperands(domain);
  state.addRegion();
  auto *region = rows.b.create(state);
  auto &bb = region->getRegion(0).emplaceBlock();
  rows.row = bb.addArgument(rows.b.getIndexType(), loop->getLoc());
  rows.b.setInsertionPointToStart(&bb);
  if (!rows.body(loop->getRegion(0).front())) {
    region->erase();
    return false;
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
} // namespace intentdsl::kir
