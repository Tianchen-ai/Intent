#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
namespace intentdsl::kir {
using namespace mlir;
namespace {
bool is(Operation *op, StringRef n) {
  return op && op->getName().getStringRef() == n;
}
StringRef combine(Region &region) {
  auto &b = region.front();
  auto *op = b.back().getOperand(0).getDefiningOp();
  if (b.getOperations().size() != 2 || !is(op, "kir.map") ||
      op->hasAttr("fastmath") || op->hasAttr("denormal-fp-math") ||
      !llvm::equal(op->getOperands(), b.getArguments()))
    return {};
  return op->getAttrOfType<StringAttr>("opcode").getValue();
}
bool identity(Value v, StringRef code) {
  auto *p = v.getDefiningOp();
  if (is(p, "kir.full"))
    p = p->getOperand(0).getDefiningOp();
  auto attr = is(p, "kir.constant") ? p->getAttrOfType<FloatAttr>("value")
                                    : FloatAttr{};
  if (!attr || !attr.getType().isF32())
    return false;
  auto f = attr.getValue();
  return (code == "add" && f.isZero() && !f.isNegative()) ||
         (code == "maximum_num" && f.isInfinity() && f.isNegative());
}
StringRef reduction(Operation *op) {
  if (!is(op, "kir.reduce") ||
      op->getAttrOfType<IntegerAttr>("axis").getInt() != 1)
    return {};
  auto code = combine(op->getRegion(0));
  return identity(op->getOperand(1), code) ? code : StringRef{};
}
// A segmented fold is interchangeable with a row reduction only when the
// summary and the merge implement the same monoid over the unmodified input.
StringRef rowReduction(Operation *op) {
  if (auto code = reduction(op); !code.empty())
    return code;
  if (!is(op, "kir.region_fold") || op->getNumOperands() != 2 ||
      op->getAttrOfType<IntegerAttr>("axis").getInt() != 1)
    return {};
  auto code = combine(op->getRegion(1));
  if (!identity(op->getOperand(1), code))
    return {};
  auto &bb = op->getRegion(0).front();
  auto *summary = bb.back().getOperand(0).getDefiningOp();
  if (reduction(summary) != code)
    return {};
  auto v = summary->getOperand(0);
  if (auto *cast = v.getDefiningOp();
      is(cast, "kir.map") &&
      cast->getAttrOfType<StringAttr>("opcode") == "cast" &&
      v.getType() == cast->getOperand(0).getType())
    v = cast->getOperand(0);
  return v == bb.getArgument(0) ? code : StringRef{};
}
} // namespace
bool selectRowReductions(func::FuncOp fn, StringRef dialect) {
  auto mode = fn->getAttrOfType<StringAttr>("kir.normalization");
  if (fn->hasAttr("kir.strict_numerics") || (mode && mode == "source"))
    return false;
  Operation *store = nullptr;
  for (auto &op : fn.front().without_terminator()) {
    if (is(&op, "kir.view_store")) {
      if (store || op.getAttrOfType<StringAttr>("layout") != "aa")
        return false;
      store = &op;
    } else if (!is(&op, "kir.view_load") && !isMemoryEffectFree(&op))
      return false;
  }
  if (!store || !llvm::any_of(fn.front(), [](Operation &op) {
        return !rowReduction(&op).empty();
      }))
    return false;
  Value dest = store->getOperand(0);
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi) {
    llvm::consumeError(abi.takeError());
    return false;
  }
  auto desc = [&](Value v) {
    return (*abi->getAsArray())[cast<BlockArgument>(v).getArgNumber()]
        .getAsObject();
  };
  if (!isa<BlockArgument>(dest))
    return false;
  auto shape = desc(dest)->getArray("dims");
  for (Value arg : fn.getArguments()) {
    auto type = getElementTypeOrSelf(arg);
    if (!type.isF32() && !type.isF16() && !type.isBF16())
      return false;
    if (arg != dest && isa<MemRefType>(arg.getType()) &&
        desc(arg)->getString("direction") != "In")
      return false;
  }
  fn.getContext()->loadDialect<arith::ArithDialect>();
  OpBuilder b(&fn.front().front());
  OperationState space(fn.getLoc(), (dialect + ".parallel").str());
  space.addOperands(dest);
  space.addRegion();
  auto *loop = b.create(space);
  auto &body = loop->getRegion(0).emplaceBlock();
  Value row = body.addArgument(b.getIndexType(), fn.getLoc());
  b.setInsertionPointToStart(&body);
  auto rowType = [](Value v) {
    return RankedTensorType::get({ShapedType::kDynamic},
                                 getElementTypeOrSelf(v));
  };
  auto emit = [&](Operation *op, StringRef kind, ValueRange args,
                  TypeRange types) {
    OperationState state(op->getLoc(), (dialect + "." + kind).str());
    state.addOperands(args);
    state.addTypes(types);
    return b.create(state);
  };
  DenseMap<std::pair<Value, unsigned>, Value> cache;
  std::function<Value(Value, bool)> project = [&](Value v,
                                                  bool rowScalar) -> Value {
    auto key = std::make_pair(v, unsigned(rowScalar));
    if (auto it = cache.find(key); it != cache.end())
      return it->second;
    auto *op = v.getDefiningOp();
    if (!op)
      return v.getType().isF32() ? v : Value();
    if (is(op, "kir.constant")) {
      if (!v.getType().isF32())
        return {};
      auto *c = emit(op, "constant", {}, v.getType());
      c->setAttr("value", op->getAttr("value"));
      return cache[key] = c->getResult(0);
    }
    if (is(op, "kir.view_load")) {
      Value a = op->getOperand(0);
      if (!isa<BlockArgument>(a) || a == dest)
        return {};
      auto dims = desc(a)->getArray("dims");
      auto layout = op->getAttrOfType<StringAttr>("layout");
      if (layout == "aa" && *dims == *shape)
        return cache[key] =
                   emit(op, "read", {a, row}, rowType(a))->getResult(0);
      if (!rowScalar && layout == "a" && dims->back() == shape->back())
        return cache[key] = emit(op, "read", a, rowType(a))->getResult(0);
      return {};
    }
    if (auto code = rowReduction(op); rowScalar && !code.empty()) {
      Value x = project(op->getOperand(0), false);
      if (!x || !isa<RankedTensorType>(x.getType()) ||
          !getElementTypeOrSelf(x).isF32())
        return {};
      auto *fold =
          emit(op, code == "add" ? "sum" : "max_num", x, b.getF32Type());
      fold->setAttr("fastmath",
                    arith::FastMathFlagsAttr::get(
                        fn.getContext(), arith::FastMathFlags::reassoc));
      return cache[key] = fold->getResult(0);
    }
    if (is(op, "kir.slice") && op->getAttrOfType<StringAttr>("layout") == "an")
      return project(op->getOperand(0), true);
    if (!is(op, "kir.map"))
      return {};
    auto kind = op->getAttrOfType<StringAttr>("opcode").getValue();
    if (op->hasAttr("saturate"))
      return {};
    if (kind == "cast" && v.getType() == op->getOperand(0).getType())
      return project(op->getOperand(0), rowScalar);
    if (!llvm::is_contained(ArrayRef<StringRef>{"add", "sub", "mul", "rsqrt",
                                                "exp", "fdiv", "cast"},
                            kind))
      return {};
    SmallVector<Value> args;
    for (auto a : op->getOperands()) {
      auto x = project(a, rowScalar);
      if (!x)
        return {};
      args.push_back(x);
    }
    auto elem = getElementTypeOrSelf(v);
    if (!elem.isF32() && !(kind == "cast" && (elem.isF16() || elem.isBF16())))
      return {};
    Type result =
        llvm::any_of(
            args, [&](Value x) { return isa<RankedTensorType>(x.getType()); })
            ? Type(rowType(v))
            : elem;
    auto *inst = emit(op, kind == "fdiv" ? "div" : kind, args, result);
    for (auto attr : {"fastmath", "denormal-fp-math"})
      if (op->hasAttr(attr))
        inst->setAttr(attr, op->getAttr(attr));
    return cache[key] = inst->getResult(0);
  };
  auto result = project(store->getOperand(1), false);
  if (!result || result.getType() != rowType(dest)) {
    loop->erase();
    return false;
  }
  emit(store, "write", {dest, row, result}, {});
  emit(store, "end", {}, {});
  auto *ret = fn.front().getTerminator();
  while (ret->getPrevNode() != loop)
    ret->getPrevNode()->erase();
  fn->removeAttr("kir.structured");
  fn->setAttr("kir.domain_arg",
              b.getI64IntegerAttr(cast<BlockArgument>(dest).getArgNumber()));
  return true;
}
} // namespace intentdsl::kir
