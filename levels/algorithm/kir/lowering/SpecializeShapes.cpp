#include "BoundExtent.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::kir {
using namespace mlir;
namespace {
IntegerAttr literal(Value v) {
  auto *op = v.getDefiningOp();
  return op && op->getName().getStringRef() == "kir.constant"
             ? op->getAttrOfType<IntegerAttr>("value")
             : IntegerAttr{};
}
IntegerAttr foldMap(Operation &op, llvm::function_ref<IntegerAttr(Value)> lookup) {
  Type out = op.getResult(0).getType();
  if (!out.isIntOrIndex())
    return {};
  auto name = op.getAttrOfType<StringAttr>("opcode").getValue();
  SmallVector<APInt> args;
  for (Value v : op.getOperands()) {
    auto attr = lookup(v);
    if (!attr)
      return {};
    args.push_back(attr.getValue());
  }
  APInt x = args.front();
  bool u =
      op.getOperand(0).getType().isUnsignedInteger() || x.getBitWidth() == 1;
  if (name == "cast") {
    if (out.isInteger(1))
      return IntegerAttr::get(out, !x.isZero());
    unsigned bits = out.isIndex() ? IndexType::kInternalStorageBitWidth
                                  : out.getIntOrFloatBitWidth();
    return IntegerAttr::get(out, u ? x.zextOrTrunc(bits) : x.sextOrTrunc(bits));
  }
  if (name == "select")
    return IntegerAttr::get(out, args[x.isZero() ? 2 : 1]);
  if (args.size() != 2)
    return {};
  auto y = args[1];
  bool lt = u ? x.ult(y) : x.slt(y);
  if (name == "eq")
    return IntegerAttr::get(out, x == y);
  if (name == "ne")
    return IntegerAttr::get(out, x != y);
  if (name == "lt")
    return IntegerAttr::get(out, lt);
  if (name == "le")
    return IntegerAttr::get(out, lt || x == y);
  if (name == "gt")
    return IntegerAttr::get(out, !lt && x != y);
  if (name == "ge")
    return IntegerAttr::get(out, !lt);
  if (name == "add")
    x += y;
  else if (name == "sub")
    x -= y;
  else if (name == "mul")
    x *= y;
  else if (name == "bit_and" || name == "logical_and")
    x &= y;
  else if (name == "bit_or" || name == "logical_or")
    x |= y;
  else if (name == "bit_xor")
    x ^= y;
  else if (name == "minimum")
    x = lt ? x : y;
  else if (name == "maximum")
    x = lt ? y : x;
  else if (name == "floordiv" || name == "ceildiv" || name == "rem") {
    if (y.isZero() || (!u && x.isMinSignedValue() && y.isAllOnes()))
      return {};
    auto rem = u ? x.urem(y) : x.srem(y);
    bool negative = !u && x.isNegative() != y.isNegative();
    x = name == "rem" ? rem : u ? x.udiv(y) : x.sdiv(y);
    if (!rem.isZero() && name == "floordiv" && negative)
      --x;
    if (!rem.isZero() && name == "ceildiv" && !negative)
      ++x;
  } else
    return {};
  return IntegerAttr::get(out, x);
}
// Consult bound scalars only while evaluating the backward slice of a call
// precondition. Other consumers keep their original runtime ABI operands.
IntegerAttr boundCondition(Value value, const CallFacts *facts,
                           DenseMap<Value, IntegerAttr> &cache) {
  if (auto it = cache.find(value); it != cache.end())
    return it->second;
  IntegerAttr attr = literal(value);
  if (!attr && value.getType().isIntOrIndex()) {
    if (auto arg = dyn_cast<BlockArgument>(value);
        arg && facts && isa<func::FuncOp>(arg.getOwner()->getParentOp()) &&
        arg.getArgNumber() < facts->arguments.size()) {
      if (auto *record = facts->arguments[arg.getArgNumber()].getAsObject())
        if (auto n = record->getInteger("scalar"))
          attr = IntegerAttr::get(value.getType(), *n);
    } else if (auto *op = value.getDefiningOp();
               op && op->getName().getStringRef() == "kir.map") {
      attr = foldMap(*op, [&](Value v) { return boundCondition(v, facts, cache); });
    }
  }
  cache.try_emplace(value, attr);
  return attr;
}
LogicalResult specialize(Block &block, const CallFacts *facts, bool unconditional) {
  for (Operation &op : llvm::make_early_inc_range(block)) {
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      auto pred = literal(branch.getCondition());
      if (!pred && facts && branch.walk([](Operation *inner) {
            return inner->getName().getStringRef() == "kir.require"
                       ? WalkResult::interrupt() : WalkResult::advance();
          }).wasInterrupted()) {
        DenseMap<Value, IntegerAttr> cache;
        pred = boundCondition(branch.getCondition(), facts, cache);
      }
      if (pred) {
        auto &chosen = pred.getValue().isZero() ? branch.getElseRegion()
                                                : branch.getThenRegion();
        if (!chosen.empty()) {
          auto &body = chosen.front();
          if (failed(specialize(body, facts, unconditional)))
            return failure();
          auto *yield = body.getTerminator();
          branch.replaceAllUsesWith(yield->getOperands());
          yield->erase();
          block.getOperations().splice(op.getIterator(), body.getOperations());
        }
        op.erase();
        continue;
      }
    }
    for (Region &region : op.getRegions())
      for (Block &body : region)
        if (failed(specialize(body, facts, false)))
          return failure();
    auto name = op.getName().getStringRef();
    IntegerAttr val;
    if (name == "kir.dim") {
      auto n =
          boundExtent(op.getOperand(0),
                      op.getAttrOfType<IntegerAttr>("axis").getInt(), facts);
      if (n) {
        val = IntegerAttr::get(op.getResult(0).getType(), *n);
        // Retain the view which defines the dispatch extent even when two
        // arguments happen to have the same bound at this call.
        if (auto arg = dyn_cast<BlockArgument>(op.getOperand(0));
            arg && isa<func::FuncOp>(arg.getOwner()->getParentOp()))
          for (auto &use : op.getResult(0).getUses())
            if (use.getOperandNumber() == 1 &&
                use.getOwner()->getName().getStringRef() == "kir.domain")
              use.getOwner()->setAttr(
                  "kir.bound_axis",
                  Builder(op.getContext())
                      .getDenseI64ArrayAttr(
                          {int64_t(arg.getArgNumber()),
                           op.getAttrOfType<IntegerAttr>("axis").getInt()}));
      }
    } else if (name == "kir.map") {
      if (op.getAttrOfType<StringAttr>("opcode") == "select") {
        if (auto cond = literal(op.getOperand(0))) {
          auto x = op.getOperand(cond.getValue().isZero() ? 2 : 1);
          if (x.getType() == op.getResult(0).getType()) {
            op.getResult(0).replaceAllUsesWith(x);
            op.erase();
            continue;
          }
        }
      }
      val = foldMap(op, literal);
    } else if (name == "kir.require") {
      DenseMap<Value, IntegerAttr> cache;
      if (auto pred = boundCondition(op.getOperand(0), facts, cache)) {
        if (!pred.getValue().isZero())
          op.erase();
        else if (unconditional)
          return op.emitError("call precondition failed");
      }
    }
    if (val) {
      OpBuilder b(&op);
      OperationState state(op.getLoc(), "kir.constant");
      state.addAttribute("value", val);
      state.addTypes(val.getType());
      auto constant = b.create(state)->getResult(0);
      op.getResult(0).replaceAllUsesWith(constant);
    }
  }
  for (Operation *op = &block.back(), *prev; op; op = prev) {
    prev = op->getPrevNode();
    if (isOpTriviallyDead(op))
      op->erase();
  }
  return success();
}
} // namespace
LogicalResult specializeShapes(func::FuncOp fn, const CallFacts *facts) {
  return specialize(fn.front(), facts, true);
}
} // namespace intentdsl::kir
