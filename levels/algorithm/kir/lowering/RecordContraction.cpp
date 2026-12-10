#include "BoundExtent.h"
#include "OwnerAssembly.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::kir {
using namespace mlir;
namespace {
Operation *asOp(Value value, StringRef name, unsigned arity) {
  auto *op = value ? value.getDefiningOp() : nullptr;
  return op && op->getName().getStringRef() == name &&
                 op->getNumOperands() == arity ? op : nullptr;
}

Operation *asMap(Value value, StringRef opcode, unsigned arity) {
  auto *op = asOp(value, "kir.map", arity);
  return op && op->getAttrOfType<StringAttr>("opcode") == opcode &&
                 !op->hasAttr("saturate") ? op : nullptr;
}

Value arg(Operation *op, unsigned i) {
  return op && i < op->getNumOperands() ? op->getOperand(i) : Value{};
}

Value first(Value value, StringRef opcode) {
  return arg(asMap(value, opcode, 1), 0);
}

bool constant(Value value, int64_t n) {
  auto *op = asOp(value, "kir.constant", 0);
  if (auto a = op ? op->getAttrOfType<IntegerAttr>("value") : IntegerAttr{})
    return a.getType().isInteger(1) ? int64_t(a.getValue().getBoolValue()) == n
                                    : a.getInt() == n;
  if (auto a = op ? op->getAttrOfType<FloatAttr>("value") : FloatAttr{})
    return a.getValueAsDouble() == n;
  if (Value inner = first(value, "cast"))
    return inner.getType() == value.getType() && constant(inner, n);
  return n >= -128 && n < 0 && constant(first(value, "negate"), -n);
}

Value withConstant(Value value, StringRef opcode, int64_t n) {
  auto *op = asMap(value, opcode, 2);
  return constant(arg(op, 1), n) ? arg(op, 0) : Value{};
}

bool sameIndex(Value wrapped, Value index) {
  if (wrapped == index)
    return true;
  auto *choose = asMap(wrapped, "select", 3);
  return arg(choose, 2) == index &&
         withConstant(arg(choose, 0), "lt", 0) == index;
}

Value sumInput(Value result) {
  auto *op = asOp(result, "kir.reduce", 2);
  if (!op || op->getAttrOfType<IntegerAttr>("axis").getInt() != 0 ||
      !constant(op->getOperand(1), 0))
    return {};
  auto &body = op->getRegion(0).front();
  auto *add = asMap(body.back().getOperand(0), "add", 2);
  return add && add->getOperands() == body.getArguments() ? op->getOperand(0) : Value{};
}

bool span(Value domain, Value view, unsigned axis, const CallFacts *facts) {
  auto *op = asOp(domain, "kir.domain", 3);
  return constant(arg(op, 0), 0) && constant(arg(op, 2), 1) &&
         matchesExtent(arg(op, 1), view, axis, facts);
}

bool isOp(Operation *op, StringRef name) {
  return op && op->getName().getStringRef() == name;
}

// Check the record's byte projections separately from the arithmetic. The
// row and group coordinates are identical for the nibbles and all scales.
struct RecordAccess {
  Value weights, row, group, lanes;
  Q4KRecord layout;

  Value byteIndex(Value value) {
    auto *gather = asOp(first(value, "cast"), "kir.gather", 4);
    auto *indices = asOp(arg(gather, 1), "kir.pack", 3);
    return arg(gather, 0) == weights && constant(arg(gather, 2), 1) &&
                   arg(indices, 0) == row && arg(indices, 1) == group
               ? arg(indices, 2) : Value{};
  }

  bool byte(Value value, int offset) {
    auto *load = asOp(first(value, "cast"), "kir.view_load", 4);
    if (!load || load->getAttrOfType<StringAttr>("layout") != "iii" ||
        arg(load, 0) != weights || !sameIndex(arg(load, 1), row) ||
        !sameIndex(arg(load, 2), group))
      return false;
    Value at = arg(load, 3);
    return constant(at, offset) ||
           (offset > 0 && constant(withConstant(at, "add", 1), offset - 1));
  }

  bool half(Value value, int offset) {
    auto *bits = asMap(first(first(value, "cast"), "bitcast"), "bit_or", 2);
    return byte(arg(bits, 0), offset) &&
           byte(withConstant(arg(bits, 1), "shl", 8), offset + 1);
  }

  bool subgroup(Value value) {
    return withConstant(value, "floordiv", layout.group) == lanes;
  }

  bool factorByte(Value value, int offset) {
    auto *at = asMap(byteIndex(value), "add", 2);
    return constant(arg(at, 0), offset) &&
           subgroup(withConstant(arg(at, 1), "rem", layout.halfGroups));
  }

  bool factor(Value value, bool minimum) {
    auto *choice = asMap(value, "select", 3);
    auto *upper = asMap(arg(choice, 2), "bit_or", 2);
    Value raw = withConstant(arg(choice, 1), "bit_and",
                             (1 << layout.scaleBits) - 1);
    auto offset = layout.factors + (minimum ? layout.halfGroups : 0);
    auto upperBits = minimum
        ? withConstant(arg(upper, 1), "shr", layout.nibbleBits)
        : withConstant(arg(upper, 1), "bit_and", (1 << layout.nibbleBits) - 1);
    return subgroup(withConstant(arg(choice, 0), "lt", layout.halfGroups)) &&
           factorByte(raw, offset) &&
           withConstant(withConstant(arg(upper, 0), "shl", layout.nibbleBits),
                        "shr", layout.scaleBits) == raw &&
           factorByte(upperBits, layout.factors + 2 * layout.halfGroups);
  }

  bool unpack(Value value) {
    auto *shift = asMap(withConstant(value, "bit_and", (1 << layout.nibbleBits) - 1),
                        "shr", 2);
    auto *at = asMap(byteIndex(arg(shift, 0)), "add", 2);
    auto *base = asMap(arg(at, 0), "add", 2);
    auto *pair = asMap(arg(base, 1), "mul", 2);
    return constant(arg(base, 0), layout.packed) &&
           constant(arg(pair, 0), layout.group) &&
           withConstant(arg(pair, 1), "floordiv", 2 * layout.group) == lanes &&
           withConstant(arg(at, 1), "rem", layout.group) == lanes &&
           subgroup(withConstant(withConstant(first(arg(shift, 1), "cast"), "mul",
                                               layout.nibbleBits), "rem", 2));
  }
};

Value field(Value value, int64_t key) {
  auto *op = asOp(value, "kir.project", 1);
  return op && op->getAttrOfType<IntegerAttr>("key").getInt() == key
             ? op->getOperand(0) : Value{};
}

bool compares(Value value, StringRef code, Value l, Value r) {
  auto *op = asMap(value, code, 2);
  return op && arg(op, 0) == l && arg(op, 1) == r;
}

bool firstMaximum(Value reduced, Value activation) {
  auto *op = asOp(reduced, "kir.reduce", 2);
  if (!op || op->getAttrOfType<IntegerAttr>("axis").getInt() != 0)
    return false;
  auto *inputs = asOp(arg(op, 0), "kir.pack", 2);
  auto *seed = asOp(arg(op, 1), "kir.pack", 2);
  Value values = arg(inputs, 0);
  auto *axis = asOp(arg(inputs, 1), "kir.axis_indices", 1);
  auto *initial = asOp(arg(seed, 0), "kir.constant", 0);
  auto initialValue = initial ? initial->getAttrOfType<FloatAttr>("value") : FloatAttr{};
  if (first(values, "abs") != activation || !axis || arg(axis, 0) != values ||
      axis->getAttrOfType<IntegerAttr>("axis").getInt() != 0 || !initialValue ||
      !initialValue.getValue().isInfinity() || !initialValue.getValue().isNegative() ||
      !constant(arg(seed, 1), INT64_MAX))
    return false;
  auto &body = op->getRegion(0).front();
  if (body.getNumArguments() != 2)
    return false;
  auto *results = asOp(arg(&body.back(), 0), "kir.pack", 2);
  auto *mag = asMap(arg(results, 0), "select", 3);
  auto *pos = asMap(arg(results, 1), "select", 3);
  if (!mag || !pos || arg(mag, 0) != arg(pos, 0))
    return false;
  Value l = arg(mag, 1), r = arg(mag, 2), i = arg(pos, 1), j = arg(pos, 2);
  auto *leftNan = asMap(arg(mag, 0), "select", 3);
  auto *rightNan = asMap(arg(leftNan, 1), "select", 3);
  auto *order = asMap(arg(leftNan, 2), "bit_or", 2);
  auto *tie = asMap(arg(order, 1), "bit_and", 2);
  return field(l, 0) == body.getArgument(0) && field(r, 0) == body.getArgument(1) &&
         field(i, 1) == body.getArgument(0) && field(j, 1) == body.getArgument(1) &&
         first(arg(leftNan, 0), "isnan") == l && first(arg(rightNan, 0), "isnan") == r &&
         compares(arg(rightNan, 1), "le", i, j) && constant(arg(rightNan, 2), 1) &&
         compares(arg(order, 0), "gt", l, r) && compares(arg(tie, 0), "eq", l, r) &&
         compares(arg(tie, 1), "le", i, j);
}

Operation *quantizedMultiply(Value codes) {
  Value clip = first(codes, "cast");
  Value floor = withConstant(clip, "minimum", 127);
  Value rounded = withConstant(floor, "maximum", -128);
  return asMap(first(rounded, "rint"), "mul", 2);
}

bool q8kEncoding(Value scale, Operation *multiply, Value x, Value group) {
  Value values = arg(multiply, 0), inverse = arg(multiply, 1);
  auto *load = asOp(values, "kir.view_load", 2);
  auto inv = inverse ? inverse.getDefiningOp<scf::IfOp>() : scf::IfOp{};
  auto ds = scale ? scale.getDefiningOp<scf::IfOp>() : scf::IfOp{};
  if (!load || load->getAttrOfType<StringAttr>("layout") != "ia" ||
      arg(load, 0) != x || !sameIndex(arg(load, 1), group) ||
      !inv || !ds || inv.getElseRegion().empty() || ds.getElseRegion().empty())
    return false;
  Value reduced = field(withConstant(inv.getCondition(), "gt", 0), 0);
  auto div = [&](scf::IfOp op, int numerator) -> Value {
    Value result = arg(op.thenBlock()->getTerminator(), 0);
    auto *divide = asMap(result, "fdiv", 2);
    return constant(arg(divide, 0), numerator) &&
                   constant(arg(op.elseBlock()->getTerminator(), 0), 0)
               ? arg(divide, 1) : Value{};
  };
  auto *extreme = asOp(div(inv, -127), "kir.slice", 2);
  auto *wrap = asMap(arg(extreme, 1), "select", 3);
  Value pos = wrap ? arg(wrap, 2) : arg(extreme, 1);
  return reduced && firstMaximum(reduced, values) &&
         field(withConstant(ds.getCondition(), "gt", 0), 0) == reduced &&
         div(ds, 1) == inverse && extreme &&
         extreme->getAttrOfType<StringAttr>("layout") == "i" &&
         arg(extreme, 0) == values && field(pos, 1) == reduced &&
         sameIndex(arg(extreme, 1), pos);
}

struct FuseRecordFold : RewritePattern {
  explicit FuseRecordFold(MLIRContext *ctx, const CallFacts *facts)
      : RewritePattern("kir.view_store", 1, ctx), facts(facts) {}

  LogicalResult matchAndRewrite(Operation *store, PatternRewriter &b) const override {
    auto *outer = store->getParentOp();
    auto fn = store->getParentOfType<func::FuncOp>();
    if (!isOp(outer, "kir.forall") || outer->getNumOperands() != 1 ||
        outer->getParentOp() != fn || fn.getNumArguments() != 3 ||
        !fn->hasAttr("kir.structured") ||
        store->getAttrOfType<StringAttr>("layout") != "i")
      return b.notifyMatchFailure(store, "requires a single output row coordinate");
    Value out = arg(store, 0);
    auto &body = outer->getRegion(0).front();
    Value row = body.getArgument(0);
    auto *bufferLoad = asOp(sumInput(arg(store, 1)), "kir.buffer_load", 1);
    Value partials = arg(bufferLoad, 0);
    auto *buffer = asOp(partials, "kir.buffer", 1);
    if (!buffer || bufferLoad->getAttrOfType<StringAttr>("layout") != "a" ||
        !sameIndex(arg(store, 2), row) || !span(arg(outer, 0), out, 0, facts))
      return b.notifyMatchFailure(store, "publication does not fold a private group buffer");
    Operation *item = nullptr;
    for (Operation *user : partials.getUsers())
      if (user != bufferLoad) {
        if (item || !isOp(user, "kir.buffer_store") || arg(user, 0) != partials)
          return b.notifyMatchFailure(store, "group buffer has another use");
        item = user;
      }
    auto *inner = item ? item->getParentOp() : nullptr;
    if (!isOp(inner, "kir.forall") || inner->getParentOp() != outer ||
        inner->getNumOperands() != 1 || item->getAttrOfType<StringAttr>("layout") != "i")
      return b.notifyMatchFailure(store, "group contributions do not form a complete inner loop");
    Value group = inner->getRegion(0).front().getArgument(0);
    auto *scaled = asMap(arg(item, 1), "mul", 2);
    auto *delta = asMap(arg(scaled, 1), "sub", 2);
    auto *pos = asMap(arg(delta, 0), "mul", 2), *neg = asMap(arg(delta, 1), "mul", 2);
    auto *positive = asMap(sumInput(first(arg(pos, 1), "cast")), "mul", 2);
    auto *negative = asMap(sumInput(first(arg(neg, 1), "cast")), "mul", 2);
    auto *product = asMap(arg(positive, 0), "mul", 2);
    Value codes = arg(positive, 1);
    if (!sameIndex(arg(item, 2), group) || !codes || arg(negative, 1) != codes)
      return b.notifyMatchFailure(store, "gain and correction do not share integer codes");
    auto *groupChoice = asMap(arg(product, 0), "select", 3);
    Value j = withConstant(arg(groupChoice, 0), "lt", Q4KRecord::halfGroups);
    Value lanes = withConstant(j, "floordiv", Q4KRecord::group);
    auto *laneRange = asOp(arg(asOp(lanes, "kir.indices", 1), 0), "kir.domain", 3);
    if (!constant(arg(laneRange, 0), 0) || !constant(arg(laneRange, 1), Q4KRecord::elements) ||
        !constant(arg(laneRange, 2), 1))
      return b.notifyMatchFailure(store, "packed product does not cover one record");
    auto *encode = quantizedMultiply(codes);
    Value x = arg(asOp(arg(encode, 0), "kir.view_load", 2), 0);
    auto *bits = asMap(first(first(arg(pos, 0), "cast"), "bitcast"), "bit_or", 2);
    Value weights = arg(asOp(first(arg(bits, 0), "cast"), "kir.view_load", 4), 0);
    auto port = [&](Value value) -> BlockArgument {
      auto arg = value ? dyn_cast<BlockArgument>(value) : BlockArgument{};
      return arg && arg.getOwner() == &fn.front() ? arg : BlockArgument{};
    };
    auto wPort = port(weights), xPort = port(x), yPort = port(out);
    if (!wPort || !xPort || !yPort || wPort == xPort || wPort == yPort ||
        xPort == yPort)
      return b.notifyMatchFailure(store, "expected independent activation, record and output views");
    auto wt = dyn_cast<MemRefType>(weights.getType()), xt = dyn_cast<MemRefType>(x.getType());
    auto ot = dyn_cast<MemRefType>(out.getType());
    if (!wt || !xt || !ot || wt.getRank() != 3 || xt.getRank() != 2 ||
        ot.getRank() != 1 ||
        !wt.getElementType().isUnsignedInteger(8) || !xt.getElementType().isF32() ||
        !ot.getElementType().isF32() || wt.getDimSize(2) != Q4KRecord::bytes ||
        xt.getDimSize(1) != Q8KRecord::elements || wt.getDimSize(1) != xt.getDimSize(0) ||
        wt.getDimSize(0) != ot.getDimSize(0) ||
        !span(arg(inner, 0), x, 0, facts) ||
        !matchesExtent(arg(buffer, 0), x, 0, facts))
      return b.notifyMatchFailure(store, "record and activation extents do not agree");
    RecordAccess access{weights, row, group, lanes, {}};
    if (!access.factor(arg(product, 0), false) || !access.factor(arg(negative, 0), true))
      return b.notifyMatchFailure(store, "subgroup coefficients disagree with Q4_K");
    if (!access.unpack(arg(product, 1)))
      return b.notifyMatchFailure(store, "packed lanes disagree with Q4_K");
    if (!access.half(arg(pos, 0), Q4KRecord::d) || !access.half(arg(neg, 0), Q4KRecord::dmin))
      return b.notifyMatchFailure(store, "record scales disagree with Q4_K");
    if (!q8kEncoding(arg(scaled, 0), encode, x, group))
      return b.notifyMatchFailure(store, "activation arithmetic disagrees with Q8_K");
    auto abi = fn->getAttrOfType<StringAttr>("kir.abi");
    auto parsed = llvm::json::parse(abi.getValue());
    if (!parsed) {
      llvm::consumeError(parsed.takeError());
      return b.notifyMatchFailure(store, "fold contains an independent effect");
    }
    auto &ports = *parsed->getAsArray();
    for (unsigned i = 0; i < 3; ++i)
      if (ports[i].getAsObject()->getString("direction") !=
          (i == yPort.getArgNumber() ? "Out" : "In"))
        return failure();
    if (fn.walk([&](Operation *op) {
          StringRef n = op->getName().getStringRef();
          bool allowed = op == fn || op == outer || op == inner || op == store ||
                         op == item || op == buffer || op == bufferLoad ||
                         n == "kir.view_load" || n == "kir.gather" ||
                         n == "kir.reduce" || n == "scf.if" ||
                         op->hasTrait<OpTrait::IsTerminator>() || isMemoryEffectFree(op);
          return allowed ? WalkResult::advance() : WalkResult::interrupt();
        }).wasInterrupted())
      return failure();

    SmallVector<Operation *> original;
    for (auto &op : fn.front().without_terminator())
      original.push_back(&op);
    auto loc = store->getLoc();
    b.setInsertionPointToStart(&fn.front());
    auto domain = b.create<MatrixDomain>(loc, out);
    b.createBlock(&domain.getBody());
    auto q8Type = RankedTensorType::get({xt.getDimSize(0), Q8KRecord::bytes},
                                        b.getI8Type());
    auto q8 = b.create<MatrixQ8Encode>(loc, q8Type, x);
    q8->setAttr("kir.storage", TypeAttr::get(Q8KType::get(b.getContext())));
    auto sumType = RankedTensorType::get(ot.getShape(), b.getF32Type());
    auto dot = b.create<MatrixRecordDot>(loc, sumType, weights, q8.getRecords());
    dot->setAttr("kir.storage", TypeAttr::get(Q4KType::get(b.getContext())));
    b.create<MatrixPublish>(loc, out, dot.getSum());
    b.create<OwnerEnd>(loc);
    for (auto *old : llvm::reverse(original))
      b.eraseOp(old);
    b.modifyOpInPlace(fn, [&] {
      fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(yPort.getArgNumber()));
      fn->removeAttr("kir.structured");
    });
    return success();
  }

private:
  const CallFacts *facts;
};
} // namespace

void populateRecordFolds(RewritePatternSet &patterns, const CallFacts *facts) {
  patterns.add<FuseRecordFold>(patterns.getContext(), facts);
}
} // namespace intentdsl::kir
