#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "llvm/Support/JSON.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#define GET_OP_CLASSES
#include "Ops.h.inc"

using namespace mlir;
namespace intentdsl::kir {
namespace {
Type element(Type t) {
  if (auto s = dyn_cast<ShapedType>(t))
    return s.getElementType();
  return t;
}
SmallVector<int64_t> shape(Type t) {
  if (auto s = dyn_cast<ShapedType>(t))
    return llvm::to_vector(s.getShape());
  return {};
}
Type shaped(ArrayRef<int64_t> dims, Type elem) {
  return dims.empty() ? elem : RankedTensorType::get(dims, elem);
}
bool numeric(Type t) { return t.isIntOrIndexOrFloat(); }
bool compatible(int64_t a, int64_t b) {
  return a == b || ShapedType::isDynamic(a) || ShapedType::isDynamic(b);
}
Type broadcastType(TypeRange inputs, Type elem) {
  SmallVector<int64_t> dims;
  for (Type t : inputs) {
    if (!numeric(t) && !isa<RankedTensorType>(t))
      return {};
    auto next = shape(t);
    if (next.size() > dims.size())
      dims.insert(dims.begin(), next.size() - dims.size(), 1);
    auto tail = MutableArrayRef(dims).take_back(next.size());
    for (auto [a, b] : llvm::zip(tail, next)) {
      if (a == 1)
        a = b;
      else if (b != 1 && !compatible(a, b))
        return {};
      else if (ShapedType::isDynamic(a) && b != 1)
        a = b;
    }
  }
  if (dims.empty() &&
      llvm::any_of(inputs, [](Type t) { return isa<RankedTensorType>(t); }))
    return RankedTensorType::get({}, elem);
  return shaped(dims, elem);
}
enum class Kind {
  Float,
  Number,
  Compare,
  Bool,
  Integer,
  Test,
  Select,
  Mask,
  Cast
};
struct Scalar {
  StringLiteral name;
  unsigned arity;
  Kind kind;
};
constexpr Scalar scalarOps[] = {
#define KIR_SCALAR(name, arity, kind) {#name, arity, Kind::kind},
#include "ScalarOps.def"
#undef KIR_SCALAR
};
Type lookupField(Type aggregate, Attribute key) {
  if (auto tuple = dyn_cast<TupleType>(aggregate)) {
    auto i = dyn_cast<IntegerAttr>(key);
    if (i && i.getInt() >= 0 && uint64_t(i.getInt()) < tuple.size())
      return tuple.getType(i.getInt());
  } else if (auto record = dyn_cast<RecordType>(aggregate)) {
    if (auto name = dyn_cast<StringAttr>(key))
      if (auto field = record.getFields().getAs<TypeAttr>(name))
        return field.getValue();
  }
  return {};
}
LogicalResult regionSignature(Operation *op, unsigned i, TypeRange args,
                              TypeRange results, bool pure = true) {
  auto &block = op->getRegion(i).front();
  if (block.getArgumentTypes() != args || block.empty() ||
      !isa<Yield>(block.back()) || block.back().getOperandTypes() != results)
    return op->emitOpError("region argument or yield types disagree at region ")
           << i;
  if (pure && block
                  .walk([](Operation *nested) {
                    return isMemoryEffectFree(nested) &&
                                   !isa<random_bits, philox_uniform>(nested)
                               ? WalkResult::advance()
                               : WalkResult::interrupt();
                  })
                  .wasInterrupted())
    return op->emitOpError("callback must be pure");
  return success();
}
LogicalResult sliceAccess(Operation *op, bool store, bool buffer, bool tensor) {
  auto base = mlir::cast<ShapedType>(op->getOperand(0).getType());
  Value baseValue = op->getOperand(0);
  if (tensor != isa<RankedTensorType>(base) ||
      (!tensor && !isa<MemRefType>(base)) ||
      buffer != bool(baseValue.getDefiningOp<Buffer>()))
    return op->emitOpError("incorrect storage class");
  auto coords = op->getOperands().drop_front(store ? 2 : 1);
  unsigned n = 0, axis = 0;
  SmallVector<int64_t> dims;
  for (char kind : op->getAttrOfType<StringAttr>("layout").getValue()) {
    if (kind == 'n') {
      dims.push_back(1);
      continue;
    }
    if (axis >= base.getRank())
      return op->emitOpError("too many indices");
    if (kind == 'a')
      dims.push_back(base.getDimSize(axis));
    else {
      if (n >= coords.size())
        return op->emitOpError("missing coordinate");
      auto coord = coords[n++].getType();
      if (kind == 'd' && isa<DomainType>(coord))
        dims.push_back(ShapedType::kDynamic);
      else if (kind != 'i' || !coord.isIndex())
        return op->emitOpError("invalid coordinate");
    }
    ++axis;
  }
  Type value = store ? op->getOperand(1).getType() : op->getResult(0).getType();
  auto target = shaped(dims, base.getElementType());
  bool matches = value == target;
  if (store && element(value) == base.getElementType())
    matches = broadcastType({value, target}, base.getElementType()) == target ||
              (shape(value).size() == dims.size() &&
               llvm::all_of(llvm::zip(shape(value), dims), [](auto p) {
                 return compatible(std::get<0>(p), std::get<1>(p));
               }));
  if (axis != base.getRank() || n != coords.size() || !matches)
    return op->emitOpError("slice shape or dtype mismatch");
  return success();
}
} // namespace
LogicalResult RecordType::verify(function_ref<InFlightDiagnostic()> error,
                                 DictionaryAttr fields) {
  for (auto field : fields)
    if (!mlir::isa<TypeAttr>(field.getValue()))
      return error() << "expected typed record fields";
  return success();
}
LogicalResult Map::verify() {
  auto spec =
      llvm::find_if(scalarOps, [&](auto s) { return s.name == getOpcode(); });
  if (spec == std::end(scalarOps) || getInputs().size() != spec->arity)
    return emitOpError("unknown scalar operator or arity");
  auto args = getInputs().getTypes();
  auto result = getValue().getType();
  Type dtype = element(args[0]), out = dtype;
  auto fastmath = (*this)->getAttr("fastmath");
  auto denormal = (*this)->getAttr("denormal-fp-math");
  if (fastmath || denormal) {
    if (!isa<FloatType>(dtype) ||
        (spec->kind != Kind::Float && spec->kind != Kind::Number))
      return emitOpError(
          "floating-point modifiers require floating-point arithmetic");
    if (fastmath && !isa<arith::FastMathFlagsAttr>(fastmath))
      return emitOpError("expected arith fastmath flags");
    if (denormal) {
      auto mode = dyn_cast<StringAttr>(denormal);
      if (!mode || !validDenormalMode(mode.getValue()))
        return emitOpError("invalid denormal-fp-math mode");
    }
  }
  unsigned predicate = spec->kind == Kind::Mask ? 1 : 0;
  if (spec->kind == Kind::Select || spec->kind == Kind::Mask) {
    out = element(args[1 - predicate]);
    if (!element(args[predicate]).isInteger(1) || element(args[2]) != out)
      return emitOpError("invalid predicate or alternate");
  } else if (spec->kind == Kind::Cast) {
    out = element(result);
    if (!numeric(out) || !numeric(dtype))
      return emitOpError("invalid conversion");
    if (getOpcode() == "bitcast" &&
        (out.isIndex() || dtype.isIndex() ||
         out.getIntOrFloatBitWidth() != dtype.getIntOrFloatBitWidth()))
      return emitOpError("bitcast requires equal bit widths");
    if (auto sat = (*this)->getAttr("saturate");
        sat && (getOpcode() != "cast" || !isa<BoolAttr>(sat) ||
                !isa<FloatType>(out) || out.getIntOrFloatBitWidth() > 16))
      return emitOpError("invalid saturating cast");
  } else {
    for (Type t : args)
      if (element(t) != dtype)
        return emitOpError("operand dtypes differ");
    if (!numeric(dtype) ||
        ((spec->kind == Kind::Float || spec->kind == Kind::Test) &&
         !isa<FloatType>(dtype)) ||
        (spec->kind == Kind::Integer && !dtype.isIntOrIndex()) ||
        (spec->kind == Kind::Bool && !dtype.isInteger(1)))
      return emitOpError("invalid element type");
    if (spec->kind == Kind::Test || spec->kind == Kind::Compare)
      out = IntegerType::get(getContext(), 1);
  }
  if (broadcastType(args, out) != result)
    return emitOpError("incorrect broadcast result");
  return success();
}
LogicalResult Extent::verify() {
  auto t = mlir::cast<ShapedType>(getInput().getType());
  return t.hasRank() && getAxis() < uint64_t(t.getRank())
             ? success()
             : emitOpError("axis out of range");
}
LogicalResult Pack::verify() {
  auto agg = getAggregate().getType();
  if (auto record = dyn_cast<RecordType>(agg)) {
    auto names = getNamesAttr();
    llvm::SmallDenseSet<Attribute> seen;
    if (!names || names.size() != getFields().size() ||
        record.getFields().size() != names.size())
      return emitOpError("record field count mismatch");
    for (auto [name, val] : llvm::zip(names, getFields()))
      if (!seen.insert(name).second || lookupField(agg, name) != val.getType())
        return emitOpError("incorrect named field");
  } else if (auto t = dyn_cast<TupleType>(agg);
             !t || getNamesAttr() ||
             TypeRange(t.getTypes()) != getFields().getTypes())
    return emitOpError("tuple field mismatch");
  return success();
}
LogicalResult Project::verify() {
  return lookupField(getAggregate().getType(), getKey()) == getField().getType()
             ? success()
             : emitOpError("invalid aggregate projection");
}
LogicalResult Forall::verify() {
  return regionSignature(*this, 0, {IndexType::get(getContext())}, {}, false);
}
LogicalResult view_load::verify() {
  return sliceAccess(*this, false, false, false);
}
LogicalResult buffer_load::verify() {
  return sliceAccess(*this, false, true, false);
}
LogicalResult slice::verify() { return sliceAccess(*this, false, false, true); }
LogicalResult view_store::verify() {
  return sliceAccess(*this, true, false, false);
}
LogicalResult buffer_store::verify() {
  return sliceAccess(*this, true, true, false);
}
LogicalResult Buffer::verify() {
  return getBuffer().getType().getRank() == getExtents().size()
             ? success()
             : emitOpError("buffer rank mismatch");
}
LogicalResult SliceDomain::verify() {
  auto bounds = getBounds();
  std::string expected;
  for (char key : StringRef("lus"))
    if (bounds.contains(key))
      expected += key;
  return expected == bounds && expected.size() == getLimits().size()
             ? success()
             : emitOpError("invalid slice bounds");
}
LogicalResult AxisIndices::verify() {
  auto t = getTensor().getType();
  return getAxis() < uint64_t(t.getRank()) &&
                 getIndices().getType().getShape() == t.getShape()
             ? success()
             : emitOpError("logical index shape mismatch");
}
} // namespace intentdsl::kir

namespace intentdsl::kir {
namespace {
LogicalResult verifyTensor(Operation *op) {
  TypeRange args(op->getOperands());
  auto out = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!out || args.empty())
    return op->emitOpError("expected operands and ranked tensor result");
  auto name = op->getName().stripDialect();
  if (name == "full" || name == "reshape" || name == "broadcast") {
    if (out.getRank() != args.size() - 1 ||
        element(args[0]) != out.getElementType() ||
        !llvm::all_of(args.drop_front(), [](Type t) { return t.isIndex(); }))
      return op->emitOpError(
          "shape operands must be index extents matching the result rank");
    if (name == "full" && !numeric(args[0]))
      return op->emitOpError("fill must be scalar");
    if (name == "broadcast" &&
        broadcastType({args[0], out}, out.getElementType()) != out)
      return op->emitOpError("incompatible broadcast");
    return success();
  }
  if (name == "transpose") {
    auto order = op->getAttrOfType<DenseI64ArrayAttr>("axes");
    auto dims = shape(args[0]);
    llvm::SmallDenseSet<int64_t> seen;
    if (args.size() != 1 || !order || order.size() != dims.size() ||
        dims.size() != out.getRank() ||
        element(args[0]) != out.getElementType())
      return op->emitOpError("invalid transpose");
    for (auto [i, axis] : llvm::enumerate(order.asArrayRef()))
      if (axis < 0 || size_t(axis) >= dims.size() ||
          !seen.insert(axis).second || dims[axis] != out.getDimSize(i))
        return op->emitOpError("invalid permutation");
    return success();
  }
  if (name == "join") {
    auto axis = op->getAttrOfType<IntegerAttr>("axis");
    if (!axis || axis.getInt() < 0 || axis.getInt() >= out.getRank())
      return op->emitOpError("invalid join axis");
    for (Type t : args) {
      auto in = dyn_cast<RankedTensorType>(t);
      if (!in || in.getRank() != out.getRank() ||
          in.getElementType() != out.getElementType())
        return op->emitOpError("incompatible join operands");
      for (int64_t d = 0; d < out.getRank(); ++d)
        if (d != axis.getInt() &&
            !compatible(in.getDimSize(d), out.getDimSize(d)))
          return op->emitOpError("join extents differ");
    }
    return success();
  }
  return op->emitOpError("unknown tensor operation");
}
LogicalResult contraction(Operation *op) {
  if (op->getNumOperands() != 2 && op->getNumOperands() != 3)
    return op->emitOpError("incorrect contraction arity");
  auto l = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
  auto r = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
  if (!l || !r)
    return op->emitOpError("requires tensor values");
  if (!numeric(l.getElementType()) || !numeric(r.getElementType()) ||
      isa<FloatType>(l.getElementType()) != isa<FloatType>(r.getElementType()))
    return op->emitOpError(
        "contraction inputs must both be floating-point or both be integer");
  llvm::SmallDenseSet<int64_t> usedL, usedR;
  SmallVector<int64_t> dims;
  for (StringRef role : {StringRef("batch"), StringRef("axes")}) {
    auto left = op->getAttrOfType<DenseI64ArrayAttr>((role + "_lhs").str());
    auto right = op->getAttrOfType<DenseI64ArrayAttr>((role + "_rhs").str());
    if (!left || !right || left.size() != right.size())
      return op->emitOpError("axis pairs required");
    for (auto [a, b] : llvm::zip(left.asArrayRef(), right.asArrayRef())) {
      if (a < 0 || b < 0 || a >= l.getRank() || b >= r.getRank() ||
          !usedL.insert(a).second || !usedR.insert(b).second ||
          !compatible(l.getDimSize(a), r.getDimSize(b)))
        return op->emitOpError("invalid axis pair");
      if (role == "batch")
        dims.push_back(l.getDimSize(a));
    }
  }
  for (int64_t i = 0; i < l.getRank(); ++i)
    if (!usedL.contains(i))
      dims.push_back(l.getDimSize(i));
  for (int64_t i = 0; i < r.getRank(); ++i)
    if (!usedR.contains(i))
      dims.push_back(r.getDimSize(i));
  auto acc = op->getAttrOfType<TypeAttr>("acc");
  if (!acc || !numeric(acc.getValue()) ||
      shaped(dims, acc.getValue()) != op->getResult(0).getType())
    return op->emitOpError("incorrect free axes or accumulator");
  if (op->getNumOperands() == 3 &&
      op->getOperand(2).getType() != op->getResult(0).getType())
    return op->emitOpError("incorrect contraction initializer");
  return success();
}
Type indexedType(Type base, Type key) {
  SmallVector<Type> coordinates;
  if (auto tuple = dyn_cast<TupleType>(key))
    llvm::append_range(coordinates, tuple.getTypes());
  else
    coordinates.push_back(key);
  auto view = dyn_cast<MemRefType>(base);
  if (!view || coordinates.size() != view.getRank() ||
      !llvm::all_of(coordinates,
                    [](Type t) { return element(t).isIntOrIndex(); }))
    return {};
  return broadcastType(coordinates, view.getElementType());
}
LogicalResult indexed(Operation *op, bool write) {
  Type base = op->getOperand(0).getType(), key = op->getOperand(1).getType(),
       dtype = element(base);
  auto expected = indexedType(base, key);
  if (!expected || op->getNumOperands() != 4)
    return op->emitOpError("invalid indexed access");
  Type mask = op->getOperand(2).getType(), val = op->getOperand(3).getType();
  if (!element(mask).isInteger(1) || element(val) != dtype ||
      broadcastType({expected, mask, val}, dtype) != expected ||
      (!write && op->getResult(0).getType() != expected))
    return op->emitOpError("invalid mask, fill or indexed value type");
  return success();
}
LogicalResult atomicOp(Operation *op, unsigned count, bool result,
                       bool cas = false) {
  if (op->getNumOperands() != count || op->getNumResults() != unsigned(result))
    return op->emitOpError("atomic arity");
  auto key = op->getOperand(1).getType();
  auto val = indexedType(op->getOperand(0).getType(), key);
  if (!val)
    return op->emitOpError("requires integer coordinates for every axis");
  for (Type t : op->getOperands().drop_front(2).getTypes())
    if (element(t) != element(val) ||
        broadcastType({t, val}, element(val)) != val)
      return op->emitOpError("incorrect atomic value type");
  auto ordering = op->getAttrOfType<StringAttr>("ordering").getValue();
  if (!llvm::is_contained(ArrayRef<StringRef>{"relaxed", "acquire", "release",
                                              "acq_rel", "seq_cst"},
                          ordering) ||
      (count == 2 && (ordering == "release" || ordering == "acq_rel")) ||
      (!result && (ordering == "acquire" || ordering == "acq_rel")))
    return op->emitOpError("invalid memory ordering");
  if (cas) {
    Builder b(op->getContext());
    val = RecordType::get(
        op->getContext(),
        b.getDictionaryAttr(
            {b.getNamedAttr("old_value", TypeAttr::get(val)),
             b.getNamedAttr("success", TypeAttr::get(shaped(shape(val),
                                                            b.getI1Type())))}));
  }
  if (result && op->getResult(0).getType() != val)
    return op->emitOpError("incorrect atomic result type");
  return success();
}
LogicalResult rng(Operation *op, bool floating) {
  if (op->getNumOperands() != 2 ||
      !op->getOperand(0).getType().isUnsignedInteger(64) ||
      !element(op->getOperand(1).getType()).isUnsignedInteger(64))
    return op->emitOpError("requires u64 seed and counter");
  Type t =
      floating
          ? Type(Float32Type::get(op->getContext()))
          : Type(IntegerType::get(op->getContext(), 32, IntegerType::Unsigned));
  return shaped(shape(op->getOperand(1).getType()), t) ==
                 op->getResult(0).getType()
             ? success()
             : op->emitOpError("invalid Philox result");
}
Type reduceComponents(Type source, int64_t axis, bool scan, bool scalar) {
  if (auto record = dyn_cast<RecordType>(source)) {
    SmallVector<NamedAttribute> fields;
    for (auto field : record.getFields()) {
      auto t =
          reduceComponents(mlir::cast<TypeAttr>(field.getValue()).getValue(),
                           axis, scan, scalar);
      if (!t)
        return {};
      fields.emplace_back(field.getName(), TypeAttr::get(t));
    }
    return RecordType::get(source.getContext(),
                           DictionaryAttr::get(source.getContext(), fields));
  }
  if (auto tuple = dyn_cast<TupleType>(source)) {
    SmallVector<Type> fields;
    for (Type field : tuple.getTypes()) {
      auto t = reduceComponents(field, axis, scan, scalar);
      if (!t)
        return {};
      fields.push_back(t);
    }
    return TupleType::get(source.getContext(), fields);
  }
  auto dims = shape(source);
  if (axis < 0 || size_t(axis) >= dims.size())
    return {};
  if (scalar)
    return element(source);
  if (!scan)
    dims.erase(dims.begin() + axis);
  return shaped(dims, element(source));
}
LogicalResult combine(Operation *op, bool scan, bool keyed, bool scatter) {
  TypeRange args(op->getOperands());
  if (args.size() != (keyed ? 5u : 2u) ||
      op->getNumResults() != unsigned(!scatter))
    return op->emitOpError("invalid combine arity");
  Type state = args.back(), source = args[keyed && !scatter ? 1 : 0];
  auto axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
  if (scatter) {
    auto expected = indexedType(source, args[1]);
    if (!expected || !element(args[2]).isInteger(1) ||
        element(args[3]) != state || element(source) != state ||
        broadcastType({expected, args[2], args[3]}, state) != expected)
      return op->emitOpError("invalid scatter reduction");
  } else if (keyed) {
    if (!numeric(state) || !isa<RankedTensorType>(args[0]) ||
        !element(args[0]).isIntOrIndex() || !args[2].isIndex() ||
        !element(args[3]).isInteger(1) ||
        broadcastType({args[0], args[1], args[3]}, state) !=
            shaped(shape(args[0]), state) ||
        element(source) != state ||
        op->getResult(0).getType() != shaped({ShapedType::kDynamic}, state))
      return op->emitOpError("invalid key reduction");
  } else {
    if (reduceComponents(source, axis, scan, true) != state &&
        reduceComponents(source, axis, false, false) != state)
      return op->emitOpError("reduction identity must match member schema");
    if (scan && (!op->getAttrOfType<BoolAttr>("inclusive") ||
                 !op->getAttrOfType<BoolAttr>("reverse")))
      return op->emitOpError("scan mode required");
    if (op->getResult(0).getType() !=
        reduceComponents(source, axis, scan, false))
      return op->emitOpError("incorrect reduction result");
  }
  return regionSignature(op, 0, {state, state}, {state});
}
LogicalResult segmented(Operation *op, bool scan) {
  TypeRange args(op->getOperands());
  int64_t count = op->getAttrOfType<IntegerAttr>("sources").getInt();
  int64_t axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
  unsigned tail = scan ? 2 : 1;
  if (count <= 0 || count + tail > args.size() || axis < 0)
    return op->emitOpError("invalid source group");
  SmallVector<Type> segments;
  int64_t extent = ShapedType::kDynamic;
  for (Type t : args.take_front(count)) {
    auto dims = shape(t);
    if (size_t(axis) >= dims.size() || !compatible(extent, dims[axis]))
      return op->emitOpError("incompatible source axis");
    if (!ShapedType::isDynamic(dims[axis]))
      extent = dims[axis];
    dims[axis] = ShapedType::kDynamic;
    segments.push_back(shaped(dims, element(t)));
  }
  auto captures = args.drop_front(count).drop_back(tail);
  SmallVector<Type> summarize(segments);
  llvm::append_range(summarize, captures);
  Type summary = args[args.size() - tail];
  if (failed(regionSignature(op, 0, summarize, {summary})) ||
      failed(regionSignature(op, 1, {summary, summary}, {summary})))
    return failure();
  auto out = op->getResult(0).getType();
  if (!scan)
    return out == summary ? success()
                          : op->emitOpError("summary type mismatch");
  Type state = args.back();
  segments.push_back(state);
  llvm::append_range(segments, captures);
  auto pair = dyn_cast<TupleType>(out);
  if (!pair || pair.size() != 2 || pair.getType(1) != state)
    return op->emitOpError("expected emitted tensor and final state");
  auto dims = shape(pair.getType(0));
  if (size_t(axis) >= dims.size() || !compatible(dims[axis], extent))
    return op->emitOpError("emitted source axis required");
  dims[axis] = ShapedType::kDynamic;
  if (failed(regionSignature(op, 2, {summary, state}, {state})))
    return failure();
  return regionSignature(op, 3, segments,
                         {shaped(dims, element(pair.getType(0)))});
}
} // namespace
LogicalResult reshape::verify() { return verifyTensor(*this); }
LogicalResult broadcast::verify() { return verifyTensor(*this); }
LogicalResult full::verify() { return verifyTensor(*this); }
LogicalResult transpose::verify() { return verifyTensor(*this); }
LogicalResult join::verify() { return verifyTensor(*this); }
LogicalResult tensor_contract::verify() { return contraction(*this); }
namespace {
Type typeAttr(Operation *op, StringRef key) {
  auto attr = op->getAttrOfType<TypeAttr>(key);
  return attr ? attr.getValue() : Type();
}
bool tensorDims(Type t, ArrayRef<int64_t> dims) {
  auto tensor = dyn_cast<RankedTensorType>(t);
  if (!tensor || tensor.getRank() != dims.size())
    return false;
  for (auto [actual, expected] : llvm::zip(tensor.getShape(), dims))
    if (!compatible(actual, expected))
      return false;
  return true;
}
} // namespace
LogicalResult tensor_scaled_contract::verify() {
  auto args = getOperandTypes();
  auto group = (*this)->getAttrOfType<IntegerAttr>("group_size");
  if (args.size() != 4 || !group || group.getInt() <= 0 ||
      !isa_and_nonnull<E8M0Type>(typeAttr(*this, "scale_format")) ||
      typeAttr(*this, "acc") != Float32Type::get(getContext()))
    return emitOpError(
        "expected E8M0 scales, positive group size and f32 accumulation");
  for (unsigned i : {0u, 2u}) {
    auto format = typeAttr(*this, i == 0 ? "lhs_format" : "rhs_format");
    bool packed = isa_and_nonnull<E2M1Type>(format);
    bool e4m3 = isa_and_nonnull<E4M3Type>(format);
    bool e5m2 = isa_and_nonnull<E5M2Type>(format);
    auto carrier = element(args[i]);
    if ((!packed && !e4m3 && !e5m2) || shape(args[i]).size() != 3 ||
        (packed &&
         (!element(args[i]).isUnsignedInteger(8) || group.getInt() % 2)) ||
        (e4m3 && !carrier.isUnsignedInteger(8) &&
         !isa<Float8E4M3FNType>(carrier)) ||
        (e5m2 && !carrier.isUnsignedInteger(8) &&
         !isa<Float8E5M2Type>(carrier)) ||
        !compatible(shape(args[i])[i == 0 ? 2 : 1],
                    group.getInt() / (packed ? 2 : 1)))
      return emitOpError("incorrect carrier or packed group extent");
  }
  auto a = shape(args[0]), b = shape(args[2]);
  if (!compatible(a[1], b[0]) || !tensorDims(args[1], {a[0], a[1]}) ||
      !tensorDims(args[3], {b[2], b[0]}) ||
      !element(args[1]).isUnsignedInteger(8) ||
      !element(args[3]).isUnsignedInteger(8) ||
      getValue().getType() != shaped({a[0], b[2]}, typeAttr(*this, "acc")))
    return emitOpError("incompatible scale or free axes");
  return success();
}
LogicalResult sparse_contract::verify() {
  auto args = getOperandTypes();
  if (args.size() != 3 ||
      !isa_and_nonnull<TwoOfFourType>(typeAttr(*this, "format")))
    return emitOpError(
        "expected compressed values, two positions and dense rhs");
  auto a = shape(args[0]), b = shape(args[2]);
  auto meta = dyn_cast<RecordType>(args[1]);
  auto acc = typeAttr(*this, "acc");
  if (a.size() != 2 || b.size() != 2 || !meta || !acc || !numeric(acc) ||
      (!ShapedType::isDynamic(b[0]) &&
       (b[0] % 4 || !compatible(a[1], b[0] / 2))) ||
      (!ShapedType::isDynamic(a[1]) && a[1] % 2) ||
      meta.getFields().size() != 2 ||
      getValue().getType() != shaped({a[0], b[1]}, acc))
    return emitOpError("invalid compressed axes or metadata");
  for (auto key : {"first", "second"}) {
    auto t = meta.getFields().getAs<TypeAttr>(key);
    if (!t || !element(t.getValue()).isIndex() ||
        !tensorDims(t.getValue(),
                    {a[0], ShapedType::isDynamic(a[1]) ? a[1] : a[1] / 2}))
      return emitOpError("expected two logical positions per group");
  }
  return success();
}
LogicalResult Gather::verify() { return indexed(*this, false); }
LogicalResult ScatterUnique::verify() { return indexed(*this, true); }
LogicalResult load::verify() { return atomicOp(*this, 2, true); }
LogicalResult store::verify() { return atomicOp(*this, 3, false); }
LogicalResult rmw::verify() {
  auto mode = (*this)->getAttrOfType<StringAttr>("mode");
  if (!mode ||
      !llvm::is_contained(ArrayRef<StringRef>{"add", "min", "max", "and", "or",
                                              "xor", "exchange"},
                          mode.getValue()))
    return emitOpError("unsupported atomic update");
  return atomicOp(*this, 3, true);
}
LogicalResult compare_exchange::verify() {
  return atomicOp(*this, 4, true, true);
}
LogicalResult random_bits::verify() { return rng(*this, false); }
LogicalResult philox_uniform::verify() { return rng(*this, true); }
LogicalResult reduce::verify() { return combine(*this, false, false, false); }
LogicalResult scan::verify() { return combine(*this, true, false, false); }
LogicalResult reduce_by_key::verify() {
  return combine(*this, false, true, false);
}
LogicalResult scatter_reduce::verify() {
  return combine(*this, false, true, true);
}
LogicalResult RegionFold::verify() { return segmented(*this, false); }
LogicalResult RegionScan::verify() { return segmented(*this, true); }
} // namespace intentdsl::kir

namespace intentdsl {
LogicalResult verifyStructuredKernel(func::FuncOp fn) {
  if (fn.empty() || !llvm::hasSingleElement(fn.getBody()) || fn.getNumResults())
    return fn.emitError("expected a defined output-buffer kernel");
  auto attr = fn->getAttrOfType<StringAttr>("kir.abi");
  if (!attr)
    return fn.emitError("missing kernel signature");
  auto parsed = llvm::json::parse(attr);
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    return fn.emitError("invalid ABI JSON");
  }
  auto *abi = parsed->getAsArray();
  if (!abi || abi->size() != fn.getNumArguments())
    return fn.emitError("ABI arity mismatch");
  SmallVector<StringRef> directions;
  for (auto [arg, entry] : llvm::zip(fn.getArguments(), *abi)) {
    auto *desc = entry.getAsObject();
    if (!desc || !desc->getString("dtype") || !desc->getString("direction") ||
        !desc->getArray("dims") || !desc->getString("name"))
      return fn.emitError("incomplete ABI");
    auto dir = *desc->getString("direction");
    directions.push_back(dir);
    Type t = arg.getType();
    if (auto view = dyn_cast<MemRefType>(t)) {
      if (desc->getArray("dims")->size() != view.getRank() ||
          (dir != "In" && dir != "InOut" && dir != "Out"))
        return fn.emitError("invalid view signature");
      t = view.getElementType();
    } else if (dir != "Scalar" || !desc->getArray("dims")->empty())
      return fn.emitError("invalid scalar signature");
    std::string spelling;
    llvm::raw_string_ostream stream(spelling);
    t.print(stream);
    auto dtype = *desc->getString("dtype");
    std::string expected = dtype.str();
    if (dtype.starts_with("u"))
      expected = "ui" + dtype.drop_front().str();
    if (dtype == "bool")
      expected = "i1";
    if (dtype == "f8e4m3fn")
      expected = "f8E4M3FN";
    if (dtype == "f8e5m2")
      expected = "f8E5M2";
    if (spelling != expected)
      return fn.emitError("ABI dtype mismatch");
  }
  return failure(
      fn.walk([&](Operation *op) {
          auto name = op->getName().getStringRef();
          if (op == fn || name == "func.return" ||
              op->getName().getDialectNamespace() == "scf")
            return WalkResult::advance();
          if (auto literal = dyn_cast<kir::Constant>(op)) {
            auto attr = dyn_cast<TypedAttr>(literal.getValue());
            if (attr && attr.getType() == literal.getResult().getType())
              return WalkResult::advance();
          } else if (op->hasTrait<OpTrait::IsCanonicalKIR>()) {
            if (op->getNumOperands() &&
                isa<MemRefType>(op->getOperand(0).getType())) {
              auto arg = dyn_cast<BlockArgument>(op->getOperand(0));
              if (arg && arg.getOwner() == &fn.front()) {
                auto dir = directions[arg.getArgNumber()];
                bool read =
                    isa<kir::view_load, kir::Gather, kir::load, kir::rmw,
                        kir::compare_exchange, kir::scatter_reduce>(op);
                bool write =
                    isa<kir::view_store, kir::ScatterUnique, kir::store,
                        kir::rmw, kir::compare_exchange, kir::scatter_reduce>(
                        op);
                if ((read && dir == "Out") || (write && dir == "In")) {
                  op->emitError("access violates argument direction");
                  return WalkResult::interrupt();
                }
              }
            }
            return WalkResult::advance();
          }
          op->emitError("invalid operation in structured KIR");
          return WalkResult::interrupt();
        }).wasInterrupted());
}
} // namespace intentdsl
