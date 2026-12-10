#include "Combine.h"
#include "BoundExtent.h"
#include "OwnerAssembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/RowSemantics.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/StringSwitch.h"
namespace intentdsl::kir {
using namespace mlir;
namespace {
bool is(Operation *op, StringRef n) {
  return op && op->getName().getStringRef() == n;
}
bool map(Value v, StringRef code) {
  auto *op = v.getDefiningOp();
  return is(op, "kir.map") && op->getAttrOfType<StringAttr>("opcode") == code &&
         !op->hasAttr("fastmath") && !op->hasAttr("denormal-fp-math") &&
         !op->hasAttr("saturate");
}
Value uncast(Value v) {
  while (map(v, "cast") &&
         v.getType() == v.getDefiningOp()->getOperand(0).getType())
    v = v.getDefiningOp()->getOperand(0);
  return v;
}
IntegerAttr integer(Value v) {
  auto *op = uncast(v).getDefiningOp();
  return is(op, "kir.constant") ? op->getAttrOfType<IntegerAttr>("value")
                                : IntegerAttr{};
}
bool literal(Value v, int64_t n) {
  auto a = integer(v);
  return a && a.getInt() == n;
}
bool axisIs(Operation *op, unsigned axis) {
  auto a = op->getAttrOfType<IntegerAttr>("axis");
  return a && a.getInt() == axis;
}
StringRef combine(Region &region) {
  auto &b = region.front();
  auto *op = binaryCombine(b);
  if (!op || op->hasAttr("fastmath") || op->hasAttr("denormal-fp-math"))
    return {};
  return op->getAttrOfType<StringAttr>("opcode").getValue();
}
bool identity(Value v, StringRef code) {
  auto *p = uncast(v).getDefiningOp();
  if (is(p, "kir.full"))
    p = p->getOperand(0).getDefiningOp();
  auto attr = is(p, "kir.constant") ? p->getAttrOfType<FloatAttr>("value")
                                    : FloatAttr{};
  if (!attr)
    return code == "add" && v.getType().isInteger(32) && literal(v, 0);
  auto f = attr.getValue();
  return (code == "add" && f.isZero() && !f.isNegative()) ||
         (code == "maximum_num" && f.isInfinity() && f.isNegative());
}
StringRef reduction(Operation *op, unsigned axis = 1) {
  if (!is(op, "kir.reduce") || !axisIs(op, axis))
    return {};
  auto code = combine(op->getRegion(0));
  return identity(op->getOperand(1), code) ? code : StringRef{};
}
// A segmented fold is interchangeable with a row reduction only when the
// summary and the merge implement the same monoid over the unmodified input.
StringRef rowReduction(Operation *op, unsigned axis) {
  if (auto code = reduction(op, axis); !code.empty())
    return code;
  if (!is(op, "kir.region_fold") || op->getNumOperands() != 2 || axis != 1 ||
      !axisIs(op, axis))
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
bool unitRange(Operation *op) {
  return is(op, "kir.domain") && literal(op->getOperand(0), 0) &&
         literal(op->getOperand(2), 1);
}

bool isIV(Value v, Value iv) {
  if (v == iv)
    return true;
  // Python normalizes negative subscripts. The induction variable of our
  // proven [0, extent) domain is nonnegative, so only the false arm is live.
  if (!map(v, "select"))
    return false;
  auto args = v.getDefiningOp()->getOperands();
  return args[2] == iv && map(args[0], "lt") &&
         args[0].getDefiningOp()->getOperand(0) == iv &&
         literal(args[0].getDefiningOp()->getOperand(1), 0);
}

struct RowProjection {
  func::FuncOp fn;
  StringRef dialect;
  llvm::json::Array &abi;
  BlockArgument domain;
  unsigned ownerAxis;
  Value iv, row;
  OpBuilder b;
  DenseMap<std::pair<Value, unsigned>, Value> cache;
  DenseSet<Value> owners, broadcasts, written;
  bool collective = false;
  bool binary64Rows = false;

  llvm::json::Object &desc(Value a) {
    return *abi[cast<BlockArgument>(a).getArgNumber()].getAsObject();
  }
  llvm::json::Array &dims(Value a) { return *desc(a).getArray("dims"); }
  bool arg(Value a) { return llvm::is_contained(fn.getArguments(), a); }
  Type vector(Type t) {
    return RankedTensorType::get({ShapedType::kDynamic},
                                 getElementTypeOrSelf(t));
  }
  Operation *emit(Operation *src, StringRef name, ValueRange args,
                  TypeRange types, ArrayRef<NamedAttribute> attrs = {}) {
    Location loc = src->getLoc();
    if (dialect == "block") {
      auto create = [&]<typename Op>() {
        return b.create<Op>(loc, types, args, attrs).getOperation();
      };
      if (name == "read")
        return create.template operator()<MemberRead>();
      if (name == "write")
        return create.template operator()<MemberWrite>();
      if (name == "read_owner")
        return create.template operator()<OwnerRead>();
      if (name == "write_owner")
        return create.template operator()<OwnerWrite>();
      if (name == "sum")
        return create.template operator()<MemberSum>();
      if (name == "max_num")
        return create.template operator()<MemberMaxNum>();
      if (name == "scan_sum")
        return create.template operator()<MemberScan>();
      if (name == "column_sum")
        return create.template operator()<MemberColumnSum>();
      if (name == "prefix_scatter")
        return create.template operator()<MemberCompact>();
      if (name == "write_offsets")
        return create.template operator()<MemberOffsets>();
      if (name == "ordinal")
        return create.template operator()<MemberOrdinal>();
      if (name == "member_index")
        return create.template operator()<MemberIndex>();
      if (name == "uniform")
        return create.template operator()<MemberUniform>();
      if (name == "welford")
        return create.template operator()<MemberMoments>();
      if (name == "field")
        return create.template operator()<MomentField>();
      if (name == "end")
        return b.create<OwnerEnd>(loc);
      StringRef opcode = llvm::StringSwitch<StringRef>(name)
                             .Case("div", "fdiv")
                             .Case("and", "bit_and")
                             .Case("xor", "bit_xor")
                             .Default(name);
      auto map = b.create<Map>(loc, types.front(), args, opcode);
      map->setAttr("kir.member_projection", b.getUnitAttr());
      return map;
    }
    OperationState st(loc, ("cpu." + name).str());
    st.addOperands(args);
    st.addTypes(types);
    st.addAttributes(attrs);
    return b.create(st);
  }
  Value constant(Operation *src, Type type, TypedAttr value) {
    if (dialect == "block")
      return b.create<arith::ConstantOp>(src->getLoc(), type, value);
    return emit(src, "constant", {}, TypeRange{type},
                {b.getNamedAttr("value", value)})->getResult(0);
  }
  void reassociate(Operation *r) {
    r->setAttr("fastmath", arith::FastMathFlagsAttr::get(
                               fn.getContext(), arith::FastMathFlags::reassoc));
  }
  bool extent(Value n, unsigned axis) {
    auto *op = n.getDefiningOp();
    if (is(op, "kir.dim") && arg(op->getOperand(0))) {
      auto d = op->getAttrOfType<IntegerAttr>("axis").getInt();
      return dims(op->getOperand(0))[d] == dims(domain)[axis];
    }
    auto size = dims(domain)[axis].getAsInteger();
    return size && literal(n, *size);
  }
  bool members(Value v) {
    auto *indices = v.getDefiningOp();
    if (!is(indices, "kir.indices"))
      return false;
    auto *range = indices->getOperand(0).getDefiningOp();
    return unitRange(range) && extent(range->getOperand(1), 1 - ownerAxis);
  }
  Value project(Value v, bool scalar = false) {
    auto key = std::make_pair(v, unsigned(scalar));
    if (Value found = cache.lookup(key))
      return found;
    if (auto x = expression(v, scalar))
      return cache[key] = x;
    return {};
  }
  Value expression(Value v, bool scalar) {
    auto *op = v.getDefiningOp();
    auto elem = getElementTypeOrSelf(v);
    if (!op)
      return arg(v) && !isa<MemRefType>(v.getType()) ? v : Value();
    if (is(op, "kir.constant") && !elem.isIndex())
      return constant(op, v.getType(), cast<TypedAttr>(op->getAttr("value")));
    if (is(op, "kir.view_load")) {
      Value a = op->getOperand(0);
      if (!arg(a) || desc(a).getString("direction") == "Out" ||
          written.contains(a))
        return {};
      auto layout = op->getAttrOfType<StringAttr>("layout");
      if (dims(a) == dims(domain) &&
          ((!iv && layout == "aa") ||
           (iv && layout == (ownerAxis ? "ai" : "ia") &&
            isIV(op->getOperand(1), iv))))
        return emit(op, "read", {a, row}, vector(a.getType()))->getResult(0);
      if (dims(a).size() != 1)
        return {};
      if (dims(domain).size() == 1 && layout == "a" && dims(a) == dims(domain))
        return emit(op, "read", {a, row}, vector(a.getType()))->getResult(0);
      if (dims(domain).size() != 2)
        return {};
      bool ownerView = !iv && ((layout == "an" && ownerAxis == 0) ||
                               (layout == "a" && (scalar || ownerAxis == 1)));
      if (dims(a)[0] == dims(domain)[ownerAxis] &&
          ((layout == "i" && iv && isIV(op->getOperand(1), iv)) || ownerView)) {
        if (broadcasts.contains(a))
          return {};
        owners.insert(a);
        return emit(op, "read_owner", {a, row}, elem)->getResult(0);
      }
      bool memberView = (layout == "a" && (iv || ownerAxis == 0)) ||
                        (!iv && ownerAxis == 1 && layout == "an");
      if (memberView && !scalar && dims(a)[0] == dims(domain)[1 - ownerAxis]) {
        if (owners.contains(a))
          return {};
        broadcasts.insert(a);
        return emit(op, "read", a, vector(elem))->getResult(0);
      }
      return {};
    }
    if (is(op, "kir.philox_uniform") && iv && ownerAxis == 0 &&
        arg(op->getOperand(0))) {
      Value counter = op->getOperand(1);
      if (!map(counter, "cast") ||
          !getElementTypeOrSelf(counter).isUnsignedInteger(64))
        return {};
      Value linear = counter.getDefiningOp()->getOperand(0);
      if (!map(linear, "add"))
        return {};
      Value offset = linear.getDefiningOp()->getOperand(0);
      if (!members(linear.getDefiningOp()->getOperand(1)) ||
          !map(offset, "mul") || offset.getDefiningOp()->getOperand(0) != iv ||
          !extent(offset.getDefiningOp()->getOperand(1), 1))
        return {};
      auto ord = emit(op, "ordinal", {domain, row}, vector(counter.getType()))
                     ->getResult(0);
      return emit(op, "uniform", {op->getOperand(0), ord}, vector(elem))
          ->getResult(0);
    }
    auto tensor = dyn_cast<RankedTensorType>(v.getType());
    if (is(op, "kir.scan") && tensor &&
        ((iv || dims(domain).size() == 1)
             ? tensor.getRank() == 1 && axisIs(op, 0)
             : tensor.getRank() == 2 && axisIs(op, 1 - ownerAxis)) &&
        op->getAttrOfType<BoolAttr>("inclusive").getValue() &&
        !op->getAttrOfType<BoolAttr>("reverse").getValue() &&
        combine(op->getRegion(0)) == "add" &&
        identity(op->getOperand(1), "add") &&
        (elem.isF32() || elem.isInteger(32))) {
      if (auto x = project(op->getOperand(0));
          x && x.getType() == vector(elem)) {
        collective = true;
        return emit(op, "scan_sum", x, x.getType())->getResult(0);
      }
      return {};
    }
    if (!iv && dims(domain).size() == 1 && reduction(op, 0) == "add" &&
        elem.isInteger(32)) {
      auto *load = op->getOperand(0).getDefiningOp();
      if (!is(load, "kir.view_load") ||
          load->getAttrOfType<StringAttr>("layout") != "aa")
        return {};
      auto a = load->getOperand(0);
      if (!arg(a) || desc(a).getString("direction") != "In" ||
          dims(a).size() != 2 || dims(a)[1] != dims(domain)[0])
        return {};
      collective = true;
      return emit(op, "column_sum", {a, row}, vector(elem))->getResult(0);
    }
    if (auto code = rowReduction(op, iv ? 0 : 1 - ownerAxis);
        !code.empty() && (iv || scalar)) {
      auto x = project(op->getOperand(0));
      bool narrowPeak = code == "maximum_num" && (elem.isF16() || elem.isBF16());
      if (!x || x.getType() != vector(elem) ||
          !(narrowPeak || elem.isF32() || (binary64Rows && elem.isF64())))
        return {};
      Type acc = narrowPeak ? Type(b.getF32Type()) : elem;
      if (narrowPeak)
        x = emit(op, "cast", x, vector(acc))->getResult(0);
      auto *fold =
          emit(op, code == "add" ? "sum" : "max_num", x, acc);
      reassociate(fold);
      collective = true;
      return narrowPeak ? emit(op, "cast", fold->getResults(), elem)->getResult(0)
                        : fold->getResult(0);
    }
    if (!iv && is(op, "kir.slice") &&
        op->getAttrOfType<StringAttr>("layout") == "an")
      return project(op->getOperand(0), ownerAxis == 0);
    if (is(op, "kir.project"))
      return projectField(op);
    if (!is(op, "kir.map") || op->hasAttr("saturate"))
      return {};
    if (uncast(v) != v)
      return project(uncast(v), scalar);
    auto code = op->getAttrOfType<StringAttr>("opcode").getValue();
    // ceildiv(x, 2^k) * 2^k is round-up modulo the i32 word width,
    // including for negative inputs. Prove the divisor and factor agree.
    if (code == "mul" && elem.isSignlessInteger(32)) {
      Value q = op->getOperand(0);
      auto factor = integer(op->getOperand(1));
      if (map(q, "ceildiv") && factor && factor.getInt() > 0 &&
          llvm::isPowerOf2_64(factor.getInt()) &&
          integer(q.getDefiningOp()->getOperand(1)) == factor) {
        auto x = project(q.getDefiningOp()->getOperand(0));
        if (!x)
          return {};
        auto imm = [&](int64_t n) {
          return constant(op, elem, b.getI32IntegerAttr(n));
        };
        auto plus = emit(op, "add", {x, imm(factor.getInt() - 1)}, x.getType())
                        ->getResult(0);
        return emit(op, "and", {plus, imm(-factor.getInt())}, x.getType())
            ->getResult(0);
      }
    }
    auto kind = llvm::StringSwitch<StringRef>(code)
                    .Cases("add", "sub", "mul", "exp", "rsqrt", "sqrt", code)
                    .Cases("select", "maximum", "gt", "ne", "cast", code)
                    .Case("fdiv", "div")
                    .Case("bit_and", "and")
                    .Case("bit_xor", "xor")
                    .Cases("shl", "shr", code)
                    .Default("");
    if (kind.empty() || !(elem.isF32() || (binary64Rows && elem.isF64()) || elem.isF16() || elem.isBF16() ||
                          elem.isSignlessInteger(32) || elem.isInteger(1)))
      return {};
    SmallVector<Value> args;
    for (Value a : op->getOperands()) {
      Value x = project(a, scalar);
      if (!x)
        return {};
      args.push_back(x);
    }
    Type t =
        llvm::any_of(args,
                     [](Value a) { return isa<RankedTensorType>(a.getType()); })
            ? vector(elem)
            : elem;
    if (kind == "ne" && !isa<RankedTensorType>(t))
      return {};
    auto *out = emit(op, kind, args, t);
    for (auto attr : {"fastmath", "denormal-fp-math"})
      if (op->hasAttr(attr))
        out->setAttr(attr, op->getAttr(attr));
    return out->getResult(0);
  }
  Value projectField(Operation *op);
  bool compact(ArrayRef<Operation *> effects);
  bool offsets(ArrayRef<Operation *> effects);
  bool publish(Operation *s) {
    auto a = s->getOperand(0);
    if (!arg(a) || desc(a).getString("direction") == "In" ||
        written.contains(a))
      return false;
    auto l = s->getAttrOfType<StringAttr>("layout");
    bool owned = dims(a).size() == 1 && dims(domain).size() == 2;
    if (owned ? dims(a)[0] != dims(domain)[ownerAxis] : dims(a) != dims(domain))
      return false;
    if (iv) {
      if (l != (owned       ? "i"
                : ownerAxis ? "ai"
                            : "ia") ||
          !isIV(s->getOperand(2), iv))
        return false;
    } else if (l != (dims(a).size() == 2 ? "aa" : "a"))
      return false;
    auto val = project(s->getOperand(1), owned);
    auto ty = getElementTypeOrSelf(a);
    if (!val || val.getType() != (owned ? ty : vector(ty)))
      return false;
    written.insert(a);
    if (owned)
      owners.insert(a);
    emit(s, owned ? "write_owner" : "write", {a, row, val}, {});
    return true;
  }

  // The physical ABI uses a stride-zero view for member broadcasts. The
  // affine maps preserve the original public arguments and the owning axis.
  bool bindViews() {
    if (owners.empty() && ownerAxis == 0)
      return true;
    auto shape = dims(domain);
    for (auto a : fn.getArguments())
      if (isa<MemRefType>(a.getType()) && !owners.contains(a) &&
          !broadcasts.contains(a) && dims(a) != shape)
        return false;
    fn->setAttr("kir.public_abi", fn->getAttr("kir.abi"));
    fn->setAttr("kir.owner_axis", b.getI64IntegerAttr(0));
    auto slot = domain.getArgNumber();
    fn->setAttr("kir.iteration",
                b.getDenseI64ArrayAttr(
                    {slot, ownerAxis, 1, 0, slot, 1 - ownerAxis, 1, 0}));
    for (auto a : fn.getArguments()) {
      auto i = a.getArgNumber();
      fn.setArgAttr(i, "kir.source", b.getI64IntegerAttr(i));
      auto mem = dyn_cast<MemRefType>(a.getType());
      if (!mem)
        continue;
      auto layout = AffineMap::get(
          2, 0,
          {b.getAffineDimExpr(ownerAxis), b.getAffineDimExpr(1 - ownerAxis)},
          fn.getContext());
      if (owners.contains(a) || broadcasts.contains(a)) {
        unsigned ax = owners.contains(a) ? 0 : 1;
        layout = AffineMap::get(2, 0, b.getAffineDimExpr(ax));
        if (owners.contains(a))
          fn.setArgAttr(i, "kir.owner_projection", b.getUnitAttr());
        else {
          for (auto &use : a.getUses())
            if (isa<MemberRead>(use.getOwner()) || is(use.getOwner(), "cpu.read"))
              use.getOwner()->insertOperands(1, row);
        }
      }
      if (!owners.contains(a)) {
        desc(a)["dims"] =
            llvm::json::Array{shape[ownerAxis], shape[1 - ownerAxis]};
        auto dyn = ShapedType::kDynamic;
        a.setType(MemRefType::get(
            {dyn, dyn}, mem.getElementType(),
            StridedLayoutAttr::get(fn.getContext(), dyn, {dyn, dyn})));
      }
      fn.setArgAttr(i, "kir.indexing", AffineMapAttr::get(layout));
    }
    fn.setType(b.getFunctionType(fn.front().getArgumentTypes(), {}));
    fn->setAttr(
        "kir.abi",
        b.getStringAttr(
            llvm::formatv("{0}", llvm::json::Value(llvm::json::Array(abi)))
                .str()));
    return true;
  }
};

// Match the complete Chan merge expression, including both empty summaries.
// A record with three fields or a pair of sums alone does not establish this
// monoid. Match the fields by their roles in the result, not by their spelling.
using Predicate = std::function<bool(Value)>;
Predicate arithmetic(StringRef code, std::vector<Predicate> args) {
  return [=](Value v) {
    auto *op = v.getDefiningOp();
    if (!is(op, "kir.map") || op->getAttrOfType<StringAttr>("opcode") != code ||
        op->hasAttr("saturate") || op->hasAttr("denormal-fp-math") ||
        op->getNumOperands() != args.size())
      return false;
    for (auto [p, a] : llvm::zip(args, op->getOperands()))
      if (!p(a))
        return false;
    return true;
  };
}
Predicate field(Value record, Attribute name) {
  return [=](Value v) {
    auto *p = v.getDefiningOp();
    return is(p, "kir.project") && p->getOperand(0) == record &&
           p->getAttr("key") == name;
  };
}
Value momentSamples(Operation *fold, ArrayAttr &names) {
  if (!is(fold, "kir.reduce") || !axisIs(fold, 0))
    return {};
  auto *seed = fold->getOperand(0).getDefiningOp(),
       *init = fold->getOperand(1).getDefiningOp();
  auto &body = fold->getRegion(0).front();
  auto *result = body.back().getOperand(0).getDefiningOp();
  if (!is(seed, "kir.pack") || !is(init, "kir.pack") ||
      !is(result, "kir.pack") || body.getNumArguments() != 2)
    return {};
  names = seed->getAttrOfType<ArrayAttr>("names");
  if (!names || names.size() != 3 || init->getAttr("names") != names ||
      result->getAttr("names") != names)
    return {};
  auto x = seed->getOperand(1);
  if (!getElementTypeOrSelf(x).isF32() || !literal(init->getOperand(0), 0) ||
      !init->getOperand(0).getType().isSignlessInteger(32) ||
      !identity(init->getOperand(1), "add") ||
      !identity(init->getOperand(2), "add"))
    return {};
  for (auto i : {0, 2}) {
    auto *full = seed->getOperand(i).getDefiningOp();
    if (!is(full, "kir.full") || full->getNumOperands() != 2)
      return {};
    auto extent = full->getOperand(1);
    auto *d = extent.getDefiningOp();
    auto type = dyn_cast<RankedTensorType>(x.getType());
    if (!type || type.getRank() != 1 ||
        !((is(d, "kir.dim") && axisIs(d, 0) && d->getOperand(0) == x) ||
          (!type.isDynamicDim(0) && literal(extent, type.getDimSize(0)))))
      return {};
    if (i == 0 ? !literal(full->getOperand(0), 1)
               : !identity(full->getOperand(0), "add"))
      return {};
  }
  auto a = body.getArgument(0), b = body.getArgument(1);
  auto an = field(a, names[0]), am = field(a, names[1]),
       av = field(a, names[2]);
  auto bn = field(b, names[0]), bm = field(b, names[1]),
       bv = field(b, names[2]);
  auto f = arithmetic;
  Predicate zero = [](Value v) { return literal(v, 0); },
            one = [](Value v) { return literal(v, 1); };
  auto n = f("add", {an, bn}), delta = f("sub", {bm, am});
  auto shift =
      f("mul", {delta, f("fdiv", {f("cast", {bn}),
                                  f("cast", {f("maximum", {n, one})})})});
  auto merge = [&](Predicate left, Predicate right, Predicate joined) {
    return f("select", {f("eq", {an, zero}), right,
                        f("select", {f("eq", {bn, zero}), left, joined})});
  };
  auto mean = merge(am, bm, f("add", {am, shift}));
  auto spread =
      merge(av, bv,
            f("add", {f("add", {av, bv}),
                      f("mul", {f("mul", {delta, f("cast", {an})}), shift})}));
  return n(result->getOperand(0)) && mean(result->getOperand(1)) &&
                 spread(result->getOperand(2))
             ? x
             : Value();
}
Value RowProjection::projectField(Operation *op) {
  Value state = op->getOperand(0);
  ArrayAttr names;
  auto *fold = state.getDefiningOp();
  Value x = momentSamples(fold, names);
  if (!x || !iv)
    return {};
  auto width = dims(domain)[1 - ownerAxis].getAsInteger();
  if (!width || *width <= 0 || *width > INT32_MAX)
    return {};
  auto pos = llvm::find(names, op->getAttr("key"));
  if (pos == names.end())
    return {};
  auto tuple = cache.lookup({state, 0});
  if (!tuple) {
    auto input = project(x);
    if (!input || input.getType() != vector(b.getF32Type()))
      return {};
    auto types =
        b.getTupleType({b.getI32Type(), b.getF32Type(), b.getF32Type()});
    tuple = emit(fold, "welford", input, types)->getResult(0);
    cache[{state, 0}] = tuple;
    collective = true;
  }
  auto *proj = emit(op, "field", tuple, op->getResultTypes(),
                    {b.getNamedAttr("position", b.getI64IntegerAttr(pos - names.begin()))});
  return proj->getResult(0);
}
bool RowProjection::compact(ArrayRef<Operation *> effects) {
  if (!iv || ownerAxis != 0 || effects.size() != 3)
    return false;
  auto *fill = effects[0], *scatter = effects[1], *count = effects[2];
  if (!is(fill, "kir.view_store") || !is(scatter, "kir.scatter_unique") ||
      !is(count, "kir.view_store") ||
      fill->getAttrOfType<StringAttr>("layout") != "ia" ||
      count->getAttrOfType<StringAttr>("layout") != "i" ||
      !isIV(fill->getOperand(2), iv) || !isIV(count->getOperand(2), iv))
    return false;
  auto dst = fill->getOperand(0), cnt = count->getOperand(0);
  if (!arg(dst) || !arg(cnt) || desc(dst).getString("direction") != "Out" ||
      desc(cnt).getString("direction") != "Out" || dims(dst) != dims(domain) ||
      dims(cnt) != llvm::json::Array{dims(domain)[0]} ||
      dst != scatter->getOperand(0) ||
      !getElementTypeOrSelf(cnt).isInteger(32) ||
      !getElementTypeOrSelf(dst).isInteger(32))
    return false;
  auto value = uncast(fill->getOperand(1));
  auto pad = integer(value);
  if (!pad && map(value, "negate")) {
    auto pos = integer(value.getDefiningOp()->getOperand(0));
    if (pos)
      pad = IntegerAttr::get(pos.getType(), -pos.getValue());
  }
  auto *coords = scatter->getOperand(1).getDefiningOp();
  if (!pad || !pad.getType().isInteger(32) || !is(coords, "kir.pack") ||
      coords->getNumOperands() != 2 || coords->getOperand(0) != iv)
    return false;
  auto *scan = coords->getOperand(1).getDefiningOp(),
       *sum = count->getOperand(1).getDefiningOp();
  if (!is(scan, "kir.scan") || !axisIs(scan, 0) ||
      scan->getAttrOfType<BoolAttr>("inclusive").getValue() ||
      scan->getAttrOfType<BoolAttr>("reverse").getValue() ||
      combine(scan->getRegion(0)) != "add" ||
      !literal(scan->getOperand(1), 0) || reduction(sum, 0) != "add" ||
      scan->getOperand(0) != sum->getOperand(0))
    return false;
  Value ones = scan->getOperand(0), pred = scatter->getOperand(2),
        values = scatter->getOperand(3);
  if (!map(ones, "cast") || ones.getDefiningOp()->getOperand(0) != pred ||
      !getElementTypeOrSelf(ones).isInteger(32) || !map(values, "cast") ||
      !members(values.getDefiningOp()->getOperand(0)) ||
      !getElementTypeOrSelf(values).isInteger(32))
    return false;
  Value ints = project(ones);
  if (!ints)
    return false;
  Value prefix = emit(scan, "scan_sum", ints, ints.getType())->getResult(0);
  Value lanes = emit(scatter, "member_index", {domain, row}, ints.getType())
                    ->getResult(0);
  emit(scatter, "prefix_scatter", {dst, cnt, row, project(pred), prefix, lanes},
       {}, {b.getNamedAttr("fill", pad)});
  written.insert(dst);
  written.insert(cnt);
  return true;
}
bool RowProjection::offsets(ArrayRef<Operation *> writes) {
  if (iv || writes.size() != 3 || !llvm::all_of(writes, [](Operation *op) {
        return is(op, "kir.view_store");
      }))
    return false;
  auto *zero = writes[0], *ends = writes[1], *last = writes[2];
  Value dst = zero->getOperand(0), total = last->getOperand(0);
  if (dst != ends->getOperand(0) || dst == total || !arg(dst) || !arg(total) ||
      desc(dst).getString("direction") != "Out" ||
      desc(total).getString("direction") != "Out" ||
      getElementTypeOrSelf(dst) != b.getI32Type() ||
      getElementTypeOrSelf(total) != b.getI32Type() || dims(dst).size() != 1 ||
      dims(total) != llvm::json::Array{1} ||
      zero->getAttrOfType<StringAttr>("layout") != "i" ||
      !literal(zero->getOperand(2), 0) || !literal(zero->getOperand(1), 0) ||
      ends->getAttrOfType<StringAttr>("layout") != "d" ||
      last->getAttrOfType<StringAttr>("layout") != "i" ||
      !literal(last->getOperand(2), 0))
    return false;
  auto size = dims(domain)[0].getAsInteger();
  if (!size || *size <= 0 || *size == INT64_MAX ||
      dims(dst)[0].getAsInteger() != *size + 1)
    return false;
  auto *slice = ends->getOperand(2).getDefiningOp(),
       *tail = last->getOperand(1).getDefiningOp();
  if (!is(slice, "kir.slice_domain") ||
      slice->getAttrOfType<StringAttr>("bounds") != "l" ||
      !literal(slice->getOperand(0), *size + 1) ||
      !literal(slice->getOperand(1), 1) || !is(tail, "kir.slice") ||
      tail->getAttrOfType<StringAttr>("layout") != "i" ||
      tail->getOperand(0) != ends->getOperand(1) ||
      !literal(tail->getOperand(1), *size - 1) ||
      !is(ends->getOperand(1).getDefiningOp(), "kir.scan"))
    return false;
  auto prefix = project(ends->getOperand(1));
  if (!prefix || prefix.getType() != vector(b.getI32Type()))
    return false;
  emit(ends, "write_offsets", {dst, total, row, prefix}, {});
  written.insert(dst);
  written.insert(total);
  return true;
}

bool lowerRows(func::FuncOp fn, StringRef dialect, bool binary64Rows) {
  OpBuilder b(&fn.front().front());
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi) {
    llvm::consumeError(abi.takeError());
    return false;
  }
  auto &args = *abi->getAsArray();
  for (auto a : fn.getArguments()) {
    auto e = getElementTypeOrSelf(a);
    if (!(e.isF16() || e.isBF16() || e.isF32() || (binary64Rows && e.isF64()) || e.isSignlessInteger(32) ||
          (isa<MemRefType>(a.getType()) ? e.isSignlessInteger(64)
                                        : e.isUnsignedInteger(64))))
      return false;
  }
  Operation *loop = nullptr;
  for (auto &op : fn.front())
    if (is(&op, "kir.forall")) {
      if (loop)
        return false;
      loop = &op;
    }
  Block *src = &fn.front();
  Value iv;
  if (loop) {
    if (loop->getNumOperands() != 1)
      return false;
    for (auto &op : fn.front().without_terminator())
      if (&op != loop && !isMemoryEffectFree(&op))
        return false;
    src = &loop->getRegion(0).front();
    iv = src->getArgument(0);
  }
  SmallVector<Operation *> effects;
  for (auto &op : src->without_terminator()) {
    if (!effects.empty() && is(&op, "kir.view_load") &&
        llvm::any_of(args, [](auto &d) {
          return d.getAsObject()->getString("direction") == "InOut";
        }))
      return false;
    if (is(&op, "kir.view_store") || is(&op, "kir.scatter_unique"))
      effects.push_back(&op);
    else if (!is(&op, "kir.view_load") && !isMemoryEffectFree(&op))
      return false;
  }
  if (effects.empty())
    return false;
  BlockArgument domain;
  unsigned axis = 0;
  if (loop) {
    auto *r = loop->getOperand(0).getDefiningOp();
    if (!unitRange(r))
      return false;
    for (auto a : fn.getArguments()) {
      auto m = dyn_cast<MemRefType>(a.getType());
      if (!m || m.getRank() != 2)
        continue;
      for (unsigned ax : {0u, 1u})
        if (matchesExtent(r->getOperand(1), a, ax, nullptr)) {
          // For a square domain the accesses, not the equal bound, identify
          // which axis the source induction variable traverses.
          bool used =
              llvm::any_of(src->without_terminator(), [&](Operation &op) {
                return (is(&op, "kir.view_load") ||
                        is(&op, "kir.view_store")) &&
                       op.getOperand(0) == a &&
                       op.getAttrOfType<StringAttr>("layout") ==
                           (ax ? "ai" : "ia");
              });
          if (used) {
            domain = a;
            axis = ax;
            break;
          }
        }
      if (domain)
        break;
    }
  } else {
    auto rectangular = llvm::find_if(effects, [](Operation *op) {
      return is(op, "kir.view_store") &&
             op->getAttrOfType<StringAttr>("layout") == "aa";
    });
    auto *s = rectangular == effects.end() ? effects.front() : *rectangular;
    if (!is(s, "kir.view_store"))
      return false;
    domain = dyn_cast<BlockArgument>(s->getOperand(0));
    if (!domain || domain.getOwner() != src)
      return false;
    auto m = cast<MemRefType>(domain.getType());
    if (m.getRank() == 1) {
      if (effects.size() == 3 &&
          effects[1]->getAttrOfType<StringAttr>("layout") == "d")
        for (auto a : fn.getArguments()) {
          auto m = dyn_cast<MemRefType>(a.getType());
          if (m && m.getRank() == 1 &&
              args[a.getArgNumber()].getAsObject()->getString("direction") ==
                  "In") {
            domain = a;
            break;
          }
        }
      // A vector store of a matrix reduction owns the unreduced axis.
      for (auto &op : *src)
        if (is(&op, "kir.reduce") &&
            isa<RankedTensorType>(op.getOperand(0).getType()) &&
            cast<RankedTensorType>(op.getOperand(0).getType()).getRank() == 2 &&
            getElementTypeOrSelf(op.getResult(0)).isF32()) {
          for (auto &read : *src)
            if (is(&read, "kir.view_load") &&
                read.getAttrOfType<StringAttr>("layout") == "aa") {
              domain = dyn_cast<BlockArgument>(read.getOperand(0));
              axis = axisIs(&op, 0) ? 1 : 0;
              break;
            }
          break;
        }
    } else if (m.getRank() != 2)
      return false;
  }
  if (!domain)
    return false;
  // A row per output column would gather strided matrix elements across the
  // GPU lanes. Let the owner scheduler tile independent columns together.
  if (dialect == "block" && axis == 1 &&
      llvm::any_of(src->without_terminator(), [](Operation &op) {
        return is(&op, "kir.reduce") &&
               getElementTypeOrSelf(op.getResult(0)).isF32();
      }))
    return false;
  Operation *target;
  bool singleton = dialect == "block" && cast<MemRefType>(domain.getType()).getRank() == 1;
  if (dialect == "block") {
    SmallVector<Value> views;
    SmallVector<int64_t> axes;
    if (!singleton) {
      views.push_back(domain);
      // bindViews projects a transposed logical owner onto physical axis zero.
      axes.push_back(0);
    }
    auto owner = b.create<OrderedOwnerSpace>(fn.getLoc(), views, axes);
    owner->setAttr("kir.member_projection", b.getUnitAttr());
    target = owner;
  } else {
    OperationState state(fn.getLoc(), "cpu.parallel");
    state.addOperands(domain);
    state.addRegion();
    target = b.create(state);
  }
  auto &bb = target->getRegion(0).emplaceBlock();
  b.setInsertionPointToStart(&bb);
  Value row = singleton
                  ? Value(b.create<arith::ConstantIndexOp>(fn.getLoc(), 0))
                  : bb.addArgument(b.getIndexType(), fn.getLoc());
  RowProjection p{fn, dialect, args, domain, axis, iv, row, b};
  p.binary64Rows = binary64Rows;
  bool ok = p.compact(effects) || p.offsets(effects);
  if (!ok) {
    for (auto *s : effects)
      if (!is(s, "kir.view_store") || !p.publish(s))
        return false;
    if (!p.collective)
      return false;
  }
  for (auto a : fn.getArguments())
    if (p.desc(a).getString("direction") == "Out" && !p.written.contains(a))
      return false;
  p.emit(src->getTerminator(), "end", {}, {});
  if (!p.bindViews())
    return false;
  while (fn.front().getTerminator()->getPrevNode() != target)
    fn.front().getTerminator()->getPrevNode()->erase();
  fn->removeAttr("kir.structured");
  fn->setAttr("kir.domain_arg", b.getI64IntegerAttr(domain.getArgNumber()));
  // A rejected speculative projection is discarded together with its ABI.
  ScopedDiagnosticHandler scoped(fn.getContext(),
                                 [](Diagnostic &) { return success(); });
  return succeeded(verify(fn)) &&
         (dialect == "block" ||
          succeeded(verifyRowComputation(fn, bb, fn.getArguments(),
                                         domain.getArgNumber(), dialect, true)));
}
} // namespace
bool selectRowReductions(func::FuncOp fn, StringRef dialect,
                         int64_t maxResidentWidth, bool binary64Rows) {
  if (fn->hasAttr("kir.strict_numerics") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source")
    return false;
  if (!fn.walk([](Operation *op) {
           return is(op, "kir.reduce") || is(op, "kir.scan")
                      ? WalkResult::interrupt()
                      : WalkResult::advance();
         }).wasInterrupted())
    return false;
  // Projection also rewrites argument views. Commit the complete match or
  // leave the original region and its signature available to panel lowering.
  OwningOpRef<func::FuncOp> trial(fn.clone());
  if (!lowerRows(*trial, dialect, binary64Rows))
    return false;
  // A block scan cannot be spread over independent tiles. Leave a source
  // program for the generic panel lowerer if whole-row residency is unproven.
  if (dialect == "block") {
    auto &loop = trial->front().front();
    bool resident = llvm::any_of(loop.getRegion(0).front(), [](Operation &op) {
      return isa<MemberScan, MemberColumnSum>(&op);
    });
    if (resident) {
      auto slot = (*trial)->getAttrOfType<IntegerAttr>("kir.domain_arg").getInt();
      auto mem = cast<MemRefType>(trial->getArgument(slot).getType());
      auto width = mem.getDimSize(mem.getRank() - 1);
      if (width <= 0 || width > maxResidentWidth)
        return false;
    }
  }
  fn->setAttrs((*trial)->getAttrs());
  fn.getBody().takeBody(trial->getBody());
  return true;
}
bool selectRowReductions(func::FuncOp fn, StringRef dialect) {
  return selectRowReductions(fn, dialect, 0, false);
}
} // namespace intentdsl::kir
