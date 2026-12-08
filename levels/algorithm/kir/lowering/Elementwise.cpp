#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "PortableMath.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringSwitch.h"

namespace intentdsl::kir {
using namespace mlir;
using namespace compilerinfra;
namespace {
struct Entry {
  StringLiteral opcode, standard;
  StringLiteral native[5];
};
constexpr Entry entries[] = {
#define ELEMENTWISE(name, op, tr, ct, weft, mojo, bang)                        \
  {#name, op, {tr, ct, weft, mojo, bang}},
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.def"
#undef ELEMENTWISE
};
constexpr StringLiteral targets[] = {"triton", "cutile", "weft", "mojo",
                                     "bangc"};

StringRef erfcName(MathTarget target) {
  switch (target) {
  case MathTarget::Triton:
    return "triton_src.erfc";
  case MathTarget::Mojo:
    return "mojo_row.erfc";
  case MathTarget::BangC:
    return "bangc_src.erfc";
  default:
    return {};
  }
}

struct ScalarBuilder {
  Operation *map;
  OpBuilder b;
  Type in, out;
  arith::FastMathFlagsAttr flags;

  ScalarBuilder(Operation *map)
      : map(map), b(map), in(map->getOperand(0).getType()),
        out(map->getResult(0).getType()),
        flags(map->getAttrOfType<arith::FastMathFlagsAttr>("fastmath")) {}
  Value op(StringRef name, ValueRange args, Type result) {
    OperationState state(map->getLoc(), name);
    state.addOperands(args);
    state.addTypes(result);
    auto *inst = b.create(state);
    if (auto mode = map->getAttr("denormal-fp-math");
        mode && isa<FloatType>(in) &&
        isa<FloatType>(getElementTypeOrSelf(result)))
      inst->setAttr("denormal-fp-math", mode);
    if (flags && isa<arith::ArithFastMathInterface>(inst))
      inst->setAttr("fastmath", flags);
    return inst->getResult(0);
  }
  Value fp(double n) {
    return b.create<arith::ConstantOp>(map->getLoc(), b.getFloatAttr(in, n));
  }
  Value integer(int64_t n) {
    return b.create<arith::ConstantOp>(map->getLoc(), b.getIntegerAttr(in, n));
  }
  Value cmp(arith::CmpFPredicate pred, Value x, Value y) {
    return b.create<arith::CmpFOp>(map->getLoc(), pred, x, y);
  }
  Value select(Value cond, Value x, Value y) {
    return b.create<arith::SelectOp>(map->getLoc(), cond, x, y);
  }
  Value castValue(Value v) {
    if (in == out)
      return v;
    if (out.isInteger(1)) {
      if (isa<FloatType>(in))
        return cmp(arith::CmpFPredicate::UNE, v, fp(0));
      return b.create<arith::CmpIOp>(map->getLoc(), arith::CmpIPredicate::ne, v,
                                     integer(0));
    }
    if (in.isIndex() && isa<FloatType>(out)) {
      Value integer = op("arith.index_cast", v, b.getI64Type());
      if (out.isF64())
        return op("arith.sitofp", integer, out);
      Value real = op("arith.sitofp", integer, b.getF32Type());
      return out.isF32() ? real : op("arith.truncf", real, out);
    }
    if (isa<FloatType>(in) && out.isIndex()) {
      if (in.isF16() || in.isBF16())
        v = op("arith.extf", v, b.getF32Type());
      return op("arith.index_cast", op("arith.fptosi", v, b.getI64Type()), out);
    }
    if (in.isIndex() || out.isIndex())
      return in.isIntOrIndex() && out.isIntOrIndex()
                 ? op("arith.index_cast", v, out)
                 : Value{};
    bool i = isa<IntegerType>(in), j = isa<IntegerType>(out);
    if (i != j)
      return op(i ? (in.isInteger(1) ? "arith.uitofp" : "arith.sitofp")
                  : "arith.fptosi",
                v, out);
    bool widen = in.getIntOrFloatBitWidth() < out.getIntOrFloatBitWidth();
    if (!i && in.getIntOrFloatBitWidth() == out.getIntOrFloatBitWidth()) {
      auto wide = op("arith.extf", v, b.getF32Type());
      return op("arith.truncf", wide, out);
    }
    return op(i ? (widen ? (in.isInteger(1) ? "arith.extui" : "arith.extsi")
                         : "arith.trunci")
                : (widen ? "arith.extf" : "arith.truncf"),
              v, out);
  }
  // Parallel bit counts, including the all-zero input of math.ctlz/cttz.
  Value bits(StringRef kind, Value x) {
    unsigned width = in.getIntOrFloatBitWidth();
    Value one = integer(1);
    if (kind != "popcnt") {
      if (kind == "ctz") {
        Value prev = op("arith.subi", {x, one}, in);
        x = op("arith.andi", {op("arith.xori", {x, integer(-1)}, in), prev},
               in);
      } else {
        for (unsigned shift = 1; shift < width; shift *= 2)
          x = op("arith.ori", {x, op("arith.shrui", {x, integer(shift)}, in)},
                 in);
        x = op("arith.xori", {x, integer(-1)}, in);
      }
    }
    // Each stage sums adjacent fields; no shift ever equals the operand width.
    for (unsigned shift = 1; shift < width; shift *= 2) {
      uint64_t mask = UINT64_MAX / ((uint64_t(1) << shift) + 1);
      Value m = integer(static_cast<int64_t>(mask));
      Value lo = op("arith.andi", {x, m}, in);
      Value hi =
          op("arith.andi", {op("arith.shrui", {x, integer(shift)}, in), m}, in);
      x = op("arith.addi", {lo, hi}, in);
    }
    return x;
  }
  Value lower(const Entry &entry, MathTarget target) {
    StringRef n = entry.opcode, native = entry.native[unsigned(target)];
    auto args = map->getOperands();
    Value x = args.front();
    // Weft's SIMD predicates are masks. Select numeric lane values before
    // the signless carrier can be interpreted as an integer.
    if (n == "cast" && target == MathTarget::Weft && in.isInteger(1) &&
        isa<FloatType>(out)) {
      auto lit = [&](double x) -> Value {
        return b.create<arith::ConstantOp>(map->getLoc(), b.getFloatAttr(out, x));
      };
      return select(x, lit(1), lit(0));
    }
    if (n == "cast")
      return castValue(x);
    if (in.isInteger(1) &&
        (n == "clz" || n == "ctz" || n == "popcnt" || n == "shl" || n == "shr"))
      return {};
    if (n == "mask")
      return select(args[1], x, args[2]);
    if (n == "exp" && flags &&
        bitEnumContainsAll(flags.getValue(), arith::FastMathFlags::afn) &&
        (target == MathTarget::CuTile || target == MathTarget::Triton))
      return op("math.exp2", op("arith.mulf", {x, fp(1.4426950408889634)}, in),
                out);
    if (n == "invert" || n == "logical_not")
      return op("arith.xori", {x, integer(-1)}, out);
    if (n == "sigmoid") {
      // exp(-abs(x)) stays finite for every finite x, including the tails.
      Value e =
          op("math.exp", op("arith.negf", op("math.absf", x, in), in), in);
      Value one = fp(1);
      return op("arith.divf",
                {select(cmp(arith::CmpFPredicate::OGE, x, fp(0)), one, e),
                 op("arith.addf", {one, e}, in)},
                in);
    }
    if (n == "isnan")
      return cmp(arith::CmpFPredicate::UNE, x, x);
    if (n == "isinf" || n == "isfinite")
      return cmp(
          n == "isinf" ? arith::CmpFPredicate::OEQ : arith::CmpFPredicate::OLT,
          op("math.absf", x, in), fp(std::numeric_limits<double>::infinity()));
    constexpr StringLiteral comparisons[] = {"eq", "ne", "lt",
                                             "le", "gt", "ge"};
    auto it = llvm::find(comparisons, n);
    if (it != std::end(comparisons)) {
      unsigned i = it - comparisons;
      using F = arith::CmpFPredicate;
      constexpr F f[] = {F::OEQ, F::UNE, F::OLT, F::OLE, F::OGT, F::OGE};
      using I = arith::CmpIPredicate;
      constexpr I s[] = {I::eq, I::ne, I::slt, I::sle, I::sgt, I::sge};
      constexpr I u[] = {I::eq, I::ne, I::ult, I::ule, I::ugt, I::uge};
      if (isa<FloatType>(in))
        return cmp(f[i], x, args[1]);
      return b.create<arith::CmpIOp>(map->getLoc(),
                                     in.isInteger(1) ? u[i] : s[i], x, args[1]);
    }
    if (in.isIntOrIndex()) {
      if (target == MathTarget::Mojo && (in.isInteger(8) || in.isInteger(16)) &&
          n == "shl") {
        auto lhs = op("arith.extui", x, b.getI32Type());
        auto rhs = op("arith.extui", args[1], b.getI32Type());
        return op("arith.trunci", op("arith.shli", {lhs, rhs}, b.getI32Type()),
                  out);
      }
      if (n == "negate")
        return op("arith.subi", {integer(0), x}, in);
      if (n == "bitcast" && in == out)
        return x;
      auto integerOp = llvm::StringSwitch<StringRef>(n)
                           .Case("add", "arith.addi")
                           .Case("sub", "arith.subi")
                           .Case("mul", "arith.muli")
                           .Default("");
      if (n == "abs") {
        Value zero = integer(0);
        Value negative = b.create<arith::CmpIOp>(
            map->getLoc(), arith::CmpIPredicate::slt, x, zero);
        return select(negative, op("arith.subi", {zero, x}, in), x);
      }
      if (n == "minimum" || n == "maximum") {
        Value y = args[1];
        auto pred = n == "minimum" ? arith::CmpIPredicate::slt
                                   : arith::CmpIPredicate::sgt;
        return select(b.create<arith::CmpIOp>(map->getLoc(), pred, x, y), x, y);
      }
      if (!integerOp.empty())
        return op(integerOp, args, out);
      if (n == "pow")
        return {};
    }
    if ((n == "clz" || n == "ctz" || n == "popcnt") && native.empty())
      return in.isIndex() ? Value{} : bits(n, x);
    if (n == "erfc" && !native.empty())
      return op(erfcName(target), args, out);
    if (!native.empty())
      return op(entry.standard, args, out);
    if ((n == "maximum" || n == "minimum" || n == "minimum_num") &&
        (target == MathTarget::Mojo || target == MathTarget::BangC)) {
      Value y = args[1];
      // minNum/maxNum preserve the 754 signed-zero tie. For a propagating
      // extremum select the NaN operand explicitly.
      StringRef stdOp = n == "maximum" ? "arith.maxnumf" : "arith.minnumf";
      Value numeric = op(stdOp, args, out);
      if (n == "minimum_num")
        return numeric;
      return select(cmp(arith::CmpFPredicate::UNE, x, x), x,
                    select(cmp(arith::CmpFPredicate::UNE, y, y), y, numeric));
    }
    if (n == "log2" && target == MathTarget::Weft)
      return op("arith.mulf", {op("math.log", x, in), fp(1.4426950408889634)},
                in);
    if (n == "rsqrt")
      return op("arith.divf", {fp(1), op("math.sqrt", x, in)}, in);
    if (n == "trunc") {
      Value floor = op("math.floor", x, in);
      Value ceil =
          op("arith.negf", op("math.floor", op("arith.negf", x, in), in), in);
      return select(cmp(arith::CmpFPredicate::OLT, x, fp(0)), ceil, floor);
    }
    if (n == "ceil")
      return op("arith.negf", op("math.floor", op("arith.negf", x, in), in),
                in);
    if (target == MathTarget::CuTile &&
        (n == "atan" || n == "asin" || n == "acos")) {
      if (n == "atan")
        return op("math.atan2", {x, fp(1)}, in);
      Value s = op("math.sqrt",
                   op("arith.mulf",
                      {op("arith.subf", {fp(1), x}, in),
                       op("arith.addf", {fp(1), x}, in)},
                      in),
                   in);
      return n == "asin" ? op("math.atan2", {x, s}, in)
                         : op("math.atan2", {s, x}, in);
    }
    if (n == "fma" &&
        (target == MathTarget::CuTile || target == MathTarget::Weft)) {
      // cuTile fuse_mul_addsub and Weft ConvertWeftToX86::binary fuse this
      // single-use pair. Explicit fma requests one rounding in strict mode too.
      auto contract = arith::FastMathFlagsAttr::get(
          b.getContext(), arith::FastMathFlags::contract);
      Value product = op("arith.mulf", {x, args[1]}, in);
      Value sum = op("arith.addf", {product, args[2]}, in);
      product.getDefiningOp()->setAttr("fastmath", contract);
      sum.getDefiningOp()->setAttr("fastmath", contract);
      return sum;
    }
    if (entry.standard.starts_with("arith."))
      return op(entry.standard, args, out);
    return expandBinary32(map, n);
  }
};

struct Legalize : PassWrapper<Legalize, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Legalize)
  MathTarget target;
  bool nativeBinary64;
  Legalize(MathTarget target, bool nativeBinary64) : target(target), nativeBinary64(nativeBinary64) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, math::MathDialect>();
  }

  void runOnOperation() final {
    if (auto name = erfcName(target); !name.empty())
      getContext().getOrLoadDialect(name.split('.').first);
    auto walk = getOperation().walk([&](Operation *op) {
      if (op->getName().getStringRef() != "kir.map")
        return WalkResult::advance();
      auto name = op->getAttrOfType<StringAttr>("opcode").getValue();
      auto spec = llvm::find_if(
          entries, [&](const Entry &e) { return e.opcode == name; });
      auto supportedType = [&](Type t) {
        // The GPU arithmetic carriers and native sqrt accept binary64. The
        // polynomial math expansions below are specifically binary32.
        if (t.isF64() && (target == MathTarget::Mojo || target == MathTarget::Weft))
          return llvm::is_contained(ArrayRef<StringRef>{"cast", "add", "sub", "mul", "fdiv",
                                                        "maximum", "minimum", "maximum_num",
                                                        "select", "sqrt", "rsqrt", "exp"}, name);
        if (t.isF64() && nativeBinary64 && spec != std::end(entries)) {
          // Use dtype-preserving arithmetic or a registered native math op.
          // The portable polynomial path is calibrated only for binary32.
          return spec->standard.starts_with("arith.") ||
                 (spec->standard.starts_with("math.") && !spec->native[unsigned(target)].empty()) ||
                 llvm::is_contained(ArrayRef<StringRef>{
                     "cast", "mask", "eq", "ne", "gt", "ge", "lt", "le",
                     "isnan", "isfinite", "isinf", "sigmoid"}, name);
        }
        return t.isF32() || t.isF16() || t.isBF16() || t.isIndex() ||
               t.isSignlessInteger(32) || t.isSignlessInteger(16) ||
               t.isSignlessInteger(8) || t.isInteger(1) ||
               ((name == "cast" || name == "bitcast") && t.isSignlessInteger(64));
      };
      bool supported = llvm::all_of(op->getOperandTypes(), supportedType) &&
                       supportedType(op->getResult(0).getType());
      auto sat = op->getAttrOfType<BoolAttr>("saturate");
      Value v;
      if (supported && spec != std::end(entries) && !(sat && sat.getValue())) {
        OpBuilder b(op);
        Type result = op->getResult(0).getType();
        auto narrow = [](Type t) { return t.isF16() || t.isBF16(); };
        if (name != "cast" && name != "bitcast" && name != "select" &&
            name != "mask" && narrow(op->getOperand(0).getType())) {
          OperationState wide(op->getLoc(), "kir.map");
          wide.addAttributes(op->getAttrs());
          for (Value x : op->getOperands())
            wide.addOperands(narrow(x.getType()) ? Value(b.create<arith::ExtFOp>(op->getLoc(), b.getF32Type(), x)) : x);
          wide.addTypes(narrow(result) ? b.getF32Type() : result);
          Operation *promoted = b.create(wide);
          v = ScalarBuilder(promoted).lower(*spec, target);
          promoted->erase();
          if (v && narrow(result))
            v = b.create<arith::TruncFOp>(op->getLoc(), result, v);
        } else {
          v = ScalarBuilder(op).lower(*spec, target);
        }
      }
      if (!v) {
        op->emitError() << targets[unsigned(target)] << "@legal cannot lower "
                        << name << " with " << op->getOperandTypes() << " -> "
                        << op->getResultTypes();
        return WalkResult::interrupt();
      }
      op->replaceAllUsesWith(ValueRange{v});
      op->erase();
      return WalkResult::advance();
    });
    if (walk.wasInterrupted())
      signalPassFailure();
  }
};
} // namespace

void exposePanelArithmetic(func::FuncOp fn) {
  fn.walk([](Operation *op) {
    if (op->getName().getStringRef() != "kir.map" || op->hasAttr("saturate") ||
        op->hasAttr("cpu.weight_exp") || op->hasAttr("kir.exp_accuracy"))
      return;
    StringRef name = op->getAttrOfType<StringAttr>("opcode").getValue();
    ScalarBuilder builder(op);
    Value value;
    if (name == "cast" && builder.in.isInteger(1) && isa<FloatType>(builder.out)) {
      auto lit = [&](double x) -> Value {
        return builder.b.create<arith::ConstantOp>(op->getLoc(), builder.b.getFloatAttr(builder.out, x));
      };
      value = builder.select(op->getOperand(0), lit(1), lit(0));
    } else if (name == "cast" && ((isa<FloatType>(builder.in) && isa<FloatType>(builder.out)) ||
                                  (builder.in.isSignlessInteger() && builder.out.isIndex()))) {
      value = builder.castValue(op->getOperand(0));
    } else if (name == "gt" && builder.in.isF32()) {
      value = builder.cmp(arith::CmpFPredicate::OGT, op->getOperand(0), op->getOperand(1));
    } else if (builder.out.isF32() && builder.in.isF32() &&
               llvm::is_contained(ArrayRef<StringRef>{"add", "sub", "mul",
                                                      "fdiv", "negate", "exp",
                                                      "exp2", "log", "maximum_num"},
                                  name)) {
      auto entry = llvm::find_if(
          entries, [&](const Entry &e) { return e.opcode == name; });
      value = builder.op(entry->standard, op->getOperands(), builder.out);
    } else
      return;
    if (auto *created = value.getDefiningOp();
        created && created->getBlock() == op->getBlock()) {
      SmallVector<Value> folded;
      if (succeeded(builder.b.tryFold(created, folded)) && folded.size() == 1)
        value = folded.front();
    }
    op->getResult(0).replaceAllUsesWith(value);
    op->erase();
  });
}

void legalizeElementwise(OpPassManager &pm, MathTarget target, bool nativeBinary64) {
  pm.addPass(std::make_unique<Legalize>(target, nativeBinary64));
}
StringRef weftMathKind(StringRef standardOp) {
  for (const Entry &e : entries)
    if (e.standard == standardOp)
      return e.native[unsigned(MathTarget::Weft)];
  return {};
}
void registerElementwisePrinter(TerminalPrinter &p, MathTarget target) {
  StringRef assign = target == MathTarget::Mojo    ? "var $r0 = "
                     : target == MathTarget::BangC ? "float $r0 = "
                                                   : "$r0 = ";
  auto expr = [&](StringRef op, StringRef rhs) {
    p.operations[op.str()] = PrintRule::format(
        (assign + rhs + (target == MathTarget::BangC ? ";" : "")).str());
  };
  expr("arith.negf", "-$0");
  if (target == MathTarget::Triton)
    expr("arith.maximumf",
         "tl.maximum($operands,propagate_nan=tl.PropagateNan.ALL)");
  if (target == MathTarget::CuTile)
    expr("arith.maximumf", "ct.maximum($operands,propagate_nan=True)");
  if (target == MathTarget::Mojo && !p.operations.count("arith.minnumf")) {
    // The installed SIMD rule also handles packed maximums.
    expr("arith.minnumf", "external_call[\"fminf\", Float32]($operands)");
  }
  for (const Entry &e : entries) {
    auto spelling = e.native[unsigned(target)];
    if (spelling.empty())
      continue;
    StringRef op =
        e.opcode == "erfc" ? erfcName(target) : StringRef(e.standard);
    if (op.empty() || p.operations.count(op.str()))
      continue;
    std::string call = spelling.str() + "($operands)";
    if (target == MathTarget::Mojo) {
      // Scalar f32 libm ABI also covers functions outside std.math.
      call = "external_call[\"" + spelling.str() + "\", Float32]($operands)";
      call = "var $r0 = " + call;
    } else if (target == MathTarget::BangC)
      call = "float $r0 = " + call + ";";
    else
      call = "$r0 = " + call;
    p.operations.emplace(op.str(), PrintRule::format(call));
  }
}
} // namespace intentdsl::kir
