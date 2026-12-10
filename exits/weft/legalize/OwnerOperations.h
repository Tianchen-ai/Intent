#pragma once

#include "Arithmetic.h"
#include "../ir/WeftTypes.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/execution/cpu/ir/WeightExp.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using intentdsl::wefthost::formatWeftType;

StringRef floatPredicate(arith::CmpFPredicate p);

struct MemberStore {
  Value vector, scale;
};

std::optional<MemberStore> scaledMemberStore(Operation *op);

struct TaskTerm {
  Value v;
  std::string type;
};

inline Operation *makeOp(OpBuilder &b, Location loc, StringRef name,
                  ValueRange operands = {}, TypeRange types = {},
                  ArrayRef<NamedAttribute> attrs = {},
                  unsigned numRegions = 0) {
  return intentdsl::wefthost::makeTypedWeftTaskOp(b, loc, name, operands, types,
                                                  attrs, numRegions);
}

std::string stripTypeSuffix(Attribute valAttr);
std::optional<int64_t> staticIndexVal(func::FuncOp fn, Value v);
bool isStaticMultipleOf(func::FuncOp fn, Value v, int64_t m);


struct OrderedLowerer {
  Value finiteView;
  TaskTerm minimumPackedTokens;
  func::FuncOp fn;
  Operation &space;
  OpBuilder &b;
  Location loc;
  llvm::DenseMap<Value, SmallVector<int64_t>> axesMap;
  llvm::DenseMap<Value, TaskTerm> values;
  TaskTerm scoreMask, scoreZero;
  llvm::DenseSet<Value> knownTrueConds;
  bool anyTightenedCausalLoop = false;
  bool isRvv = false;

  OrderedLowerer(func::FuncOp fn, Operation &space, OpBuilder &b, Location loc)
      : fn(fn), space(space), b(b), loc(loc) {}

  static std::string scalarType(Type t) {
    if (t.isF64()) return "f64";
    if (t.isIndex())
      return "index";
    if (t.isF32())
      return "f32";
    if (t.isF16())
      return "f16";
    if (t.isBF16())
      return "bf16";
    if (t.isInteger(1))
      return "i1";
    auto integer=cast<IntegerType>(t);
    return std::string(integer.isUnsigned()?"ui":"si")+std::to_string(integer.getWidth());
  }

  static std::string carrierType(Type t) {
    if (t.isSignlessInteger(8)) return "i8";
    if (t.isInteger(32))
      return "i32";
    if (t.isInteger(64) && !t.isUnsignedInteger(64))
      return "i64";
    return scalarType(t);
  }

  int64_t dimOf(Value v, StringRef key, unsigned i) {
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(
        cast<BlockArgument>(v).getArgNumber(), key)[i];
  }

  TaskTerm idx(int64_t n) {
    Value v =
        makeOp(b, loc, "task_const", {}, {b.getIndexType()},
               {b.getNamedAttr("lit", b.getStringAttr(std::to_string(n))),
                b.getNamedAttr("val_type", b.getStringAttr("index"))})
            ->getResult(0);
    return {v, "index"};
  }

  TaskTerm lit(StringRef s, StringRef ty) {
    Value v = makeOp(b, loc, "task_const", {}, {b.getIndexType()},
                     {b.getNamedAttr("lit", b.getStringAttr(s)),
                      b.getNamedAttr("val_type", b.getStringAttr(ty))})
                  ->getResult(0);
    return {v, ty.str()};
  }

  TaskTerm bin(StringRef kind, TaskTerm lhs, TaskTerm rhs, StringRef resTy) {
    Value v = makeOp(b, loc, "task_binary", {lhs.v, rhs.v}, {b.getIndexType()},
                     {b.getNamedAttr("kind", b.getStringAttr(kind)),
                      b.getNamedAttr("lhs_type", b.getStringAttr(lhs.type)),
                      b.getNamedAttr("rhs_type", b.getStringAttr(rhs.type)),
                      b.getNamedAttr("val_type", b.getStringAttr(resTy))})
                  ->getResult(0);
    return {v, resTy.str()};
  }

  TaskTerm cmp(StringRef pred, TaskTerm lhs, TaskTerm rhs, StringRef resTy) {
    Value v = makeOp(b, loc, "task_compare", {lhs.v, rhs.v}, {b.getIndexType()},
                     {b.getNamedAttr("predicate", b.getStringAttr(pred)),
                      b.getNamedAttr("lhs_type", b.getStringAttr(lhs.type)),
                      b.getNamedAttr("rhs_type", b.getStringAttr(rhs.type)),
                      b.getNamedAttr("val_type", b.getStringAttr(resTy))})
                  ->getResult(0);
    return {v, resTy.str()};
  }

  TaskTerm sel(TaskTerm cond, TaskTerm tVal, TaskTerm fVal, StringRef resTy) {
    Value v =
        makeOp(b, loc, "task_select", {cond.v, tVal.v, fVal.v},
               {b.getIndexType()},
               {b.getNamedAttr("cond_type", b.getStringAttr(cond.type)),
                b.getNamedAttr("true_type", b.getStringAttr(tVal.type)),
                b.getNamedAttr("false_type", b.getStringAttr(fVal.type)),
                b.getNamedAttr("val_type", b.getStringAttr(resTy))})
            ->getResult(0);
    return {v, resTy.str()};
  }

  TaskTerm castOp(TaskTerm in, StringRef resTy) {
    if (in.type==resTy) return in;
    Value v = makeOp(b, loc, "task_cast", {in.v}, {b.getIndexType()},
                     {b.getNamedAttr("op_kind", b.getStringAttr("cast")),
                      b.getNamedAttr("in_type", b.getStringAttr(in.type)),
                      b.getNamedAttr("val_type", b.getStringAttr(resTy))})
                  ->getResult(0);
    return {v, resTy.str()};
  }

  TaskTerm unsignedTerm(TaskTerm term, Type original) {
    Type element = getElementTypeOrSelf(original);
    if (element.isInteger(1))
      return term;
    std::string type = "ui" + std::to_string(
        element.isIndex() ? 64 : element.getIntOrFloatBitWidth());
    if (StringRef(term.type).starts_with("!weft_kernel.value<"))
      type = "!weft_kernel.value<" + type + "," +
             StringRef(term.type).split(',').second.str();
    return castOp(term, type);
  }

  std::string vectorType(Value v) {
    if (auto vector = dyn_cast<VectorType>(v.getType()))
      return intentdsl::wefthost::formatWeftType(
          intentdsl::wefthost::memberVectorType(vector));
    auto [base, axis] = *intentdsl::kir::memberAxis(v);
    return "!weft_kernel.value<" +
           scalarType(cast<ShapedType>(v.getType()).getElementType()) + ",[" +
           std::to_string(dimOf(base, "cpu.shape", axis)) + "],[" +
           std::to_string(axesMap.at(base)[axis]) + "]>";
  }

  LogicalResult cloneLocal(Operation &op) {
    SmallVector<int64_t, 3> panelAxes;
    if (auto geometry = op.getAttrOfType<DenseI64ArrayAttr>("cpu.panel_view_axes")) {
      if (!isa<vector::ContractionOp>(op) || geometry.size() != 6)
        return op.emitError("invalid panel view axes");
      for (size_t i = 0; i < geometry.size(); i += 2) {
        int64_t slot = geometry[i], dim = geometry[i + 1];
        if (slot < 0 || unsigned(slot) >= fn.getNumArguments())
          return op.emitError("invalid panel view slot");
        auto view = axesMap.find(fn.getArgument(slot));
        if (view == axesMap.end() || dim < 0 || size_t(dim) >= view->second.size())
          return op.emitError("invalid panel view dimension");
        panelAxes.push_back(view->second[dim]);
      }
    }
    return intentdsl::wefthost::cloneLocal(
        b, op, [&](Value source) { return values.lookup(source).v; },
        [&](Value source, Value target) {
          if (!panelAxes.empty()) {
            auto bridge = target.getDefiningOp<UnrealizedConversionCastOp>();
            bridge.getInputs().front().getDefiningOp()->setAttr(
                "weft_host.panel_axes", b.getDenseI64ArrayAttr(panelAxes));
          }
          values[source] = {
              target, intentdsl::wefthost::formatWeftType(target.getType())};
        });
  }

  TaskTerm sliceView(Value view, ValueRange coords, int member,
                     bool admit, StringRef admitTy = "") {
    SmallVector<Value> indices;
    for (Value coord : coords)
      indices.push_back(values.at(coord).v);
    return sliceViewWithVals(view, indices, member, admit, admitTy);
  }

  TaskTerm newVec(TaskTerm scalar, StringRef vecTy) {
    Value v = makeOp(b, loc, "task_new", {scalar.v}, {b.getIndexType()},
                     {b.getNamedAttr("in_type", b.getStringAttr(scalar.type)),
                      b.getNamedAttr("val_type", b.getStringAttr(vecTy))})
                  ->getResult(0);
    return {v, vecTy.str()};
  }

  TaskTerm unaryOp(StringRef kind, TaskTerm in) {
    Value v = makeOp(b, loc, "task_unary", {in.v}, {b.getIndexType()},
                     {b.getNamedAttr("kind", b.getStringAttr(kind)),
                      b.getNamedAttr("val_type", b.getStringAttr(in.type))})
                  ->getResult(0);
    return {v, in.type};
  }

  TaskTerm lowerExp(Operation &op, TaskTerm input) {
    const bool exp2 = isa<math::Exp2Op>(op);
    TaskTerm output =
        exp2 && isRvv
            ? unaryOp("exp", bin("mul", input, lit("0.693147182", "f32"), input.type))
            : unaryOp(exp2 ? "exp2" : "exp", input);
    if (!getElementTypeOrSelf(op.getResult(0).getType()).isF32() ||
        !compilerinfra::allowsOutputSubnormalFlush(&op))
      return output;
    // The exponent can round up to the smallest normal at the midpoint
    // between that value and the greatest subnormal.
    auto cutoff = lit(exp2 ? "-126.0" : "-87.33654022216796875", "f32");
    StringRef type(input.type);
    auto mask = type.starts_with("!weft_kernel.value<")
                    ? ("!weft_kernel.value<i1," + type.split(',').second).str()
                    : "i1";
    return sel(cmp("lt", input, cutoff, mask), lit("0.0", "f32"), output, output.type);
  }

  Value bridge(Value value, Type type) {
    if (value.getType() == type)
      return value;
    if (auto cast = value.getDefiningOp<UnrealizedConversionCastOp>();
        cast && cast.getInputs().size() == 1 &&
        cast.getInputs().front().getType() == type)
      return cast.getInputs().front();
    return b.create<UnrealizedConversionCastOp>(loc, type, value).getResult(0);
  }

  Type carryType(Value source, Type native) {
    if (auto vector = dyn_cast<VectorType>(source.getType());
        vector && intentdsl::wefthost::memberVectorType(vector) == native)
      return vector;
    return native;
  }

  TaskTerm sliceViewWithVals(Value view, ArrayRef<Value> coordVals,
                             int member, bool admit, StringRef admitTy = "") {
    auto elem = carrierType(cast<MemRefType>(view.getType()).getElementType());
    TaskTerm viewTerm = values.at(view);
    SmallVector<Value> ops{viewTerm.v};
    SmallVector<Attribute> sels;
    if (cast<MemRefType>(view.getType()).getRank() == 0) {
      ops.push_back(idx(0).v);
      sels.push_back(b.getStringAttr("index"));
    }
    for (Value cv : coordVals) {
      ops.push_back(cv);
      sels.push_back(b.getStringAttr("index"));
    }
    std::string extStr, axStr;
    if (member >= 0) {
      sels.insert(sels.begin() + member, b.getStringAttr("all"));
      extStr = std::to_string(dimOf(view, "cpu.shape", member));
      axStr = std::to_string(axesMap.at(view)[member]);
    }
    std::string slTy = "!weft_kernel.slice<!weft_kernel.encoding<\"" + elem +
                       "\",\"dense\",\"dense." + elem + "\",[]>,[" + extStr +
                       "],[" + axStr + "]>";
    std::string outTy = admit ? admitTy.str() : slTy;
    Value res =
        makeOp(b, loc, "task_slice", ops, {b.getIndexType()},
               {b.getNamedAttr("view_type", b.getStringAttr(viewTerm.type)),
                b.getNamedAttr("selectors", b.getArrayAttr(sels)),
                b.getNamedAttr("slice_type", b.getStringAttr(slTy)),
                b.getNamedAttr("val_type", b.getStringAttr(outTy)),
                b.getNamedAttr("admit", b.getBoolAttr(admit))})
            ->getResult(0);
    return {res, outTy};
  }
  LogicalResult lowerRegion(Block &source, Block &target, TypeRange types);
  LogicalResult lowerOp(Operation &op);
};
} // namespace CI_UNIT_NAMESPACE
