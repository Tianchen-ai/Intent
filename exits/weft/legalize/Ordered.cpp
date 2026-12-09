#include "intentdsl/levels/execution/cpu/ir/OwnerCodegen.h"
#include "intentdsl/levels/execution/cpu/ir/HostBuilder.h"
#include "Ordered.h"
#include "Matrix.h"
#include "../ir/WeftTypes.h"
#include "Arithmetic.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerLoops.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/RepeatedScore.h"
#include "intentdsl/levels/execution/cpu/ir/WeightExp.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/JSON.h"
#include <map>
#include <numeric>
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;

TerminalPrinter weftTerminalPrinter();

namespace {
StringRef floatPredicate(arith::CmpFPredicate p) {
  using P=arith::CmpFPredicate;
  switch(p) {
  case P::OEQ:return "eq";
  case P::UNE:return "ne";
  case P::OLT:return "lt";
  case P::OLE:return "le";
  case P::OGT:return "gt";
  case P::OGE:return "ge";
  default:return {};
  }
}
struct MemberStore {
  Value vector, scale;
};

std::optional<MemberStore> scaledMemberStore(Operation *op) {
  if (op->getName().stripDialect() != "slice_write")
    return {};
  auto narrow = op->getOperand(0).getDefiningOp<arith::TruncFOp>();
  if (!narrow || !narrow.getResult().hasOneUse())
    return {};
  auto product = narrow.getIn().getDefiningOp<arith::MulFOp>();
  if (!product || !product.getResult().hasOneUse())
    return {};
  for (unsigned j : {0u, 1u}) {
    auto *def = product->getOperand(j).getDefiningOp();
    if (def && def->getName().stripDialect() == "lane_splat")
      return MemberStore{product->getOperand(1 - j), def->getOperand(0)};
  }
  return {};
}

struct TaskTerm {
  Value v;
  std::string type;
};

Operation *makeOp(OpBuilder &b, Location loc, StringRef name,
                  ValueRange operands = {}, TypeRange types = {},
                  ArrayRef<NamedAttribute> attrs = {},
                  unsigned numRegions = 0) {
  return intentdsl::wefthost::makeTypedWeftTaskOp(b, loc, name, operands, types,
                                                  attrs, numRegions);
}

std::string stripTypeSuffix(Attribute valAttr) {
  std::string s;
  llvm::raw_string_ostream os(s);
  os << valAttr;
  os.flush();
  auto colon = s.rfind(':');
  if (colon != std::string::npos) {
    while (colon > 0 && s[colon - 1] == ' ')
      --colon;
    s.resize(colon);
  }
  return s;
}

std::optional<int64_t> staticIndexVal(func::FuncOp fn, Value v) {
  return intentdsl::cpu::staticCpuIndexVal(fn, v);
}

bool isStaticMultipleOf(func::FuncOp fn, Value v, int64_t m) {
  return intentdsl::cpu::isStaticCpuMultipleOf(fn, v, m);
}

using intentdsl::cpu::readOwnerPrefix;


struct OrderedLowerer {
  Value finiteView;
  TaskTerm minimumPackedTokens;
  func::FuncOp fn;
  Operation &space;
  OpBuilder &b;
  Location loc;
  int64_t batch = 1;
  llvm::DenseMap<Value, SmallVector<int64_t>> axesMap;
  SmallVector<llvm::DenseMap<Value, TaskTerm>, 16> lanes;
  SmallVector<TaskTerm, 16> localBufs;
  TaskTerm true1, ninfS, zeroS, oneS, ln2S, cB64;
  TaskTerm ninfV, ninfM, zeroV, zeroM, zeroO, trueM, trueB;
  TaskTerm scoreMask, scoreZero;
  llvm::DenseSet<Value> knownTrueConds;
  bool anyTightenedCausalLoop = false;
  std::optional<intentdsl::cpu::OrderedValuePanel> separatePanel;
  std::optional<intentdsl::cpu::OrderedDotPanel> separateScores;
  DenseSet<Operation *> stripScoreOperations;
  SmallVector<TaskTerm> scoreRows;
  int64_t projectionTile = 0, projectionWidth = 0, projectionOwnerAxis = 0;
  int64_t scoreDepth = 0;
  int64_t projectionScratchBytes = 0;
  DenseMap<Value,Value> atomicOrigins;
  bool isRvv = false;


  OrderedLowerer(func::FuncOp fn, Operation &space, OpBuilder &b, Location loc,
                 int64_t batch)
      : fn(fn), space(space), b(b), loc(loc), batch(batch) {}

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

  LogicalResult cloneLocal(Operation &op, int64_t lane) {
    return intentdsl::wefthost::cloneLocal(
        b, op, [&](Value source) { return lanes[lane].lookup(source).v; },
        [&](Value source, Value target) {
          lanes[lane][source] = {
              target, intentdsl::wefthost::formatWeftType(target.getType())};
        });
  }

  TaskTerm sliceView(int64_t l, Value view, ValueRange coords, int member,
                     bool admit, StringRef admitTy = "") {
    SmallVector<Value> indices;
    for (Value coord : coords)
      indices.push_back(lanes[l].at(coord).v);
    return sliceViewWithVals(l, view, indices, member, admit, admitTy);
  }

  bool operandsUniform(Operation &op, int64_t first, int64_t count) {
    for (Value v : op.getOperands()) {
      Value v0 = lanes[first].at(v).v;
      for (int64_t l = first + 1; l < first + count; ++l)
        if (lanes[l].at(v).v != v0)
          return false;
    }
    return true;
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

  TaskTerm reduceOp(TaskTerm in, StringRef kind, int64_t axis,
                    StringRef outTy) {
    Value v = makeOp(b, loc, "task_reduce", {in.v}, {b.getIndexType()},
                     {b.getNamedAttr("kind", b.getStringAttr(kind)),
                      b.getNamedAttr("axis", b.getI64IntegerAttr(axis)),
                      b.getNamedAttr("in_type", b.getStringAttr(in.type)),
                      b.getNamedAttr("val_type", b.getStringAttr(outTy))})
                  ->getResult(0);
    return {v, outTy.str()};
  }

  TaskTerm outerContractOp(TaskTerm lhs, TaskTerm rhs, int64_t overAx,
                           StringRef outTy, StringAttr engine = {}) {
    Value v =
        makeOp(
            b, loc, "task_contract", {lhs.v, rhs.v}, {b.getIndexType()},
            {b.getNamedAttr("ci.implementation",
                            engine
                                ? engine
                                : b.getStringAttr("exits/weft::weft-simd-fma")),
             b.getNamedAttr("kind", b.getStringAttr("outer_contract")),
             b.getNamedAttr("over", b.getDenseI64ArrayAttr({overAx})),
             b.getNamedAttr("acc_type", b.getStringAttr("f32")),
             b.getNamedAttr(
                 "engine",
                 b.getStringAttr(engine  ? engine.getValue().split("::").second
                                 : isRvv ? "vector"
                                         : "auto")),
             b.getNamedAttr("allow_subnormal_ftz",
                            b.getBoolAttr(engine && engine.getValue().ends_with(
                                                        "brgemm-bf16"))),
             b.getNamedAttr("in_types",
                            b.getArrayAttr({b.getStringAttr(lhs.type),
                                            b.getStringAttr(rhs.type)})),
             b.getNamedAttr("val_type", b.getStringAttr(outTy))})
            ->getResult(0);
    return {v, outTy.str()};
  }

  TaskTerm contractStrip(TaskTerm lhs, TaskTerm rhs, TaskTerm carry,
                         bool transposeRhs, arith::FastMathFlagsAttr fastmath,
                         StringAttr engine = {}, bool outerProduct = false) {
    auto typeOf = [&](TaskTerm term) {
      return cast<intentdsl::wefthost::WeftType>(
          intentdsl::wefthost::parseWeftType(b.getContext(), term.type));
    };
    auto asVector = [&](TaskTerm value) -> Value {
      auto type = typeOf(value);
      auto vectorType = VectorType::get(type.getDims(), type.getElementType());
      return b.create<UnrealizedConversionCastOp>(loc, vectorType, value.v)
          .getResult(0);
    };
    auto m = b.getAffineDimExpr(0), n = b.getAffineDimExpr(1), k = b.getAffineDimExpr(2);
    auto map = [&](ArrayRef<AffineExpr> results) -> Attribute {
      return AffineMapAttr::get(AffineMap::get(3, 0, results, b.getContext()));
    };
    auto maps = b.getArrayAttr(
        {map({m, k}), transposeRhs ? map({n, k}) : map({k, n}), map({m, n})});
    auto iterator = [&](vector::IteratorType kind) {
      return vector::IteratorTypeAttr::get(b.getContext(), kind);
    };
    auto iterators = b.getArrayAttr({iterator(vector::IteratorType::parallel),
                                     iterator(vector::IteratorType::parallel),
                                     iterator(vector::IteratorType::reduction)});
    Value acc = asVector(carry);
    auto contract = b.create<vector::ContractionOp>(
        loc, acc.getType(), asVector(lhs), asVector(rhs), acc,
        maps, iterators);
    if (engine)
      contract->setAttr("ci.implementation", engine);
    if (fastmath)
      contract->setAttr("fastmath", fastmath);
    if (outerProduct)
      contract->setAttr("weft.outer_product", b.getUnitAttr());
    return {b.create<UnrealizedConversionCastOp>(loc, typeOf(carry),
                                                 contract.getResult()).getResult(0),
            carry.type};
  }

  TaskTerm contractValueStrip(TaskTerm weights, TaskTerm values, TaskTerm carry,
                              arith::AddFOp update, StringAttr engine = {},
                              bool outerProduct = false) {
    if (!engine)
      engine = update->getAttrOfType<StringAttr>("cpu.pv_engine");
    return contractStrip(weights, values, carry, false, update.getFastmathAttr(),
                         engine, outerProduct);
  }

  TaskTerm completeStrips(scf::ForOp loop, int64_t extent, int64_t width) {
    if (staticIndexVal(fn, loop.getUpperBound()) == extent)
      return idx(extent - extent % width);
    auto limit = lanes.front().at(loop.getUpperBound());
    if (isStaticMultipleOf(fn, loop.getUpperBound(), width))
      return limit;
    auto tile = idx(width);
    return bin("mul", bin("div", limit, tile, "index"), tile, "index");
  }
  TaskTerm slice2D(Value view, ValueRange idxCoords, int64_t allAx0,
                   int64_t allAx1) {
    int64_t rank = cast<MemRefType>(view.getType()).getRank();
    auto elem = carrierType(cast<MemRefType>(view.getType()).getElementType());
    TaskTerm viewTerm = lanes[0].at(view);
    SmallVector<Value, 6> ops{viewTerm.v};
    SmallVector<Attribute, 6> sels;
    unsigned cPos = 0;
    for (int64_t ax = 0; ax < rank; ++ax) {
      if (ax == allAx0 || ax == allAx1) {
        sels.push_back(b.getStringAttr("all"));
      } else {
        ops.push_back(lanes[0].at(idxCoords[cPos++]).v);
        sels.push_back(b.getStringAttr("index"));
      }
    }
    int64_t loAx = std::min(allAx0, allAx1), hiAx = std::max(allAx0, allAx1);
    std::string slTy = "!weft_kernel.slice<!weft_kernel.encoding<\"" + elem +
                       "\",\"dense\",\"dense." + elem + "\",[]>,[" +
                       std::to_string(dimOf(view, "cpu.shape", loAx)) + "," +
                       std::to_string(dimOf(view, "cpu.shape", hiAx)) + "],[" +
                       std::to_string(axesMap.at(view)[loAx]) + "," +
                       std::to_string(axesMap.at(view)[hiAx]) + "]>";
    Value res =
        makeOp(b, loc, "task_slice", ops, {b.getIndexType()},
               {b.getNamedAttr("view_type", b.getStringAttr(viewTerm.type)),
                b.getNamedAttr("selectors", b.getArrayAttr(sels)),
                b.getNamedAttr("slice_type", b.getStringAttr(slTy)),
                b.getNamedAttr("val_type", b.getStringAttr(slTy)),
                b.getNamedAttr("admit", b.getBoolAttr(false))})
            ->getResult(0);
    return {res, slTy};
  }

  TaskTerm subview2D(TaskTerm baseSl, Value off0, Value off1, int64_t ext0,
                     int64_t ext1, bool admit, StringRef valTy, Value extent = {}) {
    SmallVector<Value> operands{baseSl.v, off0, off1};
    if (extent)
      operands.push_back(extent);
    Value res =
        makeOp(b, loc, "task_subview", operands,
               {b.getIndexType()},
               {b.getNamedAttr("static_extent", b.getI64IntegerAttr(ext0)),
                b.getNamedAttr("static_extents",
                               b.getDenseI64ArrayAttr({ext0, ext1})),
                b.getNamedAttr("slice_type", b.getStringAttr(baseSl.type)),
                b.getNamedAttr("val_type", b.getStringAttr(valTy)),
                b.getNamedAttr("admit", b.getBoolAttr(admit))})
            ->getResult(0);
    return {res, valTy.str()};
  }

  TaskTerm slice1DAtTok(Value view, ArrayRef<Value> origCoords,
                        int64_t tokCoordPos, Value tokIv, int64_t vecAx,
                        StringRef admitTy) {
    auto elem = carrierType(cast<MemRefType>(view.getType()).getElementType());
    TaskTerm viewTerm = lanes[0].at(view);
    SmallVector<Value, 6> ops{viewTerm.v};
    SmallVector<Attribute, 6> sels;
    for (auto [idx, cVal] : llvm::enumerate(origCoords)) {
      ops.push_back(int64_t(idx) == tokCoordPos ? tokIv : lanes[0].at(cVal).v);
      sels.push_back(b.getStringAttr("index"));
    }
    sels.insert(sels.begin() + vecAx, b.getStringAttr("all"));
    std::string slTy = "!weft_kernel.slice<!weft_kernel.encoding<\"" + elem +
                       "\",\"dense\",\"dense." + elem + "\",[]>,[" +
                       std::to_string(dimOf(view, "cpu.shape", vecAx)) + "],[" +
                       std::to_string(axesMap.at(view)[vecAx]) + "]>";
    Value res =
        makeOp(b, loc, "task_slice", ops, {b.getIndexType()},
               {b.getNamedAttr("view_type", b.getStringAttr(viewTerm.type)),
                b.getNamedAttr("selectors", b.getArrayAttr(sels)),
                b.getNamedAttr("slice_type", b.getStringAttr(slTy)),
                b.getNamedAttr("val_type", b.getStringAttr(admitTy)),
                b.getNamedAttr("admit", b.getBoolAttr(true))})
            ->getResult(0);
    return {res, admitTy.str()};
  }

  std::string panelType(StringRef dtype, ArrayRef<int64_t> dims,
                        ArrayRef<int64_t> ids) {
    auto list = [](ArrayRef<int64_t> a) {
      return llvm::join(
          llvm::map_range(a, [](int64_t i) { return std::to_string(i); }), ",");
    };
    return ("!weft_kernel.value<" + dtype + ",[" + list(dims) + "],[" +
            list(ids) + "]>")
        .str();
  }

  TaskTerm extractRow(TaskTerm source, TaskTerm offset, StringRef ty,
                      bool keepColumns) {
    auto *op =
        makeOp(b, loc, "task_extract", {source.v, offset.v}, {b.getIndexType()},
               {b.getNamedAttr("selector", b.getStringAttr("index")),
                b.getNamedAttr("in_type", b.getStringAttr(source.type)),
                b.getNamedAttr("point_type", b.getStringAttr("index")),
                b.getNamedAttr("val_type", b.getStringAttr(ty))});
    if (keepColumns)
      op->setAttr("keep_columns", b.getUnitAttr());
    return {op->getResult(0), ty.str()};
  }

  TaskTerm stripOffsets(int64_t width, int64_t axis) {
    auto ty = panelType("index", {width}, {axis});
    auto *op = makeOp(b, loc, "task_iota", {}, {b.getIndexType()},
                      {b.getNamedAttr("start", b.getI64IntegerAttr(0)),
                       b.getNamedAttr("end", b.getI64IntegerAttr(width)),
                       b.getNamedAttr("val_type", b.getStringAttr(ty))});
    return castOp({op->getResult(0), ty}, panelType("si64", {width}, {axis}));
  }

  struct ScoreWindowStrip {
    Value peak, record;
    SmallVector<Operation *> pointwise;
  };

  struct OnlineValueStrip {
    Value peak, score, alpha, mass, weight, seen;
    Operation *values;
    arith::AddFOp add;
    int64_t columns;
    SmallVector<Operation *> scores, scale, weights;
  };

  std::optional<OnlineValueStrip> onlineValueStrip(scf::ForOp loop,
                                                   const intentdsl::cpu::OrderedDotPanel &dot) {
    if (!loop->hasAttr("cpu.online_pair") || loop.getNumResults() < 3 ||
        loop.getNumResults() > 4 || !loop.getResult(1).getType().isF32() ||
        !isa<RankedTensorType>(loop.getResult(2).getType()))
      return std::nullopt;
    auto args = loop.getRegionIterArgs();
    auto yield = loop.getBody()->getTerminator()->getOperands();
    auto peak = yield[0].getDefiningOp<arith::MaxNumFOp>();
    auto mass = yield[1].getDefiningOp<arith::AddFOp>();
    auto out = yield[2].getDefiningOp<arith::AddFOp>();
    if (!peak || peak.getLhs() != args[0] || !mass || !out ||
        !intentdsl::kir::hasFastMath(out, arith::FastMathFlags::contract))
      return std::nullopt;
    Value alpha;
    for (auto &op : loop.getBody()->without_terminator())
      if (op.hasAttr("cpu.online_alpha"))
        alpha = op.getResult(0);
    auto scaledMass = mass.getLhs().getDefiningOp<arith::MulFOp>();
    auto scaledOut = out.getLhs().getDefiningOp<arith::MulFOp>();
    auto product = out.getRhs().getDefiningOp<arith::MulFOp>();
    if (!alpha || !scaledMass || scaledMass.getLhs() != args[1] ||
        scaledMass.getRhs() != alpha || !scaledOut || scaledOut.getLhs() != args[2] ||
        !product || !intentdsl::kir::hasFastMath(product, arith::FastMathFlags::contract))
      return std::nullopt;
    auto laneSplat = [](Value v) -> Value {
      auto *op = v.getDefiningOp();
      if (op && op->getName().getStringRef() == "cpu.lane_splat")
        return op->getOperand(0);
      return {};
    };
    if (laneSplat(scaledOut.getRhs()) != alpha)
      return std::nullopt;
    Value weight = laneSplat(product.getLhs()), values = product.getRhs();
    if (!weight) {
      weight = laneSplat(product.getRhs());
      values = product.getLhs();
    }
    if (!weight)
      return std::nullopt;
    if (auto ext = weight.getDefiningOp<arith::ExtFOp>())
      weight = ext.getIn();
    if (auto ext = values.getDefiningOp<arith::ExtFOp>())
      values = ext.getIn();
    auto *read = values.getDefiningOp();
    if (!read || read->getName().getStringRef() != "cpu.slice_read" ||
        !read->hasAttr("cpu.owner_common") || read->getBlock() != loop.getBody() ||
        read->getOperands().drop_front() != dot.key->getOperands().drop_front() ||
        weight.getType() != getElementTypeOrSelf(values.getType()))
      return std::nullopt;
    auto view = read->getOperand(0);
    auto arg = dyn_cast<BlockArgument>(view);
    auto type = dyn_cast<MemRefType>(view.getType());
    auto axis = read->getAttrOfType<IntegerAttr>("axis");
    if (!arg || arg.getOwner() != &fn.front() || !type || !axis)
      return std::nullopt;
    int64_t rank = type.getRank();
    if (rank < 2 || axis.getInt() != rank - 1 ||
        dimOf(view, "cpu.shape", rank - 2) != dot.tokens ||
        dimOf(view, "cpu.strides", rank - 1) != 1)
      return std::nullopt;
    int64_t columns = dimOf(view, "cpu.shape", rank - 1);
    if (columns <= 0 || columns > 4096 / batch)
      return std::nullopt;
    Value seen;
    if (yield.size() == 4) {
      auto joined = yield[3].getDefiningOp<arith::OrIOp>();
      if (!joined || joined.getLhs() != args[3] || !args[3].getType().isInteger(1))
        return std::nullopt;
      seen = joined.getRhs();
    }

    OnlineValueStrip strip{peak, peak.getRhs(), alpha, mass.getRhs(), weight,
                           seen, read, out, columns, {}, {}, {}};
    auto collect = [&](ValueRange roots, ValueRange inputs,
                       SmallVectorImpl<Operation *> &producers) {
      llvm::SmallSetVector<Operation *, 16> ops;
      auto visit = [&](auto &self, Value v) -> bool {
        if (llvm::is_contained(inputs, v) || loop.isDefinedOutsideOfLoop(v))
          return true;
        auto *op = v.getDefiningOp();
        if (!op || !isStripPointwise(op) || !isMemoryEffectFree(op) ||
            op->getBlock() != loop.getBody())
          return false;
        if (!ops.contains(op)) {
          if (!llvm::all_of(op->getOperands(), [&](Value v) { return self(self, v); }))
            return false;
          ops.insert(op);
        }
        return true;
      };
      if (!llvm::all_of(roots, [&](Value v) { return visit(visit, v); }))
        return false;
      llvm::append_range(producers, ops);
      return true;
    };
    SmallVector<Value, 2> scoreInputs{dot.dot->getResult(0), loop.getInductionVar()};
    SmallVector<Value> weights{strip.mass, strip.weight};
    if (strip.seen)
      weights.push_back(strip.seen);
    if (!collect(strip.score, scoreInputs, strip.scores) ||
        !collect(strip.alpha, ValueRange{strip.peak, args[0]}, strip.scale) ||
        !collect(weights, ValueRange{dot.dot->getResult(0), loop.getInductionVar(),
                                     strip.peak}, strip.weights))
      return std::nullopt;
    return strip;
  }

  std::optional<ScoreWindowStrip> scoreWindowStrip(scf::ForOp loop,
                                                   Value product) {
    if (localBufs.empty())
      return std::nullopt;
    SmallVector<Operation *> combines;
    Value peak = matchReduction(loop.getRegionIterArgs(), 0, combines);
    if (!peak || combines.size() != 1 || !isa<arith::MaxNumFOp>(combines.front()) ||
        (!loop->hasAttr("kir.reassociate") &&
         !intentdsl::kir::hasFastMath(combines.front(), arith::FastMathFlags::reassoc)))
      return std::nullopt;
    auto seed = loop.getInitArgs()[0].getDefiningOp<arith::ConstantFloatOp>();
    if (!seed || !seed.value().isInfinity() || !seed.value().isNegative())
      return std::nullopt;
    auto slots = space.getAttrOfType<IntegerAttr>("cpu.batch_score_window");
    auto hi = intentdsl::cpu::maxStaticCpuIndexVal(fn, loop.getUpperBound());
    if (!slots || !hi || *hi > slots.getInt())
      return std::nullopt;
    Value record;
    for (auto &op : loop.getBody()->without_terminator()) {
      if (stripScoreOperations.contains(&op) || isMemoryEffectFree(&op))
        continue;
      auto guard = dyn_cast<scf::IfOp>(&op);
      if (!guard || !guard->hasAttr("cpu.window_guard") || record ||
          !guard.getElseRegion().empty() ||
          !llvm::hasSingleElement(guard.thenBlock()->without_terminator()))
        return std::nullopt;
      auto &store = guard.thenBlock()->front();
      if (store.getName().getStringRef() != "cpu.buffer_store")
        return std::nullopt;
      auto sub = store.getOperand(2).getDefiningOp<arith::SubIOp>();
      if (store.getOperand(2) != loop.getInductionVar() &&
          (!sub || sub.getLhs() != loop.getInductionVar() ||
           staticIndexVal(fn, sub.getRhs()) != 0))
        return std::nullopt;
      record = store.getOperand(0);
    }
    if (!record)
      return std::nullopt;

    llvm::SmallSetVector<Operation *, 16> pointwise;
    auto collect = [&](auto &self, Value v) -> bool {
      if (v == product || v == loop.getInductionVar() || loop.isDefinedOutsideOfLoop(v))
        return true;
      auto *op = v.getDefiningOp();
      if (!op || !isStripPointwise(op) || !isMemoryEffectFree(op))
        return false;
      if (pointwise.contains(op))
        return true;
      if (!llvm::all_of(op->getOperands(), [&](Value x) { return self(self, x); }))
        return false;
      pointwise.insert(op);
      return true;
    };
    if (!collect(collect, peak) || !collect(collect, record) ||
        loop.isDefinedOutsideOfLoop(peak) || loop.isDefinedOutsideOfLoop(record))
      return std::nullopt;
    return ScoreWindowStrip{peak, record, {pointwise.begin(), pointwise.end()}};
  }

  TaskTerm outputOffsets(int64_t row, int64_t columns, int64_t offset,
                               int64_t width, int64_t axis) {
    auto positions = stripOffsets(width, axis);
    return bin("add", positions,
               lit(std::to_string(row * columns + offset), "si64"), positions.type);
  }

  TaskTerm outputOffsets(int64_t row, int64_t columns, TaskTerm offset,
                               int64_t width, int64_t axis) {
    auto positions = outputOffsets(row, columns, 0, width, axis);
    return bin("add", positions, castOp(offset, "si64"), positions.type);
  }

  void storeOutput(Value storage, TaskTerm positions, TaskTerm value,
                         int64_t width, int64_t axis) {
    auto mask = newVec(lit("true", "i1"), panelType("i1", {width}, {axis}));
    makeOp(b, loc, "task_ptr_store", {storage, positions.v, mask.v, value.v},
           {}, {b.getNamedAttr("ptr_type", b.getStringAttr("!weft_kernel.pointer<f32>")),
                b.getNamedAttr("val_type", b.getStringAttr(value.type))});
  }

  TaskTerm loadOutput(Value storage, TaskTerm positions,
                            int64_t width, int64_t axis) {
    auto type = panelType("f32", {width}, {axis});
    auto mask = newVec(lit("true", "i1"), panelType("i1", {width}, {axis}));
    auto zeros = newVec(lit("0.0", "f32"), type);
    auto *load = makeOp(
        b, loc, "task_ptr_load", {storage, positions.v, mask.v, zeros.v},
        {b.getIndexType()},
        {b.getNamedAttr("ptr_type", b.getStringAttr("!weft_kernel.pointer<f32>")),
         b.getNamedAttr("val_type", b.getStringAttr(type))});
    return {load->getResult(0), type};
  }

  // Strip-mine the score dot while preserving the author's pointwise fold.
  LogicalResult lowerSeparateScores(scf::ForOp loop) {
    auto &p = *separateScores;
    BackwardSliceOptions options;
    options.filter = [&](Operation *op) { return op->getBlock() == loop.getBody(); };
    llvm::SetVector<Operation *> dependencies;
    getBackwardSlice(p.dot, &dependencies, options);
    stripScoreOperations.clear();
    stripScoreOperations.insert(p.dot);
    for (Operation &op : llvm::reverse(loop.getBody()->without_terminator()))
      if (dependencies.contains(&op) &&
          llvm::all_of(op.getUsers(), [&](Operation *user) {
            return stripScoreOperations.contains(user);
          }))
        stripScoreOperations.insert(&op);
    auto ranks = [&](Operation *read) {
      return cast<MemRefType>(read->getOperand(0).getType()).getRank();
    };
    auto panelSlice = [&](Operation *read) {
      Value view = read->getOperand(0);
      return slice2D(view, read->getOperands().drop_front().drop_back(),
                     ranks(read) - 2, ranks(read) - 1);
    };
    auto panel = [&](TaskTerm slice, TaskTerm row, TaskTerm depth,
                     int64_t rows, int64_t columns) {
      auto type = cast<intentdsl::wefthost::WeftType>(slice.v.getType());
      auto ty = panelType(scalarType(p.element), {rows, columns}, type.getAxes());
      return subview2D(slice, row.v, depth.v, rows, columns, true, ty);
    };
    auto query = panelSlice(p.query), key = panelSlice(p.key);
    auto firstOwner = lanes[0].at(p.query->getOperands().back());
    int64_t T = projectionTile;
    auto keyAxes = ArrayRef(axesMap.at(p.key->getOperand(0))).take_back(2);
    auto ty = panelType("f32", {batch, T}, {projectionOwnerAxis, keyAxes[0]});
    auto rowTy = panelType("f32", {T}, {keyAxes[0]});
    auto zero = idx(0), one = idx(1), tile = idx(T);
    auto engine = p.dot->getAttrOfType<StringAttr>("cpu.panel_engine");
    auto flags = p.dot->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
    auto product = p.dot->getOperand(0).getDefiningOp<arith::MulFOp>();
    // Widened FP16 multiplies are exact in FP32. The other input formats
    // require the contraction permission established at the score dot.
    bool vectorOuterProduct = !engine && product &&
        (p.element.isF16() ||
         (p.element.isBF16()
              ? intentdsl::kir::permitsBf16Dot(p.dot) &&
                    intentdsl::kir::permitsBf16Dot(product)
              : intentdsl::kir::hasFastMath(
                    product, arith::FastMathFlags::contract) ||
                    fn->getAttrOfType<StringAttr>("kir.fp_contract") == "on"));
    int64_t depthTile = vectorOuterProduct && scoreDepth
                            ? scoreDepth : std::gcd(T, p.depth);
    TaskTerm q;
    if (!vectorOuterProduct || depthTile == p.depth)
      q = panel(query, firstOwner, zero, batch, p.depth);
    auto begin = lanes.front().at(loop.getLowerBound());
    auto limit = lanes.front().at(loop.getUpperBound());
    bool fromZero = staticIndexVal(fn, loop.getLowerBound()) == 0;
    auto end = fromZero ? completeStrips(loop, p.tokens, T) : begin;
    if (!fromZero) {
      auto count = bin("max", bin("sub", limit, begin, "index"), zero, "index");
      auto full = bin("mul", bin("div", count, tile, "index"), tile, "index");
      end = bin("add", begin, full, "index");
    }
    auto window = loop.getNumResults() == 1
                      ? scoreWindowStrip(loop, p.dot->getResult(0)) : std::nullopt;
    auto online = onlineValueStrip(loop, p);
    Value outputStorage;
    int64_t outputAxis = 0;
    auto geometry = space.getAttrOfType<DictionaryAttr>("cpu.vector_panel");
    if (online && geometry && geometry.contains("buffer_values")) {
      int64_t columns = online->columns;
      outputAxis = axesMap.at(online->values->getOperand(0)).back();
      auto pointer = intentdsl::wefthost::WeftType::getPointer(b.getContext(), b.getF32Type());
      outputStorage = b.create<intentdsl::wefthost::TaskLocalAllocOp>(
          loc, pointer, b.getI64IntegerAttr(batch * columns), b.getI64IntegerAttr(64));
      for (int64_t l = 0; l < batch; ++l)
        storeOutput(outputStorage,
                          outputOffsets(l, columns, 0, columns, outputAxis),
                          lanes[l].at(loop.getInitArgs()[2]), columns, outputAxis);
    }
    SmallVector<Value> args{begin.v, end.v, tile.v};
    SmallVector<Attribute> types;
    for (auto &lane : lanes) {
      for (auto [i, init] : llvm::enumerate(loop.getInitArgs())) {
        if (outputStorage && i == 2)
          continue;
        auto term = lane.at(init);
        args.push_back(term.v);
        types.push_back(b.getStringAttr(term.type));
      }
    }
    SmallVector<Type> resultTypes(types.size(), b.getIndexType());
    auto attrs = b.getArrayAttr(types);
    auto *outer = makeOp(b, loc, "task_for", args, resultTypes,
                         {b.getNamedAttr("iter_types", attrs)}, 1);
    {
      OpBuilder::InsertionGuard guard(b);
      auto &bb = outer->getRegion(0).emplaceBlock();
      TaskTerm start{bb.addArgument(b.getIndexType(), loc), "index"};
      b.setInsertionPointToStart(&bb);
      auto acc = newVec(lit("0.0", "f32"), ty);
      TaskTerm scores;
      if (vectorOuterProduct && depthTile < p.depth) {
        auto scoreTypes = b.getArrayAttr({b.getStringAttr(ty)});
        SmallVector<Value> inputs{zero.v, idx(p.depth).v, idx(depthTile).v, acc.v};
        auto *partials = makeOp(b, loc, "task_for", inputs, {b.getIndexType()},
                                {b.getNamedAttr("iter_types", scoreTypes)}, 1);
        {
          OpBuilder::InsertionGuard depthGuard(b);
          auto &body = partials->getRegion(0).emplaceBlock();
          TaskTerm depth{body.addArgument(b.getIndexType(), loc), "index"};
          TaskTerm accum{body.addArgument(b.getIndexType(), loc), ty};
          b.setInsertionPointToStart(&body);
          auto queries = panel(query, firstOwner, depth, batch, depthTile);
          auto keys = panel(key, start, depth, T, depthTile);
          auto partial = contractStrip(queries, keys, accum, true, flags, {}, true);
          makeOp(b, loc, "task_yield", {partial.v}, {},
                 {b.getNamedAttr("val_types", scoreTypes)});
        }
        scores = {partials->getResult(0), ty};
      } else {
        auto keys = panel(key, start, zero, T, p.depth);
        scores = contractStrip(q, keys, acc, true, flags, engine, vectorOuterProduct);
      }
      SmallVector<Value> prior;
      for (int64_t l = 0; l < batch; ++l)
        for (unsigned i = 0; i < loop.getNumResults(); ++i)
          prior.push_back(outputStorage && i == 2
                              ? Value()
                              : bb.addArgument(b.getIndexType(), loc));
      for (int64_t l = 0; l < batch; ++l) {
        scoreRows.push_back(extractRow(scores, idx(l), rowTy, true));
      }
      SmallVector<Value> next;
      if (online) {
        if (failed(lowerOnlineValueStrip(loop, *online, p.dot->getResult(0),
                                         start, keyAxes[0], prior, next,
                                         outputStorage)))
          return failure();
        if (outputStorage)
          llvm::erase(next, Value());
      } else if (window) {
        auto offsets = stripOffsets(T, keyAxes[0]);
        auto tokens = bin("add", castOp(start, "si64"), offsets, offsets.type);
        auto mask = newVec(scoreMask, panelType("i1", {T}, {keyAxes[0]}));
        for (int64_t l = 0; l < batch; ++l) {
          auto terms = lowerStripPointwise(window->pointwise,
              {{loop.getInductionVar(), tokens}, {p.dot->getResult(0), scoreRows[l]}},
              T, keyAxes[0], l);
          makeOp(b, loc, "task_ptr_store",
                 {localBufs[l].v, tokens.v, mask.v, terms.at(window->record).v},
                 {}, {b.getNamedAttr("ptr_type", b.getStringAttr(localBufs[l].type)),
                      b.getNamedAttr("val_type", b.getStringAttr(rowTy))});
          auto maximum = reduceOp(terms.at(window->peak), "max", 0, "f32");
          next.push_back(bin("max", {prior[l], "f32"}, maximum, "f32").v);
        }
      } else {
        args = {zero.v, tile.v, one.v};
        llvm::append_range(args, prior);
        auto *inner = makeOp(b, loc, "task_for", args, resultTypes,
                             {b.getNamedAttr("iter_types", attrs)}, 1);
        next.append(inner->result_begin(), inner->result_end());
        OpBuilder::InsertionGuard g(b);
        auto &body = inner->getRegion(0).emplaceBlock();
        TaskTerm offset{body.addArgument(b.getIndexType(), loc), "index"};
        b.setInsertionPointToStart(&body);
        auto iv = bin("add", start, offset, "index");
        for (int64_t l = 0; l < batch; ++l) {
          lanes[l][loop.getInductionVar()] = iv;
          for (auto [j, arg] : llvm::enumerate(loop.getRegionIterArgs()))
            lanes[l][arg] = {body.addArgument(b.getIndexType(), loc),
                             cast<StringAttr>(types[l * loop.getNumResults() + j]).str()};
          lanes[l][p.dot->getResult(0)] =
              extractRow(scoreRows[l], offset, "f32", false);
        }
        if (failed(lowerBlock(*loop.getBody(), batch, 0)))
          return failure();
      }
      scoreRows.clear();
      makeOp(b, loc, "task_yield", next, {},
             {b.getNamedAttr("val_types", attrs)});
    }
    unsigned carry = 0;
    for (int64_t l = 0; l < batch; ++l) {
      SmallVector<Value> partial;
      for (auto [j, result] : llvm::enumerate(loop.getResults())) {
        TaskTerm term;
        if (outputStorage && j == 2) {
          int64_t columns = online->columns;
          term = loadOutput(outputStorage,
                                 outputOffsets(l, columns, 0, columns, outputAxis),
                                 columns, outputAxis);
        } else {
          term = {outer->getResult(carry), cast<StringAttr>(types[carry]).str()};
          ++carry;
        }
        lanes[l][result] = term;
        partial.push_back(term.v);
      }
      if (!fromZero || !isStaticMultipleOf(fn, loop.getUpperBound(), T)) {
        intentdsl::cpu::FoldRemainder tail{end.v, limit.v, partial};
        if (failed(lowerOp(*loop, 1, l, &tail)))
          return failure();
      }
    }
    return success();
  }

  static bool isStripPointwise(Operation *op) {
    if (auto cmp = dyn_cast<arith::CmpIOp>(op))
      return !arith::stringifyCmpIPredicate(cmp.getPredicate()).starts_with("u");
    return isa<arith::ConstantOp, arith::AddIOp, arith::SubIOp, arith::AndIOp,
               arith::OrIOp, arith::AddFOp, arith::SubFOp, arith::MulFOp,
               arith::DivFOp, arith::ExtFOp, arith::TruncFOp, arith::SelectOp,
               arith::CmpFOp, arith::IndexCastOp, arith::SIToFPOp,
               math::ExpOp, math::Exp2Op>(op) ||
           op->getName().getStringRef() == "cpu.buffer_load";
  }

  // Evaluate one owner's pointwise expressions over the complete token strip.
  // The retained score window proves the vector load is in bounds.
  DenseMap<Value, TaskTerm>
  lowerStripPointwise(ArrayRef<Operation *> producers, DenseMap<Value, TaskTerm> terms,
                      int64_t width, int64_t axis, int64_t lane,
                      ValueRange outputs = {}) {
    auto vector = [&](Type type) {
      return panelType(type.isIndex() ? "si64" : scalarType(type), {width}, {axis});
    };
    auto splat = [&](Value value) -> TaskTerm {
      auto [entry, inserted] = terms.try_emplace(value);
      if (inserted) {
        auto scalar = lanes[lane].at(value);
        if (value.getType().isIndex())
          scalar = castOp(scalar, "si64");
        entry->second = newVec(scalar, vector(value.getType()));
      }
      return entry->second;
    };
    for (auto *op : producers) {
      auto result = op->getResult(0);
      if (terms.contains(result))
        continue;
      std::string type = vector(result.getType());
      auto val = [&](unsigned i) { return splat(op->getOperand(i)); };
      TaskTerm term;
      if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        auto ty = constant.getType();
        TaskTerm scalar = ty.isIndex()
                              ? lit(stripTypeSuffix(constant.getValue()), "si64")
                              : lit(stripTypeSuffix(constant.getValue()), scalarType(ty));
        term = newVec(scalar, type);
      } else if (op->getName().getStringRef() == "cpu.buffer_load") {
        auto mask = newVec(scoreMask, vector(b.getI1Type()));
        auto zeros = newVec(scoreZero, type);
        auto *load = makeOp(
            b, loc, "task_ptr_load", {localBufs[lane].v, val(1).v, mask.v, zeros.v},
            {b.getIndexType()},
            {b.getNamedAttr("ptr_type", b.getStringAttr("!weft_kernel.pointer<f32>")),
             b.getNamedAttr("val_type", b.getStringAttr(type))});
        term = {load->getResult(0), type};
      } else if (auto test = dyn_cast<arith::CmpIOp>(op)) {
        auto pred = arith::stringifyCmpIPredicate(test.getPredicate());
        pred.consume_front("s");
        term = cmp(pred, val(0), val(1), type);
      } else if (auto test = dyn_cast<arith::CmpFOp>(op)) {
        term = cmp(floatPredicate(test.getPredicate()), val(0), val(1), type);
      } else if (isa<arith::SelectOp>(op)) {
        term = sel(val(0), val(1), val(2), type);
      } else if (isa<arith::ExtFOp, arith::TruncFOp, arith::IndexCastOp,
                     arith::SIToFPOp>(op)) {
        term = castOp(val(0), type);
      } else if (isa<math::ExpOp, math::Exp2Op>(op)) {
        term = lowerExp(*op, val(0));
      } else {
        auto kind = llvm::TypeSwitch<Operation *, StringRef>(op)
                        .Case<arith::AddFOp, arith::AddIOp>([](auto) { return "add"; })
                        .Case<arith::SubFOp, arith::SubIOp>([](auto) { return "sub"; })
                        .Case<arith::MulFOp>([](auto) { return "mul"; })
                        .Case<arith::DivFOp>([](auto) { return "div"; })
                        .Case<arith::AndIOp>([](auto) { return "and"; })
                        .Case<arith::OrIOp>([](auto) { return "or"; })
                        .Default([](auto) -> StringRef {
                          llvm_unreachable("non-pointwise strip producer");
                        });
        term = lowerBinary(*this, *op, kind, val(0), val(1), type);
      }
      terms[result] = term;
    }
    for (Value output : outputs)
      splat(output);
    return terms;
  }

  LogicalResult lowerOnlineValueStrip(scf::ForOp loop, const OnlineValueStrip &strip,
                                      Value dot, TaskTerm start, int64_t token,
                                      ArrayRef<Value> prior, SmallVectorImpl<Value> &next,
                                      Value outputStorage) {
    using namespace intentdsl::wefthost;
    auto view = strip.values->getOperand(0);
    int64_t rank = cast<MemRefType>(view.getType()).getRank();
    int64_t column = axesMap.at(view).back(), owner = projectionOwnerAxis;
    int64_t tokens = projectionTile, columns = strip.columns;
    int64_t width = projectionWidth > 0 && columns % projectionWidth == 0
                        ? projectionWidth : columns;
    auto element = scalarType(strip.weight.getType());
    auto weightTy = panelType(element, {batch, tokens}, {owner, token});
    auto outputTy = panelType("f32", {batch, width}, {owner, column});
    auto valueTy = panelType(element, {tokens, width}, {token, column});
    auto rowTy = panelType("f32", {width}, {column});
    auto packedValueTy = panelType("f32", {tokens, width}, {token, column});
    // A complete strip has no row or column fringe. Its widened V panel and
    // the buffered numerator share the task's private cache.
    int64_t outputBytes = outputStorage ? batch * columns * sizeof(float) : 0;
    bool packValues = element == "f16" &&
        outputBytes + tokens * width * int64_t(sizeof(uint16_t) + sizeof(float)) <=
            projectionScratchBytes;
    auto slice = slice2D(view, strip.values->getOperands().drop_front().drop_back(),
                         rank - 2, rank - 1);
    auto weights = newVec(lit("0.0", element), weightTy);
    auto offsets = stripOffsets(tokens, token);
    auto points = bin("add", castOp(start, "si64"), offsets, offsets.type);
    auto insert = [&](TaskTerm panel, TaskTerm row, int64_t index) {
      Value result = b.create<TaskUpdateOp>(loc, panel.v.getType(), panel.v, row.v,
                                             idx(index).v, b.getUnitAttr());
      return TaskTerm{result, panel.type};
    };

    auto args = loop.getRegionIterArgs();
    SmallVector<TaskTerm> alphas, scaledRows;
    for (int64_t lane = 0; lane < batch; ++lane) {
      auto &terms = lanes[lane];
      for (auto [i, arg] : llvm::enumerate(args))
        terms[arg] = {prior[lane * args.size() + i], terms.at(loop.getInitArgs()[i]).type};
      auto inputs = [&] {
        return DenseMap<Value, TaskTerm>{{dot, scoreRows[lane]},
                                         {loop.getInductionVar(), points}};
      };
      auto scores = lowerStripPointwise(strip.scores, inputs(), tokens, token, lane);
      auto peak = reduceOp(scores.at(strip.score), "max", 0, "f32");
      terms[strip.peak] = bin("max", terms.at(args[0]), peak, "f32");
      for (Operation *op : strip.scale)
        if (failed(lowerOp(*op, 1, lane)))
          return failure();
      auto alpha = terms.at(strip.alpha);
      alphas.push_back(alpha);
      SmallVector<Value, 3> outputs{strip.mass, strip.weight};
      if (strip.seen)
        outputs.push_back(strip.seen);
      auto weighted = lowerStripPointwise(strip.weights, std::move(scores), tokens, token, lane,
                                          outputs);
      // The prior numerator is scaled once. The weights in the contraction
      // all use this strip's final center, and preserve the author's cast.
      if (!outputStorage)
        scaledRows.push_back(bin("mul", terms.at(args[2]), alpha, terms.at(args[2]).type));
      weights = insert(weights, weighted.at(strip.weight), lane);
      auto mass = bin("mul", terms.at(args[1]), alpha, "f32");
      auto add = reduceOp(weighted.at(strip.mass), "add", 0, "f32");
      next.append({terms.at(strip.peak).v, bin("add", mass, add, "f32").v, Value()});
      if (strip.seen) {
        auto bits = castOp(weighted.at(strip.seen), panelType("ui8", {tokens}, {token}));
        auto any = reduceOp(bits, "max", 0, "ui8");
        auto seen = cmp("ne", any, lit("0", "ui8"), "i1");
        next.push_back(bin("or", terms.at(args[3]), seen, "i1").v);
      }
    }
    int64_t tiles = columns / width;
    auto rowTilesTy = panelType("f32", {tiles, width}, {token, column});
    auto reshape = [&](TaskTerm input, StringRef type, ArrayRef<int64_t> order) {
      auto *op = makeOp(b, loc, "task_reshape", {input.v}, {b.getIndexType()},
                        {b.getNamedAttr("order", b.getDenseI64ArrayAttr(order)),
                         b.getNamedAttr("val_type", b.getStringAttr(type))});
      return TaskTerm{op->getResult(0), type.str()};
    };
    SmallVector<TaskTerm> rows = scaledRows;
    if (tiles > 1)
      for (auto &row : rows) {
        auto type = cast<WeftType>(parseWeftType(b.getContext(), row.type));
        row = reshape(row, rowTilesTy, type.getAxes());
      }
    if (packValues)
      weights = castOp(weights, panelType("f32", {batch, tokens}, {owner, token}));
    auto applyTile = [&](TaskTerm firstColumn, int64_t tile) {
      auto output = newVec(lit("0.0", "f32"), outputTy);
      for (int64_t lane = 0; lane < batch; ++lane) {
        TaskTerm row;
        if (outputStorage) {
          auto positions = outputOffsets(lane, columns, firstColumn, width, column);
          row = loadOutput(outputStorage, positions, width, column);
          row = bin("mul", row, alphas[lane], row.type);
        } else {
          row = tiles == 1 ? rows[lane] : extractRow(rows[lane], idx(tile), rowTy, true);
        }
        output = insert(output, row, lane);
      }
      auto values = subview2D(slice, start.v, firstColumn.v, tokens, width, true, valueTy);
      if (packValues) {
        auto scratchTy = b.getStringAttr("!weft_kernel.pointer<f32>");
        auto scratch = makeOp(
            b, loc, "task_local_alloc", {}, {b.getIndexType()},
            {b.getNamedAttr("elements", b.getI64IntegerAttr(tokens * width)),
             b.getNamedAttr("alignment", b.getI64IntegerAttr(64)),
             b.getNamedAttr("ptr_type", scratchTy)})->getResult(0);
        auto rows = stripOffsets(tokens, token);
        auto rowOffsets = bin("mul", rows, lit(std::to_string(width), "si64"), rows.type);
        auto offsets = bin("add", rowOffsets, stripOffsets(width, column),
                           panelType("si64", {tokens, width}, {token, column}));
        auto mask = newVec(lit("true", "i1"), panelType("i1", {tokens, width}, {token, column}));
        auto zeros = newVec(lit("0.0", "f32"), packedValueTy);
        auto attrs = SmallVector<NamedAttribute>{
            b.getNamedAttr("ptr_type", scratchTy),
            b.getNamedAttr("val_type", b.getStringAttr(packedValueTy))};
        auto wide = castOp(values, packedValueTy);
        makeOp(b, loc, "task_ptr_store", {scratch, offsets.v, mask.v, wide.v}, {}, attrs);
        auto *load = makeOp(b, loc, "task_ptr_load", {scratch, offsets.v, mask.v, zeros.v},
                            {b.getIndexType()}, attrs);
        values = {load->getResult(0), packedValueTy};
      }
      auto partial = contractValueStrip(weights, values, output, strip.add, {}, true);
      for (int64_t lane = 0; lane < batch; ++lane) {
        auto row = extractRow(partial, idx(lane), rowTy, true);
        if (outputStorage)
          storeOutput(outputStorage,
                            outputOffsets(lane, columns, firstColumn, width, column),
                            row, width, column);
        else
          rows[lane] = tiles == 1 ? row : insert(rows[lane], row, tile);
      }
    };
    if (outputStorage) {
      // Keep the weights outside the Dv loop so the native contraction can
      // share their packed storage across all value panels of this strip.
      auto *columnLoop = makeOp(
          b, loc, "task_for", {idx(0).v, idx(columns).v, idx(width).v}, {},
          {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
      auto &body = columnLoop->getRegion(0).emplaceBlock();
      auto firstColumn = body.addArgument(b.getIndexType(), loc);
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&body);
      applyTile({firstColumn, "index"}, 0);
      makeOp(b, loc, "task_yield");
    } else {
      for (int64_t tile = 0; tile < tiles; ++tile)
        applyTile(idx(tile * width), tile);
    }
    for (auto [lane, row] : llvm::enumerate(rows)) {
      auto &type = scaledRows[lane].type;
      next[lane * args.size() + 2] =
          (row.type == type ? row : reshape(row, type, tiles == 1
                                                        ? ArrayRef<int64_t>{column}
                                                        : ArrayRef<int64_t>{token, column})).v;
    }
    return success();
  }

  // Fill a strip with the authored weight expression. An independent FP32
  // mass carry uses the source weight value, before the PV input is narrowed.
  LogicalResult lowerValueStrips(scf::ForOp loop) {
    const auto &p = *separatePanel;
    const bool withMass = !p.separate;
    arith::AddFOp massAdd;
    Value massTerm;
    if (withMass) {
      massAdd = loop.getBody()->getTerminator()->getOperand(0)
                    .getDefiningOp<arith::AddFOp>();
      auto carry = loop.getRegionIterArgs().front();
      if (massAdd && massAdd.getLhs() == carry)
        massTerm = massAdd.getRhs();
      else if (massAdd && massAdd.getRhs() == carry)
        massTerm = massAdd.getLhs();
      if (!massTerm)
        return loop.emitError("PV strip requires an independent mass sum");
    }
    llvm::SmallSetVector<Operation *, 16> producers;
    auto collect = [&](auto &self, Value value) -> void {
      auto *op = value.getDefiningOp();
      if (!op || op->getBlock() != loop.getBody() || producers.contains(op))
        return;
      for (Value operand : op->getOperands())
        self(self, operand);
      producers.insert(op);
    };
    collect(collect, p.weight);
    if (withMass)
      collect(collect, massTerm);
    bool simd = !isRvv && !localBufs.empty() &&
                producers.contains(p.weight.getDefiningOp()) &&
                (!withMass || producers.contains(massTerm.getDefiningOp())) &&
                (!withMass || intentdsl::kir::hasFastMath(
                                  massAdd, arith::FastMathFlags::reassoc)) &&
                llvm::all_of(producers, isStripPointwise);
    auto view = p.read->getOperand(0);
    const auto &axes = axesMap.at(view);
    int64_t token = axes[axes.size() - 2], column = axes.back(),
            owner = projectionOwnerAxis;
    int64_t T = projectionTile, N = p.columns;
    auto panel = [&](StringRef dtype) {
      return panelType(dtype, {batch, T}, {owner, token});
    };
    auto accTy = panelType("f32", {batch, N}, {owner, column});
    auto rowsTy = panelType("si64", {batch}, {owner});
    auto colTy = panelType("f32", {N}, {column});
    auto ramp = [&](int64_t len, int64_t axis) {
      return stripOffsets(len, axis);
    };
    auto offsets = bin(
        "add",
        bin("mul", ramp(batch, owner), lit(std::to_string(T), "si64"), rowsTy),
        ramp(T, token), panel("si64"));
    auto scratchTy = b.getStringAttr("!weft_kernel.pointer<f32>");
    Value scratch;
    if (!simd)
      scratch = makeOp(b, loc, "task_local_alloc", {}, {b.getIndexType()},
                       {b.getNamedAttr("elements", b.getI64IntegerAttr(batch * T)),
                        b.getNamedAttr("alignment", b.getI64IntegerAttr(64)),
                        b.getNamedAttr("ptr_type", scratchTy)})->getResult(0);
    auto zero = idx(0), tile = idx(T);
    auto slice = slice2D(view, p.read->getOperands().drop_front().drop_back(),
                         axes.size() - 2, axes.size() - 1);
    SmallVector<Attribute> massTypes(withMass ? batch : 0, b.getStringAttr("f32"));
    auto fullTokens = completeStrips(loop, p.tokens, T);
    // Bound the projection of a conjunctive token mask over the owner group.
    // A panel outside any conjunct has zero weights for positive normal divisors.
    SmallVector<std::pair<arith::CmpIPredicate, TaskTerm>> limits;
    TaskTerm positiveMass;
    auto div = p.weight.getDefiningOp<arith::DivFOp>();
    auto masked = div ? div.getLhs().getDefiningOp<arith::SelectOp>() : arith::SelectOp{};
    if (!withMass && masked && loop.isDefinedOutsideOfLoop(div.getRhs()) &&
        matchPattern(masked.getFalseValue(), m_PosZeroFloat())) {
      using Pred = arith::CmpIPredicate;
      SmallVector<Value> conjuncts{masked.getCondition()};
      while (!conjuncts.empty()) {
        Value pred = conjuncts.pop_back_val();
        if (auto both = pred.getDefiningOp<arith::AndIOp>()) {
          llvm::append_range(conjuncts, both->getOperands());
          continue;
        }
        auto test = pred.getDefiningOp<arith::CmpIOp>();
        if (!test || test.getLhs() != loop.getInductionVar() ||
            !loop.isDefinedOutsideOfLoop(test.getRhs()))
          continue;
        auto relation = test.getPredicate();
        bool upper = relation == Pred::sle || relation == Pred::slt;
        if (!upper && relation != Pred::sge && relation != Pred::sgt) continue;
        TaskTerm bound;
        for (auto &lane : lanes) {
          auto v = castOp(lane.at(test.getRhs()), "si64");
          bound = bound.v ? sel(cmp(upper ? "gt" : "lt", bound, v, "i1"),
                                bound, v, "si64") : v;
        }
        limits.emplace_back(relation, bound);
      }
      if (!limits.empty()) {
        auto minNormal = lit("0x00800000", "f32");
        for (auto &lane : lanes) {
          auto valid = cmp("ge", lane.at(div.getRhs()), minNormal, "i1");
          positiveMass = positiveMass.v ? bin("and", positiveMass, valid, "i1") : valid;
        }
      }
    }
    auto element = scalarType(cast<MemRefType>(view.getType()).getElementType());
    auto rhsTy = panelType(element, {T, N}, {token, column});
    auto one = idx(1);
    auto update = cast<arith::AddFOp>(p.add);
    int64_t width = projectionWidth;
    bool outerProduct = !p.add->hasAttr("cpu.pv_engine") &&
                        intentdsl::kir::hasFastMath(update, arith::FastMathFlags::contract);
    bool tiledOutput = limits.empty() && outerProduct &&
                       width > 0 && width < N && N % width == 0 &&
                       N <= projectionScratchBytes / (batch * int64_t(sizeof(float)));
    Value outputStorage;
    SmallVector<Attribute> carryTypes;
    SmallVector<Value> outerArgs{zero.v, fullTokens.v, tile.v};
    if (tiledOutput) {
      outputStorage =
          makeOp(b, loc, "task_local_alloc", {}, {b.getIndexType()},
                 {b.getNamedAttr("elements", b.getI64IntegerAttr(batch * N)),
                  b.getNamedAttr("alignment", b.getI64IntegerAttr(64)),
                  b.getNamedAttr("ptr_type", scratchTy)})
              ->getResult(0);
      auto positions = ramp(N, column);
      auto rowZeros = newVec(scoreZero, colTy);
      auto *initialize = makeOp(b, loc, "task_for", {zero.v, idx(batch).v, one.v},
                                 {}, {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
      OpBuilder::InsertionGuard initGuard(b);
      auto &body = initialize->getRegion(0).emplaceBlock();
      Value row = body.addArgument(b.getIndexType(), loc);
      b.setInsertionPointToStart(&body);
      auto base = bin("mul", castOp({row, "index"}, "si64"),
                      lit(std::to_string(N), "si64"), "si64");
      storeOutput(outputStorage, bin("add", base, positions, positions.type),
                  rowZeros, N, column);
      makeOp(b, loc, "task_yield");
    } else {
      carryTypes.push_back(b.getStringAttr(accTy));
      outerArgs.push_back(newVec(scoreZero, accTy).v);
    }
    llvm::append_range(carryTypes, massTypes);
    auto types = b.getArrayAttr(carryTypes);
    if (withMass)
      for (auto &lane : lanes)
        outerArgs.push_back(lane.at(loop.getInitArgs().front()).v);
    SmallVector<Type> massResults(massTypes.size(), b.getIndexType());
    SmallVector<Type> results(carryTypes.size(), b.getIndexType());
    auto *outer = makeOp(b, loc, "task_for", outerArgs, results,
                         {b.getNamedAttr("iter_types", types)}, 1);
    {
      OpBuilder::InsertionGuard outerGuard(b);
      auto &bb = outer->getRegion(0).emplaceBlock();
      TaskTerm start{bb.addArgument(b.getIndexType(), loc), "index"};
      TaskTerm prior, rhs;
      if (!tiledOutput)
        prior = {bb.addArgument(b.getIndexType(), loc), accTy};
      SmallVector<Value> innerArgs{zero.v, tile.v, one.v};
      for (auto type : massResults)
        innerArgs.push_back(bb.addArgument(type, loc));
      b.setInsertionPointToStart(&bb);
      if (!tiledOutput)
        rhs = subview2D(slice, start.v, zero.v, T, N, true, rhsTy);
      Operation *skip = nullptr;
      if (!limits.empty()) {
        TaskTerm outside;
        auto first = castOp(start, "si64");
        auto last = bin("add", first, lit(std::to_string(T - 1), "si64"), "si64");
        for (auto &[rel, bound] : limits) {
          using Pred = arith::CmpIPredicate;
          bool upper = rel == Pred::sle || rel == Pred::slt;
          auto part = cmp(rel == Pred::sle ? "gt" : rel == Pred::slt ? "ge" :
                          rel == Pred::sge ? "lt" : "le", upper ? first : last, bound, "i1");
          outside = outside.v ? bin("or", outside, part, "i1") : part;
        }
        auto empty = bin("and", outside, positiveMass, "i1");
        skip = makeOp(b, loc, "task_if", {empty.v}, {b.getIndexType()},
                      {b.getNamedAttr("res_types", types)}, 2);
        b.setInsertionPointToEnd(&skip->getRegion(0).emplaceBlock());
        // Zero times a non-finite value is observable in its output column.
        // The zero-weight contribution is identical for every owner.
        auto f32Tile = panelType("f32", {T, N}, {token, column});
        auto zeroProducts = bin("mul", scoreZero, castOp(rhs, f32Tile), f32Tile);
        auto contribution = reduceOp(zeroProducts, "add", 0, colTy);
        auto next = bin("add", prior, contribution, accTy);
        makeOp(b, loc, "task_yield", {next.v}, {}, {b.getNamedAttr("val_types", types)});
        b.setInsertionPointToEnd(&skip->getRegion(1).emplaceBlock());
      }
      SmallVector<Value> sums;
      TaskTerm weights;
      if (simd) {
        weights = newVec(lit("0.0", element), panel(element));
        auto offsetsInRow = ramp(T, token);
        auto tokens = bin("add", castOp(start, "si64"), offsetsInRow, offsetsInRow.type);
        auto rowType = panelType(element, {T}, {token});
        for (int64_t l = 0; l < batch; ++l) {
          auto values = lowerStripPointwise(producers.getArrayRef(),
                                            {{loop.getInductionVar(), tokens}},
                                            T, token, l);
          auto value = castOp(values.at(p.weight), rowType);
          weights.v = b.create<intentdsl::wefthost::TaskUpdateOp>(
              loc, weights.v.getType(), weights.v, value.v, idx(l).v, b.getUnitAttr());
          if (withMass) {
            auto total = reduceOp(values.at(massTerm), "add", 0, "f32");
            auto next = bin("add", {innerArgs[3 + l], "f32"}, total, "f32");
            next.v.getDefiningOp()->setAttr("fastmath", massAdd.getFastmathAttr());
            sums.push_back(next.v);
          }
        }
      } else {
        auto *inner = makeOp(b, loc, "task_for", innerArgs, massResults,
                           {b.getNamedAttr("iter_types", b.getArrayAttr(massTypes))}, 1);
        sums.append(inner->result_begin(), inner->result_end());
        auto &body = inner->getRegion(0).emplaceBlock();
        TaskTerm offset{body.addArgument(b.getIndexType(), loc), "index"};
        SmallVector<Value> massCarries;
        for (auto type : massResults)
          massCarries.push_back(body.addArgument(type, loc));
        b.setInsertionPointToStart(&body);
        auto iv = bin("add", start, offset, "index");
        for (auto &m : lanes)
          m[loop.getInductionVar()] = iv;
        for (Operation *op : producers)
          if (failed(lowerOp(*op, batch, 0)))
            return failure();
        for (int64_t l = 0; l < batch; ++l) {
          auto addr = castOp(bin("add", offset, idx(l * T), "index"), "si64");
          makeOp(b, loc, "task_ptr_store",
                 {scratch, addr.v, scoreMask.v, lanes[l].at(p.weight).v}, {},
                 {b.getNamedAttr("ptr_type", scratchTy),
                  b.getNamedAttr("val_type", b.getStringAttr("f32"))});
        }
        if (withMass)
          for (int64_t l = 0; l < batch; ++l) {
            auto sum = bin("add", {massCarries[l], "f32"}, lanes[l].at(massTerm), "f32");
            sum.v.getDefiningOp()->setAttr("fastmath", massAdd.getFastmathAttr());
            massCarries[l] = sum.v;
          }
        makeOp(b, loc, "task_yield", massCarries, {},
               {b.getNamedAttr("val_types", b.getArrayAttr(massTypes))});
        b.setInsertionPointAfter(inner);
        auto mask = newVec(scoreMask, panel("i1"));
        auto zeros = newVec(scoreZero, panel("f32"));
        auto *read = makeOp(
            b, loc, "task_ptr_load", {scratch, offsets.v, mask.v, zeros.v},
            {b.getIndexType()},
            {b.getNamedAttr("ptr_type", scratchTy),
             b.getNamedAttr("val_type", b.getStringAttr(panel("f32")))});
        weights = castOp({read->getResult(0), panel("f32")}, panel(element));
      }
      SmallVector<Value> outputs;
      if (tiledOutput) {
        auto outputTile = panelType("f32", {batch, width}, {owner, column});
        auto valueTile = panelType(element, {T, width}, {token, column});
        auto rowTile = panelType("f32", {width}, {column});
        auto *columns = makeOp(b, loc, "task_for", {zero.v, idx(N).v, idx(width).v},
                                {}, {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
        OpBuilder::InsertionGuard columnGuard(b);
        auto &body = columns->getRegion(0).emplaceBlock();
        TaskTerm col{body.addArgument(b.getIndexType(), loc), "index"};
        b.setInsertionPointToStart(&body);
        auto output = newVec(scoreZero, outputTile);
        for (int64_t row = 0; row < batch; ++row) {
          auto offsets = outputOffsets(row, N, col, width, column);
          auto value = loadOutput(outputStorage, offsets, width, column);
          output.v = b.create<intentdsl::wefthost::TaskUpdateOp>(
              loc, output.v.getType(), output.v, value.v, idx(row).v, b.getUnitAttr());
        }
        auto values = subview2D(slice, start.v, col.v, T, width, true, valueTile);
        auto partial = contractValueStrip(weights, values, output, update, {}, true);
        for (int64_t row = 0; row < batch; ++row)
          storeOutput(outputStorage,
                      outputOffsets(row, N, col, width, column),
                      extractRow(partial, idx(row), rowTile, true), width, column);
        makeOp(b, loc, "task_yield");
      } else {
        outputs.push_back(
            contractValueStrip(weights, rhs, prior, update, {}, outerProduct && width == N).v);
      }
      llvm::append_range(outputs, sums);
      makeOp(b, loc, "task_yield", outputs, {},
             {b.getNamedAttr("val_types", types)});
      if (skip) {
        b.setInsertionPointAfter(skip);
        makeOp(b, loc, "task_yield", skip->getResults(), {},
               {b.getNamedAttr("val_types", types)});
      }
    }
    for (int64_t l = 0; l < batch; ++l) {
      TaskTerm row;
      if (tiledOutput) {
        row = loadOutput(outputStorage, outputOffsets(l, N, 0, N, column), N, column);
      } else {
        row = extractRow({outer->getResult(0), accTy}, idx(l), colTy, true);
      }
      lanes[l][loop.getResults().back()] = row;
      SmallVector<Value> initial;
      if (withMass) {
        Value mass = outer->getResult(l + !tiledOutput);
        lanes[l][loop.getResult(0)] = {mass, "f32"};
        initial.push_back(mass);
      }
      initial.push_back(row.v);
      if (!isStaticMultipleOf(fn, loop.getUpperBound(), T)) {
        intentdsl::cpu::FoldRemainder tail{
            fullTokens.v, lanes[l].at(loop.getUpperBound()).v, std::move(initial)};
        if (failed(lowerOp(*loop, 1, l, &tail)))
          return failure();
      }
    }
    return success();
  }

  LogicalResult lowerSingleOpInBlock(Operation &op, int64_t activeLanes,
                                     int64_t laneStart) {
    return lowerOp(op, activeLanes, laneStart);
  }

  LogicalResult lowerBlock(Block &body, int64_t activeLanes, int64_t laneStart) {
    auto narrowed = [](Operation *o) {
      return isa<arith::TruncFOp>(o) && o->hasOneUse() &&
             (*o->getUsers().begin())->hasAttr("weft_host.member_store");
    };
    auto multiplied = [&](Operation *o) {
      return isa<arith::MulFOp>(o) && o->hasOneUse() &&
             narrowed(*o->getUsers().begin());
    };

    for (auto &op : body) {
      if ((!scoreRows.empty() && stripScoreOperations.contains(&op)) || narrowed(&op) ||
          multiplied(&op) || op.hasAttr("cpu.task_setup"))
        continue;
      if (failed(lowerOp(op, activeLanes, laneStart)))
        return failure();
    }
    return success();
  }

  TaskTerm sliceViewWithVals(int64_t l, Value view, ArrayRef<Value> coordVals,
                             int member, bool admit, StringRef admitTy = "") {
    auto elem = carrierType(cast<MemRefType>(view.getType()).getElementType());
    TaskTerm viewTerm = lanes[l].at(view);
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

  struct IndexMath {
    OrderedLowerer &l;
    TaskTerm index(int64_t v) { return l.idx(v); }
    TaskTerm add(TaskTerm a, TaskTerm b) { return l.bin("add", a, b, "index"); }
    TaskTerm sub(TaskTerm a, TaskTerm b) { return l.bin("sub", a, b, "index"); }
    TaskTerm mul(TaskTerm a, TaskTerm b) { return l.bin("mul", a, b, "index"); }
    TaskTerm div(TaskTerm a, TaskTerm b) { return l.bin("div", a, b, "index"); }
    TaskTerm select(TaskTerm c, TaskTerm a, TaskTerm b) {
      return l.sel(c, a, b, "index");
    }
    TaskTerm min(TaskTerm a, TaskTerm b) {
      return select(l.cmp("lt", a, b, "i1"), a, b);
    }
    TaskTerm max(TaskTerm a, TaskTerm b) {
      return select(l.cmp("gt", a, b, "i1"), a, b);
    }
    TaskTerm tileProduct(TaskTerm a, TaskTerm step, int64_t) {
      return mul(a, step);
    }
    TaskTerm high;
    TaskTerm upper(int64_t) { return high; }
    TaskTerm clamp(TaskTerm a, TaskTerm zero, int64_t extent) {
      a = select(l.cmp("lt", a, zero, "i1"), zero, a);
      high = index(extent);
      return select(l.cmp("gt", a, high, "i1"), high, a);
    }
  };

  bool regionIsLaneUniform(Operation &root, int64_t laneStart,
                           int64_t activeLanes) {
    return activeLanes > 1 &&
           intentdsl::cpu::uniformOwnerInputs(root, [&](Value v) {
             if (!lanes[laneStart].count(v))
               return false;
             for (int64_t i = laneStart + 1; i < laneStart + activeLanes; ++i)
               if (!lanes[i].count(v) ||
                   lanes[i].at(v).v != lanes[laneStart].at(v).v)
                 return false;
             return true;
           });
  }

  LogicalResult lowerOp(Operation &op, int64_t activeLanes, int64_t laneStart,
                        const intentdsl::cpu::FoldRemainder *fringe = nullptr) {
    StringRef name = op.getName().getStringRef();
    StringRef kind = op.getName().stripDialect();
    if (kind == "end" || name == "cpu.local_buffer" || isa<memref::AllocaOp>(op))
      return success();
    auto load = dyn_cast<memref::LoadOp>(op);
    auto store = dyn_cast<memref::StoreOp>(op);
    Value shared = load ? load.getMemref() : store ? store.getMemref() : Value();
    if (!shared || !intentdsl::cpu::isTaskPrivateBuffer(shared))
      shared = {};
    Value storage = shared ? shared : intentdsl::kir::privateStorage(op);
    if (storage) {
      bool read = load || name == "cpu.buffer_load";
      Type ty = cast<MemRefType>(storage.getType()).getElementType();
      auto elem = scalarType(ty);
      bool emitOnce = read && shared && operandsUniform(op, laneStart, activeLanes);
      for (int64_t l = laneStart; l < laneStart + activeLanes; ++l) {
        if (emitOnce && l != laneStart) {
          lanes[l][op.getResult(0)] = lanes[laneStart].at(op.getResult(0));
          continue;
        }
        auto ptr = lanes[l].at(storage);
        auto offset = castOp(lanes[l].at(op.getOperands().back()), "si64");
        if (!shared && batch > 1) {
          offset = bin("mul", offset, lit(std::to_string(batch), "si64"), "si64");
          if (l)
            offset = bin("add", offset, lit(std::to_string(l), "si64"), "si64");
        }
        auto mask = lit("true", "i1");
        auto data = read ? lit(isa<FloatType>(ty) ? "0.0" : "0", elem)
                         : lanes[l].at(op.getOperand(0));
        auto *access = makeOp(b, loc, read ? "task_ptr_load" : "task_ptr_store",
                              {ptr.v, offset.v, mask.v, data.v},
                              read ? TypeRange{b.getIndexType()} : TypeRange{},
                              {b.getNamedAttr("ptr_type", b.getStringAttr(ptr.type)),
                               b.getNamedAttr("val_type", b.getStringAttr(elem))});
        if (read)
          lanes[l][op.getResult(0)] = {access->getResult(0), elem};
      }
      return success();
    }
    if (name == "cpu.all_finite") {
      if (finiteView != op.getOperand(0) || !minimumPackedTokens.v)
        return op.emitError("missing packed finiteness bound");
      auto finite = cmp("eq", minimumPackedTokens, idx(0), "i1");
      for (int64_t l = laneStart; l < laneStart + activeLanes; ++l)
        lanes[l][op.getResult(0)] = finite;
      return success();
    }

    if (name == "scf.yield") {
      SmallVector<Value> yVals;
      SmallVector<Attribute> yTys;
      for (int64_t l = laneStart; l < laneStart + activeLanes; ++l) {
        for (Value v : op.getOperands()) {
          TaskTerm t = lanes[l].at(v);
          yVals.push_back(t.v);
          yTys.push_back(b.getStringAttr(t.type));
        }
      }
      makeOp(b, loc, "task_yield", yVals, {},
             {b.getNamedAttr("val_types", b.getArrayAttr(yTys))});
      return success();
    }

    if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      struct Frame {
        SmallVector<Attribute> types;
        Operation *loop;
      };
      return intentdsl::cpu::lowerOwnerWhile(
          loop, b, laneStart, activeLanes,
          [&](ValueRange initial, int64_t lane) {
            Frame f;
            SmallVector<Value> init;
            for (auto v : initial) {
              auto term = lanes[lane].at(v);
              init.push_back(term.v);
              f.types.push_back(b.getStringAttr(term.type));
            }
            SmallVector<Type> tokens(init.size(), b.getIndexType());
            f.loop = makeOp(
                b, loc, "task_while", init, tokens,
                {b.getNamedAttr("iter_types", b.getArrayAttr(f.types))}, 1);
            return f;
          },
          [&](Frame &f) -> Block & {
            return f.loop->getRegion(0).emplaceBlock();
          },
          [&](Frame &f, int64_t lane, size_t i, Value arg) {
            lanes[lane][arg] = {
                b.getInsertionBlock()->addArgument(b.getIndexType(), loc),
                cast<StringAttr>(f.types[i]).str()};
          },
          [&](Frame &, Block &source, int64_t lane) {
            return lowerBlock(source, 1, lane);
          },
          [&](Frame &f, int64_t lane, size_t i, Value result) {
            lanes[lane][result] = {f.loop->getResult(i),
                                   cast<StringAttr>(f.types[i]).str()};
          });
    }
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (!fringe && separateScores && activeLanes == batch &&
            loop == separateScores->dot->getParentOp() &&
            operandsUniform(op, laneStart, activeLanes))
          return lowerSeparateScores(loop);
        if (!fringe && separatePanel && activeLanes == batch &&
            separatePanel->add->getBlock() == loop.getBody())
          return lowerValueStrips(loop);
        if (!fringe && regionIsLaneUniform(op, laneStart, activeLanes)) {
          if (failed(lowerOp(op, 1, laneStart)))
            return failure();
          for (int64_t l = laneStart + 1; l < laneStart + activeLanes; ++l)
            for (Value r : loop.getResults())
              lanes[l][r] = lanes[laneStart].at(r);
          return success();
        }
        TaskTerm lbTerm = lanes[laneStart].at(loop.getLowerBound());
        TaskTerm ubTerm = lanes[laneStart].at(loop.getUpperBound());
        if (fringe) {
          lbTerm.v = fringe->lower;
          ubTerm.v = fringe->upper;
        }
        Value lb = lbTerm.v;
        Value ub = ubTerm.v;
        Value st = lanes[laneStart].at(loop.getStep()).v;

        Value simplifiedCmp;
        if (auto tight = readOwnerPrefix(loop)) {
          anyTightenedCausalLoop = true;
          bool ok = tight->canClamp && lanes[laneStart].count(tight->boundVal);
          if (ok) {
            Value b0 = lanes[laneStart].at(tight->boundVal).v;
            for (int64_t l = laneStart + 1; l < laneStart + activeLanes; ++l)
              if (!lanes[l].count(tight->boundVal) ||
                  lanes[l].at(tight->boundVal).v != b0)
                ok = false;
          }
          if (ok) {
            TaskTerm lb64 = castOp(lbTerm, "si64");
            TaskTerm ub64 = castOp(ubTerm, "si64");
            TaskTerm lim64 = castOp(lanes[laneStart].at(tight->boundVal), "si64");
            if (tight->inclusive)
              lim64 = bin("add", lim64, lit("1", "si64"), "si64");
            TaskTerm clampedLo =
                sel(cmp("gt", lim64, lb64, "i1"), lim64, lb64, "si64");
            TaskTerm clampedUb =
                sel(cmp("lt", clampedLo, ub64, "i1"), clampedLo, ub64, "si64");
            ub = castOp(clampedUb, "index").v;
            simplifiedCmp = tight->cmpResult;
            knownTrueConds.insert(simplifiedCmp);
          }
        }

        SmallVector<Value> forOps{lb, ub, st};
        SmallVector<Attribute> iterTys;
        SmallVector<Type> resTypes;
        for (int64_t l = laneStart; l < laneStart + activeLanes; ++l) {
          for (auto [index, init] : llvm::enumerate(loop.getInitArgs())) {
            TaskTerm t = lanes[l].at(init);
            forOps.push_back(fringe ? fringe->initial[index] : t.v);
            iterTys.push_back(b.getStringAttr(t.type));
            resTypes.push_back(b.getIndexType());
          }
        }
        Operation *forOp =
            makeOp(b, loc, "task_for", forOps, resTypes,
                   {b.getNamedAttr("iter_types", b.getArrayAttr(iterTys))}, 1);
        Block &fBb = forOp->getRegion(0).emplaceBlock();
        Value iv = fBb.addArgument(b.getIndexType(), loc);
        for (int64_t l = laneStart; l < laneStart + activeLanes; ++l) {
          lanes[l][loop.getInductionVar()] = {iv, "index"};
          for (auto [init, arg] :
               llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs())) {
            std::string ty = lanes[l].at(init).type;
            lanes[l][arg] = {fBb.addArgument(b.getIndexType(), loc), ty};
          }
        }
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToEnd(&fBb);
        LogicalResult bodyRes = lowerBlock(*loop.getBody(), activeLanes, laneStart);
        if (simplifiedCmp)
          knownTrueConds.erase(simplifiedCmp);
        if (failed(bodyRes))
          return failure();
        if (fBb.empty() ||
            fBb.back().getName().getStringRef() != "weft_host.task_yield") {
          makeOp(b, loc, "task_yield", {}, {},
                 {b.getNamedAttr("val_types", b.getArrayAttr({}))});
        }
        unsigned idxRes = 0;
        for (int64_t l = laneStart; l < laneStart + activeLanes; ++l) {
          for (auto [init, ret] :
               llvm::zip(loop.getInitArgs(), loop.getResults())) {
            lanes[l][ret] = {forOp->getResult(idxRes++),
                             lanes[l].at(init).type};
          }
        }
        return success();
      }

      if (auto branch = dyn_cast<scf::IfOp>(op)) {
        if (regionIsLaneUniform(op, laneStart, activeLanes)) {
          if (failed(lowerOp(op, 1, laneStart)))
            return failure();
          for (int64_t l = laneStart + 1; l < laneStart + activeLanes; ++l)
            for (Value r : branch.getResults())
              lanes[l][r] = lanes[laneStart].at(r);
          return success();
        }
        auto emitThen = [&]() -> LogicalResult {
          auto yieldOp = branch.thenYield();
          yieldOp->remove();
          LogicalResult st =
              lowerBlock(*branch.thenBlock(), activeLanes, laneStart);
          branch.thenBlock()->push_back(yieldOp);
          if (failed(st))
            return failure();
          for (int64_t l = laneStart; l < laneStart + activeLanes; ++l) {
            for (auto [ret, yVal] :
                 llvm::zip(branch.getResults(), yieldOp.getOperands())) {
              lanes[l][ret] = lanes[l].at(yVal);
            }
          }
          return success();
        };
        if (knownTrueConds.contains(branch.getCondition()))
          return emitThen();
        scf::ForOp windowFold;
        if (branch->hasAttr("cpu.window_guard"))
          windowFold = branch->getParentOfType<scf::ForOp>();
        else if (branch->hasAttr("cpu.window_branch"))
          windowFold = intentdsl::cpu::returnedScoreFold(branch.thenYield());
        if (windowFold) {
          auto slots = space.getAttrOfType<IntegerAttr>("cpu.batch_score_window");
          auto lo = staticIndexVal(fn, windowFold.getLowerBound());
          auto hi = intentdsl::cpu::maxStaticCpuIndexVal(fn, windowFold.getUpperBound());
          if (slots && lo && hi && *lo >= 0 &&
              (*hi <= *lo || *hi - *lo <= slots.getInt()))
            return emitThen();
        }
        bool sharedCond = activeLanes > 1;
        Value c0 = lanes[laneStart].at(branch.getCondition()).v;
        for (int64_t l = laneStart + 1; l < laneStart + activeLanes; ++l)
          if (lanes[l].at(branch.getCondition()).v != c0)
            sharedCond = false;

        auto emitIfGroup = [&](int64_t grpStart,
                               int64_t grpCount) -> LogicalResult {
          SmallVector<Attribute> resTys;
          SmallVector<Type> outTypes;
          SmallVector<std::string> resTyStrs;
          for (int64_t l = grpStart; l < grpStart + grpCount; ++l) {
            for (Value r : branch.getResults()) {
              std::string ty = isa<RankedTensorType>(r.getType())
                                   ? vectorType(r)
                                   : scalarType(r.getType());
              resTys.push_back(b.getStringAttr(ty));
              resTyStrs.push_back(ty);
              outTypes.push_back(b.getIndexType());
            }
          }
          Value condVal = lanes[grpStart].at(branch.getCondition()).v;
          Operation *ifOp =
              makeOp(b, loc, "task_if", {condVal}, outTypes,
                     {b.getNamedAttr("res_types", b.getArrayAttr(resTys))}, 2);
          Block &thenBb = ifOp->getRegion(0).emplaceBlock();
          {
            OpBuilder::InsertionGuard g(b);
            b.setInsertionPointToEnd(&thenBb);
            if (failed(lowerBlock(*branch.thenBlock(), grpCount, grpStart)))
              return failure();
            if (thenBb.empty() || thenBb.back().getName().getStringRef() !=
                                      "weft_host.task_yield") {
              makeOp(b, loc, "task_yield", {}, {},
                     {b.getNamedAttr("val_types", b.getArrayAttr({}))});
            }
          }
          if (!branch.getElseRegion().empty()) {
            Block &elseBb = ifOp->getRegion(1).emplaceBlock();
            OpBuilder::InsertionGuard g(b);
            b.setInsertionPointToEnd(&elseBb);
            if (failed(lowerBlock(*branch.elseBlock(), grpCount, grpStart)))
              return failure();
            if (elseBb.empty() || elseBb.back().getName().getStringRef() !=
                                      "weft_host.task_yield") {
              makeOp(b, loc, "task_yield", {}, {},
                     {b.getNamedAttr("val_types", b.getArrayAttr({}))});
            }
          }
          unsigned idxRes = 0;
          for (int64_t l = grpStart; l < grpStart + grpCount; ++l) {
            for (Value r : branch.getResults()) {
              unsigned representative = idxRes;
              if (grpCount > 1 && !branch.getElseRegion().empty()) {
                auto thenValues = thenBb.back().getOperands();
                auto elseValues = ifOp->getRegion(1).front().back().getOperands();
                unsigned first = idxRes % branch.getNumResults();
                if (thenValues[first] == thenValues[idxRes] &&
                    elseValues[first] == elseValues[idxRes])
                  representative = first;
              }
              lanes[l][r] = {ifOp->getResult(representative), resTyStrs[idxRes]};
              ++idxRes;
            }
          }
          return success();
        };

        if (sharedCond) {
          if (failed(emitIfGroup(laneStart, activeLanes)))
            return failure();
        } else {
          for (int64_t l = laneStart; l < laneStart + activeLanes; ++l)
            if (failed(emitIfGroup(l, 1)))
              return failure();
        }
        return success();
      }

      if (name == "cpu.buffer_store") {
        for (int64_t l = laneStart; l < laneStart + activeLanes; ++l) {
          TaskTerm val = lanes[l].at(op.getOperand(0));
          TaskTerm off = castOp(lanes[l].at(op.getOperand(2)), "si64");
          makeOp(b, loc, "task_ptr_store",
                 {localBufs[l].v, off.v, scoreMask.v, val.v}, {},
                 {b.getNamedAttr("ptr_type",
                                 b.getStringAttr("!weft_kernel.pointer<f32>")),
                  b.getNamedAttr("val_type", b.getStringAttr("f32"))});
        }
        return success();
      }

      if (name == "cpu.buffer_load") {
        for (int64_t l = laneStart; l < laneStart + activeLanes; ++l) {
          TaskTerm off = castOp(lanes[l].at(op.getOperand(1)), "si64");
          Value ld =
              makeOp(b, loc, "task_ptr_load",
                     {localBufs[l].v, off.v, scoreMask.v, scoreZero.v},
                     {b.getIndexType()},
                     {b.getNamedAttr("ptr_type", b.getStringAttr(
                                                     "!weft_kernel.pointer<f32>")),
                      b.getNamedAttr("val_type", b.getStringAttr("f32"))})
                  ->getResult(0);
          lanes[l][op.getResult(0)] = {ld, "f32"};
        }
        return success();
      }

      if (kind == "slice_write") {
        for (int64_t l = laneStart; l < laneStart + activeLanes; ++l) {
          if (op.hasAttr("weft_host.member_store")) {
            auto plan = *scaledMemberStore(&op);
            TaskTerm lo = idx(0);
            TaskTerm hi = idx(
                intentdsl::kir::memberExtent(fn, plan.vector, "cpu.shape"));
            TaskTerm st = idx(1);
            Operation *fOp =
                makeOp(b, loc, "task_for", {lo.v, hi.v, st.v}, {},
                       {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
            Block &fBb = fOp->getRegion(0).emplaceBlock();
            Value iv = fBb.addArgument(b.getIndexType(), loc);
            {
              OpBuilder::InsertionGuard g(b);
              b.setInsertionPointToEnd(&fBb);
              TaskTerm vecT = lanes[l].at(plan.vector);
              Value ex =
                  makeOp(b, loc, "task_extract", {vecT.v, iv},
                         {b.getIndexType()},
                         {b.getNamedAttr("selector", b.getStringAttr("index")),
                          b.getNamedAttr("in_type", b.getStringAttr(vecT.type)),
                          b.getNamedAttr("point_type", b.getStringAttr("index")),
                          b.getNamedAttr("val_type", b.getStringAttr("f32"))})
                      ->getResult(0);
              TaskTerm scaled =
                  bin("mul", {ex, "f32"}, lanes[l].at(plan.scale), "f32");
              Value base = op.getOperand(1);
              std::string dstTy =
                  scalarType(cast<MemRefType>(base.getType()).getElementType());
              TaskTerm dst = castOp(scaled, dstTy);
              int64_t slotAx = op.getAttrOfType<IntegerAttr>("axis").getInt();
              SmallVector<Value> slOps{lanes[l].at(base).v};
              for (Value c : op.getOperands().drop_front(2))
                slOps.push_back(lanes[l].at(c).v);
              slOps.insert(slOps.begin() + 1 + slotAx, iv);
              std::string enc = carrierType(
                  cast<MemRefType>(base.getType()).getElementType());
              SmallVector<Attribute> sels(slOps.size() - 1,
                                          b.getStringAttr("index"));
              std::string slTy =
                  "!weft_kernel.slice<!weft_kernel.encoding<\"" + enc +
                  "\",\"dense\",\"dense." + enc + "\",[]>,[],[]>";
              Value addr =
                  makeOp(
                      b, loc, "task_slice", slOps, {b.getIndexType()},
                      {b.getNamedAttr("view_type",
                                      b.getStringAttr(lanes[l].at(base).type)),
                       b.getNamedAttr("selectors", b.getArrayAttr(sels)),
                       b.getNamedAttr("slice_type", b.getStringAttr(slTy)),
                       b.getNamedAttr("val_type", b.getStringAttr(slTy)),
                       b.getNamedAttr("admit", b.getBoolAttr(false))})
                      ->getResult(0);
              makeOp(b, loc, "task_commit", {dst.v, addr}, {},
                     {b.getNamedAttr("val_type", b.getStringAttr(dst.type)),
                      b.getNamedAttr("slice_type", b.getStringAttr(slTy))});
              makeOp(b, loc, "task_yield", {}, {},
                     {b.getNamedAttr("val_types", b.getArrayAttr({}))});
            }
            continue;
          }
          TaskTerm val = lanes[l].at(op.getOperand(0));
          TaskTerm sl = sliceView(
              l, op.getOperand(1), op.getOperands().drop_front(2),
              op.getAttrOfType<IntegerAttr>("axis").getInt(), false);
          makeOp(b, loc, "task_commit", {val.v, sl.v}, {},
                 {b.getNamedAttr("val_type", b.getStringAttr(val.type)),
                  b.getNamedAttr("slice_type", b.getStringAttr(sl.type))});
        }
        return success();
      }

      if (auto store = dyn_cast<memref::StoreOp>(op)) {
        for (int64_t l = laneStart; l < laneStart + activeLanes; ++l) {
          TaskTerm val = lanes[l].at(store.getValue());
          TaskTerm sl =
              sliceView(l, store.getMemref(), store.getIndices(), -1, false);
          if (store->hasAttr("cpu.in_bounds"))
            sl.v.getDefiningOp()->setAttr("weft_host.in_bounds", b.getUnitAttr());
          makeOp(b, loc, "task_commit", {val.v, sl.v}, {},
                 {b.getNamedAttr("val_type", b.getStringAttr(val.type)),
                  b.getNamedAttr("slice_type", b.getStringAttr(sl.type))});
        }
        return success();
      }

      bool isCommonQuotient = isa<arith::FloorDivSIOp>(op) &&
                              op.hasAttr("cpu.owner_common") &&
                              activeLanes == batch;
      StringRef dialect = op.getName().getDialectNamespace();
      bool localArithmetic =
          (dialect == "arith" || dialect == "math" || dialect == "vector") &&
          isMemoryEffectFree(&op) && op.getNumResults() == 1 &&
          !isa<TensorType>(op.getResult(0).getType());
      bool emitOnce = activeLanes > 1 &&
                      (isCommonQuotient || ((op.hasAttr("cpu.owner_common") || localArithmetic) &&
                                            operandsUniform(op, laneStart, activeLanes)));
      int64_t count = emitOnce ? 1 : activeLanes;
      for (int64_t stepIdx = 0; stepIdx < count; ++stepIdx) {
        int64_t l = laneStart + stepIdx;
        auto val = [&](unsigned i) { return lanes[l].at(op.getOperand(i)); };
        TaskTerm res;
        if (dialect == "vector") {
          if (failed(cloneLocal(op, l)))
            return failure();
          if (emitOnce)
            for (int64_t k = 1; k < activeLanes; ++k)
              for (Value v : op.getResults())
                lanes[l + k][v] = lanes[l].at(v);
          continue;
        } else if (kind == "slice_read") {
          std::string vTy = vectorType(op.getResult(0));
          res = sliceView(l, op.getOperand(0), op.getOperands().drop_front(),
                          op.getAttrOfType<IntegerAttr>("axis").getInt(), true,
                          vTy);
        } else if (kind == "lane_vector") {
          res = {makeOp(b, loc, "task_reshape", {val(0).v}, {b.getIndexType()},
                       {b.getNamedAttr("order", b.getDenseI64ArrayAttr({1})),
                        b.getNamedAttr("val_type", b.getStringAttr(
                            vectorType(op.getResult(0))))})->getResult(0),
                 vectorType(op.getResult(0))};
        } else if (kind == "lane_splat") {
          std::string vTy = vectorType(op.getResult(0));
          TaskTerm s = val(0);
          Value v = makeOp(b, loc, "task_new", {s.v}, {b.getIndexType()},
                           {b.getNamedAttr("in_type", b.getStringAttr(s.type)),
                            b.getNamedAttr("val_type", b.getStringAttr(vTy))})
                        ->getResult(0);
          res = {v, vTy};
        } else if (kind == "lane_sum") {
          TaskTerm in = val(0);
          Value v =
              makeOp(b, loc, "task_reduce", {in.v}, {b.getIndexType()},
                     {b.getNamedAttr("kind", b.getStringAttr("add")),
                      b.getNamedAttr("axis", b.getI64IntegerAttr(0)),
                      b.getNamedAttr("in_type", b.getStringAttr(in.type)),
                      b.getNamedAttr("val_type", b.getStringAttr("f32"))})
                  ->getResult(0);
          res = {v, "f32"};
        } else if(kind=="owner_atomic"){
          intentdsl::cpu::OwnerAtomicAccess atomic(op);
          Value base = atomic.base;
          TaskTerm offset=lit("0","si64");
          for (auto [i, coord] : llvm::enumerate(atomic.indices)) {
            auto stride=lit(std::to_string(dimOf(base,"cpu.strides",i)),"si64");
            offset = bin(
                "add", offset,
                bin("mul", castOp(lanes[l].at(coord), "si64"), stride, "si64"),
                "si64");
          }
          auto k = atomic.kind;
          bool cas=k=="compare_exchange";
          auto zero=lit("0","si32");
          auto update = k == "load" ? zero : lanes[l].at(atomic.data.back()),
               compare = cas ? lanes[l].at(atomic.data.front()) : zero;
          auto *call = makeOp(
              b, loc, "task_ptr_atomic",
              {atomicOrigins.at(base), offset.v, lit("true", "i1").v, update.v,
               compare.v},
              {b.getIndexType()},
              {b.getNamedAttr("kind", b.getStringAttr(cas               ? "cas"
                                                      : k == "exchange" ? "xchg"
                                                                        : k)),
               b.getNamedAttr("ordering", atomic.ordering)});
          res = {call->getResult(0), "si32"};
        } else if (auto load = dyn_cast<memref::LoadOp>(op)) {
          res = sliceView(l, load.getMemref(), load.getIndices(), -1, true,
                          scalarType(load.getType()));
        } else if (auto d = dyn_cast<memref::DimOp>(op)) {
          res = idx(dimOf(d.getSource(), "cpu.shape", *d.getConstantIndex()));
        } else if (auto c = dyn_cast<arith::ConstantOp>(op)) {
          if (c.getType().isIndex())
            res = idx(cast<IntegerAttr>(c.getValue()).getInt());
          else if (auto ia = dyn_cast<IntegerAttr>(c.getValue()))
            res = lit(c.getType().isInteger(1)
                          ? (ia.getInt() ? "true" : "false")
                          : std::to_string(ia.getInt()),
                      scalarType(c.getType()));
          else
            res = lit(stripTypeSuffix(c.getValue()), scalarType(c.getType()));
        } else if (name == "arith.extf" || name == "arith.truncf" ||
                   name == "arith.index_cast" || name == "arith.sitofp" ||
                   name == "arith.fptosi") {
          std::string dstTy = isa<RankedTensorType, VectorType>(op.getResult(0).getType())
                                  ? vectorType(op.getResult(0))
                                  : scalarType(op.getResult(0).getType());
          res = castOp(val(0), dstTy);
        } else if (name == "arith.extui" || name == "arith.extsi" || name=="arith.trunci" ||
                   name == "arith.uitofp" || name=="arith.shrui" || name=="arith.divui" || name=="arith.remui") {
          auto resultType=op.getResult(0).getType();
          std::string dest=isa<RankedTensorType, VectorType>(resultType)?vectorType(op.getResult(0)):scalarType(resultType);
          auto a=val(0);
          if(name!="arith.extsi" && name!="arith.trunci") a=unsignedTerm(a,op.getOperand(0).getType());
          if(op.getNumOperands()==2) {
            auto rhs=unsignedTerm(val(1),op.getOperand(1).getType());
            StringRef kind = name=="arith.shrui"?"shr":name=="arith.divui"?"div":"mod";
            // A constant logical shift is exact unsigned division. Weft's
            // integer range analysis can over-shift a narrower inferred bound.
            if (name=="arith.shrui" && isa<IntegerType>(resultType)) {
              if (auto amount=op.getOperand(1).getDefiningOp<arith::ConstantIntOp>()) {
                unsigned width=resultType.getIntOrFloatBitWidth();
                if (width<=64 && uint64_t(amount.value())<width) {
                  rhs=lit(std::to_string(uint64_t(1)<<amount.value()),a.type);
                  kind="div";
                }
              }
            }
            a=bin(kind,a,rhs,a.type);
          }
          if(name=="arith.extsi" && op.getOperand(0).getType().isInteger(1)) {
            auto zero=lit("0",dest);
            res=bin("sub",zero,castOp(a,dest),dest);
          } else res=castOp(a,dest);
        } else if (name == "arith.bitcast") {
          auto dest = isa<RankedTensorType, VectorType>(op.getResult(0).getType())
                          ? vectorType(op.getResult(0)) : scalarType(op.getResult(0).getType());
          auto in = val(0);
          res = {makeOp(b, loc, "task_cast", in.v, b.getIndexType(),
                     {b.getNamedAttr("op_kind", b.getStringAttr("bitcast")),
                      b.getNamedAttr("in_type", b.getStringAttr(in.type)),
                      b.getNamedAttr("val_type", b.getStringAttr(dest))})->getResult(0), dest};
        } else if (name=="arith.minui" || name=="arith.maxui") {
          auto x = val(0), y = val(1);
          Type type = op.getResult(0).getType();
          std::string mask = "i1";
          if (auto vector = dyn_cast<VectorType>(type))
            mask = intentdsl::wefthost::formatWeftType(
                intentdsl::wefthost::memberVectorType(vector.clone(b.getI1Type())));
          res = sel(cmp(name == "arith.minui" ? "lt" : "gt",
                        unsignedTerm(x, type), unsignedTerm(y, type), mask),
                    x, y, x.type);
        } else if (name=="arith.minsi" || name=="arith.maxsi") {
          auto x=val(0), y=val(1);
          if (isa<VectorType>(op.getResult(0).getType()))
            res = bin(name == "arith.minsi" ? "min" : "max", x, y, x.type);
          else {
            auto sx=x.type=="index"?castOp(x,"si64"):x, sy=y.type=="index"?castOp(y,"si64"):y;
            res=sel(cmp(name=="arith.minsi"?"lt":"gt",sx,sy,"i1"),x,y,x.type);
          }
        } else if (name == "arith.maxnumf" || name == "arith.maximumf" ||
                   name == "arith.minnumf" || name == "arith.minimumf") {
          res = bin(intentdsl::kir::weftMathKind(name), val(0), val(1), val(0).type);
        } else if (name == "arith.select") {
          if (knownTrueConds.contains(op.getOperand(0))) {
            res = val(1);
          } else {
            TaskTerm cT = val(0), tT = val(1), fT = val(2);
            std::string dstTy = isa<RankedTensorType, VectorType>(op.getResult(0).getType())
                                    ? vectorType(op.getResult(0))
                                    : scalarType(op.getResult(0).getType());
            res = sel(cT, tT, fT, dstTy);
          }
        } else if (isa<math::ExpOp, math::Exp2Op>(op)) {
          res = lowerExp(op, val(0));
        } else if (isa<arith::NegFOp>(op)) {
          res = unaryOp("neg", val(0));
        } else if (auto k = intentdsl::kir::weftMathKind(name);
                   !k.empty() && op.getNumOperands() == 1) {
          res = unaryOp(k, val(0));
        } else if (auto cmpOp = dyn_cast<arith::CmpIOp>(op)) {
          if (knownTrueConds.contains(op.getResult(0))) {
            res = lit("true", "i1");
          } else {
            TaskTerm a = val(0), r = val(1);
            auto p = cmpOp.getPredicate();
            if (a.type == "index" && p != arith::CmpIPredicate::eq &&
                p != arith::CmpIPredicate::ne) {
              a = castOp(a, "si64");
              r = castOp(r, "si64");
            }
            StringRef pred = "eq";
            switch (p) {
            case arith::CmpIPredicate::eq:
              pred = "eq";
              break;
            case arith::CmpIPredicate::ne:
              pred = "ne";
              break;
            case arith::CmpIPredicate::slt:
            case arith::CmpIPredicate::ult:
              pred = "lt";
              break;
            case arith::CmpIPredicate::sle:
            case arith::CmpIPredicate::ule:
              pred = "le";
              break;
            case arith::CmpIPredicate::sgt:
            case arith::CmpIPredicate::ugt:
              pred = "gt";
              break;
            case arith::CmpIPredicate::sge:
            case arith::CmpIPredicate::uge:
              pred = "ge";
              break;
            }
            std::string mask = isa<VectorType>(cmpOp.getType())
                                   ? vectorType(cmpOp.getResult())
                                   : "i1";
            if (p == arith::CmpIPredicate::ult || p == arith::CmpIPredicate::ule ||
                p == arith::CmpIPredicate::ugt || p == arith::CmpIPredicate::uge) {
              a = unsignedTerm(a, cmpOp.getLhs().getType());
              r = unsignedTerm(r, cmpOp.getRhs().getType());
            }
            res = cmp(pred, a, r, mask);
          }
        } else if (auto fcmp = dyn_cast<arith::CmpFOp>(op)) {
          StringRef pred=floatPredicate(fcmp.getPredicate());
          if(pred.empty())return op.emitError("floating predicate requires arithmetic legalization");
          std::string cTy = isa<RankedTensorType, VectorType>(op.getResult(0).getType())
                                ? vectorType(op.getResult(0))
                                : std::string("i1");
          res = cmp(pred, val(0), val(1), cTy);
        } else {
          auto tok = llvm::StringSwitch<StringRef>(name)
                         .Cases("arith.addf", "arith.addi", "add")
                         .Cases("arith.subf", "arith.subi", "sub")
                         .Cases("arith.mulf", "arith.muli", "mul")
                         .Cases("arith.divf", "arith.floordivsi",
                                "arith.divsi", "div")
                         .Case("arith.remsi", "mod")
                         .Case("arith.shli", "shl")
                         .Cases("arith.shrsi", "arith.shrui", "shr")
                         .Case("arith.andi", "and")
                         .Case("arith.ori", "or")
                         .Case("arith.xori", "xor")
                         .Default("");
          if (tok.empty()) {
            if (!isMemoryEffectFree(&op))
              return op.emitError("unhandled ordered Weft instruction ") << name;
            if (failed(cloneLocal(op, l)))
              return failure();
            if (emitOnce)
              for (int64_t k = 1; k < activeLanes; ++k)
                for (Value v : op.getResults())
                  lanes[l + k][v] = lanes[l].at(v);
            continue;
          }
          if (op.getResult(0).getType().isIndex() &&
              (name=="arith.divsi" || name=="arith.remsi" || name=="arith.shrsi")) {
            auto lhs=castOp(val(0),"si64"), rhs=castOp(val(1),"si64");
            res=castOp(bin(tok,lhs,rhs,"si64"),"index");
          } else
            res = lowerBinary(*this, op, tok, val(0), val(1), val(0).type);
        }

        if (emitOnce) {
          for (int64_t dstL = laneStart; dstL < laneStart + activeLanes; ++dstL)
            lanes[dstL][op.getResult(0)] = res;
        } else {
          lanes[l][op.getResult(0)] = res;
        }
      }
    return success();
  }
};
} // namespace

LogicalResult bindWeftMemberStores(Operation &task, bool rvv, bool assign) {
  auto result = task.walk([&](Operation *op) {
    bool use = rvv && scaledMemberStore(op).has_value();
    auto attr = StringAttr::get(op->getContext(), "scale-narrow-store");
    if (assign && use)
      op->setAttr("weft_host.member_store", attr);
    if (use ? op->getAttr("weft_host.member_store") != attr
            : op->hasAttr("weft_host.member_store")) {
      op->emitError(
          "lane publication requires scaled and narrowed member values");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return success(!result.wasInterrupted());
}

namespace {
struct ProductStrip {
  OrderedLowerer &l;
  intentdsl::kir::FoldProducts &p;
  llvm::DenseMap<Operation *, const intentdsl::kir::FoldProducts::Score *>
      scoreMap;
  int64_t tokens;
  TaskTerm t;
  int64_t axes[3] = {};
  enum { Owner = 1, Step = 2, Depth = 4 };
  struct Tile {
    TaskTerm term;
    unsigned axes;
  };
  llvm::DenseMap<Value, Tile> cache{};

  std::string type(StringRef elem, unsigned mask, int64_t depthAxis = 0) {
    if (!mask)
      return elem.str();
    SmallVector<std::string> shape, ids;
    int64_t sizes[] = {l.batch, tokens, p.depth};
    for (unsigned i = 0; i < 3; ++i)
      if (mask & (1u << i)) {
        shape.push_back(std::to_string(sizes[i]));
        ids.push_back(std::to_string(i == 2 ? depthAxis : axes[i]));
      }
    return "!weft_kernel.value<" + elem.str() + ",[" + llvm::join(shape, ",") +
           "],[" + llvm::join(ids, ",") + "]>";
  }

  Tile read(Operation *op, bool vector) {
    Value view = op->getOperand(0);
    auto coords = op->getOperands().drop_front();
    bool own = coords.back() == p.owner;
    unsigned axis = own ? Owner : Step;
    auto offset = own ? l.lanes[0].at(p.owner) : t;
    int64_t count = own ? l.batch : tokens;
    auto mem = cast<MemRefType>(view.getType());
    auto elem = l.scalarType(mem.getElementType());
    if (vector) {
      auto base = l.slice2D(view, coords.drop_back(), mem.getRank() - 2,
                            mem.getRank() - 1);
      auto val = l.subview2D(base, offset.v, l.idx(0).v, count, p.depth, true,
                             type(elem, axis | Depth, l.axesMap.at(view).back()));
      return {val, axis | Depth};
    }
    auto base =
        l.sliceView(0, view, coords.drop_back(), mem.getRank() - 1, false);
    auto &b = l.b;
    auto result = type(elem, axis);
    auto *sub =
        makeOp(b, l.loc, "task_subview", {base.v, offset.v}, {b.getIndexType()},
               {b.getNamedAttr("static_extent", b.getI64IntegerAttr(count)),
                b.getNamedAttr("slice_type", b.getStringAttr(base.type)),
                b.getNamedAttr("val_type", b.getStringAttr(result)),
                b.getNamedAttr("admit", b.getBoolAttr(true))});
    return {{sub->getResult(0), result}, axis};
  }
  Tile evaluate(Value v) {
    auto it = cache.find(v);
    if (it != cache.end())
      return it->second;
    auto val = emit(v);
    cache[v] = val;
    return val;
  }
  Tile emit(Value v) {
    auto *op = v.getDefiningOp();
    if (!op)
      return {l.lanes[0].at(v), 0};
    auto kind = op->getName().stripDialect();
    if (kind == "slice_read" || isa<memref::LoadOp>(op))
      return read(op, kind == "slice_read");
    if (auto c = dyn_cast<arith::ConstantOp>(op))
      return {l.lit(stripTypeSuffix(c.getValue()), l.scalarType(v.getType())),
              0};
    if (kind == "lane_sum") {
      const auto *st = scoreMap.lookup(op);
      auto a = evaluate(st->ownerRead->getResult(0)),
           b = evaluate(st->stepRead->getResult(0));
      return {l.outerContractOp(
                  a.term, b.term, l.axesMap.at(st->ownerRead->getOperand(0)).back(),
                  type("f32", Owner | Step),
                  l.b.getStringAttr(p.nativeBf16
                                        ? "exits/weft::onednn-brgemm-bf16"
                                        : "exits/weft::onednn-brgemm-f16")),
              Owner | Step};
    }
    auto a = evaluate(op->getOperand(0));
    if (isa<arith::ExtFOp, arith::TruncFOp>(op))
      return {
          l.castOp(a.term, type(l.scalarType(getElementTypeOrSelf(v.getType())),
                                a.axes)),
          a.axes};
    if (isa<math::Exp2Op>(op))
      return {l.unaryOp("exp2", a.term), a.axes};
    auto b = evaluate(op->getOperand(1));
    auto axes = a.axes | b.axes;
    auto element = l.scalarType(v.getType());
    auto result = type(element, axes);
    if (a.axes == Step && (b.axes & Owner))
      a.term = l.sel(l.lit("false", "i1"), b.term, a.term, result);
    return {l.bin(isa<arith::MulFOp>(op)   ? "mul"
                  : isa<arith::SubFOp>(op) ? "sub"
                                           : "add",
                  a.term, b.term, result),
            axes};
  }
};

LogicalResult lowerProductFold(OrderedLowerer &l, Block &body,
                               intentdsl::kir::FoldProducts &p, int64_t tokens) {
  auto &b = l.b;
  auto owner0 = l.lanes[0].at(p.owner);
  auto zero = l.idx(0), step = l.idx(tokens);
  OrderedLowerer::IndexMath math{l};
  Operation *fold;
  SmallVector<std::string> accTypes;
  return intentdsl::cpu::lowerFoldProducts(
      p, l.batch, tokens, zero, step, math, [](int64_t) {},
      [&](int64_t lane, Value limit) -> FailureOr<TaskTerm> {
        for (auto *op : p.boundOps)
          if (failed(l.lowerOp(*op, 1, lane)))
            return failure();
        return l.lanes[lane].at(limit);
      },
      [&](TaskTerm low, TaskTerm high) {
        ProductStrip panel{
            l,
            p,
            llvm::DenseMap<Operation *,
                           const intentdsl::kir::FoldProducts::Score *>(),
            tokens,
            {}};
        for (const auto &st : p.scores)
          panel.scoreMap[st.dot] = &st;
        auto setAxes = [&](Operation *op) {
          if (op->getName().stripDialect() != "slice_read")
            return;
          auto view = op->getOperand(0);
          auto a = l.axesMap.at(view);
          auto last = op->getOperands().back();
          if (last == p.owner || last == p.loop.getInductionVar()) {
            panel.axes[last == p.owner ? 0 : 1] = a[a.size() - 2];
          }
        };
        setAxes(p.scores.front().ownerRead);
        setAxes(p.scores.front().stepRead);
        SmallVector<Value> args{low.v, high.v, step.v};
        SmallVector<Attribute> tys;
        SmallVector<Type> results;
        for (const auto &at : p.accumulations) {
          const auto depthAxis =
              l.axesMap.at(at.valueRead->getOperand(0)).back();
          auto &accTy = accTypes.emplace_back(panel.type(
              "f32", ProductStrip::Owner | ProductStrip::Depth, depthAxis));
          auto init = l.newVec(l.lit("0.0", "f32"), accTy);
          args.push_back(init.v);
          tys.push_back(b.getStringAttr(accTy));
          results.push_back(b.getIndexType());
        }
        auto types = b.getArrayAttr(tys);
        fold = makeOp(b, l.loc, "task_for", args, results,
                      {b.getNamedAttr("iter_types", types)}, 1);
        {
          OpBuilder::InsertionGuard g(b);
          auto &bb = fold->getRegion(0).emplaceBlock();
          b.setInsertionPointToStart(&bb);
          panel.t = {bb.addArgument(b.getIndexType(), l.loc), "index"};
          SmallVector<Value> values;
          for (auto [at, accTy] :
               llvm::zip(p.accumulations, accTypes)) {
            TaskTerm old{bb.addArgument(b.getIndexType(), l.loc), accTy};
            auto factors = panel.evaluate(at.weight);
            auto data = panel.evaluate(at.valueRead->getResult(0));
            auto implementation = b.getStringAttr(
                p.nativeBf16 ? "exits/weft::onednn-brgemm-bf16"
                             : "exits/weft::onednn-brgemm-f16");
            auto next = l.contractValueStrip(factors.term, data.term, old,
                                             cast<arith::AddFOp>(at.add),
                                             implementation);
            values.push_back(next.v);
          }
          makeOp(b, l.loc, "task_yield", values, {},
                 {b.getNamedAttr("val_types", types)});
        }
        return success();
      },
      [&](TaskTerm bound) {
        auto *fringe =
            makeOp(b, l.loc, "task_for", {zero.v, l.idx(l.batch).v, l.idx(1).v},
                   {}, {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
        auto &fb = fringe->getRegion(0).emplaceBlock();
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToStart(&fb);
        TaskTerm lane{fb.addArgument(b.getIndexType(), l.loc), "index"};
        l.lanes[0][p.owner] = l.bin("add", owner0, lane, "index");
        auto result = intentdsl::cpu::emitFoldFringe(
            p, bound.v, [&](Value v) { return l.lanes[0].at(v).v; },
            [&](size_t i, Value initial) {
              auto ty = l.vectorType(initial);
              auto *row = makeOp(
                  b, l.loc, "task_extract", {fold->getResult(i), lane.v},
                  {b.getIndexType()},
                  {b.getNamedAttr("selector", b.getStringAttr("index")),
                   b.getNamedAttr("keep_columns", b.getUnitAttr()),
                   b.getNamedAttr("in_type", b.getStringAttr(accTypes[i])),
                   b.getNamedAttr("point_type", b.getStringAttr("index")),
                   b.getNamedAttr("val_type", b.getStringAttr(ty))});
              return row->getResult(0);
            },
            [&](Operation *first, Operation *end,
                const intentdsl::cpu::FoldRemainder *tail) {
              for (auto *op = first ? first : &body.front(); op && op != end;
                   op = op->getNextNode())
                if (failed(l.lowerOp(*op, 1, 0, tail)))
                  return failure();
              return success();
            });
        if (failed(result))
          return failure();
        makeOp(b, l.loc, "task_yield", {}, {},
               {b.getNamedAttr("val_types", b.getArrayAttr({}))});
        return success();
      });
}
} // namespace

static LogicalResult lowerWeftOrdered(Operation &task, OpBuilder &b,
                               const intentdsl::CallFacts &facts, bool rvv,
                               const compilerinfra::TargetProfile &profile) {
  auto fn = task.getParentOfType<func::FuncOp>();
  auto &space = task.getRegion(0).front().front();
  auto privateColumns =
      space.getAttrOfType<DenseI64ArrayAttr>("cpu.private_columns");
  if (privateColumns && failed(bindWeftMemberStores(task, rvv, true)))
    return failure();
  Location loc = fn.getLoc();

  auto abiAttr = fn->getAttrOfType<StringAttr>("kir.abi");
  auto parsedAbi = llvm::json::parse(abiAttr.getValue());
  if (!parsedAbi)
    return fn.emitError() << llvm::toString(parsedAbi.takeError());
  const auto &abi = *parsedAbi->getAsArray();

  auto partitions = space.getAttrOfType<IntegerAttr>("cpu.column_partitions");
  int64_t owners =
      partitions ? partitions.getInt()
                 : space.getAttrOfType<IntegerAttr>("cpu.owners").getInt();
  int64_t grain = space.getAttrOfType<IntegerAttr>("cpu.grain").getInt();
  auto bAttr = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  if (!bAttr || bAttr.getInt() < 1)
    return space.emitError("missing cpu.owner_batch decision from cpu@tasked");
  auto foldTile = space.getAttrOfType<DenseI64ArrayAttr>("cpu.fold_tile");
  auto productFold = foldTile ? intentdsl::kir::foldProducts(space, fn, facts)
                              : std::nullopt;
  if (foldTile && !productFold)
    return space.emitError("selected weighted fold has no contraction");
  int64_t batch = foldTile ? foldTile[0] : bAttr.getInt();

  OrderedLowerer lowerer{fn, space, b, loc, batch};
  if (auto *machine = profile.services.get<intentdsl::cpu::RowMachine>())
    lowerer.projectionScratchBytes =
        std::min(machine->ownerStackBytes, machine->l1CacheBytes);
  lowerer.isRvv = rvv;
  lowerer.lanes.resize(batch);
  MLIRContext *ctx = fn.getContext();
  SmallVector<Attribute> viewTypes, argAccess, shapeSyms;
  SmallVector<std::pair<unsigned, unsigned>> stridedArgIndices;
  SmallVector<int64_t> argAliases, stridedSlots, contiguousSlots, taskRanks;
  SmallVector<std::string> viewTypeStrs;
  DenseSet<Value> atomicViews;
  space.walk([&](Operation *op){if(op->getName().stripDialect()=="owner_atomic")atomicViews.insert(op->getOperand(0));});
  bool emptyExtent = false;
  std::map<std::pair<std::string, unsigned>, int64_t> dimNames;

  using ArgDim = std::pair<unsigned, unsigned>;
  std::map<ArgDim, ArgDim> intDimParent;
  std::map<ArgDim, int64_t> intDimExtent;
  std::map<ArgDim, llvm::SmallDenseSet<unsigned, 8>> intDimArgs;
  std::map<ArgDim, unsigned> intDimRoles;
  for (auto [i, v] : llvm::enumerate(fn.getArguments())) {
    auto view = dyn_cast<MemRefType>(v.getType());
    if (!view || atomicViews.contains(v))
      continue;
    auto *labels = abi[i].getAsObject()->getArray("dims");
    for (int64_t j = 0; j < view.getRank(); ++j) {
      if ((*labels)[j].getAsInteger()) {
        ArgDim key{unsigned(i), unsigned(j)};
        intDimParent[key] = key;
        intDimExtent[key] = lowerer.dimOf(v, "cpu.shape", j);
        intDimArgs[key].insert(unsigned(i));
        intDimRoles[key] = 0u;
      }
    }
  }
  auto findIntDim = [&](auto &self, ArgDim x) -> ArgDim {
    auto it = intDimParent.find(x);
    if (it == intDimParent.end() || it->second == x)
      return x;
    return it->second = self(self, it->second);
  };
  auto markIntDimRole = [&](ArgDim x, unsigned roleBit) {
    if (!intDimParent.count(x))
      return;
    ArgDim r = findIntDim(findIntDim, x);
    intDimRoles[r] |= roleBit;
  };
  auto unionIntDim = [&](ArgDim a, ArgDim b) {
    if (!intDimParent.count(a) || !intDimParent.count(b) ||
        intDimExtent[a] != intDimExtent[b])
      return;
    ArgDim ra = findIntDim(findIntDim, a), rb = findIntDim(findIntDim, b);
    if (ra == rb)
      return;
    for (unsigned arg : intDimArgs[ra])
      if (intDimArgs[rb].contains(arg))
        return;
    unsigned combinedRoles = intDimRoles[ra] | intDimRoles[rb];
    if ((combinedRoles & 3u) == 3u)
      return;
    if (rb < ra)
      std::swap(ra, rb);
    intDimParent[rb] = ra;
    for (unsigned arg : intDimArgs[rb])
      intDimArgs[ra].insert(arg);
    intDimRoles[ra] = combinedRoles;
  };
  if (!intDimParent.empty()) {
    DenseMap<Value, Value> canonIv;
    if (auto rep = intentdsl::cpu::repeatedScore(space))
      canonIv[rep->second.getInductionVar()] = rep->first.getInductionVar();
    auto matchLoopTokenOff = [](Value off, scf::ForOp f) -> bool {
      if (off == f.getInductionVar())
        return true;
      if (auto sub = off.getDefiningOp<arith::SubIOp>())
        return sub.getLhs() == f.getInductionVar() &&
               sub.getRhs() == f.getLowerBound();
      return false;
    };
    space.walk([&](Operation *bufOp) {
      if (bufOp->getName().getStringRef() != "cpu.local_buffer")
        return;
      Value buf = bufOp->getResult(0);
      scf::ForOp storeLoop;
      bool uniqueStore = true;
      SmallVector<scf::ForOp, 2> loadLoops;
      for (Operation *u : buf.getUsers()) {
        auto f = u->getParentOfType<scf::ForOp>();
        if (!f)
          continue;
        if (u->getName().getStringRef() == "cpu.buffer_store" &&
            u->getNumOperands() >= 3 && matchLoopTokenOff(u->getOperand(2), f)) {
          if (!storeLoop)
            storeLoop = f;
          else if (storeLoop != f)
            uniqueStore = false;
        } else if (u->getName().getStringRef() == "cpu.buffer_load" &&
                   u->getNumOperands() >= 2 &&
                   matchLoopTokenOff(u->getOperand(1), f)) {
          loadLoops.push_back(f);
        }
      }
      if (storeLoop && uniqueStore)
        for (scf::ForOp lf : loadLoops)
          if (lf != storeLoop)
            canonIv[lf.getInductionVar()] = storeLoop.getInductionVar();
    });
    auto canonCoord = [&](Value c) -> Value {
      auto it = canonIv.find(c);
      return it != canonIv.end() ? it->second : c;
    };
    Block &ownerBody = space.getRegion(0).front();
    auto coordRole = [&](Value c) -> unsigned {
      if (auto ba = dyn_cast<BlockArgument>(c)) {
        if (ba.getOwner() == &ownerBody)
          return 1u;
        if (isa_and_nonnull<scf::ForOp>(ba.getOwner()->getParentOp()))
          return 2u;
      }
      return 0u;
    };
    DenseMap<Value, ArgDim> coordSource;
    auto coordRef = [&](Value rawCoord, ArgDim ad) {
      if (!rawCoord || !intDimParent.count(ad))
        return;
      if (isa_and_nonnull<arith::ConstantOp, arith::ConstantIndexOp>(
              rawCoord.getDefiningOp()))
        return;
      Value c = canonCoord(rawCoord);
      unsigned rBit = coordRole(c);
      if (rBit) {
        ArgDim rootAd = findIntDim(findIntDim, ad);
        if (((intDimRoles[rootAd] | rBit) & 3u) == 3u)
          return;
        markIntDimRole(ad, rBit);
      }
      auto [it, inserted] = coordSource.try_emplace(c, ad);
      if (!inserted)
        unionIntDim(it->second, ad);
    };
    if (auto spAxes = space.getAttrOfType<DenseI64ArrayAttr>("axes")) {
      Block &sb = space.getRegion(0).front();
      for (size_t k = 0; k < spAxes.size() && k < sb.getNumArguments(); ++k) {
        if (auto ba = dyn_cast<BlockArgument>(space.getOperand(k));
            ba && ba.getOwner() == &fn.front())
          coordRef(sb.getArgument(k),
                   {ba.getArgNumber(), unsigned(spAxes[k])});
      }
    }
    DenseMap<Value, ArgDim> sliceSource;
    auto sliceRef = [&](Value val, ArgDim ad) {
      if (!val || !intDimParent.count(ad))
        return;
      auto [it, inserted] = sliceSource.try_emplace(val, ad);
      if (!inserted)
        unionIntDim(it->second, ad);
    };
    auto sliceLink = [&](Value a, Value b) {
      if (!a || !b)
        return;
      auto ia = sliceSource.find(a);
      auto ib = sliceSource.find(b);
      if (ia != sliceSource.end() && ib != sliceSource.end())
        unionIntDim(ia->second, ib->second);
      else if (ia != sliceSource.end())
        sliceSource[b] = ia->second;
      else if (ib != sliceSource.end())
        sliceSource[a] = ib->second;
    };
    for (int pass = 0; pass < 2; ++pass) {
      space.walk<WalkOrder::PreOrder>([&](Operation *op) {
        StringRef kind = op->getName().stripDialect();
        if (kind == "slice_read" && op->getNumOperands() >= 1) {
          if (auto ba = dyn_cast<BlockArgument>(op->getOperand(0));
              ba && ba.getOwner() == &fn.front()) {
            unsigned argIdx = ba.getArgNumber();
            int64_t r = cast<MemRefType>(ba.getType()).getRank();
            int64_t ax = op->getAttrOfType<IntegerAttr>("axis").getInt();
            if (pass == 0) {
              unsigned cIdx = 1;
              for (int64_t d = 0; d < r; ++d) {
                if (d == ax)
                  continue;
                if (cIdx < op->getNumOperands())
                  coordRef(op->getOperand(cIdx++), {argIdx, unsigned(d)});
              }
            }
            sliceRef(op->getResult(0), {argIdx, unsigned(ax)});
          }
          return;
        }
        if (kind == "slice_write" && op->getNumOperands() >= 2) {
          if (auto ba = dyn_cast<BlockArgument>(op->getOperand(1));
              ba && ba.getOwner() == &fn.front()) {
            unsigned argIdx = ba.getArgNumber();
            int64_t r = cast<MemRefType>(ba.getType()).getRank();
            int64_t ax = op->getAttrOfType<IntegerAttr>("axis").getInt();
            if (pass == 0) {
              unsigned cIdx = 2;
              for (int64_t d = 0; d < r; ++d) {
                if (d == ax)
                  continue;
                if (cIdx < op->getNumOperands())
                  coordRef(op->getOperand(cIdx++), {argIdx, unsigned(d)});
              }
            }
            sliceRef(op->getOperand(0), {argIdx, unsigned(ax)});
          }
          return;
        }
        if (kind == "lane_splat" && op->getNumOperands() >= 2) {
          if (auto ba = dyn_cast<BlockArgument>(op->getOperand(1));
              ba && ba.getOwner() == &fn.front()) {
            unsigned ax =
                unsigned(op->getAttrOfType<IntegerAttr>("axis").getInt());
            sliceRef(op->getResult(0), {ba.getArgNumber(), ax});
          }
          return;
        }
        if (pass == 0) {
          if (auto ld = dyn_cast<memref::LoadOp>(op)) {
            if (auto ba = dyn_cast<BlockArgument>(ld.getMemref());
                ba && ba.getOwner() == &fn.front())
              for (auto [d, idx] : llvm::enumerate(ld.getIndices()))
                coordRef(idx, {ba.getArgNumber(), unsigned(d)});
            return;
          }
          if (auto st = dyn_cast<memref::StoreOp>(op)) {
            if (auto ba = dyn_cast<BlockArgument>(st.getMemref());
                ba && ba.getOwner() == &fn.front())
              for (auto [d, idx] : llvm::enumerate(st.getIndices()))
                coordRef(idx, {ba.getArgNumber(), unsigned(d)});
            return;
          }
        }
        if (auto f = dyn_cast<scf::ForOp>(op)) {
          auto *term = f.getBody()->getTerminator();
          for (unsigned k = 0; k < f.getNumRegionIterArgs(); ++k) {
            if (isa<ShapedType>(f.getResult(k).getType())) {
              sliceLink(f.getInitArgs()[k], f.getRegionIterArgs()[k]);
              sliceLink(f.getRegionIterArgs()[k], term->getOperand(k));
              sliceLink(f.getRegionIterArgs()[k], f.getResult(k));
            }
          }
          return;
        }
        if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
          auto *tTerm = ifOp.thenBlock()->getTerminator();
          auto *eTerm = ifOp.elseBlock() ? ifOp.elseBlock()->getTerminator()
                                         : nullptr;
          for (unsigned k = 0; k < ifOp.getNumResults(); ++k) {
            if (isa<ShapedType>(ifOp.getResult(k).getType())) {
              sliceLink(tTerm->getOperand(k), ifOp.getResult(k));
              if (eTerm)
                sliceLink(eTerm->getOperand(k), ifOp.getResult(k));
            }
          }
          return;
        }
        if (op->getNumResults() == 1 &&
            isa<ShapedType>(op->getResult(0).getType())) {
          for (Value opr : op->getOperands())
            if (isa<ShapedType>(opr.getType()))
              sliceLink(opr, op->getResult(0));
        }
      });
    }
  }

  for (auto [i, v] : llvm::enumerate(fn.getArguments())) {
    bool partial = privateColumns && privateColumns[0] == int64_t(i);
    auto view = dyn_cast<MemRefType>(v.getType());
    int64_t rank = view ? view.getRank() : 0;
    bool pointer=atomicViews.contains(v);
    taskRanks.push_back(pointer || !view ? 0 : std::max<int64_t>(1, rank));
    std::string elem = view ? OrderedLowerer::carrierType(view.getElementType())
                            : OrderedLowerer::scalarType(v.getType());
    auto dir = abi[i].getAsObject()->getString("direction");
    // A private reduction may initialize an output and then update it in
    // place. The task ABI describes the resulting reads as well as writes.
    bool readsOutput = dir == "Out" && llvm::any_of(v.getUsers(), [](Operation *op) {
      return isa<memref::LoadOp, vector::TransferReadOp>(op);
    });
    argAliases.push_back(view ? 0 : -1);
    argAccess.push_back(b.getStringAttr(partial || readsOutput ? "readwrite"
                                        : !view          ? "none"
                                        : dir == "Out"   ? "write"
                                        : dir == "InOut" ? "readwrite"
                                                         : "read"));
    std::string ty = elem;
    if (view) {
      auto shAttr = fn.getArgAttrOfType<DenseI64ArrayAttr>(i, "cpu.shape");
      auto stAttr = fn.getArgAttrOfType<DenseI64ArrayAttr>(i, "cpu.strides");
      bool dense = shAttr && stAttr && shAttr.size() == stAttr.size();
      int64_t step = 1;
      if (dense) {
        for (int k = int(shAttr.size()) - 1; k >= 0; --k) {
          int64_t n = shAttr[k], s = stAttr[k];
          if (n <= 0 || (n > 1 && s != step) || step > INT64_MAX / n) {
            dense = false;
            break;
          }
          step *= n;
        }
      }
      SmallVector<std::string> shape, axes;
      // The host ABI carries a scalar-shaped view as a pointer with no
      // strides. Its physical Weft view has one element, addressed at zero.
      if (rank == 0) {
        shape.push_back("1");
        auto axis = dimNames.try_emplace({"__scalar_view", 0}, dimNames.size() + 1);
        axes.push_back(std::to_string(axis.first->second));
      }
      std::map<std::string, unsigned> occurrences;
      auto *labels = abi[i].getAsObject()->getArray("dims");
      for (int64_t j = 0; j < rank; ++j) {
        int64_t axisId = 0;
        if ((*labels)[j].getAsInteger()) {
          ArgDim root = findIntDim(findIntDim, {unsigned(i), unsigned(j)});
          std::string key = "__int_dim_" + std::to_string(root.first) + "_" +
                            std::to_string(root.second);
          auto [it, added] =
              dimNames.try_emplace({key, 0}, int64_t(dimNames.size()) + 1);
          axisId = it->second;
        } else {
          std::string label;
          llvm::raw_string_ostream(label) << (*labels)[j];
          auto [it, added] = dimNames.try_emplace(
              {label, occurrences[label]++}, int64_t(dimNames.size()) + 1);
          axisId = it->second;
        }
        lowerer.axesMap[v].push_back(axisId);
        int64_t extent = lowerer.dimOf(v, "cpu.shape", j);
        emptyExtent |= extent == 0;
        shape.push_back(extent ? std::to_string(extent) : "-3");
        axes.push_back(std::to_string(axisId));
        if (!dense && !pointer)
          stridedArgIndices.emplace_back(unsigned(i), unsigned(j));
      }
      ty = "!weft_kernel.view<!weft_kernel.encoding<\"" + elem +
           "\",\"dense\",\"dense." + elem + "\",[]>,[" +
           llvm::join(shape, ",") + "],[" + llvm::join(axes, ",") + "]>";
      if (dense || pointer)
        contiguousSlots.push_back(int64_t(i));
      else
        stridedSlots.push_back(int64_t(i));
    }
    viewTypes.push_back(TypeAttr::get(intentdsl::wefthost::parseWeftType(
        ctx, pointer ? "!weft_kernel.pointer<si32>" : ty)));
    viewTypeStrs.push_back(ty);
  }

  shapeSyms.push_back(FlatSymbolRefAttr::get(ctx, "LO"));
  shapeSyms.push_back(FlatSymbolRefAttr::get(ctx, "HI"));
  if (emptyExtent)
    shapeSyms.push_back(FlatSymbolRefAttr::get(ctx, "EMPTY"));
  for (Operation &op : space.getRegion(0).front())
    if (op.getName().getStringRef() == "cpu.all_finite")
      lowerer.finiteView = op.getOperand(0);
  bool guardValues = bool(lowerer.finiteView);
  if (guardValues) {
    shapeSyms.push_back(FlatSymbolRefAttr::get(ctx, "MIN_VALUE_TOKENS"));
    // The strip lowering consumes the bounded loop before the scalar
    // prefix matcher sees it. Keep worksharing responsive to the prefix.
    if (!space.hasAttr("cpu.score_tile"))
      lowerer.anyTightenedCausalLoop = true;
  }

  OperationState progSt(loc, "weft_host.owner_program");
  progSt.addAttribute("owners", b.getI64IntegerAttr(owners));
  progSt.addAttribute("grain", b.getI64IntegerAttr(grain));
  progSt.addAttribute("shape_parameters", b.getArrayAttr(shapeSyms));
  progSt.addAttribute("contiguous_slots",
                      b.getDenseI64ArrayAttr(contiguousSlots));
  progSt.addAttribute("task_ranks", b.getDenseI64ArrayAttr(taskRanks));
  progSt.addRegion();
  progSt.addRegion();
  Operation *prog = b.create(progSt);

  // Region 0: task.weftir
  Block &tOuter = prog->getRegion(0).emplaceBlock();
  b.setInsertionPointToEnd(&tOuter);
  Operation *tk = makeOp(
      b, loc, "task_kernel", {}, {},
      {b.getNamedAttr("sym_name", b.getStringAttr("owner_task")),
       b.getNamedAttr("source", b.getStringAttr("independent ordered owners")),
       b.getNamedAttr("view_types", b.getArrayAttr(viewTypes)),
       b.getNamedAttr("arg_access", b.getArrayAttr(argAccess)),
       b.getNamedAttr("arg_aliases", b.getDenseI64ArrayAttr(argAliases)),
       b.getNamedAttr("shape_symbols", b.getArrayAttr(shapeSyms)),
       b.getNamedAttr("strided_slots", b.getDenseI64ArrayAttr(stridedSlots))},
      1);
  makeOp(b, loc, "end");

  Block &tkBb = tk->getRegion(0).emplaceBlock();
  for (auto [i, v] : llvm::enumerate(fn.getArguments())) {
    Value bArg =
        tkBb.addArgument(cast<TypeAttr>(viewTypes[i]).getValue(), loc);
    for (int64_t l = 0; l < batch; ++l)
      lowerer.lanes[l][v] = {bArg, viewTypeStrs[i]};
  }
  Value symLO = tkBb.addArgument(b.getIndexType(), loc);
  Value symHI = tkBb.addArgument(b.getIndexType(), loc);
  if (emptyExtent)
    tkBb.addArgument(b.getIndexType(), loc);
  Value minimumValueTokens;
  if (guardValues)
    minimumValueTokens = tkBb.addArgument(b.getIndexType(), loc);
  if (lowerer.finiteView)
    lowerer.minimumPackedTokens = {minimumValueTokens, "index"};
  tkBb.addArgument(b.getIndexType(), loc); // root_domain

  b.setInsertionPointToEnd(&tkBb);
  for(auto [i,view]:llvm::enumerate(fn.getArguments()))if(atomicViews.contains(view)){
    auto base=tkBb.getArgument(i);lowerer.atomicOrigins[view]=base;
    SmallVector<Value> args{base};
    for(auto attr:{"cpu.shape","cpu.strides"}){
      for(int64_t n:fn.getArgAttrOfType<DenseI64ArrayAttr>(i,attr).asArrayRef())args.push_back(lowerer.idx(n).v);
    }
    auto *bound=makeOp(b,loc,"task_bind_atomic_view",args,{b.getIndexType()},{b.getNamedAttr("view_type",b.getStringAttr(viewTypeStrs[i]))});
    for(auto &lane:lowerer.lanes)lane[view]={bound->getResult(0),viewTypeStrs[i]};
  }
  TaskTerm stepTerm = lowerer.idx(batch);

  auto &srcBb = space.getRegion(0).front();
  for (auto alloc : srcBb.getOps<memref::AllocaOp>()) {
    auto ty = alloc.getType();
    std::string ptr = "!weft_kernel.pointer<" + lowerer.scalarType(ty.getElementType()) + ">";
    Value buf = makeOp(b, loc, "task_local_alloc", {}, {b.getIndexType()},
                         {b.getNamedAttr("elements", b.getI64IntegerAttr(
                              ty.getNumElements() *
                              (intentdsl::cpu::isTaskPrivateBuffer(alloc) ? 1 : batch))),
                          b.getNamedAttr("alignment", b.getI64IntegerAttr(64)),
                          b.getNamedAttr("ptr_type", b.getStringAttr(ptr))})->getResult(0);
    for (auto &lane : lowerer.lanes)
      lane[alloc.getResult()] = {buf, ptr};
  }
  if (space.hasAttr("cpu.task_owner_span")) {
    TaskTerm cursor = lowerer.castOp({symLO, "index"}, "ui64");
    auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
    for (unsigned ax : intentdsl::cpu::ownerRadices(space)) {
      auto extent = lowerer.lit(std::to_string(std::max<int64_t>(1,
          lowerer.dimOf(space.getOperand(ax), "cpu.shape", axes[ax]))), "ui64");
      auto rem = lowerer.bin("mod", cursor, extent, "ui64");
      lowerer.lanes[0][srcBb.getArgument(ax)] = lowerer.castOp(rem, "index");
      cursor = lowerer.bin("div", cursor, extent, "ui64");
    }
  }
  for (auto &op : llvm::make_range(srcBb.begin(),
                                  intentdsl::cpu::taskSetupEnd(srcBb)->getIterator())) {
    if (failed(lowerer.lowerSingleOpInBlock(op, 1, 0)))
      return failure();
    for (Value value : op.getResults())
      if (auto found = lowerer.lanes.front().find(value);
          found != lowerer.lanes.front().end()) {
        TaskTerm term = found->second;
        for (auto &lane : llvm::drop_begin(lowerer.lanes))
          lane[value] = term;
      }
  }
  Operation *localBufOp = nullptr;
  for (Operation &op : srcBb) {
    if (op.getName().getStringRef() == "cpu.local_buffer") {
      localBufOp = &op;
      break;
    }
  }
  if (!localBufOp && !rvv && batch > 1) {
    auto projection = intentdsl::cpu::readProjectionOperands(space);
    auto geom = space.getAttrOfType<DictionaryAttr>("cpu.vector_panel");
    auto tile = geom ? geom.getAs<IntegerAttr>("token_tile") : IntegerAttr{};
    if (projection.scores && tile && tile.getInt() > 0) {
      auto &score = *projection.scores;
      auto &qa = lowerer.axesMap.at(score.query->getOperand(0));
      auto &ka = lowerer.axesMap.at(score.key->getOperand(0));
      auto owner = qa[qa.size() - 2];
      if (qa.back() == ka.back() && owner != ka[ka.size() - 2] &&
          ka[ka.size() - 2] != ka.back() && owner != ka.back()) {
        lowerer.separateScores = score;
        lowerer.projectionTile = tile.getInt();
        if (auto columns = geom.getAs<IntegerAttr>("value_width"))
          lowerer.projectionWidth = columns.getInt();
        lowerer.projectionOwnerAxis = owner;
      }
    }
  }
  if (localBufOp && !rvv && batch > 1) {
    auto geom = space.getAttrOfType<DictionaryAttr>("cpu.vector_panel");
    auto tile = geom ? geom.getAs<IntegerAttr>("token_tile") : IntegerAttr{};
    auto projection = intentdsl::cpu::readProjectionOperands(space);
    auto &qk = projection.scores;
    auto &pv = projection.values;
    auto stripRange = [&](scf::ForOp loop, int64_t extent) {
      auto hi = loop.getUpperBound();
      if (staticIndexVal(fn, loop.getLowerBound()) != 0)
        return false;
      if (staticIndexVal(fn, hi) == extent)
        return true;
      return hi.getDefiningOp() && hi.getDefiningOp()->hasAttr("cpu.owner_common") &&
             intentdsl::cpu::maxStaticCpuIndexVal(fn, hi) == extent;
    };
    if (pv && tile && tile.getInt() > 0 &&
        stripRange(pv->add->getParentOfType<scf::ForOp>(), pv->tokens)) {
      auto &qa = lowerer.axesMap.at(qk->query->getOperand(0));
      auto &va = lowerer.axesMap.at(pv->read->getOperand(0));
      auto owner = qa[qa.size() - 2];
      if (owner != va[va.size() - 2] && owner != va.back() &&
          va.back() != va[va.size() - 2]) {
        lowerer.separatePanel = pv;
        auto scoreLoop = qk->dot->getParentOfType<scf::ForOp>();
        auto &ka = lowerer.axesMap.at(qk->key->getOperand(0));
        if (scoreLoop.getNumRegionIterArgs() == 1 &&
            scoreLoop.getResult(0).getType().isF32() &&
            stripRange(scoreLoop, pv->tokens) &&
            qa.back() == ka.back() && owner != ka[ka.size() - 2] &&
            ka[ka.size() - 2] != ka.back() && owner != ka.back())
          lowerer.separateScores = qk;
        lowerer.projectionTile = tile.getInt();
        if (auto columns = geom.getAs<IntegerAttr>("value_width"))
          lowerer.projectionWidth = columns.getInt();
        lowerer.projectionOwnerAxis = owner;
      }
    }
  }
  if (lowerer.separateScores &&
      (lowerer.separateScores->element.isBF16() ||
       lowerer.separateScores->element.isF16())) {
    int64_t depth = lowerer.separateScores->depth;
    int64_t tokens = lowerer.projectionTile;
    lowerer.scoreDepth =
        packedScoreDepth(profile, batch, tokens, depth, std::gcd(tokens, depth));
  }
  if (localBufOp) {
    int64_t slots =
        localBufOp->getAttrOfType<IntegerAttr>("elements").getInt();
    TaskTerm oneIdx = lowerer.idx(1);
    lowerer.scoreZero = lowerer.lit("0.0", "f32");
    lowerer.scoreMask = lowerer.cmp("eq", oneIdx, oneIdx, "i1");
    lowerer.localBufs.resize(batch);
    for (int64_t l = 0; l < batch; ++l) {
      Value ptr = makeOp(b, loc, "task_local_alloc", {}, {b.getIndexType()},
                         {b.getNamedAttr("elements", b.getI64IntegerAttr(slots)),
                          b.getNamedAttr("alignment", b.getI64IntegerAttr(64)),
                          b.getNamedAttr("ptr_type", b.getStringAttr(
                                                         "!weft_kernel.pointer<f32>"))})
                      ->getResult(0);
      lowerer.localBufs[l] = {ptr, "!weft_kernel.pointer<f32>"};
    }
  }

  auto axesAttr = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  Value scalarLo = symLO;
  bool usedFlat1DSimd = false;
  if (!localBufOp && !privateColumns &&
      !guardValues && atomicViews.empty() && batch == 1 && axesAttr &&
      axesAttr.size() == 1 && srcBb.getNumArguments() == 1) {
    if (auto width =
            space.getAttrOfType<IntegerAttr>("cpu.owner_vector_lanes")) {
      const int64_t flatW = width.getInt(), wideW = 4 * flatW;
      auto ownerArg = srcBb.getArgument(0);
      bool needsIvIota = space.hasAttr("cpu.owner_vector_iota");
      SmallVector<Operation *> contigMemOps;
      // A Weft vector type carries a symbolic axis as well as an extent.
      int64_t vecAxisId = -1;
      bool compatible = true;
      for (auto &op : srcBb.without_terminator()) {
        if (!op.hasAttr("cpu.vector_member"))
          continue;
        Value mem;
        if (auto load = dyn_cast<memref::LoadOp>(op))
          mem = load.getMemref();
        else if (auto store = dyn_cast<memref::StoreOp>(op))
          mem = store.getMemref();
        else
          continue;
        auto axis = lowerer.axesMap.at(mem)[0];
        compatible &= vecAxisId < 0 || vecAxisId == axis;
        vecAxisId = axis;
        contigMemOps.push_back(&op);
      }
      if (compatible && vecAxisId >= 0) {
        // Hoist owner-invariant scalar operations once before the SIMD loops.
        for (Operation &bop : srcBb.without_terminator()) {
          bool dep = bop.hasAttr("cpu.vector_member");
          if (!dep) {
            if (failed(lowerer.lowerOp(bop, 1, 0)))
              return failure();
          }
        }

        // Hoist 1D base slices once per unique contiguous memref argument.
        llvm::DenseMap<Value, TaskTerm> baseSlices;
        for (Operation *mOp : contigMemOps) {
          Value mem = isa<memref::LoadOp>(mOp)
                          ? cast<memref::LoadOp>(mOp).getMemref()
                          : cast<memref::StoreOp>(mOp).getMemref();
          if (baseSlices.count(mem))
            continue;
          baseSlices[mem] = lowerer.sliceView(0, mem, {}, 0, false);
        }

        auto isVecTerm = [](const TaskTerm &t) {
          return StringRef(t.type).starts_with("!weft_kernel.value<");
        };
        auto elemOfVecTy = [](StringRef ty) -> StringRef {
          if (ty.starts_with("!weft_kernel.value<")) {
            auto rest = ty.drop_front(19);
            return rest.take_until([](char c) { return c == ','; });
          }
          return ty;
        };

        auto emitFlatVecWidthAt = [&](int64_t width, TaskTerm baseIv,
                                      TaskTerm iota64) {
          auto vecTyStr = [&](StringRef elemSp) {
            return "!weft_kernel.value<" + elemSp.str() + ",[" +
                   std::to_string(width) + "],[" + std::to_string(vecAxisId) +
                   "]>";
          };
          auto subSlTyOf = [&](StringRef baseTy) {
            std::string subSlTy = baseTy.str();
            if (auto brk = subSlTy.rfind(">,["); brk != std::string::npos) {
              auto cls = subSlTy.find(']', brk + 2);
              subSlTy.replace(brk + 2, cls - (brk + 2) + 1,
                              "[" + std::to_string(width) + "]");
            }
            return subSlTy;
          };
          const std::string i1VecTy = vecTyStr("i1");
          const std::string si64VecTy = vecTyStr("si64");

          llvm::DenseMap<Value, TaskTerm> vMap;
          if (needsIvIota)
            vMap[ownerArg] = lowerer.bin(
                "add", iota64, lowerer.castOp(baseIv, "si64"), si64VecTy);
          auto getTerm = [&](Value orig) -> TaskTerm {
            if (auto it = vMap.find(orig); it != vMap.end())
              return it->second;
            return lowerer.lanes[0].at(orig);
          };
          auto asVec = [&](TaskTerm t, StringRef targetVecTy) -> TaskTerm {
            return isVecTerm(t) ? t : lowerer.newVec(t, targetVecTy);
          };

          for (Operation &bop : srcBb.without_terminator()) {
            bool dep = bop.hasAttr("cpu.vector_member");
            if (!dep)
              continue;
            if (auto ld = dyn_cast<memref::LoadOp>(bop)) {
              const TaskTerm &rowSl = baseSlices.at(ld.getMemref());
              std::string vTy =
                  vecTyStr(OrderedLowerer::scalarType(ld.getType()));
              Value val =
                  makeOp(b, loc, "task_subview", {rowSl.v, baseIv.v},
                         {b.getIndexType()},
                         {b.getNamedAttr("static_extent",
                                         b.getI64IntegerAttr(width)),
                          b.getNamedAttr("slice_type",
                                         b.getStringAttr(rowSl.type)),
                          b.getNamedAttr("val_type", b.getStringAttr(vTy)),
                          b.getNamedAttr("admit", b.getBoolAttr(true))})
                      ->getResult(0);
              vMap[ld.getResult()] = {val, vTy};
              continue;
            }
            if (auto st = dyn_cast<memref::StoreOp>(bop)) {
              const TaskTerm &rowSl = baseSlices.at(st.getMemref());
              std::string subSlTy = subSlTyOf(rowSl.type);
              std::string vTy = vecTyStr(
                  OrderedLowerer::scalarType(st.getValue().getType()));
              TaskTerm valVec = asVec(getTerm(st.getValue()), vTy);
              Value subSl =
                  makeOp(b, loc, "task_subview", {rowSl.v, baseIv.v},
                         {b.getIndexType()},
                         {b.getNamedAttr("static_extent",
                                         b.getI64IntegerAttr(width)),
                          b.getNamedAttr("slice_type",
                                         b.getStringAttr(rowSl.type)),
                          b.getNamedAttr("val_type", b.getStringAttr(subSlTy)),
                          b.getNamedAttr("admit", b.getBoolAttr(false))})
                      ->getResult(0);
              makeOp(b, loc, "task_commit", {valVec.v, subSl}, {},
                     {b.getNamedAttr("val_type", b.getStringAttr(valVec.type)),
                      b.getNamedAttr("slice_type", b.getStringAttr(subSlTy))});
              continue;
            }

            StringRef opN = bop.getName().getStringRef();
            StringRef opK = bop.getName().stripDialect();
            std::string resElem =
                OrderedLowerer::scalarType(bop.getResult(0).getType());
            if (resElem == "index")
              resElem = "si64";
            std::string resVTy = vecTyStr(resElem);

            if (isa<arith::ExtFOp, arith::TruncFOp, arith::IndexCastOp,
                    arith::SIToFPOp, arith::UIToFPOp, arith::FPToSIOp>(bop)) {
              TaskTerm in = getTerm(bop.getOperand(0));
              if (isa<arith::UIToFPOp>(bop)) {
                Type inEl = bop.getOperand(0).getType();
                if (!inEl.isInteger(1)) {
                  std::string uSc =
                      "ui" + std::to_string(inEl.isIndex()
                                                ? 64
                                                : inEl.getIntOrFloatBitWidth());
                  in = lowerer.castOp(in, isVecTerm(in) ? vecTyStr(uSc) : uSc);
                }
              }
              vMap[bop.getResult(0)] =
                  !isVecTerm(in)
                      ? lowerer.castOp(in, OrderedLowerer::scalarType(
                                               bop.getResult(0).getType()))
                      : (in.type == resVTy ? in : lowerer.castOp(in, resVTy));
              continue;
            }
            if (isa<math::ExpOp, math::Exp2Op, math::LogOp, math::SqrtOp,
                    math::RsqrtOp>(bop)) {
              TaskTerm in = getTerm(bop.getOperand(0));
              if (isa<math::Exp2Op>(bop) && rvv) {
                TaskTerm scaled = lowerer.bin(
                    "mul", in, lowerer.lit("0.693147182", "f32"), in.type);
                vMap[bop.getResult(0)] = lowerer.unaryOp("exp", scaled);
              } else {
                vMap[bop.getResult(0)] = lowerer.unaryOp(opK, in);
              }
              continue;
            }
            if (auto selOp = dyn_cast<arith::SelectOp>(bop)) {
              TaskTerm cT = getTerm(selOp.getCondition());
              TaskTerm tT = getTerm(selOp.getTrueValue());
              TaskTerm fT = getTerm(selOp.getFalseValue());
              vMap[bop.getResult(0)] = lowerer.sel(
                  asVec(cT, i1VecTy), asVec(tT, resVTy), asVec(fT, resVTy),
                  resVTy);
              continue;
            }
            if (auto ci = dyn_cast<arith::CmpIOp>(bop)) {
              TaskTerm a = getTerm(ci.getLhs()), r = getTerm(ci.getRhs());
              if (a.type == "index")
                a = lowerer.castOp(a, "si64");
              if (r.type == "index")
                r = lowerer.castOp(r, "si64");
              StringRef pred = "eq";
              switch (ci.getPredicate()) {
              case arith::CmpIPredicate::eq: pred = "eq"; break;
              case arith::CmpIPredicate::ne: pred = "ne"; break;
              case arith::CmpIPredicate::slt:
              case arith::CmpIPredicate::ult: pred = "lt"; break;
              case arith::CmpIPredicate::sle:
              case arith::CmpIPredicate::ule: pred = "le"; break;
              case arith::CmpIPredicate::sgt:
              case arith::CmpIPredicate::ugt: pred = "gt"; break;
              case arith::CmpIPredicate::sge:
              case arith::CmpIPredicate::uge: pred = "ge"; break;
              }
              vMap[bop.getResult(0)] = lowerer.cmp(pred, a, r, i1VecTy);
              continue;
            }
            if (auto cf = dyn_cast<arith::CmpFOp>(bop)) {
              TaskTerm a = getTerm(cf.getLhs()), r = getTerm(cf.getRhs());
              vMap[bop.getResult(0)] =
                  lowerer.cmp(floatPredicate(cf.getPredicate()), a, r, i1VecTy);
              continue;
            }
            TaskTerm a = getTerm(bop.getOperand(0)),
                     r = getTerm(bop.getOperand(1));
            if (a.type == "index")
              a = lowerer.castOp(a, "si64");
            if (r.type == "index")
              r = lowerer.castOp(r, "si64");
            StringRef tok = llvm::StringSwitch<StringRef>(opN)
                                .Cases("arith.addf", "arith.addi", "add")
                                .Cases("arith.subf", "arith.subi", "sub")
                                .Cases("arith.mulf", "arith.muli", "mul")
                                .Case("arith.divf", "div")
                                .Cases("arith.maxnumf", "arith.maximumf", "max")
                                .Cases("arith.minnumf", "arith.minimumf", "min")
                                .Case("arith.andi", "and")
                                .Case("arith.ori", "or")
                                .Case("arith.xori", "xor")
                                .Default("add");
            std::string outTy =
                vecTyStr(elemOfVecTy(isVecTerm(a) ? a.type : r.type));
            vMap[bop.getResult(0)] =
                lowerBinary(lowerer, bop, tok, a, r, outTy);
          }
        };

        auto makeIota64 = [&](int64_t width) -> TaskTerm {
          if (!needsIvIota)
            return {};
          std::string idxTy = "!weft_kernel.value<index,[" +
                              std::to_string(width) + "],[" +
                              std::to_string(vecAxisId) + "]>";
          std::string si64Ty = "!weft_kernel.value<si64,[" +
                               std::to_string(width) + "],[" +
                               std::to_string(vecAxisId) + "]>";
          Value io =
              makeOp(b, loc, "task_iota", {}, {b.getIndexType()},
                     {b.getNamedAttr("start", b.getI64IntegerAttr(0)),
                      b.getNamedAttr("end", b.getI64IntegerAttr(width)),
                      b.getNamedAttr("val_type", b.getStringAttr(idxTy))})
                  ->getResult(0);
          return lowerer.castOp({io, idxTy}, si64Ty);
        };

        TaskTerm loT{symLO, "index"}, hiT{symHI, "index"};
        TaskTerm c0 = lowerer.idx(0), cW = lowerer.idx(flatW),
                 c4W = lowerer.idx(wideW);
        TaskTerm iotaW64 = makeIota64(flatW);
        TaskTerm curLo = loT;
        if (owners >= wideW) {
          TaskTerm span = lowerer.bin("sub", hiT, loT, "index");
          TaskTerm ge4W = lowerer.cmp(
              "ge", lowerer.castOp(span, "si64"),
              lowerer.lit(std::to_string(wideW), "si64"), "i1");
          TaskTerm span4 = lowerer.sel(
              ge4W,
              lowerer.bin("mul", lowerer.bin("div", span, c4W, "index"), c4W,
                          "index"),
              c0, "index");
          TaskTerm vecEnd4 = lowerer.bin("add", loT, span4, "index");

          Operation *vFor4 =
              makeOp(b, loc, "task_for", {symLO, vecEnd4.v, c4W.v}, {},
                     {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
          {
            Block &vBb4 = vFor4->getRegion(0).emplaceBlock();
            TaskTerm iv4{vBb4.addArgument(b.getIndexType(), loc), "index"};
            OpBuilder::InsertionGuard g4(b);
            b.setInsertionPointToEnd(&vBb4);
            for (int64_t u = 0; u < 4; ++u) {
              TaskTerm uIv = (u == 0)
                                 ? iv4
                                 : lowerer.bin("add", iv4,
                                               lowerer.idx(u * flatW), "index");
              emitFlatVecWidthAt(flatW, uIv, iotaW64);
            }
            makeOp(b, loc, "task_yield", {}, {},
                   {b.getNamedAttr("val_types", b.getArrayAttr({}))});
          }
          curLo = vecEnd4;
        }

        TaskTerm remSpan = lowerer.bin("sub", hiT, curLo, "index");
        TaskTerm geW = lowerer.cmp("ge", lowerer.castOp(remSpan, "si64"),
                                   lowerer.lit(std::to_string(flatW), "si64"),
                                   "i1");
        TaskTerm span1 = lowerer.sel(
            geW,
            lowerer.bin("mul", lowerer.bin("div", remSpan, cW, "index"), cW,
                        "index"),
            c0, "index");
        TaskTerm vecEnd1 = lowerer.bin("add", curLo, span1, "index");

        Operation *vFor1 =
            makeOp(b, loc, "task_for", {curLo.v, vecEnd1.v, cW.v}, {},
                   {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
        {
          Block &vBb1 = vFor1->getRegion(0).emplaceBlock();
          TaskTerm iv1{vBb1.addArgument(b.getIndexType(), loc), "index"};
          OpBuilder::InsertionGuard g1(b);
          b.setInsertionPointToEnd(&vBb1);
          emitFlatVecWidthAt(flatW, iv1, iotaW64);
          makeOp(b, loc, "task_yield", {}, {},
                 {b.getNamedAttr("val_types", b.getArrayAttr({}))});
        }

        scalarLo = vecEnd1.v;
        usedFlat1DSimd = true;
      }
    }
  }

  Operation *ownerFor =
      makeOp(b, loc, "task_for", {scalarLo, symHI, stepTerm.v}, {},
             {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
  Block &oBb = ownerFor->getRegion(0).emplaceBlock();
  Value ownerIv = oBb.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToEnd(&oBb);

  // Host task intervals are nonnegative. Unsigned radix digits preserve the
  // axis bounds through scalar division and remainder in the native compiler.
  TaskTerm cursor = lowerer.castOp({ownerIv, "index"}, "ui64");
  if (batch > 1)
    cursor = lowerer.bin("div", cursor,
                         lowerer.lit(std::to_string(batch), "ui64"), "ui64");
  auto radices = intentdsl::cpu::ownerRadices(space);
  for (auto [pos, ax] : llvm::enumerate(radices)) {
    int64_t fullExt = std::max<int64_t>(
        1, lowerer.dimOf(space.getOperand(ax), "cpu.shape", axesAttr[ax]));
    auto padded = pos == 0 ? space.getAttrOfType<IntegerAttr>("cpu.owner_pitch")
                           : IntegerAttr{};
    int64_t radixExt = (pos == 0 && batch > 1)
                           ? ((padded ? padded.getInt() : fullExt) / batch)
                           : fullExt;
    TaskTerm d = lowerer.lit(std::to_string(radixExt), "ui64");
    TaskTerm rem =
        lowerer.castOp(lowerer.bin("mod", cursor, d, "ui64"), "index");
    cursor = lowerer.bin("div", cursor, d, "ui64");
    TaskTerm baseCoord =
        (pos == 0 && batch > 1) ? lowerer.bin("mul", rem, stepTerm, "index")
                                : rem;
    if (padded) {
      auto last = lowerer.idx(fullExt - batch);
      baseCoord = lowerer.sel(lowerer.cmp("lt", baseCoord, last, "i1"),
                              baseCoord, last, "index");
    }
    for (int64_t l = 0; l < batch; ++l) {
      TaskTerm laneCoord = (pos == 0 && batch > 1 && l > 0)
                               ? lowerer.bin("add", baseCoord, lowerer.idx(l),
                                             "index")
                               : baseCoord;
      lowerer.lanes[l][srcBb.getArgument(ax)] = laneCoord;
    }
  }

  if (failed(productFold ? lowerProductFold(lowerer, srcBb, *productFold, foldTile[1])
                         : lowerer.lowerBlock(srcBb, batch, 0)))
    return failure();
  makeOp(b, loc, "task_yield", {}, {},
         {b.getNamedAttr("val_types", b.getArrayAttr({}))});
  b.setInsertionPointToEnd(&tkBb);
  makeOp(b, loc, "end");
  intentdsl::wefthost::fixWeftTaskBlockArgTypes(prog->getRegion(0));
  if (failed(realizeOrderedContractions(*tk, profile)))
    return failure();

  int64_t targetCausalGrain =
      std::max<int64_t>((owners >= 2048 ? 64 : 16), batch);
  int64_t flatTargetGrain = int64_t(
      llvm::bit_floor(uint64_t(std::max<int64_t>(grain, owners / 8))));
  int64_t hostGrain =
      usedFlat1DSimd
          ? std::max<int64_t>(grain, std::min<int64_t>(65536, flatTargetGrain))
          : ((!space.hasAttr("cpu.owner_pitch") &&
              lowerer.anyTightenedCausalLoop && grain > targetCausalGrain &&
              grain % targetCausalGrain == 0)
                 ? targetCausalGrain
                 : grain);
  if (auto span = space.getAttrOfType<IntegerAttr>("cpu.task_owner_span"))
    hostGrain = span.getInt();
  prog->setAttr("grain", b.getI64IntegerAttr(hostGrain));
  // Region 1: host.c
  SmallVector<Attribute> hostArgTypes;
  for (auto arg : fn.getArguments())
    hostArgTypes.push_back(TypeAttr::get(arg.getType()));

  Block &hOuter = prog->getRegion(1).emplaceBlock();
  b.setInsertionPointToEnd(&hOuter);
  Operation *hFn = makeOp(
      b, loc, "host_owner_fn", {}, {},
      {b.getNamedAttr("arg_types", b.getArrayAttr(hostArgTypes)),
       b.getNamedAttr("owners", b.getI64IntegerAttr(owners)),
       b.getNamedAttr("grain", b.getI64IntegerAttr(hostGrain))},
      1);
  makeOp(b, loc, "end");

  Block &hFnBb = hFn->getRegion(0).emplaceBlock();
  SmallVector<Value> hostSlotArgs;
  SmallVector<SmallVector<Value, 4>> slotStrideArgs(fn.getNumArguments());
  for (auto [i, arg] : llvm::enumerate(fn.getArguments())) {
    hostSlotArgs.push_back(hFnBb.addArgument(arg.getType(), loc));
    if (auto mt = dyn_cast<MemRefType>(arg.getType())) {
      int rank = mt.getRank();
      if (rank > 2)
        for (int j = 0; j < rank - 1; ++j)
          hFnBb.addArgument(b.getIndexType(), loc);
      for (int j = 0; j < rank; ++j)
        slotStrideArgs[i].push_back(hFnBb.addArgument(b.getIndexType(), loc));
    }
  }
  for (int j = 0; j < 4; ++j)
    hFnBb.addArgument(b.getIndexType(), loc); // rows, columns, grain, panel
  Value workersVal = hFnBb.addArgument(b.getIndexType(), loc);

  b.setInsertionPointToEnd(&hFnBb);
  makeOp(b, loc, "end");
  b.setInsertionPoint(hFnBb.getTerminator());

  intentdsl::cpu::HostBuilder host(b, loc, "weft_host");
  Value z0 = host.index(0), c1 = host.index(1);
  Value countVal = host.index(owners), tileVal = host.index(hostGrain);
  bool dynamic = lowerer.anyTightenedCausalLoop;
  Value chunksVal =
      dynamic ? host.index((owners + hostGrain - 1) / hostGrain) : Value{};
  Value parallelIf = b.create<arith::AndIOp>(
      loc, b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, workersVal, c1),
      dynamic ? b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                        chunksVal, c1)
              : b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                        countVal, tileVal));

  Value partialVal;
  if (privateColumns) {
    partialVal = makeOp(b, loc, "host_init_partial",
                        {hostSlotArgs[privateColumns[0]]}, {b.getIndexType()},
                        {b.getNamedAttr("elements",
                                        b.getI64IntegerAttr(privateColumns[1]))})
                     ->getResult(0);
  }

  // The single-instance ABI bypasses Weft's grid launcher. End the same
  // thread-local oneDNN context before returning an OpenMP worker to its pool.
  bool managed = tkBb.walk([](Operation *op) {
    auto engine = op->getAttrOfType<StringAttr>("engine");
    return op->getName().getStringRef() == "weft_host.task_contract" &&
                   engine && engine.getValue() != "vector"
               ? WalkResult::interrupt()
               : WalkResult::advance();
  }).wasInterrupted();
  if (managed) {
    hFn->setAttr("checked_tasks", b.getUnitAttr());
    auto *team = makeOp(
        b, loc, "host_omp_parallel", {workersVal, parallelIf}, {},
        {b.getNamedAttr("has_num_threads", b.getBoolAttr(true)),
         b.getNamedAttr("has_if_cond", b.getBoolAttr(true)),
         b.getNamedAttr("release_hw_ctx", b.getBoolAttr(true))},
        1);
    Block &teamBb = team->getRegion(0).emplaceBlock();
    b.setInsertionPointToEnd(&teamBb);
    makeOp(b, loc, "end");
    b.setInsertionPoint(teamBb.getTerminator());
  }
  SmallVector<Value, 6> ompOps{z0, dynamic ? chunksVal : countVal,
                               dynamic ? c1 : tileVal};
  if (!managed) {
    ompOps.push_back(privateColumns ? countVal : workersVal);
    ompOps.push_back(parallelIf);
  }
  if (privateColumns)
    ompOps.push_back(partialVal);
  SmallVector<NamedAttribute, 10> ompAttrs{
      b.getNamedAttr("parallel", b.getBoolAttr(!managed)),
      b.getNamedAttr("simd", b.getBoolAttr(false)),
      b.getNamedAttr("x86_simd", b.getBoolAttr(false)),
      b.getNamedAttr("schedule",
                     b.getStringAttr(dynamic ? "dynamic" : "static")),
      b.getNamedAttr("has_num_threads", b.getBoolAttr(!managed)),
      b.getNamedAttr("has_if_cond", b.getBoolAttr(!managed)),
      b.getNamedAttr("has_or_reduction", b.getBoolAttr(false))};
  if (!usedFlat1DSimd)
    ompAttrs.push_back(b.getNamedAttr("chunk_size", b.getI64IntegerAttr(1)));
  if (privateColumns)
    ompAttrs.push_back(b.getNamedAttr("private_columns", privateColumns));
  bool direct = !managed && !privateColumns && !guardValues && owners > 0 &&
                owners <= hostGrain;
  Operation *pOwners = direct ? nullptr
                             : makeOp(b, loc, "host_omp_for", ompOps, {}, ompAttrs, 1);
  if (managed)
    makeOp(b, loc, "host_collect_task_status");

  Value loopIv = z0;
  if (pOwners) {
    Block &pBb = pOwners->getRegion(0).emplaceBlock();
    loopIv = pBb.addArgument(b.getIndexType(), loc);
    b.setInsertionPointToEnd(&pBb);
    makeOp(b, loc, "end");
    b.setInsertionPoint(pBb.getTerminator());
  }

  Value loBase = dynamic && !direct
                     ? b.create<arith::MulIOp>(loc, loopIv, tileVal)
                     : loopIv;
  Value loVal = makeOp(b, loc, "host_def_i64", {loBase}, {b.getIndexType()},
                       {b.getNamedAttr("is_mut", b.getBoolAttr(false))})
                    ->getResult(0);
  Value hiBase = direct ? countVal : b.create<arith::MinSIOp>(
      loc, countVal, b.create<arith::AddIOp>(loc, loBase, tileVal)).getResult();
  Value hiVal = makeOp(b, loc, "host_def_i64", {hiBase}, {b.getIndexType()},
                       {b.getNamedAttr("is_mut", b.getBoolAttr(false))})
                    ->getResult(0);

  SmallVector<Value> callOps;
  for (unsigned i = 0; i < fn.getNumArguments(); ++i) {
    bool partial = privateColumns && privateColumns[0] == int64_t(i);
    callOps.push_back(partial ? partialVal : hostSlotArgs[i]);
  }
  callOps.push_back(loVal);
  callOps.push_back(hiVal);
  SmallVector<NamedAttribute, 4> callAttrs{
      b.getNamedAttr("callee", FlatSymbolRefAttr::get(ctx, "owner_task")),
      b.getNamedAttr("num_slots", b.getI64IntegerAttr(fn.getNumArguments())),
      b.getNamedAttr("empty_extent", b.getBoolAttr(emptyExtent))};
  if (guardValues) {
    auto slot = cast<BlockArgument>(lowerer.finiteView).getArgNumber();
    auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape");
    callAttrs.push_back(
        b.getNamedAttr("finite_slot", b.getI64IntegerAttr(slot)));
    callOps.push_back(host.index(dims[dims.size() - 2]));
  }
  for (auto [sIdx, dIdx] : stridedArgIndices)
    callOps.push_back(slotStrideArgs[sIdx][dIdx]);
  auto *call = makeOp(b, loc, "host_call_owner_task", callOps, {}, callAttrs);

  if (guardValues && !managed) {
    auto slot = cast<BlockArgument>(lowerer.finiteView).getArgNumber();
    auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape").asArrayRef();
    int64_t elements = std::accumulate(dims.begin(), dims.end(), int64_t(1),
                                       std::multiplies<>());
    scanInvocationValues(*pOwners, *call, hostSlotArgs[slot], elements);
  }

  if (managed) {
    auto geometry = space.getAttrOfType<DictionaryAttr>("cpu.vector_panel");
    auto slots = geometry ? geometry.getAs<DenseI64ArrayAttr>("packed_slots")
                          : DenseI64ArrayAttr{};
    if (slots)
      lowerInvocationPanels(fn, *prog, *tk, *pOwners->getParentOp(), slots,
                            lowerer.axesMap);
  }
  bool refreshedAccess = false;
  for (unsigned i = 0; i < fn.getNumArguments(); ++i) {
    if (tkBb.getArgument(i).use_empty() &&
        cast<StringAttr>(argAccess[i]).getValue() != "none") {
      argAccess[i] = b.getStringAttr("none");
      refreshedAccess = true;
    }
  }
  if (refreshedAccess)
    tk->setAttr("arg_access", b.getArrayAttr(argAccess));
  return success();
}

namespace {
struct RealizeOwnerTask : RewritePattern {
  RealizeOwnerTask(MLIRContext *ctx, const TargetProfile &profile)
      : RewritePattern("cpu.owner_task", 1, ctx), profile(profile) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rw) const override {
    auto *facts = profile.services.get<intentdsl::CallFacts>();
    auto *record = profile.services.get<RecordFields>();
    if (!facts || !record)
      return rw.notifyMatchFailure(op, "missing Weft call facts or target record");
    // Panel legalization runs its own pattern driver while building the
    // program. Publish the completed program after its internal rewrites.
    OpBuilder build(op);
    if (failed(lowerWeftOrdered(*op, build, *facts, record->grouped, profile))) {
      if (auto *program = op->getPrevNode();
          program && program->getName().getStringRef() == "weft_host.owner_program")
        program->erase();
      return failure();
    }
    rw.getListener()->notifyOperationInserted(op->getPrevNode(), {});
    intentdsl::cpu::narrowMaterializedAddresses(op->getParentOfType<ModuleOp>());
    rw.setInsertionPoint(op);
    auto done = rw.create<arith::ConstantIndexOp>(op->getLoc(), 0);
    done->setAttr("cpu.synchronous_completion", rw.getUnitAttr());
    rw.replaceOp(op, done.getResult());
    return success();
  }

  const TargetProfile &profile;
};
} // namespace

void registerOwnerTaskPatterns(Unit &unit, DialectGate &gate) {
  gate.illegalOps.insert("cpu.owner_task");
  gate.illegalOps.insert("cpu.join");
  unit.patterns.push_back(
      {{"owner-task", "weft@realized", PatternKind::Rewrite,
        {"cpu.owner_task", "cpu.join"},
        [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &profile) {
          patterns.add<RealizeOwnerTask>(patterns.getContext(), profile);
          patterns.add<intentdsl::cpu::JoinSynchronousTask>(patterns.getContext());
        }, true, {},
        [](DialectRegistry &r) {
          r.insert<intentdsl::wefthost::WeftHostDialect, arith::ArithDialect>();
        }}, COMPILERINFRA_SOURCE});
}

bool hasWeftOwnerProgram(ModuleOp m) {
  auto funcs = m.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return false;
  auto fn = *funcs.begin();
  return !fn.empty() && !fn.front().empty() &&
         fn.front().front().getName().getStringRef() ==
             "weft_host.owner_program";
}

llvm::Error describeWeftOrderedPackage(func::FuncOp fn, Operation &prog,
                                       llvm::raw_ostream &os) {
  auto abiAttr = fn->getAttrOfType<StringAttr>("kir.abi");
  auto parsedAbi = llvm::json::parse(abiAttr.getValue());
  if (!parsedAbi)
    return parsedAbi.takeError();
  llvm::json::Array shapeParams;
  for (Attribute a : prog.getAttrOfType<ArrayAttr>("shape_parameters"))
    shapeParams.push_back(cast<FlatSymbolRefAttr>(a).getValue().str());
  llvm::json::Array ranks;
  for (int64_t r :
       prog.getAttrOfType<DenseI64ArrayAttr>("task_ranks").asArrayRef())
    ranks.push_back(r);
  llvm::json::Array compact;
  for (int64_t c :
       prog.getAttrOfType<DenseI64ArrayAttr>("contiguous_slots").asArrayRef())
    compact.push_back(c);

  int64_t grain = prog.getAttrOfType<IntegerAttr>("grain").getInt();
  llvm::json::Object obj{
      {"version", 3},
      {"abi", std::move(*parsedAbi)},
      {"native_symbol", "owner_task_instance"},
      {"shape_parameters", std::move(shapeParams)},
      {"task_ranks", std::move(ranks)},
      {"domain", intentdsl::publishDomain(fn)},
      {"rows",
       llvm::json::Array{llvm::json::Object{{"grain", grain}, {"columns", 1}}}}};
  auto physical=*obj.getArray("abi");bool needsSlots=false;
  for(auto [i,slot]:llvm::enumerate(physical)){
    auto dtype=slot.getAsObject()->getString("dtype");Type element=getElementTypeOrSelf(fn.getArgument(i));
    if(!prog.getAttrOfType<DenseI64ArrayAttr>("task_ranks")[i] && isa<MemRefType>(fn.getArgument(i).getType())){
      (*slot.getAsObject())["kind"]="pointer";needsSlots=true;
    }
    if(element.isSignlessInteger(8) && (dtype=="u8" || dtype=="f8e4m3fn" || dtype=="f8e5m2")) {
      (*slot.getAsObject())["dtype"]="i8"; needsSlots=true;
    }
    if(dtype=="index" || (dtype=="u64" && element.isSignlessInteger(64)) || (dtype=="u32" && element.isSignlessInteger(32))){
      (*slot.getAsObject())["dtype"]=element.isInteger(32)?"i32":"i64"; needsSlots=true;
    }
  }
  if(needsSlots)obj["task_slots"]=std::move(physical);
  if (!compact.empty())
    obj["contiguous_slots"] = std::move(compact);
  if (auto rates = fn->getAttrOfType<DenseF64ArrayAttr>("cpu.fold_rates"))
    obj["fold_rates"] = llvm::json::Array(rates.asArrayRef());
  os << llvm::json::Value(std::move(obj));
  return llvm::Error::success();
}

LogicalResult verifyWeftOrdered(ModuleOp m, const TargetProfile &p,
                                bool callable) {
  auto fn = *m.getOps<func::FuncOp>().begin();
  if (failed(
          intentdsl::cpu::verifyColumnReduction(fn, "weft_host.host_omp_for")))
    return failure();
  auto &prog = fn.front().front();
  if (prog.getNumRegions() != 2 || prog.getRegion(0).empty() ||
      prog.getRegion(1).empty())
    return prog.emitError("incomplete weft_host.owner_program regions");

  if (failed(
          intentdsl::cpu::verifyMaterializedAddresses(fn, "weft_host.address")))
    return failure();

  if (failed(weftTerminalPrinter().verify(m, p)))
    return failure();

  if (callable) {
    if (fn->getAttrOfType<StringAttr>("weft_host.entry") != "intent_entry")
      return fn.emitError("missing synchronous Weft ordered host entry");
    llvm::SmallVector<char> expected;
    llvm::raw_svector_ostream os(expected);
    if (auto err = describeWeftOrderedPackage(fn, prog, os))
      return fn.emitError() << llvm::toString(std::move(err)), failure();
    auto pkg = m->getAttrOfType<StringAttr>("weft_host.package");
    if (!pkg || pkg.getValue() != StringRef(expected.data(), expected.size()))
      return fn.emitError(
                 "weft_host.package disagrees with verified ordered ABI"),
             failure();
  }
  return success();
}
} // namespace CI_UNIT_NAMESPACE
