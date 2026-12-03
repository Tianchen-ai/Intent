#include "Ordered.h"
#include "../ir/WeftTypes.h"
#include "Arithmetic.h"
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/OnlineNormalization.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/execution/cpu/ir/ColumnFold.h"
#include "intentdsl/levels/execution/cpu/ir/FoldProducts.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/RepeatedScore.h"
#include "intentdsl/levels/execution/cpu/ir/WeightExp.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include <map>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;

bool canNarrowWeftAddress(Operation &op);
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

struct TightenedLoopBound {
  Value cmpResult;
  Value boundVal;
  bool inclusive = false;
  bool hasBufferStore = false;
};

std::optional<int64_t> staticIndexVal(func::FuncOp fn, Value v) {
  if (auto c = v.getDefiningOp<arith::ConstantOp>())
    if (auto ia = dyn_cast<IntegerAttr>(c.getValue()))
      return ia.getInt();
  if (auto d = v.getDefiningOp<memref::DimOp>())
    if (auto idx = d.getConstantIndex())
      if (auto ba = dyn_cast<BlockArgument>(d.getSource()))
        return fn.getArgAttrOfType<DenseI64ArrayAttr>(ba.getArgNumber(),
                                                      "cpu.shape")[*idx];
  return std::nullopt;
}

std::optional<int64_t> maxStaticIndexVal(func::FuncOp fn, Value v) {
  if (auto s = staticIndexVal(fn, v))
    return s;
  if (auto sel = v.getDefiningOp<arith::SelectOp>()) {
    if (auto cmp = sel.getCondition().getDefiningOp<arith::CmpIOp>()) {
      auto p = cmp.getPredicate();
      bool isMin = ((p == arith::CmpIPredicate::slt ||
                     p == arith::CmpIPredicate::sle ||
                     p == arith::CmpIPredicate::ult ||
                     p == arith::CmpIPredicate::ule) &&
                    cmp.getLhs() == sel.getTrueValue() &&
                    cmp.getRhs() == sel.getFalseValue()) ||
                   ((p == arith::CmpIPredicate::sgt ||
                     p == arith::CmpIPredicate::sge ||
                     p == arith::CmpIPredicate::ugt ||
                     p == arith::CmpIPredicate::uge) &&
                    cmp.getLhs() == sel.getFalseValue() &&
                    cmp.getRhs() == sel.getTrueValue());
      if (isMin) {
        auto a = maxStaticIndexVal(fn, sel.getTrueValue());
        auto b = maxStaticIndexVal(fn, sel.getFalseValue());
        if (a && b)
          return std::min(*a, *b);
        return a ? a : b;
      }
    }
  }
  return std::nullopt;
}

bool isStaticMultipleOf(func::FuncOp fn, Value v, int64_t m) {
  if (m <= 1)
    return true;
  if (auto s = staticIndexVal(fn, v))
    return *s >= 0 && *s % m == 0;
  if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
    auto a = staticIndexVal(fn, mul.getLhs());
    auto b = staticIndexVal(fn, mul.getRhs());
    return (a && *a >= 0 && *a % m == 0) || (b && *b >= 0 && *b % m == 0);
  }
  if (auto sel = v.getDefiningOp<arith::SelectOp>())
    return isStaticMultipleOf(fn, sel.getTrueValue(), m) &&
           isStaticMultipleOf(fn, sel.getFalseValue(), m);
  return false;
}

bool isZeroFloatConst(Value v) {
  auto cst = v.getDefiningOp<arith::ConstantOp>();
  if (!cst)
    return false;
  if (auto fa = dyn_cast<FloatAttr>(cst.getValue()))
    return fa.getValue().isZero();
  return false;
}

bool isOneFloatConst(Value v) {
  auto cst = v.getDefiningOp<arith::ConstantOp>();
  if (!cst)
    return false;
  if (auto fa = dyn_cast<FloatAttr>(cst.getValue()))
    return fa.getValue().isExactlyValue(1.0);
  return false;
}

bool isNegInfConst(Value v) {
  auto cst = v.getDefiningOp<arith::ConstantOp>();
  if (!cst)
    return false;
  if (auto fa = dyn_cast<FloatAttr>(cst.getValue()))
    return fa.getValue().isNegative() && fa.getValue().isInfinity();
  return false;
}

bool isNegInfWhenFalse(Value v, Value cond) {
  if (auto sel = v.getDefiningOp<arith::SelectOp>())
    return sel.getCondition() == cond && isNegInfConst(sel.getFalseValue());
  if (auto ifOp = v.getDefiningOp<scf::IfOp>())
    if (ifOp.getCondition() == cond && !ifOp.getElseRegion().empty() &&
        ifOp.getNumResults() == 1)
      return isNegInfConst(ifOp.elseYield().getOperand(0));
  return false;
}

bool isZeroWhenFalse(Value v, Value cond) {
  if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto fa = dyn_cast<FloatAttr>(cst.getValue()))
      return fa.getValue().isZero();
    return false;
  }
  if (auto sel = v.getDefiningOp<arith::SelectOp>())
    return sel.getCondition() == cond &&
           isZeroWhenFalse(sel.getFalseValue(), cond);
  if (auto ifOp = v.getDefiningOp<scf::IfOp>())
    if (ifOp.getCondition() == cond && !ifOp.getElseRegion().empty() &&
        ifOp.getNumResults() == 1)
      return isZeroWhenFalse(ifOp.elseYield().getOperand(0), cond);
  if (auto ext = v.getDefiningOp<arith::ExtFOp>())
    return isZeroWhenFalse(ext.getIn(), cond);
  if (auto tr = v.getDefiningOp<arith::TruncFOp>())
    return isZeroWhenFalse(tr.getIn(), cond);
  if (Operation *def = v.getDefiningOp()) {
    if (def->getName().stripDialect() == "lane_splat")
      return isZeroWhenFalse(def->getOperand(0), cond);
    if (auto mul = dyn_cast<arith::MulFOp>(def))
      return isZeroWhenFalse(mul.getLhs(), cond) ||
             isZeroWhenFalse(mul.getRhs(), cond);
  }
  return false;
}

bool preservesIterArgWhenFalse(Value yielded, Value iterArg, Value cond) {
  if (yielded == iterArg)
    return true;
  if (auto sel = yielded.getDefiningOp<arith::SelectOp>())
    if (sel.getCondition() == cond && sel.getFalseValue() == iterArg)
      return true;
  if (auto ifOp = yielded.getDefiningOp<scf::IfOp>()) {
    if (ifOp.getCondition() == cond && !ifOp.getElseRegion().empty()) {
      for (auto [res, elseVal] :
           llvm::zip(ifOp.getResults(), ifOp.elseYield().getOperands()))
        if (res == yielded && elseVal == iterArg)
          return true;
    }
  }
  if (Operation *def = yielded.getDefiningOp()) {
    StringRef n = def->getName().getStringRef();
    if (n == "arith.maximumf" || n == "arith.maxnumf") {
      if (def->getOperand(0) == iterArg &&
          isNegInfWhenFalse(def->getOperand(1), cond))
        return true;
      if (def->getOperand(1) == iterArg &&
          isNegInfWhenFalse(def->getOperand(0), cond))
        return true;
    }
    if (n == "arith.addf") {
      if (def->getOperand(0) == iterArg &&
          isZeroWhenFalse(def->getOperand(1), cond))
        return true;
      if (def->getOperand(1) == iterArg &&
          isZeroWhenFalse(def->getOperand(0), cond))
        return true;
    }
  }
  return false;
}

std::optional<TightenedLoopBound> analyzeCausalLoop(func::FuncOp fn,
                                                    scf::ForOp loop) {
  if (staticIndexVal(fn, loop.getStep()) != 1 || loop.getInitArgs().empty())
    return std::nullopt;
  bool hasBufStore = false;
  bool unsafeEffect =
      loop.getBody()
          ->walk([&](Operation *op) {
            if (op == loop.getBody()->getTerminator())
              return WalkResult::advance();
            StringRef n = op->getName().getStringRef();
            if (isa<scf::ForOp>(op))
              return WalkResult::interrupt();
            if (isa<scf::IfOp, scf::YieldOp>(op))
              return WalkResult::advance();
            if (n == "cpu.buffer_store") {
              hasBufStore = true;
              return WalkResult::advance();
            }
            if (n == "cpu.buffer_load" || isa<memref::LoadOp, memref::DimOp>(op) ||
                op->getName().stripDialect() == "slice_read" ||
                isMemoryEffectFree(op))
              return WalkResult::advance();
            return WalkResult::interrupt();
          })
          .wasInterrupted();
  if (unsafeEffect)
    return std::nullopt;

  Value iv = loop.getInductionVar();
  auto yieldOp = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  auto isLoopInvariant = [&](Value v) {
    if (auto ba = dyn_cast<BlockArgument>(v))
      return ba.getOwner() != loop.getBody();
    if (Operation *def = v.getDefiningOp())
      return !loop->isProperAncestor(def);
    return false;
  };

  for (auto cmpOp : loop.getBody()->getOps<arith::CmpIOp>()) {
    Value boundVal;
    bool inclusive = false;
    auto pred = cmpOp.getPredicate();
    if (cmpOp.getLhs() == iv && isLoopInvariant(cmpOp.getRhs())) {
      if (pred == arith::CmpIPredicate::sle) {
        boundVal = cmpOp.getRhs();
        inclusive = true;
      } else if (pred == arith::CmpIPredicate::slt) {
        boundVal = cmpOp.getRhs();
        inclusive = false;
      }
    } else if (cmpOp.getRhs() == iv && isLoopInvariant(cmpOp.getLhs())) {
      if (pred == arith::CmpIPredicate::sge) {
        boundVal = cmpOp.getLhs();
        inclusive = true;
      }
    }
    if (!boundVal || !boundVal.getType().isIndex())
      continue;
    bool allPreserved = true;
    for (auto [yVal, iterArg] :
         llvm::zip(yieldOp.getOperands(), loop.getRegionIterArgs())) {
      if (!preservesIterArgWhenFalse(yVal, iterArg, cmpOp.getResult())) {
        allPreserved = false;
        break;
      }
    }
    if (allPreserved)
      return TightenedLoopBound{cmpOp.getResult(), boundVal, inclusive,
                                hasBufStore};
  }
  return std::nullopt;
}

struct TiledTwoPassPlan {
  StringAttr scoreEngine, valueEngine;
  bool fusedScore = false;
  arith::FastMathFlagsAttr accumulatorFlags;
  int64_t innerAx = -1;
  int64_t tokenTile = 0, valueWidth = 0;
  Operation *qReadOp = nullptr;
  Operation *qExtOp = nullptr;
  Value qMem;
  int64_t qOwnMemAx = -1, qVecMemAx = -1, D = 0, axOwn = -1, axD = -1;
  Value scaleVal;
  Value outerScaleVal;
  Value postScaleVal;
  Value biasSlopeVal;
  bool biasNegate = false;

  scf::ForOp loop1;
  Value kMem;
  SmallVector<Value, 4> kCoords;
  int64_t kTokCoordPos = -1, kTokMemAx = -1, kVecMemAx = -1, KExt = 0, axTok = -1;
  bool hasCausal = false;
  Value causalBoundVal;
  bool causalInclusive = true;
  bool hasLowerBound = false;
  Value lowerBaseVal;
  Value lowerOffsetVal;
  bool lowerOffsetIsSub = true;
  bool lowerInclusive = false;
  Operation *lowerBoundDefOp = nullptr;
  bool hasScoreBuffer = false;
  bool online = false;
  int64_t prefixShape = 0;
  Value minimumValueTokens;
  int64_t scoreSlots = 0;
  bool windowGuarded = false;

  Operation *stage2Op = nullptr;
  scf::IfOp windowBranch;
  scf::ForOp replayLoop;
  scf::ForOp recomputeLoop;
  Value zeroAccInitVal;
  Value stage2MassRes;
  Value stage2AccRes;
  bool useExp2 = true;
  bool reducedWeightExp = false;
  bool flushExpOutput = false;
  std::optional<Type> weightRoundType;
  Value vMem;
  SmallVector<Value, 4> vCoords;
  int64_t vTokCoordPos = -1, vTokMemAx = -1, vVecMemAx = -1, DV = 0, axDV = -1;

  Operation *invIfOrSelOp = nullptr;
  Operation *invMassCmpOp = nullptr;
  Operation *invRecipOp = nullptr;
  Value invCondVal;
  bool invZeroWhenTrue = true;
  bool invMassZeroGuard = false;
  bool hasDirectRecip = false;
  Operation *ySplatOp = nullptr;
  Operation *yMulOp = nullptr;
  Operation *yTruncOp = nullptr;
  Operation *yWriteOp = nullptr;
  Value yMem;
  int64_t yOwnMemAx = -1, yVecMemAx = -1;
};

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
  TaskTerm tiledScoreBuf, tiledOutBuf;
  TaskTerm true1, ninfS, zeroS, oneS, ln2S, cB64;
  TaskTerm ninfV, ninfM, zeroV, zeroM, zeroO, trueM, trueB;
  TaskTerm scoreMask, scoreZero;
  llvm::DenseSet<Value> knownTrueConds;
  bool allowBufferStoreTightening = true;
  bool anyTightenedCausalLoop = false;
  DenseMap<Value,Value> atomicOrigins;
  bool isRvv = false;

  struct OwnerInvPlan {
    scf::ForOp gLoop;
    int64_t G = 0;
    SmallVector<Operation *, 16> topInvOps;
    llvm::DenseSet<Operation *> gInvOps;
    SmallVector<Value, 4> gBoundaryVals;
    llvm::DenseMap<Value, Value> gBufs;
    struct JPlan {
      int64_t J = 0;
      llvm::DenseSet<Operation *> jInvOps;
      SmallVector<Value, 2> jBoundaryVals;
      llvm::DenseMap<Value, Value> jBufs;
    };
    llvm::DenseMap<Operation *, JPlan> jPlans;
  };
  OwnerInvPlan ownerInvPlan;
  bool inOwnerInvPrecompute = false;
  bool useOwnerInvCache = false;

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

  std::string vectorType(Value v) {
    auto [base, axis] = *intentdsl::kir::memberAxis(v);
    return "!weft_kernel.value<" +
           scalarType(cast<ShapedType>(v.getType()).getElementType()) + ",[" +
           std::to_string(dimOf(base, "cpu.shape", axis)) + "],[" +
           std::to_string(axesMap.at(base)[axis]) + "]>";
  }

  TaskTerm sliceView(int64_t l, Value view, ValueRange coords, int member,
                     bool admit, StringRef admitTy = "") {
    auto elem = carrierType(cast<MemRefType>(view.getType()).getElementType());
    TaskTerm viewTerm = lanes[l].at(view);
    SmallVector<Value> ops{viewTerm.v};
    SmallVector<Attribute> sels;
    for (Value cVal : coords) {
      ops.push_back(lanes[l].at(cVal).v);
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

  bool matchTiledTwoPassContraction(Block &srcBb, Operation *localBufOp,
                                    TiledTwoPassPlan &plan) {
    if (batch < 2 || !llvm::isPowerOf2_64(uint64_t(batch)))
      return false;
    auto geometry = space.getAttrOfType<DictionaryAttr>("cpu.vector_panel");
    if (!geometry)
      return false;
    plan.tokenTile = geometry.getAs<IntegerAttr>("token_tile").getInt();
    plan.valueWidth = geometry.getAs<IntegerAttr>("value_width").getInt();
    auto innerAttr = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
    auto axesAttr = space.getAttrOfType<DenseI64ArrayAttr>("axes");
    if (!innerAttr || !axesAttr)
      return false;
    auto radices = intentdsl::cpu::ownerRadices(space);
    int64_t innerAx = innerAttr.getInt();
    if (radices.empty() || int64_t(radices[0]) != innerAx)
      return false;
    int64_t fullOwnExt =
        dimOf(space.getOperand(innerAx), "cpu.shape", axesAttr[innerAx]);
    if (fullOwnExt < batch || fullOwnExt % batch != 0)
      return false;
    plan.innerAx = innerAx;
    BlockArgument innerArg = srcBb.getArgument(innerAx);

    auto isTopCommon = [&](auto &self, Value v) -> bool {
      if (v == innerArg)
        return false;
      if (auto ba = dyn_cast<BlockArgument>(v))
        return ba.getOwner() == &srcBb || ba.getOwner() == &fn.front();
      Operation *def = v.getDefiningOp();
      if (!def || def->getBlock() != &srcBb)
        return false;
      if (def->hasAttr("cpu.owner_common"))
        return true;
      if (isa<arith::ConstantOp, memref::DimOp>(def))
        return true;
      return isMemoryEffectFree(def) && def->getNumRegions() == 0 &&
             llvm::all_of(def->getOperands(),
                          [&](Value x) { return self(self, x); });
    };

    SmallVector<Operation *, 8> topLoopsAndBranches;
    for (Operation &op : srcBb.without_terminator()) {
      if (isa<scf::ForOp>(op) || op.hasAttr("cpu.window_branch"))
        topLoopsAndBranches.push_back(&op);
    }
    if (topLoopsAndBranches.size() != 2)
      return false;

    auto loop1 = dyn_cast<scf::ForOp>(topLoopsAndBranches[0]);
    if (!loop1 || !loop1->hasAttr("kir.reassociate") ||
        staticIndexVal(fn, loop1.getStep()) != 1 ||
        loop1.getNumResults() != 1 || !loop1.getResult(0).getType().isF32() ||
        !isNegInfConst(loop1.getInitArgs()[0]) ||
        !isTopCommon(isTopCommon, loop1.getLowerBound()) ||
        !isTopCommon(isTopCommon, loop1.getUpperBound()))
      return false;
    plan.loop1 = loop1;

    Operation *stage2 = topLoopsAndBranches[1];
    plan.stage2Op = stage2;
    for (Operation *cur = loop1->getNextNode(); cur && cur != stage2;
         cur = cur->getNextNode()) {
      StringRef cn = cur->getName().getStringRef();
      if (cn == "cpu.buffer_store" || cn == "cpu.buffer_load" ||
          cur->getName().stripDialect() == "slice_write" ||
          isa<memref::StoreOp>(cur) || cur->getNumRegions() != 0)
        return false;
    }

    if (auto lp2 = dyn_cast<scf::ForOp>(stage2)) {
      if (localBufOp)
        plan.replayLoop = lp2;
      else
        plan.recomputeLoop = lp2;
    } else if (auto wb = dyn_cast<scf::IfOp>(stage2)) {
      if (!wb->hasAttr("cpu.window_branch") || wb.getElseRegion().empty() ||
          wb.getNumResults() != 2)
        return false;
      plan.windowBranch = wb;
      for (Operation &top : wb.thenBlock()->without_terminator())
        if (auto f = dyn_cast<scf::ForOp>(top))
          plan.replayLoop = f;
        else
          return false;
      for (Operation &eop : wb.elseBlock()->without_terminator())
        if (auto f = dyn_cast<scf::ForOp>(eop))
          plan.recomputeLoop = f;
        else
          return false;
      if (!plan.replayLoop || !plan.recomputeLoop)
        return false;
      if (wb.thenYield().getOperands() != plan.replayLoop.getResults() ||
          wb.elseYield().getOperands() != plan.recomputeLoop.getResults())
        return false;
    } else {
      return false;
    }
    if (stage2->getNumResults() != 2 || !stage2->getResult(0).getType().isF32() ||
        !isa<RankedTensorType>(stage2->getResult(1).getType()))
      return false;
    plan.stage2MassRes = stage2->getResult(0);
    plan.stage2AccRes = stage2->getResult(1);

    auto extractUpperCond = [&](Value cond, Value iv, Value &bndOut,
                                bool &inclOut) -> bool {
      auto cmpOp = cond.getDefiningOp<arith::CmpIOp>();
      if (!cmpOp)
        return false;
      auto pred = cmpOp.getPredicate();
      Value lhs = cmpOp.getLhs(), rhs = cmpOp.getRhs();
      auto validBound = [&](Value bVal) {
        return bVal == innerArg || isTopCommon(isTopCommon, bVal);
      };
      if (lhs == iv && validBound(rhs)) {
        if (pred == arith::CmpIPredicate::sle) {
          bndOut = rhs;
          inclOut = true;
          return true;
        }
        if (pred == arith::CmpIPredicate::slt) {
          bndOut = rhs;
          inclOut = false;
          return true;
        }
      } else if (rhs == iv && validBound(lhs)) {
        if (pred == arith::CmpIPredicate::sge) {
          bndOut = lhs;
          inclOut = true;
          return true;
        }
        if (pred == arith::CmpIPredicate::sgt) {
          bndOut = lhs;
          inclOut = false;
          return true;
        }
      }
      return false;
    };
    auto extractLowerCond = [&](Value cond, Value iv, Value &baseOut,
                                Value &offOut, bool &offIsSubOut,
                                bool &inclOut, Operation *&defOpOut) -> bool {
      auto cmpOp = cond.getDefiningOp<arith::CmpIOp>();
      if (!cmpOp)
        return false;
      auto pred = cmpOp.getPredicate();
      Value lhs = cmpOp.getLhs(), rhs = cmpOp.getRhs();
      Value loVal;
      if (lhs == iv && (pred == arith::CmpIPredicate::sgt ||
                        pred == arith::CmpIPredicate::sge)) {
        loVal = rhs;
        inclOut = (pred == arith::CmpIPredicate::sge);
      } else if (rhs == iv && (pred == arith::CmpIPredicate::slt ||
                               pred == arith::CmpIPredicate::sle)) {
        loVal = lhs;
        inclOut = (pred == arith::CmpIPredicate::sle);
      } else {
        return false;
      }
      baseOut = Value{};
      offOut = Value{};
      offIsSubOut = true;
      defOpOut = nullptr;
      if (loVal == innerArg || isTopCommon(isTopCommon, loVal)) {
        baseOut = loVal;
        return true;
      }
      if (auto subOp = loVal.getDefiningOp<arith::SubIOp>()) {
        if (subOp.getLhs() == innerArg &&
            isTopCommon(isTopCommon, subOp.getRhs())) {
          baseOut = innerArg;
          offOut = subOp.getRhs();
          offIsSubOut = true;
          defOpOut = subOp.getOperation();
          return true;
        }
      } else if (auto addOp = loVal.getDefiningOp<arith::AddIOp>()) {
        if (addOp.getLhs() == innerArg &&
            isTopCommon(isTopCommon, addOp.getRhs())) {
          baseOut = innerArg;
          offOut = addOp.getRhs();
          offIsSubOut = false;
          defOpOut = addOp.getOperation();
          return true;
        }
        if (addOp.getRhs() == innerArg &&
            isTopCommon(isTopCommon, addOp.getLhs())) {
          baseOut = innerArg;
          offOut = addOp.getLhs();
          offIsSubOut = false;
          defOpOut = addOp.getOperation();
          return true;
        }
      }
      return false;
    };
    auto extractWindowCond =
        [&](Value cond, Value iv, bool &hasUpOut, Value &bndOut, bool &inclOut,
            bool &hasLoOut, Value &loBaseOut, Value &loOffOut,
            bool &loIsSubOut, bool &loInclOut, Operation *&loDefOut,
            bool &trueInWindow) -> bool {
      hasUpOut = false;
      hasLoOut = false;
      bndOut = Value{};
      loBaseOut = Value{};
      loOffOut = Value{};
      loIsSubOut = true;
      loInclOut = false;
      loDefOut = nullptr;
      trueInWindow = true;
      if (extractUpperCond(cond, iv, bndOut, inclOut)) {
        hasUpOut = true;
        return true;
      }
      if (extractLowerCond(cond, iv, loBaseOut, loOffOut, loIsSubOut,
                           loInclOut, loDefOut)) {
        hasLoOut = true;
        return true;
      }
      if (auto andOp = cond.getDefiningOp<arith::AndIOp>()) {
        if (extractUpperCond(andOp.getLhs(), iv, bndOut, inclOut) &&
            extractLowerCond(andOp.getRhs(), iv, loBaseOut, loOffOut,
                             loIsSubOut, loInclOut, loDefOut)) {
          hasUpOut = true;
          hasLoOut = true;
          return true;
        }
        if (extractUpperCond(andOp.getRhs(), iv, bndOut, inclOut) &&
            extractLowerCond(andOp.getLhs(), iv, loBaseOut, loOffOut,
                             loIsSubOut, loInclOut, loDefOut)) {
          hasUpOut = true;
          hasLoOut = true;
          return true;
        }
      }
      return false;
    };

    // Match Pass 1 body
    Value iv1 = loop1.getInductionVar();
    Value iterPeak = loop1.getRegionIterArgs()[0];
    Value yPeak = cast<scf::YieldOp>(loop1.getBody()->getTerminator()).getOperand(0);
    Operation *maxOp = yPeak.getDefiningOp();
    if (!maxOp || (maxOp->getName().getStringRef() != "arith.maxnumf" &&
                   maxOp->getName().getStringRef() != "arith.maximumf"))
      return false;
    Value stepScore = maxOp->getOperand(0) == iterPeak
                          ? maxOp->getOperand(1)
                          : (maxOp->getOperand(1) == iterPeak
                                 ? maxOp->getOperand(0)
                                 : Value{});
    if (!stepScore)
      return false;
    Value rawScore = stepScore;
    Operation *pass1CausalIf = nullptr;
    if (auto selOp = stepScore.getDefiningOp<arith::SelectOp>()) {
      Value bnd, loBase, loOff;
      Operation *loDef = nullptr;
      bool hasUp = false, incl = true, hasLo = false, loSub = true,
           loIncl = false, inTrue = true;
      if (!extractWindowCond(selOp.getCondition(), iv1, hasUp, bnd, incl,
                             hasLo, loBase, loOff, loSub, loIncl, loDef,
                             inTrue))
        return false;
      Value outVal = inTrue ? selOp.getFalseValue() : selOp.getTrueValue();
      if (!isNegInfConst(outVal))
        return false;
      rawScore = inTrue ? selOp.getTrueValue() : selOp.getFalseValue();
      plan.hasCausal = hasUp;
      plan.causalBoundVal = bnd;
      plan.causalInclusive = incl;
      plan.hasLowerBound = hasLo;
      plan.lowerBaseVal = loBase;
      plan.lowerOffsetVal = loOff;
      plan.lowerOffsetIsSub = loSub;
      plan.lowerInclusive = loIncl;
      plan.lowerBoundDefOp = loDef;
    } else if (auto ifOp = stepScore.getDefiningOp<scf::IfOp>()) {
      if (ifOp->getBlock() != loop1.getBody() || ifOp.getNumResults() != 1 ||
          ifOp.getElseRegion().empty())
        return false;
      auto pureBlock = [](Block *bb) {
        return llvm::all_of(bb->without_terminator(), [](Operation &o) {
          return isMemoryEffectFree(&o) && o.getNumRegions() == 0;
        });
      };
      if (!pureBlock(ifOp.thenBlock()) || !pureBlock(ifOp.elseBlock()))
        return false;
      Value bnd, loBase, loOff;
      Operation *loDef = nullptr;
      bool hasUp = false, incl = true, hasLo = false, loSub = true,
           loIncl = false, inTrue = true;
      if (!extractWindowCond(ifOp.getCondition(), iv1, hasUp, bnd, incl,
                             hasLo, loBase, loOff, loSub, loIncl, loDef,
                             inTrue))
        return false;
      Value tVal = ifOp.thenYield().getOperand(0);
      Value eVal = ifOp.elseYield().getOperand(0);
      Value outVal = inTrue ? eVal : tVal;
      if (!isNegInfConst(outVal))
        return false;
      rawScore = inTrue ? tVal : eVal;
      pass1CausalIf = ifOp.getOperation();
      plan.hasCausal = hasUp;
      plan.causalBoundVal = bnd;
      plan.causalInclusive = incl;
      plan.hasLowerBound = hasLo;
      plan.lowerBaseVal = loBase;
      plan.lowerOffsetVal = loOff;
      plan.lowerOffsetIsSub = loSub;
      plan.lowerInclusive = loIncl;
      plan.lowerBoundDefOp = loDef;
    }

    auto isFloatOfIndex = [](Value v, Value targetIdx) {
      auto sit = v.getDefiningOp<arith::SIToFPOp>();
      if (!sit)
        return false;
      auto ic = sit.getIn().getDefiningOp<arith::IndexCastOp>();
      return ic && ic.getIn() == targetIdx;
    };
    auto matchScoreExpr = [&](Value expr, Value tokIv, Value &dotOut,
                              Value &preScaleOut, Value &outerScaleOut,
                              Value &slopeOut, bool &negOut) -> bool {
      Value cur = expr;
      preScaleOut = Value{};
      outerScaleOut = Value{};
      slopeOut = Value{};
      negOut = false;
      Value maybeOuter;
      if (auto mulOuter = cur.getDefiningOp<arith::MulFOp>()) {
        if (isTopCommon(isTopCommon, mulOuter.getRhs())) {
          maybeOuter = mulOuter.getRhs();
          cur = mulOuter.getLhs();
        } else if (isTopCommon(isTopCommon, mulOuter.getLhs())) {
          maybeOuter = mulOuter.getLhs();
          cur = mulOuter.getRhs();
        }
      }
      if (auto addBias = cur.getDefiningOp<arith::AddFOp>()) {
        auto tryBiasTerm = [&](Value candBias, Value candDot) -> bool {
          auto mBias = candBias.getDefiningOp<arith::MulFOp>();
          if (!mBias)
            return false;
          Value sl, df;
          if (isTopCommon(isTopCommon, mBias.getLhs())) {
            sl = mBias.getLhs();
            df = mBias.getRhs();
          } else if (isTopCommon(isTopCommon, mBias.getRhs())) {
            sl = mBias.getRhs();
            df = mBias.getLhs();
          } else {
            return false;
          }
          auto subPos = df.getDefiningOp<arith::SubFOp>();
          if (!subPos)
            return false;
          if (isFloatOfIndex(subPos.getLhs(), tokIv) &&
              isFloatOfIndex(subPos.getRhs(), innerArg)) {
            slopeOut = sl;
            negOut = false;
          } else if (isFloatOfIndex(subPos.getLhs(), innerArg) &&
                     isFloatOfIndex(subPos.getRhs(), tokIv)) {
            slopeOut = sl;
            negOut = true;
          } else {
            return false;
          }
          outerScaleOut = maybeOuter;
          cur = candDot;
          if (auto mulPre = cur.getDefiningOp<arith::MulFOp>()) {
            if (isTopCommon(isTopCommon, mulPre.getRhs())) {
              preScaleOut = mulPre.getRhs();
              cur = mulPre.getLhs();
            } else if (isTopCommon(isTopCommon, mulPre.getLhs())) {
              preScaleOut = mulPre.getLhs();
              cur = mulPre.getRhs();
            }
          }
          return true;
        };
        if (!tryBiasTerm(addBias.getRhs(), addBias.getLhs()) &&
            !tryBiasTerm(addBias.getLhs(), addBias.getRhs()))
          return false;
      } else {
        preScaleOut = maybeOuter;
      }
      dotOut = cur;
      return true;
    };

    Value dotVal;
    if (!matchScoreExpr(rawScore, iv1, dotVal, plan.scaleVal, plan.outerScaleVal,
                        plan.biasSlopeVal, plan.biasNegate))
      return false;
    Operation *laneSum = dotVal.getDefiningOp();
    if (!laneSum || laneSum->getName().stripDialect() != "lane_sum")
      return false;
    plan.scoreEngine = laneSum->getAttrOfType<StringAttr>("cpu.panel_engine");
    auto dotMul = laneSum->getOperand(0).getDefiningOp<arith::MulFOp>();
    if (!dotMul)
      return false;
    plan.fusedScore = compilerinfra::hasFastMath(dotMul, arith::FastMathFlags::contract) &&
                      compilerinfra::hasFastMath(laneSum, arith::FastMathFlags::contract);
    if (isRvv && !compilerinfra::hasFastMath(laneSum, arith::FastMathFlags::reassoc))
      return false;
    Value qVecVal, kVecVal;
    if (dotMul.getLhs().getParentBlock() == &srcBb &&
        dotMul.getRhs().getParentBlock() == loop1.getBody()) {
      qVecVal = dotMul.getLhs();
      kVecVal = dotMul.getRhs();
    } else if (dotMul.getRhs().getParentBlock() == &srcBb &&
               dotMul.getLhs().getParentBlock() == loop1.getBody()) {
      qVecVal = dotMul.getRhs();
      kVecVal = dotMul.getLhs();
    } else {
      return false;
    }

    // Match Query vector read (pre-loop)
    Value qRawVal = qVecVal;
    if (auto ext = qVecVal.getDefiningOp<arith::ExtFOp>()) {
      plan.qExtOp = ext.getOperation();
      qRawVal = ext.getIn();
    }
    Operation *qRead = qRawVal.getDefiningOp();
    if (!qRead || qRead->getBlock() != &srcBb ||
        qRead->getName().stripDialect() != "slice_read")
      return false;
    if (plan.qExtOp && !qRead->hasOneUse())
      return false;
    for (Operation *u : qVecVal.getUsers())
      if (!loop1->isAncestor(u) && !stage2->isAncestor(u))
        return false;
    plan.qReadOp = qRead;
    plan.qMem = qRead->getOperand(0);
    if (!isa<BlockArgument>(plan.qMem))
      return false;
    auto qMemTy = cast<MemRefType>(plan.qMem.getType());
    Type qElem = qMemTy.getElementType();
    if (!(qElem.isF32() || qElem.isBF16() || qElem.isF16()))
      return false;
    int64_t qRank = qMemTy.getRank();
    plan.qVecMemAx = qRead->getAttrOfType<IntegerAttr>("axis").getInt();
    if (qRank < 2 || plan.qVecMemAx != qRank - 1 ||
        dimOf(plan.qMem, "cpu.strides", plan.qVecMemAx) != 1)
      return false;
    plan.D = dimOf(plan.qMem, "cpu.shape", plan.qVecMemAx);
    if (plan.D < 16 || plan.D % 16 != 0)
      return false;
    int64_t qOwnPos = -1;
    for (auto [pos, c] : llvm::enumerate(qRead->getOperands().drop_front())) {
      if (c == innerArg) {
        if (qOwnPos >= 0)
          return false;
        qOwnPos = int64_t(pos);
      } else if (!isTopCommon(isTopCommon, c)) {
        return false;
      }
    }
    if (qOwnPos < 0)
      return false;
    plan.qOwnMemAx = qOwnPos;
    if (dimOf(plan.qMem, "cpu.shape", plan.qOwnMemAx) < batch)
      return false;
    plan.axOwn = axesMap.at(plan.qMem)[plan.qOwnMemAx];
    plan.axD = axesMap.at(plan.qMem)[plan.qVecMemAx];

    // Match Key vector read inside loop1
    auto matchKeyDot = [&](Value kVal, scf::ForOp parentLoop, bool recordPlan) -> bool {
      Value kRaw = kVal;
      if (auto ext = kVal.getDefiningOp<arith::ExtFOp>())
        kRaw = ext.getIn();
      Operation *kRead = kRaw.getDefiningOp();
      if (!kRead || kRead->getBlock() != parentLoop.getBody() ||
          kRead->getName().stripDialect() != "slice_read")
        return false;
      Value kMem = kRead->getOperand(0);
      if (!isa<BlockArgument>(kMem))
        return false;
      auto kMemTy = cast<MemRefType>(kMem.getType());
      Type kElem = kMemTy.getElementType();
      if (!(kElem.isF32() || kElem.isBF16() || kElem.isF16()))
        return false;
      int64_t kRank = kMemTy.getRank();
      int64_t kVecAx = kRead->getAttrOfType<IntegerAttr>("axis").getInt();
      if (kRank < 2 || kVecAx != kRank - 1 ||
          dimOf(kMem, "cpu.strides", kVecAx) != 1 ||
          dimOf(kMem, "cpu.shape", kVecAx) != plan.D ||
          axesMap.at(kMem)[kVecAx] != plan.axD)
        return false;
      int64_t tokPos = -1;
      SmallVector<Value, 4> coords;
      for (auto [pos, c] : llvm::enumerate(kRead->getOperands().drop_front())) {
        coords.push_back(c);
        if (c == parentLoop.getInductionVar()) {
          if (tokPos >= 0)
            return false;
          tokPos = int64_t(pos);
        } else if (!isTopCommon(isTopCommon, c)) {
          return false;
        }
      }
      if (tokPos < 0)
        return false;
      int64_t kExt = dimOf(kMem, "cpu.shape", tokPos);
      if (kExt < plan.tokenTile)
        return false;
      int64_t axTok = axesMap.at(kMem)[tokPos];
      if (axTok == plan.axOwn || axTok == plan.axD)
        return false;
      if (recordPlan) {
        plan.kMem = kMem;
        plan.kCoords = std::move(coords);
        plan.kTokCoordPos = tokPos;
        plan.kTokMemAx = tokPos;
        plan.kVecMemAx = kVecAx;
        plan.KExt = kExt;
        plan.axTok = axTok;
      } else {
        if (kMem != plan.kMem || tokPos != plan.kTokCoordPos ||
            kVecAx != plan.kVecMemAx || coords.size() != plan.kCoords.size())
          return false;
        for (size_t i = 0; i < coords.size(); ++i)
          if (int64_t(i) != tokPos && coords[i] != plan.kCoords[i])
            return false;
      }
      return true;
    };
    if (!matchKeyDot(kVecVal, loop1, true))
      return false;

    // Check score buffer store and side effects in loop1
    unsigned bufStores = 0;
    for (Operation &op : loop1.getBody()->without_terminator()) {
      StringRef n = op.getName().getStringRef();
      if (n == "cpu.buffer_store") {
        ++bufStores;
        if (!localBufOp || op.getOperand(0) != rawScore ||
            op.getOperand(1) != localBufOp->getResult(0))
          return false;
        Value off = op.getOperand(2);
        bool okOff = (off == iv1);
        if (auto sub = off.getDefiningOp<arith::SubIOp>())
          okOff = (sub.getLhs() == iv1 && sub.getRhs() == loop1.getLowerBound());
        if (!okOff)
          return false;
      } else if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
        if (&op == pass1CausalIf)
          continue;
        if (!ifOp->hasAttr("cpu.window_guard") || !ifOp.getElseRegion().empty())
          return false;
        plan.windowGuarded = true;
        for (Operation &inner : ifOp.thenBlock()->without_terminator()) {
          if (inner.getName().getStringRef() != "cpu.buffer_store")
            return false;
          ++bufStores;
          if (!localBufOp || inner.getOperand(0) != rawScore ||
              inner.getOperand(1) != localBufOp->getResult(0))
            return false;
          auto sub = inner.getOperand(2).getDefiningOp<arith::SubIOp>();
          if (!sub || sub.getLhs() != iv1 ||
              sub.getRhs() != loop1.getLowerBound())
            return false;
        }
      } else if (op.getNumRegions() != 0 ||
                 (op.getName().stripDialect() != "slice_read" &&
                  op.getName().stripDialect() != "lane_sum" &&
                  !isMemoryEffectFree(&op))) {
        return false;
      }
    }
    if (localBufOp) {
      if (bufStores != 1)
        return false;
      plan.hasScoreBuffer = true;
      plan.scoreSlots = geometry.getAs<IntegerAttr>("score_slots").getInt();
      if (!plan.scoreSlots)
        plan.scoreSlots = localBufOp->getAttrOfType<IntegerAttr>("elements").getInt();
      if (plan.scoreSlots < plan.tokenTile ||
          plan.scoreSlots % plan.tokenTile != 0)
        return false;
    } else if (bufStores != 0) {
      return false;
    }

    // Match Pass 2 loop(s)
    auto matchPass2 = [&](scf::ForOp lp2, bool expectBufLoad,
                          bool recordV) -> bool {
      if (!lp2 || !lp2->hasAttr("kir.reassociate") ||
          staticIndexVal(fn, lp2.getStep()) != 1 || lp2.getNumResults() != 2)
        return false;
      auto lo1 = staticIndexVal(fn, loop1.getLowerBound());
      auto lo2 = staticIndexVal(fn, lp2.getLowerBound());
      if (lp2.getLowerBound() != loop1.getLowerBound() &&
          (!lo1 || !lo2 || *lo1 != *lo2))
        return false;
      auto up1 = staticIndexVal(fn, loop1.getUpperBound());
      auto up2 = staticIndexVal(fn, lp2.getUpperBound());
      if (lp2.getUpperBound() != loop1.getUpperBound() &&
          (!up1 || !up2 || *up1 != *up2))
        return false;
      if (!isZeroFloatConst(lp2.getInitArgs()[0]))
        return false;
      Operation *initSplat = lp2.getInitArgs()[1].getDefiningOp();
      if (!initSplat || initSplat->getName().stripDialect() != "lane_splat" ||
          !isZeroFloatConst(initSplat->getOperand(0)))
        return false;
      if (recordV)
        plan.zeroAccInitVal = lp2.getInitArgs()[1];

      Value iv2 = lp2.getInductionVar();
      Value iterMass = lp2.getRegionIterArgs()[0];
      Value iterAcc = lp2.getRegionIterArgs()[1];
      auto y2 = cast<scf::YieldOp>(lp2.getBody()->getTerminator());
      auto massAdd = y2.getOperand(0).getDefiningOp<arith::AddFOp>();
      if (!massAdd)
        return false;
      Value weightVal = massAdd.getLhs() == iterMass
                            ? massAdd.getRhs()
                            : (massAdd.getRhs() == iterMass ? massAdd.getLhs()
                                                             : Value{});
      if (!weightVal)
        return false;

      Value expVal = weightVal;
      Operation *pass2CausalIf = nullptr;
      auto sameWindowCond = [&](Value cond, Value iv, bool &inTrueOut) {
        Value bnd2, loBase2, loOff2;
        Operation *loDef2 = nullptr;
        bool hasUp2 = false, incl2 = true, hasLo2 = false, loSub2 = true,
             loIncl2 = false;
        if (!extractWindowCond(cond, iv, hasUp2, bnd2, incl2, hasLo2, loBase2,
                               loOff2, loSub2, loIncl2, loDef2, inTrueOut))
          return false;
        if (hasUp2 != plan.hasCausal || hasLo2 != plan.hasLowerBound)
          return false;
        if (hasUp2 &&
            (bnd2 != plan.causalBoundVal || incl2 != plan.causalInclusive))
          return false;
        if (hasLo2 &&
            (loBase2 != plan.lowerBaseVal || loOff2 != plan.lowerOffsetVal ||
             loSub2 != plan.lowerOffsetIsSub || loIncl2 != plan.lowerInclusive))
          return false;
        return true;
      };
      if (plan.hasCausal || plan.hasLowerBound) {
        if (auto sel2 = weightVal.getDefiningOp<arith::SelectOp>()) {
          bool inTrue2 = true;
          if (!sameWindowCond(sel2.getCondition(), iv2, inTrue2))
            return false;
          Value zVal = inTrue2 ? sel2.getFalseValue() : sel2.getTrueValue();
          if (!isZeroFloatConst(zVal))
            return false;
          expVal = inTrue2 ? sel2.getTrueValue() : sel2.getFalseValue();
        } else if (auto if2 = weightVal.getDefiningOp<scf::IfOp>()) {
          if (if2->getBlock() != lp2.getBody() || if2.getNumResults() != 1 ||
              if2.getElseRegion().empty())
            return false;
          auto pureBlock = [](Block *bb) {
            return llvm::all_of(bb->without_terminator(), [](Operation &o) {
              return isMemoryEffectFree(&o) && o.getNumRegions() == 0;
            });
          };
          if (!pureBlock(if2.thenBlock()) || !pureBlock(if2.elseBlock()))
            return false;
          bool inTrue2 = true;
          if (!sameWindowCond(if2.getCondition(), iv2, inTrue2))
            return false;
          Value tVal = if2.thenYield().getOperand(0);
          Value eVal = if2.elseYield().getOperand(0);
          Value zVal = inTrue2 ? eVal : tVal;
          if (!isZeroFloatConst(zVal))
            return false;
          expVal = inTrue2 ? tVal : eVal;
          pass2CausalIf = if2.getOperation();
        } else {
          return false;
        }
      } else if (isa_and_nonnull<arith::SelectOp, scf::IfOp>(
                     weightVal.getDefiningOp())) {
        return false;
      }

      Operation *expOp = expVal.getDefiningOp();
      if (!expOp || (expOp->getName().getStringRef() != "math.exp2" &&
                     expOp->getName().getStringRef() != "math.exp"))
        return false;
      bool isExp2 = expOp->getName().getStringRef() == "math.exp2";
      bool flushOutput = allowsOutputSubnormalFlush(expOp);
      auto implementation = expOp->getAttrOfType<StringAttr>("cpu.weight_exp");
      bool reduced = implementation && implementation == "fexp_u20";
      if (recordV) {
        plan.reducedWeightExp = reduced;
        plan.useExp2 = isExp2;
        plan.flushExpOutput = flushOutput;
      } else if (plan.useExp2 != isExp2 || plan.flushExpOutput != flushOutput ||
                 plan.reducedWeightExp != reduced) {
        return false;
      }

      Value expArg = expOp->getOperand(0);
      Value postSc;
      if (auto mulPost = expArg.getDefiningOp<arith::MulFOp>()) {
        if (isTopCommon(isTopCommon, mulPost.getRhs())) {
          expArg = mulPost.getLhs();
          postSc = mulPost.getRhs();
        } else if (isTopCommon(isTopCommon, mulPost.getLhs())) {
          expArg = mulPost.getRhs();
          postSc = mulPost.getLhs();
        }
      }
      if (recordV)
        plan.postScaleVal = postSc;
      else if (plan.postScaleVal != postSc)
        return false;

      auto diffSub = expArg.getDefiningOp<arith::SubFOp>();
      if (!diffSub || diffSub.getRhs() != loop1.getResult(0))
        return false;
      Value score2 = diffSub.getLhs();
      if (expectBufLoad) {
        Operation *ld = score2.getDefiningOp();
        if (!ld || ld->getName().getStringRef() != "cpu.buffer_load" ||
            !localBufOp || ld->getOperand(0) != localBufOp->getResult(0))
          return false;
        Value off2 = ld->getOperand(1);
        bool okOff = (off2 == iv2);
        if (auto sub = off2.getDefiningOp<arith::SubIOp>())
          okOff = (sub.getLhs() == iv2 && sub.getRhs() == loop1.getLowerBound());
        if (!okOff)
          return false;
      } else {
        Value dot2, sc2, osc2, sl2;
        bool neg2 = false;
        if (!matchScoreExpr(score2, iv2, dot2, sc2, osc2, sl2, neg2) ||
            sc2 != plan.scaleVal || osc2 != plan.outerScaleVal ||
            sl2 != plan.biasSlopeVal || neg2 != plan.biasNegate)
          return false;
        Operation *ls2 = dot2.getDefiningOp();
        if (!ls2 || ls2->getName().stripDialect() != "lane_sum")
          return false;
        auto dm2 = ls2->getOperand(0).getDefiningOp<arith::MulFOp>();
        if (!dm2)
          return false;
        Value k2 = dm2.getLhs() == qVecVal
                       ? dm2.getRhs()
                       : (dm2.getRhs() == qVecVal ? dm2.getLhs() : Value{});
        if (!k2 || !matchKeyDot(k2, lp2, false))
          return false;
      }

      // Match weighted V accumulation
      auto accAdd = y2.getOperand(1).getDefiningOp<arith::AddFOp>();
      if (!accAdd)
        return false;
      if (auto engine = accAdd->getAttrOfType<StringAttr>("cpu.pv_engine"))
        plan.valueEngine = engine;
      Value termVec = accAdd.getLhs() == iterAcc
                          ? accAdd.getRhs()
                          : (accAdd.getRhs() == iterAcc ? accAdd.getLhs()
                                                         : Value{});
      auto vMul = termVec ? termVec.getDefiningOp<arith::MulFOp>()
                          : arith::MulFOp();
      if (!vMul)
        return false;
      Value vVecVal, splatVal;
      if (vMul.getLhs().getDefiningOp() &&
          vMul.getLhs().getDefiningOp()->getName().stripDialect() ==
              "lane_splat") {
        splatVal = vMul.getLhs();
        vVecVal = vMul.getRhs();
      } else if (vMul.getRhs().getDefiningOp() &&
                 vMul.getRhs().getDefiningOp()->getName().stripDialect() ==
                     "lane_splat") {
        splatVal = vMul.getRhs();
        vVecVal = vMul.getLhs();
      } else {
        return false;
      }
      auto required = arith::FastMathFlags::contract | arith::FastMathFlags::reassoc;
      auto flags = accAdd.getFastmath() & required;
      if (!arith::bitEnumContainsAll(vMul.getFastmath(), arith::FastMathFlags::contract))
        flags = flags & arith::FastMathFlags::reassoc;
      if (isRvv && !arith::bitEnumContainsAll(flags, required))
        return false;
      if (recordV)
        plan.accumulatorFlags = arith::FastMathFlagsAttr::get(b.getContext(), flags);
      Value factorVal = splatVal.getDefiningOp()->getOperand(0);
      std::optional<Type> roundTy;
      if (factorVal != weightVal) {
        auto ext = factorVal.getDefiningOp<arith::ExtFOp>();
        auto tr = ext ? ext.getIn().getDefiningOp<arith::TruncFOp>()
                      : arith::TruncFOp();
        if (!tr || tr.getIn() != weightVal)
          return false;
        Type rt = tr.getType();
        if (!rt.isBF16() && !rt.isF16())
          return false;
        roundTy = rt;
      }
      if (recordV)
        plan.weightRoundType = roundTy;
      else if (plan.weightRoundType != roundTy)
        return false;

      Value vRaw = vVecVal;
      if (auto ext = vVecVal.getDefiningOp<arith::ExtFOp>())
        vRaw = ext.getIn();
      Operation *vRead = vRaw.getDefiningOp();
      if (!vRead || vRead->getBlock() != lp2.getBody() ||
          vRead->getName().stripDialect() != "slice_read")
        return false;
      Value vMem = vRead->getOperand(0);
      if (!isa<BlockArgument>(vMem))
        return false;
      auto vMemTy = cast<MemRefType>(vMem.getType());
      Type vElem = vMemTy.getElementType();
      if (!(vElem.isF32() || vElem.isBF16() || vElem.isF16()))
        return false;
      int64_t vRank = vMemTy.getRank();
      int64_t vVecAx = vRead->getAttrOfType<IntegerAttr>("axis").getInt();
      if (vRank < 2 || vVecAx != vRank - 1 ||
          dimOf(vMem, "cpu.strides", vVecAx) != 1)
        return false;
      int64_t dv = dimOf(vMem, "cpu.shape", vVecAx);
      if (dv < 16 || dv % 16 != 0)
        return false;
      if (plan.valueWidth <= 0 || dv % plan.valueWidth != 0)
        return false;
      int64_t vTokPos = -1;
      SmallVector<Value, 4> vCoords;
      for (auto [pos, c] : llvm::enumerate(vRead->getOperands().drop_front())) {
        vCoords.push_back(c);
        if (c == iv2) {
          if (vTokPos >= 0)
            return false;
          vTokPos = int64_t(pos);
        } else if (!isTopCommon(isTopCommon, c)) {
          return false;
        }
      }
      if (vTokPos < 0 || dimOf(vMem, "cpu.shape", vTokPos) != plan.KExt ||
          axesMap.at(vMem)[vTokPos] != plan.axTok)
        return false;
      int64_t axDV = axesMap.at(vMem)[vVecAx];
      if (axDV == plan.axOwn || axDV == plan.axTok)
        return false;
      if (recordV) {
        plan.vMem = vMem;
        plan.vCoords = std::move(vCoords);
        plan.vTokCoordPos = vTokPos;
        plan.vTokMemAx = vTokPos;
        plan.vVecMemAx = vVecAx;
        plan.DV = dv;
        plan.axDV = axDV;
      } else {
        if (vMem != plan.vMem || vTokPos != plan.vTokCoordPos ||
            vVecAx != plan.vVecMemAx || vCoords.size() != plan.vCoords.size())
          return false;
        for (size_t i = 0; i < vCoords.size(); ++i)
          if (int64_t(i) != vTokPos && vCoords[i] != plan.vCoords[i])
            return false;
      }

      for (Operation &op : lp2.getBody()->without_terminator()) {
        StringRef n = op.getName().getStringRef();
        StringRef sn = op.getName().stripDialect();
        if (&op == pass2CausalIf)
          continue;
        if (op.getNumRegions() != 0)
          return false;
        if (n != "cpu.buffer_load" && sn != "slice_read" &&
            sn != "lane_splat" && sn != "lane_sum" && !isMemoryEffectFree(&op))
          return false;
      }
      return true;
    };

    if (plan.replayLoop && !matchPass2(plan.replayLoop, true, true))
      return false;
    if (plan.recomputeLoop &&
        !matchPass2(plan.recomputeLoop, false, !plan.replayLoop))
      return false;

    // Match publication of stage2AccRes
    if (!plan.stage2AccRes.hasOneUse())
      return false;
    Operation *accUser = *plan.stage2AccRes.getUsers().begin();
    Value pubVal = plan.stage2AccRes;
    if (auto mulOp = dyn_cast<arith::MulFOp>(accUser)) {
      if (mulOp->getBlock() != &srcBb || !mulOp.getResult().hasOneUse())
        return false;
      Value other = mulOp.getLhs() == plan.stage2AccRes ? mulOp.getRhs()
                                                        : mulOp.getLhs();
      Operation *sp = other.getDefiningOp();
      if (!sp || sp->getBlock() != &srcBb || !sp->hasOneUse() ||
          sp->getName().stripDialect() != "lane_splat")
        return false;
      plan.ySplatOp = sp;
      plan.yMulOp = mulOp.getOperation();
      pubVal = mulOp.getResult();

      Value invScalar = sp->getOperand(0);
      auto matchRecip = [&](Value v) {
        auto d = v.getDefiningOp<arith::DivFOp>();
        return d && isOneFloatConst(d.getLhs()) &&
               d.getRhs() == plan.stage2MassRes;
      };
      auto matchMassZeroCond = [&](Value cond, bool &trueWhenZero,
                                   Operation *&cmpOpOut) -> bool {
        auto cmpM = cond.getDefiningOp<arith::CmpFOp>();
        if (!cmpM || cmpM->getBlock() != &srcBb)
          return false;
        Value l = cmpM.getLhs(), r = cmpM.getRhs();
        bool massLhs = (l == plan.stage2MassRes && isZeroFloatConst(r));
        bool massRhs = (r == plan.stage2MassRes && isZeroFloatConst(l));
        if (!massLhs && !massRhs)
          return false;
        auto pred = cmpM.getPredicate();
        if (pred == arith::CmpFPredicate::OEQ ||
            pred == arith::CmpFPredicate::UEQ) {
          trueWhenZero = true;
          cmpOpOut = cmpM.getOperation();
          return true;
        }
        if (pred == arith::CmpFPredicate::ONE ||
            pred == arith::CmpFPredicate::UNE ||
            (massLhs && (pred == arith::CmpFPredicate::OGT ||
                         pred == arith::CmpFPredicate::UGT)) ||
            (massRhs && (pred == arith::CmpFPredicate::OLT ||
                         pred == arith::CmpFPredicate::ULT))) {
          trueWhenZero = false;
          cmpOpOut = cmpM.getOperation();
          return true;
        }
        return false;
      };
      if (matchRecip(invScalar)) {
        plan.hasDirectRecip = true;
      } else if (auto ifInv = invScalar.getDefiningOp<scf::IfOp>()) {
        if (ifInv->getBlock() != &srcBb || ifInv.getNumResults() != 1 ||
            ifInv.getElseRegion().empty())
          return false;
        bool massCondZero = false;
        Operation *massCmp = nullptr;
        bool isMassGuard =
            matchMassZeroCond(ifInv.getCondition(), massCondZero, massCmp);
        if (!isMassGuard && !isTopCommon(isTopCommon, ifInv.getCondition()))
          return false;
        auto pureBlock = [](Block *bb) {
          return llvm::all_of(bb->without_terminator(), [](Operation &o) {
            return isMemoryEffectFree(&o) && o.getNumRegions() == 0;
          });
        };
        Value tVal = ifInv.thenYield().getOperand(0);
        Value eVal = ifInv.elseYield().getOperand(0);
        if (!pureBlock(ifInv.thenBlock()) || !pureBlock(ifInv.elseBlock()))
          return false;
        if (isZeroFloatConst(tVal) && matchRecip(eVal)) {
          if (isMassGuard && !massCondZero)
            return false;
          plan.invIfOrSelOp = ifInv.getOperation();
          plan.invCondVal = ifInv.getCondition();
          plan.invZeroWhenTrue = true;
          plan.invMassZeroGuard = isMassGuard;
          plan.invMassCmpOp = massCmp;
        } else if (matchRecip(tVal) && isZeroFloatConst(eVal)) {
          if (isMassGuard && massCondZero)
            return false;
          plan.invIfOrSelOp = ifInv.getOperation();
          plan.invCondVal = ifInv.getCondition();
          plan.invZeroWhenTrue = false;
          plan.invMassZeroGuard = isMassGuard;
          plan.invMassCmpOp = massCmp;
        } else {
          return false;
        }
      } else if (auto selInv = invScalar.getDefiningOp<arith::SelectOp>()) {
        if (selInv->getBlock() != &srcBb)
          return false;
        bool massCondZero = false;
        Operation *massCmp = nullptr;
        bool isMassGuard =
            matchMassZeroCond(selInv.getCondition(), massCondZero, massCmp);
        if (!isMassGuard && !isTopCommon(isTopCommon, selInv.getCondition()))
          return false;
        if (isZeroFloatConst(selInv.getTrueValue()) &&
            matchRecip(selInv.getFalseValue())) {
          if (isMassGuard && !massCondZero)
            return false;
          plan.invIfOrSelOp = selInv.getOperation();
          plan.invCondVal = selInv.getCondition();
          plan.invZeroWhenTrue = true;
          plan.invMassZeroGuard = isMassGuard;
          plan.invMassCmpOp = massCmp;
          plan.invRecipOp = selInv.getFalseValue().getDefiningOp();
        } else if (matchRecip(selInv.getTrueValue()) &&
                   isZeroFloatConst(selInv.getFalseValue())) {
          if (isMassGuard && massCondZero)
            return false;
          plan.invIfOrSelOp = selInv.getOperation();
          plan.invCondVal = selInv.getCondition();
          plan.invZeroWhenTrue = false;
          plan.invMassZeroGuard = isMassGuard;
          plan.invMassCmpOp = massCmp;
          plan.invRecipOp = selInv.getTrueValue().getDefiningOp();
        } else {
          return false;
        }
      } else {
        return false;
      }
    }

    if (pubVal != plan.stage2AccRes)
      accUser = *pubVal.getUsers().begin();
    if (auto trOp = dyn_cast<arith::TruncFOp>(accUser)) {
      if (trOp->getBlock() != &srcBb || !trOp.getResult().hasOneUse())
        return false;
      plan.yTruncOp = trOp.getOperation();
      pubVal = trOp.getResult();
      accUser = *pubVal.getUsers().begin();
    }
    // The RVV member-store binding normally multiplies by the row's inverse
    // at publication. The tiled path matched that exact multiply above and
    // emits it once when committing the output panel.
    if (!accUser || accUser->getBlock() != &srcBb ||
        accUser->getName().stripDialect() != "slice_write" ||
        accUser->getOperand(0) != pubVal ||
        (!isRvv && accUser->hasAttr("weft_host.member_store")))
      return false;
    plan.yWriteOp = accUser;
    plan.yMem = accUser->getOperand(1);
    if (!isa<BlockArgument>(plan.yMem))
      return false;
    auto yMemTy = cast<MemRefType>(plan.yMem.getType());
    Type yElem = yMemTy.getElementType();
    if (!(yElem.isF32() || yElem.isBF16() || yElem.isF16()))
      return false;
    int64_t yRank = yMemTy.getRank();
    plan.yVecMemAx = accUser->getAttrOfType<IntegerAttr>("axis").getInt();
    if (yRank < 2 || plan.yVecMemAx != yRank - 1 ||
        dimOf(plan.yMem, "cpu.strides", plan.yVecMemAx) != 1 ||
        dimOf(plan.yMem, "cpu.shape", plan.yVecMemAx) != plan.DV ||
        axesMap.at(plan.yMem)[plan.yVecMemAx] != plan.axDV)
      return false;
    int64_t yOwnPos = -1;
    for (auto [pos, c] : llvm::enumerate(accUser->getOperands().drop_front(2))) {
      if (c == innerArg) {
        if (yOwnPos >= 0)
          return false;
        yOwnPos = int64_t(pos);
      } else if (!isTopCommon(isTopCommon, c)) {
        return false;
      }
    }
    if (yOwnPos < 0 || dimOf(plan.yMem, "cpu.shape", yOwnPos) < batch ||
        axesMap.at(plan.yMem)[yOwnPos] != plan.axOwn)
      return false;
    plan.yOwnMemAx = yOwnPos;
    return true;
  }

  LogicalResult lowerTiledTwoPassBody(Block &srcBb, TiledTwoPassPlan &plan,
                                      TaskTerm iotaOwn64, TaskTerm iotaTok64,
                                      TaskTerm qSlotOff, TaskTerm tileSlotOff) {
    const int64_t B = batch, T = plan.tokenTile;
    const std::string tokenDim = std::to_string(plan.prefixShape ? -plan.prefixShape : T);
    const std::string vecBTy = "!weft_kernel.value<f32,[" + std::to_string(B) +
                               "],[" + std::to_string(plan.axOwn) + "]>";
    const std::string maskBTy = "!weft_kernel.value<i1,[" + std::to_string(B) +
                                "],[" + std::to_string(plan.axOwn) + "]>";
    const std::string si64BTy = "!weft_kernel.value<si64,[" +
                                std::to_string(B) + "],[" +
                                std::to_string(plan.axOwn) + "]>";
    const std::string si64TTy = "!weft_kernel.value<si64,[" +
                                tokenDim + "],[" +
                                std::to_string(plan.axTok) + "]>";
    const std::string vecTTy = "!weft_kernel.value<f32,[" + tokenDim +
                               "],[" + std::to_string(plan.axTok) + "]>";
    const std::string scoreMatTy =
        "!weft_kernel.value<f32,[" + std::to_string(B) + "," +
        tokenDim + "],[" + std::to_string(plan.axOwn) + "," +
        std::to_string(plan.axTok) + "]>";
    const std::string maskMatTy =
        "!weft_kernel.value<i1,[" + std::to_string(B) + "," +
        tokenDim + "],[" + std::to_string(plan.axOwn) + "," +
        std::to_string(plan.axTok) + "]>";
    const std::string si64MatTy =
        "!weft_kernel.value<si64,[" + std::to_string(B) + "," +
        tokenDim + "],[" + std::to_string(plan.axOwn) + "," +
        std::to_string(plan.axTok) + "]>";
    const std::string qElem =
        scalarType(cast<MemRefType>(plan.qMem.getType()).getElementType());
    const std::string qRawMatTy =
        "!weft_kernel.value<" + qElem + ",[" + std::to_string(B) + "," +
        std::to_string(plan.D) + "],[" + std::to_string(plan.axOwn) + "," +
        std::to_string(plan.axD) + "]>";
    const std::string qF32MatTy =
        "!weft_kernel.value<f32,[" + std::to_string(B) + "," +
        std::to_string(plan.D) + "],[" + std::to_string(plan.axOwn) + "," +
        std::to_string(plan.axD) + "]>";
    const std::string kElem =
        scalarType(cast<MemRefType>(plan.kMem.getType()).getElementType());
    const std::string kRawMatTy =
        "!weft_kernel.value<" + kElem + ",[" + tokenDim + "," +
        std::to_string(plan.D) + "],[" + std::to_string(plan.axTok) + "," +
        std::to_string(plan.axD) + "]>";
    const std::string kF32MatTy =
        "!weft_kernel.value<f32,[" + tokenDim + "," +
        std::to_string(plan.D) + "],[" + std::to_string(plan.axTok) + "," +
        std::to_string(plan.axD) + "]>";
    const std::string kRaw1DTy =
        "!weft_kernel.value<" + kElem + ",[" + std::to_string(plan.D) + "],[" +
        std::to_string(plan.axD) + "]>";
    const std::string kF321DTy =
        "!weft_kernel.value<f32,[" + std::to_string(plan.D) + "],[" +
        std::to_string(plan.axD) + "]>";
    const std::string vElem =
        scalarType(cast<MemRefType>(plan.vMem.getType()).getElementType());
    const std::string vRawMatTy =
        "!weft_kernel.value<" + vElem + ",[" + tokenDim + "," +
        std::to_string(plan.DV) + "],[" + std::to_string(plan.axTok) + "," +
        std::to_string(plan.axDV) + "]>";
    const std::string vF32MatTy =
        "!weft_kernel.value<f32,[" + tokenDim + "," +
        std::to_string(plan.DV) + "],[" + std::to_string(plan.axTok) + "," +
        std::to_string(plan.axDV) + "]>";
    const std::string vRaw1DTy =
        "!weft_kernel.value<" + vElem + ",[" + std::to_string(plan.DV) + "],[" +
        std::to_string(plan.axDV) + "]>";
    const std::string vF321DTy =
        "!weft_kernel.value<f32,[" + std::to_string(plan.DV) + "],[" +
        std::to_string(plan.axDV) + "]>";
    const std::string outMatTy =
        "!weft_kernel.value<f32,[" + std::to_string(B) + "," +
        std::to_string(plan.DV) + "],[" + std::to_string(plan.axOwn) + "," +
        std::to_string(plan.axDV) + "]>";
    const std::string yElem =
        scalarType(cast<MemRefType>(plan.yMem.getType()).getElementType());
    const std::string yMatTy =
        "!weft_kernel.value<" + yElem + ",[" + std::to_string(B) + "," +
        std::to_string(plan.DV) + "],[" + std::to_string(plan.axOwn) + "," +
        std::to_string(plan.axDV) + "]>";

    if (plan.hasCausal || plan.hasLowerBound)
      anyTightenedCausalLoop = true;

    BlockArgument innerArg = srcBb.getArgument(plan.innerAx);
    llvm::DenseSet<Operation *> skipOps;
    skipOps.insert(plan.qReadOp);
    if (plan.qExtOp)
      skipOps.insert(plan.qExtOp);
    if (plan.lowerBoundDefOp && plan.lowerBoundDefOp->getBlock() == &srcBb &&
        llvm::all_of(plan.lowerBoundDefOp->getUsers(), [&](Operation *u) {
          return plan.loop1->isAncestor(u) || plan.stage2Op->isAncestor(u);
        }))
      skipOps.insert(plan.lowerBoundDefOp);
    if (plan.zeroAccInitVal)
      if (Operation *zDef = plan.zeroAccInitVal.getDefiningOp())
        if (zDef->hasOneUse() ||
            llvm::all_of(zDef->getUsers(), [&](Operation *u) {
              return plan.stage2Op->isAncestor(u);
            }))
          skipOps.insert(zDef);
    if (plan.invIfOrSelOp && plan.invIfOrSelOp->hasOneUse())
      skipOps.insert(plan.invIfOrSelOp);
    if (plan.invRecipOp && plan.invRecipOp->hasOneUse())
      skipOps.insert(plan.invRecipOp);
    if (plan.invMassCmpOp && plan.invMassCmpOp->hasOneUse())
      skipOps.insert(plan.invMassCmpOp);
    if (plan.hasDirectRecip)
      if (Operation *dOp = plan.ySplatOp->getOperand(0).getDefiningOp();
          dOp && dOp->hasOneUse())
        skipOps.insert(dOp);
    if (plan.ySplatOp)
      skipOps.insert(plan.ySplatOp);
    if (plan.yMulOp)
      skipOps.insert(plan.yMulOp);
    if (plan.yTruncOp)
      skipOps.insert(plan.yTruncOp);

    TaskTerm qForContract, qRawSaved, scaleTerm, outerScaleTerm, postScaleTerm,
        effBiasSlopeTerm, qBiasTerm, qPosF32, peakVec, massVec, outMat;
    bool directSubCommitted = false;
    bool outInTiledBuf = false;
    const bool nativeQK =
        !isRvv && (qElem == "f32" || qElem == "bf16" || qElem == "f16") &&
        (kElem == "f32" || kElem == "bf16" || kElem == "f16");
    const bool nativeV =
        !isRvv && (vElem == "f32" || vElem == "bf16" || vElem == "f16");
    const int64_t subDV = plan.valueWidth;
    const bool useTiledOut = bool(tiledOutBuf.v);
    const std::string subOutTy =
        "!weft_kernel.value<f32,[" + std::to_string(B) + "," +
        std::to_string(subDV) + "],[" + std::to_string(plan.axOwn) + "," +
        std::to_string(plan.axDV) + "]>";
    const std::string subMaskOutTy =
        "!weft_kernel.value<i1,[" + std::to_string(B) + "," +
        std::to_string(subDV) + "],[" + std::to_string(plan.axOwn) + "," +
        std::to_string(plan.axDV) + "]>";
    const std::string subSi64OutTy =
        "!weft_kernel.value<si64,[" + std::to_string(B) + "," +
        std::to_string(subDV) + "],[" + std::to_string(plan.axOwn) + "," +
        std::to_string(plan.axDV) + "]>";
    const std::string vSubRawMatTy =
        "!weft_kernel.value<" + vElem + ",[" + std::to_string(T) + "," +
        std::to_string(subDV) + "],[" + std::to_string(plan.axTok) + "," +
        std::to_string(plan.axDV) + "]>";
    const std::string vSubF32MatTy =
        "!weft_kernel.value<f32,[" + std::to_string(T) + "," +
        std::to_string(subDV) + "],[" + std::to_string(plan.axTok) + "," +
        std::to_string(plan.axDV) + "]>";
    const std::string vSubRaw1DTy =
        "!weft_kernel.value<" + vElem + ",[" + std::to_string(subDV) + "],[" +
        std::to_string(plan.axDV) + "]>";
    const std::string vSubF321DTy =
        "!weft_kernel.value<f32,[" + std::to_string(subDV) + "],[" +
        std::to_string(plan.axDV) + "]>";
    const std::string ySubMatTy =
        "!weft_kernel.value<" + yElem + ",[" + std::to_string(B) + "," +
        std::to_string(subDV) + "],[" + std::to_string(plan.axOwn) + "," +
        std::to_string(plan.axDV) + "]>";
    TaskTerm subOutSlotOff, trueSubO, zeroSubO;
    if (useTiledOut) {
      std::string idxSubOnAxDVTy = "!weft_kernel.value<index,[" +
                                   std::to_string(subDV) + "],[" +
                                   std::to_string(plan.axDV) + "]>";
      std::string si64SubOnAxDVTy = "!weft_kernel.value<si64,[" +
                                    std::to_string(subDV) + "],[" +
                                    std::to_string(plan.axDV) + "]>";
      Value isAxDV =
          makeOp(b, loc, "task_iota", {}, {b.getIndexType()},
                 {b.getNamedAttr("start", b.getI64IntegerAttr(0)),
                  b.getNamedAttr("end", b.getI64IntegerAttr(subDV)),
                  b.getNamedAttr("val_type", b.getStringAttr(idxSubOnAxDVTy))})
              ->getResult(0);
      TaskTerm iotaSubAxDV64 =
          castOp({isAxDV, idxSubOnAxDVTy}, si64SubOnAxDVTy);
      TaskTerm cDV64 = lit(std::to_string(plan.DV), "si64");
      subOutSlotOff = bin("add", bin("mul", iotaOwn64, cDV64, si64BTy),
                          iotaSubAxDV64, subSi64OutTy);
      trueSubO = newVec(true1, subMaskOutTy);
      zeroSubO = newVec(zeroS, subOutTy);
    }
    auto applyScoreAffine2D = [&](TaskTerm sc, TaskTerm tIv) -> TaskTerm {
      if (scaleTerm.v)
        sc = bin("mul", sc, scaleTerm, scoreMatTy);
      if (effBiasSlopeTerm.v) {
        TaskTerm t64 = castOp(tIv, "si64");
        TaskTerm tPosF32 =
            castOp(bin("add", iotaTok64, t64, si64TTy), vecTTy);
        TaskTerm tBias = bin("mul", tPosF32, effBiasSlopeTerm, vecTTy);
        sc = bin("add", sc, qBiasTerm, scoreMatTy);
        sc = bin("sub", sc, tBias, scoreMatTy);
      }
      if (outerScaleTerm.v)
        sc = bin("mul", sc, outerScaleTerm, scoreMatTy);
      return sc;
    };
    auto applyScoreAffine1D = [&](TaskTerm sc1D, TaskTerm tIv) -> TaskTerm {
      if (scaleTerm.v)
        sc1D = bin("mul", sc1D, scaleTerm, vecBTy);
      if (effBiasSlopeTerm.v) {
        TaskTerm tPosS = castOp(castOp(tIv, "si64"), "f32");
        TaskTerm tBiasS = bin("mul", tPosS, effBiasSlopeTerm, "f32");
        sc1D = bin("add", sc1D, qBiasTerm, vecBTy);
        sc1D = bin("sub", sc1D, tBiasS, vecBTy);
      }
      if (outerScaleTerm.v)
        sc1D = bin("mul", sc1D, outerScaleTerm, vecBTy);
      return sc1D;
    };
    auto scoreProduct = [&](TaskTerm left, TaskTerm right) {
      if (!isRvv || plan.fusedScore)
        return outerContractOp(left, right, plan.axD, scoreMatTy, plan.scoreEngine);
      // RVV stream-contract uses vfmacc. Reassociation of the sum can still
      // require each FP32 product to round before the reduction.
      std::string products = "!weft_kernel.value<f32,[" + std::to_string(B) + "," +
          std::to_string(plan.D) + "," + std::to_string(T) + "],[" +
          std::to_string(plan.axOwn) + "," + std::to_string(plan.axD) + "," +
          std::to_string(plan.axTok) + "]>";
      return reduceOp(bin("mul", left, right, products), "add", 1, scoreMatTy);
    };
    auto applyPostSubScale = [&](TaskTerm diff, StringRef ty) -> TaskTerm {
      if (postScaleTerm.v)
        diff = bin("mul", diff, postScaleTerm, ty);
      return diff;
    };
    // First binary32 input whose exponential rounds to a normal result.
    // For exp this is ceil_f32(log(2^-126 - 2^-150)); for exp2 it is -126.
    TaskTerm firstNormal = !isRvv && plan.flushExpOutput
                               ? lit(plan.useExp2 ? "-126.0" : "-87.33654022216796875", "f32")
                               : TaskTerm{};
    auto expWeight = [&](TaskTerm diff, TaskTerm zero, StringRef ty,
                         StringRef maskTy, bool narrow = true) {
      if (narrow && plan.reducedWeightExp) {
        auto intTy = ty.str();
        intTy.replace(intTy.find("f32"), 3, "si32");
        auto literal = [&](float v) {
          auto bits = llvm::APFloat(v).bitcastToAPInt().getZExtValue();
          return newVec(lit("0x" + llvm::utohexstr(bits), "f32"), ty);
        };
        auto binary = [&](StringRef k, TaskTerm x, TaskTerm y) {
          return bin(k, x, y, ty);
        };
        auto fma = [&](TaskTerm a, TaskTerm x, TaskTerm y) {
          return bin("add", bin("mul", a, x, ty), y, ty);
        };
        auto compare = [&](StringRef k, TaskTerm x, TaskTerm y) {
          return cmp(k, x, y, maskTy);
        };
        auto select = [&](TaskTerm m, TaskTerm x, TaskTerm y) {
          return sel(m, x, y, ty);
        };
        auto convert = [&](TaskTerm x, StringRef to) {
          if (to != "bitcast")
            return castOp(x, to == "int32" ? StringRef(intTy) : ty);
          auto bits =
              makeOp(b, loc, "task_cast", {x.v}, {b.getIndexType()},
                     {b.getNamedAttr("op_kind", b.getStringAttr("bitcast")),
                      b.getNamedAttr("in_type", b.getStringAttr(x.type)),
                      b.getNamedAttr("val_type", b.getStringAttr(ty))})
                  ->getResult(0);
          return TaskTerm{bits, ty.str()};
        };
        return intentdsl::cpu::reducedWeightExp(
            diff, literal, binary, fma, compare, select,
            [&](TaskTerm x) { return unaryOp("floor", x); }, convert,
            [&](TaskTerm x) { return compare("ne", x, x); });
      }
      TaskTerm flush;
      if (firstNormal.v) {
        flush = cmp("lt", diff, firstNormal, maskTy);
        // Avoid producing subnormals in the vector math library. With an
        // ordered less-than, a NaN keeps its original argument and result.
        diff = sel(flush, firstNormal, diff, ty);
      }
      TaskTerm weight = unaryOp(plan.useExp2 && !isRvv ? "exp2" : "exp", diff);
      return flush.v ? sel(flush, zero, weight, ty) : weight;
    };
    auto emitWindowMask2D = [&](TaskTerm tVec64, TaskTerm boundVec64,
                                StringRef causalPred, TaskTerm lowerVec64,
                                StringRef lowerPred) -> TaskTerm {
      TaskTerm m;
      if (plan.hasCausal)
        m = cmp(causalPred, boundVec64, tVec64, maskMatTy);
      if (plan.hasLowerBound) {
        TaskTerm mLo = cmp(lowerPred, lowerVec64, tVec64, maskMatTy);
        m = m.v ? bin("and", m, mLo, maskMatTy) : mLo;
      }
      return m;
    };
    auto emitWindowMask1D = [&](TaskTerm t64, TaskTerm boundVec64,
                                StringRef causalPred, TaskTerm lowerVec64,
                                StringRef lowerPred) -> TaskTerm {
      TaskTerm m;
      if (plan.hasCausal)
        m = cmp(causalPred, boundVec64, t64, maskBTy);
      if (plan.hasLowerBound) {
        TaskTerm mLo = cmp(lowerPred, lowerVec64, t64, maskBTy);
        m = m.v ? bin("and", m, mLo, maskBTy) : mLo;
      }
      return m;
    };
    auto emitExpWeight2D = [&](TaskTerm diff, TaskTerm tIv, TaskTerm boundVec64,
                               StringRef causalPred, TaskTerm lowerVec64,
                               StringRef lowerPred) -> TaskTerm {
      if (plan.useExp2 && isRvv)
        diff = bin("mul", diff, ln2S, scoreMatTy);
      TaskTerm ex = expWeight(diff, zeroM, scoreMatTy, maskMatTy);
      if (plan.hasCausal || plan.hasLowerBound) {
        TaskTerm t64 = castOp(tIv, "si64");
        TaskTerm tVec64 = bin("add", iotaTok64, t64, si64TTy);
        TaskTerm m = emitWindowMask2D(tVec64, boundVec64, causalPred,
                                      lowerVec64, lowerPred);
        return sel(m, ex, zeroM, scoreMatTy);
      }
      return ex;
    };
    auto emitExpWeight1D = [&](TaskTerm diff1D, TaskTerm tIv,
                               TaskTerm boundVec64, StringRef causalPred,
                               TaskTerm lowerVec64,
                               StringRef lowerPred) -> TaskTerm {
      if (plan.useExp2 && isRvv)
        diff1D = bin("mul", diff1D, ln2S, vecBTy);
      TaskTerm ex1D = expWeight(diff1D, zeroV, vecBTy, maskBTy);
      if (plan.hasCausal || plan.hasLowerBound) {
        TaskTerm t64 = castOp(tIv, "si64");
        TaskTerm m1D = emitWindowMask1D(t64, boundVec64, causalPred, lowerVec64,
                                        lowerPred);
        return sel(m1D, ex1D, zeroV, vecBTy);
      }
      return ex1D;
    };
    auto computeInvVec = [&](TaskTerm mv) -> TaskTerm {
      if (plan.hasDirectRecip)
        return bin("div", oneS, mv, vecBTy);
      if (plan.invMassZeroGuard)
        return sel(cmp("eq", mv, zeroV, maskBTy), zeroV,
                   bin("div", oneS, mv, vecBTy), vecBTy);
      std::optional<bool> staticCond;
      if (auto cmpC = plan.invCondVal.getDefiningOp<arith::CmpIOp>()) {
        auto lC = staticIndexVal(fn, cmpC.getLhs());
        auto rC = staticIndexVal(fn, cmpC.getRhs());
        if (lC && rC) {
          if (cmpC.getPredicate() == arith::CmpIPredicate::eq)
            staticCond = (*lC == *rC);
          else if (cmpC.getPredicate() == arith::CmpIPredicate::ne)
            staticCond = (*lC != *rC);
        }
      }
      if (staticCond) {
        bool useZero =
            *staticCond ? plan.invZeroWhenTrue : !plan.invZeroWhenTrue;
        return useZero ? zeroV : bin("div", oneS, mv, vecBTy);
      }
      TaskTerm condTerm = lanes[0].at(plan.invCondVal);
      ArrayAttr rTy = b.getArrayAttr({b.getStringAttr(vecBTy)});
      Operation *invIf =
          makeOp(b, loc, "task_if", {condTerm.v}, {b.getIndexType()},
                 {b.getNamedAttr("res_types", rTy)}, 2);
      {
        Block &tBb = invIf->getRegion(0).emplaceBlock();
        OpBuilder::InsertionGuard tg(b);
        b.setInsertionPointToEnd(&tBb);
        TaskTerm vT = plan.invZeroWhenTrue ? zeroV : bin("div", oneS, mv, vecBTy);
        makeOp(b, loc, "task_yield", {vT.v}, {},
               {b.getNamedAttr("val_types", rTy)});
      }
      {
        Block &eBb = invIf->getRegion(1).emplaceBlock();
        OpBuilder::InsertionGuard eg(b);
        b.setInsertionPointToEnd(&eBb);
        TaskTerm vE = plan.invZeroWhenTrue ? bin("div", oneS, mv, vecBTy) : zeroV;
        makeOp(b, loc, "task_yield", {vE.v}, {},
               {b.getNamedAttr("val_types", rTy)});
      }
      return {invIf->getResult(0), vecBTy};
    };
    auto loC = staticIndexVal(fn, plan.loop1.getLowerBound());
    auto hiMax = maxStaticIndexVal(fn, plan.loop1.getUpperBound());
    bool zeroStaticLb = !plan.hasLowerBound && loC && *loC == 0;
    bool staticallyFitsWindow =
        plan.hasScoreBuffer &&
        (!plan.windowGuarded ||
         (loC && hiMax && (*hiMax - *loC) <= plan.scoreSlots));
    bool exactOrigTiles =
        isStaticMultipleOf(fn, plan.loop1.getLowerBound(), T) &&
        isStaticMultipleOf(fn, plan.loop1.getUpperBound(), T);
    bool online = plan.online;
    bool exactTiles =
        online || (!plan.hasLowerBound && exactOrigTiles &&
                   (!plan.hasCausal || (plan.causalBoundVal == innerArg &&
                                        plan.causalInclusive && B % T == 0)));

    auto tightenWindowLb = [&](TaskTerm origLbTerm,
                               TaskTerm origUbTerm) -> TaskTerm {
      if (!plan.hasLowerBound)
        return origLbTerm;
      TaskTerm origLb64 = castOp(origLbTerm, "si64");
      TaskTerm origUb64 = castOp(origUbTerm, "si64");
      TaskTerm lo64 = castOp(lanes[0].at(plan.lowerBaseVal), "si64");
      if (plan.lowerOffsetVal) {
        TaskTerm off64 = castOp(lanes[0].at(plan.lowerOffsetVal), "si64");
        lo64 = bin(plan.lowerOffsetIsSub ? "sub" : "add", lo64, off64, "si64");
      }
      if (!plan.lowerInclusive)
        lo64 = bin("add", lo64, lit("1", "si64"), "si64");
      TaskTerm clampedLo =
          sel(cmp("gt", lo64, origLb64, "i1"), lo64, origLb64, "si64");
      clampedLo =
          sel(cmp("lt", clampedLo, origUb64, "i1"), clampedLo, origUb64, "si64");
      if (online) {
        auto tile = lit(std::to_string(T), "si64");
        auto dLo = bin("mul",
                       bin("div", bin("sub", clampedLo, origLb64, "si64"), tile,
                           "si64"),
                       tile, "si64");
        clampedLo = bin("add", origLb64, dLo, "si64");
      }
      return castOp(clampedLo, "index");
    };
    auto buildWindowBoundVecs = [&](TaskTerm &boundVec64,
                                    TaskTerm &lowerVec64) {
      if (plan.hasCausal) {
        if (plan.causalBoundVal == innerArg) {
          TaskTerm qb64 = castOp(lanes[0].at(innerArg), "si64");
          boundVec64 = bin("add", iotaOwn64, qb64, si64BTy);
        } else {
          TaskTerm bs64 = castOp(lanes[0].at(plan.causalBoundVal), "si64");
          boundVec64 = newVec(bs64, si64BTy);
        }
      }
      if (plan.hasLowerBound) {
        if (plan.lowerBaseVal == innerArg) {
          TaskTerm qb64 = castOp(lanes[0].at(innerArg), "si64");
          lowerVec64 = bin("add", iotaOwn64, qb64, si64BTy);
        } else {
          TaskTerm ls64 = castOp(lanes[0].at(plan.lowerBaseVal), "si64");
          lowerVec64 = newVec(ls64, si64BTy);
        }
        if (plan.lowerOffsetVal) {
          TaskTerm off64 = castOp(lanes[0].at(plan.lowerOffsetVal), "si64");
          lowerVec64 = bin(plan.lowerOffsetIsSub ? "sub" : "add", lowerVec64,
                           off64, si64BTy);
        }
      }
    };

    auto tightenCausalUb = [&](TaskTerm lbTerm, TaskTerm origUbTerm) -> TaskTerm {
      if (!plan.hasCausal)
        return origUbTerm;
      TaskTerm lb64 = castOp(lbTerm, "si64");
      TaskTerm ub64 = castOp(origUbTerm, "si64");
      TaskTerm lim64;
      if (plan.causalBoundVal == innerArg) {
        int64_t delta = (B - 1) + (plan.causalInclusive ? 1 : 0);
        lim64 = bin("add", castOp(lanes[0].at(innerArg), "si64"),
                    lit(std::to_string(delta), "si64"), "si64");
      } else {
        lim64 = castOp(lanes[0].at(plan.causalBoundVal), "si64");
        if (plan.causalInclusive)
          lim64 = bin("add", lim64, lit("1", "si64"), "si64");
      }
      TaskTerm clampedLo = sel(cmp("gt", lim64, lb64, "i1"), lim64, lb64, "si64");
      TaskTerm clampedUb = sel(cmp("lt", clampedLo, ub64, "i1"), clampedLo, ub64, "si64");
      if (online) {
        auto tile = lit(std::to_string(T), "si64");
        auto length = bin("sub", clampedUb, lb64, "si64");
        auto n =
            bin("div",
                bin("add", length, lit(std::to_string(T - 1), "si64"), "si64"),
                tile, "si64");
        clampedUb = bin("add", lb64, bin("mul", n, tile, "si64"), "si64");
      }
      auto clipped = castOp(clampedUb, "index");
      if (minimumPackedTokens.v)
        return sel(cmp("gt", minimumPackedTokens, clipped, "i1"),
                   origUbTerm, clipped, "index");
      return clipped;
    };

    auto extractScalarLanes = [&](TaskTerm vec, Value ssaVal) {
      for (int64_t l = 0; l < B; ++l) {
        TaskTerm lIdx = idx(l);
        Value ex =
            makeOp(b, loc, "task_extract", {vec.v, lIdx.v}, {b.getIndexType()},
                   {b.getNamedAttr("selector", b.getStringAttr("index")),
                    b.getNamedAttr("in_type", b.getStringAttr(vec.type)),
                    b.getNamedAttr("point_type", b.getStringAttr("index")),
                    b.getNamedAttr("val_type", b.getStringAttr("f32"))})
                ->getResult(0);
        lanes[l][ssaVal] = {ex, "f32"};
      }
    };

    for (Operation &op : srcBb.without_terminator()) {
      if (op.getName().getStringRef() == "cpu.local_buffer" ||
          skipOps.contains(&op))
        continue;

      if (&op == plan.loop1.getOperation()) {
        // Admit 2D Q[B, D] and pre-apply scalar score scale once
        SmallVector<Value, 4> qOtherCoords;
        for (auto [pos, c] :
             llvm::enumerate(plan.qReadOp->getOperands().drop_front()))
          if (int64_t(pos) != plan.qOwnMemAx)
            qOtherCoords.push_back(c);
        TaskTerm qSl =
            slice2D(plan.qMem, qOtherCoords, plan.qOwnMemAx, plan.qVecMemAx);
        TaskTerm c0 = idx(0), c1 = idx(1), cT = idx(T);
        TaskTerm qRaw = subview2D(qSl, lanes[0].at(innerArg).v, c0.v, B, plan.D,
                                  true, qRawMatTy);
        qRawSaved = qRaw;
        qForContract =
            (nativeQK || qElem == "f32") ? qRaw : castOp(qRaw, qF32MatTy);
        scaleTerm = plan.scaleVal ? lanes[0].at(plan.scaleVal) : TaskTerm{};
        outerScaleTerm =
            plan.outerScaleVal ? lanes[0].at(plan.outerScaleVal) : TaskTerm{};
        postScaleTerm =
            plan.postScaleVal ? lanes[0].at(plan.postScaleVal) : TaskTerm{};
        if (plan.biasSlopeVal) {
          TaskTerm rawSlope = lanes[0].at(plan.biasSlopeVal);
          effBiasSlopeTerm = plan.biasNegate
                                 ? rawSlope
                                 : bin("sub", zeroS, rawSlope, "f32");
          if (outerScaleTerm.v) {
            if (scaleTerm.v)
              scaleTerm = bin("mul", scaleTerm, outerScaleTerm, "f32");
            else
              scaleTerm = outerScaleTerm;
            effBiasSlopeTerm =
                bin("mul", effBiasSlopeTerm, outerScaleTerm, "f32");
            outerScaleTerm = TaskTerm{};
          }
          TaskTerm qb64 = castOp(lanes[0].at(innerArg), "si64");
          qPosF32 = castOp(bin("add", iotaOwn64, qb64, si64BTy), vecBTy);
          qBiasTerm = bin("mul", qPosF32, effBiasSlopeTerm, vecBTy);
        }

        SmallVector<Value, 4> kOtherCoords;
        for (auto [pos, c] : llvm::enumerate(plan.kCoords))
          if (int64_t(pos) != plan.kTokCoordPos)
            kOtherCoords.push_back(c);
        TaskTerm kSl2D =
            slice2D(plan.kMem, kOtherCoords, plan.kTokMemAx, plan.kVecMemAx);

        TaskTerm origLb = lanes[0].at(plan.loop1.getLowerBound());
        TaskTerm origUb = lanes[0].at(plan.loop1.getUpperBound());
        TaskTerm lb = tightenWindowLb(origLb, origUb);
        TaskTerm ub = tightenCausalUb(lb, origUb);
        TaskTerm tMain = ub;
        if (!exactTiles) {
          TaskTerm span = bin("sub", ub, lb, "index");
          TaskTerm nTiles = bin("div", span, cT, "index");
          tMain = bin("add", lb, bin("mul", nTiles, cT, "index"), "index");
        }

        TaskTerm boundVec64, lowerVec64;
        StringRef causalPred = plan.causalInclusive ? "ge" : "gt";
        StringRef lowerPred = plan.lowerInclusive ? "le" : "lt";
        buildWindowBoundVecs(boundVec64, lowerVec64);

        if (plan.prefixShape) {
          TaskTerm minimum{plan.minimumValueTokens, "index"};
          auto count = sel(cmp("gt", minimum, ub, "i1"), minimum, ub, "index");
          auto limit = makeOp(b, loc, "task_local_shape", {count.v}, {b.getIndexType()},
                              {b.getNamedAttr("id", b.getI64IntegerAttr(plan.prefixShape))})->getResult(0);
          TaskTerm length{limit, "index"};
          auto multiple = cmp("eq", bin("mod", length, idx(2), "index"), c0, "i1");
          makeOp(b, loc, "task_assume", {multiple.v});
          auto tokenIndex = "!weft_kernel.value<index,[" + tokenDim + "],[" +
                            std::to_string(plan.axTok) + "]>";
          auto ramp = makeOp(b, loc, "task_dynamic_iota", {limit}, {b.getIndexType()},
                             {b.getNamedAttr("val_type", b.getStringAttr(tokenIndex))})->getResult(0);
          iotaTok64 = castOp({ramp, tokenIndex}, si64TTy);
          auto keys = subview2D(kSl2D, lb.v, c0.v, -plan.prefixShape, plan.D, true, kRawMatTy, limit);
          auto scores = applyScoreAffine2D(outerContractOp(qForContract, keys, plan.axD,
                                           scoreMatTy, plan.scoreEngine), lb);
          auto validScores = cmp(causalPred, boundVec64, iotaTok64, maskMatTy);
          peakVec = reduceOp(sel(validScores, scores, ninfS, scoreMatTy), "max", 1, vecBTy);
          auto delta = applyPostSubScale(bin("sub", scores, peakVec, scoreMatTy), scoreMatTy);
          auto weights = sel(validScores, expWeight(delta, zeroS, scoreMatTy, maskMatTy),
                             zeroS, scoreMatTy);
          massVec = reduceOp(weights, "add", 1, vecBTy);
          auto narrowedTy = scoreMatTy;
          narrowedTy.replace(narrowedTy.find("<f32,") + 1, 3, scalarType(*plan.weightRoundType));
          auto narrow = castOp(weights, narrowedTy);
          SmallVector<Value> coordinates;
          for (auto [pos, c] : llvm::enumerate(plan.vCoords))
            if (int64_t(pos) != plan.vTokCoordPos)
              coordinates.push_back(c);
          auto vView = slice2D(plan.vMem, coordinates, plan.vTokMemAx, plan.vVecMemAx);
          auto v = subview2D(vView, lb.v, c0.v, -plan.prefixShape, plan.DV, true, vRawMatTy, limit);
          outMat = outerContractOp(narrow, v, plan.axTok, outMatTy, plan.valueEngine);
          if (llvm::any_of(plan.loop1.getResult(0).getUsers(),
                           [&](Operation *u) { return !plan.stage2Op->isAncestor(u); }))
            extractScalarLanes(peakVec, plan.loop1.getResult(0));
          continue;
        }

        if (online && exactTiles) {
          SmallVector<Value> vCoords;
          for (auto [pos, c] : llvm::enumerate(plan.vCoords))
            if (int64_t(pos) != plan.vTokCoordPos)
              vCoords.push_back(c);
          auto vView =
              slice2D(plan.vMem, vCoords, plan.vTokMemAx, plan.vVecMemAx);
          auto tys =
              b.getArrayAttr({b.getStringAttr(vecBTy), b.getStringAttr(vecBTy),
                              b.getStringAttr(outMatTy)});
          Operation *fold = makeOp(
              b, loc, "task_for", {lb.v, ub.v, cT.v, ninfV.v, zeroV.v, zeroO.v},
              {b.getIndexType(), b.getIndexType(), b.getIndexType()},
              {b.getNamedAttr("iter_types", tys)}, 1);
          {
            auto &bb = fold->getRegion(0).emplaceBlock();
            auto arg = [&](StringRef ty) {
              return TaskTerm{bb.addArgument(b.getIndexType(), loc), ty.str()};
            };
            auto t = arg("index"), max0 = arg(vecBTy), mass0 = arg(vecBTy),
                 acc0 = arg(outMatTy);
            OpBuilder::InsertionGuard insertion(b);
            b.setInsertionPointToEnd(&bb);
            auto k = subview2D(kSl2D, t.v, c0.v, T, plan.D, true, kRawMatTy);
            auto scores = applyScoreAffine2D(
                outerContractOp(qForContract, k, plan.axD, scoreMatTy,
                                plan.scoreEngine),
                t);
            TaskTerm valid;
            if (!exactOrigTiles || plan.hasCausal || plan.hasLowerBound) {
              auto cols = bin("add", iotaTok64, castOp(t, "si64"), si64TTy);
              if (!exactOrigTiles) {
                auto limit =
                    castOp(lanes[0].at(plan.loop1.getUpperBound()), "si64");
                valid = cmp("lt", cols, limit,
                            "!weft_kernel.value<i1,[" + std::to_string(T) +
                                "],[" + std::to_string(plan.axTok) + "]>");
              }
              if (plan.hasCausal || plan.hasLowerBound) {
                auto winMask = emitWindowMask2D(cols, boundVec64, causalPred,
                                                lowerVec64, lowerPred);
                valid =
                    valid.v ? bin("and", winMask, valid, maskMatTy) : winMask;
              }
            }
            auto selected =
                valid.v ? sel(valid, scores, ninfM, scoreMatTy) : scores;
            auto max1 =
                bin("max", max0, reduceOp(selected, "max", 1, vecBTy), vecBTy);
            auto [alpha, mass1, w] = intentdsl::kir::mergeNormalizationPanel(
                max0, max1, mass0,
                [&](TaskTerm peak) {
                  return sel(cmp("ne", peak, ninfV, maskBTy), peak, zeroV,
                             vecBTy);
                },
                [&](TaskTerm oldPeak, TaskTerm origin) {
                  auto delta = applyPostSubScale(
                      bin("sub", oldPeak, origin, vecBTy), vecBTy);
                  auto scale = expWeight(delta, zeroV, vecBTy, maskBTy, false);
                  return sel(cmp("eq", oldPeak, ninfV, maskBTy), zeroV, scale,
                             vecBTy);
                },
                [&](TaskTerm origin) {
                  auto delta = applyPostSubScale(
                      bin("sub", scores, origin, scoreMatTy), scoreMatTy);
                  if (plan.useExp2 && isRvv)
                    delta = bin("mul", delta, ln2S, scoreMatTy);
                  auto weights = expWeight(delta, zeroM, scoreMatTy, maskMatTy);
                  if (valid.v)
                    weights = sel(valid, weights, zeroM, scoreMatTy);
                  return std::pair{reduceOp(weights, "add", 1, vecBTy),
                                   weights};
                },
                [&](TaskTerm mass, TaskTerm scale) {
                  return bin("mul", mass, scale, vecBTy);
                },
                [&](TaskTerm oldMass, TaskTerm tileMass) {
                  return bin("add", oldMass, tileMass, vecBTy);
                });
            if (plan.weightRoundType) {
              std::string ty = scoreMatTy;
              ty.replace(ty.find("<f32,") + 1, 3,
                         scalarType(*plan.weightRoundType));
              w = castOp(w, ty);
            }
            auto v = subview2D(vView, t.v, c0.v, T, plan.DV, true, vRawMatTy);
            auto prior = bin("mul", acc0, alpha, outMatTy);
            auto product =
                outerContractOp(w, v, plan.axTok, outMatTy, plan.valueEngine);
            auto acc1 = bin("add", prior, product, outMatTy);
            acc1.v.getDefiningOp()->setAttr("fastmath", plan.accumulatorFlags);
            makeOp(b, loc, "task_yield", {max1.v, mass1.v, acc1.v}, {},
                   {b.getNamedAttr("val_types", tys)});
          }
          peakVec = {fold->getResult(0), vecBTy};
          massVec = {fold->getResult(1), vecBTy};
          outMat = {fold->getResult(2), outMatTy};
          if (llvm::any_of(
                  plan.loop1.getResult(0).getUsers(),
                  [&](Operation *u) { return !plan.stage2Op->isAncestor(u); }))
            extractScalarLanes(peakVec, plan.loop1.getResult(0));
          continue;
        }
        // Pass 1 main loop (step = T)
        Operation *p1Main = makeOp(
            b, loc, "task_for", {lb.v, tMain.v, cT.v, ninfV.v},
            {b.getIndexType()},
            {b.getNamedAttr("iter_types",
                            b.getArrayAttr({b.getStringAttr(vecBTy)}))},
            1);
        {
          Block &fBb = p1Main->getRegion(0).emplaceBlock();
          TaskTerm tIv{fBb.addArgument(b.getIndexType(), loc), "index"};
          TaskTerm pkIter{fBb.addArgument(b.getIndexType(), loc), vecBTy};
          OpBuilder::InsertionGuard g(b);
          b.setInsertionPointToEnd(&fBb);
          TaskTerm kRaw =
              subview2D(kSl2D, tIv.v, c0.v, T, plan.D, true, kRawMatTy);
          TaskTerm kForC =
              (nativeQK || kElem == "f32") ? kRaw : castOp(kRaw, kF32MatTy);
          TaskTerm sc = scoreProduct(qForContract, kForC);
          sc = applyScoreAffine2D(sc, tIv);
          if (plan.hasScoreBuffer) {
            TaskTerm offIdx =
                zeroStaticLb ? tIv : bin("sub", tIv, lb, "index");
            TaskTerm off64 = castOp(offIdx, "si64");
            TaskTerm baseOff = bin("mul", off64, cB64, "si64");
            TaskTerm pOff = bin("add", tileSlotOff, baseOff, si64MatTy);
            auto emitStore = [&]() {
              makeOp(b, loc, "task_ptr_store",
                     {tiledScoreBuf.v, pOff.v, trueM.v, sc.v}, {},
                     {b.getNamedAttr(
                          "ptr_type",
                          b.getStringAttr("!weft_kernel.pointer<f32>")),
                      b.getNamedAttr("val_type", b.getStringAttr(scoreMatTy))});
            };
            if (staticallyFitsWindow) {
              emitStore();
            } else {
              TaskTerm inW = cmp("lt", off64,
                                 lit(std::to_string(plan.scoreSlots), "si64"),
                                 "i1");
              Operation *wIf = makeOp(
                  b, loc, "task_if", {inW.v}, {},
                  {b.getNamedAttr("res_types", b.getArrayAttr({}))}, 2);
              Block &wBb = wIf->getRegion(0).emplaceBlock();
              OpBuilder::InsertionGuard wg(b);
              b.setInsertionPointToEnd(&wBb);
              emitStore();
              makeOp(b, loc, "task_yield", {}, {},
                     {b.getNamedAttr("val_types", b.getArrayAttr({}))});
            }
          }
          TaskTerm msc = sc;
          if (plan.hasCausal || plan.hasLowerBound) {
            TaskTerm t64 = castOp(tIv, "si64");
            TaskTerm tVec64 = bin("add", iotaTok64, t64, si64TTy);
            TaskTerm m = emitWindowMask2D(tVec64, boundVec64, causalPred,
                                          lowerVec64, lowerPred);
            msc = sel(m, sc, ninfM, scoreMatTy);
          }
          TaskTerm rmax = reduceOp(msc, "max", 1, vecBTy);
          TaskTerm npk = bin("max", pkIter, rmax, vecBTy);
          makeOp(b, loc, "task_yield", {npk.v}, {},
                 {b.getNamedAttr("val_types",
                                 b.getArrayAttr({b.getStringAttr(vecBTy)}))});
        }
        peakVec = {p1Main->getResult(0), vecBTy};

        if (!exactTiles) {
          TaskTerm hasTail =
              cmp("lt", castOp(tMain, "si64"), castOp(ub, "si64"), "i1");
          ArrayAttr pkResTy = b.getArrayAttr({b.getStringAttr(vecBTy)});
          Operation *tailIf =
              makeOp(b, loc, "task_if", {hasTail.v}, {b.getIndexType()},
                     {b.getNamedAttr("res_types", pkResTy)}, 2);
          {
            Block &tIfBb = tailIf->getRegion(0).emplaceBlock();
            OpBuilder::InsertionGuard ig(b);
            b.setInsertionPointToEnd(&tIfBb);
            TaskTerm qTailF32 =
                (qElem == "f32") ? qRawSaved : castOp(qRawSaved, qF32MatTy);
            Operation *p1Tail = makeOp(
                b, loc, "task_for", {tMain.v, ub.v, c1.v, peakVec.v},
                {b.getIndexType()},
                {b.getNamedAttr("iter_types", pkResTy)}, 1);
            {
              Block &fBb = p1Tail->getRegion(0).emplaceBlock();
              TaskTerm tIv{fBb.addArgument(b.getIndexType(), loc), "index"};
              TaskTerm pkIter{fBb.addArgument(b.getIndexType(), loc), vecBTy};
              OpBuilder::InsertionGuard g(b);
              b.setInsertionPointToEnd(&fBb);
              TaskTerm kRaw1D =
                  slice1DAtTok(plan.kMem, plan.kCoords, plan.kTokCoordPos,
                               tIv.v, plan.kVecMemAx, kRaw1DTy);
              TaskTerm kF1D =
                  (kElem == "f32") ? kRaw1D : castOp(kRaw1D, kF321DTy);
              TaskTerm prod = bin("mul", qTailF32, kF1D, qF32MatTy);
              TaskTerm sc1D = reduceOp(prod, "add", 1, vecBTy);
              sc1D = applyScoreAffine1D(sc1D, tIv);
              if (plan.hasScoreBuffer) {
                TaskTerm offIdx =
                    zeroStaticLb ? tIv : bin("sub", tIv, lb, "index");
                TaskTerm off64 = castOp(offIdx, "si64");
                TaskTerm baseOff = bin("mul", off64, cB64, "si64");
                TaskTerm pOff1D = bin("add", qSlotOff, baseOff, si64BTy);
                auto emitStore1D = [&]() {
                  makeOp(b, loc, "task_ptr_store",
                         {tiledScoreBuf.v, pOff1D.v, trueB.v, sc1D.v}, {},
                         {b.getNamedAttr(
                              "ptr_type",
                              b.getStringAttr("!weft_kernel.pointer<f32>")),
                          b.getNamedAttr("val_type", b.getStringAttr(vecBTy))});
                };
                if (staticallyFitsWindow) {
                  emitStore1D();
                } else {
                  TaskTerm inW = cmp("lt", off64,
                                     lit(std::to_string(plan.scoreSlots), "si64"),
                                     "i1");
                  Operation *wIf = makeOp(
                      b, loc, "task_if", {inW.v}, {},
                      {b.getNamedAttr("res_types", b.getArrayAttr({}))}, 2);
                  Block &wBb = wIf->getRegion(0).emplaceBlock();
                  OpBuilder::InsertionGuard wg(b);
                  b.setInsertionPointToEnd(&wBb);
                  emitStore1D();
                  makeOp(b, loc, "task_yield", {}, {},
                         {b.getNamedAttr("val_types", b.getArrayAttr({}))});
                }
              }
              TaskTerm msc1D = sc1D;
              if (plan.hasCausal || plan.hasLowerBound) {
                TaskTerm t64 = castOp(tIv, "si64");
                TaskTerm m1D = emitWindowMask1D(t64, boundVec64, causalPred,
                                                lowerVec64, lowerPred);
                msc1D = sel(m1D, sc1D, ninfV, vecBTy);
              }
              TaskTerm npk = bin("max", pkIter, msc1D, vecBTy);
              makeOp(b, loc, "task_yield", {npk.v}, {},
                     {b.getNamedAttr("val_types", pkResTy)});
            }
            makeOp(b, loc, "task_yield", {p1Tail->getResult(0)}, {},
                   {b.getNamedAttr("val_types", pkResTy)});
          }
          {
            Block &eIfBb = tailIf->getRegion(1).emplaceBlock();
            OpBuilder::InsertionGuard eg(b);
            b.setInsertionPointToEnd(&eIfBb);
            makeOp(b, loc, "task_yield", {peakVec.v}, {},
                   {b.getNamedAttr("val_types", pkResTy)});
          }
          peakVec = {tailIf->getResult(0), vecBTy};
        }
        if (llvm::any_of(plan.loop1.getResult(0).getUsers(), [&](Operation *u) {
              return !plan.stage2Op->isAncestor(u);
            }))
          extractScalarLanes(peakVec, plan.loop1.getResult(0));
        continue;
      }

      if (&op == plan.stage2Op) {
        if (plan.prefixShape || (online && exactTiles)) {
          if (llvm::any_of(plan.stage2MassRes.getUsers(), [&](Operation *u) {
                return !skipOps.contains(u) &&
                       (!plan.invIfOrSelOp ||
                        !plan.invIfOrSelOp->isAncestor(u));
              }))
            extractScalarLanes(massVec, plan.stage2MassRes);
          continue;
        }
        TaskTerm c0 = idx(0), c1 = idx(1), cT = idx(T);
        TaskTerm origLb = lanes[0].at(plan.loop1.getLowerBound());
        TaskTerm origUb = lanes[0].at(plan.loop1.getUpperBound());
        TaskTerm lb = tightenWindowLb(origLb, origUb);
        TaskTerm ub = tightenCausalUb(lb, origUb);
        TaskTerm span = (!exactTiles || (plan.hasScoreBuffer && !staticallyFitsWindow))
                            ? bin("sub", ub, lb, "index")
                            : TaskTerm{};
        TaskTerm tMain = ub;
        if (!exactTiles) {
          TaskTerm nTiles = bin("div", span, cT, "index");
          tMain = bin("add", lb, bin("mul", nTiles, cT, "index"), "index");
        }

        SmallVector<Value, 4> kOtherCoords, vOtherCoords;
        for (auto [pos, c] : llvm::enumerate(plan.kCoords))
          if (int64_t(pos) != plan.kTokCoordPos)
            kOtherCoords.push_back(c);
        for (auto [pos, c] : llvm::enumerate(plan.vCoords))
          if (int64_t(pos) != plan.vTokCoordPos)
            vOtherCoords.push_back(c);
        TaskTerm vSl2D =
            slice2D(plan.vMem, vOtherCoords, plan.vTokMemAx, plan.vVecMemAx);

        TaskTerm boundVec64, lowerVec64;
        StringRef causalPred = plan.causalInclusive ? "ge" : "gt";
        StringRef lowerPred = plan.lowerInclusive ? "le" : "lt";
        buildWindowBoundVecs(boundVec64, lowerVec64);

        std::string narrowScoreMatTy, narrowVecBTy;
        if (plan.weightRoundType) {
          std::string rElem = scalarType(*plan.weightRoundType);
          narrowScoreMatTy = "!weft_kernel.value<" + rElem + ",[" +
                             std::to_string(B) + "," + std::to_string(T) +
                             "],[" + std::to_string(plan.axOwn) + "," +
                             std::to_string(plan.axTok) + "]>";
          narrowVecBTy = "!weft_kernel.value<" + rElem + ",[" +
                         std::to_string(B) + "],[" +
                         std::to_string(plan.axOwn) + "]>";
        }

        auto emitPass2 =
            [&](bool fromBuffer) -> std::pair<TaskTerm, TaskTerm> {
          if (fromBuffer && useTiledOut) {
            ArrayAttr wIterTys = b.getArrayAttr({b.getStringAttr(vecBTy)});
            Operation *p2WMain = makeOp(
                b, loc, "task_for", {lb.v, tMain.v, cT.v, zeroV.v},
                {b.getIndexType()},
                {b.getNamedAttr("iter_types", wIterTys)}, 1);
            {
              Block &fBb = p2WMain->getRegion(0).emplaceBlock();
              TaskTerm tIv{fBb.addArgument(b.getIndexType(), loc), "index"};
              TaskTerm msIter{fBb.addArgument(b.getIndexType(), loc), vecBTy};
              OpBuilder::InsertionGuard g(b);
              b.setInsertionPointToEnd(&fBb);
              TaskTerm offIdx =
                  zeroStaticLb ? tIv : bin("sub", tIv, lb, "index");
              TaskTerm off64 = castOp(offIdx, "si64");
              TaskTerm baseOff = bin("mul", off64, cB64, "si64");
              TaskTerm pOff = bin("add", tileSlotOff, baseOff, si64MatTy);
              Value ld = makeOp(
                             b, loc, "task_ptr_load",
                             {tiledScoreBuf.v, pOff.v, trueM.v, zeroM.v},
                             {b.getIndexType()},
                             {b.getNamedAttr(
                                  "ptr_type",
                                  b.getStringAttr("!weft_kernel.pointer<f32>")),
                              b.getNamedAttr("val_type",
                                             b.getStringAttr(scoreMatTy))})
                             ->getResult(0);
              TaskTerm sc{ld, scoreMatTy};
              TaskTerm diff =
                  applyPostSubScale(bin("sub", sc, peakVec, scoreMatTy),
                                    scoreMatTy);
              TaskTerm wt = emitExpWeight2D(diff, tIv, boundVec64, causalPred,
                                            lowerVec64, lowerPred);
              TaskTerm rsum = reduceOp(wt, "add", 1, vecBTy);
              TaskTerm nms = bin("add", msIter, rsum, vecBTy);
              TaskTerm wF = plan.weightRoundType
                                ? castOp(castOp(wt, narrowScoreMatTy), scoreMatTy)
                                : wt;
              makeOp(b, loc, "task_ptr_store",
                     {tiledScoreBuf.v, pOff.v, trueM.v, wF.v}, {},
                     {b.getNamedAttr(
                          "ptr_type",
                          b.getStringAttr("!weft_kernel.pointer<f32>")),
                      b.getNamedAttr("val_type", b.getStringAttr(scoreMatTy))});
              makeOp(b, loc, "task_yield", {nms.v}, {},
                     {b.getNamedAttr("val_types", wIterTys)});
            }
            TaskTerm msFinal{p2WMain->getResult(0), vecBTy};
            if (!exactTiles) {
              Operation *p2WTail = makeOp(
                  b, loc, "task_for", {tMain.v, ub.v, c1.v, msFinal.v},
                  {b.getIndexType()},
                  {b.getNamedAttr("iter_types", wIterTys)}, 1);
              {
                Block &fBb = p2WTail->getRegion(0).emplaceBlock();
                TaskTerm tIv{fBb.addArgument(b.getIndexType(), loc), "index"};
                TaskTerm msIter{fBb.addArgument(b.getIndexType(), loc), vecBTy};
                OpBuilder::InsertionGuard g(b);
                b.setInsertionPointToEnd(&fBb);
                TaskTerm offIdx =
                    zeroStaticLb ? tIv : bin("sub", tIv, lb, "index");
                TaskTerm off64 = castOp(offIdx, "si64");
                TaskTerm baseOff = bin("mul", off64, cB64, "si64");
                TaskTerm pOff1D = bin("add", qSlotOff, baseOff, si64BTy);
                Value ld =
                    makeOp(b, loc, "task_ptr_load",
                           {tiledScoreBuf.v, pOff1D.v, trueB.v, zeroV.v},
                           {b.getIndexType()},
                           {b.getNamedAttr(
                                "ptr_type",
                                b.getStringAttr("!weft_kernel.pointer<f32>")),
                            b.getNamedAttr("val_type", b.getStringAttr(vecBTy))})
                        ->getResult(0);
                TaskTerm sc1D{ld, vecBTy};
                TaskTerm diff1D =
                    applyPostSubScale(bin("sub", sc1D, peakVec, vecBTy),
                                      vecBTy);
                TaskTerm wt1D = emitExpWeight1D(
                    diff1D, tIv, boundVec64, causalPred, lowerVec64, lowerPred);
                TaskTerm nms = bin("add", msIter, wt1D, vecBTy);
                TaskTerm wF1D = plan.weightRoundType
                                    ? castOp(castOp(wt1D, narrowVecBTy), vecBTy)
                                    : wt1D;
                makeOp(b, loc, "task_ptr_store",
                       {tiledScoreBuf.v, pOff1D.v, trueB.v, wF1D.v}, {},
                       {b.getNamedAttr(
                            "ptr_type",
                            b.getStringAttr("!weft_kernel.pointer<f32>")),
                        b.getNamedAttr("val_type", b.getStringAttr(vecBTy))});
                makeOp(b, loc, "task_yield", {nms.v}, {},
                       {b.getNamedAttr("val_types", wIterTys)});
              }
              msFinal = {p2WTail->getResult(0), vecBTy};
            }

            ArrayAttr subIterTys = b.getArrayAttr({b.getStringAttr(subOutTy)});
            TaskTerm c0Idx = idx(0), cDvIdx = idx(plan.DV),
                     cSubDvIdx = idx(subDV);
            bool yReady =
                llvm::all_of(plan.yWriteOp->getOperands().drop_front(2),
                             [&](Value c) { return lanes[0].count(c); }) &&
                (!plan.yMulOp || plan.hasDirectRecip || plan.invMassZeroGuard ||
                 !plan.invCondVal || lanes[0].count(plan.invCondVal));
            bool directCommitHere = staticallyFitsWindow && yReady;
            TaskTerm invVec =
                (directCommitHere && plan.yMulOp) ? computeInvVec(msFinal)
                                                  : TaskTerm{};
            TaskTerm ySl2D;
            std::string commitSubSlTy;
            if (directCommitHere) {
              SmallVector<Value, 4> yOtherCoords;
              for (auto [pos, c] :
                   llvm::enumerate(plan.yWriteOp->getOperands().drop_front(2)))
                if (int64_t(pos) != plan.yOwnMemAx)
                  yOtherCoords.push_back(c);
              ySl2D = slice2D(plan.yMem, yOtherCoords, plan.yOwnMemAx,
                              plan.yVecMemAx);
              commitSubSlTy = ySl2D.type;
              if (auto brk = commitSubSlTy.rfind(">,[");
                  brk != std::string::npos) {
                auto cls = commitSubSlTy.find(']', brk + 2);
                commitSubSlTy.replace(brk + 2, cls - (brk + 2) + 1,
                                      "[" + std::to_string(B) + "," +
                                          std::to_string(subDV) + "]");
              }
            }
            Operation *dvFor = makeOp(
                b, loc, "task_for", {c0Idx.v, cDvIdx.v, cSubDvIdx.v}, {},
                {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
            {
              Block &dvBb = dvFor->getRegion(0).emplaceBlock();
              TaskTerm dv0Idx{dvBb.addArgument(b.getIndexType(), loc), "index"};
              OpBuilder::InsertionGuard dvg(b);
              b.setInsertionPointToEnd(&dvBb);
              Operation *p2SubMain = makeOp(
                  b, loc, "task_for", {lb.v, tMain.v, cT.v, zeroSubO.v},
                  {b.getIndexType()},
                  {b.getNamedAttr("iter_types", subIterTys)}, 1);
              {
                Block &fBb = p2SubMain->getRegion(0).emplaceBlock();
                TaskTerm tIv{fBb.addArgument(b.getIndexType(), loc), "index"};
                TaskTerm subAcc{fBb.addArgument(b.getIndexType(), loc),
                                subOutTy};
                OpBuilder::InsertionGuard g(b);
                b.setInsertionPointToEnd(&fBb);
                TaskTerm offIdx =
                    zeroStaticLb ? tIv : bin("sub", tIv, lb, "index");
                TaskTerm off64 = castOp(offIdx, "si64");
                TaskTerm baseOff = bin("mul", off64, cB64, "si64");
                TaskTerm wOff = bin("add", tileSlotOff, baseOff, si64MatTy);
                Value wLd =
                    makeOp(b, loc, "task_ptr_load",
                           {tiledScoreBuf.v, wOff.v, trueM.v, zeroM.v},
                           {b.getIndexType()},
                           {b.getNamedAttr(
                                "ptr_type",
                                b.getStringAttr("!weft_kernel.pointer<f32>")),
                            b.getNamedAttr("val_type",
                                           b.getStringAttr(scoreMatTy))})
                        ->getResult(0);
                TaskTerm wFull{wLd, scoreMatTy};
                TaskTerm vRawSub = subview2D(vSl2D, tIv.v, dv0Idx.v, T, subDV,
                                             true, vSubRawMatTy);
                TaskTerm vForC = (nativeV || vElem == "f32")
                                     ? vRawSub
                                     : castOp(vRawSub, vSubF32MatTy);
                TaskTerm dSub =
                    outerContractOp(wFull, vForC, plan.axTok, subOutTy);
                TaskTerm nSub = bin("add", subAcc, dSub, subOutTy);
                makeOp(b, loc, "task_yield", {nSub.v}, {},
                       {b.getNamedAttr("val_types", subIterTys)});
              }
              TaskTerm subRes{p2SubMain->getResult(0), subOutTy};
              if (!exactTiles) {
                Operation *p2SubTail = makeOp(
                    b, loc, "task_for", {tMain.v, ub.v, c1.v, subRes.v},
                    {b.getIndexType()},
                    {b.getNamedAttr("iter_types", subIterTys)}, 1);
                {
                  Block &fBb = p2SubTail->getRegion(0).emplaceBlock();
                  TaskTerm tIv{fBb.addArgument(b.getIndexType(), loc), "index"};
                  TaskTerm subAcc{fBb.addArgument(b.getIndexType(), loc),
                                  subOutTy};
                  OpBuilder::InsertionGuard g(b);
                  b.setInsertionPointToEnd(&fBb);
                  TaskTerm offIdx =
                      zeroStaticLb ? tIv : bin("sub", tIv, lb, "index");
                  TaskTerm off64 = castOp(offIdx, "si64");
                  TaskTerm baseOff = bin("mul", off64, cB64, "si64");
                  TaskTerm pOff1D = bin("add", qSlotOff, baseOff, si64BTy);
                  Value wLd =
                      makeOp(b, loc, "task_ptr_load",
                             {tiledScoreBuf.v, pOff1D.v, trueB.v, zeroV.v},
                             {b.getIndexType()},
                             {b.getNamedAttr(
                                  "ptr_type",
                                  b.getStringAttr("!weft_kernel.pointer<f32>")),
                              b.getNamedAttr("val_type",
                                             b.getStringAttr(vecBTy))})
                          ->getResult(0);
                  TaskTerm wF1D{wLd, vecBTy};
                  // 1D slice at token tIv, then subview [subDV] at dv0Idx
                  std::string vSl1DTy =
                      "!weft_kernel.slice<!weft_kernel.encoding<\"" +
                      carrierType(
                          cast<MemRefType>(plan.vMem.getType()).getElementType()) +
                      "\",\"dense\",\"dense." +
                      carrierType(
                          cast<MemRefType>(plan.vMem.getType()).getElementType()) +
                      "\",[]>,[" + std::to_string(plan.DV) + "],[" +
                      std::to_string(plan.axDV) + "]>";
                  SmallVector<Value, 6> slOps{lanes[0].at(plan.vMem).v};
                  SmallVector<Attribute, 6> sels;
                  for (auto [idxC, cVal] : llvm::enumerate(plan.vCoords)) {
                    slOps.push_back(int64_t(idxC) == plan.vTokCoordPos
                                        ? tIv.v
                                        : lanes[0].at(cVal).v);
                    sels.push_back(b.getStringAttr("index"));
                  }
                  sels.insert(sels.begin() + plan.vVecMemAx,
                              b.getStringAttr("all"));
                  Value vSl1D =
                      makeOp(b, loc, "task_slice", slOps, {b.getIndexType()},
                             {b.getNamedAttr(
                                  "view_type",
                                  b.getStringAttr(lanes[0].at(plan.vMem).type)),
                              b.getNamedAttr("selectors", b.getArrayAttr(sels)),
                              b.getNamedAttr("slice_type",
                                             b.getStringAttr(vSl1DTy)),
                              b.getNamedAttr("val_type",
                                             b.getStringAttr(vSl1DTy)),
                              b.getNamedAttr("admit", b.getBoolAttr(false))})
                          ->getResult(0);
                  Value vRawSub1D =
                      makeOp(b, loc, "task_subview", {vSl1D, dv0Idx.v},
                             {b.getIndexType()},
                             {b.getNamedAttr("static_extent",
                                             b.getI64IntegerAttr(subDV)),
                              b.getNamedAttr("slice_type",
                                             b.getStringAttr(vSl1DTy)),
                              b.getNamedAttr("val_type",
                                             b.getStringAttr(vSubRaw1DTy)),
                              b.getNamedAttr("admit", b.getBoolAttr(true))})
                          ->getResult(0);
                  TaskTerm vFSub1D =
                      (vElem == "f32")
                          ? TaskTerm{vRawSub1D, vSubRaw1DTy}
                          : castOp({vRawSub1D, vSubRaw1DTy}, vSubF321DTy);
                  TaskTerm dSub = bin("mul", wF1D, vFSub1D, subOutTy);
                  TaskTerm nSub = bin("add", subAcc, dSub, subOutTy);
                  makeOp(b, loc, "task_yield", {nSub.v}, {},
                         {b.getNamedAttr("val_types", subIterTys)});
                }
                subRes = {p2SubTail->getResult(0), subOutTy};
              }
              if (directCommitHere) {
                TaskTerm scaledSub =
                    plan.yMulOp ? bin("mul", subRes, invVec, subOutTy) : subRes;
                TaskTerm finalSub = (yElem == "f32")
                                        ? scaledSub
                                        : castOp(scaledSub, ySubMatTy);
                TaskTerm ySubTile = subview2D(ySl2D, lanes[0].at(innerArg).v,
                                              dv0Idx.v, B, subDV, false,
                                              commitSubSlTy);
                makeOp(b, loc, "task_commit", {finalSub.v, ySubTile.v}, {},
                       {b.getNamedAttr("val_type",
                                       b.getStringAttr(finalSub.type)),
                        b.getNamedAttr("slice_type",
                                       b.getStringAttr(commitSubSlTy))});
              } else {
                TaskTerm storeOff = bin("add", subOutSlotOff,
                                        castOp(dv0Idx, "si64"), subSi64OutTy);
                makeOp(b, loc, "task_ptr_store",
                       {tiledOutBuf.v, storeOff.v, trueSubO.v, subRes.v}, {},
                       {b.getNamedAttr(
                            "ptr_type",
                            b.getStringAttr("!weft_kernel.pointer<f32>")),
                        b.getNamedAttr("val_type", b.getStringAttr(subOutTy))});
              }
              makeOp(b, loc, "task_yield", {}, {},
                     {b.getNamedAttr("val_types", b.getArrayAttr({}))});
            }
            if (directCommitHere)
              directSubCommitted = true;
            else
              outInTiledBuf = true;
            return {msFinal, TaskTerm{}};
          }

          if (!fromBuffer && useTiledOut) {
            TaskTerm kSl2D = slice2D(plan.kMem, kOtherCoords, plan.kTokMemAx,
                                     plan.kVecMemAx);
            TaskTerm c0Idx = idx(0), cDvIdx = idx(plan.DV),
                     cSubDvIdx = idx(subDV);
            Operation *zeroDvFor = makeOp(
                b, loc, "task_for", {c0Idx.v, cDvIdx.v, cSubDvIdx.v}, {},
                {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
            {
              Block &zBb = zeroDvFor->getRegion(0).emplaceBlock();
              TaskTerm dv0Idx{zBb.addArgument(b.getIndexType(), loc), "index"};
              OpBuilder::InsertionGuard zg(b);
              b.setInsertionPointToEnd(&zBb);
              TaskTerm storeOff = bin("add", subOutSlotOff,
                                      castOp(dv0Idx, "si64"), subSi64OutTy);
              makeOp(b, loc, "task_ptr_store",
                     {tiledOutBuf.v, storeOff.v, trueSubO.v, zeroSubO.v}, {},
                     {b.getNamedAttr(
                          "ptr_type",
                          b.getStringAttr("!weft_kernel.pointer<f32>")),
                      b.getNamedAttr("val_type", b.getStringAttr(subOutTy))});
              makeOp(b, loc, "task_yield", {}, {},
                     {b.getNamedAttr("val_types", b.getArrayAttr({}))});
            }
            ArrayAttr msIterTys = b.getArrayAttr({b.getStringAttr(vecBTy)});
            Operation *p2Main = makeOp(
                b, loc, "task_for", {lb.v, tMain.v, cT.v, zeroV.v},
                {b.getIndexType()},
                {b.getNamedAttr("iter_types", msIterTys)}, 1);
            {
              Block &fBb = p2Main->getRegion(0).emplaceBlock();
              TaskTerm tIv{fBb.addArgument(b.getIndexType(), loc), "index"};
              TaskTerm msIter{fBb.addArgument(b.getIndexType(), loc), vecBTy};
              OpBuilder::InsertionGuard g(b);
              b.setInsertionPointToEnd(&fBb);
              TaskTerm kRaw =
                  subview2D(kSl2D, tIv.v, c0.v, T, plan.D, true, kRawMatTy);
              TaskTerm kForC =
                  (nativeQK || kElem == "f32") ? kRaw : castOp(kRaw, kF32MatTy);
              TaskTerm sc = scoreProduct(qForContract, kForC);
              sc = applyScoreAffine2D(sc, tIv);
              TaskTerm diff =
                  applyPostSubScale(bin("sub", sc, peakVec, scoreMatTy),
                                    scoreMatTy);
              TaskTerm wt = emitExpWeight2D(diff, tIv, boundVec64, causalPred,
                                            lowerVec64, lowerPred);
              TaskTerm rsum = reduceOp(wt, "add", 1, vecBTy);
              TaskTerm nms = bin("add", msIter, rsum, vecBTy);
              bool passNarrowW =
                  !isRvv && plan.weightRoundType &&
                  (plan.weightRoundType->isBF16() ||
                   plan.weightRoundType->isF16());
              TaskTerm wForPV =
                  passNarrowW
                      ? castOp(wt, narrowScoreMatTy)
                      : (plan.weightRoundType
                             ? castOp(castOp(wt, narrowScoreMatTy), scoreMatTy)
                             : wt);
              Operation *dvFor = makeOp(
                  b, loc, "task_for", {c0Idx.v, cDvIdx.v, cSubDvIdx.v}, {},
                  {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
              {
                Block &dvBb = dvFor->getRegion(0).emplaceBlock();
                TaskTerm dv0Idx{dvBb.addArgument(b.getIndexType(), loc),
                                "index"};
                OpBuilder::InsertionGuard dvg(b);
                b.setInsertionPointToEnd(&dvBb);
                TaskTerm slotOff = bin("add", subOutSlotOff,
                                       castOp(dv0Idx, "si64"), subSi64OutTy);
                Value accLd =
                    makeOp(b, loc, "task_ptr_load",
                           {tiledOutBuf.v, slotOff.v, trueSubO.v, zeroSubO.v},
                           {b.getIndexType()},
                           {b.getNamedAttr(
                                "ptr_type",
                                b.getStringAttr("!weft_kernel.pointer<f32>")),
                            b.getNamedAttr("val_type",
                                           b.getStringAttr(subOutTy))})
                        ->getResult(0);
                TaskTerm vRawSub = subview2D(vSl2D, tIv.v, dv0Idx.v, T, subDV,
                                             true, vSubRawMatTy);
                TaskTerm vForC = (nativeV || vElem == "f32")
                                     ? vRawSub
                                     : castOp(vRawSub, vSubF32MatTy);
                TaskTerm dSub =
                    outerContractOp(wForPV, vForC, plan.axTok, subOutTy,
                                    plan.valueEngine);
                TaskTerm nSub = bin("add", {accLd, subOutTy}, dSub, subOutTy);
                makeOp(b, loc, "task_ptr_store",
                       {tiledOutBuf.v, slotOff.v, trueSubO.v, nSub.v}, {},
                       {b.getNamedAttr(
                            "ptr_type",
                            b.getStringAttr("!weft_kernel.pointer<f32>")),
                        b.getNamedAttr("val_type", b.getStringAttr(subOutTy))});
                makeOp(b, loc, "task_yield", {}, {},
                       {b.getNamedAttr("val_types", b.getArrayAttr({}))});
              }
              makeOp(b, loc, "task_yield", {nms.v}, {},
                     {b.getNamedAttr("val_types", msIterTys)});
            }
            TaskTerm msFinal{p2Main->getResult(0), vecBTy};
            if (!exactTiles) {
              TaskTerm hasTail =
                  cmp("lt", castOp(tMain, "si64"), castOp(ub, "si64"), "i1");
              Operation *tailIf =
                  makeOp(b, loc, "task_if", {hasTail.v}, {b.getIndexType()},
                         {b.getNamedAttr("res_types", msIterTys)}, 2);
              {
                Block &tIfBb = tailIf->getRegion(0).emplaceBlock();
                OpBuilder::InsertionGuard ig(b);
                b.setInsertionPointToEnd(&tIfBb);
                TaskTerm qTailF32 = (qElem == "f32")
                                        ? qRawSaved
                                        : castOp(qRawSaved, qF32MatTy);
                Operation *p2Tail = makeOp(
                    b, loc, "task_for", {tMain.v, ub.v, c1.v, msFinal.v},
                    {b.getIndexType()},
                    {b.getNamedAttr("iter_types", msIterTys)}, 1);
                {
                  Block &fBb = p2Tail->getRegion(0).emplaceBlock();
                  TaskTerm tIv{fBb.addArgument(b.getIndexType(), loc), "index"};
                  TaskTerm msIter{fBb.addArgument(b.getIndexType(), loc), vecBTy};
                  OpBuilder::InsertionGuard g(b);
                  b.setInsertionPointToEnd(&fBb);
                  TaskTerm kRaw1D =
                      slice1DAtTok(plan.kMem, plan.kCoords, plan.kTokCoordPos,
                                   tIv.v, plan.kVecMemAx, kRaw1DTy);
                  TaskTerm kF1D =
                      (kElem == "f32") ? kRaw1D : castOp(kRaw1D, kF321DTy);
                  TaskTerm prod = bin("mul", qTailF32, kF1D, qF32MatTy);
                  TaskTerm sc1D =
                      applyScoreAffine1D(reduceOp(prod, "add", 1, vecBTy), tIv);
                  TaskTerm diff1D =
                      applyPostSubScale(bin("sub", sc1D, peakVec, vecBTy),
                                        vecBTy);
                  TaskTerm wt1D = emitExpWeight1D(
                      diff1D, tIv, boundVec64, causalPred, lowerVec64,
                      lowerPred);
                  TaskTerm nms = bin("add", msIter, wt1D, vecBTy);
                  TaskTerm wF1D = plan.weightRoundType
                                      ? castOp(castOp(wt1D, narrowVecBTy), vecBTy)
                                      : wt1D;
                  std::string vSl1DTy =
                      "!weft_kernel.slice<!weft_kernel.encoding<\"" +
                      carrierType(
                          cast<MemRefType>(plan.vMem.getType()).getElementType()) +
                      "\",\"dense\",\"dense." +
                      carrierType(
                          cast<MemRefType>(plan.vMem.getType()).getElementType()) +
                      "\",[]>,[" + std::to_string(plan.DV) + "],[" +
                      std::to_string(plan.axDV) + "]>";
                  SmallVector<Value, 6> slOps{lanes[0].at(plan.vMem).v};
                  SmallVector<Attribute, 6> sels;
                  for (auto [idxC, cVal] : llvm::enumerate(plan.vCoords)) {
                    slOps.push_back(int64_t(idxC) == plan.vTokCoordPos
                                        ? tIv.v
                                        : lanes[0].at(cVal).v);
                    sels.push_back(b.getStringAttr("index"));
                  }
                  sels.insert(sels.begin() + plan.vVecMemAx,
                              b.getStringAttr("all"));
                  Value vSl1D =
                      makeOp(b, loc, "task_slice", slOps, {b.getIndexType()},
                             {b.getNamedAttr(
                                  "view_type",
                                  b.getStringAttr(lanes[0].at(plan.vMem).type)),
                              b.getNamedAttr("selectors", b.getArrayAttr(sels)),
                              b.getNamedAttr("slice_type",
                                             b.getStringAttr(vSl1DTy)),
                              b.getNamedAttr("val_type",
                                             b.getStringAttr(vSl1DTy)),
                              b.getNamedAttr("admit", b.getBoolAttr(false))})
                          ->getResult(0);
                  Operation *dvFor = makeOp(
                      b, loc, "task_for", {c0Idx.v, cDvIdx.v, cSubDvIdx.v}, {},
                      {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
                  {
                    Block &dvBb = dvFor->getRegion(0).emplaceBlock();
                    TaskTerm dv0Idx{dvBb.addArgument(b.getIndexType(), loc),
                                    "index"};
                    OpBuilder::InsertionGuard dvg(b);
                    b.setInsertionPointToEnd(&dvBb);
                    TaskTerm slotOff = bin("add", subOutSlotOff,
                                           castOp(dv0Idx, "si64"), subSi64OutTy);
                    Value accLd =
                        makeOp(b, loc, "task_ptr_load",
                               {tiledOutBuf.v, slotOff.v, trueSubO.v, zeroSubO.v},
                               {b.getIndexType()},
                               {b.getNamedAttr(
                                    "ptr_type",
                                    b.getStringAttr("!weft_kernel.pointer<f32>")),
                                b.getNamedAttr("val_type",
                                               b.getStringAttr(subOutTy))})
                            ->getResult(0);
                    Value vRawSub1D =
                        makeOp(b, loc, "task_subview", {vSl1D, dv0Idx.v},
                               {b.getIndexType()},
                               {b.getNamedAttr("static_extent",
                                               b.getI64IntegerAttr(subDV)),
                                b.getNamedAttr("slice_type",
                                               b.getStringAttr(vSl1DTy)),
                                b.getNamedAttr("val_type",
                                               b.getStringAttr(vSubRaw1DTy)),
                                b.getNamedAttr("admit", b.getBoolAttr(true))})
                            ->getResult(0);
                    TaskTerm vFSub1D =
                        (vElem == "f32")
                            ? TaskTerm{vRawSub1D, vSubRaw1DTy}
                            : castOp({vRawSub1D, vSubRaw1DTy}, vSubF321DTy);
                    TaskTerm dSub = bin("mul", wF1D, vFSub1D, subOutTy);
                    TaskTerm nSub =
                        bin("add", {accLd, subOutTy}, dSub, subOutTy);
                    makeOp(b, loc, "task_ptr_store",
                           {tiledOutBuf.v, slotOff.v, trueSubO.v, nSub.v}, {},
                           {b.getNamedAttr(
                                "ptr_type",
                                b.getStringAttr("!weft_kernel.pointer<f32>")),
                            b.getNamedAttr("val_type",
                                           b.getStringAttr(subOutTy))});
                    makeOp(b, loc, "task_yield", {}, {},
                           {b.getNamedAttr("val_types", b.getArrayAttr({}))});
                  }
                  makeOp(b, loc, "task_yield", {nms.v}, {},
                         {b.getNamedAttr("val_types", msIterTys)});
                }
                makeOp(b, loc, "task_yield", {p2Tail->getResult(0)}, {},
                       {b.getNamedAttr("val_types", msIterTys)});
              }
              {
                Block &eIfBb = tailIf->getRegion(1).emplaceBlock();
                OpBuilder::InsertionGuard eg(b);
                b.setInsertionPointToEnd(&eIfBb);
                makeOp(b, loc, "task_yield", {msFinal.v}, {},
                       {b.getNamedAttr("val_types", msIterTys)});
              }
              msFinal = {tailIf->getResult(0), vecBTy};
            }
            outInTiledBuf = true;
            return {msFinal, TaskTerm{}};
          }

          TaskTerm kSl2D =
              fromBuffer ? TaskTerm{}
                         : slice2D(plan.kMem, kOtherCoords, plan.kTokMemAx,
                                   plan.kVecMemAx);
          ArrayAttr p2IterTys = b.getArrayAttr(
              {b.getStringAttr(vecBTy), b.getStringAttr(outMatTy)});
          Operation *p2Main = makeOp(
              b, loc, "task_for",
              {lb.v, tMain.v, cT.v, zeroV.v, zeroO.v},
              {b.getIndexType(), b.getIndexType()},
              {b.getNamedAttr("iter_types", p2IterTys)}, 1);
          {
            Block &fBb = p2Main->getRegion(0).emplaceBlock();
            TaskTerm tIv{fBb.addArgument(b.getIndexType(), loc), "index"};
            TaskTerm msIter{fBb.addArgument(b.getIndexType(), loc), vecBTy};
            TaskTerm accIter{fBb.addArgument(b.getIndexType(), loc), outMatTy};
            OpBuilder::InsertionGuard g(b);
            b.setInsertionPointToEnd(&fBb);
            TaskTerm sc;
            if (fromBuffer) {
              TaskTerm offIdx =
                  zeroStaticLb ? tIv : bin("sub", tIv, lb, "index");
              TaskTerm off64 = castOp(offIdx, "si64");
              TaskTerm baseOff = bin("mul", off64, cB64, "si64");
              TaskTerm pOff = bin("add", tileSlotOff, baseOff, si64MatTy);
              Value ld = makeOp(
                             b, loc, "task_ptr_load",
                             {tiledScoreBuf.v, pOff.v, trueM.v, zeroM.v},
                             {b.getIndexType()},
                             {b.getNamedAttr(
                                  "ptr_type",
                                  b.getStringAttr("!weft_kernel.pointer<f32>")),
                              b.getNamedAttr("val_type",
                                             b.getStringAttr(scoreMatTy))})
                             ->getResult(0);
              sc = {ld, scoreMatTy};
            } else {
              TaskTerm kRaw =
                  subview2D(kSl2D, tIv.v, c0.v, T, plan.D, true, kRawMatTy);
              TaskTerm kForC =
                  (nativeQK || kElem == "f32") ? kRaw : castOp(kRaw, kF32MatTy);
              sc = scoreProduct(qForContract, kForC);
              sc = applyScoreAffine2D(sc, tIv);
            }
            TaskTerm diff =
                applyPostSubScale(bin("sub", sc, peakVec, scoreMatTy),
                                  scoreMatTy);
            TaskTerm wt = emitExpWeight2D(diff, tIv, boundVec64, causalPred,
                                          lowerVec64, lowerPred);
            TaskTerm rsum = reduceOp(wt, "add", 1, vecBTy);
            TaskTerm nms = bin("add", msIter, rsum, vecBTy);
            bool passNarrowW =
                !isRvv && plan.weightRoundType &&
                (plan.weightRoundType->isBF16() ||
                 plan.weightRoundType->isF16());
            TaskTerm wForPV =
                passNarrowW
                    ? castOp(wt, narrowScoreMatTy)
                    : (plan.weightRoundType
                           ? castOp(castOp(wt, narrowScoreMatTy), scoreMatTy)
                           : wt);
            TaskTerm vRaw =
                subview2D(vSl2D, tIv.v, c0.v, T, plan.DV, true, vRawMatTy);
            TaskTerm vForC = (nativeV || vElem == "f32")
                                 ? vRaw
                                 : castOp(vRaw, vF32MatTy);
            TaskTerm dO = outerContractOp(wForPV, vForC, plan.axTok, outMatTy,
                                          plan.valueEngine);
            TaskTerm nacc = bin("add", accIter, dO, outMatTy);
            nacc.v.getDefiningOp()->setAttr("fastmath", plan.accumulatorFlags);
            makeOp(b, loc, "task_yield", {nms.v, nacc.v}, {},
                   {b.getNamedAttr("val_types", p2IterTys)});
          }
          TaskTerm msMain{p2Main->getResult(0), vecBTy};
          TaskTerm accMain{p2Main->getResult(1), outMatTy};
          if (exactTiles)
            return {msMain, accMain};

          TaskTerm qTailF32 =
              fromBuffer ? TaskTerm{}
                         : ((qElem == "f32") ? qRawSaved
                                             : castOp(qRawSaved, qF32MatTy));
          Operation *p2Tail = makeOp(
              b, loc, "task_for",
              {tMain.v, ub.v, c1.v, msMain.v, accMain.v},
              {b.getIndexType(), b.getIndexType()},
              {b.getNamedAttr("iter_types", p2IterTys)}, 1);
          {
            Block &fBb = p2Tail->getRegion(0).emplaceBlock();
            TaskTerm tIv{fBb.addArgument(b.getIndexType(), loc), "index"};
            TaskTerm msIter{fBb.addArgument(b.getIndexType(), loc), vecBTy};
            TaskTerm accIter{fBb.addArgument(b.getIndexType(), loc), outMatTy};
            OpBuilder::InsertionGuard g(b);
            b.setInsertionPointToEnd(&fBb);
            TaskTerm sc1D;
            if (fromBuffer) {
              TaskTerm offIdx =
                  zeroStaticLb ? tIv : bin("sub", tIv, lb, "index");
              TaskTerm off64 = castOp(offIdx, "si64");
              TaskTerm baseOff = bin("mul", off64, cB64, "si64");
              TaskTerm pOff1D = bin("add", qSlotOff, baseOff, si64BTy);
              Value ld = makeOp(
                             b, loc, "task_ptr_load",
                             {tiledScoreBuf.v, pOff1D.v, trueB.v, zeroV.v},
                             {b.getIndexType()},
                             {b.getNamedAttr(
                                  "ptr_type",
                                  b.getStringAttr("!weft_kernel.pointer<f32>")),
                              b.getNamedAttr("val_type",
                                             b.getStringAttr(vecBTy))})
                             ->getResult(0);
              sc1D = {ld, vecBTy};
            } else {
              TaskTerm kRaw1D =
                  slice1DAtTok(plan.kMem, plan.kCoords, plan.kTokCoordPos,
                               tIv.v, plan.kVecMemAx, kRaw1DTy);
              TaskTerm kF1D =
                  (kElem == "f32") ? kRaw1D : castOp(kRaw1D, kF321DTy);
              TaskTerm prod = bin("mul", qTailF32, kF1D, qF32MatTy);
              sc1D =
                  applyScoreAffine1D(reduceOp(prod, "add", 1, vecBTy), tIv);
            }
            TaskTerm diff1D =
                applyPostSubScale(bin("sub", sc1D, peakVec, vecBTy), vecBTy);
            TaskTerm wt1D = emitExpWeight1D(
                diff1D, tIv, boundVec64, causalPred, lowerVec64, lowerPred);
            TaskTerm nms = bin("add", msIter, wt1D, vecBTy);
            TaskTerm wF1D = plan.weightRoundType
                                ? castOp(castOp(wt1D, narrowVecBTy), vecBTy)
                                : wt1D;
            TaskTerm vRaw1D =
                slice1DAtTok(plan.vMem, plan.vCoords, plan.vTokCoordPos, tIv.v,
                             plan.vVecMemAx, vRaw1DTy);
            TaskTerm vF1D =
                (vElem == "f32") ? vRaw1D : castOp(vRaw1D, vF321DTy);
            TaskTerm dO1D = bin("mul", wF1D, vF1D, outMatTy);
            TaskTerm nacc = bin("add", accIter, dO1D, outMatTy);
            makeOp(b, loc, "task_yield", {nms.v, nacc.v}, {},
                   {b.getNamedAttr("val_types", p2IterTys)});
          }
          return {{p2Tail->getResult(0), vecBTy},
                  {p2Tail->getResult(1), outMatTy}};
        };

        if (plan.hasScoreBuffer && staticallyFitsWindow) {
          std::tie(massVec, outMat) = emitPass2(true);
        } else if (!plan.hasScoreBuffer) {
          std::tie(massVec, outMat) = emitPass2(false);
        } else if (useTiledOut) {
          TaskTerm fits =
              cmp("le", castOp(span, "si64"),
                  lit(std::to_string(plan.scoreSlots), "si64"), "i1");
          ArrayAttr resTys = b.getArrayAttr({b.getStringAttr(vecBTy)});
          Operation *wIf =
              makeOp(b, loc, "task_if", {fits.v}, {b.getIndexType()},
                     {b.getNamedAttr("res_types", resTys)}, 2);
          {
            Block &tBb = wIf->getRegion(0).emplaceBlock();
            OpBuilder::InsertionGuard tg(b);
            b.setInsertionPointToEnd(&tBb);
            auto [mT, _oT] = emitPass2(true);
            (void)_oT;
            makeOp(b, loc, "task_yield", {mT.v}, {},
                   {b.getNamedAttr("val_types", resTys)});
          }
          {
            Block &eBb = wIf->getRegion(1).emplaceBlock();
            OpBuilder::InsertionGuard eg(b);
            b.setInsertionPointToEnd(&eBb);
            auto [mE, _oE] = emitPass2(false);
            (void)_oE;
            makeOp(b, loc, "task_yield", {mE.v}, {},
                   {b.getNamedAttr("val_types", resTys)});
          }
          massVec = {wIf->getResult(0), vecBTy};
          outInTiledBuf = true;
        } else {
          TaskTerm fits =
              cmp("le", castOp(span, "si64"),
                  lit(std::to_string(plan.scoreSlots), "si64"), "i1");
          ArrayAttr resTys = b.getArrayAttr(
              {b.getStringAttr(vecBTy), b.getStringAttr(outMatTy)});
          Operation *wIf =
              makeOp(b, loc, "task_if", {fits.v},
                     {b.getIndexType(), b.getIndexType()},
                     {b.getNamedAttr("res_types", resTys)}, 2);
          {
            Block &tBb = wIf->getRegion(0).emplaceBlock();
            OpBuilder::InsertionGuard tg(b);
            b.setInsertionPointToEnd(&tBb);
            auto [mT, oT] = emitPass2(true);
            makeOp(b, loc, "task_yield", {mT.v, oT.v}, {},
                   {b.getNamedAttr("val_types", resTys)});
          }
          {
            Block &eBb = wIf->getRegion(1).emplaceBlock();
            OpBuilder::InsertionGuard eg(b);
            b.setInsertionPointToEnd(&eBb);
            auto [mE, oE] = emitPass2(false);
            makeOp(b, loc, "task_yield", {mE.v, oE.v}, {},
                   {b.getNamedAttr("val_types", resTys)});
          }
          massVec = {wIf->getResult(0), vecBTy};
          outMat = {wIf->getResult(1), outMatTy};
        }

        if (llvm::any_of(plan.stage2MassRes.getUsers(), [&](Operation *u) {
              return !skipOps.contains(u) &&
                     (!plan.invIfOrSelOp || !plan.invIfOrSelOp->isAncestor(u));
            }))
          extractScalarLanes(massVec, plan.stage2MassRes);
        continue;
      }

      if (&op == plan.yWriteOp) {
        if (directSubCommitted)
          continue;
        if (outInTiledBuf) {
          TaskTerm invVec = plan.yMulOp ? computeInvVec(massVec) : TaskTerm{};
          SmallVector<Value, 4> yOtherCoords;
          for (auto [pos, c] :
               llvm::enumerate(plan.yWriteOp->getOperands().drop_front(2)))
            if (int64_t(pos) != plan.yOwnMemAx)
              yOtherCoords.push_back(c);
          TaskTerm ySl2D =
              slice2D(plan.yMem, yOtherCoords, plan.yOwnMemAx, plan.yVecMemAx);
          std::string commitSubSlTy = ySl2D.type;
          if (auto brk = commitSubSlTy.rfind(">,[");
              brk != std::string::npos) {
            auto cls = commitSubSlTy.find(']', brk + 2);
            commitSubSlTy.replace(brk + 2, cls - (brk + 2) + 1,
                                  "[" + std::to_string(B) + "," +
                                      std::to_string(subDV) + "]");
          }
          TaskTerm c0Idx = idx(0), cDvIdx = idx(plan.DV),
                   cSubDvIdx = idx(subDV);
          Operation *dvFor = makeOp(
              b, loc, "task_for", {c0Idx.v, cDvIdx.v, cSubDvIdx.v}, {},
              {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
          {
            Block &dvBb = dvFor->getRegion(0).emplaceBlock();
            TaskTerm dv0Idx{dvBb.addArgument(b.getIndexType(), loc), "index"};
            OpBuilder::InsertionGuard dvg(b);
            b.setInsertionPointToEnd(&dvBb);
            TaskTerm slotOff = bin("add", subOutSlotOff,
                                   castOp(dv0Idx, "si64"), subSi64OutTy);
            Value accLd =
                makeOp(b, loc, "task_ptr_load",
                       {tiledOutBuf.v, slotOff.v, trueSubO.v, zeroSubO.v},
                       {b.getIndexType()},
                       {b.getNamedAttr(
                            "ptr_type",
                            b.getStringAttr("!weft_kernel.pointer<f32>")),
                        b.getNamedAttr("val_type", b.getStringAttr(subOutTy))})
                    ->getResult(0);
            TaskTerm scaledSub =
                plan.yMulOp ? bin("mul", {accLd, subOutTy}, invVec, subOutTy)
                            : TaskTerm{accLd, subOutTy};
            TaskTerm finalSub = (yElem == "f32")
                                    ? scaledSub
                                    : castOp(scaledSub, ySubMatTy);
            TaskTerm ySubTile = subview2D(ySl2D, lanes[0].at(innerArg).v,
                                          dv0Idx.v, B, subDV, false,
                                          commitSubSlTy);
            makeOp(b, loc, "task_commit", {finalSub.v, ySubTile.v}, {},
                   {b.getNamedAttr("val_type", b.getStringAttr(finalSub.type)),
                    b.getNamedAttr("slice_type",
                                   b.getStringAttr(commitSubSlTy))});
            makeOp(b, loc, "task_yield", {}, {},
                   {b.getNamedAttr("val_types", b.getArrayAttr({}))});
          }
          continue;
        }
        TaskTerm scaledOut =
            plan.yMulOp ? bin("mul", outMat, computeInvVec(massVec), outMatTy)
                        : outMat;
        TaskTerm finalOut =
            (yElem == "f32") ? scaledOut : castOp(scaledOut, yMatTy);
        SmallVector<Value, 4> yOtherCoords;
        for (auto [pos, c] :
             llvm::enumerate(plan.yWriteOp->getOperands().drop_front(2)))
          if (int64_t(pos) != plan.yOwnMemAx)
            yOtherCoords.push_back(c);
        TaskTerm ySl2D =
            slice2D(plan.yMem, yOtherCoords, plan.yOwnMemAx, plan.yVecMemAx);
        TaskTerm c0 = idx(0);
        std::string commitSlTy = ySl2D.type;
        auto brk = commitSlTy.rfind(">,[");
        if (brk != std::string::npos) {
          auto cls = commitSlTy.find(']', brk + 2);
          commitSlTy.replace(brk + 2, cls - (brk + 2) + 1,
                             "[" + std::to_string(B) + "," +
                                 std::to_string(plan.DV) + "]");
        }
        TaskTerm ySub = subview2D(ySl2D, lanes[0].at(innerArg).v, c0.v, B,
                                  plan.DV, false, commitSlTy);
        makeOp(b, loc, "task_commit", {finalOut.v, ySub.v}, {},
               {b.getNamedAttr("val_type", b.getStringAttr(finalOut.type)),
                b.getNamedAttr("slice_type", b.getStringAttr(commitSlTy))});
        continue;
      }

      if (failed(lowerSingleOpInBlock(op, B, 0)))
        return failure();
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

    const bool inPlanGBb = (inOwnerInvPrecompute || useOwnerInvCache) &&
                           ownerInvPlan.gLoop &&
                           &body == ownerInvPlan.gLoop.getBody();
    for (Operation &op : body) {
      if (narrowed(&op) || multiplied(&op))
        continue;
      if (inPlanGBb) {
        if (inOwnerInvPrecompute) {
          if (isa<scf::YieldOp>(op))
            continue;
          if (!ownerInvPlan.gInvOps.contains(&op) &&
              !ownerInvPlan.jPlans.count(&op))
            continue;
        } else if (useOwnerInvCache && ownerInvPlan.gInvOps.contains(&op) &&
                   !isa<arith::ConstantOp, arith::ConstantIndexOp>(op)) {
          continue;
        }
      }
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

  bool regionIsLaneUniform(Operation &root, int64_t laneStart,
                           int64_t activeLanes) {
    if (activeLanes <= 1 || root.hasAttr("cpu.window_guard") ||
        root.hasAttr("cpu.window_branch"))
      return false;
    if (auto lp = dyn_cast<scf::ForOp>(root))
      if (analyzeCausalLoop(fn, lp))
        return false;
    llvm::DenseSet<Value> localDefs;
    root.walk([&](Operation *inner) {
      for (Region &reg : inner->getRegions())
        for (Block &blk : reg)
          for (Value ba : blk.getArguments())
            localDefs.insert(ba);
      if (inner != &root)
        for (Value r : inner->getResults())
          localDefs.insert(r);
    });
    bool uniform = true;
    root.walk([&](Operation *inner) {
      StringRef inName = inner->getName().getStringRef();
      StringRef inKind = inner->getName().stripDialect();
      if (isa<memref::StoreOp, scf::WhileOp>(inner) ||
          inKind == "slice_write" || inKind == "owner_atomic" ||
          inName == "cpu.buffer_store" || inName == "cpu.buffer_load" ||
          inName == "cpu.all_finite") {
        uniform = false;
        return WalkResult::interrupt();
      }
      if (inner != &root)
        if (auto lp = dyn_cast<scf::ForOp>(inner))
          if (analyzeCausalLoop(fn, lp)) {
            uniform = false;
            return WalkResult::interrupt();
          }
      for (Value opr : inner->getOperands()) {
        if (localDefs.contains(opr))
          continue;
        if (!lanes[laneStart].count(opr)) {
          uniform = false;
          return WalkResult::interrupt();
        }
        Value v0 = lanes[laneStart].at(opr).v;
        for (int64_t l = laneStart + 1; l < laneStart + activeLanes; ++l) {
          if (!lanes[l].count(opr) || lanes[l].at(opr).v != v0) {
            uniform = false;
            return WalkResult::interrupt();
          }
        }
      }
      return WalkResult::advance();
    });
    return uniform;
  }

  bool analyzeOwnerInvPlan(Block &srcBb, const intentdsl::CallFacts &facts) {
    ownerInvPlan.gLoop = scf::ForOp();
    ownerInvPlan.G = 0;
    ownerInvPlan.topInvOps.clear();
    ownerInvPlan.gInvOps.clear();
    ownerInvPlan.gBoundaryVals.clear();
    ownerInvPlan.gBufs.clear();
    ownerInvPlan.jPlans.clear();
    auto ownersAttr = space.getAttrOfType<IntegerAttr>("cpu.owners");
    if (!ownersAttr || ownersAttr.getInt() < 16)
      return false;

    auto aliasGroupOf = [&](Value v) -> std::optional<int64_t> {
      auto ba = dyn_cast<BlockArgument>(v);
      if (!ba || ba.getOwner() != &fn.front() ||
          ba.getArgNumber() >= facts.arguments.size())
        return std::nullopt;
      if (auto *obj = facts.arguments[ba.getArgNumber()].getAsObject())
        return obj->getInteger("alias_group");
      return std::nullopt;
    };
    llvm::DenseSet<Value> writtenViews;
    llvm::DenseSet<int64_t> writtenGroups;
    srcBb.walk([&](Operation *op) {
      Value wv;
      if (auto st = dyn_cast<memref::StoreOp>(op))
        wv = st.getMemref();
      else if (op->getName().stripDialect() == "slice_write")
        wv = op->getOperand(1);
      else if (op->getName().stripDialect() == "owner_atomic")
        wv = op->getOperand(0);
      if (wv) {
        writtenViews.insert(wv);
        if (auto ag = aliasGroupOf(wv))
          writtenGroups.insert(*ag);
      }
    });
    for (Value arg : fn.getArguments())
      if (auto ag = aliasGroupOf(arg); ag && writtenGroups.contains(*ag))
        writtenViews.insert(arg);

    scf::ForOp gLoop;
    for (Operation &op : srcBb.without_terminator()) {
      if (auto lp = dyn_cast<scf::ForOp>(op)) {
        auto lbC = staticIndexVal(fn, lp.getLowerBound());
        auto ubC = staticIndexVal(fn, lp.getUpperBound());
        auto stC = staticIndexVal(fn, lp.getStep());
        if (lbC && *lbC == 0 && stC && *stC == 1 && ubC && *ubC >= 1 &&
            *ubC <= 64) {
          if (gLoop)
            return false;
          gLoop = lp;
        }
      }
    }
    if (!gLoop)
      return false;

    llvm::DenseSet<Value> ownerDep;
    for (Value ba : srcBb.getArguments())
      ownerDep.insert(ba);
    for (Operation &op : srcBb.without_terminator()) {
      if (&op == gLoop.getOperation())
        break;
      bool bad = op.getNumRegions() != 0 ||
                 llvm::any_of(op.getOperands(),
                              [&](Value v) { return ownerDep.contains(v); });
      if (!bad) {
        if (auto ld = dyn_cast<memref::LoadOp>(op)) {
          auto ba = dyn_cast<BlockArgument>(ld.getMemref());
          if (!ba || ba.getOwner() != &fn.front() ||
              writtenViews.contains(ld.getMemref()))
            bad = true;
        } else if (!isMemoryEffectFree(&op)) {
          bad = true;
        }
      }
      if (bad) {
        for (Value r : op.getResults())
          ownerDep.insert(r);
      } else {
        ownerInvPlan.topInvOps.push_back(&op);
      }
    }

    for (Value rArg : gLoop.getRegionIterArgs())
      ownerDep.insert(rArg);

    int64_t totalElems = 0;
    for (Operation &op : gLoop.getBody()->without_terminator()) {
      llvm::DenseSet<Value> localDefs;
      bool gInv = true;
      op.walk([&](Operation *inner) {
        for (Region &reg : inner->getRegions())
          for (Block &blk : reg)
            for (Value ba : blk.getArguments())
              localDefs.insert(ba);
        if (inner != &op)
          for (Value r : inner->getResults())
            localDefs.insert(r);
        return WalkResult::advance();
      });
      op.walk([&](Operation *inner) {
        StringRef inN = inner->getName().getStringRef();
        StringRef inK = inner->getName().stripDialect();
        if (isa<memref::StoreOp, scf::WhileOp>(inner) || inK == "slice_write" ||
            inK == "slice_read" || inK == "owner_atomic" ||
            inN == "cpu.buffer_store" || inN == "cpu.buffer_load" ||
            inN == "cpu.all_finite") {
          gInv = false;
          return WalkResult::interrupt();
        }
        if (auto ld = dyn_cast<memref::LoadOp>(inner)) {
          auto ba = dyn_cast<BlockArgument>(ld.getMemref());
          if (!ba || ba.getOwner() != &fn.front() ||
              writtenViews.contains(ld.getMemref())) {
            gInv = false;
            return WalkResult::interrupt();
          }
        } else if (inner->getNumRegions() == 0 && !isMemoryEffectFree(inner) &&
                   !isa<scf::YieldOp>(inner)) {
          gInv = false;
          return WalkResult::interrupt();
        }
        for (Value opr : inner->getOperands()) {
          if (!localDefs.contains(opr) && ownerDep.contains(opr)) {
            gInv = false;
            return WalkResult::interrupt();
          }
        }
        return WalkResult::advance();
      });
      if (gInv) {
        ownerInvPlan.gInvOps.insert(&op);
        continue;
      }

      if (auto jLoop = dyn_cast<scf::ForOp>(op)) {
        auto jLb = staticIndexVal(fn, jLoop.getLowerBound());
        auto jUb = staticIndexVal(fn, jLoop.getUpperBound());
        auto jSt = staticIndexVal(fn, jLoop.getStep());
        if (jLb && *jLb == 0 && jSt && *jSt == 1 && jUb && *jUb >= 16 &&
            *jUb <= 4096 && (*jUb % 16 == 0) &&
            jLoop.getNumRegionIterArgs() == 1 &&
            tryLowerVectorizedInnerLoop(jLoop, 0, 1, /*checkOnly=*/true)) {
          Operation *redOp =
              jLoop.getBody()->getTerminator()->getOperand(0).getDefiningOp();
          llvm::DenseSet<Value> localOwnDep(ownerDep);
          localOwnDep.insert(jLoop.getRegionIterArgs()[0]);
          llvm::DenseSet<Operation *> rawJInv;
          llvm::DenseSet<Value> ivDep{jLoop.getInductionVar()};
          llvm::DenseSet<Value> loadDep;
          for (Operation &jop : jLoop.getBody()->without_terminator()) {
            if (&jop == redOp)
              continue;
            bool anyOwn = llvm::any_of(jop.getOperands(), [&](Value v) {
              return localOwnDep.contains(v);
            });
            bool badJ = anyOwn || jop.getNumRegions() != 0 ||
                        jop.getNumResults() != 1;
            if (!badJ) {
              if (auto ld = dyn_cast<memref::LoadOp>(jop)) {
                auto ba = dyn_cast<BlockArgument>(ld.getMemref());
                if (!ba || ba.getOwner() != &fn.front() ||
                    writtenViews.contains(ld.getMemref()))
                  badJ = true;
              } else if (!isMemoryEffectFree(&jop)) {
                badJ = true;
              }
            }
            Value res = jop.getNumResults() == 1 ? jop.getResult(0) : Value{};
            if (badJ) {
              for (Value r : jop.getResults())
                localOwnDep.insert(r);
              continue;
            }
            rawJInv.insert(&jop);
            if (llvm::any_of(jop.getOperands(),
                             [&](Value v) { return ivDep.contains(v); }))
              ivDep.insert(res);
            if (isa<memref::LoadOp>(jop) ||
                llvm::any_of(jop.getOperands(),
                             [&](Value v) { return loadDep.contains(v); }))
              loadDep.insert(res);
          }

          SmallVector<Value, 2> candBounds;
          llvm::DenseSet<Value> candSet;
          for (Operation &jop : jLoop.getBody()->without_terminator()) {
            if (!rawJInv.contains(&jop))
              continue;
            Value r = jop.getResult(0);
            if (!(r.getType().isF32() || r.getType().isSignlessInteger(32)) ||
                !ivDep.contains(r) || !loadDep.contains(r))
              continue;
            bool usedOutside = llvm::any_of(r.getUsers(), [&](Operation *u) {
              return !rawJInv.contains(u);
            });
            if (usedOutside) {
              candBounds.push_back(r);
              candSet.insert(r);
            }
          }
          if (!candBounds.empty()) {
            llvm::DenseSet<Operation *> cone;
            SmallVector<Value, 16> wl(candBounds.begin(), candBounds.end());
            while (!wl.empty()) {
              Value cur = wl.pop_back_val();
              Operation *def = cur.getDefiningOp();
              if (!def || !rawJInv.contains(def) || !cone.insert(def).second)
                continue;
              for (Value opr : def->getOperands())
                wl.push_back(opr);
            }
            bool coneClosed = true;
            for (Operation *cop : cone) {
              Value cr = cop->getResult(0);
              if (candSet.contains(cr))
                continue;
              for (Operation *u : cr.getUsers()) {
                if (!cone.contains(u)) {
                  coneClosed = false;
                  break;
                }
              }
              if (!coneClosed)
                break;
            }
            if (coneClosed) {
              OwnerInvPlan::JPlan jp;
              jp.J = *jUb;
              jp.jInvOps = std::move(cone);
              jp.jBoundaryVals = std::move(candBounds);
              totalElems += (*staticIndexVal(fn, gLoop.getUpperBound())) *
                            jp.J * int64_t(jp.jBoundaryVals.size());
              ownerInvPlan.jPlans[jLoop.getOperation()] = std::move(jp);
            }
          }
        }
      }
      for (Value r : op.getResults())
        ownerDep.insert(r);
    }

    if (ownerInvPlan.jPlans.empty())
      return false;

    int64_t G = *staticIndexVal(fn, gLoop.getUpperBound());
    for (Operation &op : gLoop.getBody()->without_terminator()) {
      if (!ownerInvPlan.gInvOps.contains(&op) ||
          isa<arith::ConstantOp, arith::ConstantIndexOp>(op))
        continue;
      for (Value r : op.getResults()) {
        bool usedByOwnerDep = false;
        for (Operation *u : r.getUsers()) {
          Operation *topU = u;
          while (topU && topU->getBlock() != gLoop.getBody())
            topU = topU->getParentOp();
          if (topU && ownerInvPlan.gInvOps.contains(topU))
            continue;
          if (topU && ownerInvPlan.jPlans.count(topU) &&
              ownerInvPlan.jPlans[topU].jInvOps.contains(u))
            continue;
          usedByOwnerDep = true;
          break;
        }
        if (usedByOwnerDep) {
          if (!(r.getType().isF32() || r.getType().isSignlessInteger(32)))
            return false;
          ownerInvPlan.gBoundaryVals.push_back(r);
          totalElems += G;
        }
      }
    }

    if (totalElems <= 0 || totalElems > 16384)
      return false;
    ownerInvPlan.gLoop = gLoop;
    ownerInvPlan.G = G;
    return true;
  }

  bool tryLowerVectorizedInnerLoop(scf::ForOp loop, int64_t laneStart,
                                   int64_t activeLanes = 1,
                                   bool checkOnly = false) {
    if (staticIndexVal(fn, loop.getStep()) != 1 ||
        loop.getNumRegionIterArgs() > 1 || analyzeCausalLoop(fn, loop))
      return false;
    for (int64_t l = laneStart + 1; l < laneStart + activeLanes; ++l) {
      if (lanes[l].at(loop.getLowerBound()).v !=
              lanes[laneStart].at(loop.getLowerBound()).v ||
          lanes[l].at(loop.getUpperBound()).v !=
              lanes[laneStart].at(loop.getUpperBound()).v)
        return false;
    }

    const bool isRed = loop.getNumRegionIterArgs() == 1;
    if (!isRed && activeLanes != 1)
      return false;
    bool isAdd = false;
    bool isIntRed = false;
    std::string redElemStr = "f32";
    Operation *redOp = nullptr;
    Value iterArg, stepTerm;
    if (isRed) {
      iterArg = loop.getRegionIterArgs()[0];
      if (!iterArg.hasOneUse())
        return false;
      Value yVal = loop.getBody()->getTerminator()->getOperand(0);
      redOp = yVal.getDefiningOp();
      if (!redOp || redOp->getBlock() != loop.getBody())
        return false;
      if (loop.getResult(0).getType().isF32() &&
          loop->hasAttr("kir.reassociate")) {
        if (auto add = dyn_cast<arith::AddFOp>(redOp)) {
          if (isRvv &&
              !compilerinfra::hasFastMath(redOp, arith::FastMathFlags::reassoc))
            return false;
          isAdd = true;
          stepTerm = add.getLhs() == iterArg
                         ? add.getRhs()
                         : (add.getRhs() == iterArg ? add.getLhs() : Value{});
        } else if (isa<arith::MaxNumFOp, arith::MaximumFOp>(redOp)) {
          isAdd = false;
          stepTerm = redOp->getOperand(0) == iterArg
                         ? redOp->getOperand(1)
                         : (redOp->getOperand(1) == iterArg ? redOp->getOperand(0)
                                                            : Value{});
        } else {
          return false;
        }
      } else if (loop.getResult(0).getType().isSignlessInteger(32)) {
        auto add = dyn_cast<arith::AddIOp>(redOp);
        if (!add || add.getOverflowFlags() != arith::IntegerOverflowFlags::none)
          return false;
        isAdd = true;
        isIntRed = true;
        redElemStr = "si32";
        stepTerm = add.getLhs() == iterArg
                       ? add.getRhs()
                       : (add.getRhs() == iterArg ? add.getLhs() : Value{});
      } else {
        return false;
      }
      if (!stepTerm || stepTerm == iterArg)
        return false;
    }

    auto vecElemOk = [](Type t) {
      return t.isF32() || t.isBF16() || t.isF16() || t.isIndex() ||
             t.isInteger(1) || t.isInteger(8) || t.isInteger(16) ||
             t.isInteger(32) || t.isInteger(64) || t.isUnsignedInteger(64);
    };
    constexpr int64_t W = 16;
    Value ivOrig = loop.getInductionVar();

    llvm::DenseSet<Value> writtenViews;
    int64_t storeAxisId = -1;
    for (Operation &bop : loop.getBody()->without_terminator()) {
      if (auto st = dyn_cast<memref::StoreOp>(bop)) {
        if (isRed || !isa<BlockArgument>(st.getMemref()))
          return false;
        writtenViews.insert(st.getMemref());
        int64_t rank = cast<MemRefType>(st.getMemref().getType()).getRank();
        storeAxisId = axesMap.at(st.getMemref())[rank - 1];
      }
    }
    if (!isRed && writtenViews.empty())
      return false;

    auto pureVecOpOk = [&](Operation &bop) -> bool {
      if (bop.getNumRegions() != 0 || bop.getNumResults() != 1 ||
          isa<ShapedType>(bop.getResult(0).getType()) ||
          !vecElemOk(bop.getResult(0).getType()))
        return false;
      if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
              arith::MaxNumFOp, arith::MaximumFOp, arith::MinNumFOp,
              arith::MinimumFOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
              arith::FloorDivSIOp, arith::DivSIOp, arith::DivUIOp,
              arith::RemSIOp, arith::RemUIOp, arith::ShLIOp, arith::ShRSIOp,
              arith::ShRUIOp, arith::MinSIOp, arith::MaxSIOp, arith::AndIOp,
              arith::OrIOp, arith::XOrIOp>(bop))
        return vecElemOk(bop.getOperand(0).getType()) &&
               vecElemOk(bop.getOperand(1).getType());
      if (isa<math::ExpOp, math::Exp2Op, math::LogOp, math::SqrtOp,
              math::RsqrtOp, math::AbsFOp, math::FloorOp, arith::NegFOp,
              arith::ExtFOp, arith::TruncFOp, arith::ExtUIOp, arith::ExtSIOp,
              arith::TruncIOp, arith::BitcastOp, arith::IndexCastOp,
              arith::SIToFPOp, arith::UIToFPOp, arith::FPToSIOp>(bop))
        return vecElemOk(bop.getOperand(0).getType());
      if (auto ci = dyn_cast<arith::CmpIOp>(bop)) {
        auto p = ci.getPredicate();
        return vecElemOk(ci.getLhs().getType()) &&
               (p == arith::CmpIPredicate::eq ||
                p == arith::CmpIPredicate::ne ||
                p == arith::CmpIPredicate::slt ||
                p == arith::CmpIPredicate::sle ||
                p == arith::CmpIPredicate::sgt ||
                p == arith::CmpIPredicate::sge ||
                p == arith::CmpIPredicate::ult ||
                p == arith::CmpIPredicate::ule ||
                p == arith::CmpIPredicate::ugt ||
                p == arith::CmpIPredicate::uge);
      }
      if (auto cf = dyn_cast<arith::CmpFOp>(bop))
        return vecElemOk(cf.getLhs().getType()) && !floatPredicate(cf.getPredicate()).empty();
      if (auto selOp = dyn_cast<arith::SelectOp>(bop))
        return selOp.getCondition().getType().isInteger(1) &&
               vecElemOk(selOp.getTrueValue().getType());
      return false;
    };

    auto lbStatic = staticIndexVal(fn, loop.getLowerBound());
    auto ubStaticMax = maxStaticIndexVal(fn, loop.getUpperBound());
    bool exact = isStaticMultipleOf(fn, loop.getLowerBound(), W) &&
                 isStaticMultipleOf(fn, loop.getUpperBound(), W);
    bool alignedNonnegLb = lbStatic && *lbStatic >= 0 && (*lbStatic % W == 0);

    auto knownMultW = [&](auto &self, Value v, unsigned depth) -> bool {
      if (!depth)
        return false;
      if (isStaticMultipleOf(fn, v, W))
        return true;
      if (auto add = v.getDefiningOp<arith::AddIOp>())
        return self(self, add.getLhs(), depth - 1) &&
               self(self, add.getRhs(), depth - 1);
      if (auto sub = v.getDefiningOp<arith::SubIOp>())
        return self(self, sub.getLhs(), depth - 1) &&
               self(self, sub.getRhs(), depth - 1);
      if (auto mul = v.getDefiningOp<arith::MulIOp>())
        return self(self, mul.getLhs(), depth - 1) ||
               self(self, mul.getRhs(), depth - 1);
      return false;
    };
    auto knownNonneg = [&](auto &self, Value v, unsigned depth) -> bool {
      if (!depth)
        return false;
      if (auto c = staticIndexVal(fn, v))
        return *c >= 0;
      if (auto ba = dyn_cast<BlockArgument>(v)) {
        if (auto pFor = dyn_cast<scf::ForOp>(ba.getOwner()->getParentOp());
            pFor && ba == pFor.getInductionVar())
          return self(self, pFor.getLowerBound(), depth - 1) &&
                 staticIndexVal(fn, pFor.getStep()).value_or(-1) > 0;
      }
      if (auto add = v.getDefiningOp<arith::AddIOp>())
        return self(self, add.getLhs(), depth - 1) &&
               self(self, add.getRhs(), depth - 1);
      if (auto mul = v.getDefiningOp<arith::MulIOp>())
        return self(self, mul.getLhs(), depth - 1) &&
               self(self, mul.getRhs(), depth - 1);
      if (auto *def = v.getDefiningOp();
          def && isa<arith::FloorDivSIOp, arith::DivSIOp, arith::DivUIOp>(def))
        return self(self, def->getOperand(0), depth - 1) &&
               staticIndexVal(fn, def->getOperand(1)).value_or(-1) > 0;
      if (auto *def = v.getDefiningOp();
          def && isa<arith::RemSIOp, arith::RemUIOp>(def))
        return self(self, def->getOperand(0), depth - 1) &&
               staticIndexVal(fn, def->getOperand(1)).value_or(-1) > 0;
      return false;
    };
    auto maxIdxBound = [&](auto &self, Value v,
                           unsigned depth) -> std::optional<int64_t> {
      if (!depth)
        return std::nullopt;
      if (v == ivOrig) {
        if (ubStaticMax && *ubStaticMax > 0)
          return *ubStaticMax - 1;
        return std::nullopt;
      }
      if (auto c = staticIndexVal(fn, v))
        return *c;
      if (auto ba = dyn_cast<BlockArgument>(v)) {
        if (auto pFor = dyn_cast<scf::ForOp>(ba.getOwner()->getParentOp());
            pFor && ba == pFor.getInductionVar() &&
            staticIndexVal(fn, pFor.getStep()) == 1) {
          if (auto pUb = maxStaticIndexVal(fn, pFor.getUpperBound());
              pUb && *pUb > 0)
            return *pUb - 1;
        }
      }
      if (auto add = v.getDefiningOp<arith::AddIOp>()) {
        auto a = self(self, add.getLhs(), depth - 1);
        auto r = self(self, add.getRhs(), depth - 1);
        int64_t s = 0;
        if (a && r && !__builtin_add_overflow(*a, *r, &s))
          return s;
      }
      if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
        if (knownNonneg(knownNonneg, mul.getLhs(), 6) &&
            knownNonneg(knownNonneg, mul.getRhs(), 6)) {
          auto a = self(self, mul.getLhs(), depth - 1);
          auto r = self(self, mul.getRhs(), depth - 1);
          int64_t p = 0;
          if (a && r && *a >= 0 && *r >= 0 &&
              !__builtin_mul_overflow(*a, *r, &p))
            return p;
        }
      }
      if (auto *def = v.getDefiningOp();
          def &&
          isa<arith::FloorDivSIOp, arith::DivSIOp, arith::DivUIOp>(def)) {
        auto a = self(self, def->getOperand(0), depth - 1);
        auto c = staticIndexVal(fn, def->getOperand(1));
        if (a && c && *a >= 0 && *c > 0 &&
            knownNonneg(knownNonneg, def->getOperand(0), 6))
          return *a / *c;
      }
      if (auto *def = v.getDefiningOp();
          def && isa<arith::RemSIOp, arith::RemUIOp>(def)) {
        auto a = self(self, def->getOperand(0), depth - 1);
        auto c = staticIndexVal(fn, def->getOperand(1));
        if (c && *c > 0 && knownNonneg(knownNonneg, def->getOperand(0), 6))
          return a && *a >= 0 ? std::min(*a, *c - 1) : (*c - 1);
      }
      return std::nullopt;
    };

    struct ValClass {
      enum Kind { Uniform, Contiguous, Vec } kind = Uniform;
      bool multW = false;
      bool nonneg = false;
    };
    llvm::DenseMap<Value, ValClass> vClass;
    vClass[ivOrig] = {ValClass::Contiguous, alignedNonnegLb, alignedNonnegLb};
    auto getClass = [&](Value v) -> ValClass {
      if (auto it = vClass.find(v); it != vClass.end())
        return it->second;
      return {ValClass::Uniform, knownMultW(knownMultW, v, 6),
              knownNonneg(knownNonneg, v, 6)};
    };

    int64_t vecAxisId = storeAxisId;
    bool hasContigMem = false;
    bool needsIvIota = false;
    llvm::DenseMap<Operation *, int64_t> contigMemAxes;

    for (Operation &bop : loop.getBody()->without_terminator()) {
      if (&bop == redOp)
        continue;
      if (isRed && llvm::is_contained(bop.getOperands(), iterArg))
        return false;
      if (auto ld = dyn_cast<memref::LoadOp>(bop)) {
        if (writtenViews.contains(ld.getMemref()))
          return false;
        Value mem = ld.getMemref();
        if (!isa<BlockArgument>(mem))
          return false;
        bool allUniform = llvm::all_of(ld.getIndices(), [&](Value idx) {
          return getClass(idx).kind == ValClass::Uniform;
        });
        if (allUniform) {
          vClass[ld.getResult()] = {ValClass::Uniform, false, false};
          continue;
        }
        int64_t rank = cast<MemRefType>(mem.getType()).getRank();
        int64_t extent = dimOf(mem, "cpu.shape", rank - 1);
        if (ld.getIndices().empty() ||
            dimOf(mem, "cpu.strides", rank - 1) != 1 || extent < W ||
            !vecElemOk(ld.getResult().getType()) ||
            llvm::any_of(ld.getIndices().drop_back(), [&](Value idx) {
              return getClass(idx).kind != ValClass::Uniform;
            }))
          return false;
        ValClass backCl = getClass(ld.getIndices().back());
        if (backCl.kind != ValClass::Contiguous)
          return false;
        bool directBounded = ld.getIndices().back() == ivOrig &&
                             (exact || !ubStaticMax || *ubStaticMax <= extent);
        bool exprBounded = exact && backCl.nonneg &&
                           maxIdxBound(maxIdxBound, ld.getIndices().back(), 8)
                                   .value_or(extent) < extent;
        if (!directBounded && !exprBounded)
          return false;
        int64_t ax = axesMap.at(mem)[rank - 1];
        if (vecAxisId < 0)
          vecAxisId = ax;
        hasContigMem = true;
        contigMemAxes[&bop] = ax;
        vClass[ld.getResult()] = {ValClass::Vec, false, false};
        continue;
      }
      if (auto st = dyn_cast<memref::StoreOp>(bop)) {
        Value mem = st.getMemref();
        int64_t rank = cast<MemRefType>(mem.getType()).getRank();
        if (st.getIndices().empty() || st.getIndices().back() != ivOrig ||
            dimOf(mem, "cpu.strides", rank - 1) != 1 ||
            dimOf(mem, "cpu.shape", rank - 1) < W ||
            !vecElemOk(st.getValue().getType()) ||
            llvm::any_of(st.getIndices().drop_back(), [&](Value idx) {
              return getClass(idx).kind != ValClass::Uniform;
            }))
          return false;
        int64_t ax = axesMap.at(mem)[rank - 1];
        if (vecAxisId < 0)
          vecAxisId = ax;
        else if (vecAxisId != ax)
          return false;
        hasContigMem = true;
        contigMemAxes[&bop] = ax;
        continue;
      }
      if (auto ifOp = dyn_cast<scf::IfOp>(bop)) {
        if (activeLanes != 1 || ifOp.getNumResults() != 1 ||
            ifOp.getElseRegion().empty() ||
            isa<ShapedType>(ifOp.getResult(0).getType()) ||
            !vecElemOk(ifOp.getResult(0).getType()))
          return false;
        auto checkBranch = [&](Block *brBb) -> bool {
          for (Operation &sub : brBb->without_terminator()) {
            if (isRed && llvm::is_contained(sub.getOperands(), iterArg))
              return false;
            if (isa<arith::ConstantOp, arith::ConstantIndexOp, memref::DimOp>(
                    sub))
              continue;
            if (!pureVecOpOk(sub))
              return false;
            for (Value o : sub.getOperands())
              if (getClass(o).kind == ValClass::Contiguous)
                needsIvIota = true;
          }
          return true;
        };
        if (!checkBranch(ifOp.thenBlock()) || !checkBranch(ifOp.elseBlock()))
          return false;
        if (getClass(ifOp.getCondition()).kind == ValClass::Contiguous)
          needsIvIota = true;
        vClass[ifOp.getResult(0)] = {ValClass::Vec, false, false};
        continue;
      }
      if (bop.getNumRegions() != 0)
        return false;
      if (isa<memref::DimOp, arith::ConstantOp, arith::ConstantIndexOp>(bop)) {
        Value r = bop.getResult(0);
        vClass[r] = {ValClass::Uniform, knownMultW(knownMultW, r, 2),
                     knownNonneg(knownNonneg, r, 2)};
        continue;
      }
      if (bop.getNumResults() != 1 ||
          isa<ShapedType>(bop.getResult(0).getType()))
        return false;
      Value res = bop.getResult(0);
      if (isa<arith::FloorDivSIOp, arith::DivSIOp, arith::DivUIOp>(bop) &&
          res.getType().isIndex()) {
        ValClass lc = getClass(bop.getOperand(0));
        ValClass rc = getClass(bop.getOperand(1));
        auto rhsC = staticIndexVal(fn, bop.getOperand(1));
        if (lc.kind == ValClass::Uniform && rc.kind == ValClass::Uniform) {
          vClass[res] = {ValClass::Uniform, false,
                         lc.nonneg && rhsC.value_or(-1) > 0};
          continue;
        }
        if (rhsC && *rhsC >= W && (*rhsC % W == 0) &&
            lc.kind == ValClass::Contiguous && lc.multW &&
            (isa<arith::FloorDivSIOp>(bop) || lc.nonneg)) {
          vClass[res] = {ValClass::Uniform, false, lc.nonneg};
          continue;
        }
      }
      if (isa<arith::RemSIOp, arith::RemUIOp>(bop) && res.getType().isIndex()) {
        ValClass lc = getClass(bop.getOperand(0));
        ValClass rc = getClass(bop.getOperand(1));
        auto rhsC = staticIndexVal(fn, bop.getOperand(1));
        if (lc.kind == ValClass::Uniform && rc.kind == ValClass::Uniform) {
          vClass[res] = {ValClass::Uniform, false,
                         lc.nonneg && rhsC.value_or(-1) > 0};
          continue;
        }
        if (rhsC && *rhsC >= W && (*rhsC % W == 0) &&
            lc.kind == ValClass::Contiguous && lc.multW && lc.nonneg) {
          vClass[res] = {ValClass::Contiguous, true, true};
          continue;
        }
      }
      if (auto add = dyn_cast<arith::AddIOp>(bop);
          add && res.getType().isIndex()) {
        ValClass lc = getClass(add.getLhs()), rc = getClass(add.getRhs());
        if (lc.kind == ValClass::Uniform && rc.kind == ValClass::Uniform) {
          vClass[res] = {ValClass::Uniform, lc.multW && rc.multW,
                         lc.nonneg && rc.nonneg};
          continue;
        }
        if ((lc.kind == ValClass::Contiguous && rc.kind == ValClass::Uniform) ||
            (lc.kind == ValClass::Uniform && rc.kind == ValClass::Contiguous)) {
          vClass[res] = {ValClass::Contiguous, lc.multW && rc.multW,
                         lc.nonneg && rc.nonneg};
          continue;
        }
      }
      if (auto sub = dyn_cast<arith::SubIOp>(bop);
          sub && res.getType().isIndex()) {
        ValClass lc = getClass(sub.getLhs()), rc = getClass(sub.getRhs());
        if (lc.kind == ValClass::Uniform && rc.kind == ValClass::Uniform) {
          vClass[res] = {ValClass::Uniform, lc.multW && rc.multW, false};
          continue;
        }
        if (lc.kind == ValClass::Contiguous && rc.kind == ValClass::Uniform) {
          vClass[res] = {ValClass::Contiguous, lc.multW && rc.multW, false};
          continue;
        }
      }
      bool allUniform = llvm::all_of(bop.getOperands(), [&](Value opr) {
        return getClass(opr).kind == ValClass::Uniform;
      });
      if (allUniform) {
        if (!pureVecOpOk(bop))
          return false;
        bool mw = false, nn = false;
        if (auto mul = dyn_cast<arith::MulIOp>(bop);
            mul && res.getType().isIndex()) {
          ValClass lc = getClass(mul.getLhs()), rc = getClass(mul.getRhs());
          mw = lc.multW || rc.multW;
          nn = lc.nonneg && rc.nonneg;
        }
        vClass[res] = {ValClass::Uniform, mw, nn};
        continue;
      }
      if (!pureVecOpOk(bop))
        return false;
      for (Value opr : bop.getOperands())
        if (getClass(opr).kind == ValClass::Contiguous)
          needsIvIota = true;
      vClass[res] = {ValClass::Vec, false, false};
    }
    if (isRed && getClass(stepTerm).kind == ValClass::Contiguous)
      needsIvIota = true;
    if (!hasContigMem || vecAxisId < 0)
      return false;
    if (checkOnly)
      return exact;

    auto *jp = (inOwnerInvPrecompute || useOwnerInvCache) &&
                       ownerInvPlan.jPlans.count(loop.getOperation())
                   ? &ownerInvPlan.jPlans[loop.getOperation()]
                   : nullptr;
    const bool preBuild = inOwnerInvPrecompute && jp != nullptr;
    const bool preUse = useOwnerInvCache && jp != nullptr;
    if (preBuild || preUse)
      needsIvIota = true;

    auto vecTyForAx = [&](StringRef elemSp, int64_t axId) {
      return "!weft_kernel.value<" + elemSp.str() + ",[" + std::to_string(W) +
             "],[" + std::to_string(axId) + "]>";
    };
    auto vecTyStr = [&](StringRef elemSp) {
      return vecTyForAx(elemSp, vecAxisId);
    };
    const std::string redVecTy = vecTyStr(redElemStr);
    const std::string i1VecTy = vecTyStr("i1");
    const std::string si64VecTy = vecTyStr("si64");

    TaskTerm lbTerm = lanes[laneStart].at(loop.getLowerBound());
    TaskTerm ubTerm = lanes[laneStart].at(loop.getUpperBound());
    TaskTerm c0 = idx(0), c1 = idx(1), cW = idx(W);
    TaskTerm vecEnd = ubTerm;
    if (!exact) {
      TaskTerm span = bin("sub", ubTerm, lbTerm, "index");
      TaskTerm span64 = castOp(span, "si64");
      TaskTerm geW = cmp("ge", span64, lit(std::to_string(W), "si64"), "i1");
      TaskTerm aligned = bin("mul", bin("div", span, cW, "index"), cW, "index");
      TaskTerm vecSpan = sel(geW, aligned, c0, "index");
      vecEnd = bin("add", lbTerm, vecSpan, "index");
    }

    // Hoist loop-invariant 1D row slices (admit=false) per active lane for
    // contiguous accesses whose prefix coordinates are defined outside loop.
    struct HoistedSliceSet {
      SmallVector<TaskTerm, 16> rowSlices;
      std::string subSlTy;
      bool sharedAcrossLanes = false;
    };
    llvm::DenseMap<Operation *, HoistedSliceSet> hoistedSlices;
    for (auto &[mOp, ax] : contigMemAxes) {
      (void)ax;
      if (preBuild && !jp->jInvOps.contains(mOp))
        continue;
      if (preUse && jp->jInvOps.contains(mOp))
        continue;
      Value mem = isa<memref::LoadOp>(mOp)
                      ? cast<memref::LoadOp>(mOp).getMemref()
                      : cast<memref::StoreOp>(mOp).getMemref();
      ValueRange idxs = isa<memref::LoadOp>(mOp)
                            ? cast<memref::LoadOp>(mOp).getIndices()
                            : cast<memref::StoreOp>(mOp).getIndices();
      bool prefixOutside = llvm::all_of(idxs.drop_back(), [&](Value cVal) {
        return loop.isDefinedOutsideOfLoop(cVal);
      });
      if (!prefixOutside)
        continue;
      int64_t rank = cast<MemRefType>(mem.getType()).getRank();
      bool shared = activeLanes > 1 && llvm::all_of(idxs.drop_back(), [&](Value cVal) {
        Value v0 = lanes[laneStart].at(cVal).v;
        for (int64_t l = laneStart + 1; l < laneStart + activeLanes; ++l)
          if (lanes[l].at(cVal).v != v0)
            return false;
        return true;
      });
      HoistedSliceSet hs;
      hs.sharedAcrossLanes = shared;
      int64_t sliceCount = shared ? 1 : activeLanes;
      for (int64_t s = 0; s < sliceCount; ++s) {
        TaskTerm rowSl =
            sliceView(laneStart + s, mem, idxs.drop_back(), rank - 1, false);
        if (s == 0) {
          hs.subSlTy = rowSl.type;
          if (auto brk = hs.subSlTy.rfind(">,["); brk != std::string::npos) {
            auto cls = hs.subSlTy.find(']', brk + 2);
            hs.subSlTy.replace(brk + 2, cls - (brk + 2) + 1,
                               "[" + std::to_string(W) + "]");
          }
        }
        hs.rowSlices.push_back(rowSl);
      }
      hoistedSlices[mOp] = std::move(hs);
    }

    TaskTerm iotaW64;
    if (needsIvIota) {
      std::string idxVecTy = vecTyStr("index");
      Value io = makeOp(b, loc, "task_iota", {}, {b.getIndexType()},
                        {b.getNamedAttr("start", b.getI64IntegerAttr(0)),
                         b.getNamedAttr("end", b.getI64IntegerAttr(W)),
                         b.getNamedAttr("val_type", b.getStringAttr(idxVecTy))})
                     ->getResult(0);
      iotaW64 = castOp({io, idxVecTy}, si64VecTy);
    }

    SmallVector<Value> vForOps{lbTerm.v, vecEnd.v, cW.v};
    SmallVector<Attribute> vIterTys;
    SmallVector<Type> vResTys;
    if (isRed && !preBuild) {
      TaskTerm identS = isIntRed ? lit("0", "si32")
                        : isAdd  ? lit("0.0", "f32")
                                 : lit("0xFF800000", "f32");
      TaskTerm identV = newVec(identS, redVecTy);
      for (int64_t s = 0; s < activeLanes; ++s) {
        vForOps.push_back(identV.v);
        vIterTys.push_back(b.getStringAttr(redVecTy));
        vResTys.push_back(b.getIndexType());
      }
    }

    Operation *vFor =
        makeOp(b, loc, "task_for", vForOps, vResTys,
               {b.getNamedAttr("iter_types", b.getArrayAttr(vIterTys))}, 1);
    {
      Block &vBb = vFor->getRegion(0).emplaceBlock();
      TaskTerm ivVec{vBb.addArgument(b.getIndexType(), loc), "index"};
      SmallVector<TaskTerm, 16> vAccIters;
      if (isRed && !preBuild) {
        for (int64_t s = 0; s < activeLanes; ++s)
          vAccIters.push_back({vBb.addArgument(b.getIndexType(), loc), redVecTy});
      }
      OpBuilder::InsertionGuard g(b);
      b.setInsertionPointToEnd(&vBb);

      SmallVector<llvm::DenseMap<Value, TaskTerm>, 16> vMaps(activeLanes);
      for (int64_t s = 0; s < activeLanes; ++s)
        vMaps[s][ivOrig] = ivVec;

      auto isVecTerm = [](const TaskTerm &t) {
        return StringRef(t.type).starts_with("!weft_kernel.value<");
      };
      auto getRawTerm = [&](int64_t s, Value orig) -> TaskTerm {
        if (auto it = vMaps[s].find(orig); it != vMaps[s].end())
          return it->second;
        return lanes[laneStart + s].at(orig);
      };
      auto getForVecContext = [&](int64_t s, Value orig) -> TaskTerm {
        TaskTerm t = getRawTerm(s, orig);
        if (!isVecTerm(t) && getClass(orig).kind == ValClass::Contiguous)
          return bin("add", iotaW64, castOp(t, "si64"), si64VecTy);
        return t;
      };
      auto asVec = [&](TaskTerm t, StringRef targetVecTy) -> TaskTerm {
        if (isVecTerm(t))
          return t;
        return newVec(t, targetVecTy);
      };
      auto elemOfVecTy = [](StringRef ty) -> StringRef {
        if (ty.starts_with("!weft_kernel.value<")) {
          auto rest = ty.drop_front(19);
          return rest.take_until([](char c) { return c == ','; });
        }
        return ty;
      };
      auto opSharedAcrossOwners = [&](Operation &bop) -> bool {
        if (activeLanes <= 1)
          return false;
        for (Value opr : bop.getOperands()) {
          Value v0 = getRawTerm(0, opr).v;
          for (int64_t s = 1; s < activeLanes; ++s)
            if (getRawTerm(s, opr).v != v0)
              return false;
        }
        return true;
      };

      auto lowerVecPureOp = [&](int64_t s, Operation &bop, bool forceScalar,
                                std::optional<TaskTerm> guardMask) -> TaskTerm {
        StringRef opN = bop.getName().getStringRef();
        StringRef opK = bop.getName().stripDialect();
        if (auto d = dyn_cast<memref::DimOp>(bop))
          return idx(dimOf(d.getSource(), "cpu.shape", *d.getConstantIndex()));
        if (auto c = dyn_cast<arith::ConstantOp>(bop)) {
          if (c.getType().isIndex())
            return idx(cast<IntegerAttr>(c.getValue()).getInt());
          if (auto ia = dyn_cast<IntegerAttr>(c.getValue()))
            return lit(c.getType().isInteger(1)
                           ? (ia.getInt() ? "true" : "false")
                           : std::to_string(ia.getInt()),
                       scalarType(c.getType()));
          return lit(stripTypeSuffix(c.getValue()), scalarType(c.getType()));
        }
        auto fetchOpr = [&](Value opr) {
          return forceScalar ? getRawTerm(s, opr) : getForVecContext(s, opr);
        };
        Type resType = bop.getResult(0).getType();
        std::string resSc = scalarType(resType);
        std::string resElem = resSc == "index" ? std::string("si64") : resSc;
        std::string resVTy = vecTyStr(resElem);

        if (opN == "arith.bitcast") {
          TaskTerm in = fetchOpr(bop.getOperand(0));
          std::string dst = isVecTerm(in) ? resVTy : resSc;
          Value v = makeOp(b, loc, "task_cast", {in.v}, {b.getIndexType()},
                           {b.getNamedAttr("op_kind", b.getStringAttr("bitcast")),
                            b.getNamedAttr("in_type", b.getStringAttr(in.type)),
                            b.getNamedAttr("val_type", b.getStringAttr(dst))})
                        ->getResult(0);
          return {v, dst};
        }
        if (isa<arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp,
                arith::UIToFPOp, arith::ShRUIOp, arith::DivUIOp,
                arith::RemUIOp>(bop)) {
          TaskTerm a = fetchOpr(bop.getOperand(0));
          auto toUnsigned = [&](TaskTerm term, Type origTy) -> TaskTerm {
            if (origTy.isInteger(1))
              return term;
            std::string uSc =
                "ui" + std::to_string(origTy.isIndex()
                                          ? 64
                                          : origTy.getIntOrFloatBitWidth());
            return castOp(term, isVecTerm(term) ? vecTyStr(uSc) : uSc);
          };
          if (!isa<arith::ExtSIOp, arith::TruncIOp>(bop))
            a = toUnsigned(a, bop.getOperand(0).getType());
          if (bop.getNumOperands() == 2) {
            TaskTerm r = fetchOpr(bop.getOperand(1));
            bool vec = isVecTerm(a) || isVecTerm(r);
            r = toUnsigned(r, bop.getOperand(1).getType());
            std::string uVTy =
                vec ? vecTyStr("ui" + std::to_string(resType.isIndex()
                                                         ? 64
                                                         : resType.getIntOrFloatBitWidth()))
                    : a.type;
            if (vec) {
              a = asVec(a, uVTy);
              r = asVec(r, uVTy);
            }
            StringRef kind = isa<arith::ShRUIOp>(bop)  ? "shr"
                             : isa<arith::DivUIOp>(bop) ? "div"
                                                        : "mod";
            a = bin(kind, a, r, uVTy);
          }
          std::string dst = isVecTerm(a) ? resVTy : resSc;
          if (isa<arith::ExtSIOp>(bop) && bop.getOperand(0).getType().isInteger(1)) {
            TaskTerm z = isVecTerm(a) ? newVec(lit("0", resElem), resVTy)
                                      : lit("0", resSc);
            return bin("sub", z, castOp(a, dst), dst);
          }
          return castOp(a, dst);
        }
        if (isa<arith::ExtFOp, arith::TruncFOp, arith::IndexCastOp,
                arith::SIToFPOp, arith::FPToSIOp>(bop)) {
          TaskTerm in = fetchOpr(bop.getOperand(0));
          if (!isVecTerm(in))
            return castOp(in, resSc);
          return castOp(in, resVTy);
        }
        if (isa<math::ExpOp, math::Exp2Op, math::LogOp, math::SqrtOp,
                math::RsqrtOp, math::AbsFOp, math::FloorOp,
                arith::NegFOp>(bop)) {
          TaskTerm in = fetchOpr(bop.getOperand(0));
          if (guardMask && isVecTerm(in) &&
              isa<math::LogOp, math::SqrtOp, math::RsqrtOp>(bop)) {
            TaskTerm oneV = newVec(lit("1.0", "f32"), in.type);
            in = sel(*guardMask, in, oneV, in.type);
          }
          if (isa<math::Exp2Op>(bop) && isRvv) {
            TaskTerm cLn2 = lit("0.693147182", "f32");
            TaskTerm scaled =
                bin("mul", in, isVecTerm(in) ? newVec(cLn2, in.type) : cLn2,
                    in.type);
            return unaryOp("exp", scaled);
          }
          StringRef uKind = intentdsl::kir::weftMathKind(opN);
          if (uKind.empty())
            uKind = opN == "arith.negf" ? StringRef("neg") : opK;
          return unaryOp(uKind, in);
        }
        if (auto selOp = dyn_cast<arith::SelectOp>(bop)) {
          TaskTerm cT = fetchOpr(selOp.getCondition());
          TaskTerm tT = fetchOpr(selOp.getTrueValue());
          TaskTerm fT = fetchOpr(selOp.getFalseValue());
          if (isVecTerm(cT) || isVecTerm(tT) || isVecTerm(fT))
            return sel(asVec(cT, i1VecTy), asVec(tT, resVTy), asVec(fT, resVTy),
                       resVTy);
          return sel(cT, tT, fT, resSc);
        }
        if (auto ci = dyn_cast<arith::CmpIOp>(bop)) {
          TaskTerm a = fetchOpr(ci.getLhs()), r = fetchOpr(ci.getRhs());
          bool vec = isVecTerm(a) || isVecTerm(r);
          if (vec) {
            if (a.type == "index")
              a = castOp(a, "si64");
            if (r.type == "index")
              r = castOp(r, "si64");
            std::string opVTy =
                vecTyStr(elemOfVecTy(isVecTerm(a) ? a.type : r.type));
            a = asVec(a, opVTy);
            r = asVec(r, opVTy);
          } else if (a.type == "index" &&
                     ci.getPredicate() != arith::CmpIPredicate::eq &&
                     ci.getPredicate() != arith::CmpIPredicate::ne) {
            a = castOp(a, "si64");
            r = castOp(r, "si64");
          }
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
          return cmp(pred, a, r, vec ? StringRef(i1VecTy) : StringRef("i1"));
        }
        if (auto cf = dyn_cast<arith::CmpFOp>(bop)) {
          TaskTerm a = fetchOpr(cf.getLhs()), r = fetchOpr(cf.getRhs());
          bool vec = isVecTerm(a) || isVecTerm(r);
          if (vec) {
            std::string opVTy =
                vecTyStr(elemOfVecTy(isVecTerm(a) ? a.type : r.type));
            a = asVec(a, opVTy);
            r = asVec(r, opVTy);
          }
          return cmp(floatPredicate(cf.getPredicate()), a, r,
                     vec ? StringRef(i1VecTy) : StringRef("i1"));
        }
        if (isa<arith::MinSIOp, arith::MaxSIOp>(bop)) {
          TaskTerm x = fetchOpr(bop.getOperand(0)),
                   y = fetchOpr(bop.getOperand(1));
          bool vec = isVecTerm(x) || isVecTerm(y);
          if (vec) {
            if (x.type == "index")
              x = castOp(x, "si64");
            if (y.type == "index")
              y = castOp(y, "si64");
            TaskTerm vx = asVec(x, resVTy), vy = asVec(y, resVTy);
            return sel(cmp(isa<arith::MinSIOp>(bop) ? "lt" : "gt", vx, vy,
                           i1VecTy),
                       vx, vy, resVTy);
          }
          TaskTerm sx = x.type == "index" ? castOp(x, "si64") : x;
          TaskTerm sy = y.type == "index" ? castOp(y, "si64") : y;
          return sel(cmp(isa<arith::MinSIOp>(bop) ? "lt" : "gt", sx, sy, "i1"),
                     x, y, x.type);
        }
        TaskTerm a = fetchOpr(bop.getOperand(0)), r = fetchOpr(bop.getOperand(1));
        bool vec = isVecTerm(a) || isVecTerm(r);
        if (vec) {
          if (a.type == "index")
            a = castOp(a, "si64");
          if (r.type == "index")
            r = castOp(r, "si64");
        } else if (resType.isIndex() &&
                   (opN == "arith.divsi" || opN == "arith.remsi" ||
                    opN == "arith.shrsi")) {
          StringRef sTok = opN == "arith.divsi"   ? "div"
                           : opN == "arith.remsi" ? "mod"
                                                  : "shr";
          return castOp(
              bin(sTok, castOp(a, "si64"), castOp(r, "si64"), "si64"),
              "index");
        }
        StringRef tok = llvm::StringSwitch<StringRef>(opN)
                            .Cases("arith.addf", "arith.addi", "add")
                            .Cases("arith.subf", "arith.subi", "sub")
                            .Cases("arith.mulf", "arith.muli", "mul")
                            .Cases("arith.divf", "arith.floordivsi",
                                   "arith.divsi", "div")
                            .Case("arith.remsi", "mod")
                            .Case("arith.shli", "shl")
                            .Case("arith.shrsi", "shr")
                            .Cases("arith.maxnumf", "arith.maximumf", "max")
                            .Cases("arith.minnumf", "arith.minimumf", "min")
                            .Case("arith.andi", "and")
                            .Case("arith.ori", "or")
                            .Case("arith.xori", "xor")
                            .Default("add");
        if (vec) {
          std::string outTy =
              vecTyStr(elemOfVecTy(isVecTerm(a) ? a.type : r.type));
          return lowerBinary(*this, bop, tok, asVec(a, outTy), asVec(r, outTy),
                             outTy);
        }
        return lowerBinary(*this, bop, tok, a, r, a.type);
      };

      TaskTerm preMaskVec;
      if (preBuild || preUse)
        preMaskVec = newVec(cmp("eq", c1, c1, "i1"), i1VecTy);
      auto emitPreJOff = [&](int64_t J) {
        TaskTerm gIv = getRawTerm(0, ownerInvPlan.gLoop.getInductionVar());
        TaskTerm baseIdx =
            bin("add", bin("mul", gIv, idx(J), "index"), ivVec, "index");
        return bin("add", iotaW64, castOp(baseIdx, "si64"), si64VecTy);
      };
      auto maybeStorePreJ = [&](Value origRes) {
        if (!preBuild)
          return;
        if (Value dstPtr = jp->jBufs.lookup(origRes)) {
          std::string elemSp = scalarType(origRes.getType());
          std::string dstVTy = vecTyStr(elemSp);
          std::string ptrTy = "!weft_kernel.pointer<" + elemSp + ">";
          TaskTerm valVec = asVec(getForVecContext(0, origRes), dstVTy);
          TaskTerm pOff = emitPreJOff(jp->J);
          makeOp(b, loc, "task_ptr_store",
                 {dstPtr, pOff.v, preMaskVec.v, valVec.v}, {},
                 {b.getNamedAttr("ptr_type", b.getStringAttr(ptrTy)),
                  b.getNamedAttr("val_type", b.getStringAttr(dstVTy))});
        }
      };

      for (Operation &bop : loop.getBody()->without_terminator()) {
        if (&bop == redOp)
          continue;
        if (preBuild && !jp->jInvOps.contains(&bop))
          continue;
        if (preUse && jp->jInvOps.contains(&bop)) {
          Value rOrig = bop.getResult(0);
          if (Value srcPtr = jp->jBufs.lookup(rOrig)) {
            std::string elemSp = scalarType(rOrig.getType());
            std::string dstVTy = vecTyStr(elemSp);
            std::string ptrTy = "!weft_kernel.pointer<" + elemSp + ">";
            TaskTerm zeroVec = newVec(
                lit(rOrig.getType().isF32() ? "0.0" : "0", elemSp), dstVTy);
            TaskTerm pOff = emitPreJOff(jp->J);
            Value ld =
                makeOp(b, loc, "task_ptr_load",
                       {srcPtr, pOff.v, preMaskVec.v, zeroVec.v},
                       {b.getIndexType()},
                       {b.getNamedAttr("ptr_type", b.getStringAttr(ptrTy)),
                        b.getNamedAttr("val_type", b.getStringAttr(dstVTy))})
                    ->getResult(0);
            TaskTerm outT{ld, dstVTy};
            for (int64_t dstS = 0; dstS < activeLanes; ++dstS)
              vMaps[dstS][rOrig] = outT;
          }
          continue;
        }
        if (auto ld = dyn_cast<memref::LoadOp>(bop)) {
          bool shared = opSharedAcrossOwners(bop);
          int64_t count = shared ? 1 : activeLanes;
          if (auto axIt = contigMemAxes.find(&bop);
              axIt != contigMemAxes.end()) {
            int64_t srcAx = axIt->second;
            std::string elemSp = scalarType(ld.getType());
            std::string srcVTy = vecTyForAx(elemSp, srcAx);
            std::string dstVTy = vecTyStr(elemSp);
            Value mem = ld.getMemref();
            int64_t rank = cast<MemRefType>(mem.getType()).getRank();
            auto hsIt = hoistedSlices.find(&bop);
            for (int64_t s = 0; s < count; ++s) {
              TaskTerm rowSl;
              if (hsIt != hoistedSlices.end()) {
                rowSl = hsIt->second.rowSlices[hsIt->second.sharedAcrossLanes ? 0 : s];
              } else {
                SmallVector<Value, 4> pfxVals;
                for (Value idx : ld.getIndices().drop_back())
                  pfxVals.push_back(getRawTerm(s, idx).v);
                rowSl = sliceViewWithVals(laneStart + s, mem, pfxVals,
                                          rank - 1, false);
              }
              Value offV = getRawTerm(s, ld.getIndices().back()).v;
              Value val =
                  makeOp(b, loc, "task_subview", {rowSl.v, offV},
                         {b.getIndexType()},
                         {b.getNamedAttr("static_extent",
                                         b.getI64IntegerAttr(W)),
                          b.getNamedAttr("slice_type",
                                         b.getStringAttr(rowSl.type)),
                          b.getNamedAttr("val_type", b.getStringAttr(srcVTy)),
                          b.getNamedAttr("admit", b.getBoolAttr(true))})
                      ->getResult(0);
              TaskTerm outT{val, srcVTy};
              if (srcAx != vecAxisId) {
                Value rsh =
                    makeOp(b, loc, "task_reshape", {val}, {b.getIndexType()},
                           {b.getNamedAttr("order",
                                           b.getDenseI64ArrayAttr({srcAx})),
                            b.getNamedAttr("in_type", b.getStringAttr(srcVTy)),
                            b.getNamedAttr("val_type",
                                           b.getStringAttr(dstVTy))})
                        ->getResult(0);
                outT = {rsh, dstVTy};
              }
              if (shared) {
                for (int64_t dstS = 0; dstS < activeLanes; ++dstS)
                  vMaps[dstS][ld.getResult()] = outT;
              } else {
                vMaps[s][ld.getResult()] = outT;
              }
            }
          } else {
            for (int64_t s = 0; s < count; ++s) {
              SmallVector<Value, 4> cVals;
              for (Value idx : ld.getIndices())
                cVals.push_back(getRawTerm(s, idx).v);
              TaskTerm outT =
                  sliceViewWithVals(laneStart + s, ld.getMemref(), cVals, -1,
                                    true, scalarType(ld.getType()));
              if (shared) {
                for (int64_t dstS = 0; dstS < activeLanes; ++dstS)
                  vMaps[dstS][ld.getResult()] = outT;
              } else {
                vMaps[s][ld.getResult()] = outT;
              }
            }
          }
          maybeStorePreJ(ld.getResult());
          continue;
        }
        if (auto st = dyn_cast<memref::StoreOp>(bop)) {
          auto &hs = hoistedSlices.at(&bop);
          TaskTerm rowSl = hs.rowSlices[0];
          const std::string &subSlTy = hs.subSlTy;
          std::string vTy = vecTyStr(scalarType(st.getValue().getType()));
          TaskTerm valVec = asVec(getForVecContext(0, st.getValue()), vTy);
          Value subSl =
              makeOp(b, loc, "task_subview", {rowSl.v, ivVec.v},
                     {b.getIndexType()},
                     {b.getNamedAttr("static_extent", b.getI64IntegerAttr(W)),
                      b.getNamedAttr("slice_type", b.getStringAttr(rowSl.type)),
                      b.getNamedAttr("val_type", b.getStringAttr(subSlTy)),
                      b.getNamedAttr("admit", b.getBoolAttr(false))})
                  ->getResult(0);
          makeOp(b, loc, "task_commit", {valVec.v, subSl}, {},
                 {b.getNamedAttr("val_type", b.getStringAttr(valVec.type)),
                  b.getNamedAttr("slice_type", b.getStringAttr(subSlTy))});
          continue;
        }
        if (auto ifOp = dyn_cast<scf::IfOp>(bop)) {
          TaskTerm condV = asVec(getForVecContext(0, ifOp.getCondition()), i1VecTy);
          TaskTerm notCondV = sel(condV, newVec(lit("false", "i1"), i1VecTy),
                                  newVec(lit("true", "i1"), i1VecTy), i1VecTy);
          for (Operation &sub : ifOp.thenBlock()->without_terminator())
            vMaps[0][sub.getResult(0)] =
                lowerVecPureOp(0, sub, false, condV);
          for (Operation &sub : ifOp.elseBlock()->without_terminator())
            vMaps[0][sub.getResult(0)] =
                lowerVecPureOp(0, sub, false, notCondV);
          std::string resElem = scalarType(ifOp.getResult(0).getType());
          if (resElem == "index")
            resElem = "si64";
          std::string resVTy = vecTyStr(resElem);
          TaskTerm tRes =
              asVec(getForVecContext(0, ifOp.thenYield().getOperand(0)), resVTy);
          TaskTerm eRes =
              asVec(getForVecContext(0, ifOp.elseYield().getOperand(0)), resVTy);
          vMaps[0][ifOp.getResult(0)] = sel(condV, tRes, eRes, resVTy);
          continue;
        }
        Value resOrig = bop.getResult(0);
        ValClass rc = getClass(resOrig);
        bool evalAsScalarBase = rc.kind != ValClass::Vec;
        bool shared = opSharedAcrossOwners(bop);
        int64_t count = shared ? 1 : activeLanes;
        for (int64_t s = 0; s < count; ++s) {
          TaskTerm outT =
              lowerVecPureOp(s, bop, evalAsScalarBase, std::nullopt);
          if (shared) {
            for (int64_t dstS = 0; dstS < activeLanes; ++dstS)
              vMaps[dstS][resOrig] = outT;
          } else {
            vMaps[s][resOrig] = outT;
          }
        }
        maybeStorePreJ(resOrig);
      }

      if (isRed && !preBuild) {
        SmallVector<Value, 16> nextVals;
        for (int64_t s = 0; s < activeLanes; ++s) {
          TaskTerm stepV = asVec(getForVecContext(s, stepTerm), redVecTy);
          TaskTerm nextV =
              bin(isAdd ? "add" : "max", vAccIters[s], stepV, redVecTy);
          nextVals.push_back(nextV.v);
        }
        makeOp(b, loc, "task_yield", nextVals, {},
               {b.getNamedAttr("val_types", b.getArrayAttr(vIterTys))});
      } else {
        makeOp(b, loc, "task_yield", {}, {},
               {b.getNamedAttr("val_types", b.getArrayAttr({}))});
      }
    }

    if (preBuild)
      return true;

    SmallVector<TaskTerm, 16> curScalars(activeLanes);
    if (isRed) {
      TaskTerm ran =
          cmp("gt", castOp(vecEnd, "si64"), castOp(lbTerm, "si64"), "i1");
      for (int64_t s = 0; s < activeLanes; ++s) {
        TaskTerm initS = lanes[laneStart + s].at(loop.getInitArgs()[0]);
        TaskTerm vFinal{vFor->getResult(s), redVecTy};
        TaskTerm redS =
            reduceOp(vFinal, isAdd ? "add" : "max", 0, redElemStr);
        TaskTerm combined =
            bin(isAdd ? "add" : "max", initS, redS, redElemStr);
        curScalars[s] = sel(ran, combined, initS, redElemStr);
      }
    }

    if (!exact) {
      SmallVector<Value> tForOps{vecEnd.v, ubTerm.v, c1.v};
      SmallVector<Attribute> tIterTys;
      SmallVector<Type> tResTys;
      if (isRed) {
        for (int64_t s = 0; s < activeLanes; ++s) {
          tForOps.push_back(curScalars[s].v);
          tIterTys.push_back(b.getStringAttr(redElemStr));
          tResTys.push_back(b.getIndexType());
        }
      }
      Operation *tFor =
          makeOp(b, loc, "task_for", tForOps, tResTys,
                 {b.getNamedAttr("iter_types", b.getArrayAttr(tIterTys))}, 1);
      Block &tBb = tFor->getRegion(0).emplaceBlock();
      Value tIv = tBb.addArgument(b.getIndexType(), loc);
      for (int64_t s = 0; s < activeLanes; ++s) {
        lanes[laneStart + s][ivOrig] = {tIv, "index"};
        if (isRed)
          lanes[laneStart + s][iterArg] = {
              tBb.addArgument(b.getIndexType(), loc), redElemStr};
      }
      OpBuilder::InsertionGuard tg(b);
      b.setInsertionPointToEnd(&tBb);
      if (failed(lowerBlock(*loop.getBody(), activeLanes, laneStart)))
        return false;
      if (tBb.empty() ||
          tBb.back().getName().getStringRef() != "weft_host.task_yield") {
        makeOp(b, loc, "task_yield", {}, {},
               {b.getNamedAttr("val_types", b.getArrayAttr({}))});
      }
      if (isRed) {
        for (int64_t s = 0; s < activeLanes; ++s)
          curScalars[s] = {tFor->getResult(s), redElemStr};
      }
    }

    if (isRed) {
      for (int64_t s = 0; s < activeLanes; ++s)
        lanes[laneStart + s][loop.getResult(0)] = curScalars[s];
    }
    return true;
  }

  LogicalResult lowerOp(Operation &op, int64_t activeLanes, int64_t laneStart,
                        const intentdsl::cpu::FoldRemainder *fringe = nullptr) {
    StringRef name = op.getName().getStringRef();
    StringRef kind = op.getName().stripDialect();
    if (kind == "end" || name == "cpu.local_buffer")
      return success();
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

      if(auto loop=dyn_cast<scf::WhileOp>(op)){
        for(int64_t l=laneStart;l<laneStart+activeLanes;++l){
          SmallVector<Value> init;SmallVector<Attribute> types;SmallVector<Type> tokens;
          for(auto v:loop.getInits()){auto t=lanes[l].at(v);init.push_back(t.v);types.push_back(b.getStringAttr(t.type));tokens.push_back(b.getIndexType());}
          auto *w=makeOp(b,loc,"task_while",init,tokens,{b.getNamedAttr("iter_types",b.getArrayAttr(types))},1);
          auto &body=w->getRegion(0).emplaceBlock();auto &src=loop.getAfter().front();
          {OpBuilder::InsertionGuard g(b);b.setInsertionPointToStart(&body);
            for(auto [i,arg]:llvm::enumerate(src.getArguments()))lanes[l][arg]={body.addArgument(b.getIndexType(),loc),cast<StringAttr>(types[i]).str()};
            if(failed(lowerBlock(src,1,l)))return failure();
          }
          for(auto [i,x]:llvm::enumerate(loop.getResults()))lanes[l][x]={w->getResult(i),cast<StringAttr>(types[i]).str()};
        }
        return success();
      }
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (!fringe && regionIsLaneUniform(op, laneStart, activeLanes)) {
          if (failed(lowerOp(op, 1, laneStart)))
            return failure();
          for (int64_t l = laneStart + 1; l < laneStart + activeLanes; ++l)
            for (Value r : loop.getResults())
              lanes[l][r] = lanes[laneStart].at(r);
          return success();
        }
        if (!fringe &&
            tryLowerVectorizedInnerLoop(loop, laneStart, activeLanes))
          return success();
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
        if (auto tight = analyzeCausalLoop(fn, loop)) {
          anyTightenedCausalLoop = true;
          bool ok = (!tight->hasBufferStore || allowBufferStoreTightening) &&
                    lanes[laneStart].count(tight->boundVal);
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
        if (useOwnerInvCache && loop == ownerInvPlan.gLoop) {
          TaskTerm oneI = idx(1);
          TaskTerm tMask = cmp("eq", oneI, oneI, "i1");
          TaskTerm off64 = castOp({iv, "index"}, "si64");
          for (Value gv : ownerInvPlan.gBoundaryVals) {
            Value gPtr = ownerInvPlan.gBufs.lookup(gv);
            std::string elemSp = scalarType(gv.getType());
            std::string ptrTy = "!weft_kernel.pointer<" + elemSp + ">";
            TaskTerm zVal =
                lit(gv.getType().isF32() ? "0.0" : "0", elemSp);
            Value ld =
                makeOp(b, loc, "task_ptr_load",
                       {gPtr, off64.v, tMask.v, zVal.v}, {b.getIndexType()},
                       {b.getNamedAttr("ptr_type", b.getStringAttr(ptrTy)),
                        b.getNamedAttr("val_type", b.getStringAttr(elemSp))})
                    ->getResult(0);
            for (int64_t l = laneStart; l < laneStart + activeLanes; ++l)
              lanes[l][gv] = {ld, elemSp};
          }
        }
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
        if (knownTrueConds.contains(branch.getCondition())) {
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
        }
        if (branch->hasAttr("cpu.window_guard")) {
          if (auto pLoop = branch->getParentOfType<scf::ForOp>()) {
            auto loC = staticIndexVal(fn, pLoop.getLowerBound());
            auto hiC = staticIndexVal(fn, pLoop.getUpperBound());
            std::optional<int64_t> winC;
            if (auto cmpOp = branch.getCondition().getDefiningOp<arith::CmpIOp>())
              winC = staticIndexVal(fn, cmpOp.getRhs());
            if (loC && hiC && winC && (*hiC - *loC) <= *winC) {
              for (Operation &inner : branch.thenBlock()->without_terminator()) {
                if (inner.getName().getStringRef() == "cpu.buffer_store") {
                  for (int64_t l = laneStart; l < laneStart + activeLanes; ++l) {
                    TaskTerm val = lanes[l].at(inner.getOperand(0));
                    TaskTerm off = castOp(lanes[l].at(inner.getOperand(2)), "si64");
                    makeOp(b, loc, "task_ptr_store",
                           {localBufs[l].v, off.v, scoreMask.v, val.v}, {},
                           {b.getNamedAttr(
                                "ptr_type",
                                b.getStringAttr("!weft_kernel.pointer<f32>")),
                            b.getNamedAttr("val_type", b.getStringAttr("f32"))});
                  }
                }
              }
              return success();
            }
          }
        }
        if (branch->hasAttr("cpu.window_branch")) {
          if (auto cmpOp = branch.getCondition().getDefiningOp<arith::CmpIOp>()) {
            if (auto subOp = cmpOp.getLhs().getDefiningOp<arith::SubIOp>()) {
              auto hiC = staticIndexVal(fn, subOp.getLhs());
              auto loC = staticIndexVal(fn, subOp.getRhs());
              auto winC = staticIndexVal(fn, cmpOp.getRhs());
              if (loC && hiC && winC && (*hiC - *loC) <= *winC) {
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
              }
            }
          }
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
          makeOp(b, loc, "task_commit", {val.v, sl.v}, {},
                 {b.getNamedAttr("val_type", b.getStringAttr(val.type)),
                  b.getNamedAttr("slice_type", b.getStringAttr(sl.type))});
        }
        return success();
      }

      bool isCommonQuotient = isa<arith::FloorDivSIOp>(op) &&
                              op.hasAttr("cpu.owner_common") &&
                              activeLanes == batch;
      bool scalarArithmetic =
          (op.getName().getDialectNamespace() == "arith" ||
           op.getName().getDialectNamespace() == "math") &&
          isMemoryEffectFree(&op) && op.getNumResults() == 1 &&
          !isa<ShapedType>(op.getResult(0).getType());
      bool emitOnce = activeLanes > 1 &&
                      (isCommonQuotient || ((op.hasAttr("cpu.owner_common") || scalarArithmetic) &&
                                            operandsUniform(op, laneStart, activeLanes)));
      int64_t count = emitOnce ? 1 : activeLanes;
      for (int64_t stepIdx = 0; stepIdx < count; ++stepIdx) {
        int64_t l = laneStart + stepIdx;
        auto val = [&](unsigned i) { return lanes[l].at(op.getOperand(i)); };
        TaskTerm res;
        if (kind == "slice_read") {
          std::string vTy = vectorType(op.getResult(0));
          res = sliceView(l, op.getOperand(0), op.getOperands().drop_front(),
                          op.getAttrOfType<IntegerAttr>("axis").getInt(), true,
                          vTy);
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
          Value base=op.getOperand(0);
          auto rank=cast<MemRefType>(base.getType()).getRank();
          TaskTerm offset=lit("0","si64");
          for(int i=0;i<rank;++i){
            auto stride=lit(std::to_string(dimOf(base,"cpu.strides",i)),"si64");
            offset=bin("add",offset,bin("mul",castOp(val(i+1),"si64"),stride,"si64"),"si64");
          }
          auto k=op.getAttrOfType<StringAttr>("kind").getValue();
          bool cas=k=="compare_exchange";
          auto zero=lit("0","si32");
          auto update=k=="load"?zero:val(rank+(cas?2:1)), compare=cas?val(rank+1):zero;
          auto *atomic=makeOp(b,loc,"task_ptr_atomic",{atomicOrigins.at(base),offset.v,lit("true","i1").v,update.v,compare.v},
                              {b.getIndexType()},{b.getNamedAttr("kind",b.getStringAttr(cas?"cas":k=="exchange"?"xchg":k)),b.getNamedAttr("ordering",op.getAttr("ordering"))});
          res={atomic->getResult(0),"si32"};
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
          std::string dstTy = isa<RankedTensorType>(op.getResult(0).getType())
                                  ? vectorType(op.getResult(0))
                                  : scalarType(op.getResult(0).getType());
          res = castOp(val(0), dstTy);
        } else if (name == "arith.extui" || name == "arith.extsi" || name=="arith.trunci" ||
                   name == "arith.uitofp" || name=="arith.shrui" || name=="arith.divui" || name=="arith.remui") {
          auto resultType=op.getResult(0).getType();
          std::string dest=isa<RankedTensorType>(resultType)?vectorType(op.getResult(0)):scalarType(resultType);
          auto unsignedTerm=[&](TaskTerm term,Type original) {
            Type el=getElementTypeOrSelf(original);
            if(el.isInteger(1)) return term;
            auto u="ui"+std::to_string(el.isIndex()?64:el.getIntOrFloatBitWidth());
            if(StringRef(term.type).starts_with("!weft_kernel.value<"))
              u="!weft_kernel.value<"+u+","+StringRef(term.type).split(',').second.str();
            return castOp(term,u);
          };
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
          auto dest = isa<RankedTensorType>(op.getResult(0).getType())
                          ? vectorType(op.getResult(0)) : scalarType(op.getResult(0).getType());
          auto in = val(0);
          res = {makeOp(b, loc, "task_cast", in.v, b.getIndexType(),
                     {b.getNamedAttr("op_kind", b.getStringAttr("bitcast")),
                      b.getNamedAttr("in_type", b.getStringAttr(in.type)),
                      b.getNamedAttr("val_type", b.getStringAttr(dest))})->getResult(0), dest};
        } else if (name=="arith.minsi" || name=="arith.maxsi") {
          auto x=val(0), y=val(1);
          auto sx=x.type=="index"?castOp(x,"si64"):x, sy=y.type=="index"?castOp(y,"si64"):y;
          res=sel(cmp(name=="arith.minsi"?"lt":"gt",sx,sy,"i1"),x,y,x.type);
        } else if (name == "arith.maxnumf" || name == "arith.maximumf" ||
                   name == "arith.minnumf" || name == "arith.minimumf") {
          res = bin(intentdsl::kir::weftMathKind(name), val(0), val(1), val(0).type);
        } else if (name == "arith.select") {
          if (knownTrueConds.contains(op.getOperand(0))) {
            res = val(1);
          } else {
            TaskTerm cT = val(0), tT = val(1), fT = val(2);
            std::string dstTy = isa<RankedTensorType>(op.getResult(0).getType())
                                    ? vectorType(op.getResult(0))
                                    : scalarType(op.getResult(0).getType());
            res = sel(cT, tT, fT, dstTy);
          }
        } else if (name == "math.exp2" && isRvv) {
          TaskTerm in = val(0);
          TaskTerm scaled =
              bin("mul", in, lit("0.693147182", "f32"), in.type);
          Value v =
              makeOp(b, loc, "task_unary", {scaled.v}, {b.getIndexType()},
                     {b.getNamedAttr("kind", b.getStringAttr("exp")),
                      b.getNamedAttr("val_type", b.getStringAttr(in.type))})
                  ->getResult(0);
          res = {v, in.type};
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
            res = cmp(pred, a, r, "i1");
          }
        } else if (auto fcmp = dyn_cast<arith::CmpFOp>(op)) {
          StringRef pred=floatPredicate(fcmp.getPredicate());
          if(pred.empty())return op.emitError("floating predicate requires arithmetic legalization");
          std::string cTy = isa<RankedTensorType>(op.getResult(0).getType())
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
          if (tok.empty())
            return op.emitError("unhandled ordered Weft instruction ") << name;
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

#include "FoldProducts.h"

LogicalResult lowerWeftOrdered(func::FuncOp fn,
                               const intentdsl::CallFacts &facts, bool rvv) {
  auto &task = fn.front().front();
  intentdsl::cpu::lowerColumnPartition(fn);
  auto &space = task.getRegion(0).front().front();
  auto privateColumns =
      space.getAttrOfType<DenseI64ArrayAttr>("cpu.private_columns");
  if (privateColumns && failed(bindWeftMemberStores(task, rvv, true)))
    return failure();
  Location loc = fn.getLoc();
  OpBuilder b(&task);

  auto abiAttr = fn->getAttrOfType<StringAttr>("kir.abi");
  auto parsedAbi = llvm::json::parse(abiAttr.getValue());
  if (!parsedAbi)
    return fn.emitError() << llvm::toString(parsedAbi.takeError());
  const auto &abi = *parsedAbi->getAsArray();

  int64_t owners = space.getAttrOfType<IntegerAttr>("cpu.owners").getInt();
  int64_t grain = space.getAttrOfType<IntegerAttr>("cpu.grain").getInt();
  auto bAttr = space.getAttrOfType<IntegerAttr>("cpu.owner_batch");
  if (!bAttr || bAttr.getInt() < 1)
    return space.emitError("missing cpu.owner_batch decision from cpu@tasked");
  auto foldTile = space.getAttrOfType<DenseI64ArrayAttr>("cpu.fold_panel");
  int64_t batch = foldTile ? foldTile[0] : bAttr.getInt();

  OrderedLowerer lowerer{fn, space, b, loc, batch};
  lowerer.isRvv = rvv;
  lowerer.lanes.resize(batch);
  {
    std::optional<TightenedLoopBound> stBound;
    space.walk([&](scf::ForOp loop) {
      auto t = analyzeCausalLoop(fn, loop);
      if (t && t->hasBufferStore)
        stBound = t;
    });
    if (stBound) {
      space.walk([&](Operation *op) {
        if (op->getName().getStringRef() != "cpu.buffer_load")
          return;
        auto ldLoop = op->getParentOfType<scf::ForOp>();
        auto ldTight = ldLoop ? analyzeCausalLoop(fn, ldLoop) : std::nullopt;
        if (!ldTight || ldTight->boundVal != stBound->boundVal ||
            ldTight->inclusive != stBound->inclusive)
          lowerer.allowBufferStoreTightening = false;
      });
    }
  }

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
    taskRanks.push_back(pointer?0:rank);
    std::string elem = view ? OrderedLowerer::carrierType(view.getElementType())
                            : OrderedLowerer::scalarType(v.getType());
    auto dir = abi[i].getAsObject()->getString("direction");
    argAliases.push_back(rank ? 0 : -1);
    argAccess.push_back(b.getStringAttr(partial          ? "readwrite"
                                        : !rank          ? "none"
                                        : dir == "Out"   ? "write"
                                        : dir == "InOut" ? "readwrite"
                                                         : "read"));
    std::string ty = elem;
    if (rank) {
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
  bool prefixContraction = space.hasAttr("cpu.prefix_contraction");
  for (Operation &op : space.getRegion(0).front())
    if (op.getName().getStringRef() == "cpu.all_finite")
      lowerer.finiteView = op.getOperand(0);
  bool guardValues = prefixContraction || bool(lowerer.finiteView);
  if (guardValues)
    shapeSyms.push_back(FlatSymbolRefAttr::get(ctx, "MIN_VALUE_TOKENS"));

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
  Operation *localBufOp = nullptr;
  for (Operation &op : srcBb) {
    if (op.getName().getStringRef() == "cpu.local_buffer") {
      localBufOp = &op;
      break;
    }
  }
  TiledTwoPassPlan tiledPlan;
  bool useTiled2D =
      lowerer.matchTiledTwoPassContraction(srcBb, localBufOp, tiledPlan);
  if (prefixContraction) {
    auto lo = useTiled2D ? staticIndexVal(fn, tiledPlan.loop1.getLowerBound()) : std::nullopt;
    if (!lo || *lo != 0 || !tiledPlan.hasCausal || tiledPlan.hasLowerBound ||
        !tiledPlan.causalInclusive ||
        tiledPlan.causalBoundVal != srcBb.getArgument(tiledPlan.innerAx) ||
        !tiledPlan.scoreEngine || !tiledPlan.valueEngine || !tiledPlan.weightRoundType ||
        tiledPlan.valueWidth != tiledPlan.DV || batch % 2 || tiledPlan.KExt % batch ||
        maxStaticIndexVal(fn, tiledPlan.loop1.getUpperBound()) != tiledPlan.KExt)
      return space.emitError("prefix contraction requires an aligned causal panel with complete value width");
    tiledPlan.prefixShape = shapeSyms.size() + 1;
    tiledPlan.minimumValueTokens = minimumValueTokens;
  }
  if (space.hasAttr("cpu.online_normalization")) {
    if (!useTiled2D || !tiledPlan.valueEngine ||
        tiledPlan.valueWidth != tiledPlan.DV)
      return space.emitError(
          "online normalization requires legal score and value contractions");
    auto lo = staticIndexVal(fn, tiledPlan.loop1.getLowerBound());
    auto hi = maxStaticIndexVal(fn, tiledPlan.loop1.getUpperBound());
    if (!lo || *lo || !hi || *hi > tiledPlan.KExt ||
        tiledPlan.KExt % tiledPlan.tokenTile)
      return space.emitError(
          "online normalization requires a bounded panel view");
    tiledPlan.online = true;
  }
  TaskTerm iotaOwn64, iotaTok64, qSlotOff, tileSlotOff;
  if (useTiled2D) {
    if (tiledPlan.hasCausal || tiledPlan.hasLowerBound)
      lowerer.anyTightenedCausalLoop = true;
    TaskTerm oneIdx = lowerer.idx(1);
    lowerer.true1 = lowerer.cmp("eq", oneIdx, oneIdx, "i1");
    lowerer.ninfS = lowerer.lit("0xFF800000", "f32");
    lowerer.zeroS = lowerer.lit("0.0", "f32");
    lowerer.oneS = lowerer.lit("1.0", "f32");
    lowerer.ln2S = lowerer.lit("0.693147182", "f32");
    lowerer.cB64 = lowerer.lit(std::to_string(batch), "si64");
    std::string vecBTy = "!weft_kernel.value<f32,[" + std::to_string(batch) +
                         "],[" + std::to_string(tiledPlan.axOwn) + "]>";
    std::string maskBTy = "!weft_kernel.value<i1,[" + std::to_string(batch) +
                          "],[" + std::to_string(tiledPlan.axOwn) + "]>";
    std::string scoreMatTy =
        "!weft_kernel.value<f32,[" + std::to_string(batch) + "," +
        std::to_string(tiledPlan.tokenTile) + "],[" +
        std::to_string(tiledPlan.axOwn) + "," +
        std::to_string(tiledPlan.axTok) + "]>";
    std::string maskMatTy =
        "!weft_kernel.value<i1,[" + std::to_string(batch) + "," +
        std::to_string(tiledPlan.tokenTile) + "],[" +
        std::to_string(tiledPlan.axOwn) + "," +
        std::to_string(tiledPlan.axTok) + "]>";
    std::string outMatTy =
        "!weft_kernel.value<f32,[" + std::to_string(batch) + "," +
        std::to_string(tiledPlan.DV) + "],[" +
        std::to_string(tiledPlan.axOwn) + "," +
        std::to_string(tiledPlan.axDV) + "]>";
    const bool needTiledOut = tiledPlan.valueWidth < tiledPlan.DV;
    lowerer.ninfV = lowerer.newVec(lowerer.ninfS, vecBTy);
    if (tiledPlan.hasCausal || tiledPlan.hasLowerBound || tiledPlan.online)
      lowerer.ninfM = lowerer.newVec(lowerer.ninfS, scoreMatTy);
    lowerer.zeroV = lowerer.newVec(lowerer.zeroS, vecBTy);
    lowerer.zeroM = lowerer.newVec(lowerer.zeroS, scoreMatTy);
    if (!needTiledOut)
      lowerer.zeroO = lowerer.newVec(lowerer.zeroS, outMatTy);
    if (tiledPlan.hasScoreBuffer && !tiledPlan.online && !tiledPlan.prefixShape) {
      lowerer.trueM = lowerer.newVec(lowerer.true1, maskMatTy);
      lowerer.trueB = lowerer.newVec(lowerer.true1, maskBTy);
    }
    std::string idxOwnTy =
        "!weft_kernel.value<index,[" + std::to_string(batch) + "],[" +
        std::to_string(tiledPlan.axOwn) + "]>";
    std::string si64OwnTy =
        "!weft_kernel.value<si64,[" + std::to_string(batch) + "],[" +
        std::to_string(tiledPlan.axOwn) + "]>";
    std::string idxTokTy =
        "!weft_kernel.value<index,[" + std::to_string(tiledPlan.tokenTile) +
        "],[" + std::to_string(tiledPlan.axTok) + "]>";
    std::string si64TokTy =
        "!weft_kernel.value<si64,[" + std::to_string(tiledPlan.tokenTile) +
        "],[" + std::to_string(tiledPlan.axTok) + "]>";
    Value ioIdx =
        makeOp(b, loc, "task_iota", {}, {b.getIndexType()},
               {b.getNamedAttr("start", b.getI64IntegerAttr(0)),
                b.getNamedAttr("end", b.getI64IntegerAttr(batch)),
                b.getNamedAttr("val_type", b.getStringAttr(idxOwnTy))})
            ->getResult(0);
    iotaOwn64 = lowerer.castOp({ioIdx, idxOwnTy}, si64OwnTy);
    Value itIdx =
        makeOp(b, loc, "task_iota", {}, {b.getIndexType()},
               {b.getNamedAttr("start", b.getI64IntegerAttr(0)),
                b.getNamedAttr("end", b.getI64IntegerAttr(tiledPlan.tokenTile)),
                b.getNamedAttr("val_type", b.getStringAttr(idxTokTy))})
            ->getResult(0);
    iotaTok64 = lowerer.castOp({itIdx, idxTokTy}, si64TokTy);
    if (tiledPlan.hasScoreBuffer && !tiledPlan.online && !tiledPlan.prefixShape) {
      int64_t allocSlots = tiledPlan.scoreSlots;
      auto loC = staticIndexVal(fn, tiledPlan.loop1.getLowerBound());
      auto hiMax = maxStaticIndexVal(fn, tiledPlan.loop1.getUpperBound());
      bool staticFit = loC && hiMax && (*hiMax - *loC) <= tiledPlan.scoreSlots;
      if (staticFit)
        allocSlots = std::max<int64_t>(tiledPlan.tokenTile, *hiMax - *loC);
      Value ptr =
          makeOp(b, loc, "task_local_alloc", {}, {b.getIndexType()},
                 {b.getNamedAttr("elements",
                                 b.getI64IntegerAttr(batch * allocSlots)),
                  b.getNamedAttr("alignment", b.getI64IntegerAttr(64)),
                  b.getNamedAttr("ptr_type",
                                 b.getStringAttr("!weft_kernel.pointer<f32>"))})
              ->getResult(0);
      lowerer.tiledScoreBuf = {ptr, "!weft_kernel.pointer<f32>"};
      qSlotOff = iotaOwn64;
      TaskTerm cT64 =
          lowerer.lit(std::to_string(tiledPlan.tokenTile), "si64");
      TaskTerm qTileOff = lowerer.bin("mul", iotaOwn64, cT64, si64OwnTy);
      std::string si64MatTy =
          "!weft_kernel.value<si64,[" + std::to_string(batch) + "," +
          std::to_string(tiledPlan.tokenTile) + "],[" +
          std::to_string(tiledPlan.axOwn) + "," +
          std::to_string(tiledPlan.axTok) + "]>";
      tileSlotOff = lowerer.bin("add", qTileOff, iotaTok64, si64MatTy);
    }
    if (needTiledOut) {
      Value outPtr =
          makeOp(b, loc, "task_local_alloc", {}, {b.getIndexType()},
                 {b.getNamedAttr("elements",
                                 b.getI64IntegerAttr(batch * tiledPlan.DV)),
                  b.getNamedAttr("alignment", b.getI64IntegerAttr(64)),
                  b.getNamedAttr("ptr_type",
                                 b.getStringAttr("!weft_kernel.pointer<f32>"))})
              ->getResult(0);
      lowerer.tiledOutBuf = {outPtr, "!weft_kernel.pointer<f32>"};
    }
  } else if (localBufOp) {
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
  if (!foldTile && !useTiled2D && !localBufOp && !privateColumns &&
      !guardValues && atomicViews.empty() && batch == 1 && axesAttr &&
      axesAttr.size() == 1 && srcBb.getNumArguments() == 1) {
    const int64_t flatW = rvv ? 8 : 16;
    const int64_t wideW = 4 * flatW;
    if (owners >= flatW) {
      BlockArgument ownerArg = srcBb.getArgument(0);
      auto vecElemOk = [](Type t) {
        return t.isF32() || t.isBF16() || t.isF16() || t.isIndex() ||
               t.isInteger(1) || t.isInteger(32) || t.isInteger(64) ||
               t.isUnsignedInteger(64);
      };
      auto pureVecOpOk = [&](Operation &bop) -> bool {
        if (bop.getNumRegions() != 0 || bop.getNumResults() != 1 ||
            isa<ShapedType>(bop.getResult(0).getType()) ||
            !vecElemOk(bop.getResult(0).getType()))
          return false;
        if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
                arith::MaxNumFOp, arith::MaximumFOp, arith::MinNumFOp,
                arith::MinimumFOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
                arith::AndIOp, arith::OrIOp, arith::XOrIOp>(bop))
          return vecElemOk(bop.getOperand(0).getType()) &&
                 vecElemOk(bop.getOperand(1).getType());
        if (isa<math::ExpOp, math::Exp2Op, math::LogOp, math::SqrtOp,
                math::RsqrtOp, arith::ExtFOp, arith::TruncFOp,
                arith::IndexCastOp, arith::SIToFPOp, arith::UIToFPOp,
                arith::FPToSIOp>(bop))
          return vecElemOk(bop.getOperand(0).getType());
        if (auto ci = dyn_cast<arith::CmpIOp>(bop)) {
          auto p = ci.getPredicate();
          return vecElemOk(ci.getLhs().getType()) &&
                 (p == arith::CmpIPredicate::eq ||
                  p == arith::CmpIPredicate::ne ||
                  p == arith::CmpIPredicate::slt ||
                  p == arith::CmpIPredicate::sle ||
                  p == arith::CmpIPredicate::sgt ||
                  p == arith::CmpIPredicate::sge ||
                  p == arith::CmpIPredicate::ult ||
                  p == arith::CmpIPredicate::ule ||
                  p == arith::CmpIPredicate::ugt ||
                  p == arith::CmpIPredicate::uge);
        }
        if (auto cf = dyn_cast<arith::CmpFOp>(bop))
          return vecElemOk(cf.getLhs().getType()) &&
                 !floatPredicate(cf.getPredicate()).empty();
        if (auto selOp = dyn_cast<arith::SelectOp>(bop))
          return selOp.getCondition().getType().isInteger(1) &&
                 vecElemOk(selOp.getTrueValue().getType());
        return false;
      };

      bool flatOk = true;
      int64_t vecAxisId = -1;
      bool needsIvIota = false;
      llvm::DenseSet<Value> depOwner{ownerArg};
      llvm::SmallPtrSet<Value, 4> writtenViews, readViews, seenStoreViews;
      SmallVector<Operation *, 8> contigMemOps;

      for (Operation &bop : srcBb.without_terminator()) {
        if (auto ld = dyn_cast<memref::LoadOp>(bop)) {
          Value mem = ld.getMemref();
          if (!isa<BlockArgument>(mem) || seenStoreViews.contains(mem)) {
            flatOk = false;
            break;
          }
          readViews.insert(mem);
          bool anyIv = llvm::any_of(
              ld.getIndices(), [&](Value v) { return depOwner.contains(v); });
          if (!anyIv)
            continue;
          int64_t rank = cast<MemRefType>(mem.getType()).getRank();
          if (rank != 1 || ld.getIndices().size() != 1 ||
              ld.getIndices()[0] != ownerArg ||
              lowerer.dimOf(mem, "cpu.strides", 0) != 1 ||
              lowerer.dimOf(mem, "cpu.shape", 0) < flatW ||
              !vecElemOk(ld.getResult().getType())) {
            flatOk = false;
            break;
          }
          int64_t ax = lowerer.axesMap.at(mem)[0];
          if (vecAxisId < 0)
            vecAxisId = ax;
          else if (vecAxisId != ax) {
            flatOk = false;
            break;
          }
          contigMemOps.push_back(&bop);
          depOwner.insert(ld.getResult());
          continue;
        }
        if (auto st = dyn_cast<memref::StoreOp>(bop)) {
          Value mem = st.getMemref();
          if (!isa<BlockArgument>(mem)) {
            flatOk = false;
            break;
          }
          int64_t rank = cast<MemRefType>(mem.getType()).getRank();
          if (rank != 1 || st.getIndices().size() != 1 ||
              st.getIndices()[0] != ownerArg ||
              lowerer.dimOf(mem, "cpu.strides", 0) != 1 ||
              lowerer.dimOf(mem, "cpu.shape", 0) < flatW ||
              !vecElemOk(st.getValue().getType())) {
            flatOk = false;
            break;
          }
          int64_t ax = lowerer.axesMap.at(mem)[0];
          if (vecAxisId < 0)
            vecAxisId = ax;
          else if (vecAxisId != ax) {
            flatOk = false;
            break;
          }
          writtenViews.insert(mem);
          seenStoreViews.insert(mem);
          contigMemOps.push_back(&bop);
          continue;
        }
        if (isa<memref::DimOp, arith::ConstantOp, arith::ConstantIndexOp>(bop))
          continue;
        if (bop.getNumRegions() != 0) {
          flatOk = false;
          break;
        }
        bool anyIv = llvm::any_of(
            bop.getOperands(), [&](Value v) { return depOwner.contains(v); });
        if (!anyIv) {
          if (!isMemoryEffectFree(&bop) || bop.getNumResults() != 1 ||
              isa<ShapedType>(bop.getResult(0).getType())) {
            flatOk = false;
            break;
          }
          continue;
        }
        if (!pureVecOpOk(bop)) {
          flatOk = false;
          break;
        }
        if (llvm::is_contained(bop.getOperands(), ownerArg))
          needsIvIota = true;
        depOwner.insert(bop.getResult(0));
      }

      auto aliasGroupOf = [&](Value v) -> std::optional<int64_t> {
        auto ba = dyn_cast<BlockArgument>(v);
        if (!ba || ba.getArgNumber() >= facts.arguments.size())
          return std::nullopt;
        if (auto *obj = facts.arguments[ba.getArgNumber()].getAsObject())
          if (auto ag = obj->getInteger("alias_group"))
            return *ag;
        return std::nullopt;
      };
      for (Value wv : writtenViews) {
        auto wag = aliasGroupOf(wv);
        for (Value rv : readViews) {
          if (wv == rv)
            continue;
          auto rag = aliasGroupOf(rv);
          if (wag && rag && *wag == *rag)
            flatOk = false;
        }
      }

      if (flatOk && !writtenViews.empty() && !contigMemOps.empty() &&
          vecAxisId >= 0) {
        // Hoist owner-invariant scalar operations once before the SIMD loops.
        for (Operation &bop : srcBb.without_terminator()) {
          bool dep = isa<memref::StoreOp>(bop) ||
                     (bop.getNumResults() == 1 &&
                      depOwner.contains(bop.getResult(0)));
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
            bool dep = isa<memref::StoreOp>(bop) ||
                       (bop.getNumResults() == 1 &&
                        depOwner.contains(bop.getResult(0)));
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

  if (!foldTile && !useTiled2D && !localBufOp && !usedFlat1DSimd &&
      !privateColumns && lowerer.analyzeOwnerInvPlan(srcBb, facts)) {
    auto &plan = lowerer.ownerInvPlan;
    for (Value gv : plan.gBoundaryVals) {
      std::string elemSp = OrderedLowerer::scalarType(gv.getType());
      std::string ptrTy = "!weft_kernel.pointer<" + elemSp + ">";
      plan.gBufs[gv] =
          makeOp(b, loc, "task_local_alloc", {}, {b.getIndexType()},
                 {b.getNamedAttr("elements", b.getI64IntegerAttr(plan.G)),
                  b.getNamedAttr("alignment", b.getI64IntegerAttr(64)),
                  b.getNamedAttr("ptr_type", b.getStringAttr(ptrTy))})
              ->getResult(0);
    }
    for (auto &kv : plan.jPlans) {
      auto &jp = kv.second;
      for (Value jv : jp.jBoundaryVals) {
        std::string elemSp = OrderedLowerer::scalarType(jv.getType());
        std::string ptrTy = "!weft_kernel.pointer<" + elemSp + ">";
        jp.jBufs[jv] =
            makeOp(b, loc, "task_local_alloc", {}, {b.getIndexType()},
                   {b.getNamedAttr("elements",
                                   b.getI64IntegerAttr(plan.G * jp.J)),
                    b.getNamedAttr("alignment", b.getI64IntegerAttr(64)),
                    b.getNamedAttr("ptr_type", b.getStringAttr(ptrTy))})
                ->getResult(0);
      }
    }
    auto savedLane0 = lowerer.lanes[0];
    for (Operation *topOp : plan.topInvOps) {
      if (failed(lowerer.lowerOp(*topOp, 1, 0)))
        return failure();
    }
    TaskTerm c0 = lowerer.idx(0), c1 = lowerer.idx(1);
    TaskTerm hasOwners =
        lowerer.cmp("lt", lowerer.castOp({scalarLo, "index"}, "si64"),
                    lowerer.castOp({symHI, "index"}, "si64"), "i1");
    TaskTerm preGUb =
        lowerer.sel(hasOwners, lowerer.idx(plan.G), c0, "index");
    Operation *preGFor =
        makeOp(b, loc, "task_for", {c0.v, preGUb.v, c1.v}, {},
               {b.getNamedAttr("iter_types", b.getArrayAttr({}))}, 1);
    {
      Block &preGBb = preGFor->getRegion(0).emplaceBlock();
      Value preGIv = preGBb.addArgument(b.getIndexType(), loc);
      OpBuilder::InsertionGuard pg(b);
      b.setInsertionPointToEnd(&preGBb);
      lowerer.lanes[0][plan.gLoop.getInductionVar()] = {preGIv, "index"};
      lowerer.inOwnerInvPrecompute = true;
      if (failed(lowerer.lowerBlock(*plan.gLoop.getBody(), 1, 0)))
        return failure();
      lowerer.inOwnerInvPrecompute = false;
      TaskTerm tMask = lowerer.cmp("eq", c1, c1, "i1");
      TaskTerm off64 = lowerer.castOp({preGIv, "index"}, "si64");
      for (Value gv : plan.gBoundaryVals) {
        Value gPtr = plan.gBufs.lookup(gv);
        std::string elemSp = OrderedLowerer::scalarType(gv.getType());
        std::string ptrTy = "!weft_kernel.pointer<" + elemSp + ">";
        TaskTerm gVal = lowerer.lanes[0].at(gv);
        makeOp(b, loc, "task_ptr_store",
               {gPtr, off64.v, tMask.v, gVal.v}, {},
               {b.getNamedAttr("ptr_type", b.getStringAttr(ptrTy)),
                b.getNamedAttr("val_type", b.getStringAttr(elemSp))});
      }
      makeOp(b, loc, "task_yield", {}, {},
             {b.getNamedAttr("val_types", b.getArrayAttr({}))});
    }
    lowerer.lanes[0] = std::move(savedLane0);
    lowerer.useOwnerInvCache = true;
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
    int64_t radixExt = (pos == 0 && batch > 1) ? (fullExt / batch) : fullExt;
    TaskTerm d = lowerer.lit(std::to_string(radixExt), "ui64");
    TaskTerm rem =
        lowerer.castOp(lowerer.bin("mod", cursor, d, "ui64"), "index");
    cursor = lowerer.bin("div", cursor, d, "ui64");
    TaskTerm baseCoord =
        (pos == 0 && batch > 1) ? lowerer.bin("mul", rem, stepTerm, "index")
                                : rem;
    for (int64_t l = 0; l < batch; ++l) {
      TaskTerm laneCoord = (pos == 0 && batch > 1 && l > 0)
                               ? lowerer.bin("add", baseCoord, lowerer.idx(l),
                                             "index")
                               : baseCoord;
      lowerer.lanes[l][srcBb.getArgument(ax)] = laneCoord;
    }
  }

  LogicalResult bodyStatus =
      foldTile ? lowerFoldProducts(lowerer, srcBb, foldTile[1], facts)
      : useTiled2D
          ? lowerer.lowerTiledTwoPassBody(srcBb, tiledPlan, iotaOwn64,
                                          iotaTok64, qSlotOff, tileSlotOff)
          : lowerer.lowerBlock(srcBb, batch, 0);
  if (failed(bodyStatus))
    return failure();
  makeOp(b, loc, "task_yield", {}, {},
         {b.getNamedAttr("val_types", b.getArrayAttr({}))});
  b.setInsertionPointToEnd(&tkBb);
  makeOp(b, loc, "end");
  intentdsl::wefthost::fixWeftTaskBlockArgTypes(prog->getRegion(0));

  int64_t targetCausalGrain =
      std::max<int64_t>((owners >= 2048 ? 64 : 16), batch);
  int64_t flatTargetGrain = int64_t(
      llvm::bit_floor(uint64_t(std::max<int64_t>(grain, owners / 8))));
  int64_t hostGrain =
      usedFlat1DSimd
          ? std::max<int64_t>(grain, std::min<int64_t>(65536, flatTargetGrain))
          : ((!useTiled2D && lowerer.anyTightenedCausalLoop &&
              grain > targetCausalGrain && grain % targetCausalGrain == 0)
                 ? targetCausalGrain
                 : grain);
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

  auto hConst = [&](int64_t v) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, v);
  };
  Value z0 = hConst(0), c1 = hConst(1);
  Value countVal = hConst(owners), tileVal = hConst(hostGrain);
  bool dynamic = lowerer.anyTightenedCausalLoop;
  Value chunksVal =
      dynamic ? hConst((owners + hostGrain - 1) / hostGrain) : Value{};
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
  Operation *pOwners = makeOp(b, loc, "host_omp_for", ompOps, {}, ompAttrs, 1);
  if (managed)
    makeOp(b, loc, "host_collect_task_status");

  Block &pBb = pOwners->getRegion(0).emplaceBlock();
  Value loopIv = pBb.addArgument(b.getIndexType(), loc);
  b.setInsertionPointToEnd(&pBb);
  makeOp(b, loc, "end");
  b.setInsertionPoint(pBb.getTerminator());

  Value loBase = dynamic ? b.create<arith::MulIOp>(loc, loopIv, tileVal) : loopIv;
  Value loVal = makeOp(b, loc, "host_def_i64", {loBase}, {b.getIndexType()},
                       {b.getNamedAttr("is_mut", b.getBoolAttr(false))})
                    ->getResult(0);
  Value hiBase = b.create<arith::MinSIOp>(
      loc, countVal, b.create<arith::AddIOp>(loc, loBase, tileVal));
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
  // Without a packed value panel, retain the complete token reduction.
  if (guardValues) {
    auto slot = lowerer.finiteView
                    ? cast<BlockArgument>(lowerer.finiteView).getArgNumber()
                    : cast<BlockArgument>(tiledPlan.vMem).getArgNumber();
    auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "cpu.shape");
    callAttrs.push_back(
        b.getNamedAttr("finite_slot", b.getI64IntegerAttr(slot)));
    callOps.push_back(hConst(dims[dims.size() - 2]));
  }
  for (auto [sIdx, dIdx] : stridedArgIndices)
    callOps.push_back(slotStrideArgs[sIdx][dIdx]);
  makeOp(b, loc, "host_call_owner_task", callOps, {}, callAttrs);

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
  SmallVector<Operation *> toErase;
  for (Operation &op : fn.front())
    if (&op != prog && op.getName().getStringRef() != "func.return")
      toErase.push_back(&op);
  for (Operation *op : llvm::reverse(toErase))
    op->erase();
  return success();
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

  bool badAddr = m.walk([&](Operation *op) {
                    if (op->getName().getStringRef() != "weft_host.address")
                      return WalkResult::advance();
                    auto bits = op->getAttrOfType<IntegerAttr>("index_bits");
                    if (!bits || (bits.getInt() != 32 && bits.getInt() != 64)) {
                      op->emitError(
                          "weft_host.address requires i32 or i64 index_bits");
                      return WalkResult::interrupt();
                    }
                    if (bits.getInt() == 32 && !canNarrowWeftAddress(*op)) {
                      op->emitError("32-bit Weft ordered address lacks a "
                                    "proven signed i32 range");
                      return WalkResult::interrupt();
                    }
                    return WalkResult::advance();
                  }).wasInterrupted();
  if (badAddr)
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
