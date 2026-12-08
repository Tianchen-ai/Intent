#include "intentdsl/levels/execution/cpu/ir/TiledContraction.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "intentdsl/levels/execution/cpu/ir/OrderedValue.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerTraversal.h"
#include "intentdsl/levels/execution/cpu/ir/RepeatedScore.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

namespace intentdsl::cpu {
using namespace mlir;

namespace {
bool isNegInfFloatConst(Value v) {
  auto cst = v ? v.getDefiningOp<arith::ConstantOp>() : arith::ConstantOp();
  auto fa = cst ? dyn_cast<FloatAttr>(cst.getValue()) : FloatAttr();
  return fa && fa.getValue().isNegInfinity();
}

bool isZeroFloatConstVal(Value v) {
  auto cst = v ? v.getDefiningOp<arith::ConstantOp>() : arith::ConstantOp();
  auto fa = cst ? dyn_cast<FloatAttr>(cst.getValue()) : FloatAttr();
  return fa && fa.getValue().isZero();
}

bool isOneFloatConstVal(Value v) {
  auto cst = v ? v.getDefiningOp<arith::ConstantOp>() : arith::ConstantOp();
  auto fa = cst ? dyn_cast<FloatAttr>(cst.getValue()) : FloatAttr();
  return fa && fa.getValue().isExactlyValue(1.0);
}
} // namespace

static std::optional<FoldProductsPanelPlan>
panelOperands(kir::FoldProducts base) {
  FoldProductsPanelPlan out;
  out.base = std::move(base);
  for (Operation *prodOp : out.base.products) {
    Operation *mul = prodOp->getOperand(0).getDefiningOp();
    if (!mul || mul->getNumOperands() != 2)
      return std::nullopt;
    Operation *r0 = mul->getOperand(0).getDefiningOp()
                        ? mul->getOperand(0).getDefiningOp()->getOperand(0).getDefiningOp()
                        : nullptr;
    Operation *r1 = mul->getOperand(1).getDefiningOp()
                        ? mul->getOperand(1).getDefiningOp()->getOperand(0).getDefiningOp()
                        : nullptr;
    if (!r0 || !r1 || r0->getNumOperands() < 2 || r1->getNumOperands() < 2)
      return std::nullopt;
    bool secondIsOwner = r1->getOperands().back() == out.base.owner;
    FoldProductScoreTerm st;
    st.productOp = prodOp;
    st.ownerRead = secondIsOwner ? r1 : r0;
    st.stepRead = secondIsOwner ? r0 : r1;
    st.ownerIsFirst = !secondIsOwner;
    out.scores.push_back(st);
  }
  for (Value y : out.base.loop.getBody()->getTerminator()->getOperands()) {
    auto add = y.getDefiningOp<arith::AddFOp>();
    auto mul = add ? add.getRhs().getDefiningOp<arith::MulFOp>() : arith::MulFOp();
    if (!mul)
      return std::nullopt;
    Operation *vExt = mul.getLhs().getDefiningOp();
    Operation *vRead = vExt && vExt->getNumOperands() >= 1
                           ? vExt->getOperand(0).getDefiningOp()
                           : nullptr;
    Operation *splat = mul.getRhs().getDefiningOp();
    Operation *wExt = splat && splat->getNumOperands() >= 1
                          ? splat->getOperand(0).getDefiningOp()
                          : nullptr;
    auto widen = dyn_cast_or_null<arith::ExtFOp>(wExt);
    if (!vRead || !widen || !widen.getIn().getDefiningOp<arith::TruncFOp>())
      return std::nullopt;
    FoldProductAccumTerm at;
    at.addOp = add;
    at.weightHalf = widen.getIn();
    at.valueRead = vRead;
    out.accumulators.push_back(at);
  }
  return out;
}

std::optional<FoldProductsPanelPlan> readFoldProductPanels(Operation &space) {
  Block &body = space.getRegion(0).front();
  for (auto loop : body.getOps<scf::ForOp>()) {
    auto desc = loop->getAttrOfType<DictionaryAttr>("cpu.product_panel");
    if (!desc)
      continue;
    kir::FoldProducts base{};
    base.loop = loop;
    base.owner = body.getArguments().back();
    base.steps = desc.getAs<IntegerAttr>("steps").getInt();
    base.depth = desc.getAs<IntegerAttr>("depth").getInt();
    base.prefix = bool(desc.get("prefix"));
    base.monotoneBound = bool(desc.get("monotone"));
    base.nativeBf16 = desc.getAs<TypeAttr>("element").getValue().isBF16();
    for (Operation &op : body)
      if (op.hasAttr("cpu.panel_bound"))
        base.boundOps.push_back(&op);
    for (Operation &op : *loop.getBody())
      if (op.hasAttr("cpu.score_slot"))
        base.products.push_back(&op);
    if (base.products.empty())
      return std::nullopt;
    llvm::sort(base.products, [](Operation *a, Operation *b) {
      return a->getAttrOfType<IntegerAttr>("cpu.score_slot").getInt() <
             b->getAttrOfType<IntegerAttr>("cpu.score_slot").getInt();
    });
    return panelOperands(std::move(base));
  }
  return std::nullopt;
}

bool matchTiledTwoPassContraction(
    func::FuncOp fn, Operation &space, int64_t batch, bool isRvv,
    Operation *localBufOp, SharedTiledTwoPassPlan &plan,
    const compilerinfra::NumericalOptions &numerical,
    const llvm::DenseMap<Value, SmallVector<int64_t>> *axesMap,
    StringRef disallowWriteAttr) {
  plan = SharedTiledTwoPassPlan{};
  if (batch < 2)
    return false;
  auto geometry = space.getAttrOfType<DictionaryAttr>("cpu.vector_panel");
  if (!geometry)
    return false;
  auto ttAttr = geometry.getAs<IntegerAttr>("token_tile");
  auto vwAttr = geometry.getAs<IntegerAttr>("value_width");
  if (!ttAttr || !vwAttr)
    return false;
  plan.tokenTile = ttAttr.getInt();
  plan.valueWidth = vwAttr.getInt();
  auto innerAttr = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  auto axesAttr = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!innerAttr || !axesAttr)
    return false;
  auto radices = ownerRadices(space);
  int64_t innerAx = innerAttr.getInt();
  if (radices.empty() || int64_t(radices[0]) != innerAx)
    return false;
  int64_t fullOwnExt =
      dimOfCpuView(fn, space.getOperand(innerAx), "cpu.shape", axesAttr[innerAx]);
  if (fullOwnExt < batch || fullOwnExt % batch != 0)
    return false;
  plan.innerAx = innerAx;
  Block &srcBb = space.getRegion(0).front();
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

  // Find the peak reduction and the consuming mass/value accumulation.
  // Other loops before or after this pair are lowered in source order.
  scf::ForOp loop1;
  Operation *stage2 = nullptr;
  for (auto candidate : srcBb.getOps<scf::ForOp>()) {
    if (!candidate->hasAttr("kir.reassociate") || candidate.getNumResults() != 1 ||
        !isNegInfFloatConst(candidate.getInitArgs()[0]) ||
        staticCpuIndexVal(fn, candidate.getStep()) != 1 ||
        !isTopCommon(isTopCommon, candidate.getLowerBound()) ||
        !isTopCommon(isTopCommon, candidate.getUpperBound()))
      continue;
    for (Operation *user : candidate.getResult(0).getUsers()) {
      auto *consumer = srcBb.findAncestorOpInBlock(*user);
      if (!consumer || consumer->getNumResults() != 2 ||
          consumer->getResult(0).getType() != candidate.getResult(0).getType() ||
          !(isa<scf::ForOp>(consumer) || consumer->hasAttr("cpu.window_branch")))
        continue;
      if (stage2 && (stage2 != consumer || loop1 != candidate))
        return false;
      loop1 = candidate;
      stage2 = consumer;
    }
  }
  if (!loop1)
    return false;
  plan.loop1 = loop1;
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
    auto replaceableFold = [](scf::YieldOp yield) -> scf::ForOp {
      auto fold = returnedScoreFold(yield);
      if (!fold)
        return {};
      for (Operation &op : yield->getBlock()->without_terminator())
        if (&op != fold && (!op.use_empty() || !isPure(&op)))
          return {};
      return fold;
    };
    plan.replayLoop = replaceableFold(wb.thenYield());
    plan.recomputeLoop = replaceableFold(wb.elseYield());
    if (!plan.replayLoop || !plan.recomputeLoop)
      return false;
  } else {
    return false;
  }
  // Both emitters implement FP32 panel arithmetic, including widened half
  // inputs. An explicitly narrow or FP64 carry takes the source-order path.
  auto acc = dyn_cast<RankedTensorType>(stage2->getResult(1).getType());
  if (!acc || !acc.getElementType().isF32() ||
      stage2->getResult(0).getType() != acc.getElementType())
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
                              Value &offOut, bool &offIsSubOut, bool &inclOut,
                              Operation *&defOpOut) -> bool {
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
      if (subOp.getLhs() == innerArg && isTopCommon(isTopCommon, subOp.getRhs())) {
        baseOut = innerArg;
        offOut = subOp.getRhs();
        offIsSubOut = true;
        defOpOut = subOp.getOperation();
        return true;
      }
    } else if (auto addOp = loVal.getDefiningOp<arith::AddIOp>()) {
      if (addOp.getLhs() == innerArg && isTopCommon(isTopCommon, addOp.getRhs())) {
        baseOut = innerArg;
        offOut = addOp.getRhs();
        offIsSubOut = false;
        defOpOut = addOp.getOperation();
        return true;
      }
      if (addOp.getRhs() == innerArg && isTopCommon(isTopCommon, addOp.getLhs())) {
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
          bool &hasLoOut, Value &loBaseOut, Value &loOffOut, bool &loIsSubOut,
          bool &loInclOut, Operation *&loDefOut, bool &trueInWindow) -> bool {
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
    if (extractLowerCond(cond, iv, loBaseOut, loOffOut, loIsSubOut, loInclOut,
                         loDefOut)) {
      hasLoOut = true;
      return true;
    }
    if (auto andOp = cond.getDefiningOp<arith::AndIOp>()) {
      if (extractUpperCond(andOp.getLhs(), iv, bndOut, inclOut) &&
          extractLowerCond(andOp.getRhs(), iv, loBaseOut, loOffOut, loIsSubOut,
                           loInclOut, loDefOut)) {
        hasUpOut = true;
        hasLoOut = true;
        return true;
      }
      if (extractUpperCond(andOp.getRhs(), iv, bndOut, inclOut) &&
          extractLowerCond(andOp.getLhs(), iv, loBaseOut, loOffOut, loIsSubOut,
                           loInclOut, loDefOut)) {
        hasUpOut = true;
        hasLoOut = true;
        return true;
      }
    }
    return false;
  };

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
    if (!extractWindowCond(selOp.getCondition(), iv1, hasUp, bnd, incl, hasLo,
                           loBase, loOff, loSub, loIncl, loDef, inTrue))
      return false;
    Value outVal = inTrue ? selOp.getFalseValue() : selOp.getTrueValue();
    if (!isNegInfFloatConst(outVal))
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
    if (!extractWindowCond(ifOp.getCondition(), iv1, hasUp, bnd, incl, hasLo,
                           loBase, loOff, loSub, loIncl, loDef, inTrue))
      return false;
    Value tVal = ifOp.thenYield().getOperand(0);
    Value eVal = ifOp.elseYield().getOperand(0);
    Value outVal = inTrue ? eVal : tVal;
    if (!isNegInfFloatConst(outVal))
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
  plan.fusedScore =
      compilerinfra::hasFastMath(dotMul, arith::FastMathFlags::contract) &&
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
      dimOfCpuView(fn, plan.qMem, "cpu.strides", plan.qVecMemAx) != 1)
    return false;
  plan.D = dimOfCpuView(fn, plan.qMem, "cpu.shape", plan.qVecMemAx);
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
  if (dimOfCpuView(fn, plan.qMem, "cpu.shape", plan.qOwnMemAx) < batch)
    return false;
  if (axesMap) {
    plan.axOwn = axesMap->at(plan.qMem)[plan.qOwnMemAx];
    plan.axD = axesMap->at(plan.qMem)[plan.qVecMemAx];
  }

  auto matchKeyDot = [&](Value kVal, scf::ForOp parentLoop,
                         bool recordPlan) -> bool {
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
        dimOfCpuView(fn, kMem, "cpu.strides", kVecAx) != 1 ||
        dimOfCpuView(fn, kMem, "cpu.shape", kVecAx) != plan.D ||
        (axesMap && axesMap->at(kMem)[kVecAx] != plan.axD))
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
    int64_t kExt = dimOfCpuView(fn, kMem, "cpu.shape", tokPos);
    if (kExt < plan.tokenTile)
      return false;
    int64_t axTok = axesMap ? axesMap->at(kMem)[tokPos] : -1;
    if (axesMap && (axTok == plan.axOwn || axTok == plan.axD))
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
    if (auto ssAttr = geometry.getAs<IntegerAttr>("score_slots"))
      plan.scoreSlots = ssAttr.getInt();
    if (!plan.scoreSlots)
      if (auto elAttr = localBufOp->getAttrOfType<IntegerAttr>("elements"))
        plan.scoreSlots = elAttr.getInt();
    if (plan.scoreSlots < plan.tokenTile ||
        plan.scoreSlots % plan.tokenTile != 0)
      return false;
  } else if (bufStores != 0) {
    return false;
  }

  auto matchPass2 = [&](scf::ForOp lp2, bool expectBufLoad,
                        bool recordV) -> bool {
    if (!lp2 || !lp2->hasAttr("kir.reassociate") ||
        staticCpuIndexVal(fn, lp2.getStep()) != 1 || lp2.getNumResults() != 2)
      return false;
    auto lo1 = staticCpuIndexVal(fn, loop1.getLowerBound());
    auto lo2 = staticCpuIndexVal(fn, lp2.getLowerBound());
    if (lp2.getLowerBound() != loop1.getLowerBound() &&
        (!lo1 || !lo2 || *lo1 != *lo2))
      return false;
    auto up1 = staticCpuIndexVal(fn, loop1.getUpperBound());
    auto up2 = staticCpuIndexVal(fn, lp2.getUpperBound());
    if (lp2.getUpperBound() != loop1.getUpperBound() &&
        (!up1 || !up2 || *up1 != *up2))
      return false;
    if (!isZeroFloatConstVal(lp2.getInitArgs()[0]))
      return false;
    Operation *initSplat = lp2.getInitArgs()[1].getDefiningOp();
    if (!initSplat || initSplat->getName().stripDialect() != "lane_splat" ||
        !isZeroFloatConstVal(initSplat->getOperand(0)))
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
        if (!isZeroFloatConstVal(zVal))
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
        if (!isZeroFloatConstVal(zVal))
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
    bool flushOutput =
        compilerinfra::allowsOutputSubnormalFlush(expOp, numerical);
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

    auto accAdd = y2.getOperand(1).getDefiningOp<arith::AddFOp>();
    if (!accAdd)
      return false;
    if (auto engine = accAdd->getAttrOfType<StringAttr>("cpu.pv_engine"))
      plan.valueEngine = engine;
    Value termVec = accAdd.getLhs() == iterAcc
                        ? accAdd.getRhs()
                        : (accAdd.getRhs() == iterAcc ? accAdd.getLhs()
                                                       : Value{});
    auto vMul =
        termVec ? termVec.getDefiningOp<arith::MulFOp>() : arith::MulFOp();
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
    auto required =
        arith::FastMathFlags::contract | arith::FastMathFlags::reassoc;
    auto flags = accAdd.getFastmath() & required;
    if (!arith::bitEnumContainsAll(vMul.getFastmath(),
                                   arith::FastMathFlags::contract))
      flags = flags & arith::FastMathFlags::reassoc;
    if (isRvv && !arith::bitEnumContainsAll(flags, required))
      return false;
    if (recordV)
      plan.accumulatorFlags =
          arith::FastMathFlagsAttr::get(fn.getContext(), flags);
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
        dimOfCpuView(fn, vMem, "cpu.strides", vVecAx) != 1)
      return false;
    int64_t dv = dimOfCpuView(fn, vMem, "cpu.shape", vVecAx);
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
    if (vTokPos < 0 || dimOfCpuView(fn, vMem, "cpu.shape", vTokPos) != plan.KExt ||
        (axesMap && axesMap->at(vMem)[vTokPos] != plan.axTok))
      return false;
    int64_t axDV = axesMap ? axesMap->at(vMem)[vVecAx] : -1;
    if (axesMap && (axDV == plan.axOwn || axDV == plan.axTok))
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
      if (n != "cpu.buffer_load" && sn != "slice_read" && sn != "lane_splat" &&
          sn != "lane_sum" && !isMemoryEffectFree(&op))
        return false;
    }
    return true;
  };

  if (plan.replayLoop && !matchPass2(plan.replayLoop, true, true))
    return false;
  if (plan.recomputeLoop &&
      !matchPass2(plan.recomputeLoop, false, !plan.replayLoop))
    return false;

  if (!plan.stage2AccRes.hasOneUse())
    return false;
  Operation *accUser = *plan.stage2AccRes.getUsers().begin();
  Value pubVal = plan.stage2AccRes;
  if (auto mulOp = dyn_cast<arith::MulFOp>(accUser)) {
    if (mulOp->getBlock() != &srcBb || !mulOp.getResult().hasOneUse())
      return false;
    Value other =
        mulOp.getLhs() == plan.stage2AccRes ? mulOp.getRhs() : mulOp.getLhs();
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
      return d && isOneFloatConstVal(d.getLhs()) &&
             d.getRhs() == plan.stage2MassRes;
    };
    auto matchMassZeroCond = [&](Value cond, bool &trueWhenZero,
                                 Operation *&cmpOpOut) -> bool {
      auto cmpM = cond.getDefiningOp<arith::CmpFOp>();
      if (!cmpM || cmpM->getBlock() != &srcBb)
        return false;
      Value l = cmpM.getLhs(), r = cmpM.getRhs();
      bool massLhs = (l == plan.stage2MassRes && isZeroFloatConstVal(r));
      bool massRhs = (r == plan.stage2MassRes && isZeroFloatConstVal(l));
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
      if (isZeroFloatConstVal(tVal) && matchRecip(eVal)) {
        if (isMassGuard && !massCondZero)
          return false;
        plan.invIfOrSelOp = ifInv.getOperation();
        plan.invCondVal = ifInv.getCondition();
        plan.invZeroWhenTrue = true;
        plan.invMassZeroGuard = isMassGuard;
        plan.invMassCmpOp = massCmp;
      } else if (matchRecip(tVal) && isZeroFloatConstVal(eVal)) {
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
      if (isZeroFloatConstVal(selInv.getTrueValue()) &&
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
                 isZeroFloatConstVal(selInv.getFalseValue())) {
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
  if (!accUser || accUser->getBlock() != &srcBb ||
      accUser->getName().stripDialect() != "slice_write" ||
      accUser->getOperand(0) != pubVal ||
      (!disallowWriteAttr.empty() && !isRvv &&
       accUser->hasAttr(disallowWriteAttr)))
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
      dimOfCpuView(fn, plan.yMem, "cpu.strides", plan.yVecMemAx) != 1 ||
      dimOfCpuView(fn, plan.yMem, "cpu.shape", plan.yVecMemAx) != plan.DV ||
      (axesMap && axesMap->at(plan.yMem)[plan.yVecMemAx] != plan.axDV))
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
  if (yOwnPos < 0 || dimOfCpuView(fn, plan.yMem, "cpu.shape", yOwnPos) < batch ||
      (axesMap && axesMap->at(plan.yMem)[yOwnPos] != plan.axOwn))
    return false;
  plan.yOwnMemAx = yOwnPos;
  return true;
}

ProjectionOperands readProjectionOperands(Operation &space) {
  ProjectionOperands result;
  auto shape = space.getAttrOfType<DenseI64ArrayAttr>("cpu.score_shape");
  if (!shape || shape.size() != 2)
    return result;
  Operation *q = nullptr, *k = nullptr, *score = nullptr, *v = nullptr,
            *update = nullptr, *splat = nullptr;
  space.walk([&](Operation *op) {
    if (op->hasAttr("cpu.query_panel")) q = op;
    if (op->hasAttr("cpu.key_panel")) k = op;
    if (op->hasAttr("cpu.score_product")) score = op;
    if (op->hasAttr("cpu.value_panel")) v = op;
    if (op->hasAttr("cpu.value_update")) update = op;
    if (op->hasAttr("cpu.weight_lanes")) splat = op;
  });
  if (!q || !k || !score)
    return result;
  auto element = cast<MemRefType>(q->getOperand(0).getType()).getElementType();
  result.scores = OrderedDotPanel{score, q, k, shape[1], shape[0], element};
  auto valueShape = space.getAttrOfType<DenseI64ArrayAttr>("cpu.value_shape");
  if (valueShape && valueShape.size() == 2 && v && update && splat) {
    Value weight = splat->getOperand(0);
    if (!element.isF32()) {
      auto ext = weight.getDefiningOp<arith::ExtFOp>();
      auto round = ext ? ext.getIn().getDefiningOp<arith::TruncFOp>() : arith::TruncFOp{};
      if (!round) return result;
      weight = round.getIn();
    }
    result.values = OrderedValuePanel{update, v, valueShape[1], shape[0], valueShape[0],
        weight, space.hasAttr("cpu.separate_projection"), splat};
  }
  return result;
}

namespace {
void bindProjectionOperands(Operation &space, const CallFacts &facts, int64_t batch) {
  auto axis = space.getAttrOfType<IntegerAttr>("cpu.innermost_owner");
  if (!axis)
    return;
  auto scores = orderedDotPanel(space, facts, axis.getInt(), batch);
  if (!scores)
    return;
  auto values = orderedValuePanel(space, facts, *scores);
  if (!scores->dot->hasAttr("cpu.panel_engine") && (!values || !values->separate))
    return;
  Builder b(space.getContext());
  space.setAttr("cpu.score_shape", b.getDenseI64ArrayAttr({scores->tokens, scores->depth}));
  scores->query->setAttr("cpu.query_panel", b.getUnitAttr());
  scores->key->setAttr("cpu.key_panel", b.getUnitAttr());
  scores->dot->setAttr("cpu.score_product", b.getUnitAttr());
  if (values) {
    space.setAttr("cpu.value_shape", b.getDenseI64ArrayAttr({values->elements, values->columns}));
    if (values->separate) space.setAttr("cpu.separate_projection", b.getUnitAttr());
    values->read->setAttr("cpu.value_panel", b.getUnitAttr());
    values->add->setAttr("cpu.value_update", b.getUnitAttr());
    values->weightSplat->setAttr("cpu.weight_lanes", b.getUnitAttr());
  }
}

struct TiledOnlineContractionPass
    : PassWrapper<TiledOnlineContractionPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TiledOnlineContractionPass)
  CallFacts facts;
  bool hasFacts = false;
  bool isRvv = false;
  compilerinfra::NumericalOptions numerical;

  TiledOnlineContractionPass(const CallFacts *f, bool isRvv,
                             const compilerinfra::NumericalOptions &num)
      : hasFacts(f != nullptr), isRvv(isRvv), numerical(num) {
    if (f)
      facts = *f;
  }

  void runOnOperation() final {
    if (!hasFacts)
      return;
    Builder b(&getContext());
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.empty() || fn.front().empty())
        continue;
      Operation &task = fn.front().front();
      if (task.getName().getStringRef() != "cpu.owner_task")
        continue;
      Operation &space = task.getRegion(0).front().front();
      space.removeAttr("cpu.tiled_online");

      if (space.hasAttr("cpu.fold_panel")) {
        auto base = kir::foldProducts(space, fn, facts);
        auto panel = base ? panelOperands(std::move(*base)) : std::nullopt;
        if (!panel)
          continue;
        auto &p = panel->base;
        NamedAttrList attrs;
        attrs.set("depth", b.getI64IntegerAttr(p.depth));
        attrs.set("steps", b.getI64IntegerAttr(p.steps));
        attrs.set("element",
                  TypeAttr::get(p.nativeBf16 ? Type(b.getBF16Type())
                                             : Type(b.getF16Type())));
        if (p.prefix)
          attrs.set("prefix", b.getUnitAttr());
        if (p.monotoneBound)
          attrs.set("monotone", b.getUnitAttr());
        p.loop->setAttr("cpu.product_panel",
                        attrs.getDictionary(b.getContext()));
        for (auto *bound : p.boundOps)
          bound->setAttr("cpu.panel_bound", b.getUnitAttr());
        for (auto [i, dot] : llvm::enumerate(p.products))
          dot->setAttr("cpu.score_slot", b.getI64IntegerAttr(i));
        space.setAttr("cpu.tiled_online", b.getUnitAttr());
        continue;
      }

      int64_t batch = 1;
      if (auto ba = space.getAttrOfType<IntegerAttr>("cpu.owner_batch"))
        batch = ba.getInt();
      Operation *localBufOp = nullptr;
      for (Operation &op : space.getRegion(0).front())
        if (op.getName().getStringRef() == "cpu.local_buffer") {
          localBufOp = &op;
          break;
        }
      SharedTiledTwoPassPlan plan;
      bool matched = matchTiledTwoPassContraction(
          fn, space, batch, isRvv, localBufOp, plan, numerical);
      bool hasPanelReplay =
          space.hasAttr("cpu.score_tile") || space.hasAttr("cpu.value_width") ||
          space.hasAttr("cpu.online_normalization") ||
          space.hasAttr("cpu.prefix_contraction") ||
          (batch >= 2 && localBufOp != nullptr &&
           llvm::any_of(space.getRegion(0).front(), [](Operation &op) {
             return op.hasAttr("cpu.window_branch");
           }));
      if (matched || hasPanelReplay) {
        space.setAttr("cpu.tiled_online", b.getUnitAttr());
        bindProjectionOperands(space, facts, batch);
      }
    }
  }
};
} // namespace

void addTiledOnlineContractionPass(OpPassManager &pm,
                                   const compilerinfra::TargetProfile &profile) {
  auto *facts = profile.services.get<CallFacts>();
  auto *rm = profile.services.get<RowMachine>();
  bool isRvv = rm && rm->boundWidening;
  pm.addPass(std::make_unique<TiledOnlineContractionPass>(facts, isRvv,
                                                          profile.numerical));
}

} // namespace intentdsl::cpu
