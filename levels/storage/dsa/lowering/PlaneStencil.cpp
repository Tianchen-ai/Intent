#include "intentdsl/levels/storage/dsa/ir/PlaneStencil.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
namespace intentdsl::dsa {
using namespace mlir;
static std::optional<PlaneStencilPlan>
matchPlaneStencil(func::FuncOp fn,
                  const compilerinfra::TargetProfile &profile) {
  auto &space = fn.front().front();
  auto dimAttr = [&](Value view, StringRef key, unsigned axis) {
    auto arg = dyn_cast<BlockArgument>(view);
    auto dims =
        arg && arg.getOwner() == &fn.front()
            ? fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), key)
            : DenseI64ArrayAttr{};
    return dims && axis < dims.size() ? dims[axis] : int64_t(-1);
  };
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto &bb = space.getRegion(0).front();
  int64_t owners = space.getAttrOfType<IntegerAttr>("block.owners").getInt();
  int64_t slabBytes =
      space.getAttrOfType<IntegerAttr>("dsa.owner_bytes").getInt();
  if (!axes || axes.size() < 2 || bb.getNumArguments() != axes.size() ||
      slabBytes != 0)
    return std::nullopt;

  unsigned na = axes.size();
  Value hArg = bb.getArgument(na - 2);
  Value wArg = bb.getArgument(na - 1);
  int64_t H = dimAttr(space.getOperand(na - 2), "block.shape", axes[na - 2]);
  int64_t W = dimAttr(space.getOperand(na - 1), "block.shape", axes[na - 1]);
  if (H <= 0 || W < 8 || W > 16384 || H > 16384 / llvm::alignTo(W, 32))
    return std::nullopt;
  int64_t planeOwners = H * W;
  if (owners % planeOwners != 0)
    return std::nullopt;

  auto planeInvariant = [&](Value v, Value loopIv = {}) {
    return !intentdsl::dsa::ownerValueDependsOn(v, hArg) &&
           !intentdsl::dsa::ownerValueDependsOn(v, wArg) &&
           (!loopIv || !intentdsl::dsa::ownerValueDependsOn(v, loopIv));
  };

  memref::StoreOp outStore;
  scf::ForOp stencilLoop;
  for (Operation &op : bb.without_terminator()) {
    if (auto stOp = dyn_cast<memref::StoreOp>(op)) {
      if (outStore)
        return std::nullopt;
      outStore = stOp;
    } else if (auto lOp = dyn_cast<scf::ForOp>(op)) {
      if (stencilLoop)
        return std::nullopt;
      stencilLoop = lOp;
    } else if (!isMemoryEffectFree(&op) && !isa<memref::LoadOp>(op)) {
      return std::nullopt;
    } else if (auto ldOp = dyn_cast<memref::LoadOp>(op)) {
      if (!isa<BlockArgument>(ldOp.getMemref()) ||
          llvm::any_of(ldOp.getIndices(),
                       [&](Value c) { return !planeInvariant(c); }))
        return std::nullopt;
    }
  }
  if (!outStore || !stencilLoop || stencilLoop.getNumResults() != 1 ||
      !isa<BlockArgument>(outStore.getMemref()))
    return std::nullopt;

  Value outView = outStore.getMemref();
  if (!cast<MemRefType>(outView.getType()).getElementType().isF32() ||
      outStore.getIndices().size() != na ||
      outStore.getIndices()[na - 2] != hArg ||
      outStore.getIndices()[na - 1] != wArg ||
      dimAttr(outView, "block.strides", na - 1) != 1 ||
      dimAttr(outView, "block.strides", na - 2) != W ||
      llvm::any_of(outStore.getIndices().drop_back(2),
                   [&](Value c) { return !planeInvariant(c); }))
    return std::nullopt;

  Value biasVal;
  Value storedV = outStore.getValue();
  if (storedV != stencilLoop.getResult(0)) {
    auto addOp = storedV.getDefiningOp<arith::AddFOp>();
    if (!addOp)
      return std::nullopt;
    if (addOp.getLhs() == stencilLoop.getResult(0) &&
        planeInvariant(addOp.getRhs()))
      biasVal = addOp.getRhs();
    else if (addOp.getRhs() == stencilLoop.getResult(0) &&
             planeInvariant(addOp.getLhs()))
      biasVal = addOp.getLhs();
    else
      return std::nullopt;
  }

  llvm::APInt kAp;
  if (!stencilLoop->hasAttr("kir.reassociate") ||
      stencilLoop.getNumResults() != 1 ||
      !stencilLoop.getResult(0).getType().isF32() ||
      !matchPattern(stencilLoop.getLowerBound(), m_Zero()) ||
      !matchPattern(stencilLoop.getStep(), m_One()) ||
      !matchPattern(stencilLoop.getUpperBound(), m_ConstantInt(&kAp)))
    return std::nullopt;
  int64_t kTaps = kAp.getSExtValue();
  auto initCst =
      stencilLoop.getInitArgs()[0].getDefiningOp<arith::ConstantOp>();
  auto initFa = initCst ? dyn_cast<FloatAttr>(initCst.getValue()) : FloatAttr{};
  if (kTaps < 1 || kTaps > 64 || !initFa || !initFa.getValue().isZero())
    return std::nullopt;

  Block &lBody = *stencilLoop.getBody();
  Value iv = stencilLoop.getInductionVar();
  Value iterArg = stencilLoop.getRegionIterArgs()[0];
  auto yieldAdd =
      lBody.getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
  if (!yieldAdd ||
      (yieldAdd.getLhs() != iterArg && yieldAdd.getRhs() != iterArg))
    return std::nullopt;
  Value termV =
      yieldAdd.getLhs() == iterArg ? yieldAdd.getRhs() : yieldAdd.getLhs();
  auto termMul = termV.getDefiningOp<arith::MulFOp>();
  if (!termMul)
    return std::nullopt;

  Value sampleVal, weightVal;
  if (!intentdsl::dsa::ownerValueDependsOn(termMul.getRhs(), hArg) &&
      !intentdsl::dsa::ownerValueDependsOn(termMul.getRhs(), wArg)) {
    sampleVal = termMul.getLhs();
    weightVal = termMul.getRhs();
  } else if (!intentdsl::dsa::ownerValueDependsOn(termMul.getLhs(), hArg) &&
             !intentdsl::dsa::ownerValueDependsOn(termMul.getLhs(), wArg)) {
    sampleVal = termMul.getRhs();
    weightVal = termMul.getLhs();
  } else {
    return std::nullopt;
  }

  auto sampleIf = sampleVal.getDefiningOp<scf::IfOp>();
  if (!sampleIf || sampleIf.getNumResults() != 1 ||
      sampleIf.getElseRegion().empty())
    return std::nullopt;
  Value elseY = sampleIf.elseBlock()->getTerminator()->getOperand(0);
  auto elseCst = elseY.getDefiningOp<arith::ConstantOp>();
  auto elseFa = elseCst ? dyn_cast<FloatAttr>(elseCst.getValue()) : FloatAttr{};
  if (!elseFa || !elseFa.getValue().isZero())
    return std::nullopt;

  memref::LoadOp xLoad;
  for (Operation &tOp : sampleIf.thenBlock()->without_terminator()) {
    if (auto ld = dyn_cast<memref::LoadOp>(tOp)) {
      if (xLoad)
        return std::nullopt;
      xLoad = ld;
    } else if (!isMemoryEffectFree(&tOp)) {
      return std::nullopt;
    }
  }
  if (!xLoad ||
      sampleIf.thenBlock()->getTerminator()->getOperand(0) !=
          xLoad.getResult() ||
      !isa<BlockArgument>(xLoad.getMemref()))
    return std::nullopt;

  Value xView = xLoad.getMemref();
  unsigned xRank = cast<MemRefType>(xView.getType()).getRank();
  if (!cast<MemRefType>(xView.getType()).getElementType().isF32() ||
      xRank < 2 || xLoad.getIndices().size() != xRank ||
      dimAttr(xView, "block.shape", xRank - 2) != H ||
      dimAttr(xView, "block.shape", xRank - 1) != W ||
      dimAttr(xView, "block.strides", xRank - 1) != 1 ||
      dimAttr(xView, "block.strides", xRank - 2) != W ||
      llvm::any_of(
          xLoad.getIndices().drop_back(2),
          [&](Value c) { return !planeInvariant(c, iv); }))
    return std::nullopt;

  // Verify public ABI disjointness (xView and weight reads must be In, outView
  // Out).
  auto abiParsed =
      llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi").getValue());
  if (!abiParsed || !abiParsed->getAsArray()) {
    if (!abiParsed)
      llvm::consumeError(abiParsed.takeError());
    return std::nullopt;
  }
  const auto &abiArr = *abiParsed->getAsArray();
  auto argDir = [&](Value v) -> StringRef {
    auto ba = dyn_cast<BlockArgument>(v);
    if (!ba || ba.getOwner() != &fn.front())
      return "";
    auto *obj = abiArr[ba.getArgNumber()].getAsObject();
    return obj ? obj->getString("direction").value_or("") : "";
  };
  if (argDir(xView) != "In" || argDir(outView) != "Out")
    return std::nullopt;

  // Verify weightVal has no side effects other than reading In views.
  bool weightOk = true;
  lBody.walk([&](Operation *sub) {
    if (sub == xLoad.getOperation())
      return;
    if (auto ld = dyn_cast<memref::LoadOp>(sub)) {
      if (argDir(ld.getMemref()) != "In" ||
          llvm::any_of(ld.getIndices(), [&](Value c) {
            return intentdsl::dsa::ownerValueDependsOn(c, hArg) ||
                   intentdsl::dsa::ownerValueDependsOn(c, wArg);
          }))
        weightOk = false;
    } else if (isa<memref::StoreOp>(sub)) {
      weightOk = false;
    }
  });
  if (!weightOk)
    return std::nullopt;

  // Abstract interpretation of affine spatial expressions & 2D indicator
  // rectangles.
  struct AffVal {
    int kind = -1; // 0 = const, 1 = hArg + c, 2 = wArg + c
    int64_t c = 0;
  };
  struct Rect2D {
    int64_t hLo = 0, hHi = 0, wLo = 0, wHi = 0;
    bool empty() const { return hLo >= hHi || wLo >= wHi; }
  };
  auto intersectRect = [](Rect2D a, Rect2D b) -> Rect2D {
    Rect2D r{std::max(a.hLo, b.hLo), std::min(a.hHi, b.hHi),
             std::max(a.wLo, b.wLo), std::min(a.wHi, b.wHi)};
    if (r.empty())
      return {0, 0, 0, 0};
    return r;
  };

  llvm::DenseMap<Value, AffVal> outerAff;
  outerAff[hArg] = {1, 0};
  outerAff[wArg] = {2, 0};
  for (Operation &topOp : bb.without_terminator()) {
    if (&topOp == stencilLoop.getOperation())
      break;
    if (auto cst = dyn_cast<arith::ConstantOp>(topOp)) {
      if (auto ia = dyn_cast<IntegerAttr>(cst.getValue()))
        outerAff[cst.getResult()] = {0, ia.getInt()};
    } else if (auto dOp = dyn_cast<memref::DimOp>(topOp)) {
      if (isa<BlockArgument>(dOp.getSource()) && dOp.getConstantIndex())
        outerAff[dOp.getResult()] = {0, dimAttr(dOp.getSource(), "block.shape",
                                                *dOp.getConstantIndex())};
    }
  }

  PlaneStencilPlan plan;
  plan.H = H;
  plan.W = W;
  plan.input = xLoad;
  plan.output = outStore;
  plan.weight = &termMul->getOpOperand(termMul.getLhs() == weightVal ? 0 : 1);
  if (biasVal)
    plan.bias = &storedV.getDefiningOp()->getOpOperand(
        storedV.getDefiningOp()->getOperand(0) == biasVal ? 0 : 1);
  plan.xView = xView;
  plan.outView = outView;
  plan.biasVal = biasVal;
  plan.weightVal = weightVal;
  plan.loop = stencilLoop;
  llvm::append_range(plan.xOuterCoords, xLoad.getIndices().drop_back(2));
  llvm::append_range(plan.outOuterCoords, outStore.getIndices().drop_back(2));

  int64_t maxAbsDh = 1;
  for (int64_t k = 0; k < kTaps; ++k) {
    llvm::DenseMap<Value, AffVal> aff = outerAff;
    llvm::DenseMap<Value, Rect2D> rects;
    aff[iv] = {0, k};

    std::function<bool(Operation &)> evalAffOp = [&](Operation &op) -> bool {
      if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
        if (auto ia = dyn_cast<IntegerAttr>(cst.getValue())) {
          int64_t v = ia.getInt();
          aff[cst.getResult()] = {0, v};
          if (v == 1)
            rects[cst.getResult()] = {0, H, 0, W};
          else if (v == 0)
            rects[cst.getResult()] = {0, 0, 0, 0};
          return true;
        }
        return true;
      }
      if (auto dOp = dyn_cast<memref::DimOp>(op)) {
        if (isa<BlockArgument>(dOp.getSource()) && dOp.getConstantIndex()) {
          aff[dOp.getResult()] = {0, dimAttr(dOp.getSource(), "block.shape",
                                             *dOp.getConstantIndex())};
          return true;
        }
        return false;
      }
      StringRef n = op.getName().getStringRef();
      if (n == "arith.addi" || n == "arith.subi" || n == "arith.floordivsi" ||
          n == "arith.divsi" || n == "arith.remsi" || n == "arith.muli") {
        auto it0 = aff.find(op.getOperand(0)), it1 = aff.find(op.getOperand(1));
        if (it0 == aff.end() || it1 == aff.end())
          return true;
        AffVal a0 = it0->second, a1 = it1->second;
        if (n == "arith.addi" && (a0.kind == 0 || a1.kind == 0)) {
          aff[op.getResult(0)] = {a0.kind ? a0.kind : a1.kind, a0.c + a1.c};
        } else if (n == "arith.subi" && a1.kind == 0) {
          aff[op.getResult(0)] = {a0.kind, a0.c - a1.c};
        } else if (a0.kind == 0 && a1.kind == 0 && a1.c != 0) {
          if (n == "arith.muli")
            aff[op.getResult(0)] = {0, a0.c * a1.c};
          else if (n == "arith.divsi")
            aff[op.getResult(0)] = {0, a0.c / a1.c};
          else if (n == "arith.floordivsi") {
            int64_t q = a0.c / a1.c, r = a0.c % a1.c;
            if (r != 0 && ((r ^ a1.c) < 0))
              --q;
            aff[op.getResult(0)] = {0, q};
          } else if (n == "arith.remsi")
            aff[op.getResult(0)] = {0, a0.c % a1.c};
        }
        return true;
      }
      if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
        Value lhs = cmp.getLhs(), rhs = cmp.getRhs();
        auto pred = cmp.getPredicate();
        if (pred == arith::CmpIPredicate::eq) {
          if (rects.contains(lhs) && aff.contains(rhs) && aff[rhs].kind == 0 &&
              aff[rhs].c == 1) {
            Rect2D rect = rects[lhs];
            rects[cmp.getResult()] = rect;
            return true;
          }
          if (rects.contains(rhs) && aff.contains(lhs) && aff[lhs].kind == 0 &&
              aff[lhs].c == 1) {
            Rect2D rect = rects[rhs];
            rects[cmp.getResult()] = rect;
            return true;
          }
        }
        if (!aff.contains(lhs) || !aff.contains(rhs))
          return true;
        AffVal a0 = aff[lhs], a1 = aff[rhs];
        if (a0.kind == 0 && a1.kind != 0) {
          std::swap(a0, a1);
          pred = arith::invertPredicate(pred); // wait: swap flips direction!
          return false;
        }
        if ((a0.kind == 1 || a0.kind == 2) && a1.kind == 0) {
          int64_t lim = a0.kind == 1 ? H : W;
          int64_t rhsBound = a1.c - a0.c;
          int64_t lo = 0, hi = lim;
          if (pred == arith::CmpIPredicate::sge)
            lo = std::max<int64_t>(0, rhsBound);
          else if (pred == arith::CmpIPredicate::sgt)
            lo = std::max<int64_t>(0, rhsBound + 1);
          else if (pred == arith::CmpIPredicate::sle)
            hi = std::min<int64_t>(lim, rhsBound + 1);
          else if (pred == arith::CmpIPredicate::slt)
            hi = std::min<int64_t>(lim, rhsBound);
          else
            return false;
          if (lo >= hi)
            rects[cmp.getResult()] = {0, 0, 0, 0};
          else if (a0.kind == 1)
            rects[cmp.getResult()] = {lo, hi, 0, W};
          else
            rects[cmp.getResult()] = {0, H, lo, hi};
          return true;
        }
        return true;
      }
      if (n == "arith.andi") {
        if (rects.contains(op.getOperand(0)) &&
            rects.contains(op.getOperand(1)))
          rects[op.getResult(0)] =
              intersectRect(rects[op.getOperand(0)], rects[op.getOperand(1)]);
        return true;
      }
      if (auto iff = dyn_cast<scf::IfOp>(op)) {
        if (&op == sampleIf.getOperation())
          return true;
        if (iff.getNumResults() != 1 || iff.getElseRegion().empty() ||
            !rects.contains(iff.getCondition()))
          return false;
        for (Operation &sub : iff.thenBlock()->without_terminator())
          if (!evalAffOp(sub))
            return false;
        for (Operation &sub : iff.elseBlock()->without_terminator())
          if (!evalAffOp(sub))
            return false;
        Value tY = iff.thenBlock()->getTerminator()->getOperand(0);
        Value eY = iff.elseBlock()->getTerminator()->getOperand(0);
        if (!rects.contains(tY) || !rects.contains(eY) || !rects[eY].empty())
          return false;
        rects[iff.getResult(0)] =
            intersectRect(rects[iff.getCondition()], rects[tY]);
        return true;
      }
      return true;
    };

    for (Operation &bop : lBody.without_terminator())
      if (!evalAffOp(bop))
        return std::nullopt;
    if (!rects.contains(sampleIf.getCondition()))
      return std::nullopt;
    for (Operation &tOp : sampleIf.thenBlock()->without_terminator())
      if (!isa<memref::LoadOp>(tOp) && !evalAffOp(tOp))
        return std::nullopt;

    Value ihV = xLoad.getIndices()[xRank - 2];
    Value iwV = xLoad.getIndices()[xRank - 1];
    if (!aff.contains(ihV) || !aff.contains(iwV) || aff[ihV].kind != 1 ||
        aff[iwV].kind != 2)
      return std::nullopt;
    Rect2D validR = rects[sampleIf.getCondition()];
    int64_t dh = aff[ihV].c, dw = aff[iwV].c;
    if (!validR.empty()) {
      if (validR.hLo + dh < 0 || validR.hHi - 1 + dh >= H ||
          validR.wLo + dw < 0 || validR.wHi - 1 + dw >= W)
        return std::nullopt;
      maxAbsDh = std::max<int64_t>(maxAbsDh, std::abs(dh));
    }
    plan.taps.push_back(
        {k, dh, dw, validR.hLo, validR.hHi, validR.wLo, validR.wHi});
  }

  plan.padH = maxAbsDh;
  // Count distinct partial horizontal windows (owLo, owHi) != (0, W).
  SmallVector<std::pair<int64_t, int64_t>, 8> partialWins;
  for (const auto &tp : plan.taps) {
    if (tp.ohLo >= tp.ohHi || tp.owLo >= tp.owHi)
      continue;
    if (std::abs(tp.dw) > 64)
      return std::nullopt;
    if (tp.owLo == 0 && tp.owHi == W)
      continue;
    std::pair<int64_t, int64_t> key{tp.owLo, tp.owHi};
    if (!llvm::is_contained(partialWins, key))
      partialWins.push_back(key);
  }
  int64_t xPadStride = llvm::alignTo(64 + (H + 2 * plan.padH) * W + 64, 64);
  int64_t outStride = llvm::alignTo(H * W + 64, 64);
  int64_t totalStencilNram =
      2 * llvm::alignTo(xPadStride * 4, 128) +
      (3 + (partialWins.empty() ? 0 : 1) + int64_t(partialWins.size())) *
          llvm::alignTo(outStride * 4, 128) +
      512;
  auto supply = profile.services.get<intentdsl::dsa::LocalSupply>();
  if (!supply || totalStencilNram > std::min(supply->budget, supply->capacity))
    return std::nullopt;

  llvm::DenseSet<Operation *> inSlice;
  std::function<void(Value)> collect = [&](Value v) {
    Operation *def = v.getDefiningOp();
    if (!def || def->getBlock() != plan.loop.getBody() ||
        !inSlice.insert(def).second)
      return;
    for (Value u : def->getOperands())
      collect(u);
    plan.weightSlice.push_back(def);
  };
  collect(plan.weightVal);

  llvm::DenseSet<Value> staged;
  int64_t remBudget =
      (supply ? std::min(supply->budget, supply->capacity) : 0) -
      (2 * xPadStride * 4 + 6 * outStride * 4 + 2048);
  auto tryStageParam = [&](memref::LoadOp ld) {
    Value v = ld.getMemref();
    auto ba = dyn_cast<BlockArgument>(v);
    if (!ba || ba.getOwner() != &fn.front() || v == plan.xView ||
        v == plan.outView || staged.contains(v))
      return;
    auto *obj = abiArr[ba.getArgNumber()].getAsObject();
    if (!obj || obj->getString("direction").value_or("") != "In")
      return;
    auto mt = cast<MemRefType>(v.getType());
    int64_t rnk = mt.getRank();
    if (rnk < 1 || dimAttr(v, "block.strides", rnk - 1) != 1)
      return;
    int64_t totalElems;
    if (__builtin_mul_overflow(
            std::max<int64_t>(1, dimAttr(v, "block.shape", 0)),
            std::max<int64_t>(1, dimAttr(v, "block.strides", 0)), &totalElems))
      return;
    int64_t elemBytes = mt.getElementTypeBitWidth() / 8;
    if (totalElems <= 0 || totalElems > 16384 || elemBytes <= 0 ||
        totalElems * elemBytes > remBudget)
      return;
    remBudget -= llvm::alignTo(totalElems * elemBytes, 128);
    staged.insert(v);
    plan.parameters.emplace_back(v, totalElems);
  };
  for (Operation &op : bb.without_terminator())
    if (auto ld = dyn_cast<memref::LoadOp>(op))
      tryStageParam(ld);
  for (Operation *wOp : plan.weightSlice)
    if (auto ld = dyn_cast<memref::LoadOp>(*wOp))
      tryStageParam(ld);
  return plan;
}

// Values at different lexical depths stay in their defining regions. Mark the
// consuming operand (including block arguments), rather than numbering SSA.
LogicalResult scheduleOwners(func::FuncOp fn,
                             const compilerinfra::TargetProfile &profile,
                             bool install) {
  auto &space = fn.front().front();
  int64_t tile = space.getAttrOfType<IntegerAttr>("block.owner_tile").getInt();
  int64_t owners = space.getAttrOfType<IntegerAttr>("block.owners").getInt();
  StringRef transfers =
      space.getAttrOfType<StringAttr>("dsa.transfers").getValue();
  auto packAttr = space.getAttrOfType<IntegerAttr>("dsa.owner_pack");
  int64_t pack = packAttr ? packAttr.getInt() : 1;
  int64_t panelM =
      transfers == "panel-fold"
          ? space.getAttrOfType<IntegerAttr>("dsa.panel_rows").getInt()
          : 1;
  auto indexed = transfers == "indexed-row-add"
                     ? intentdsl::dsa::indexedRowAdd(fn, profile)
                     : std::nullopt;
  if (transfers == "indexed-row-add" && !indexed)
    return space.emitError("invalid bound owner program");
  auto segGather = transfers == "segmented-row-gather"
                       ? intentdsl::dsa::segmentedRowGather(fn, profile)
                       : std::nullopt;
  if (transfers == "segmented-row-gather" && !segGather)
    return space.emitError("invalid bound owner program");
  std::optional<PlaneStencilPlan> stencilPlan;
  if (!indexed && !segGather && transfers != "panel-fold" &&
      transfers != "owner-batch" && pack <= 1)
    stencilPlan = matchPlaneStencil(fn, profile);
  auto privatePlan = transfers == "private-rows"
                         ? intentdsl::dsa::privateRows(fn, profile)
                         : std::nullopt;
  if (transfers == "private-rows" && !privatePlan)
    return space.emitError("invalid bound owner program");
  if (failed(bindOwnerAccesses(fn, privatePlan, segGather, indexed, install)))
    return failure();
  bool isGeneral = transfers != "panel-fold" && pack <= 1 && !stencilPlan;
  int64_t stencilTile = stencilPlan ? stencilPlan->H * stencilPlan->W : 1;
  int64_t launchTile =
      isGeneral ? 1 : std::max<int64_t>({tile, pack, panelM, stencilTile});

  if (privatePlan && privatePlan->lanes > 1)
    launchTile = privatePlan->lanes;
  if (auto plan = readOwnerBatch(space))
    launchTile = plan->batch;
  if (transfers == "panel-fold") {
    auto axis = space.getAttrOfType<IntegerAttr>("dsa.panel_axis").getInt();
    auto dim = space.getAttrOfType<DenseI64ArrayAttr>("axes")[axis];
    auto view = cast<BlockArgument>(space.getOperand(axis));
    auto n = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(), "block.shape")[dim];
    if (n % launchTile)
      launchTile = panelM;
    owners = owners / n * (llvm::divideCeil(n, launchTile) * launchTile);
  }
  if (indexed) {
    owners = indexed->rows;
    launchTile = indexed->batch;
  }
  if (segGather) {
    owners = segGather->rows;
    launchTile = 1;
  }
  if (transfers == "reserved-owner-tickets") {
    auto plan = ownerTicketBatch(fn, profile);
    if (!plan)
      return space.emitError("cannot reserve the selected owner tickets");
    launchTile = plan->rows;
  }
  if (failed(bindKeyedIterations(fn, profile, launchTile, install)))
    return failure();
  if (failed(bindProductTile(fn, profile, install))) return failure();
  auto pt = space.getAttrOfType<DenseI64ArrayAttr>("dsa.product_tile");
  if (pt) {
    owners = llvm::divideCeil(pt[2],pt[5]) * llvm::divideCeil(pt[3],pt[6]);
    launchTile = 1;
  }

  Builder b(fn.getContext());
  auto field = [&](Operation &o, StringRef k, Attribute v) {
    if (install && v)
      o.setAttr(k, v);
    return o.getAttr(k) == v;
  };
  if (!field(space, "dsa.owner_launch",
             b.getDenseI64ArrayAttr({owners, launchTile})))
    return space.emitError("owner launch does not cover the selected tile");
  IntegerAttr span;
  auto machine = profile.services.get<LocalSupply>();
  if (transfers == "direct" && !pt && !stencilPlan && !space.hasAttr("dsa.key_group") &&
      machine->iterationsPerDispatch > 0) {
    int64_t longest = 1;
    space.walk([&](scf::ForOp loop) {
      APInt lo, hi, step;
      if (matchPattern(loop.getLowerBound(), m_ConstantInt(&lo)) &&
          matchPattern(loop.getUpperBound(), m_ConstantInt(&hi)) &&
          matchPattern(loop.getStep(), m_ConstantInt(&step)) && !lo.isNegative() &&
          hi.sgt(lo) && step.isStrictlyPositive())
        longest = std::max<int64_t>(longest, llvm::divideCeil(
            (hi - lo).getZExtValue(), step.getZExtValue()));
    });
    int64_t perWorker = std::max<int64_t>(1, machine->iterationsPerDispatch / longest);
    int64_t limit;
    if (!llvm::MulOverflow(perWorker, machine->consumers, limit) &&
        llvm::divideCeil(owners, launchTile) > uint64_t(limit))
      span = b.getI64IntegerAttr(limit);
  }
  if (!field(space, "dsa.dispatch_span", span))
    return space.emitError("dispatch span does not match the participant budget");
  DenseI64ArrayAttr shape;
  if (stencilPlan)
    shape = b.getDenseI64ArrayAttr(
        {stencilPlan->H, stencilPlan->W, stencilPlan->padH});
  if (!field(space, "dsa.plane_shape", shape))
    return space.emitError("invalid plane stencil layout");
  if (!stencilPlan) {
    if (!indexed && !segGather && isGeneral)
      return scheduleStreams(fn, profile, privatePlan ? privatePlan->bytes : 0,
                             install);
    return success();
  }
  auto &plan = *stencilPlan;
  SmallVector<int64_t> taps, parameters;
  for (auto tap : plan.taps)
    llvm::append_range(taps,
                       std::array<int64_t, 7>{tap.k, tap.dh, tap.dw, tap.ohLo,
                                              tap.ohHi, tap.owLo, tap.owHi});
  for (auto [v, n] : plan.parameters) {
    parameters.push_back(cast<BlockArgument>(v).getArgNumber());
    parameters.push_back(n);
  }
  if (!field(*plan.loop, "dsa.taps", b.getDenseI64ArrayAttr(taps)) ||
      !field(space, "dsa.plane_parameters", b.getDenseI64ArrayAttr(parameters)))
    return space.emitError("invalid stencil taps or resident parameters");
  DenseMap<Operation *, IntegerAttr> steps;
  for (auto [i, op] : llvm::enumerate(plan.weightSlice))
    steps[op] = b.getI32IntegerAttr(i);
  auto status = space.walk([&](Operation *op) {
    auto operand = [&](OpOperand *v) -> IntegerAttr {
      return v && v->getOwner() == op
                 ? b.getI32IntegerAttr(v->getOperandNumber())
                 : IntegerAttr{};
    };
    if (!field(*op, "dsa.weight_step", steps.lookup(op)) ||
        (op != plan.loop.getOperation() && op->hasAttr("dsa.taps")) ||
        !field(*op, "dsa.plane_input",
               op == plan.input ? b.getUnitAttr() : UnitAttr{}) ||
        !field(*op, "dsa.plane_output",
               op == plan.output ? b.getUnitAttr() : UnitAttr{}) ||
        !field(*op, "dsa.weight_operand", operand(plan.weight)) ||
        !field(*op, "dsa.bias_operand", operand(plan.bias)))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (status.wasInterrupted())
    return space.emitError("invalid plane stencil operand binding");
  return success();
}

FailureOr<PlaneStencilPlan> readStencil(Operation &space) {
  PlaneStencilPlan plan;
  auto fn = space.getParentOfType<func::FuncOp>();
  auto shape = space.getAttrOfType<DenseI64ArrayAttr>("dsa.plane_shape");
  auto params = space.getAttrOfType<DenseI64ArrayAttr>("dsa.plane_parameters");
  if (!shape || shape.size() != 3 || !params || params.size() % 2)
    return space.emitError("invalid supplied plane layout");
  plan.H = shape[0];
  plan.W = shape[1];
  plan.padH = shape[2];
  for (int i = 0; i < params.size(); i += 2) {
    if (params[i] < 0 || uint64_t(params[i]) >= fn.getNumArguments())
      return space.emitError("invalid resident parameter slot");
    plan.parameters.emplace_back(fn.getArgument(params[i]), params[i + 1]);
  }
  SmallVector<std::pair<unsigned, Operation *>> steps;
  auto status = space.walk([&](Operation *op) {
    if (op->hasAttr("dsa.plane_input"))
      plan.input = dyn_cast<memref::LoadOp>(op);
    if (op->hasAttr("dsa.plane_output"))
      plan.output = dyn_cast<memref::StoreOp>(op);
    for (auto name : {"dsa.weight_operand", "dsa.bias_operand"})
      if (auto i = op->getAttrOfType<IntegerAttr>(name)) {
        if (i.getUInt() >= op->getNumOperands())
          return WalkResult::interrupt();
        (StringRef(name) == "dsa.weight_operand" ? plan.weightVal
                                                 : plan.biasVal) =
            op->getOperand(i.getUInt());
      }
    if (auto i = op->getAttrOfType<IntegerAttr>("dsa.weight_step"))
      steps.emplace_back(i.getUInt(), op);
    if (auto t = op->getAttrOfType<DenseI64ArrayAttr>("dsa.taps")) {
      plan.loop = dyn_cast<scf::ForOp>(op);
      if (!plan.loop || t.size() % 7)
        return WalkResult::interrupt();
      for (int i = 0; i < t.size(); i += 7)
        plan.taps.push_back(
            {t[i], t[i + 1], t[i + 2], t[i + 3], t[i + 4], t[i + 5], t[i + 6]});
    }
    return WalkResult::advance();
  });
  if (status.wasInterrupted() || !plan.loop || !plan.input || !plan.output ||
      !plan.weightVal || plan.input.getIndices().size() < 2 ||
      plan.output.getIndices().size() < 2)
    return space.emitError("invalid supplied plane stencil bindings");
  llvm::sort(steps, [](auto &a, auto &b) { return a.first < b.first; });
  for (auto [i, op] : steps) {
    if (i != plan.weightSlice.size())
      return op->emitError("invalid weight slice order");
    plan.weightSlice.push_back(op);
  }
  plan.xView = plan.input.getMemref();
  plan.outView = plan.output.getMemref();
  llvm::append_range(plan.xOuterCoords, plan.input.getIndices().drop_back(2));
  llvm::append_range(plan.outOuterCoords,
                     plan.output.getIndices().drop_back(2));
  return plan;
}
} // namespace intentdsl::dsa
