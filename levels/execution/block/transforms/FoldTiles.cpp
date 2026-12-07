#include "OwnerTiles.h"
#include "PanelProjection.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
using namespace mlir;
namespace intentdsl::block {
namespace {
enum class Axis { Scalar, Owner, Token, Both };
struct Fragment {
  Value value;
  Axis axis;
};

// For a Cartesian comparison of lane coordinates, min(lhs) <= max(rhs)
// is exactly the test that at least one lane is active. Sink an exclusively
// masked SIMT dot and its epilogue so an empty tile only publishes its fill.
void guardMaskedDots(OwnerTiles &t, scf::ForOp loop) {
  for (auto sel : llvm::make_early_inc_range(loop.getBody()->getOps<arith::SelectOp>())) {
    auto cmp = sel.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || (cmp.getPredicate() != arith::CmpIPredicate::sle &&
                 cmp.getPredicate() != arith::CmpIPredicate::slt))
      continue;
    auto axis = [](Value v) -> Operation * {
      auto *op = v.getDefiningOp();
      if (!op || op->getName().stripDialect() != "tile_broadcast")
        return nullptr;
      auto from = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      auto to = dyn_cast<RankedTensorType>(v.getType());
      return from && from.getRank() == 1 && to && to.getRank() == 2 ? op : nullptr;
    };
    auto *x = axis(cmp.getLhs()), *y = axis(cmp.getRhs());
    if (!x || !y || x->getAttr("axis") == y->getAttr("axis"))
      continue;
    SmallVector<Operation *> producers;
    bool hasDot = false;
    auto visit = [&](auto &&self, Value v) -> void {
      auto *op = v.getDefiningOp();
      if (!op || op->getBlock() != sel->getBlock() || !v.hasOneUse() ||
          op->getNumRegions() || op->getNumResults() != 1 || !isPure(op))
        return;
      for (Value input : op->getOperands()) self(self, input);
      producers.push_back(op);
      if (op->getName().stripDialect() == "tile_dot" &&
          getElementTypeOrSelf(op->getOperand(0)).isF32())
        hasDot = true;
    };
    visit(visit, sel.getTrueValue());
    if (!hasDot) continue;
    OpBuilder::InsertionGuard insertion(t.b);
    t.b.setInsertionPoint(sel);
    auto bound = [&](Operation *op, StringRef algebra) {
      OpBuilder::InsertionGuard insertion(t.b);
      auto v = op->getOperand(0);
      if (loop.isDefinedOutsideOfLoop(v)) t.b.setInsertionPoint(loop);
      return t.reduce(v, algebra, 0);
    };
    Value any = t.b.create<arith::CmpIOp>(sel.getLoc(), cmp.getPredicate(),
                                          bound(x, "min"), bound(y, "max"));
    auto guard = t.b.create<scf::IfOp>(sel.getLoc(), TypeRange{sel.getType()}, any, true);
    sel.replaceAllUsesWith(guard.getResult(0));
    t.b.setInsertionPointToStart(guard.elseBlock());
    t.b.create<scf::YieldOp>(sel.getLoc(), sel.getFalseValue());
    for (auto *producer : producers)
      producer->moveBefore(guard.thenBlock(), guard.thenBlock()->end());
    sel->moveBefore(guard.thenBlock(), guard.thenBlock()->end());
    t.b.setInsertionPointToEnd(guard.thenBlock());
    t.b.create<scf::YieldOp>(sel.getLoc(), sel.getResult());
  }
}
} // namespace
SmallVector<Value> OwnerTiles::tileContribution(scf::ForOp loop, const Values &parent,
                                         Value mask,
                                         const OnlinePanelFusion *online) {
  int64_t span =
      loop->getAttrOfType<IntegerAttr>("block.contribution_width").getInt();
  bool paired = space.hasAttr("block.pair_axis");
  auto asScalar = [&](Value v, StringRef algebra) -> Value {
    auto fragment = dyn_cast<RankedTensorType>(v.getType());
    if (!fragment)
      return v;
    if (rows != logical && fragment.getRank() == 1)
      v = op("tile_prefix", v, shaped({logical}, elem(v.getType())))
              ->getResult(0);
    return reduce(v, algebra, 0);
  };
  Value lower = at(loop.getLowerBound(), parent),
        upper = at(loop.getUpperBound(), parent);
  bool full = loop->hasAttr("block.full_panels");
  bool transMma = false;
  if (access.minMmaRows > 0 && paired && (!online || !online->condVal) && full &&
      rows < access.minMmaRows && span >= access.minMmaRows &&
      !loop->hasAttr("block.ordered_members") &&
      !loop->hasAttr("block.repair_masked_nan")) {
    bool okDims = true;
    unsigned dotCount = 0;
    for (auto &o : loop.getBody()->without_terminator()) {
      if (o.hasAttr("block.pair_dot")) {
        ++dotCount;
        auto ops = intentdsl::block::tileDot(&o, loop);
        if (!ops) {
          okDims = false;
          break;
        }
        auto qTy = dyn_cast<RankedTensorType>(at(ops->rows, parent).getType());
        if (!qTy || qTy.getRank() != 2 || qTy.getDimSize(1) < access.minMmaRows) {
          okDims = false;
          break;
        }
      }
    }
    for (Value r : loop.getBody()->getTerminator()->getOperands()) {
      auto *comb = r.getDefiningOp();
      if (comb && comb->hasAttr("block.masked_dot_update")) {
        auto rt = dyn_cast<RankedTensorType>(lifted(r));
        if (!rt || rt.getRank() != 2 || rt.getDimSize(1) < access.minMmaRows) {
          okDims = false;
          break;
        }
      }
    }
    transMma = okDims && dotCount > 0;
  }
  int tokAxis = transMma ? 0 : 1;
  auto tileType = [&](Type e) {
    return transMma ? shaped({span, rows}, e) : shaped({rows, span}, e);
  };
  auto plane = [&](Fragment x) -> Value {
    int bAxis = transMma ? (x.axis == Axis::Token ? 0 : 1)
                         : (x.axis == Axis::Token ? 1 : 0);
    return broadcast(x.value, tileType(elem(x.value.getType())), bAxis);
  };
  auto uniform = [&](Value v) { return asScalar(v, "min"); };
  Value width = integer(span), lo = uniform(lower), hi = asScalar(upper, "max");
  if (online && online->causalUpper) {
    Value maxBnd = asScalar(at(online->causalUpper, parent), "max");
    Value under = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                          maxBnd, hi);
    Value cap = online->causalInclusive
                    ? Value(b.create<arith::AddIOp>(loc, maxBnd, integer(1)))
                    : maxBnd;
    hi = select(under, cap, hi);
  }
  Value start =
      full ? lo
           : Value(b.create<arith::MulIOp>(
                 loc, b.create<arith::FloorDivSIOp>(loc, lo, width), width));
  SmallVector<Value> init;
  SmallVector<Type> types;
  bool needLoopSeen =
      online && online->condVal && !online->causalUpper;
  bool onlineUseExp2 = false;
  Value hoistedScaleRow, hoistedScaleTile;
  if (online) {
    auto mTy = shaped({rows}, b.getF32Type());
    init.push_back(broadcast(scalar(-INFINITY), mTy));
    types.push_back(mTy);
    if (needLoopSeen) {
      auto seenTy = shaped({rows}, b.getI32Type());
      init.push_back(
          broadcast(b.create<arith::ConstantIntOp>(loc, 0, 32), seenTy));
      types.push_back(seenTy);
    }
    onlineUseExp2 =
        online->isExp2 ||
        bitEnumContainsAll(online->expFlags, arith::FastMathFlags::afn);
    if (online->scaleVal && loop.isDefinedOutsideOfLoop(online->scaleVal)) {
      Value rawS = at(online->scaleVal, parent);
      if (!online->isExp2 && onlineUseExp2) {
        Value log2e =
            broadcast(scalar(1.4426950408889634f), rawS.getType());
        rawS = b.create<arith::MulFOp>(loc, rawS, log2e, online->expFlags);
      }
      hoistedScaleRow = broadcast(rawS, mTy);
      if (paired) {
        Axis sAx = isa<RankedTensorType>(rawS.getType()) ? Axis::Owner
                                                         : Axis::Scalar;
        hoistedScaleTile = plane({rawS, sAx});
      } else {
        Value s1 = isa<RankedTensorType>(rawS.getType())
                       ? (cast<RankedTensorType>(rawS.getType()).getRank() == 2
                              ? op("drop_unit_owner", rawS,
                                   shaped({cast<RankedTensorType>(rawS.getType())
                                               .getDimSize(1)},
                                          elem(rawS.getType())))
                                    ->getResult(0)
                              : asScalar(rawS, "min"))
                       : rawS;
        hoistedScaleTile = broadcast(s1, shaped({span}, b.getF32Type()));
      }
    }
  }
  llvm::DenseMap<Value, Value> hoistedTransQ;
  if (transMma) {
    for (auto &o : loop.getBody()->without_terminator()) {
      if (!o.hasAttr("block.pair_dot"))
        continue;
      auto ops = *intentdsl::block::tileDot(&o, loop);
      if (hoistedTransQ.count(ops.rows))
        continue;
      Value qVal = at(ops.rows, parent);
      auto qTy = cast<RankedTensorType>(qVal.getType());
      Value qt =
          op("transpose", qVal,
             shaped({qTy.getDimSize(1), qTy.getDimSize(0)},
                    qTy.getElementType()))
              ->getResult(0);
      hoistedTransQ[ops.rows] = qt;
    }
  }
  auto yieldedEarly = loop.getBody()->getTerminator()->getOperands();
  SmallVector<bool> carryTransposed;
  for (auto [idx, v] : llvm::enumerate(loop.getInitArgs())) {
    auto *comb = yieldedEarly[idx].getDefiningOp();
    bool isMatCarry =
        transMma && comb && comb->hasAttr("block.masked_dot_update");
    carryTransposed.push_back(isMatCarry);
    auto t = lifted(v);
    Value iv = at(v, parent);
    if (isMatCarry) {
      auto rt = cast<RankedTensorType>(t);
      auto tt = shaped({rt.getDimSize(1), rt.getDimSize(0)},
                       rt.getElementType());
      if (auto ivTy = dyn_cast<RankedTensorType>(iv.getType());
          ivTy && ivTy.getRank() == 2)
        iv = op("transpose", iv, tt)->getResult(0);
      t = tt;
    }
    init.push_back(broadcast(iv, t));
    types.push_back(t);
  }
  Value begin = start, end = hi, stride = width;
  bool counted = loop->hasAttr("block.counted_panels");
  if (counted) {
    auto constI64 = [](Value v) -> std::optional<int64_t> {
      if (auto c = v.getDefiningOp<arith::ConstantOp>())
        if (auto ia = dyn_cast<IntegerAttr>(c.getValue()))
          return ia.getInt();
      return std::nullopt;
    };
    auto floorDiv = [](int64_t a, int64_t d) {
      int64_t q = a / d, r = a % d;
      return (r != 0 && ((r < 0) != (d < 0))) ? q - 1 : q;
    };
    if (auto cs = constI64(start))
      begin = b.create<arith::ConstantIntOp>(loc, floorDiv(*cs, span), 32);
    else
      begin = b.create<arith::TruncIOp>(
          loc, b.getI32Type(),
          b.create<arith::FloorDivSIOp>(loc, start, width));
    if (auto ch = constI64(hi))
      end = b.create<arith::ConstantIntOp>(loc, floorDiv(*ch + span - 1, span),
                                           32);
    else {
      auto last = b.create<arith::AddIOp>(loc, hi, integer(span - 1));
      end = b.create<arith::TruncIOp>(
          loc, b.getI32Type(),
          b.create<arith::FloorDivSIOp>(loc, last, width));
    }
    stride = b.create<arith::ConstantIntOp>(loc, 1, 32);
  }
  auto l = b.create<scf::ForOp>(loc, begin, end, stride, init);
  l->setAttr(symbol("runtime_range"), b.getUnitAttr());
  b.setInsertionPointToStart(l.getBody());
  Value base = l.getInductionVar();
  if (counted)
    base = b.create<arith::MulIOp>(
        loc, b.create<arith::ExtSIOp>(loc, b.getI64Type(), base), width);
  Value token = stepped(base, span);
  auto tokens = Fragment{token, Axis::Token};
  auto tokenType = token.getType();
  Value live, any;
  if (full) {
    auto one = b.create<arith::ConstantOp>(loc, b.getBoolAttr(true));
    any = like(one, shaped({span}, b.getI1Type()));
    live = like(one, tileType(b.getI1Type()));
  } else if (loop->hasAttr("block.uniform_tokens") || !paired) {
    any = b.create<arith::AndIOp>(
        loc,
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, token,
                                like(lo, tokenType)),
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, token,
                                like(hi, tokenType)));
    live = plane({any, Axis::Token});
  } else {
    auto t = plane(tokens);
    live = b.create<arith::AndIOp>(
        loc,
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, t,
                                plane({lower, Axis::Owner})),
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, t,
                                plane({upper, Axis::Owner})));
    live = b.create<arith::AndIOp>(loc, live, plane({mask, Axis::Owner}));
    if (loop->hasAttr("block.repair_masked_nan"))
      any = reduce(live, "max", 0);
    else
      any = b.create<arith::AndIOp>(
          loc,
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, token,
                                  like(lo, tokenType)),
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, token,
                                  like(hi, tokenType)));
  }
  llvm::DenseMap<Value, Fragment> local;
  local[loop.getInductionVar()] = tokens;
  auto value = [&](Value v) {
    if (auto it = local.find(v); it != local.end())
      return it->second;
    auto x = at(v, parent);
    return Fragment{x, isa<RankedTensorType>(x.getType()) ? Axis::Owner
                                                          : Axis::Scalar};
  };
  llvm::DenseMap<Value, Value> hoistedUniforms;
  auto hoistedUniform = [&](Value v) -> Value {
    if (!isa<RankedTensorType>(v.getType()))
      return v;
    if (auto it = hoistedUniforms.find(v); it != hoistedUniforms.end())
      return it->second;
    OpBuilder::InsertionGuard guard(b);
    bool outside = l.isDefinedOutsideOfLoop(v);
    if (outside)
      b.setInsertionPoint(l);
    Value u = uniform(v);
    if (outside)
      hoistedUniforms[v] = u;
    return u;
  };
  auto coordinate = [&](Value v) {
    auto x = value(v);
    return x.axis == Axis::Owner ? hoistedUniform(x.value) : x.value;
  };
  llvm::SmallPtrSet<Operation *, 16> folded;
  Operation *onlineAnchor = nullptr;
  Value onlineMNew, onlineSeenNew, onlineAlpha;
  if (online) {
    onlineAnchor = online->guardOp ? online->guardOp : online->expOp;
    folded.insert(online->subOp);
    if (online->mulOp)
      folded.insert(online->mulOp);
    if (onlineAnchor != online->expOp)
      folded.insert(online->expOp);
  }
  llvm::SmallPtrSet<Operation *, 4> mmaProducts;
  auto yielded = loop.getBody()->getTerminator()->getOperands();
  for (Value r : yielded) {
    auto *comb = r.getDefiningOp();
    folded.insert(comb);
    if (comb->hasAttr("block.masked_dot_update")) {
      auto *product = comb->getOperand(1).getDefiningOp();
      mmaProducts.insert(product);
      folded.insert(product);
      for (Value input : product->getOperands())
        if (auto *op = input.getDefiningOp();
            isa_and_nonnull<kir::OwnerLaneSplat>(op) &&
            input.hasOneUse()) {
          folded.insert(op);
          if (auto *ext = op->getOperand(0).getDefiningOp();
              ext && isa<arith::ExtFOp>(ext) && op->getOperand(0).hasOneUse())
            folded.insert(ext);
        }
    }
  }
  for (auto &o : *loop.getBody())
    if (o.hasAttr("block.pair_dot")) {
      auto *product = o.getOperand(0).getDefiningOp();
      mmaProducts.insert(product);
      folded.insert(product);
    }
  for (auto &o : loop.getBody()->without_terminator())
    if (isa<arith::ExtFOp>(o) && o.getOperand(0).getDefiningOp() &&
        isa<kir::OwnerSlice>(o.getOperand(0).getDefiningOp()) &&
        !o.use_empty() &&
        llvm::all_of(o.getUsers(),
                     [&](Operation *u) { return mmaProducts.contains(u); }))
      folded.insert(&o);
  auto singleMember = [&](Fragment x) -> Value {
    if (x.axis != Axis::Owner)
      return x.value;
    if (auto s = dyn_cast<RankedTensorType>(x.value.getType());
        s && s.getRank() == 2)
      return op("drop_unit_owner", x.value,
                shaped({s.getDimSize(1)}, s.getElementType()))
          ->getResult(0);
    return uniform(x.value);
  };
  auto combineRole = [](ArrayRef<Fragment> inputs) {
    Axis role = Axis::Scalar;
    for (const auto &in : inputs)
      if (in.axis != Axis::Scalar && in.axis != role)
        role = role == Axis::Scalar ? in.axis : Axis::Both;
    return role;
  };
  BlockArgument pairOwner;
  if (auto pairAttr = space.getAttrOfType<IntegerAttr>("block.pair_axis"))
    pairOwner = space.getRegion(0).front().getArgument(pairAttr.getInt());
  DenseMap<Value, int64_t> memberWidths;
  loop.walk([&](Operation *op) {
    for (Value v : op->getResults())
      if (isa<RankedTensorType>(v.getType()))
        memberWidths[v] = kir::memberExtent(fn, v, "block.shape");
  });
  DenseSet<Value> sharedIndices;
  if(paired)loop.walk([&](Operation *op){for(Value v:op->getResults())if(v.getType().isIndex() && sharedCoordinate(v,pairOwner,loop,logical))sharedIndices.insert(v);});
  auto promoteInputs = [&](ArrayRef<Fragment> inputs, Value out, Axis &role,
                           Type &dst) {
    bool sharedIdx =
        sharedIndices.contains(out);
    SmallVector<Value> args;
    for (auto x : inputs) {
      auto arg = x.value;
      if (!paired) {
        arg = singleMember(x);
        if (isa<RankedTensorType>(out.getType())) {
          auto n = std::max<int64_t>(
              1, llvm::PowerOf2Ceil(
                     memberWidths.lookup(out)));
          arg = broadcast(arg, shaped({span, n}, elem(arg.getType())),
                          x.axis == Axis::Token ? 0 : 1);
        }
      } else if (sharedIdx) {
        if (x.axis == Axis::Owner)
          arg = hoistedUniform(arg);
        role = llvm::any_of(inputs,
                            [](Fragment f) { return f.axis == Axis::Token; })
                   ? Axis::Token
                   : Axis::Scalar;
      } else if (role == Axis::Both)
        arg = plane(x);
      args.push_back(arg);
      if (auto rt = dyn_cast<RankedTensorType>(arg.getType());
          rt && (!dst || !isa<RankedTensorType>(dst) ||
                 rt.getRank() > cast<RankedTensorType>(dst).getRank()))
        dst = rt;
      else if (!dst)
        dst = arg.getType();
    }
    if (!paired)
      role = isa<RankedTensorType>(dst) ? Axis::Token : Axis::Scalar;
    return args;
  };
  // The handles are SSA operands so replacements automatically update the
  // inputs of contractions and of the online algebra across local rewrites.
  OpBuilder anchors(loop.getBody()->getTerminator());
  auto anchorsOp = anchors.create<UnrealizedConversionCastOp>(loc, TypeRange{},
                                                              ValueRange{});
  auto hold = [&](Value v) -> unsigned {
    unsigned n = anchorsOp->getNumOperands();
    anchorsOp->insertOperands(n, v);
    return n;
  };
  auto saved = [&](unsigned i) { return anchorsOp->getOperand(i); };
  struct UpdateOperands {
    unsigned weights, values;
    bool masked;
    Value view;
    int64_t axis = 0;
    SmallVector<Value> coords;
  };
  DenseMap<Operation *, UpdateOperands> updates;
  for (Value r : yielded) {
    Operation *comb = r.getDefiningOp();
    if (!paired || !comb->hasAttr("block.masked_dot_update"))
      continue;
    auto operands = *tileAccumulate(comb->getOperand(1), loop);
    auto rounding = operands.weights.getDefiningOp<arith::TruncFOp>();
    UpdateOperands info{hold(operands.weights),
                        hold(operands.values),
                        online && rounding &&
                            rounding.getIn() == online->weightVal,
                        {},
                        0,
                        {}};
    if (auto rd = operands.values.getDefiningOp<kir::OwnerSlice>();
        rd && llvm::all_of(rd.getOwnerIndices(), [&](Value v) {
          return v == loop.getInductionVar() || loop.isDefinedOutsideOfLoop(v);
        })) {
      info.view = rd.getOwnerView();
      info.axis = rd.getMemberAxis();
      for (auto v : rd.getOwnerIndices())
        info.coords.push_back(v == loop.getInductionVar() ? Value() : v);
    }
    updates.try_emplace(comb, std::move(info));
  }
  DenseMap<Operation *, std::pair<unsigned, unsigned>> dots;
  for (auto &site : loop.getBody()->without_terminator())
    if (site.hasAttr("block.pair_dot")) {
      auto operands = *tileDot(&site, loop);
      dots[&site] = {hold(operands.rows), hold(operands.tokens)};
    }
  unsigned score = 0, condition = 0;
  if (online) {
    score = hold(online->scoreVal);
    if (online->condVal)
      condition = hold(online->condVal);
  }
  if (onlineAnchor)
    onlineAnchor->walk([&](Operation *op) {
      if (op != onlineAnchor)
        folded.insert(op);
    });
  auto scope = b.create<scf::ExecuteRegionOp>(loc, TypeRange{});
  scope.getRegion().takeBody(loop.getRegion());
  b.setInsertionPoint(scope);
  auto publish = [&](Operation &old, Fragment f, PatternRewriter &rw) {
    auto cast = rw.create<UnrealizedConversionCastOp>(
        old.getLoc(), old.getResultTypes(), f.value);
    local[cast.getResult(0)] = f;
    rw.replaceOp(&old, cast.getResults());
    return success();
  };
  auto rescale = [&](Operation &old, PatternRewriter &rw) {
    Value sTile =
        paired ? plane(value(saved(score))) : singleMember(value(saved(score)));
    if (!isa<RankedTensorType>(sTile.getType()))
      sTile = broadcast(sTile, shaped({span}, b.getF32Type()));
    Value validMask;
    if (online->condVal) {
      Value cTile = paired ? plane(value(saved(condition)))
                           : singleMember(value(saved(condition)));
      validMask = broadcast(
          cTile, cast<RankedTensorType>(sTile.getType()).clone(b.getI1Type()));
    }
    if (!full) {
      Value domMask = paired ? live : any;
      validMask = validMask
                      ? Value(b.create<arith::AndIOp>(loc, validMask, domMask))
                      : domMask;
    }
    Value negInfTile = broadcast(scalar(-INFINITY), sTile.getType());
    Value sMasked = validMask ? select(validMask, sTile, negInfTile) : sTile;
    Value mPrev = l.getRegionIterArgs()[0];
    if (needLoopSeen) {
      Value seenPrev = l.getRegionIterArgs()[1];
      Value rowValid =
          validMask ? broadcast(reduce(castElement(validMask, b.getI32Type()),
                                       "max", paired ? 1 : 0),
                                seenPrev.getType())
                    : broadcast(b.create<arith::ConstantIntOp>(loc, 1, 32),
                                seenPrev.getType());
      onlineSeenNew = b.create<arith::OrIOp>(loc, seenPrev, rowValid);
    }
    Value mPanel = broadcast(reduce(sMasked, "max", paired ? tokAxis : 0),
                             mPrev.getType());
    onlineMNew =
        b.create<arith::MaxNumFOp>(loc, mPrev, mPanel, online->maxFlags);
    Value negInfRow = broadcast(scalar(-INFINITY), onlineMNew.getType());
    Value zeroRow = broadcast(scalar(0.f), onlineMNew.getType());
    Value prevNegInf = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                               mPrev, negInfRow);
    Value allMasked = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                              onlineMNew, negInfRow);
    Value mSafe = select(allMasked, zeroRow, onlineMNew);
    Value mDiff = b.create<arith::SubFOp>(loc, mPrev, mSafe, online->subFlags);
    if (hoistedScaleRow) {
      mDiff = b.create<arith::MulFOp>(loc, mDiff, hoistedScaleRow,
                                      online->scaleFlags);
    } else if (online->scaleVal) {
      Value sRow = broadcast(value(online->scaleVal).value, mDiff.getType());
      mDiff = b.create<arith::MulFOp>(loc, mDiff, sRow, online->scaleFlags);
      if (!online->isExp2 && onlineUseExp2)
        mDiff = b.create<arith::MulFOp>(
            loc, mDiff, broadcast(scalar(1.4426950408889634f), mDiff.getType()),
            online->expFlags);
    } else if (!online->isExp2 && onlineUseExp2) {
      mDiff = b.create<arith::MulFOp>(
          loc, mDiff, broadcast(scalar(1.4426950408889634f), mDiff.getType()),
          online->expFlags);
    }
    Value rawAlpha =
        onlineUseExp2
            ? Value(b.create<math::Exp2Op>(loc, mDiff, online->expFlags))
            : Value(b.create<math::ExpOp>(loc, mDiff, online->expFlags));
    onlineAlpha = select(prevNegInf, zeroRow, rawAlpha);
    Value mSafeTile =
        paired ? plane({mSafe, Axis::Owner})
               : broadcast(singleMember({mSafe, Axis::Owner}), sTile.getType());
    Value sShift =
        b.create<arith::SubFOp>(loc, sTile, mSafeTile, online->subFlags);
    if (hoistedScaleTile) {
      sShift = b.create<arith::MulFOp>(loc, sShift, hoistedScaleTile,
                                       online->scaleFlags);
    } else if (online->scaleVal) {
      auto sFrag = value(online->scaleVal);
      Value sTileScale = paired
                             ? plane(sFrag)
                             : broadcast(singleMember(sFrag), sShift.getType());
      sShift = b.create<arith::MulFOp>(loc, sShift,
                                       broadcast(sTileScale, sShift.getType()),
                                       online->scaleFlags);
      if (!online->isExp2 && onlineUseExp2)
        sShift = b.create<arith::MulFOp>(
            loc, sShift,
            broadcast(scalar(1.4426950408889634f), sShift.getType()),
            online->expFlags);
    } else if (!online->isExp2 && onlineUseExp2) {
      sShift = b.create<arith::MulFOp>(
          loc, sShift, broadcast(scalar(1.4426950408889634f), sShift.getType()),
          online->expFlags);
    }
    Value wRaw =
        onlineUseExp2
            ? Value(b.create<math::Exp2Op>(loc, sShift, online->expFlags))
            : Value(b.create<math::ExpOp>(loc, sShift, online->expFlags));
    Value zeroTile = broadcast(scalar(0.f), sTile.getType());
    Value wTile = validMask ? select(validMask, wRaw, zeroTile) : wRaw;

    return publish(old, {wTile, paired ? Axis::Both : Axis::Token}, rw);
  };
  auto projectIf = [&](scf::IfOp br, PatternRewriter &rw) {
    if (br.getOperation() == onlineAnchor)
      return rescale(*br, rw);
    if (folded.contains(br))
      return failure();
    SmallVector<Value> results;
    for (auto [res, x, y] :
         llvm::zip_equal(br.getResults(), br.thenYield().getOperands(),
                         br.elseYield().getOperands())) {
      SmallVector<Fragment, 3> tri{value(br.getCondition()), value(x),
                                   value(y)};
      Axis role = combineRole(tri);
      Type dst;
      auto args = promoteInputs(tri, res, role, dst);
      Type ty = elem(res.getType());
      if (ty.isIndex())
        ty = b.getI64Type();
      if (auto shaped = dyn_cast<RankedTensorType>(dst))
        ty = shaped.clone(ty);
      Value selected =
          select(args[0], broadcast(args[1], ty), broadcast(args[2], ty));
      auto cast = rw.create<UnrealizedConversionCastOp>(
          br.getLoc(), res.getType(), selected);
      local[cast.getResult(0)] = {selected, role};
      results.push_back(cast.getResult(0));
    }
    rw.replaceOp(br, results);
    return success();
  };
  auto projectRead = [&](Operation &old, bool slice, PatternRewriter &rw) {
    if (folded.contains(&old))
      return failure();
    auto view = old.getOperand(0);
    SmallVector<Value> coords;
    SmallVector<int64_t> axes;
    for (auto v : old.getOperands().drop_front()) {
      auto ix = widen(coordinate(v));
      coords.push_back(broadcast(ix, tokenType));
      axes.push_back(0);
    }
    if (slice && access.panel) {
      SmallVector<Value> outer;
      for (auto v : old.getOperands().drop_front())
        outer.push_back(widen(coordinate(v)));
      auto n = shape(view)[old.getAttrOfType<IntegerAttr>("axis").getInt()];
      if (Value tile = access.panel(*this, old, outer, base, span, n)) {
        bool keepDirect = full || !loop->hasAttr("block.repair_masked_nan");
        if (keepDirect) {
          return publish(old, {tile, Axis::Token}, rw);
        } else {
          auto zero = castElement(scalar(0), elem(tile.getType()));
          auto maskType =
              cast<RankedTensorType>(tile.getType()).clone(b.getI1Type());
          return publish(old,
                         {select(broadcast(any, maskType, 0), tile,
                                 broadcast(zero, tile.getType())),
                          Axis::Token},
                         rw);
        }
      }
    }
    Value accessMask = any;
    if (slice) {
      auto ax = old.getAttrOfType<IntegerAttr>("axis").getInt(),
           n = shape(view)[ax];
      int64_t padded = std::max<int64_t>(1, llvm::PowerOf2Ceil(n));
      Value k = lanes(padded);
      coords.insert(coords.begin() + ax, k);
      axes.insert(axes.begin() + ax, 1);
      auto m = shaped({span, padded}, b.getI1Type());
      accessMask = broadcast(any, m, 0);
      if (padded != n) {
        auto within = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, k,
                                              like(integer(n), k.getType()));
        accessMask =
            b.create<arith::AndIOp>(loc, accessMask, broadcast(within, m, 1));
      }
    }
    bool whole =
        full &&
        (!slice || llvm::isPowerOf2_64(shape(
                       view)[old.getAttrOfType<IntegerAttr>("axis").getInt()]));
    return publish(
        old,
        {read(view, address(view, coords, axes), whole ? Value() : accessMask),
         Axis::Token},
        rw);
  };
  auto slice = [&](kir::OwnerSlice read, PatternRewriter &rw) {
    return read.getStoredMember() ? failure() : projectRead(*read, true, rw);
  };
  auto load = [&](memref::LoadOp read, PatternRewriter &rw) {
    return projectRead(*read, false, rw);
  };
  auto splat = [&](kir::OwnerLaneSplat old, PatternRewriter &rw) {
    if (folded.contains(old))
      return failure();
    auto x = value(old.getSplatValue());
    int64_t n =
        std::max<int64_t>(1, llvm::PowerOf2Ceil(memberWidths.lookup(old->getResult(0))));
    return publish(
        *old,
        {broadcast(singleMember(x),
                   shaped({span, n}, elem(old->getResult(0).getType())), 0),
         Axis::Token},
        rw);
  };
  auto sum = [&](kir::OwnerLaneSum old, PatternRewriter &rw) {
    if (folded.contains(old))
      return failure();
    auto it = dots.find(old);
    if (it == dots.end())
      return publish(
          *old, {reduce(value(old.getMembers()).value, "sum", 1), Axis::Token},
          rw);
    auto [r, k] = it->second;
    Value result =
        transMma
            ? dot(value(saved(k)).value, hoistedTransQ.lookup(saved(r)), false)
            : dot(value(saved(r)).value, value(saved(k)).value, true);
    return publish(*old, {result, Axis::Both}, rw);
  };
  auto literal = [&](arith::ConstantOp c, PatternRewriter &rw) {
    return publish(*c, {constant(c), Axis::Scalar}, rw);
  };
  auto math = [&](Operation *site, PatternRewriter &rw) {
    auto &old = *site;
    if (site == onlineAnchor)
      return rescale(old, rw);
    if (folded.contains(site))
      return failure();
    auto out = site->getResult(0);
    SmallVector<Fragment> inputs;
    for (Value v : old.getOperands())
      inputs.push_back(value(v));
    Axis role = combineRole(inputs);
    Type dst;
    auto args = promoteInputs(inputs, out, role, dst);
    auto ty = elem(out.getType());
    if (ty.isIndex())
      ty = b.getI64Type();
    if (auto s = dyn_cast<RankedTensorType>(dst))
      ty = s.clone(ty);
    return publish(old, {apply(old, args, ty), role}, rw);
  };
  RewritePatternSet patterns(fn.getContext());
  auto *ctx = fn.getContext();
  patterns.add<PanelProjection<memref::LoadOp>>(ctx, 1, load);
  patterns.add<PanelProjection<kir::OwnerSlice, OpInterfaceRewritePattern>>(
      ctx, 1, slice);
  patterns.add<PanelProjection<kir::OwnerLaneSplat, OpInterfaceRewritePattern>>(
      ctx, 1, splat);
  patterns.add<PanelProjection<kir::OwnerLaneSum, OpInterfaceRewritePattern>>(
      ctx, 1, sum);
  patterns.add<PanelProjection<arith::ConstantOp>>(ctx, 1, literal);
  patterns.add<PanelProjection<scf::IfOp>>(ctx, 1, projectIf);
  patterns.add<PanelElementwise>(ctx, math);
  walkAndApplyPatterns(scope, FrozenRewritePatternSet(std::move(patterns)));
  SmallVector<Value> next;
  unsigned onlineHead = online ? (needLoopSeen ? 2u : 1u) : 0u;
  if (online) {
    next.push_back(onlineMNew);
    if (needLoopSeen)
      next.push_back(onlineSeenNew);
  }
  auto accIterArgs = l.getRegionIterArgs().drop_front(onlineHead);
  for (auto [idx, ret, rawAcc] : llvm::enumerate(yielded, accIterArgs)) {
    auto *comb = ret.getDefiningOp();
    auto combFlags = intentdsl::kir::getFastMathFlags(comb);
    bool isMatCarry = carryTransposed[idx];
    Value acc =
        online ? Value(b.create<arith::MulFOp>(
                     loc, rawAcc,
                     broadcast(onlineAlpha, rawAcc.getType(),
                               isMatCarry ? 1 : 0),
                     combFlags & (online->subFlags | online->expFlags)))
               : rawAcc;
    auto rhs = comb->getOperand(1);
    if (paired && comb->hasAttr("block.masked_dot_update")) {
      const auto &inputs = updates.find(comb)->second;
      auto w = plane(value(saved(inputs.weights)));
      auto v = value(saved(inputs.values)).value;
      auto zero = castElement(scalar(0), elem(w.getType()));
      bool alreadyMasked=inputs.masked;
      auto guarded = (full || alreadyMasked)
                         ? w
                         : select(live, w, broadcast(zero, w.getType()));
      auto w16 = castElement(guarded, elem(v.getType()));
      if (loop->hasAttr("block.ordered_members")) {
        // QK has already issued across independent owners and tokens. Consume
        // its rounded scores in source order for an explicitly ordered PV
        // carry. Select the previous carry for tail tokens, even for NaN/Inf.
        auto replay = b.create<scf::ForOp>(loc, integer(0), integer(span),
                                           integer(1), ValueRange{acc});
        replay->setAttr(symbol("runtime_range"), b.getUnitAttr());
        b.setInsertionPointToStart(replay.getBody());
        Value j = castElement(replay.getInductionVar(), b.getI32Type());
        auto extract = [&](Value tile, unsigned axis) -> Value {
          auto ty = cast<RankedTensorType>(tile.getType());
          int64_t length = ty.getDimSize(1 - axis);
          if (access.nativeTileGather) {
            SmallVector<int64_t> dims(ty.getShape());
            dims[axis] = 1;
            auto ids = broadcast(j, shaped(dims, b.getI32Type()));
            return reshapeTile(tileGather(tile, ids, axis), {length});
          }
          // Selecting a single lane in the integer representation also
          // preserves NaN payloads and negative zeros on targets without
          // a register gather.
          Value lane = lanes(span);
          Value isJ = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                              lane, like(widen(j), lane.getType()));
          auto bits = IntegerType::get(b.getContext(), ty.getElementTypeBitWidth());
          auto bitTy = ty.clone(bits);
          Value raw = b.create<arith::BitcastOp>(loc, bitTy, tile);
          Value singled = select(broadcast(isJ, ty.clone(b.getI1Type()), axis),
                                 raw, broadcast(castElement(integer(0), bits), bitTy));
          // Every index but one contributes zero.
          Value wide = singled;
          if (bits.getWidth() < 32)
            wide = b.create<arith::ExtUIOp>(loc, ty.clone(b.getI32Type()), singled);
          Value one = reduce(wide, "sum", axis);
          if (bits.getWidth() < 32)
            one = b.create<arith::TruncIOp>(loc, shaped({length}, bits), one);
          return b.create<arith::BitcastOp>(loc, shaped({length}, ty.getElementType()), one);
        };
        Value wj = castElement(extract(w16, 1), b.getF32Type());
        Value vj = castElement(extract(v, 0), b.getF32Type());
        Value cur = replay.getRegionIterArgs().front();
        Value product = b.create<arith::MulFOp>(
            loc, broadcast(wj, cur.getType(), 0), broadcast(vj, cur.getType(), 1),
            kir::getFastMathFlags(rhs.getDefiningOp()));
        Value updated = b.create<arith::AddFOp>(loc, cur, product, combFlags);
        if (!full) {
          Value lane = lanes(span);
          Value isJ = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                              lane, like(widen(j), lane.getType()));
          auto liveJ = reduce(b.create<arith::AndIOp>(
              loc, live, broadcast(isJ, live.getType(), 1)), "max", 1);
          updated = select(broadcast(liveJ, cast<RankedTensorType>(cur.getType()).clone(b.getI1Type()), 0),
                           updated, cur);
        }
        b.create<scf::YieldOp>(loc, ValueRange{updated});
        b.setInsertionPointAfter(replay);
        next.push_back(replay.getResult(0));
      } else if (!loop->hasAttr("block.repair_masked_nan")) {
        if (isMatCarry) {
          auto vTy = cast<RankedTensorType>(v.getType());
          Value vt =
              op("transpose", v,
                 shaped({vTy.getDimSize(1), vTy.getDimSize(0)},
                        vTy.getElementType()))
                  ->getResult(0);
          next.push_back(dot(vt, w16, false, acc));
        } else {
          next.push_back(dot(w16, v, false, acc));
        }
      } else {
        bool canRereadV=bool(inputs.view);
        SmallVector<Value> vOuter;
        for (auto v:inputs.coords) vOuter.push_back(v ? widen(coordinate(v)) : Value());
        auto eTy = elem(v.getType());
        auto zElem = castElement(scalar(0), eTy);
        auto zW = broadcast(zElem, w16.getType());
        auto zV = broadcast(zElem, v.getType());
        auto diffW = b.create<arith::SubFOp>(loc, w16, w16);
        auto diffV = b.create<arith::SubFOp>(loc, v, v);
        auto finW =
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, diffW, zW);
        auto finV =
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, diffV, zV);
        auto nfW =
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNE, diffW, zW);
        auto nfV =
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNE, diffV, zV);
        auto hasNf = b.create<arith::OrIOp>(
            loc, reduce(reduce(nfW, "max", 1), "max", 0),
            reduce(reduce(nfV, "max", 1), "max", 0));
        Value fast =
            dot(select(finW, w16, zW), select(finV, v, zV), false, acc);
        auto fix = b.create<scf::IfOp>(loc, fast.getType(), hasNf, true);
        b.setInsertionPointToStart(fix.thenBlock());
        auto c0 = b.create<arith::ConstantIntOp>(loc, 0, 32),
             cSpan = b.create<arith::ConstantIntOp>(loc, span, 32),
             c1 = b.create<arith::ConstantIntOp>(loc, 1, 32);
        auto fixLoop = b.create<scf::ForOp>(loc, c0, cSpan, c1, ValueRange{fast});
        fixLoop->setAttr(symbol("runtime_range"), b.getUnitAttr());
        b.setInsertionPointToStart(fixLoop.getBody());
        Value cur = fixLoop.getRegionIterArgs()[0];
        Value j64 = b.create<arith::ExtSIOp>(loc, b.getI64Type(),
                                             fixLoop.getInductionVar());
        auto tokAxis = lanes(span);
        auto isJ = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                           tokAxis, like(j64, tokAxis.getType()));
        auto isJW = broadcast(isJ, live.getType(), 1);
        auto liveJ = reduce(b.create<arith::AndIOp>(loc, live, isJW), "max", 1);
        auto wJ = castElement(reduce(select(isJW, w16, zW), "sum", 1),
                              b.getF32Type());
        Value vJ;
        if (canRereadV) {
          Value view = inputs.view;
          int64_t ax = inputs.axis;
          int64_t n = shape(view)[ax];
          int64_t padded = std::max<int64_t>(1, llvm::PowerOf2Ceil(n));
          Value tokJ = b.create<arith::AddIOp>(loc, widen(base), j64);
          SmallVector<Value> coordsJ;
          SmallVector<int64_t> axesJ;
          for (Value oc : vOuter) {
            coordsJ.push_back(oc ? oc : tokJ);
            axesJ.push_back(-1);
          }
          Value kAxis = lanes(padded);
          coordsJ.insert(coordsJ.begin() + ax, kAxis);
          axesJ.insert(axesJ.begin() + ax, 0);
          Value anyJ = reduce(b.create<arith::AndIOp>(loc, any, isJ), "max", 0);
          Value maskJ = broadcast(anyJ, shaped({padded}, b.getI1Type()));
          if (padded != n) {
            Value within = b.create<arith::CmpIOp>(
                loc, arith::CmpIPredicate::slt, kAxis,
                like(integer(n), kAxis.getType()));
            maskJ = b.create<arith::AndIOp>(loc, maskJ, within);
          }
          vJ = castElement(read(view, address(view, coordsJ, axesJ), maskJ),
                           b.getF32Type());
        } else {
          auto isJV = broadcast(
              isJ, cast<RankedTensorType>(v.getType()).clone(b.getI1Type()), 0);
          vJ = castElement(reduce(select(isJV, v, zV), "sum", 0),
                           b.getF32Type());
        }
        auto accMaskTy =
            cast<RankedTensorType>(cur.getType()).clone(b.getI1Type());
        auto classify = [&](Value vec, int axis) {
          auto z1 = broadcast(scalar(0.f), vec.getType());
          auto p1 = broadcast(scalar(INFINITY), vec.getType());
          auto n1 = broadcast(scalar(-INFINITY), vec.getType());
          auto lift = [&](Value p) { return broadcast(p, accMaskTy, axis); };
          Value nan = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNE,
                                              vec, vec);
          Value notNan = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                                 vec, vec);
          Value pinf = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                               vec, p1);
          Value ninf = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                               vec, n1);
          Value inf = b.create<arith::OrIOp>(loc, pinf, ninf);
          Value zero = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ,
                                               vec, z1);
          Value nz = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNE,
                                             vec, z1);
          Value mx = b.create<arith::MaxNumFOp>(loc, vec, z1);
          Value pos = b.create<arith::AndIOp>(
              loc, nz,
              b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, mx, vec));
          Value neg = b.create<arith::AndIOp>(
              loc, b.create<arith::AndIOp>(loc, notNan, nz),
              b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, mx, z1));
          return std::tuple{lift(nan),  lift(pinf), lift(ninf), lift(inf),
                            lift(zero), lift(pos),  lift(neg)};
        };
        auto [wNan, wPInf, wNInf, wInf, wZero, wPos, wNeg] = classify(wJ, 0);
        auto [vNan, vPInf, vNInf, vInf, vZero, vPos, vNeg] = classify(vJ, 1);
        auto and2 = [&](Value a, Value c) -> Value {
          return b.create<arith::AndIOp>(loc, a, c);
        };
        auto or2 = [&](Value a, Value c) -> Value {
          return b.create<arith::OrIOp>(loc, a, c);
        };
        auto live2D = broadcast(liveJ, accMaskTy, 0);
        auto termPInf = and2(
            live2D,
            or2(or2(and2(wPInf, vPos), and2(wPos, vPInf)),
                or2(and2(wNInf, vNeg), and2(wNeg, vNInf))));
        auto termNInf = and2(
            live2D,
            or2(or2(and2(wPInf, vNeg), and2(wPos, vNInf)),
                or2(and2(wNInf, vPos), and2(wNeg, vPInf))));
        auto termNan = and2(
            live2D,
            or2(or2(wNan, vNan), or2(and2(wInf, vZero), and2(wZero, vInf))));
        auto pInfAcc = broadcast(scalar(INFINITY), cur.getType());
        auto nInfAcc = broadcast(scalar(-INFINITY), cur.getType());
        auto nanAcc = broadcast(scalar(NAN), cur.getType());
        auto badP = and2(
            termPInf,
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, cur,
                                    nInfAcc));
        auto badN = and2(
            termNInf,
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, cur,
                                    pInfAcc));
        auto stayNan =
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UNE, cur, cur);
        cur = select(termPInf, pInfAcc, cur);
        cur = select(termNInf, nInfAcc, cur);
        cur = select(or2(or2(termNan, stayNan), or2(badP, badN)), nanAcc, cur);
        b.create<scf::YieldOp>(loc, ValueRange{cur});
        b.setInsertionPointAfter(fixLoop);
        b.create<scf::YieldOp>(loc, fixLoop.getResults());
        b.setInsertionPointToStart(fix.elseBlock());
        b.create<scf::YieldOp>(loc, ValueRange{fast});
        b.setInsertionPointAfter(fix);
        next.push_back(fix.getResult(0));
      }
    } else {
      bool max = isa<arith::MaxNumFOp>(comb);
      auto x = paired ? plane(value(rhs)) : singleMember(value(rhs));
      Value keep = paired ? live : any;
      if (!isa<RankedTensorType>(x.getType()))
        x = broadcast(x, shaped({span}, elem(x.getType())));
      Value term =
          full ? x
               : select(keep, x,
                        broadcast(scalar(max ? -INFINITY : 0.f), x.getType()));
      auto partial = reduce(term, max ? "max" : "sum", paired ? tokAxis : 0);
      if (!paired && isa<ShapedType>(rhs.getType()))
        partial = broadcast(partial, acc.getType(), 1);
      else
        partial = broadcast(partial, acc.getType());
      next.push_back(
          max ? Value(b.create<arith::MaxNumFOp>(loc, acc, partial, combFlags))
              : Value(b.create<arith::AddFOp>(loc, acc, partial, combFlags)));
    }
  }
  b.setInsertionPointAfter(scope);
  scope.erase();
  b.create<scf::YieldOp>(loc, next);
  if (paired && fn->getAttrOfType<StringAttr>("kir.matmul_precision") != "high")
    guardMaskedDots(*this, l);
  b.setInsertionPointAfter(l);
  auto restoreOrientation = [&](Value res, unsigned i) -> Value {
    if (!carryTransposed[i])
      return res;
    auto rt = cast<RankedTensorType>(res.getType());
    return op("transpose", res,
              shaped({rt.getDimSize(1), rt.getDimSize(0)}, rt.getElementType()))
        ->getResult(0);
  };
  if (!online) {
    SmallVector<Value> out;
    for (auto [i, v] : llvm::enumerate(l.getResults()))
      out.push_back(restoreOrientation(v, i));
    return out;
  }
  Value finalM = l.getResult(0);
  auto rowI64Ty = shaped({rows}, b.getI64Type());
  auto rowI1Ty = shaped({rows}, b.getI1Type());
  Value hasValid;
  if (needLoopSeen) {
    Value finalSeen = l.getResult(1);
    Value zeroSeen = broadcast(b.create<arith::ConstantIntOp>(loc, 0, 32),
                               finalSeen.getType());
    hasValid = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, finalSeen,
                                       zeroSeen);
  } else {
    Value loRow = broadcast(widen(lower), rowI64Ty);
    Value hiRow = broadcast(widen(upper), rowI64Ty);
    hasValid =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, loRow, hiRow);
    if (online->causalUpper) {
      Value cuRow = broadcast(widen(at(online->causalUpper, parent)), rowI64Ty);
      Value zeroI64 = broadcast(integer(0), rowI64Ty);
      Value cuOk = b.create<arith::CmpIOp>(
          loc,
          online->causalInclusive ? arith::CmpIPredicate::sge
                                  : arith::CmpIPredicate::sgt,
          cuRow, zeroI64);
      hasValid = b.create<arith::AndIOp>(loc, hasValid, cuOk);
    }
    hasValid = broadcast(hasValid, rowI1Ty);
  }
  Value negInfM = broadcast(scalar(-INFINITY), finalM.getType());
  Value mIsNegInf =
      b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, finalM, negInfM);
  Value allValidNegInf = b.create<arith::AndIOp>(loc, hasValid, mIsNegInf);
  SmallVector<Value> outs{finalM};
  for (auto [idx, resVal] : llvm::enumerate(l.getResults().drop_front(onlineHead))) {
    Value res = resVal;
    res = restoreOrientation(res, idx);
    auto resTy = cast<RankedTensorType>(res.getType());
    Value nanMask = resTy.getRank() == 2
                        ? broadcast(allValidNegInf, resTy.clone(b.getI1Type()), 0)
                        : allValidNegInf;
    outs.push_back(b.create<arith::SelectOp>(
        loc, nanMask, broadcast(scalar(NAN), resTy), res));
  }
  return outs;
}
} // namespace intentdsl::block
