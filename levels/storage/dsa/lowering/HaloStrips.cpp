#include "OwnerRewrite.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/MathExtras.h"
#include <numeric>

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
namespace {
using namespace mlir;

struct View {
  Value base;
  Type element;
  DenseI64ArrayAttr shape, strides;
  int64_t alias;
};

std::optional<View> boundView(func::FuncOp fn, Value base) {
  auto arg = dyn_cast<BlockArgument>(base);
  auto type = dyn_cast<MemRefType>(base.getType());
  if (!arg || arg.getOwner() != &fn.front() || !type || type.getRank() < 1 ||
      !type.getElementType().isIntOrFloat())
    return {};
  unsigned slot = arg.getArgNumber();
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides");
  auto alias = fn.getArgAttrOfType<IntegerAttr>(slot, "block.alias_group");
  if (!shape || !strides || shape.size() != size_t(type.getRank()) ||
      strides.size() != shape.size() || !alias || alias.getInt() < 0)
    return {};
  for (size_t i = 0; i < shape.size(); ++i)
    if (shape[i] <= 0 || strides[i] <= 0)
      return {};
  return View{base, type.getElementType(), shape, strides, alias.getInt()};
}

struct Shift {
  int64_t target = 0, other = 0, lo = 0, hi = 0;
};

std::optional<Shift> analyzeShift(Value v, Value target, Value other, unsigned d = 0) {
  if (d > 24)
    return {};
  if (v == target)
    return Shift{1, 0, 0, 0};
  if (other && v == other)
    return Shift{0, 1, 0, 0};
  if (auto c = getConstantIntValue(v))
    return Shift{0, 0, *c, *c};
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    auto lb = loop && arg == loop.getInductionVar() ? getConstantIntValue(loop.getLowerBound()) : std::nullopt;
    auto ub = loop ? getConstantIntValue(loop.getUpperBound()) : std::nullopt;
    auto st = loop ? getConstantIntValue(loop.getStep()) : std::nullopt;
    if (!lb || !ub || !st || *st <= 0 || *lb >= *ub)
      return {};
    return Shift{0, 0, *lb, *lb + ((*ub - 1 - *lb) / *st) * (*st)};
  }
  if (auto cast = v.getDefiningOp<arith::IndexCastOp>())
    return analyzeShift(cast.getIn(), target, other, d + 1);
  if (auto add = v.getDefiningOp<arith::AddIOp>()) {
    auto a = analyzeShift(add.getLhs(), target, other, d + 1);
    auto b = analyzeShift(add.getRhs(), target, other, d + 1);
    int64_t lo = 0, hi = 0;
    if (!a || !b || a->target + b->target > 1 || a->other + b->other > 1 ||
        llvm::AddOverflow(a->lo, b->lo, lo) || llvm::AddOverflow(a->hi, b->hi, hi))
      return {};
    return Shift{a->target + b->target, a->other + b->other, lo, hi};
  }
  if (auto sub = v.getDefiningOp<arith::SubIOp>()) {
    auto a = analyzeShift(sub.getLhs(), target, other, d + 1);
    auto b = analyzeShift(sub.getRhs(), target, other, d + 1);
    int64_t lo = 0, hi = 0;
    if (!a || !b || b->target || b->other ||
        llvm::SubOverflow(a->lo, b->hi, lo) || llvm::SubOverflow(a->hi, b->lo, hi))
      return {};
    return Shift{a->target, a->other, lo, hi};
  }
  return {};
}

bool isInvariant(Value v, Value wArg, Value hArg) {
  llvm::SmallDenseSet<Value, 16> seen;
  SmallVector<Value, 8> work{v};
  while (!work.empty()) {
    Value cur = work.pop_back_val();
    if (!cur || !seen.insert(cur).second)
      continue;
    if (cur == wArg || (hArg && cur == hArg))
      return false;
    if (Operation *def = cur.getDefiningOp())
      llvm::append_range(work, def->getOperands());
  }
  return true;
}

unsigned matchBoundMask(Value leaf, Value coord, int64_t dim) {
  auto cmp = leaf.getDefiningOp<arith::CmpIOp>();
  if (!cmp)
    return 0;
  using P = arith::CmpIPredicate;
  P pred = cmp.getPredicate();
  Value lhs = cmp.getLhs(), rhs = cmp.getRhs();
  if (rhs == coord) {
    std::swap(lhs, rhs);
    pred = pred == P::slt ? P::sgt : pred == P::sle ? P::sge
         : pred == P::sgt ? P::slt : pred == P::sge ? P::sle
         : pred == P::ult ? P::ugt : pred == P::ule ? P::uge
         : pred == P::ugt ? P::ult : pred == P::uge ? P::ule : pred;
  }
  auto c = lhs == coord ? getConstantIntValue(rhs) : std::nullopt;
  if (!c)
    return 0;
  if ((pred == P::sge && *c == 0) || (pred == P::sgt && *c == -1))
    return 1;
  if ((pred == P::slt && *c == dim) || (pred == P::sle && *c == dim - 1))
    return 2;
  if ((pred == P::ult && *c == dim) || (pred == P::ule && *c == dim - 1))
    return 3;
  return 0;
}

int64_t scratchTiles(Operation &op, const LocalSupply &caps,
                     const compilerinfra::TargetProfile &profile) {
  if (isa<math::ExpOp, math::Exp2Op, math::LogOp, arith::MinimumFOp>(op))
    return 1;
  if (isa<arith::MaxNumFOp, arith::MinNumFOp>(op))
    return 3;
  if (isa<math::SqrtOp, arith::DivFOp>(op)) {
    if (caps.approxScratch)
      if (auto b = caps.approxScratch(&op, profile))
        return llvm::divideCeil(*b, int64_t(sizeof(float)));
    return 6;
  }
  return 0;
}

bool supportsLocalMap(Operation &op, const llvm::DenseSet<Value> &vecs) {
  if (op.getNumResults() != 1)
    return false;
  Type out = op.getResult(0).getType();
  auto vec = [&](Value v) { return vecs.contains(v); };
  if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
          arith::MaxNumFOp, arith::MinNumFOp>(op))
    return out.isF32() && (vec(op.getOperand(0)) || vec(op.getOperand(1)));
  if (isa<arith::MinimumFOp>(op))
    return out.isF32() && (vec(op.getOperand(0)) != vec(op.getOperand(1)));
  if (isa<math::SqrtOp, math::ExpOp, math::Exp2Op, math::LogOp>(op))
    return out.isF32() && vec(op.getOperand(0));
  if (isa<arith::ExtFOp>(op))
    return out.isF32() && (op.getOperand(0).getType().isF16() ||
                           op.getOperand(0).getType().isBF16()) && vec(op.getOperand(0));
  if (isa<arith::TruncFOp>(op))
    return (out.isF16() || out.isBF16()) && op.getOperand(0).getType().isF32() && vec(op.getOperand(0));
  return false;
}

struct HaloSource {
  View view;
  SmallVector<Value, 4> outer;
  TypedAttr pad;
  int64_t minDH = 0, maxDH = 0, minDW = 0, maxDW = 0;
};

struct HaloSite {
  unsigned source;
  Value idxH, idxW;
  bool widen = false, shiftW = false;
};

struct HaloPlan {
  bool use2D = false, bf16Scratch = false, alignTap = false;
  int64_t tileH = 1, lanes = 64, pitchW = 64, scratchTiles = 0;
  Type tapElem;
  View output;
  memref::StoreOp store;
  SmallVector<HaloSource, 2> sources;
  llvm::DenseMap<Operation *, HaloSite> sites;
  llvm::SmallMapVector<Value, View, 4> stagedScalars;
  SmallVector<Operation *, 8> temporaries;
  llvm::DenseMap<Operation *, Operation *> publications;
  llvm::DenseSet<Value> liveScalars;
};

std::optional<HaloPlan> planHalo(Operation *space, func::FuncOp fn,
                                 const LocalSupply &caps,
                                 const compilerinfra::TargetProfile &profile,
                                 bool use2D) {
  Block &owner = space->getRegion(0).front();
  auto axes = space->getAttrOfType<DenseI64ArrayAttr>("axes");
  unsigned rank = owner.getNumArguments();
  if (!axes || axes.size() != rank || rank < (use2D ? 2u : 1u))
    return {};
  for (unsigned i = 0; i < rank; ++i)
    if (axes[i] != int64_t(i))
      return {};
  auto stores = llvm::to_vector<2>(owner.getOps<memref::StoreOp>());
  if (stores.size() != 1 || stores[0].getIndices() != owner.getArguments())
    return {};
  auto outView = boundView(fn, stores[0].getMemRef());
  if (!outView || outView->strides[rank - 1] != 1 ||
      (use2D && outView->strides[rank - 2] != outView->shape[rank - 1]))
    return {};

  HaloPlan plan;
  plan.use2D = use2D;
  plan.output = *outView;
  plan.store = stores[0];
  Value wArg = owner.getArgument(rank - 1), hArg = use2D ? owner.getArgument(rank - 2) : Value{};
  int64_t H = use2D ? outView->shape[rank - 2] : 1, W = outView->shape[rank - 1];
  bool hasShift = false;
  llvm::DenseSet<Operation *> skipOps;
  llvm::DenseSet<Value> vecs;
  llvm::SmallMapVector<Value, View, 4> scalarViews;

  auto addHalo = [&](Operation *site, View sv, ValueRange idx, TypedAttr pad,
                     bool widen, scf::IfOp guard) -> bool {
    unsigned sr = idx.size(), outerEnd = sr - (use2D ? 2 : 1);
    if (sr < (use2D ? 2u : 1u) || sv.alias == outView->alias || sv.strides[sr - 1] != 1 ||
        (use2D && sv.strides[sr - 2] != sv.shape[sr - 1]))
      return false;
    auto sw = analyzeShift(idx[sr - 1], wArg, hArg);
    auto sh = use2D ? analyzeShift(idx[sr - 2], hArg, wArg) : std::optional<Shift>(Shift{});
    if (!sw || sw->target != 1 || sw->other != 0 || !sh || (use2D && (sh->target != 1 || sh->other != 0)))
      return false;
    SmallVector<Value, 4> outer;
    for (unsigned d = 0; d < outerEnd; ++d) {
      Operation *def = idx[d].getDefiningOp();
      auto ba = dyn_cast<BlockArgument>(idx[d]);
      if (!isInvariant(idx[d], wArg, hArg) || (def && def->getBlock() != &owner) ||
          (ba && ba.getOwner() != &owner && ba.getOwner() != &fn.front()))
        return false;
      outer.push_back(idx[d]);
    }
    int64_t srcW = sv.shape[sr - 1], srcH = use2D ? sv.shape[sr - 2] : 1;
    bool reqW = sw->lo < 0 || W - 1 + sw->hi >= srcW;
    bool reqH = use2D && (sh->lo < 0 || H - 1 + sh->hi >= srcH);
    if (guard) {
      SmallVector<Value, 4> work{guard.getCondition()};
      unsigned maskW = 0, maskH = 0;
      while (!work.empty()) {
        Value cur = work.pop_back_val();
        if (auto a = cur.getDefiningOp<arith::AndIOp>()) {
          work.push_back(a.getLhs());
          work.push_back(a.getRhs());
          continue;
        }
        unsigned mw = matchBoundMask(cur, idx[sr - 1], srcW);
        unsigned mh = use2D ? matchBoundMask(cur, idx[sr - 2], srcH) : 0;
        if (!mw && !mh)
          return false;
        maskW |= mw;
        maskH |= mh;
      }
      if ((reqW && maskW != 3) || (reqH && maskH != 3))
        return false;
    } else if (reqW || reqH) {
      return false;
    }
    hasShift |= bool(guard) || sw->lo || sw->hi || sh->lo || sh->hi;
    unsigned sIdx = plan.sources.size();
    for (unsigned i = 0; i < plan.sources.size(); ++i)
      if (plan.sources[i].view.base == sv.base && plan.sources[i].outer == outer &&
          plan.sources[i].pad == pad)
        sIdx = i;
    if (sIdx == plan.sources.size())
      plan.sources.push_back({sv, outer, pad, sh->lo, sh->hi, sw->lo, sw->hi});
    else {
      auto &hs = plan.sources[sIdx];
      hs.minDH = std::min(hs.minDH, sh->lo); hs.maxDH = std::max(hs.maxDH, sh->hi);
      hs.minDW = std::min(hs.minDW, sw->lo); hs.maxDW = std::max(hs.maxDW, sw->hi);
    }
    bool shiftW = sw->lo != 0 || sw->hi != 0;
    if (shiftW) {
      if (plan.alignTap && plan.tapElem != sv.element)
        return false;
      plan.alignTap = true;
      plan.tapElem = sv.element;
    }
    plan.sites[site] = {sIdx, use2D ? idx[sr - 2] : Value{}, idx[sr - 1], widen, shiftW};
    vecs.insert(site->getResult(0));
    return true;
  };

  auto walk = owner.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (op == owner.getTerminator() || skipOps.contains(op))
      return WalkResult::advance();
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      if (ifOp.getNumResults() != 1 || ifOp.getElseRegion().empty() ||
          !llvm::hasSingleElement(*ifOp.elseBlock()))
        return WalkResult::interrupt();
      SmallVector<Operation *, 2> thenOps;
      for (Operation &in : ifOp.thenBlock()->without_terminator())
        thenOps.push_back(&in);
      auto load = !thenOps.empty() ? dyn_cast<memref::LoadOp>(thenOps[0]) : memref::LoadOp{};
      bool widen = thenOps.size() == 2 && isa<arith::ExtFOp>(thenOps[1]) &&
                   thenOps[1]->getOperand(0) == (load ? load.getResult() : Value{});
      if (!load || (thenOps.size() != 1 && !widen) ||
          ifOp.thenBlock()->getTerminator()->getOperand(0) !=
              (widen ? thenOps[1]->getResult(0) : load.getResult()))
        return WalkResult::interrupt();
      auto sv = boundView(fn, load.getMemRef());
      auto cst = ifOp.elseBlock()->getTerminator()->getOperand(0).getDefiningOp<arith::ConstantOp>();
      if (!sv || !cst)
        return WalkResult::interrupt();
      TypedAttr pad = cst.getValue();
      if (widen && pad.getType().isF32() && (sv->element.isF16() || sv->element.isBF16())) {
        APFloat f = cast<FloatAttr>(pad).getValue();
        bool loss = false;
        f.convert(sv->element.isF16() ? APFloat::IEEEhalf() : APFloat::BFloat(),
                  APFloat::rmNearestTiesToEven, &loss);
        if (loss && !f.isZero() && !f.isInfinity())
          return WalkResult::interrupt();
        pad = FloatAttr::get(sv->element, f);
      } else if (pad.getType() != sv->element) {
        return WalkResult::interrupt();
      }
      if (!addHalo(op, *sv, load.getIndices(), pad, widen, ifOp))
        return WalkResult::interrupt();
      ifOp.walk([&](Operation *in) { if (in != op) skipOps.insert(in); });
      return WalkResult::advance();
    }
    if (auto rd = dyn_cast<memref::LoadOp>(op)) {
      auto sv = boundView(fn, rd.getMemRef());
      if (!sv || sv->alias == outView->alias)
        return WalkResult::interrupt();
      if (llvm::all_of(rd.getIndices(), [&](Value i) { return isInvariant(i, wArg, hArg); })) {
        scalarViews.insert({sv->base, *sv});
        return WalkResult::advance();
      }
      if (!addHalo(op, *sv, rd.getIndices(), Builder(fn.getContext()).getZeroAttr(sv->element), false, {}))
        return WalkResult::interrupt();
      return WalkResult::advance();
    }
    if (auto wr = dyn_cast<memref::StoreOp>(op))
      return wr == plan.store && vecs.contains(wr.getValue()) ? WalkResult::advance()
                                                              : WalkResult::interrupt();
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      auto lb = getConstantIntValue(loop.getLowerBound()), ub = getConstantIntValue(loop.getUpperBound()),
           st = getConstantIntValue(loop.getStep());
      if (!lb || !ub || !st || *st <= 0 || *lb >= *ub || loop.getNumResults() > 1)
        return WalkResult::interrupt();
      if (loop.getNumResults() == 1) {
        if (!loop.getResult(0).getType().isF32())
          return WalkResult::interrupt();
        vecs.insert(loop.getRegionIterArgs()[0]);
        vecs.insert(loop.getResult(0));
        plan.temporaries.push_back(op);
      }
      return WalkResult::advance();
    }
    if (auto y = dyn_cast<scf::YieldOp>(op))
      return isa<scf::ForOp>(op->getParentOp()) &&
                     (y.getNumOperands() == 0 || vecs.contains(y.getOperand(0)))
                 ? WalkResult::advance()
                 : WalkResult::interrupt();
    if (llvm::any_of(op->getOperands(), [&](Value v) { return vecs.contains(v); })) {
      if (!supportsLocalMap(*op, vecs))
        return WalkResult::interrupt();
      Value res = op->getResult(0);
      vecs.insert(res);
      plan.scratchTiles = std::max(plan.scratchTiles, scratchTiles(*op, caps, profile));
      plan.bf16Scratch |= isa<arith::TruncFOp>(*op) && res.getType().isBF16();
      Operation *next = op->getNextNode();
      bool inPlace = isa<arith::AddFOp, arith::SubFOp, arith::MulFOp>(*op);
      if (res.hasOneUse() && *res.user_begin() == next &&
          (isa<memref::StoreOp>(next) || (isa<scf::YieldOp>(next) && inPlace)))
        plan.publications[op] = next;
      else
        plan.temporaries.push_back(op);
      return WalkResult::advance();
    }
    return op->getNumRegions() == 0 && isMemoryEffectFree(op) ? WalkResult::advance()
                                                              : WalkResult::interrupt();
  });
  if (walk.wasInterrupted() || !hasShift || plan.sources.empty())
    return {};

  auto mark = [&](Value v, auto &self) -> void {
    if (!v || vecs.contains(v) || !plan.liveScalars.insert(v).second)
      return;
    if (Operation *def = v.getDefiningOp())
      for (Value o : def->getOperands())
        self(o, self);
  };
  owner.walk([&](Operation *op) {
    if (skipOps.contains(op) || plan.sites.contains(op) || isa<memref::StoreOp>(op))
      return;
    for (Value o : op->getOperands())
      if (!vecs.contains(o) && (plan.publications.contains(op) ||
                                llvm::is_contained(plan.temporaries, op) ||
                                isa<memref::LoadOp, scf::ForOp, scf::YieldOp>(op)))
        mark(o, mark);
  });
  if (plan.liveScalars.contains(wArg) || (hArg && plan.liveScalars.contains(hArg)))
    return {};
  for (auto &e : plan.sites) {
    if (e.second.idxH) mark(e.second.idxH, mark);
    mark(e.second.idxW, mark);
  }
  for (auto &hs : plan.sources)
    for (Value oc : hs.outer)
      mark(oc, mark);

  int64_t budget = std::min(caps.capacity, caps.budget), stagedBytes = 0;
  for (auto &[base, v] : scalarViews) {
    int64_t elems = 1;
    bool dense = true;
    for (int d = int(v.shape.size()) - 1; d >= 0; --d)
      if (v.strides[d] != elems || llvm::MulOverflow(elems, v.shape[d], elems))
        dense = false;
    int64_t bytes = llvm::alignTo(
        elems * int64_t(llvm::divideCeil(v.element.getIntOrFloatBitWidth(), 8u)),
        caps.alignment);
    if (dense && bytes <= budget / 8 && stagedBytes + bytes <= budget / 4) {
      plan.stagedScalars.insert({base, v});
      stagedBytes += bytes;
    }
  }
  int64_t avail = budget - stagedBytes;
  int64_t quantum = std::lcm<int64_t>(64, caps.alignment / 4);
  bool hasWiden = llvm::any_of(plan.sites, [](const auto &e) { return e.second.widen; });
  int64_t perLaneBytes =
      (1 + int64_t(plan.temporaries.size()) + plan.scratchTiles +
       (plan.alignTap ? 1 : 0) + (hasWiden ? 1 : 0)) * 4 +
      (plan.bf16Scratch ? 2 : 0);
  auto tileBytes = [&](int64_t ch, int64_t cw, int64_t &pw) {
    int64_t mw = std::min(W, cw);
    pw = llvm::alignTo(mw, quantum);
    for (auto &hs : plan.sources)
      pw = std::max<int64_t>(
          pw, llvm::alignTo(std::max<int64_t>(0, -hs.minDW) + mw +
                                std::max<int64_t>(0, hs.maxDW),
                            quantum));
    int64_t tot = ch * pw * perLaneBytes;
    for (auto &hs : plan.sources) {
      int64_t top = use2D ? std::max<int64_t>(0, -hs.minDH) : 0;
      int64_t bot = use2D ? std::max<int64_t>(0, hs.maxDH) : 0;
      int64_t eb = llvm::divideCeil(hs.view.element.getIntOrFloatBitWidth(), 8u);
      tot += llvm::alignTo((top + ch + bot) * pw * eb, caps.alignment);
    }
    return tot;
  };
  int64_t outerOwners = 1;
  for (unsigned d = 0; d < rank - (use2D ? 2 : 1); ++d)
    outerOwners *= outView->shape[d];
  int64_t stripsW = use2D ? 1 : std::max<int64_t>(1, llvm::divideCeil(caps.consumers, outerOwners));
  int64_t lanes = llvm::alignTo(llvm::divideCeil(W, stripsW), quantum), pitchW = 0;
  while (lanes > quantum && tileBytes(1, lanes, pitchW) > avail)
    lanes = llvm::alignTo(lanes / 2, quantum);
  if (tileBytes(1, lanes, pitchW) > avail)
    return {};
  int64_t tileH = 1;
  if (use2D) {
    int64_t splitsH = std::max<int64_t>(
        1, llvm::divideCeil(caps.consumers, outerOwners * llvm::divideCeil(W, lanes)));
    for (int64_t h = llvm::divideCeil(H, splitsH); h >= 1; --h)
      if (tileBytes(h, lanes, pitchW) <= avail) {
        tileH = h;
        break;
      }
  }
  tileBytes(tileH, lanes, pitchW);
  plan.tileH = tileH; plan.lanes = lanes; plan.pitchW = pitchW;
  return plan;
}

struct MaterializeHaloStrips : RewritePattern {
  MaterializeHaloStrips(MLIRContext *ctx, const compilerinfra::TargetProfile &profile)
      : RewritePattern("block.owner_space", 1, ctx), profile(profile) {}

  LogicalResult matchAndRewrite(Operation *space, PatternRewriter &b) const override {
    auto choice = space->getAttrOfType<OwnerChoiceAttr>("dsa.owner_choice");
    auto *caps = profile.services.get<LocalSupply>();
    if (!choice || choice.getMode() != OwnerSupplyMode::Direct ||
        space->hasAttr("dsa.product_tile") || !caps || caps->alignment <= 0 || caps->consumers <= 0)
      return b.notifyMatchFailure(space, "not a direct halo candidate");
    auto fn = space->getParentOfType<func::FuncOp>();
    auto plan = planHalo(space, fn, *caps, profile, true);
    if (!plan)
      plan = planHalo(space, fn, *caps, profile, false);
    if (!plan)
      return b.notifyMatchFailure(space, "no bounded spatial halo strip");

    Block &owner = space->getRegion(0).front();
    Location loc = space->getLoc();
    LocalMemory layout(fn);
    unsigned rank = owner.getNumArguments(), outerAxes = rank - (plan->use2D ? 2 : 1);
    auto shape = plan->output.shape;
    int64_t H = plan->use2D ? shape[rank - 2] : 1, W = shape[rank - 1];
    int64_t tileH = plan->tileH, lanes = plan->lanes, pitchW = plan->pitchW, vecLanes = tileH * pitchW;
    int64_t tilesH = llvm::divideCeil(H, tileH), stripsW = llvm::divideCeil(W, lanes), outerCount = 1;
    for (unsigned d = 0; d < outerAxes; ++d)
      outerCount *= shape[d];

    auto num = [&](int64_t n) -> Value { return b.create<arith::ConstantIntOp>(loc, n, 64); };
    auto idx = [&](Value v) -> Value {
      return v.getType().isIndex() ? v : b.create<arith::IndexCastOp>(loc, b.getIndexType(), v).getResult();
    };
    auto i64 = [&](Value v) -> Value {
      return v.getType().isInteger(64) ? v : b.create<arith::IndexCastOp>(loc, b.getI64Type(), v).getResult();
    };
    auto alloc = [&](StringRef name, Type elem, int64_t count) -> Value {
      layout.privateBuffer(name, elem, count);
      return b.create<LocalAllocOp>(
          loc, MemRefType::get({count}, elem, AffineMap{}, b.getStringAttr("private")), count);
    };
    auto addr = [&](Value base, Type elem, ValueRange coords, ArrayRef<int64_t> st, StringRef mem) -> Value {
      SmallVector<Value, 4> sv;
      for (int64_t s : st) sv.push_back(num(s));
      return b.create<LinearAddressOp>(
          loc, MemRefType::get({ShapedType::kDynamic}, elem, AffineMap{}, b.getStringAttr(mem)),
          base, coords, sv);
    };
    auto fence = [&](FenceScope s) { b.create<FenceOp>(loc, s); };

    b.setInsertionPoint(space);
    auto sched = b.create<OwnerScheduleOp>(loc, outerCount * tilesH * stripsW * vecLanes,
                                           vecLanes, caps->consumers, 0, 0);
    b.createBlock(&sched.getBody());
    auto range = b.create<ParticipantRangeOp>(loc, b.getI64Type(), b.getI64Type(), b.getI64Type(), false);

    SmallVector<Value, 2> haloBufs;
    for (auto [i, hs] : llvm::enumerate(plan->sources)) {
      int64_t top = plan->use2D ? std::max<int64_t>(0, -hs.minDH) : 0;
      int64_t bot = plan->use2D ? std::max<int64_t>(0, hs.maxDH) : 0;
      haloBufs.push_back(alloc("halo_in_" + std::to_string(i), hs.view.element, (top + tileH + bot) * pitchW));
    }
    Value outBuf = alloc("halo_out", plan->output.element, vecLanes);
    Value tapBuf = plan->alignTap ? alloc("halo_tap", plan->tapElem, vecLanes) : Value{};
    Value widenBuf = llvm::any_of(plan->sites, [](const auto &e) { return e.second.widen; })
                         ? alloc("halo_widen", b.getF32Type(), vecLanes) : Value{};
    llvm::DenseMap<Operation *, Value> tempBufs;
    for (auto [i, op] : llvm::enumerate(plan->temporaries))
      tempBufs[op] = alloc("halo_tmp_" + std::to_string(i), op->getResult(0).getType(), vecLanes);
    Value f32Scratch = plan->scratchTiles ? alloc("halo_scratch", b.getF32Type(), plan->scratchTiles * vecLanes) : Value{};
    Value bf16Scratch = plan->bf16Scratch ? alloc("halo_bf16", b.getBF16Type(), vecLanes) : Value{};

    llvm::DenseMap<Value, Value> staged;
    for (auto [i, e] : llvm::enumerate(plan->stagedScalars)) {
      int64_t elems = e.second.strides[0] * e.second.shape[0];
      Value locBuf = alloc("halo_const_" + std::to_string(i), e.second.element, elems);
      b.create<TransferOp>(loc, locBuf, addr(e.first, e.second.element, {num(0)}, {1}, "external"), num(elems), false);
      staged[e.first] = locBuf;
    }
    if (!staged.empty())
      fence(FenceScope::Transfer);

    Value vecWidth = num(vecLanes), z64 = num(0), o64 = num(1);
    auto work = b.create<scf::ForOp>(loc, idx(range.getId()), idx(range.getLimit()), idx(range.getStride()));
    b.setInsertionPoint(work.getBody()->getTerminator());

    Value job = i64(work.getInductionVar());
    Value stripW = b.create<arith::RemUIOp>(loc, job, num(stripsW));
    Value rem = b.create<arith::DivUIOp>(loc, job, num(stripsW));
    Value tileIdxH = plan->use2D ? b.create<arith::RemUIOp>(loc, rem, num(tilesH)).getResult() : z64;
    if (plan->use2D)
      rem = b.create<arith::DivUIOp>(loc, rem, num(tilesH));
    SmallVector<Value, 4> outerI64(outerAxes);
    for (unsigned d = outerAxes; d > 0; --d) {
      outerI64[d - 1] = d == 1 ? rem : b.create<arith::RemUIOp>(loc, rem, num(shape[d - 1])).getResult();
      if (d > 1) rem = b.create<arith::DivUIOp>(loc, rem, num(shape[d - 1]));
    }
    Value firstH = b.create<arith::MulIOp>(loc, tileIdxH, num(tileH));
    Value liveH = H % tileH ? b.create<arith::MinSIOp>(loc, num(tileH), b.create<arith::SubIOp>(loc, num(H), firstH)).getResult() : num(tileH);
    Value firstW = b.create<arith::MulIOp>(loc, stripW, num(lanes));
    Value liveW = W % lanes ? b.create<arith::MinSIOp>(loc, num(lanes), b.create<arith::SubIOp>(loc, num(W), firstW)).getResult() : num(lanes);

    IRMapping map;
    for (BlockArgument a : fn.getArguments()) map.map(a, a);
    for (unsigned d = 0; d < outerAxes; ++d) map.map(owner.getArgument(d), idx(outerI64[d]));
    Value zIdx = b.create<arith::ConstantIndexOp>(loc, 0);
    if (plan->use2D) map.map(owner.getArgument(rank - 2), zIdx);
    map.map(owner.getArgument(rank - 1), zIdx);

    llvm::DenseSet<Operation *> preCloned;
    for (Operation &op : owner.without_terminator())
      if (isa<arith::ConstantOp>(op) && plan->liveScalars.contains(op.getResult(0))) {
        b.clone(op, map);
        preCloned.insert(&op);
      }

    for (auto [i, hs] : llvm::enumerate(plan->sources)) {
      unsigned sr = hs.view.shape.size();
      int64_t srcW = hs.view.shape[sr - 1], srcH = plan->use2D ? hs.view.shape[sr - 2] : 1;
      int64_t top = plan->use2D ? std::max<int64_t>(0, -hs.minDH) : 0;
      int64_t bot = plan->use2D ? std::max<int64_t>(0, hs.maxDH) : 0;
      int64_t left = std::max<int64_t>(0, -hs.minDW);
      b.create<LocalFillOp>(loc, haloBufs[i], num((top + tileH + bot) * pitchW),
                            b.create<arith::ConstantOp>(loc, hs.pad));
      fence(FenceScope::Compute);

      Value srcW0 = b.create<arith::MaxSIOp>(loc, z64, b.create<arith::AddIOp>(loc, firstW, num(hs.minDW)));
      Value srcW1 = b.create<arith::MinSIOp>(loc, num(srcW),
          b.create<arith::AddIOp>(loc, b.create<arith::AddIOp>(loc, firstW, liveW), num(hs.maxDW)));
      Value copyW = b.create<arith::SubIOp>(loc, srcW1, srcW0);
      Value dstC0 = b.create<arith::AddIOp>(loc, num(left), b.create<arith::SubIOp>(loc, srcW0, firstW));
      Value srcH0 = z64, copyH = o64, dstR0 = z64;
      if (plan->use2D) {
        srcH0 = b.create<arith::MaxSIOp>(loc, z64, b.create<arith::AddIOp>(loc, firstH, num(hs.minDH)));
        Value srcH1 = b.create<arith::MinSIOp>(loc, num(srcH),
            b.create<arith::AddIOp>(loc, b.create<arith::AddIOp>(loc, firstH, liveH), num(hs.maxDH)));
        copyH = b.create<arith::SubIOp>(loc, srcH1, srcH0);
        dstR0 = b.create<arith::AddIOp>(loc, num(top), b.create<arith::SubIOp>(loc, srcH0, firstH));
      }
      Value ok = b.create<arith::AndIOp>(
          loc, b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, copyW, z64),
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, copyH, z64));
      SmallVector<Value, 4> sCoords;
      for (unsigned d = 0; d < hs.outer.size(); ++d) {
        Value c = i64(map.lookupOrDefault(hs.outer[d]));
        sCoords.push_back(c);
        ok = b.create<arith::AndIOp>(loc, ok, b.create<arith::AndIOp>(
            loc, b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, c, z64),
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, c, num(hs.view.shape[d]))));
      }
      if (plan->use2D) sCoords.push_back(srcH0);
      sCoords.push_back(srcW0);

      b.create<scf::IfOp>(loc, ok, [&](OpBuilder &at, Location loc) {
        OpBuilder::InsertionGuard g(b);
        b.restoreInsertionPoint(at.saveInsertionPoint());
        Value dst = addr(haloBufs[i], hs.view.element, {dstR0, dstC0}, {pitchW, 1}, "private");
        Value src = addr(hs.view.base, hs.view.element, sCoords, hs.view.strides.asArrayRef(), "external");
        if (!plan->use2D)
          b.create<TransferOp>(loc, dst, src, copyW, false);
        else
          b.create<StridedTransferOp>(loc, dst, src, copyW, num(pitchW),
              num(hs.view.strides[sr - 2]), b.create<arith::SubIOp>(loc, copyH, o64), false);
        b.create<scf::YieldOp>(loc);
      });
      fence(FenceScope::Transfer);
    }

    bool publishedOut = false;
    auto lower = [&](auto &self, Block &from, Value carry) -> void {
      for (Operation &op : from.without_terminator()) {
        if (preCloned.contains(&op))
          continue;
        if (auto it = plan->sites.find(&op); it != plan->sites.end()) {
          auto &site = it->second;
          auto &hs = plan->sources[site.source];
          int64_t top = plan->use2D ? std::max<int64_t>(0, -hs.minDH) : 0;
          int64_t left = std::max<int64_t>(0, -hs.minDW);
          Value rOff = plan->use2D ? b.create<arith::AddIOp>(loc, num(top), i64(map.lookup(site.idxH))).getResult() : z64;
          Value cOff = b.create<arith::AddIOp>(loc, num(left), i64(map.lookup(site.idxW)));
          Value slice = addr(haloBufs[site.source], hs.view.element, {rOff, cOff}, {pitchW, 1}, "private");
          if (site.shiftW) {
            fence(FenceScope::Compute);
            b.create<TransferOp>(loc, tapBuf, slice, vecWidth, false);
            fence(FenceScope::Transfer);
            slice = tapBuf;
          }
          if (site.widen) {
            auto ext = b.create<LocalMapOp>(loc, widenBuf, vecWidth, vecWidth, b.getUnitAttr(),
                                            DenseI64ArrayAttr{}, DenseI64ArrayAttr{}, Value{}, ValueRange{slice});
            OpBuilder::InsertionGuard g(b);
            Block *e = b.createBlock(&ext.getBody());
            emitLocalYield(b, loc, b.create<arith::ExtFOp>(loc, b.getF32Type(), e->addArgument(hs.view.element, loc)));
            slice = widenBuf;
          }
          map.map(op.getResult(0), slice);
        } else if (auto rd = dyn_cast<memref::LoadOp>(op)) {
          auto v = *boundView(fn, rd.getMemRef());
          SmallVector<Value, 4> c;
          for (Value x : rd.getIndices()) c.push_back(i64(map.lookup(x)));
          Value ptr = staged.contains(v.base)
              ? addr(staged.lookup(v.base), v.element, c, v.strides.asArrayRef(), "private")
              : addr(v.base, v.element, c, v.strides.asArrayRef(), "external");
          map.map(rd.getResult(), b.create<LoadElementOp>(loc, v.element, ptr, z64).getResult());
        } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
          Value local = tempBufs.lookup(&op);
          if (local) {
            Value init = map.lookup(loop.getInitArgs()[0]);
            if (isa<MemRefType>(init.getType())) {
              fence(FenceScope::Compute);
              b.create<TransferOp>(loc, local, init, vecWidth, false);
              fence(FenceScope::Transfer);
            } else {
              b.create<LocalFillOp>(loc, local, vecWidth, init);
            }
          }
          auto next = b.create<scf::ForOp>(loc, map.lookup(loop.getLowerBound()),
                                           map.lookup(loop.getUpperBound()), map.lookup(loop.getStep()));
          OpBuilder::InsertionGuard g(b);
          b.setInsertionPoint(next.getBody()->getTerminator());
          map.map(loop.getInductionVar(), next.getInductionVar());
          if (local) {
            map.map(loop.getRegionIterArgs()[0], local);
            map.map(loop.getResult(0), local);
          }
          self(self, *loop.getBody(), local);
        } else if (isa<memref::StoreOp>(op)) {
          if (!publishedOut) {
            fence(FenceScope::Compute);
            b.create<TransferOp>(loc, outBuf, map.lookup(plan->store.getValue()), vecWidth, false);
            fence(FenceScope::Transfer);
          }
        } else if (tempBufs.contains(&op) || plan->publications.contains(&op)) {
          Value dst = tempBufs.lookup(&op);
          if (Operation *user = plan->publications.lookup(&op)) {
            if (isa<memref::StoreOp>(user)) { dst = outBuf; publishedOut = true; }
            else if (user == from.getTerminator() && carry) dst = carry;
          }
          SmallVector<Value, 2> ins;
          for (Value o : op.getOperands()) ins.push_back(map.lookup(o));
          Value sc = (isa<arith::TruncFOp>(op) && op.getResult(0).getType().isBF16()) ? bf16Scratch
                   : (scratchTiles(op, *caps, profile) > 0 ? f32Scratch : Value{});
          emitLocalMap(b, op, dst, vecWidth, true, ins, {}, sc, vecWidth);
          map.map(op.getResult(0), dst);
        } else if (op.getNumResults() != 1 || plan->liveScalars.contains(op.getResult(0))) {
          b.clone(op, map);
        }
      }
      if (carry) {
        Value res = map.lookup(from.getTerminator()->getOperand(0));
        if (res != carry) {
          fence(FenceScope::Compute);
          b.create<TransferOp>(loc, carry, res, vecWidth, false);
          fence(FenceScope::Transfer);
        }
      }
    };

    lower(lower, owner, {});
    fence(FenceScope::Compute);
    SmallVector<Value, 4> outCoords(outerI64.begin(), outerI64.end());
    if (plan->use2D) outCoords.push_back(firstH);
    outCoords.push_back(firstW);
    Value extOut = addr(plan->output.base, plan->output.element, outCoords,
                        plan->output.strides.asArrayRef(), "external");
    if (!plan->use2D || tileH == 1)
      b.create<TransferOp>(loc, extOut, outBuf, liveW, false);
    else
      b.create<StridedTransferOp>(loc, extOut, outBuf, liveW, num(plan->output.strides[rank - 2]),
                                  num(pitchW), b.create<arith::SubIOp>(loc, liveH, o64), false);
    fence(FenceScope::Transfer);
    b.modifyOpInPlace(fn, [&] { (void)layout.bind(fn, true); });
    b.eraseOp(space);
    return success();
  }
  const compilerinfra::TargetProfile &profile;
};
} // namespace
} // namespace intentdsl::dsa

namespace CI_UNIT_NAMESPACE {
void haloStrips(compilerinfra::Unit &unit) {
  unit.contributions.push_back(
      {intentdsl::dsa::ownerRewrite<intentdsl::dsa::MaterializeHaloStrips>("halo-owner-strips"),
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
