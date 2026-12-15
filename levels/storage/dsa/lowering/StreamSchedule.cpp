#include "PhiloxStrip.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "llvm/Support/MathExtras.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
static int64_t dimAttr(Value view, StringRef key, unsigned axis) {
  auto arg = dyn_cast<BlockArgument>(view);
  if (!arg)
    return -1;
  auto fn = dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp());
  auto dims =
      fn ? fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), key)
         : DenseI64ArrayAttr{};
  return dims && axis < dims.size() ? dims[axis] : -1;
}
static int64_t streamExtent(Operation &space, scf::ForOp loop,
                            const LocalSupply &caps) {
  if (!matchPattern(loop.getStep(), m_One()))
    return 0;
  using presburger::BoundType;
  auto *ctx = loop.getContext();
  auto delta = getAffineDimExpr(0, ctx) - getAffineDimExpr(1, ctx);
  auto map = AffineMap::get(2, 0, delta);
  auto bound = [&](scf::ForOp range, BoundType kind) {
    Value operands[] = {range.getUpperBound(), range.getLowerBound()};
    return ValueBoundsConstraintSet::computeConstantBound(
        kind, ValueBoundsConstraintSet::Variable(map, ArrayRef<Value>(operands)),
        [](Value v, std::optional<int64_t> axis, ValueBoundsConstraintSet &bounds) {
          if (axis) {
            int64_t extent = dimAttr(v, "block.shape", *axis);
            if (extent >= 0)
              bounds.bound(v)[*axis] == extent;
          } else if (auto minimum = v.getDefiningOp<arith::MinUIOp>()) {
            // A nonnegative constant caps an unsigned minimum in signed index
            // arithmetic too. MLIR 20 does not model minui in ValueBounds.
            for (Value input : minimum->getOperands())
              if (auto limit = getConstantIntValue(input); limit && *limit >= 0)
                bounds.bound(v) <= *limit;
          }
          return false;
        }, /*closedUB=*/true);
  };
  if (loop->getParentOp() == &space && matchPattern(loop.getLowerBound(), m_Zero()))
    return bound(loop, BoundType::EQ).value_or(0);
  auto panel = dyn_cast<scf::ForOp>(loop->getParentOp());
  if (!panel || panel->getParentOp() != &space)
    return 0;
  if (!panel->hasAttr("block.stream_panel_width"))
    return matchPattern(loop.getLowerBound(), m_Zero())
               ? getConstantIntValue(loop.getUpperBound()).value_or(0)
               : 0;
  auto extent = bound(loop, BoundType::UB);
  auto total = bound(panel, BoundType::EQ);
  if (failed(extent) || failed(total) || *extent <= 0 || *total <= 0)
    return 0;
  int64_t lanes = caps.alignment / sizeof(uint16_t);
  return lanes && *total % lanes == 0 ? *extent : 0;
}

static bool streamLoop(Operation &space, scf::ForOp loop,
                       const LocalSupply &caps,
                       SmallVectorImpl<Operation *> &sites,
                       bool allowTail = false) {
  int64_t N = streamExtent(space, loop, caps);
  auto lanes = caps.alignment / int64_t(sizeof(uint16_t));
  if (N < lanes || N > 0x3fffffffLL || (!allowTail && N % lanes))
    return false;

  bool isRed = loop.getNumResults() == 1 && loop->hasAttr("kir.reassociate") &&
               loop.getResult(0).getType().isF32();
  bool isMap = loop.getNumResults() == 0;
  auto moments = block::momentTerms(loop);
  if (!isRed && !isMap && moments.empty())
    return false;

  Value iv = loop.getInductionVar();
  auto memberOffset = [&](Value coordinate) -> std::optional<int64_t> {
    if (coordinate == iv)
      return 0;
    auto add = coordinate.getDefiningOp<arith::AddIOp>();
    if (!add || add.getLhs() != iv)
      return {};
    auto offset = getConstantIntValue(add.getRhs());
    return offset && *offset >= 0 && *offset % lanes == 0 ? offset : std::nullopt;
  };
  struct Access {
    Value view;
    SmallVector<Value> outer;
    int64_t offset;
    bool write;
  };
  SmallVector<Access> accesses;
  Block &body = *loop.getBody();
  DenseSet<Operation *> counterCoordinates, rampCoordinates;
  for (Operation &bop : body.without_terminator()) {
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(bop) &&
        bop.getResult(0).getType().isInteger(32)) {
      Value src = bop.getOperand(0);
      if (auto add = src.getDefiningOp<arith::AddIOp>();
          add && add->getBlock() == &body &&
          ((add.getLhs() == iv && loop.isDefinedOutsideOfLoop(add.getRhs())) ||
           (add.getRhs() == iv && loop.isDefinedOutsideOfLoop(add.getLhs()))) &&
          llvm::all_of(add.getResult().getUsers(), [&](Operation *u) {
            return (isa<arith::IndexCastOp, arith::IndexCastUIOp>(u) &&
                    u->getResult(0).getType().isInteger(32)) ||
                   bool(memberOffset(add.getResult()));
          })) {
        rampCoordinates.insert(add.getOperation());
      }
    }
  }
  for (auto random : body.getOps<iblock::PhiloxUniform>()) {
    auto base = linearPhiloxBase(random.getPosition(), loop);
    if (!caps.randomScratchBytes || N < 256 || !base ||
        !loop.isDefinedOutsideOfLoop(random.getKey()))
      return false;
    // The aligned strip primitive can generate complete Philox quads without
    // shifting the resident vector or changing the logical counter.
    if (*base) {
      auto product = base->getDefiningOp<arith::MulIOp>();
      auto scale = product ? getConstantIntValue(product.getRhs()) : std::nullopt;
      if (!scale || *scale % 4)
        return false;
    }
    Operation *cast = random.getPosition().getDefiningOp();
    counterCoordinates.insert(cast);
    if (Value coordinate = cast->getOperand(0); coordinate != iv)
      counterCoordinates.insert(coordinate.getDefiningOp());
  }
  auto *yieldOp = body.getTerminator();
  Operation *redComb = nullptr;
  if (isRed) {
    redComb = yieldOp->getOperand(0).getDefiningOp();
    Value iterV = loop.getRegionIterArgs()[0];
    if (!redComb || redComb->getBlock() != &body || !redComb->hasOneUse() ||
        !isa<arith::MaxNumFOp, arith::AddFOp>(redComb) ||
        (redComb->getOperand(0) != iterV && redComb->getOperand(1) != iterV))
      return false;
  }

  auto checkContig1DAccess = [&](Value view, ValueRange indices, bool write) {
    if (!isa<BlockArgument>(view))
      return false;
    Type et = cast<MemRefType>(view.getType()).getElementType();
    if (!et.isF32() && !et.isF16() && !et.isBF16())
      return false;
    int64_t rank = cast<MemRefType>(view.getType()).getRank();
    if (rank < 1 || int64_t(indices.size()) != rank ||
        dimAttr(view, "block.strides", rank - 1) != 1 ||
        dimAttr(view, "block.shape", rank - 1) < N)
      return false;
    auto offset = memberOffset(indices.back());
    auto outer = indices.drop_back();
    if (!offset || *offset > dimAttr(view, "block.shape", rank - 1) - N ||
        !llvm::all_of(outer, [&](Value c) {
          return loop.isDefinedOutsideOfLoop(c);
        }))
      return false;
    accesses.push_back({view, SmallVector<Value>(outer), *offset, write});
    return true;
  };

  llvm::DenseSet<Value> vecF32, vecHalf, vecI32, vecMask, invSc;
  auto isInv = [&](Value v) {
    return loop.isDefinedOutsideOfLoop(v) || invSc.contains(v);
  };
  auto okS = [&](Value v) { return v.getType().isF32() && isInv(v); };
  auto okI32 = [&](Value v) { return v.getType().isInteger(32) && isInv(v); };
  auto okHalf = [&](Value v, Type ty) { return v.getType() == ty && isInv(v); };

  std::function<bool(Operation &, bool)> checkPureOp =
      [&](Operation &bop, bool inSubBlock) -> bool {
    StringRef fnName = bop.getName().getStringRef();
    if (isa<arith::ConstantOp>(bop) &&
        (bop.getResult(0).getType().isF32() ||
         (!inSubBlock && bop.getResult(0).getType().isIntOrIndexOrFloat()))) {
      invSc.insert(bop.getResult(0));
      return true;
    }
    if (!inSubBlock && bop.getNumResults() == 1 && !bop.getNumRegions() &&
        isMemoryEffectFree(&bop) &&
        bop.getResult(0).getType().isIntOrIndexOrFloat() &&
        !bop.getOperands().empty() &&
        llvm::all_of(bop.getOperands(), isInv)) {
      invSc.insert(bop.getResult(0));
      return true;
    }
    if (!inSubBlock && isa<arith::IndexCastOp, arith::IndexCastUIOp>(bop) &&
        bop.getResult(0).getType().isInteger(32)) {
      Value src = bop.getOperand(0);
      auto add = src.getDefiningOp<arith::AddIOp>();
      if (src == iv ||
          (add && ((add.getLhs() == iv && isInv(add.getRhs())) ||
                   (add.getRhs() == iv && isInv(add.getLhs()))))) {
        vecI32.insert(bop.getResult(0));
        sites.push_back(&bop);
        return true;
      }
    }
    if (!inSubBlock && bop.getNumResults() == 1 &&
        bop.getResult(0).getType().isInteger(32)) {
      if (isa<arith::AddIOp, arith::MulIOp, arith::AndIOp, arith::XOrIOp>(bop)) {
        Value u0 = bop.getOperand(0), u1 = bop.getOperand(1);
        if ((vecI32.contains(u0) && (vecI32.contains(u1) || okI32(u1))) ||
            (okI32(u0) && vecI32.contains(u1))) {
          vecI32.insert(bop.getResult(0));
          sites.push_back(&bop);
          return true;
        }
      } else if (isa<arith::SubIOp, arith::ShRSIOp>(bop)) {
        Value u0 = bop.getOperand(0), u1 = bop.getOperand(1);
        if (vecI32.contains(u0) && (vecI32.contains(u1) || okI32(u1))) {
          vecI32.insert(bop.getResult(0));
          sites.push_back(&bop);
          return true;
        }
      } else if (auto shl = dyn_cast<arith::ShLIOp>(bop)) {
        auto shift = getConstantIntValue(shl.getRhs());
        if (vecI32.contains(shl.getLhs()) && shift && *shift >= 0 &&
            *shift < 32) {
          vecI32.insert(bop.getResult(0));
          sites.push_back(&bop);
          return true;
        }
      }
    }
    if (!inSubBlock && fnName == "arith.sitofp" &&
        bop.getResult(0).getType().isF32() &&
        vecI32.contains(bop.getOperand(0))) {
      vecF32.insert(bop.getResult(0));
      sites.push_back(&bop);
      return true;
    }
    if (!inSubBlock && fnName == "arith.extf" &&
        bop.getResult(0).getType().isF32() &&
        vecHalf.contains(bop.getOperand(0))) {
      vecF32.insert(bop.getResult(0));
      sites.push_back(&bop);
      return true;
    }
    if (!inSubBlock && fnName == "arith.truncf" &&
        (bop.getResult(0).getType().isBF16() ||
         bop.getResult(0).getType().isF16()) &&
        vecF32.contains(bop.getOperand(0))) {
      vecHalf.insert(bop.getResult(0));
      sites.push_back(&bop);
      return true;
    }
    if ((fnName == "math.exp" || fnName == "math.exp2" ||
         fnName == "math.log" || fnName == "math.absf" ||
         fnName == "arith.negf") &&
        bop.getResult(0).getType().isF32() &&
        vecF32.contains(bop.getOperand(0))) {
      vecF32.insert(bop.getResult(0));
      auto iff = dyn_cast<scf::IfOp>(bop.getParentOp());
      if (fnName == "math.log" && iff && bop.getBlock() == iff.thenBlock())
        sites.push_back(&bop);
      sites.push_back(&bop);
      return true;
    }
    if (auto cmpf = dyn_cast<arith::CmpFOp>(bop)) {
      Value u0 = cmpf.getLhs(), u1 = cmpf.getRhs();
      bool v0 = vecF32.contains(u0), v1 = vecF32.contains(u1);
      if ((v0 && (v1 || okS(u1))) || (okS(u0) && v1)) {
        if (caps.streamComparison &&
            caps.streamComparison(cmpf.getPredicate())) {
          vecMask.insert(cmpf.getResult());
          sites.push_back(&bop);
          return true;
        }
      }
      return false;
    }
    if (auto sel = dyn_cast<arith::SelectOp>(bop)) {
      // Only one lane can satisfy an equality with the strip index. Seed
      // the local strip with the false arm and update that lane if present.
      auto at = sel.getCondition().getDefiningOp<arith::CmpIOp>();
      if (!inSubBlock && at && at.getPredicate() == arith::CmpIPredicate::eq &&
          ((at.getLhs() == iv && loop.isDefinedOutsideOfLoop(at.getRhs())) ||
           (at.getRhs() == iv && loop.isDefinedOutsideOfLoop(at.getLhs()))) &&
          okS(sel.getTrueValue()) && okS(sel.getFalseValue())) {
        vecF32.insert(sel.getResult());
        sites.push_back(&bop);
        return true;
      }
      if (sel.getType().isF32() && vecMask.contains(sel.getCondition())) {
        Value tV = sel.getTrueValue(), fV = sel.getFalseValue();
        if ((vecF32.contains(tV) || okS(tV)) &&
            (vecF32.contains(fV) || okS(fV))) {
          vecF32.insert(sel.getResult());
          sites.push_back(&bop);
          return true;
        }
      }
      if (!inSubBlock &&
          (sel.getType().isF16() || sel.getType().isBF16()) &&
          vecMask.contains(sel.getCondition())) {
        Type hTy = sel.getType();
        Value tV = sel.getTrueValue(), fV = sel.getFalseValue();
        bool tVec = vecHalf.contains(tV), fVec = vecHalf.contains(fV);
        if ((tVec || okHalf(tV, hTy)) && (fVec || okHalf(fV, hTy))) {
          vecHalf.insert(sel.getResult());
          if (tVec)
            sites.push_back(&bop);
          if (fVec)
            sites.push_back(&bop);
          sites.push_back(&bop);
          sites.push_back(&bop);
          return true;
        }
      }
      return false;
    }
    if ((isa<arith::AddFOp, arith::SubFOp, arith::MulFOp>(bop) ||
         (!inSubBlock && isa<arith::DivFOp>(bop))) &&
        bop.getResult(0).getType().isF32()) {
      Value u0 = bop.getOperand(0), u1 = bop.getOperand(1);
      if ((vecF32.contains(u0) && vecF32.contains(u1)) ||
          (vecF32.contains(u0) && okS(u1)) ||
          (okS(u0) && vecF32.contains(u1))) {
        vecF32.insert(bop.getResult(0));
        sites.push_back(&bop);
        return true;
      }
    }
    return false;
  };

  int numStores = 0;
  for (Operation &bop : body.without_terminator()) {
    if (!moments.empty() && !llvm::is_contained(moments, &bop)) {
      if (!isMemoryEffectFree(&bop))
        return false;
      continue;
    }
    if (&bop == redComb)
      continue;
    if (counterCoordinates.contains(&bop) || rampCoordinates.contains(&bop))
      continue;
    if (auto random = dyn_cast<iblock::PhiloxUniform>(bop)) {
      vecF32.insert(random.getValue());
      sites.push_back(&bop);
      continue;
    }
    if (auto add = dyn_cast<arith::AddIOp>(bop); add && memberOffset(add.getResult()))
      continue;
    if (auto ld = dyn_cast<memref::LoadOp>(bop)) {
      if (!checkContig1DAccess(ld.getMemref(), ld.getIndices(), false))
        return false;
      if (ld.getType().isF32())
        vecF32.insert(ld.getResult());
      else
        vecHalf.insert(ld.getResult());
      sites.push_back(&bop);
      continue;
    }
    if (auto stOp = dyn_cast<memref::StoreOp>(bop)) {
      if (!isMap || !checkContig1DAccess(stOp.getMemref(), stOp.getIndices(), true))
        return false;
      Value val = stOp.getValue();
      if (!vecF32.contains(val) && !vecHalf.contains(val))
        return false;
      ++numStores;
      continue;
    }
    if (auto cmp = dyn_cast<arith::CmpIOp>(bop)) {
      if (cmp.getPredicate() == arith::CmpIPredicate::eq &&
          ((cmp.getLhs() == iv && loop.isDefinedOutsideOfLoop(cmp.getRhs())) ||
           (cmp.getRhs() == iv && loop.isDefinedOutsideOfLoop(cmp.getLhs()))))
        continue;
      return false;
    }
    if (auto iff = dyn_cast<scf::IfOp>(bop)) {
      if (iff.getNumResults() == 1 && iff.getResult(0).getType().isF32() &&
          !iff.getElseRegion().empty() &&
          vecMask.contains(iff.getCondition())) {
        for (Operation &tOp : iff.thenBlock()->without_terminator())
          if (!checkPureOp(tOp, true))
            return false;
        for (Operation &eOp : iff.elseBlock()->without_terminator())
          if (!checkPureOp(eOp, true))
            return false;
        Value tY = iff.thenBlock()->getTerminator()->getOperand(0);
        Value eY = iff.elseBlock()->getTerminator()->getOperand(0);
        if ((vecF32.contains(tY) || okS(tY)) &&
            (vecF32.contains(eY) || okS(eY)) &&
            (vecF32.contains(tY) || vecF32.contains(eY))) {
          vecF32.insert(iff.getResult(0));
          sites.push_back(&bop);
          continue;
        }
        return false;
      }
      if (!isMap || iff.getNumResults() != 1 ||
          !iff.getResult(0).getType().isF32() || iff.getElseRegion().empty())
        return false;
      auto cmp = iff.getCondition().getDefiningOp<arith::CmpIOp>();
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::eq ||
          !((cmp.getLhs() == iv && loop.isDefinedOutsideOfLoop(cmp.getRhs())) ||
            (cmp.getRhs() == iv && loop.isDefinedOutsideOfLoop(cmp.getLhs()))))
        return false;
      if (!iff.elseBlock()->without_terminator().empty())
        return false;
      Value baseV = iff.elseBlock()->getTerminator()->getOperand(0);
      if (!vecF32.contains(baseV))
        return false;
      Operation *adjOp = nullptr;
      for (Operation &tOp : iff.thenBlock()->without_terminator()) {
        if (isa<arith::ConstantOp>(tOp) && tOp.getResult(0).getType().isF32()) {
          invSc.insert(tOp.getResult(0));
          continue;
        }
        if (!adjOp && isa<arith::AddFOp, arith::SubFOp>(tOp) &&
            tOp.getResult(0).getType().isF32()) {
          adjOp = &tOp;
          continue;
        }
        return false;
      }
      if (!adjOp || iff.thenBlock()->getTerminator()->getOperand(0) !=
                        adjOp->getResult(0))
        return false;
      Value o0 = adjOp->getOperand(0), o1 = adjOp->getOperand(1);
      if (!(o0 == baseV && okS(o1)) &&
          !(isa<arith::AddFOp>(adjOp) && o1 == baseV && okS(o0)))
        return false;
      vecF32.insert(iff.getResult(0));
      sites.push_back(&bop);
      continue;
    }
    if (checkPureOp(bop, false))
      continue;
    return false;
  }

  if (loop->getParentOp() != &space || !counterCoordinates.empty() ||
      llvm::any_of(accesses, [](const Access &a) { return a.offset != 0; })) {
    auto fn = space.getParentOfType<func::FuncOp>();
    // Compare physical strip origins. Different outer coordinates can
    // address adjacent strips, or alias through a short or zero stride.
    auto independentLanes = [&](const Access &a, const Access &b) {
      int64_t distance = a.offset - b.offset;
      for (auto [axis, x] : llvm::enumerate(a.outer)) {
        Value y = b.outer[axis];
        if (x == y)
          continue;
        int64_t stride = dimAttr(a.view, "block.strides", axis);
        auto delta = ValueBoundsConstraintSet::computeConstantDelta(x, y);
        int64_t term;
        if (stride < 0 || failed(delta) ||
            llvm::MulOverflow(*delta, stride, term) ||
            llvm::AddOverflow(distance, term, distance))
          return false;
      }
      return distance == 0 || distance >= N || distance <= -N;
    };
    for (auto [i, a] : llvm::enumerate(accesses))
      for (const auto &b : ArrayRef(accesses).drop_front(i + 1)) {
        if (!a.write && !b.write)
          continue;
        if (a.view != b.view) {
          if (!block::orderedViewsDisjoint(fn, nullptr, a.view, b.view))
            return false;
        } else if (!independentLanes(a, b)) {
          return false;
        }
      }
  }

  if (!moments.empty())
    return vecF32.contains(block::momentSample(body));
  if (isRed) {
    Value iterV = loop.getRegionIterArgs()[0];
    Value rhs = redComb->getOperand(0) == iterV ? redComb->getOperand(1)
                                                : redComb->getOperand(0);
    return vecF32.contains(rhs);
  }
  return numStores > 0;
}

namespace {
void separateStreamTails(Operation &space, const LocalSupply &caps) {
  int64_t lanes = caps.alignment / sizeof(uint16_t);
  auto &body = space.getRegion(0).front();
  for (auto loop : llvm::make_early_inc_range(body.getOps<scf::ForOp>())) {
    int64_t length = streamExtent(space, loop, caps);
    if (length < lanes || length % lanes == 0)
      continue;
    // A stream already placed on an enclosing owner pack describes its
    // original full extent. Its transfers must stay with that loop.
    if (loop->hasAttr("dsa.member_offsets") ||
        llvm::any_of(*loop.getBody(),
                     [](Operation &op) { return op.hasAttr("dsa.stream"); }))
      continue;
    SmallVector<Operation *> sites;
    if (!streamLoop(space, loop, caps, sites, /*allowTail=*/true))
      continue;
    OpBuilder b(loop);
    Value boundary = b.create<arith::ConstantIndexOp>(
        loop.getLoc(), length - length % lanes);
    IRMapping mapping;
    auto prefix = cast<scf::ForOp>(b.clone(*loop, mapping));
    prefix.setUpperBound(boundary);
    loop.setLowerBound(boundary);
    loop.getInitArgsMutable().assign(prefix.getResults());
  }
}

struct StreamWorkspace {
  int64_t workPlanes = 0;
  int64_t scratchPlanes = 1;
  int64_t randomBytes = 0;
  int64_t extent = 0;

  void include(scf::ForOp loop, ArrayRef<Operation *> sites, int64_t length,
               const LocalSupply &caps) {
    workPlanes = std::max<int64_t>(workPlanes, sites.size());
    extent = std::max(extent, length);
    // Welford's range check and merge tree borrow two planes. The certified
    // division primitive uses six planes for reciprocal and correction.
    if (loop->hasAttr("block.moments"))
      scratchPlanes = std::max<int64_t>(scratchPlanes, 2);
    if (llvm::any_of(sites, llvm::IsaPred<arith::DivFOp>))
      scratchPlanes = 6;
    if (llvm::any_of(sites, llvm::IsaPred<iblock::PhiloxUniform>))
      randomBytes = llvm::alignTo(caps.randomScratchBytes, caps.alignment);
  }

  int64_t scratchOffset(int64_t width) const {
    return workPlanes * width * sizeof(float);
  }

  int64_t scalarOffset(int64_t width) const {
    return scratchOffset(width) +
           std::max(randomBytes, scratchPlanes * width * int64_t(sizeof(float)));
  }

  int64_t fit(int64_t available, int64_t alignment) const {
    // Both f32 and 16-bit accesses must keep their strips DMA-aligned.
    auto lanes = alignment / sizeof(uint16_t);
    int64_t width = (available - alignment) /
                    ((workPlanes + scratchPlanes) * int64_t(sizeof(float)));
    if (randomBytes && workPlanes)
      width = std::min(width, (available - alignment - randomBytes) /
                                  (workPlanes * int64_t(sizeof(float))));
    if (width < int64_t(lanes) || !extent)
      return 0;
    auto fullWidth = llvm::alignTo(extent, lanes);
    return fullWidth <= uint64_t(width) ? fullWidth
                                       : uint64_t{1} << llvm::Log2_64(width);
  }
};
struct PhiloxReuseGroup {
  int64_t extent = 0;
  SmallVector<Operation *, 4> ops;
};

PhiloxReuseGroup findPhiloxReuse(Operation &space, const LocalSupply &caps,
                                 bool requireVectorStream) {
  auto &bb = space.getRegion(0).front();
  int64_t minLanes = caps.alignment / int64_t(sizeof(uint16_t));
  struct Entry {
    Value key;
    Value base;
    int64_t extent;
    SmallVector<Operation *, 4> ops;
  };
  SmallVector<Entry, 2> groups;
  for (auto loop : bb.getOps<scf::ForOp>()) {
    if (requireVectorStream && !loop->hasAttr("dsa.vector_stream"))
      continue;
    int64_t len = streamExtent(space, loop, caps);
    if (len < 256 || len > 32768 || (minLanes > 0 && len % minLanes != 0))
      continue;
    SmallVector<iblock::PhiloxUniform, 2> loopRandoms;
    for (Operation &bop : loop.getBody()->without_terminator())
      if (auto r = dyn_cast<iblock::PhiloxUniform>(bop))
        loopRandoms.push_back(r);
    if (loopRandoms.size() != 1)
      continue;
    auto r = loopRandoms.front();
    auto base = linearPhiloxBase(r.getPosition(), loop);
    if (!base)
      continue;
    Value key = r.getKey(), bVal = *base;
    if ((key.getDefiningOp() && key.getDefiningOp()->getBlock() != &bb) ||
        (bVal && bVal.getDefiningOp() && bVal.getDefiningOp()->getBlock() != &bb))
      continue;
    bool matched = false;
    for (auto &g : groups) {
      if (g.key == key && g.base == bVal && g.extent == len) {
        g.ops.push_back(r.getOperation());
        matched = true;
        break;
      }
    }
    if (!matched)
      groups.push_back({key, bVal, len, {r.getOperation()}});
  }
  PhiloxReuseGroup best;
  int64_t bestSaved = 0;
  for (auto &g : groups) {
    if (g.ops.size() < 2)
      continue;
    int64_t saved = int64_t(g.ops.size() - 1) * g.extent;
    if (saved > bestSaved) {
      bestSaved = saved;
      best.extent = g.extent;
      best.ops = std::move(g.ops);
    }
  }
  return best;
}
} // namespace

int64_t OwnerBatch::stagedBytes() const {
  int64_t bytes = 0;
  for (auto view : views) {
    auto type = cast<MemRefType>(view.value.getType());
    bytes += view.width * (type.getElementTypeBitWidth() / 8) *
             (view.invariant ? (shared ? 1 : depth) : batch * depth);
  }
  return bytes;
}

std::optional<OwnerBatch>
ownerBatchFacts(func::FuncOp fn, const compilerinfra::TargetProfile &profile) {
  auto *caps = profile.services.get<LocalSupply>();
  auto &space = fn.front().front();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!caps || caps->alignment <= 0 || caps->consumers <= 0 || !axes ||
      axes.asArrayRef() != ArrayRef<int64_t>{0})
    return {};
  auto &body = space.getRegion(0).front();
  Value owner = body.getArgument(0);
  OwnerBatch result;
  result.owners = space.getAttrOfType<IntegerAttr>("block.owners").getInt();
  int64_t limit = std::min(caps->budget, caps->capacity);
  if (result.owners <= 0)
    return {};
  StreamWorkspace workspace;
  bool writes = false;
  for (auto &op : body.without_terminator()) {
    auto loop = dyn_cast<scf::ForOp>(op);
    if (!loop) {
      if (op.getNumRegions() || !isMemoryEffectFree(&op) ||
          llvm::any_of(op.getResultTypes(), [](Type t) {
            return isa<ShapedType>(t);
          }))
        return {};
      result.scalarWork += !isa<arith::ConstantOp>(op);
      continue;
    }
    SmallVector<Operation *> sites;
    int64_t width = streamExtent(space, loop, *caps);
    if (!streamLoop(space, loop, *caps, sites))
      return {};
    auto check = loop.walk([&](Operation *access) {
      auto ld = dyn_cast<memref::LoadOp>(access);
      auto st = dyn_cast<memref::StoreOp>(access);
      if (!ld && !st)
        return WalkResult::advance();
      Value view = ld ? ld.getMemref() : st.getMemref();
      ValueRange indices = ld ? ld.getIndices() : st.getIndices();
      auto arg = dyn_cast<BlockArgument>(view);
      bool invariant = indices.size() == 1;
      if (access->getBlock() != loop.getBody() || !arg ||
          arg.getOwner() != &fn.front() ||
          (invariant ? bool(st) : indices.size() != 2 || indices[0] != owner) ||
          indices.back() != loop.getInductionVar() ||
          dimAttr(view, "block.shape", indices.size() - 1) != width ||
          (!invariant && (dimAttr(view, "block.shape", 0) != result.owners ||
                          dimAttr(view, "block.strides", 0) != width)))
        return WalkResult::interrupt();
      auto prior = llvm::find_if(result.views, [&](const OwnerBatch::View &v) {
        return v.value == view;
      });
      if (prior == result.views.end())
        result.views.push_back({view, width, invariant, bool(st)});
      else if (st || prior->output || prior->width != width)
        return WalkResult::interrupt();
      writes |= bool(st);
      return WalkResult::advance();
    });
    if (check.wasInterrupted())
      return {};
    workspace.include(loop, sites, width, *caps);
    result.vectorWork += width * llvm::count_if(
        loop.getBody()->without_terminator(), [](Operation &op) {
          return !isa<memref::LoadOp, memref::StoreOp, arith::ConstantOp>(op);
        });
  }
  if (!writes || !workspace.extent)
    return {};
  for (auto out : result.views)
    if (out.output && llvm::any_of(result.views, [&](OwnerBatch::View other) {
          return other.value != out.value &&
                 !block::orderedViewsDisjoint(fn, nullptr, out.value,
                                              other.value);
        }))
      return {};
  result.workspace = workspace.scalarOffset(workspace.extent) + caps->alignment;
  // Widen an input reused by multiple strips once per owner. The batch
  // already supplies the raw row, so only the f32 cache needs extra space.
  int64_t cacheBytes = 0;
  for (auto view : result.views)
    if (!view.invariant && !view.output &&
        cast<MemRefType>(view.value.getType()).getElementTypeBitWidth() == 16)
      cacheBytes = std::max(cacheBytes, view.width * int64_t(sizeof(float)));
  if (auto philox = findPhiloxReuse(space, *caps, /*requireVectorStream=*/false);
      philox.extent > 0)
    cacheBytes += llvm::alignTo(philox.extent * int64_t(sizeof(float)),
                                caps->alignment);
  result.workspace += cacheBytes;
  if (result.workspace > limit || result.stagedBytes() > limit - result.workspace)
    return {};
  return result;
}

LogicalResult bindOwnerBatch(func::FuncOp fn,
                             const compilerinfra::TargetProfile &profile,
                             DictionaryAttr choice) {
  auto bytes = choice.getAs<IntegerAttr>("bytes");
  auto batch = choice.getAs<IntegerAttr>("batch");
  auto depth = choice.getAs<IntegerAttr>("depth");
  auto shared = choice.getAs<BoolAttr>("shared");
  if (!bytes || !batch || !depth || !shared)
    return failure();
  return bindOwnerBatch(fn, profile,
      OwnerChoiceAttr::get(fn.getContext(), OwnerSupplyMode::Batch,
                           bytes, batch, depth, shared, {}), false);
}

LogicalResult bindOwnerBatch(func::FuncOp fn,
                             const compilerinfra::TargetProfile &profile,
                             OwnerChoiceAttr choice, bool install) {
  auto facts = ownerBatchFacts(fn, profile);
  auto depth = choice.getDepth();
  auto batch = choice.getBatch();
  auto shared = choice.getShared();
  auto bytes = choice.getBytes();
  auto *caps = profile.services.get<LocalSupply>();
  if (!facts ||
      (depth.getInt() != 1 && (depth.getInt() != 2 || !caps->asynchronous)) ||
      batch.getInt() <= 0 || batch.getInt() > facts->owners ||
      (shared.getValue() && !llvm::any_of(facts->views, [](OwnerBatch::View v) {
         return v.invariant;
       })))
    return failure();
  facts->depth = depth.getInt();
  facts->shared = shared.getValue();
  facts->batch = 0;
  int64_t fixed = facts->stagedBytes();
  facts->batch = 1;
  int64_t perOwner = facts->stagedBytes() - fixed;
  int64_t spaceForOwners = std::min(caps->capacity, caps->budget) -
                           facts->workspace - fixed;
  if (batch.getInt() > spaceForOwners / perOwner)
    return failure();
  facts->batch = batch.getInt();
  if (facts->stagedBytes() != bytes.getInt() ||
      facts->workspace + bytes.getInt() > std::min(caps->capacity, caps->budget))
    return failure();
  auto &space = fn.front().front();
  Builder b(fn.getContext());
  SmallVector<Attribute> views;
  for (auto view : facts->views)
    views.push_back(b.getDenseI64ArrayAttr(
        {cast<BlockArgument>(view.value).getArgNumber(), view.width,
         view.invariant, view.output}));
  auto placement = b.getArrayAttr(views);
  auto layout = b.getDictionaryAttr({
      b.getNamedAttr("mode", b.getStringAttr(stringifyOwnerSupplyMode(choice.getMode()))),
      b.getNamedAttr("batch", batch), b.getNamedAttr("depth", depth),
      b.getNamedAttr("shared", shared), b.getNamedAttr("bytes", bytes),
  });
  if (install) {
    space.setAttr("dsa.owner_batch", layout);
    space.setAttr("dsa.owner_batch_views", placement);
  }
  return success(!space.hasAttr("dsa.owner_batch") ||
                 (space.getAttr("dsa.owner_batch") == layout &&
                  space.getAttr("dsa.owner_batch_views") == placement));
}

std::optional<OwnerBatch> readOwnerBatch(Operation &space) {
  auto fn = space.getParentOfType<func::FuncOp>();
  auto choice = space.getAttrOfType<DictionaryAttr>("dsa.owner_batch");
  if (!choice)
    return {};
  OwnerBatch result;
  result.owners = space.getAttrOfType<IntegerAttr>("block.owners").getInt();
  result.batch = choice.getAs<IntegerAttr>("batch").getInt();
  result.depth = choice.getAs<IntegerAttr>("depth").getInt();
  result.shared = choice.getAs<BoolAttr>("shared").getValue();
  for (auto attr : space.getAttrOfType<ArrayAttr>("dsa.owner_batch_views")) {
    auto view = cast<DenseI64ArrayAttr>(attr);
    result.views.push_back(
        {fn.getArgument(view[0]), view[1], bool(view[2]), bool(view[3])});
  }
  return result;
}

// A staged row can be overwritten by shifted exp only when every later read
// agrees on the SSA shift and math flags. Bind each read to that producer.
static LogicalResult
bindCachedReads(func::FuncOp fn, ArrayRef<int64_t> cache,
                ArrayRef<Operation *> philoxOps,
                const compilerinfra::TargetProfile &profile, bool install) {
  const auto &caps = *profile.services.get<LocalSupply>();
  auto &space = fn.front().front();
  auto &bb = space.getRegion(0).front();
  Builder b(fn.getContext());
  DenseMap<Operation *, CacheAccessAttr> actions;
  if (!cache.empty()) {
    Value view = fn.getArgument(cache[0]);
    int64_t length = cache[1];
    space.walk([&](Operation *op) {
      if (op->getName().stripDialect() != "slice_read" ||
          op->hasAttr("dsa.stream") || op->getOperand(0) != view ||
          !cast<MemRefType>(view.getType()).getElementType().isF32() ||
          op->getAttrOfType<IntegerAttr>("axis").getInt() !=
              cast<MemRefType>(view.getType()).getRank() - 1 ||
          kir::memberExtent(fn, op->getResult(0), "block.shape") != length)
        return;
      if (llvm::equal(op->getOperands().drop_front(),
                      llvm::map_range(cache.drop_front(3), [&](int64_t i) {
                        return bb.getArgument(i);
                      })))
        actions[op] = CacheAccessAttr::get(b.getContext(), CacheAccess::ReadRow);
    });
    auto matches = [&](memref::LoadOp ld) {
      return ld && ld.getMemref() == view &&
             llvm::equal(ld.getIndices().drop_back(),
                         llvm::map_range(cache.drop_front(3), [&](int64_t i) {
                           return bb.getArgument(i);
                         }));
    };
    auto matchShiftedRowExp = [&](scf::ForOp lp, Value &shiftOut,
                                  Operation *&subOut,
                                  Operation *&expOut) -> bool {
      memref::LoadOp hitLd;
      int viewRefs = 0;
      lp.getBody()->walk([&](Operation *sub) {
        if (llvm::is_contained(sub->getOperands(), view)) {
          ++viewRefs;
          if (auto l = dyn_cast<memref::LoadOp>(sub))
            hitLd = l;
        }
      });
      if (viewRefs != 1 || !hitLd || !matches(hitLd))
        return false;
      Value rowF32 = hitLd.getResult();
      if (!rowF32.getType().isF32()) {
        if (!rowF32.hasOneUse())
          return false;
        Operation *ext = *rowF32.getUsers().begin();
        if (ext->getName().getStringRef() != "arith.extf" ||
            !ext->getResult(0).getType().isF32())
          return false;
        rowF32 = ext->getResult(0);
      }
      if (!rowF32.hasOneUse())
        return false;
      auto subOp = dyn_cast<arith::SubFOp>(*rowF32.getUsers().begin());
      if (!subOp || subOp.getLhs() != rowF32 ||
          !lp.isDefinedOutsideOfLoop(subOp.getRhs()) ||
          !subOp.getResult().hasOneUse())
        return false;
      Operation *eOp = *subOp.getResult().getUsers().begin();
      if (eOp->getName().getStringRef() != "math.exp")
        return false;
      shiftOut = subOp.getRhs();
      subOut = subOp.getOperation();
      expOut = eOp;
      return true;
    };

    Value cachedShift;
    bool approximate = false;
    for (auto loop : bb.getOps<scf::ForOp>()) {
      if (!loop->hasAttr("dsa.vector_stream"))
        continue;
      int64_t extent = streamExtent(space, loop, caps);
      if (extent > length)
        continue;
      loop.walk([&](memref::LoadOp ld) {
        if (matches(ld))
          actions[ld] = CacheAccessAttr::get(b.getContext(), CacheAccess::ReadRow);
      });
      if (extent != length)
        continue;
      auto &body = *loop.getBody();
      if (loop.getNumResults() == 1 && !cachedShift) {
        Operation *redComb =
            body.getTerminator()->getOperand(0).getDefiningOp();
        Value iterV = loop.getRegionIterArgs()[0];
        Value rhs = redComb->getOperand(0) == iterV ? redComb->getOperand(1)
                                                    : redComb->getOperand(0);
        memref::LoadOp redLd;
        if (auto l = rhs.getDefiningOp<memref::LoadOp>())
          redLd = l;
        else if (rhs.getDefiningOp() &&
                 rhs.getDefiningOp()->getName().getStringRef() == "arith.extf")
          redLd = rhs.getDefiningOp()
                      ->getOperand(0)
                      .getDefiningOp<memref::LoadOp>();
        int otherOps = 0;
        for (Operation &bop : body.without_terminator())
          if (&bop != redComb && &bop != redLd.getOperation() &&
              &bop != rhs.getDefiningOp())
            ++otherOps;
        if (redLd && otherOps == 0 && matches(redLd)) {

          actions[loop] = CacheAccessAttr::get(b.getContext(), CacheAccess::ReduceRow);
          continue;
        }
      }
      Value shift;
      Operation *sub = nullptr, *exp = nullptr;
      if (!matchShiftedRowExp(loop, shift, sub, exp))
        continue;
      bool afn = compilerinfra::hasFastMath(exp, arith::FastMathFlags::afn,
                                            profile.numerical);
      if (cachedShift) {
        if (shift == cachedShift && afn == approximate) {
          actions[sub] = CacheAccessAttr::get(b.getContext(), CacheAccess::ReuseShift);
          actions[exp] = CacheAccessAttr::get(b.getContext(), CacheAccess::ReuseExp);
        }
        continue;
      }
      bool reuse = false;
      for (Operation *next = loop->getNextNode();
           next && !next->hasTrait<OpTrait::IsTerminator>();
           next = next->getNextNode()) {
        if (!next->walk([&](Operation *op) {
                   return llvm::is_contained(op->getOperands(), view)
                              ? WalkResult::interrupt()
                              : WalkResult::advance();
                 })
                 .wasInterrupted())
          continue;
        auto user = dyn_cast<scf::ForOp>(next);
        Value shift2;
        Operation *sub2 = nullptr, *exp2 = nullptr;
        if (!user || !user->hasAttr("dsa.vector_stream") ||
            !matchShiftedRowExp(user, shift2, sub2, exp2) || shift2 != shift ||
            compilerinfra::hasFastMath(exp2, arith::FastMathFlags::afn,
                                       profile.numerical) != afn) {
          reuse = false;
          break;
        }
        reuse = true;
      }
      if (reuse) {
        actions[exp] = CacheAccessAttr::get(b.getContext(), CacheAccess::WriteExp);
        actions[loop] = CacheAccessAttr::get(b.getContext(), CacheAccess::PublishExp);
        cachedShift = shift;
        approximate = afn;
      }
    }
  }
  if (philoxOps.size() >= 2) {
    actions[philoxOps.front()] =
        CacheAccessAttr::get(b.getContext(), CacheAccess::WritePhilox);
    for (Operation *op : philoxOps.drop_front())
      actions[op] =
          CacheAccessAttr::get(b.getContext(), CacheAccess::ReusePhilox);
  }
  auto status = space.walk([&](Operation *op) {
    auto kind = actions.lookup(op);
    if (install && kind)
      op->setAttr("dsa.cached_access", kind);
    auto a = op->getAttrOfType<CacheAccessAttr>("dsa.cached_access");
    if (a != kind) {
      op->emitError("invalid use of the resident row");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return success(!status.wasInterrupted());
}
LogicalResult scheduleStreams(func::FuncOp fn,
                              const compilerinfra::TargetProfile &profile,
                              int64_t privateBytes, bool install) {
  auto &space = fn.front().front();
  auto &bb = space.getRegion(0).front();
  auto &caps = *profile.services.get<LocalSupply>();
  Builder b(fn.getContext());
  auto memberBytes =
      space.getAttrOfType<IntegerAttr>("dsa.member_bytes").getInt();
  auto slabBytes = space.getAttrOfType<IntegerAttr>("dsa.owner_bytes").getInt();
  auto streamAttr = space.getAttrOfType<IntegerAttr>("dsa.stream_bytes");
  auto defAttr = space.getAttrOfType<IntegerAttr>("dsa.deferred_bytes");
  const int64_t alignment = caps.alignment;
  const int64_t limit = std::min(caps.budget, caps.capacity);
  auto ownerBatch = readOwnerBatch(space);
  if (install && !privateBytes && !ownerBatch) {
    separateStreamTails(space, caps);
    int64_t reserved = llvm::alignTo(memberBytes, alignment) +
                       llvm::alignTo(slabBytes, alignment);
    if (streamAttr)
      reserved += llvm::alignTo(streamAttr.getInt(), alignment);
    if (defAttr)
      reserved += llvm::alignTo(defAttr.getInt(), alignment);
    StreamWorkspace provisional;
    space.walk([&](scf::ForOp loop) {
      SmallVector<Operation *> sites;
      if (streamLoop(space, loop, caps, sites))
        provisional.include(loop, sites, streamExtent(space, loop, caps), caps);
    });
    if (int64_t width = provisional.fit(limit - reserved, alignment)) {
      auto canPlace = [&](scf::ForOp loop) {
        SmallVector<Operation *> sites;
        return streamLoop(space, loop, caps, sites);
      };
      if (failed(block::prepareOnlineOwnerStrips(space, width, canPlace)) ||
          failed(block::fuseOnlineOwnerStrips(space)))
        return space.emitError("cannot form online stream panels");
    }
  }
  auto field = [&](Operation &op, StringRef key, Attribute v) {
    if (install && v)
      op.setAttr(key, v);
    return op.getAttr(key) == v;
  };
  DenseMap<Operation *, SmallVector<Operation *>> scheduled;
  space.walk([&](scf::ForOp loop) {
    SmallVector<Operation *> sites;
    if (!privateBytes && streamLoop(space, loop, caps, sites))
      scheduled[loop] = std::move(sites);
  });
  bool needsReduce = false;
  space.walk([&](Operation *op) {
    if (op->getName().stripDialect() == "lane_sum") {
      auto im = op->getAttrOfType<MemberModeAttr>("dsa.vector_mode");
      if (!im ||
          (im.getValue() != MemberMode::ReduceProduct &&
           im.getValue() != MemberMode::DeferredReduction))
        needsReduce = true;
    }
  });
  StreamWorkspace workspace;
  for (const auto &[op, sites] : scheduled) {
    auto loop = cast<scf::ForOp>(op);
    workspace.include(loop, sites, streamExtent(space, loop, caps), caps);
  }
  int64_t usedNram = privateBytes + (ownerBatch ? ownerBatch->stagedBytes() : 0);
  if (needsReduce)
    usedNram += 256;
  usedNram += llvm::alignTo(memberBytes, alignment);
  if (defAttr)
    usedNram += llvm::alignTo(defAttr.getInt(), alignment);
  usedNram += llvm::alignTo(slabBytes, alignment);
  auto needsStreamBuffer = [&]() {
    return space.walk([&](scf::ForOp loop) {
      if (!scheduled.contains(loop) &&
          llvm::any_of(*loop.getBody(),
                       [](Operation &op) { return op.hasAttr("dsa.stream"); }))
        return WalkResult::interrupt();
      return WalkResult::advance();
    }).wasInterrupted();
  };
  auto streamBufferBytes = [&]() {
    return streamAttr ? llvm::alignTo(streamAttr.getInt(), alignment) : 0;
  };
  bool needsStreamBuf = needsStreamBuffer();
  if (needsStreamBuf)
    usedNram += streamBufferBytes();
  if (!scheduled.empty() && !workspace.fit(limit - usedNram, alignment)) {
    scheduled.clear();
    workspace = {};
    if (!needsStreamBuf && needsStreamBuffer()) {
      needsStreamBuf = true;
      usedNram += streamBufferBytes();
    }
  }
  auto check = space.walk([&](scf::ForOp loop) {
    auto selected = scheduled.contains(loop) ? b.getUnitAttr() : UnitAttr{};
    return field(*loop, "dsa.vector_stream", selected)
               ? WalkResult::advance()
               : WalkResult::interrupt();
  });
  if (check.wasInterrupted())
    return space.emitError("invalid stream vectorization layout");
  SmallVector<int64_t> cache;
  PhiloxReuseGroup philoxReuse;
  int64_t philoxCacheLen = 0;
  int64_t chunk = 0, poolBytes = 0, staging = 0;
  if (workspace.extent) {
    const int64_t minLanes = alignment / sizeof(uint16_t);
    const int64_t minPoolBytes = workspace.scalarOffset(minLanes) + alignment;

    auto candPhilox = findPhiloxReuse(space, caps, /*requireVectorStream=*/true);
    if (candPhilox.extent > 0) {
      int64_t philoxBytes =
          llvm::alignTo(candPhilox.extent * int64_t(sizeof(float)), alignment);
      if (usedNram + philoxBytes + llvm::alignTo(minPoolBytes, alignment) <=
          limit) {
        philoxCacheLen = candPhilox.extent;
        philoxReuse = std::move(candPhilox);
        usedNram += philoxBytes;
      }
    }

    // Identify hot multi-pass contiguous "In" row view to stage once in NRAM.
    if (auto abiParsed = llvm::json::parse(
            fn->getAttrOfType<StringAttr>("kir.abi").getValue());
        abiParsed) {
      if (auto *abiArr = abiParsed->getAsArray()) {
        struct CandRow {
          Value view;
          int64_t len = 0;
          SmallVector<Value, 4> outer;
          int hits = 0;
          bool needsRaw = false;
        };
        SmallVector<CandRow, 4> cands;
        auto recordRead = [&](Value v, ValueRange outer, int64_t len,
                              bool rawNeeded) {
          auto ba = dyn_cast<BlockArgument>(v);
          if (!ba || ba.getOwner() != &fn.front() || len < 64 || len > 32768 ||
              (len % 64 != 0))
            return;
          auto *obj = (*abiArr)[ba.getArgNumber()].getAsObject();
          if (!obj || obj->getString("direction").value_or("") != "In")
            return;
          Type et = cast<MemRefType>(v.getType()).getElementType();
          if (!et.isF32() && !et.isF16() && !et.isBF16())
            return;
          if (ownerBatch && (et.isF32() || outer.empty()))
            return;
          if (llvm::any_of(outer, [&](Value c) {
                auto ca = dyn_cast<BlockArgument>(c);
                return !ca || ca.getOwner() != &bb;
              }))
            return;
          for (auto &cr : cands) {
            if (cr.view == v && cr.len == len &&
                cr.outer.size() == outer.size() &&
                std::equal(cr.outer.begin(), cr.outer.end(), outer.begin())) {
              ++cr.hits;
              cr.needsRaw |= rawNeeded;
              return;
            }
          }
          CandRow nr;
          nr.view = v;
          nr.len = len;
          nr.outer.assign(outer.begin(), outer.end());
          nr.hits = 1;
          nr.needsRaw = rawNeeded;
          cands.push_back(std::move(nr));
        };

        for (Operation &topOp : bb.without_terminator()) {
          if (auto lOp = dyn_cast<scf::ForOp>(topOp)) {
            if (!lOp->hasAttr("dsa.vector_stream"))
              continue;
            int64_t lN = streamExtent(space, lOp, caps);
            for (Operation &bop : lOp.getBody()->without_terminator()) {
              if (auto ld = dyn_cast<memref::LoadOp>(bop)) {
                int64_t rnk =
                    cast<MemRefType>(ld.getMemref().getType()).getRank();
                if (dimAttr(ld.getMemref(), "block.strides", rnk - 1) == 1 &&
                    dimAttr(ld.getMemref(), "block.shape", rnk - 1) == lN) {
                  bool rawNeeded =
                      !ld.getType().isF32() &&
                      llvm::any_of(ld.getResult().getUsers(), [](Operation *u) {
                        return u->getName().getStringRef() != "arith.extf";
                      });
                  recordRead(ld.getMemref(), ld.getIndices().drop_back(), lN,
                             rawNeeded);
                }
              }
            }
          } else if (topOp.getName().stripDialect() == "slice_read" &&
                     !topOp.hasAttr("dsa.stream")) {
            Value base = topOp.getOperand(0);
            int64_t axis = topOp.getAttrOfType<IntegerAttr>("axis").getInt();
            int64_t rnk = cast<MemRefType>(base.getType()).getRank();
            if (axis == rnk - 1 && dimAttr(base, "block.strides", axis) == 1) {
              int64_t lN =
                  kir::memberExtent(fn, topOp.getResult(0), "block.shape");
              bool rawNeeded =
                  !cast<MemRefType>(base.getType()).getElementType().isF32();
              recordRead(base, topOp.getOperands().drop_front(1), lN,
                         rawNeeded);
            }
          }
        }

        int bestIdx = -1, bestHits = 1;
        for (size_t i = 0; i < cands.size(); ++i) {
          if (cands[i].hits > bestHits) {
            bestHits = cands[i].hits;
            bestIdx = int(i);
          }
        }
        if (bestIdx >= 0) {
          auto &best = cands[bestIdx];
          Type et = cast<MemRefType>(best.view.getType()).getElementType();
          bool allocRaw = !et.isF32() && best.needsRaw;
          int64_t f32Bytes = llvm::alignTo(best.len * 4, alignment);
          int64_t rawBytes =
              allocRaw && !ownerBatch ? llvm::alignTo(best.len * 2, alignment) : 0;
          int64_t minStagePool =
              (!et.isF32() && !allocRaw && !ownerBatch)
                  ? std::max<int64_t>(minPoolBytes, best.len * 2)
                  : minPoolBytes;
          if (usedNram + f32Bytes + rawBytes +
                  llvm::alignTo(minStagePool, alignment) <=
              limit) {
            cache = {cast<BlockArgument>(best.view).getArgNumber(), best.len,
                     allocRaw};
            for (auto v : best.outer)
              cache.push_back(cast<BlockArgument>(v).getArgNumber());
            if (!et.isF32() && !allocRaw && !ownerBatch)
              staging = best.len * 2;
            usedNram += f32Bytes + rawBytes;
          }
        }
      }
    } else if (!abiParsed) {
      llvm::consumeError(abiParsed.takeError());
    }

    chunk = workspace.fit(limit - usedNram, alignment);
    if (chunk)
      poolBytes = std::max(workspace.scalarOffset(chunk) + alignment, staging);
  }

  if (!field(space, "dsa.reduce_scratch",
             needsReduce ? b.getUnitAttr() : UnitAttr{}) ||
      !field(space, "dsa.stream_scratch",
             needsStreamBuf ? b.getUnitAttr() : UnitAttr{}) ||
      !field(space, "dsa.cached_row",
             cache.empty() ? DenseI64ArrayAttr{}
                           : b.getDenseI64ArrayAttr(cache)) ||
      !field(space, "dsa.cached_philox",
             philoxCacheLen ? b.getI64IntegerAttr(philoxCacheLen)
                            : IntegerAttr{}) ||
      !field(space, "dsa.vector_pool",
             poolBytes ? b.getDenseI64ArrayAttr(
                             {poolBytes, workspace.scratchOffset(chunk),
                              workspace.scalarOffset(chunk)})
                       : DenseI64ArrayAttr{}))
    return space.emitError("stream working set disagrees with the selected "
                           "loops and storage budget");
  if (failed(bindCachedReads(fn, cache, philoxReuse.ops, profile, install)))
    return failure();
  DenseMap<Operation *, SmallVector<int64_t>> offsets;
  auto tiles = space.walk([&](scf::ForOp loop) {
    StreamTileAttr tile;
    if (poolBytes && loop->hasAttr("dsa.vector_stream")) {
      auto n = streamExtent(space, loop, caps);
      tile = StreamTileAttr::get(b.getContext(), n, std::min(n, chunk));
      int64_t next = 0;
      for (Operation *op : scheduled[loop]) {
        auto cached = op->getAttrOfType<CacheAccessAttr>("dsa.cached_access");
        if (cached &&
            (cached.getValue() == CacheAccess::ReuseShift ||
             cached.getValue() == CacheAccess::ReuseExp ||
             cached.getValue() == CacheAccess::WriteExp ||
             cached.getValue() == CacheAccess::ReadRow ||
             cached.getValue() == CacheAccess::WritePhilox ||
             cached.getValue() == CacheAccess::ReusePhilox))
          continue;
        if (auto ext = dyn_cast<arith::ExtFOp>(op)) {
          auto *src = ext.getIn().getDefiningOp();
          if (src && src->getAttr("dsa.cached_access") ==
                         CacheAccessAttr::get(b.getContext(), CacheAccess::ReadRow))
            continue;
        }
        if (auto iff = dyn_cast<scf::IfOp>(op);
            iff && iff.getCondition().getDefiningOp<arith::CmpIOp>()) {
          Value base = iff.elseBlock()->getTerminator()->getOperand(0);
          if (llvm::all_of(base.getUsers(), [&](Operation *user) {
                return iff->isProperAncestor(user);
              }))
            continue;
        }
        offsets[op].push_back(next);
        next += chunk * sizeof(float);
      }
    }
    return field(*loop, "dsa.stream_tile", tile) ? WalkResult::advance()
                                                 : WalkResult::interrupt();
  });
  if (tiles.wasInterrupted())
    return space.emitError("invalid vector stream tile");
  auto bound = space.walk([&](Operation *op) {
    auto it = offsets.find(op);
    auto slots = it == offsets.end() ? DenseI64ArrayAttr{}
                                     : b.getDenseI64ArrayAttr(it->second);
    return field(*op, "dsa.stream_offsets", slots) ? WalkResult::advance()
                                                   : WalkResult::interrupt();
  });
  if (bound.wasInterrupted())
    return space.emitError("invalid stream working buffer offset");
  return success();
}
} // namespace intentdsl::dsa
