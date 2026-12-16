#include "StripProjection.h"
#include "IndexedCarries.h"
#include "OwnerPredication.h"
#include "OwnerConversion.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block {
Fragment StripProjection::get(Value source) {
  if (auto it = placements.find(source); it != placements.end())
    return it->second;
  Value v = capture(source);
  return {v, isa<ShapedType>(v.getType()) ? Axis::Owner : Axis::Scalar};
}
Fragment StripProjection::uniform(Fragment fragment) {
  if (fragment.axis != Axis::Owner)
    return fragment;
  auto tile = cast<RankedTensorType>(fragment.value.getType());
  if (auto it = uniformCoordinates.find(fragment.value);
      it != uniformCoordinates.end())
    return {it->second, Axis::Scalar};
  auto v = fragment.value;
  OpBuilder::InsertionGuard guard(t.b);
  if (destination)
    if (auto strip = destination->getParentOfType<scf::ForOp>();
        strip && strip.isDefinedOutsideOfLoop(v))
      t.b.setInsertionPoint(strip);
  if (tile.getRank() == 2) {
    assert(singleOwner && "only a single owner can drop its payload axis");
    auto type = t.shaped({tile.getDimSize(1)}, tile.getElementType());
    auto broadcast = v.getDefiningOp<iblock::TileBroadcast>();
    if (broadcast && !isa<ShapedType>(broadcast.getValue().getType()))
      v = t.like(broadcast.getValue(), type);
    else
      v = t.op("drop_unit_owner", v, type)->getResult(0);
  } else {
    if (t.rows != t.logical)
      v = t.op("tile_prefix", v, t.shaped({t.logical}, tile.getElementType()))
              ->getResult(0);
    v = t.reduce(v, "min", 0);
  }
  uniformCoordinates[fragment.value] = v;
  return {v, Axis::Scalar};
}

Type StripProjection::type(Axis axis, Type element, int64_t payload) {
  if (element.isIndex())
    element = t.b.getI64Type();
  SmallVector<int64_t, 3> shape;
  if (axis == Axis::Owner || axis == Axis::Both)
    shape.push_back(t.rows);
  bool payloadBeforeMember = memberPayload && payload && axis == Axis::Member;
  if (payloadBeforeMember)
    shape.push_back(payload);
  if (axis == Axis::Member || axis == Axis::Both)
    shape.push_back(width);
  if (payload && !payloadBeforeMember)
    shape.push_back(payload);
  return t.shaped(shape, element);
}
Axis StripProjection::join(Axis a, Axis b) {
  if (a == b || b == Axis::Scalar)
    return a;
  return a == Axis::Scalar ? b : Axis::Both;
}
Value StripProjection::expand(Fragment x, Axis axis, int64_t payload) {
  int dim = payload && x.axis == Axis::Scalar ? 1 : 0;
  if (memberPayload && payload)
    dim = x.axis == Axis::Member ? 1 : 0;
  if (axis == Axis::Both)
    dim = x.axis == Axis::Member ? 1 : 0;
  return t.broadcast(x.value, type(axis, t.elem(x.value.getType()), payload), dim);
}
void StripProjection::replace(Operation *op, Value value, Axis axis,
                              PatternRewriter &rw) {
  Value replacement = value;
  if (destination)
    replacement = rw.create<UnrealizedConversionCastOp>(
                        op->getLoc(), op->getResult(0).getType(), value)
                      .getResult(0);
  placements[replacement] = {value, axis};
  rw.replaceOp(op, replacement);
}
Value StripProjection::address(Value base, ValueRange indices, Axis axis,
                              bool &flat) {
  SmallVector<Value> coords;
  SmallVector<int64_t> projection;
  flat = llvm::any_of(indices,
                      [&](Value v) { return get(v).axis == Axis::Both; });
  // A row projection uses the same address shape in folds and maps.
  // This lets CSE reuse reads once their loops have been folded.
  bool flattenReduction =
      reduction && t.rows == 1 && !t.space.hasAttr("block.row_projection");
  if (axis == Axis::Both &&
      (flattenReduction || !llvm::any_of(indices, [&](Value v) {
         return get(v).axis == Axis::Owner;
       })))
    flat = true;
  for (Value v : indices) {
    Fragment x = get(v);
    if (singleOwner && memberPayload)
      x = uniform(x);
    x.value = t.widen(x.value);
    if (this->base) {
      x = uniform(x);
      x = {expand(x, Axis::Member), Axis::Member};
    }
    coords.push_back(flat ? t.reshapeTile(expand(x, Axis::Both), {t.rows * width})
                          : x.value);
    int64_t dim = 0;
    if (x.axis == Axis::Scalar)
      dim = -1;
    else if (axis == Axis::Both && x.axis == Axis::Member)
      dim = 1;
    projection.push_back(flat ? 0 : dim);
  }
  return t.address(base, coords, projection);
}
Value StripProjection::mask(Axis axis) {
  if (base) {
    if (axis == Axis::Both && pairedLive)
      return pairedLive;
    return expand({inside, Axis::Member}, axis);
  }
  if (!inside) {
    if (axis == Axis::Owner || axis == Axis::Both)
      return expand({active, Axis::Owner}, axis);
    return t.like(t.reduce(active, "max", 0), type(axis, t.b.getI1Type()));
  }
  if (axis == Axis::Both)
    return t.b.create<arith::AndIOp>(t.loc, expand({active, Axis::Owner}, axis),
                                     expand({inside, Axis::Member}, axis));
  Value owners = axis == Axis::Owner ? active : t.reduce(active, "max", 0);
  Value members = axis == Axis::Member ? inside : t.reduce(inside, "max", 0);
  auto ty = type(axis, t.b.getI1Type());
  return t.b.create<arith::AndIOp>(t.loc, t.like(owners, ty),
                                   t.like(members, ty));
}

Value StripProjection::mask(Axis axis, Value condition) {
  auto predicate = get(condition);
  if (singleOwner && memberPayload)
    predicate = uniform(predicate);
  if (!base && predicate.axis == Axis::Owner &&
      (axis == Axis::Both || axis == Axis::Owner)) {
    Value owners = intersectOwnerMasks(t.b, t.loc, active, predicate.value);
    Value valid = expand({owners, Axis::Owner}, axis);
    if (!inside)
      return valid;
    Value members = axis == Axis::Both
                        ? expand({inside, Axis::Member}, axis)
                        : t.like(t.reduce(inside, "max", 0), valid.getType());
    return intersectOwnerMasks(t.b, t.loc, valid, members);
  }
  return intersectOwnerMasks(t.b, t.loc, mask(axis), expand(predicate, axis));
}

Value StripProjection::panelLaneMask(Value lane) {
  // Project the range comparisons to one member before forming the mask.
  // The per-owner bounds and activity still apply to nonuniform panels.
  Value position = t.b.create<arith::AddIOp>(t.loc, base, lane);
  auto maskType = type(Axis::Owner, t.b.getI1Type());
  if (pairedLive)
    position = t.like(position, type(Axis::Owner, position.getType()));
  auto cmp = [&](arith::CmpIPredicate pred, Value bound) -> Value {
    return t.b.create<arith::CmpIOp>(
        t.loc, pred, position, t.like(bound, position.getType()));
  };
  Value lower = cmp(arith::CmpIPredicate::sge, panelLower);
  Value upper = cmp(arith::CmpIPredicate::slt, panelUpper);
  Value member = t.b.create<arith::AndIOp>(t.loc, lower, upper);
  if (pairedLive)
    return t.b.create<arith::AndIOp>(t.loc, member, active);
  return t.like(member, maskType);
}

Value StripProjection::panelDomain(Value first, Value limit, Value lower,
                                   Value upper, bool uniformTokens) {
  Value lanes = t.lanes(width);
  Value indices = t.b.create<arith::AddIOp>(
      t.loc, t.like(base, lanes.getType()), lanes);
  auto lowerBound = [&](Value i, Value bound) {
    return t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::sge, i, bound);
  };
  auto upperBound = [&](Value i, Value bound) {
    return t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::slt, i, bound);
  };
  auto intersect = [&](Value a, Value b) -> Value {
    return t.b.create<arith::AndIOp>(t.loc, a, b);
  };
  if (full) {
    auto one = t.b.create<arith::ConstantOp>(t.loc, t.b.getBoolAttr(true));
    inside = t.like(one, type(Axis::Member, t.b.getI1Type()));
    return indices;
  }
  panelLower = uniformTokens ? first : lower;
  panelUpper = uniformTokens ? limit : upper;
  bool provenLower = false;
  if (auto constFirst = getConstantIntValue(first))
    if (auto barg = dyn_cast<BlockArgument>(base))
      if (auto outerFor =
              dyn_cast_or_null<scf::ForOp>(barg.getOwner()->getParentOp());
          outerFor && barg == outerFor.getInductionVar()) {
        auto constStart = getConstantIntValue(outerFor.getLowerBound());
        auto constStep = getConstantIntValue(outerFor.getStep());
        if (constStart && constStep && *constStep > 0 &&
            *constStart >= *constFirst)
          provenLower = true;
      }
  Value upperMask = upperBound(indices, t.like(limit, indices.getType()));
  inside = provenLower
               ? upperMask
               : intersect(lowerBound(indices, t.like(first, indices.getType())),
                           upperMask);
  if (uniformTokens)
    return indices;
  auto across = [&](Value value, Axis axis) {
    return expand({value, axis}, Axis::Both);
  };
  Value positions = across(indices, Axis::Member);
  pairedLive = intersect(lowerBound(positions, across(lower, Axis::Owner)),
                         upperBound(positions, across(upper, Axis::Owner)));
  pairedLive = intersect(pairedLive, across(active, Axis::Owner));
  if (repairMaskedNaN)
    inside = t.reduce(pairedLive, "max", 0);
  return indices;
}
int64_t StripProjection::payload(Value result) const {
  if (memberPayload && isa<RankedTensorType>(result.getType()))
    return memberPayload;
  return payloads ? payloads->lookup(result) : 0;
}
Axis StripProjection::lift(Value result, SmallVectorImpl<Fragment> &inputs) {
  Axis axis = Axis::Scalar;
  for (auto &input : inputs) {
    if (singleOwner || (shared && shared->contains(result)))
      input = uniform(input);
    axis = join(axis, input.axis);
  }
  return singleOwner && payload(result) ? Axis::Member : axis;
}
void StripProjection::setInsertionPoint(Operation *op) {
  t.b.setInsertionPoint(destination ? destination : op);
}
bool StripProjection::handles(Operation *op) const {
  return !deferred || !deferred->contains(op);
}

namespace {
bool onlyUsedByGuardedStores(Value value, Value condition) {
  Block *scope = value.getParentBlock();
  SmallVector<Value> pending{value};
  llvm::SmallDenseSet<Value> visited;
  while (!pending.empty()) {
    Value next = pending.pop_back_val();
    if (!visited.insert(next).second)
      continue;
    for (Operation *user : next.getUsers()) {
      if (auto branch = dyn_cast<scf::IfOp>(user->getParentOp());
          branch && branch->getBlock() == scope &&
          branch.getCondition() == condition && isa<memref::StoreOp>(user) &&
          guardedOwnerEffect(branch) == user)
        continue;
      if (user->getBlock() != scope || !isPure(user))
        return false;
      llvm::append_range(pending, user->getResults());
    }
  }
  return true;
}

template <class Op>
std::optional<Fragment> projectMemberAccess(StripProjection &s, Op op,
                                           Value condition,
                                           Value guardedResult = {}) {
  Axis axis = s.base ? Axis::Member : Axis::Scalar;
  if (!s.base)
    for (Value v : op.getIndices())
      axis = s.join(axis, s.get(v).axis);
  if constexpr (std::is_same_v<Op, memref::LoadOp>) {
    if (!s.base && axis == Axis::Member && condition &&
        s.get(condition).axis == Axis::Owner && !s.memberPayload) {
      // Address sharing and the shape of the padded result are separate.
      // Read each member once if some owner requests it, then give inactive
      // owners the same zero they would receive from a masked read.
      Value owners = intersectOwnerMasks(s.t.b, s.t.loc, s.active,
                                         s.get(condition).value);
      Value any = s.t.reduce(owners, "max", 0);
      Value valid = intersectOwnerMasks(
          s.t.b, s.t.loc, s.inside,
          s.t.like(any, s.type(Axis::Member, s.t.b.getI1Type())));
      bool flat = false;
      Value address = s.address(op.getMemRef(), op.getIndices(), axis, flat);
      Value value = s.t.read(op.getMemRef(), address, valid);
      if (guardedResult && onlyUsedByGuardedStores(guardedResult, condition))
        return Fragment{value, Axis::Member};
      Value tile = s.expand({value, Axis::Member}, Axis::Both);
      Value zero = s.t.b.create<arith::ConstantOp>(
          s.t.loc, s.t.b.getZeroAttr(s.t.elem(value.getType())));
      return Fragment{s.t.select(s.expand({owners, Axis::Owner}, Axis::Both),
                                 tile, s.t.like(zero, tile.getType())),
                      Axis::Both};
    }
  }
  if constexpr (std::is_same_v<Op, memref::StoreOp>)
    axis = Axis::Both;
  if (condition)
    axis = s.join(axis, s.get(condition).axis);
  if (s.singleOwner && s.memberPayload) {
    if (axis == Axis::Both)
      axis = Axis::Member;
    else if (axis == Axis::Owner)
      axis = Axis::Scalar;
  }
  constexpr bool isStore = std::is_same_v<Op, memref::StoreOp>;
  if (!s.base && !s.singleOwner && !s.memberPayload && axis == Axis::Both &&
      s.t.rows > 1 && s.width > 1 &&
      (!condition || s.get(condition).axis != Axis::Both)) {
    Type elemTy = getElementTypeOrSelf(op.getMemRef().getType());
    auto viewArg = dyn_cast<BlockArgument>(op.getMemRef());
    auto strides =
        viewArg && viewArg.getOwner() == &s.t.fn.front()
            ? s.t.fn.getArgAttrOfType<DenseI64ArrayAttr>(
                  viewArg.getArgNumber(), "block.strides")
            : DenseI64ArrayAttr{};
    if (!elemTy.isInteger(1) && strides &&
        strides.size() == op.getIndices().size() &&
        !llvm::any_of(op.getIndices(),
                      [&](Value v) { return s.get(v).axis == Axis::Both; })) {
      int64_t minOwnerStride = INT64_MAX, minMemberStride = INT64_MAX;
      bool hasOwner = false, hasMember = false;
      for (auto [i, v] : llvm::enumerate(op.getIndices())) {
        Axis a = s.get(v).axis;
        int64_t st = std::abs(strides[i]);
        if (a == Axis::Owner) {
          hasOwner = true;
          if (st > 0)
            minOwnerStride = std::min(minOwnerStride, st);
        } else if (a == Axis::Member) {
          hasMember = true;
          if (st > 0)
            minMemberStride = std::min(minMemberStride, st);
        }
      }
      if (hasOwner && hasMember && minOwnerStride < minMemberStride) {
        SmallVector<Value> coords;
        SmallVector<int64_t> projection;
        for (Value v : op.getIndices()) {
          Fragment x = s.get(v);
          coords.push_back(s.t.widen(x.value));
          projection.push_back(x.axis == Axis::Scalar   ? -1
                               : x.axis == Axis::Member ? 0
                                                        : 1);
        }
        Value addr = s.t.address(op.getMemRef(), coords, projection);
        bool allActive =
            s.t.exactOwners && s.active == s.t.active && !s.inside;
        Value valid;
        if (condition || !(allActive || (!isStore && s.full))) {
          Type maskTy = s.t.shaped({s.width, s.t.rows}, s.t.b.getI1Type());
          Value owners = s.active;
          Value members = s.inside;
          if (condition) {
            Fragment pred = s.get(condition);
            if (pred.axis == Axis::Owner)
              owners = intersectOwnerMasks(s.t.b, s.t.loc, owners, pred.value);
            else if (pred.axis == Axis::Member)
              members = members ? intersectOwnerMasks(s.t.b, s.t.loc, members,
                                                      pred.value)
                                : pred.value;
            else
              owners = intersectOwnerMasks(
                  s.t.b, s.t.loc, owners,
                  s.t.like(pred.value, owners.getType()));
          }
          valid = s.t.like(owners, maskTy, /*axis=*/1);
          if (members)
            valid = s.t.b.create<arith::AndIOp>(
                s.t.loc, valid, s.t.like(members, maskTy, /*axis=*/0));
        }
        if constexpr (isStore) {
          Value val = s.expand(s.get(op.getValue()), Axis::Both);
          Type transTy = s.t.shaped({s.width, s.t.rows},
                                    getElementTypeOrSelf(val.getType()));
          Value transVal =
              s.t.b.create<iblock::MatrixTranspose>(s.t.loc, transTy, val);
          s.t.write(op.getMemRef(), addr, transVal, valid);
          return std::nullopt;
        } else {
          Value readVal = s.t.read(op.getMemRef(), addr, valid);
          Type destTy = s.t.shaped({s.t.rows, s.width},
                                   getElementTypeOrSelf(readVal.getType()));
          Value transVal =
              s.t.b.create<iblock::MatrixTranspose>(s.t.loc, destTy, readVal);
          return Fragment{transVal, Axis::Both};
        }
      }
    }
  }
  bool flat = false;
  Value addr = s.address(op.getMemRef(), op.getIndices(), axis, flat);
  bool allActive = s.memberPayload && s.t.exactOwners &&
                   s.active == s.t.active && !s.inside && !s.base;
  if (!flat && (condition || std::is_same_v<Op, memref::StoreOp>))
    addr = s.t.broadcast(addr, s.type(axis, s.t.b.getI64Type()), condition ? 0 : 1);
  Value valid = condition ? s.mask(axis, condition)
                          : allActive || (!isStore && s.full) ? Value()
                                                              : s.mask(axis);
  if (flat && valid)
    valid = s.t.reshapeTile(valid, {s.t.rows * s.width});
  if constexpr (isStore) {
    auto value = s.expand(s.get(op.getValue()), axis);
    if (flat)
      value = s.t.reshapeTile(value, {s.t.rows * s.width});
    s.t.write(op.getMemRef(), addr, value, valid);
    return std::nullopt;
  } else {
    Value value = s.t.read(op.getMemRef(), addr, valid);
    if (flat)
      value = s.t.reshapeTile(value, {s.t.rows, s.width});
    if (s.singleOwner && axis == Axis::Both)
      return Fragment{s.t.reshapeTile(value, {s.width}), Axis::Member};
    return Fragment{value, axis};
  }
}

template <class Op> struct MemberAccess : OpRewritePattern<Op> {
  MemberAccess(MLIRContext *ctx, StripProjection &tile)
      : OpRewritePattern<Op>(ctx), s(tile) {}
  LogicalResult matchAndRewrite(Op op, PatternRewriter &rw) const override {
    if (!s.handles(op) ||
        guardedOwnerEffect(dyn_cast<scf::IfOp>(op->getParentOp())) == op)
      return failure();
    OpBuilder::InsertionGuard guard(s.t.b);
    s.setInsertionPoint(op);
    if (auto result = projectMemberAccess(s, op, {}))
      s.replace(op, result->value, result->axis, rw);
    else
      rw.eraseOp(op);
    return success();
  }
  StripProjection &s;
};
struct MemberGuard : OpRewritePattern<scf::IfOp> {
  MemberGuard(MLIRContext *ctx, StripProjection &s)
      : OpRewritePattern(ctx, /*benefit=*/2), s(s) {}
  LogicalResult matchAndRewrite(scf::IfOp branch,
                                PatternRewriter &rw) const override {
    auto *effect = guardedOwnerEffect(branch);
    if (!effect || !s.handles(branch))
      return failure();
    OpBuilder::InsertionGuard guard(s.t.b);
    s.setInsertionPoint(branch);
    Value condition = branch.getCondition();
    if (auto load = dyn_cast<memref::LoadOp>(effect)) {
      auto result = *projectMemberAccess(s, load, condition, branch.getResult(0));
      s.replace(branch, result.value, result.axis, rw);
      return success();
    }
    if (auto store = dyn_cast<memref::StoreOp>(effect))
      (void)projectMemberAccess(s, store, condition);
    else if (auto atomic = dyn_cast<memref::AtomicRMWOp>(effect)) {
      if (failed(projectStripAtomic(s, atomic, condition)))
        return failure();
    } else {
      return failure();
    }
    rw.eraseOp(branch);
    return success();
  }
  StripProjection &s;
};
struct MemberPhilox : OpRewritePattern<iblock::PhiloxUniform> {
  MemberPhilox(MLIRContext *ctx, StripProjection &tile)
      : OpRewritePattern(ctx), s(tile) {}
  LogicalResult matchAndRewrite(iblock::PhiloxUniform op,
                                PatternRewriter &rw) const override {
    if (!s.handles(op))
      return failure();
    OpBuilder::InsertionGuard guard(s.t.b);
    s.setInsertionPoint(op);
    auto key = s.get(op.getKey());
    if (key.axis != Axis::Scalar)
      return rw.notifyMatchFailure(op, "member Philox requires a uniform key");
    auto position = s.get(op.getPosition());
    Type type = getElementTypeOrSelf(op.getValue());
    auto output = s.t.b.create<iblock::PhiloxUniform>(
        op.getLoc(), s.type(position.axis, type), key.value, position.value);
    s.replace(op, output, position.axis, rw);
    return success();
  }
  StripProjection &s;
};
struct MemberMath : RewritePattern {
  MemberMath(MLIRContext *ctx, StripProjection &tile)
      : RewritePattern(MatchTraitOpTypeTag(),
                       TypeID::get<OpTrait::Elementwise>(), 1, ctx), s(tile) {}
  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rw) const override {
    if (!s.handles(op) || op->getNumResults() != 1 || op->getNumRegions() ||
        !op->getNumOperands())
      return failure();
    OpBuilder::InsertionGuard guard(s.t.b);
    s.setInsertionPoint(op);
    SmallVector<Fragment> inputs;
    for (Value v : op->getOperands())
      inputs.push_back(s.get(v));
    Value result = op->getResult(0);
    Axis axis = s.lift(result, inputs);
    int64_t payload = s.payload(result);
    SmallVector<Value> args;
    for (auto input : inputs)
      args.push_back(s.expand(input, axis, payload));
    s.replace(op,
              buildTileElementwise(
                  s.t, *op, args,
                  s.type(axis, getElementTypeOrSelf(result), payload)),
              axis, rw);
    return success();
  }
  StripProjection &s;
};
struct MemberConstant : OpRewritePattern<arith::ConstantOp> {
  MemberConstant(MLIRContext *ctx, StripProjection &s)
      : OpRewritePattern(ctx), s(s) {}
  LogicalResult matchAndRewrite(arith::ConstantOp op,
                                PatternRewriter &rw) const override {
    int64_t extent = s.memberPayload ? indexAxisExtent(op) : 0;
    if (!s.handles(op) || (!s.destination && !op.getType().isIndex() && !extent))
      return failure();
    OpBuilder::InsertionGuard guard(s.t.b);
    s.setInsertionPoint(op);
    Value value = extent ? s.t.lanes(s.memberPayload) : s.t.constant(op);
    s.replace(op, value, Axis::Scalar, rw);
    return success();
  }
  StripProjection &s;
};
struct MemberDimension : OpRewritePattern<memref::DimOp> {
  MemberDimension(MLIRContext *ctx, StripProjection &strip)
      : OpRewritePattern(ctx), strip(strip) {}
  LogicalResult matchAndRewrite(memref::DimOp op,
                                PatternRewriter &rw) const override {
    if (!strip.handles(op))
      return failure();
    auto extent = foldDimension(op);
    if (!extent)
      return rw.notifyMatchFailure(op, "dimension is not fixed by the bound view");
    OpBuilder::InsertionGuard saved(strip.t.b);
    strip.setInsertionPoint(op);
    strip.replace(op, strip.t.integer(*extent), Axis::Scalar, rw);
    return success();
  }
  StripProjection &strip;
};
struct MemberSelect : OpRewritePattern<scf::IfOp> {
  MemberSelect(MLIRContext *ctx, StripProjection &s)
      : OpRewritePattern(ctx), s(s) {}
  LogicalResult matchAndRewrite(scf::IfOp op,
                                PatternRewriter &rw) const override {
    if (!s.handles(op) || guardedOwnerEffect(op))
      return failure();
    if (!op.getNumResults()) {
      if (!op.getElseRegion().empty() ||
          !op.thenBlock()->without_terminator().empty())
        return failure();
      rw.eraseOp(op);
      return success();
    }
    OpBuilder::InsertionGuard guard(s.t.b);
    s.setInsertionPoint(op);
    auto cond = s.get(op.getCondition());
    SmallVector<Value> values;
    auto yes = op.thenYield(), no = op.elseYield();
    SmallVector<Value> ys(yes.getOperands()), ns(no.getOperands());
    if (!s.destination) {
      rw.eraseOp(yes);
      rw.eraseOp(no);
      rw.inlineBlockBefore(op.thenBlock(), op);
      rw.inlineBlockBefore(op.elseBlock(), op);
    }
    for (auto [result, a, b] : llvm::zip_equal(op.getResults(), ys, ns)) {
      SmallVector<Fragment, 3> inputs{cond, s.get(a), s.get(b)};
      auto axis = s.lift(result, inputs);
      int64_t payload = s.payload(result);
      Value v = s.t.select(s.expand(inputs[0], axis, payload),
                           s.expand(inputs[1], axis, payload),
                           s.expand(inputs[2], axis, payload));
      Value replacement = v;
      if (s.destination)
        replacement = rw.create<UnrealizedConversionCastOp>(
                            op.getLoc(), result.getType(), v)
                          .getResult(0);
      s.placements[replacement] = {v, axis};
      values.push_back(replacement);
    }
    rw.replaceOp(op, values);
    return success();
  }
  StripProjection &s;
};

struct StripSlice : OpInterfaceRewritePattern<kir::OwnerSlice> {
  StripSlice(MLIRContext *ctx, StripProjection &s)
      : OpInterfaceRewritePattern(ctx), s(s) {}
  LogicalResult matchAndRewrite(kir::OwnerSlice op,
                                PatternRewriter &rw) const override {
    if (!s.handles(op) || op.getStoredMember())
      return failure();
    auto &t = s.t;
    OpBuilder::InsertionGuard guard(t.b);
    s.setInsertionPoint(op);
    Value view = op.getOwnerView();
    int64_t axis = op.getMemberAxis();
    int64_t extent = t.shape(view)[axis];
    SmallVector<Value> coords;
    for (Value v : op.getOwnerIndices())
      coords.push_back(t.widen(s.uniform(s.get(v)).value));
    if (t.access.panel)
      if (Value tile = t.access.panel(t, *op, coords, s.base, s.width, extent)) {
        if (s.repairMaskedNaN && !s.full) {
          Type element = t.elem(tile.getType());
          auto maskType = cast<RankedTensorType>(tile.getType()).clone(
              t.b.getI1Type());
          tile = t.select(t.broadcast(s.inside, maskType, 0), tile,
                          t.broadcast(t.castElement(t.scalar(0), element),
                                      tile.getType()));
        }
        s.replace(op, tile, Axis::Member, rw);
        return success();
      }
    for (Value &coord : coords)
      coord = t.broadcast(coord, s.type(Axis::Member, t.b.getI64Type()));
    SmallVector<int64_t> axes(coords.size(), 0);
    int64_t padded = std::max<int64_t>(1, llvm::PowerOf2Ceil(extent));
    Value lanes = t.lanes(padded);
    coords.insert(coords.begin() + axis, lanes);
    axes.insert(axes.begin() + axis, 1);
    Value valid;
    if (!s.full || padded != extent) {
      Type maskType = s.type(Axis::Member, t.b.getI1Type(), padded);
      valid = s.expand({s.inside, Axis::Member}, Axis::Member, padded);
      if (padded != extent) {
        Value within = t.b.create<arith::CmpIOp>(
            t.loc, arith::CmpIPredicate::slt, lanes,
            t.like(t.integer(extent), lanes.getType()));
        valid = t.b.create<arith::AndIOp>(
            t.loc, valid, t.broadcast(within, maskType, 1));
      }
    }
    s.replace(op, t.read(view, t.address(view, coords, axes), valid),
              Axis::Member, rw);
    return success();
  }
  StripProjection &s;
};

struct StripSplat : OpInterfaceRewritePattern<kir::OwnerLaneSplat> {
  StripSplat(MLIRContext *ctx, StripProjection &s)
      : OpInterfaceRewritePattern(ctx), s(s) {}
  LogicalResult matchAndRewrite(kir::OwnerLaneSplat op,
                                PatternRewriter &rw) const override {
    if (!s.handles(op))
      return failure();
    OpBuilder::InsertionGuard guard(s.t.b);
    s.setInsertionPoint(op);
    auto fragment = s.uniform(s.get(op.getSplatValue()));
    Value result = s.expand(fragment, Axis::Member, s.payload(op->getResult(0)));
    s.replace(op, result, Axis::Member, rw);
    return success();
  }
  StripProjection &s;
};

struct StripLaneSum : OpInterfaceRewritePattern<kir::OwnerLaneSum> {
  StripLaneSum(MLIRContext *ctx, StripProjection &s)
      : OpInterfaceRewritePattern(ctx), s(s) {}
  LogicalResult matchAndRewrite(kir::OwnerLaneSum op,
                                PatternRewriter &rw) const override {
    if (!s.handles(op) || op->hasAttr("block.pair_dot"))
      return failure();
    OpBuilder::InsertionGuard guard(s.t.b);
    s.setInsertionPoint(op);
    auto input = s.get(op.getMembers());
    s.replace(op, s.t.reduce(input.value, "sum", 1), Axis::Member, rw);
    return success();
  }
  StripProjection &s;
};
} // namespace

void populateStripProjection(RewritePatternSet &patterns, StripProjection &s) {
  populateStripAtomics(patterns, s);
  populateShiftDivision(patterns, s);
  patterns.add<MemberAccess<memref::LoadOp>, MemberAccess<memref::StoreOp>,
               MemberPhilox, MemberMath, MemberGuard, MemberSelect, MemberConstant,
               MemberDimension>(patterns.getContext(), s);
  if (s.memberPayload)
    patterns.add<StripSplat>(patterns.getContext(), s);
  if (s.destination)
    patterns.add<StripSlice, StripSplat, StripLaneSum>(patterns.getContext(), s);
}
} // namespace intentdsl::block
