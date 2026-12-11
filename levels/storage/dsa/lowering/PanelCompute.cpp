#include "PanelTiling.h"
#include "mlir/Transforms/RegionUtils.h"

namespace intentdsl::dsa::panel {
Strip *PanelTiling::stripFor(Operation *site) {
  for (auto *p = site; p; p = p->getParentOp())
    if (auto it = strips.find(p); it != strips.end())
      return &it->second;
  return nullptr;
}
std::optional<Tile> PanelTiling::tile(Value v) {
  if (auto it = buffers.find(v); it != buffers.end())
    return it->second;
  return {};
}
Value PanelTiling::at(Value v, Strip *s, Value r, Value j, Value f) {
  if (v == rowArg)
    return toIdx(add(rowBase, r));
  if (auto coord = coordinates.lookup(v))
    return coord;
  if (s && v == s->points.getInductionVar())
    return toIdx(add(s->start, j));
  if (auto t = tile(v)) {
    Value idx = cI64(0);
    if (t->owner)
      idx = r;
    if (t->token)
      idx = t->owner ? add(mul(idx, cI64(S)), j) : j;
    if (t->members)
      idx = add(mul(idx, cI64(t->pitch)), f);
    Value scalar = loadAt(t->buffer, idx);
    return v.getType().isIndex() ? toIdx(scalar) : scalar;
  }
  auto *def = v.getDefiningOp();
  if (!def || !space.isProperAncestor(def) || isa<arith::ConstantOp>(def))
    return v;
  if (auto binding = dyn_cast<UnrealizedConversionCastOp>(def))
    if (binding.getInputs().size() == 1 &&
        binding.getInputs()[0].getType() == v.getType())
      return at(binding.getInputs()[0], s, r, j, f);
  if (auto dim = dyn_cast<memref::DimOp>(def))
    return toIdx(
        cI64(dimAttr(dim.getSource(), "block.shape", *dim.getConstantIndex())));
  if (!isa<ShapedType>(v.getType()) && !varies(v, s, true) &&
      !varies(v, s, false))
    return v;
  return expression(def, s, r, j, f);
}
bool PanelTiling::varies(Value v, Strip *s, bool row) {
  if (v == rowArg)
    return row;
  if (s && v == s->points.getInductionVar())
    return !row;
  if (auto t = tile(v))
    return row ? t->owner : t->token;
  auto *def = v.getDefiningOp();
  if (!def || !space.isProperAncestor(def) || def->hasAttr("dsa.owner_uniform"))
    return false;
  SetVector<Value> uses(def->operand_begin(), def->operand_end());
  getUsedValuesDefinedAbove(def->getRegions(), uses);
  return llvm::any_of(uses, [&](Value u) { return varies(u, s, row); });
}

// Preserve this relation when a coordinate expression is placed in NRAM
// and its original producer is replaced by a local view.
bool PanelTiling::isRowTranslation(Value v, Strip *s) {
  if (v == rowArg || translatedRows.contains(v))
    return true;
  if (auto add = v.getDefiningOp<arith::AddIOp>())
    return (!varies(add.getRhs(), s, true) && isRowTranslation(add.getLhs(), s)) ||
           (!varies(add.getLhs(), s, true) && isRowTranslation(add.getRhs(), s));
  if (auto sub = v.getDefiningOp<arith::SubIOp>())
    return !varies(sub.getRhs(), s, true) && isRowTranslation(sub.getLhs(), s);
  return false;
}
Value PanelTiling::expression(Operation *op, Strip *s, Value r, Value j,
                              Value f) {
  if (auto splat = dyn_cast<OrderedLaneSplat>(op))
    return at(splat->getOperand(0), s, r, j, f);
  if (auto ld = dyn_cast<memref::LoadOp>(op)) {
    SmallVector<Value> coords, strides;
    for (auto [axis, i] : llvm::enumerate(ld.getIndices())) {
      coords.push_back(toI64(at(i, s, r, j, f)));
      strides.push_back(cI64(dimAttr(ld.getMemref(), "block.strides", axis)));
    }
    return loadAt(makeAddr(ld.getMemref(), coords, strides), cI64(0));
  }
  IRMapping map;
  SetVector<Value> captures(op->operand_begin(), op->operand_end());
  getUsedValuesDefinedAbove(op->getRegions(), captures);
  for (Value in : captures)
    map.map(in, at(in, s, r, j, f));
  auto *scalar = b.clone(*op, map);
  if (isa<ShapedType>(scalar->getResult(0).getType()))
    scalar->getResult(0).setType(getElementTypeOrSelf(scalar->getResult(0)));
  return scalar->getResult(0);
}

Tile PanelTiling::destination(Operation *op, Strip *s) {
  Value v = op->getResult(0);
  auto local = panelPlacement(v);
  Type et = local ? local.getElementType() : getElementTypeOrSelf(v);
  if (et.isIndex())
    et = b.getI64Type();
  bool member = isa<RankedTensorType>(v.getType());
  int64_t columns = member && local ? local.getShape().back() : 0;
  auto pitch = columns && local.getRank() >= 2
                   ? local.getStridesAndOffset().first[local.getRank() - 2]
                   : columns;
  return {slot(op, 0, et), {}, true, s != nullptr && !member, columns, pitch};
}
void PanelTiling::publish(Operation *op, Tile t, PatternRewriter &rw) {
  auto value = b.create<UnrealizedConversionCastOp>(
      op->getLoc(), op->getResultTypes(), t.buffer);
  buffers[value.getResult(0)] = t;
  if (t.owner && !t.token && op->getResult(0).getType().isIndex() &&
      isRowTranslation(op->getResult(0), stripFor(op)))
    translatedRows.insert(value.getResult(0));
  rw.replaceOp(op, value.getResults());
}

namespace {
struct ReduceMembers : OpRewritePattern<OrderedLaneSum> {
  ReduceMembers(MLIRContext *ctx, PanelTiling &tiling)
      : OpRewritePattern(ctx, 2), t(tiling) {}
  LogicalResult matchAndRewrite(OrderedLaneSum sum,
                                PatternRewriter &rw) const override {
    Operation *op = sum;
    if (!op->hasAttr("dsa.member_offsets"))
      return failure();
    auto *s = t.stripFor(op);
    if (op->getBlock() != &t.space.getRegion(0).front() &&
        (!s || op->getBlock() != s->points.getBody()))
      return failure();
    OpBuilder::InsertionGuard guard(t.b);
    t.b.setInsertionPoint(op);
    auto dst = t.destination(op, s);
    Value term = sum->getOperand(0);
    auto prod = term.getDefiningOp<arith::MulFOp>();
    if (s && prod) {
      auto lhs = t.tile(panelSource(prod.getLhs())),
           rhs = t.tile(panelSource(prod.getRhs()));
      if (lhs && rhs && lhs->token)
        std::swap(lhs, rhs);
      if (lhs && rhs && !lhs->token && rhs->token && lhs->pitch == rhs->pitch &&
          cast<MemRefType>(lhs->buffer.getType()).getElementType() ==
              t.halfTy &&
          cast<MemRefType>(rhs->buffer.getType()).getElementType() ==
              t.halfTy) {
        t.product(prod, dst.buffer, lhs->buffer, rhs->buffer, lhs->pitch, t.S,
                  false);
        t.publish(op, dst, rw);
        return success();
      }
    }
    // Keep the author's member expression as the scalar region of a fold.
    auto width = intentdsl::kir::memberExtent(t.fn, term, "block.shape");
    if (width <= 0)
      return op->emitOpError("missing member extent");
    Value columns = t.cI64(s ? t.S : 1);
    emitPanelMemberFold(t.b, op->getLoc(), dst.buffer, t.cI64(t.M), columns,
                        columns, t.cI64(width), false,
                        [&](Value r, Value col, Value f, Value acc) {
                          return t.b
                              .create<arith::AddFOp>(op->getLoc(), acc,
                                                     t.at(term, s, r, col, f))
                              .getResult();
                        });

    t.fence(FenceScope::All);
    t.publish(op, dst, rw);
    return success();
  }
  PanelTiling &t;
};
struct ComputeTile : RewritePattern {
  ComputeTile(MLIRContext *ctx, PanelTiling &tiling)
      : RewritePattern(MatchAnyOpTypeTag(), 1, ctx), t(tiling) {}
  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rw) const override {
    if (op->getNumResults() != 1 || !op->hasAttr("dsa.member_offsets") ||
        isa<scf::ForOp, OrderedSliceRead, OrderedLaneSum>(op))
      return failure();
    if (!isa<memref::LoadOp, scf::IfOp>(op) &&
        (op->getNumRegions() || !isMemoryEffectFree(op)))
      return failure();
    auto *s = t.stripFor(op);
    if (op->getBlock() != &t.space.getRegion(0).front() &&
        (!s || op->getBlock() != s->points.getBody()))
      return failure();
    OpBuilder::InsertionGuard guard(t.b);
    t.b.setInsertionPoint(op);
    auto dst = t.destination(op, s);
    int64_t width = dst.members ? dst.pitch : (dst.token ? t.S : 1);
    SmallVector<Value> inputs;
    SmallVector<int64_t> divisors;
    bool direct = op->getNumRegions() == 0 && isMemoryEffectFree(op);
    for (Value in : op->getOperands()) {
      if (auto splat = in.getDefiningOp<OrderedLaneSplat>())
        in = splat->getOperand(0);
      if (auto a = t.tile(in)) {
        if ((a->members != dst.members &&
             (a->members || !a->owner || a->token)) ||
            (!a->owner && !a->members) ||
            cast<MemRefType>(a->buffer.getType()).getElementType() !=
                getElementTypeOrSelf(in))
          direct = false;
        inputs.push_back(a->buffer);
        divisors.push_back(a->owner && !a->token && !a->members ? width : 1);
      } else if (!isa<ShapedType>(in.getType()) && !t.varies(in, s, true) &&
                 !t.varies(in, s, false)) {
        inputs.push_back(in);
        divisors.push_back(1);
      } else
        direct = false;
    }
    if (direct) {
      bool grouped = llvm::any_of(divisors, [](int64_t d) { return d != 1; });
      Value scratch;
      if (isa<math::ExpOp, math::Exp2Op>(op))
        scratch = t.panelWork;
      if (isa<arith::TruncFOp, arith::ExtFOp>(op))
        scratch = t.magScratch;
      if (auto group = op->getAttrOfType<IntegerAttr>("dsa.division_rows")) {
        scratch = t.slot(op, 1, t.b.getF32Type());
        auto n = group.getInt();
        t.forLoop(t.cI64(0), t.cI64(t.M), t.cI64(n), [&](Value row) {
          auto off = t.mul(row, t.cI64(width));
          auto rhs =
              n == 1 ? t.loadAt(inputs[1], row) : t.offset(inputs[1], row);
          emitLocalMap(t.b, *op, t.offset(dst.buffer, off), t.cI64(n * width),
                         true, {t.offset(inputs[0], off), rhs}, {}, scratch, {},
                         n == 1 ? ArrayRef<int64_t>{}
                                : ArrayRef<int64_t>(divisors));
          t.fence(FenceScope::Compute);
        });
      } else if (grouped) {
        t.forLoop(t.cI64(0), t.cI64(t.M), t.cI64(1), [&](Value r) {
          SmallVector<Value> operands;
          Value off = t.mul(r, t.cI64(width));
          for (auto [v, d] : llvm::zip(inputs, divisors))
            operands.push_back(!isa<MemRefType>(v.getType()) ? v
                               : d == width ? t.loadAt(v, r)
                                            : t.offset(v, off));
          emitLocalMap(t.b, *op, t.offset(dst.buffer, off), t.cI64(width),
                         true, operands, {}, scratch);
        });
      } else if (s && s->boundedValues && isa<math::Exp2Op, math::ExpOp>(op) &&
                 kir::hasFastMath(op, arith::FastMathFlags::afn)) {
        auto emit = [&](Operation &exp) {
          emitLocalMap(t.b, exp, dst.buffer, t.cI64(t.M * width), true, inputs,
                       {}, scratch);
        };
        t.ifThenElse(
            s->boundedValues, {}, [&] { emit(*op); },
            [&] {
              // Avoid the exphp approximation before a narrowing whose zero
              // is observable by multiplication with an infinite value.
              auto *exact = t.b.clone(*op);
              kir::setFastMathFlags(exact, arith::FastMathFlags::none);
              exact->setAttr("denormal-fp-math", t.b.getStringAttr("ieee"));
              emit(*exact);
              t.b.eraseOp(exact);
            });
      } else
        emitLocalMap(t.b, *op, dst.buffer, t.cI64(t.M * width), true, inputs,
                       {}, scratch);
    } else {
      t.forLoop(t.cI64(0), t.cI64(t.M), t.cI64(1), [&](Value r) {
        auto row = t.offset(dst.buffer, t.mul(r, t.cI64(width)));
        bool broadcast =
            s && !dst.members && !t.varies(op->getResult(0), s, false);
        if (broadcast) {
          t.fillVec(row, t.cI64(width),
                    t.expression(op, s, r, t.cI64(0), t.cI64(0)));
          return;
        }
        auto emit = [&](Value j) {
          Value value = t.expression(op, s, r, dst.token ? j : t.cI64(0),
                                     dst.members ? j : t.cI64(0));
          t.storeAt(row, j, value.getType().isIndex() ? t.toI64(value) : value);
        };
        if (width == 1)
          emit(t.cI64(0));
        else
          t.forLoop(t.cI64(0), t.cI64(width), t.cI64(1), emit);
      });
    }
    t.fence(FenceScope::All);
    t.publish(op, dst, rw);
    return success();
  }
  PanelTiling &t;
};
} // namespace

void populateComputePatterns(RewritePatternSet &patterns, PanelTiling &tiling) {
  patterns.add<ComputeTile, ReduceMembers>(patterns.getContext(), tiling);
}

} // namespace intentdsl::dsa::panel
