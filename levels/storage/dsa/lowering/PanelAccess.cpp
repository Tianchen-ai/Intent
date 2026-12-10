#include "PanelTiling.h"

namespace intentdsl::dsa::panel {
namespace {
struct UsePromotedSlice : OpRewritePattern<OrderedSliceRead> {
  UsePromotedSlice(MLIRContext *ctx, PanelTiling &t)
      : OpRewritePattern(ctx), t(t) {}
  LogicalResult matchAndRewrite(OrderedSliceRead op,
                                PatternRewriter &rw) const override {
    if (!op->hasAttr("dsa.member_offsets"))
      return failure();
    auto *s = t.stripFor(op);
    OpBuilder::InsertionGuard g(t.b);
    t.b.setInsertionPoint(op);
    auto result = t.destination(op, s);
    result.owner = !s;
    result.token = bool(s);
    if (auto view = op.getView().getDefiningOp<memref::ReinterpretCastOp>()) {
      auto stage = view.getSource().getDefiningOp<scf::ExecuteRegionOp>();
      if (!stage)
        return failure();
      result.buffer = stage.getResult(0);
      if (stage.getNumResults() > 1)
        result.transpose = stage.getResult(1);
    } else if (auto page = op->getAttrOfType<IntegerAttr>("dsa.panel_paged");
               page && s) {
      auto type = cast<MemRefType>(op.getView().getType());
      auto coords = op.getIndices();
      auto strides = t.fn.getArgAttrOfType<DenseI64ArrayAttr>(
          cast<BlockArgument>(op.getView()).getArgNumber(), "block.strides");
      auto pad = [&] {
        t.fillVec(result.buffer, t.cI64(t.S * result.pitch),
                  t.b.create<arith::ConstantOp>(
                      op.getLoc(), t.b.getZeroAttr(type.getElementType())));
        t.fence(FenceScope::Compute);
      };
      auto zero = t.cI64(0);
      if (result.pitch != result.members)
        pad();
      else
        t.ifThen(t.lt(s->count, t.cI64(t.S)), pad);

      Value first = t.toI64(t.at(coords[1], s, zero, zero, zero));
      Value pageSize = t.cI64(page.getInt());
      // One DMA per live page segment, including a split starting mid-page.
      t.forLoop(zero, t.add(s->count, first), pageSize, [&](Value boundary) {
        Value j = t.max(zero, t.sub(boundary, first));
        SmallVector<Value> cs, st;
        for (auto [i, v] : llvm::enumerate(coords)) {
          cs.push_back(t.toI64(t.at(v, s, zero, j, zero)));
          st.push_back(t.cI64(strides[i]));
        }
        Value count = t.min(t.sub(pageSize, cs[1]), t.sub(s->count, j));
        copyPanel(t.b, op.getLoc(),
                  t.offset(result.buffer, t.mul(j, t.cI64(result.pitch))),
                  t.makeAddr(op.getView(), cs, st), count, result.members,
                  result.pitch, strides[1]);
      });
      t.fence(FenceScope::Transfer);
      if (op->getAttrOfType<DenseI64ArrayAttr>("dsa.member_offsets").size() >
          1) {
        result.transpose = t.slot(op, 1, type.getElementType());
        transposePanel(t.b, op.getLoc(), result.transpose, result.buffer, t.S,
                       result.pitch);
        t.fence(FenceScope::Compute);
      }
    } else
      return failure();
    t.publish(op, result, rw);
    return success();
  }
  PanelTiling &t;
};
struct UsePromotedScalar : OpRewritePattern<memref::LoadOp> {
  UsePromotedScalar(MLIRContext *ctx, PanelTiling &t)
      : OpRewritePattern(ctx, 2), t(t) {}
  LogicalResult matchAndRewrite(memref::LoadOp op,
                                PatternRewriter &rw) const override {
    auto stage = op.getMemref().getDefiningOp<scf::ExecuteRegionOp>();
    if (!stage || !t.stripFor(op))
      return failure();
    OpBuilder::InsertionGuard g(t.b);
    t.b.setInsertionPoint(op);
    t.publish(op, {stage.getResult(0), {}, true, true, 0, 0}, rw);
    return success();
  }
  PanelTiling &t;
};
} // namespace

void populateAccessPatterns(RewritePatternSet &patterns, PanelTiling &tiling) {
  patterns.add<UsePromotedSlice, UsePromotedScalar>(patterns.getContext(),
                                                    tiling);
}

} // namespace intentdsl::dsa::panel
