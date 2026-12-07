#include "llvm/Support/SaveAndRestore.h"
#include "OwnerTiles.h"
#include "mlir/Rewrite/PatternApplicator.h"

namespace intentdsl::block {
namespace {
// A source-typed bridge preserves the logical member extent of a loop result
// until all users in the owner region have been converted. The tile program
// uses only the physical SSA value.
struct LoopProjection {
  OwnerTiles &tiles;
  OwnerTiles::Values &env;
  Value mask;
  Block::iterator &resume;
  SmallVector<Value> results;
  void publish(scf::ForOp loop, ValueRange values, PatternRewriter &rw) {
    rw.setInsertionPoint(loop);
    SmallVector<Value> bridges;
    for (auto [seed, v] : llvm::zip_equal(loop.getInitArgs(), values)) {
      auto bridge = rw.create<UnrealizedConversionCastOp>(
          loop.getLoc(), seed.getType(), ValueRange{seed, v});
      env[bridge.getResult(0)] = v;
      bridges.push_back(bridge.getResult(0));
    }
    for (auto &[view, row] : tiles.rowValues)
      if (row.producer == loop) {
        row.producer = rw.create<UnrealizedConversionCastOp>(
            loop.getLoc(), TypeRange{}, ValueRange{});
      }
    results.assign(values.begin(), values.end());
    rw.replaceOp(loop, bridges);
  }
};
struct OnlinePair : OpRewritePattern<scf::ForOp> {
  OnlinePair(MLIRContext *ctx, LoopProjection &p)
      : OpRewritePattern(ctx, 3), p(p) {}
  LogicalResult matchAndRewrite(scf::ForOp peak,
                                PatternRewriter &rw) const override {
    if (!peak->hasAttr("block.online_normalization"))
      return failure();
    auto sum = dyn_cast_or_null<scf::ForOp>(peak->getNextNode());
    if (!sum)
      return failure();
    auto proof = proveRescaling(peak, sum);
    if (!proof)
      return rw.notifyMatchFailure(
          peak, "no replayable peak and dependent exponential sum with "
                "reassociation permission");
    auto fused = p.tiles.tileContribution(sum, p.env, p.mask, &*proof);
    p.resume = std::next(sum->getIterator());
    p.publish(sum, ValueRange(fused).drop_front(), rw);
    p.publish(peak, ValueRange(fused).take_front(), rw);
    return success();
  }
  LoopProjection &p;
};
struct PanelStrip : OpRewritePattern<scf::ForOp> {
  PanelStrip(MLIRContext *ctx, LoopProjection &p)
      : OpRewritePattern(ctx, 2), p(p) {}
  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    if (!loop->hasAttr("block.contribution_width"))
      return failure();
    p.publish(loop, p.tiles.tileContribution(loop, p.env, p.mask), rw);
    return success();
  }
  LoopProjection &p;
};
struct MemberStripPattern : OpRewritePattern<scf::ForOp> {
  MemberStripPattern(MLIRContext *ctx, LoopProjection &p)
      : OpRewritePattern(ctx), p(p) {}
  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    auto width = loop->getAttrOfType<IntegerAttr>("block.member_strip");
    if (!width)
      return failure();
    SmallVector<Value> values;
    if (loop.getNumResults() ||
        !p.tiles.uniformRowPublication(loop, p.env, p.mask))
      values = p.tiles.tileMembers(
          loop, p.env, p.mask,
          {width.getInt(), loop.getNumResults() != 0, stableExtreme(loop)});
    p.publish(loop, values, rw);
    return success();
  }
  LoopProjection &p;
};
} // namespace

LogicalResult OwnerTiles::rewriteOwnerStrip(scf::ForOp source, Values &env,
                                            Value mask,
                                            Block::iterator &resume) {
  if (!source->hasAttr("block.member_strip") &&
      !source->hasAttr("block.contribution_width"))
    return failure();
  llvm::SaveAndRestore<bool> fragments(blockFragments, true);
  PatternRewriter rw(fn.getContext());
  rw.setInsertionPoint(source);
  bool replay = source->getParentOp() != &space;
  auto root = replay ? cast<scf::ForOp>(rw.clone(*source)) : source;
  LoopProjection projection{*this, env, mask, resume, {}};
  RewritePatternSet rules(fn.getContext());
  rules.add<OnlinePair, PanelStrip, MemberStripPattern>(fn.getContext(),
                                                        projection);
  FrozenRewritePatternSet frozen(std::move(rules));
  PatternApplicator apply(frozen);
  apply.applyDefaultCostModel();
  if (failed(apply.matchAndRewrite(root, rw))) {
    if (replay)
      rw.eraseOp(root);
    return failure();
  }
  if (replay)
    for (auto [logical, physical] :
         llvm::zip_equal(source.getResults(), projection.results))
      env[logical] = physical;
  return success();
}
} // namespace intentdsl::block
