#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Hoisting.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/VectorTransforms.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace intentdsl::cpu {
using namespace mlir;

namespace {
// A 1xN by one-K slice is an outer product with one live output row.
// Subviews carry all coordinates, including those introduced by loop unrolling.
void lowerOuterProduct(IRRewriter &rw, linalg::MatmulOp op, VectorType rowType,
                       Value zero) {
  rw.setInsertionPoint(op);
  Location loc = op.getLoc();
  Value first = rw.create<arith::ConstantIndexOp>(loc, 0);
  SmallVector<Value, 2> origin{first, first};
  auto read = [&](Value view) -> Value {
    return rw.create<vector::TransferReadOp>(loc, rowType, view, origin, zero,
                                             ArrayRef<bool>{true});
  };
  Value rhs = read(op.getInputs()[1]);
  Value lhs = rw.create<memref::LoadOp>(loc, op.getInputs()[0], origin);
  Value prior = read(op.getOutputs()[0]);
  Value product = rw.create<PanelScale>(loc, rowType, lhs, rhs);
  Value sum = rw.create<PanelAdd>(loc, rowType, prior, product);
  rw.create<vector::TransferWriteOp>(loc, sum, op.getOutputs()[0], origin, ArrayRef<bool>{true});
  rw.eraseOp(op);
}
// Remove a K block boundary when no operation places data or changes state
// at that boundary. Both inputs must be addressed by the single absolute K.
struct CoalesceDepth : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(scf::ForOp outer, PatternRewriter &rw) const override {
    auto body = outer.getBody()->without_terminator();
    if (!llvm::hasSingleElement(body) || outer.getNumRegionIterArgs())
      return failure();
    auto inner = dyn_cast<scf::ForOp>(*body.begin());
    if (!inner || inner.getNumRegionIterArgs() ||
        !matchPattern(inner.getLowerBound(), m_Zero()) ||
        !matchPattern(inner.getStep(), m_One()))
      return failure();
    auto lo = getConstantIntValue(outer.getLowerBound());
    auto hi = getConstantIntValue(outer.getUpperBound());
    auto width = getConstantIntValue(outer.getStep());
    if (!lo || !hi || !width || *width <= 0 || *lo < 0 || *hi < *lo ||
        (*hi - *lo) % *width || getConstantIntValue(inner.getUpperBound()) != width)
      return failure();
    Value local = inner.getInductionVar(), base = outer.getInductionVar();
    auto combined = [](Value a, Value b) {
      return llvm::all_of(a.getUsers(), [&](Operation *use) {
        auto add = dyn_cast<arith::AddIOp>(use);
        return add && (add.getLhs() == b || add.getRhs() == b);
      });
    };
    if (!combined(local, base) || !combined(base, local))
      return failure();
    for (Operation *sum : llvm::make_early_inc_range(local.getUsers()))
      rw.replaceOp(sum, local);
    rw.modifyOpInPlace(inner, [&] {
      inner.setLowerBound(outer.getLowerBound());
      inner.setUpperBound(outer.getUpperBound());
    });
    rw.moveOpBefore(inner, outer);
    rw.eraseOp(outer);
    return success();
  }
};
} // namespace

LogicalResult tileRegisterContraction(
    Block &body, Value lhs, Value rhs, int64_t depthTile,
    llvm::function_ref<void(OpBuilder &, Value, Value)> publishRow) {
  Operation *panel = body.getParentOp();
  Location loc = panel->getLoc();
  IRRewriter rw(panel->getContext());
  auto a = cast<MemRefType>(lhs.getType()), b = cast<MemRefType>(rhs.getType());
  if (!a.hasStaticShape() || !b.hasStaticShape() || depthTile < 1 ||
      a.getRank() != 2 || b.getRank() != 2 || a.getDimSize(1) != b.getDimSize(0))
    return panel->emitOpError("register contraction requires static matrix panels and positive K blocking");
  int64_t m = a.getDimSize(0), n = b.getDimSize(1);
  Type element = a.getElementType();
  rw.setInsertionPointToEnd(&body);
  Value out = rw.create<memref::AllocaOp>(loc, MemRefType::get({m, n}, element));
  auto rowType = VectorType::get({n}, element);
  Value zero = rw.create<arith::ConstantOp>(loc, rw.getZeroAttr(element));
  Value initial = rw.create<PanelSplat>(loc, rowType, zero);
  Value first = rw.create<arith::ConstantIndexOp>(loc, 0);
  SmallVector<Value> rows;
  for (int64_t i = 0; i < m; ++i) {
    Value row = rw.create<arith::ConstantIndexOp>(loc, i);
    rw.create<vector::TransferWriteOp>(loc, initial, out, ValueRange{row, first},
                                       ArrayRef<bool>{true});
    rows.push_back(row);
  }
  auto dot = rw.create<linalg::MatmulOp>(loc, ValueRange{lhs, rhs}, ValueRange{out});
  for (Value row : rows) {
    Value value = rw.create<vector::TransferReadOp>(
        loc, rowType, out, ValueRange{row, first}, zero, ArrayRef<bool>{true});
    publishRow(rw, row, value);
  }
  rw.create<BoundPanelYield>(loc, ValueRange{});

  rw.setInsertionPoint(dot);
  // The selected K block encloses the sequence of register outer products.
  // Both loops carry the very same accumulator across block boundaries.
  if (a.getDimSize(1) > depthTile) {
    scf::SCFTilingOptions blocking;
    blocking.setTileSizes(getAsIndexOpFoldResult(rw.getContext(), {0, 0, depthTile}));
    auto blocks = scf::tileUsingSCF(rw, cast<TilingInterface>(dot.getOperation()), blocking);
    if (failed(blocks))
      return dot.emitOpError("cannot partition the selected depth tile");
    rw.eraseOp(dot);
    auto outer = cast<scf::ForOp>(blocks->loops.front().getOperation());
    if (a.getDimSize(1) % depthTile) {
      scf::ForOp tail;
      if (failed(scf::peelForLoopAndSimplifyBounds(rw, outer, tail)))
        return outer.emitOpError("cannot separate the partial depth tile");
    }
  }
  SmallVector<linalg::MatmulOp> tiles;
  panel->walk([&](linalg::MatmulOp tile) { tiles.push_back(tile); });
  for (auto tile : tiles) {
    rw.setInsertionPoint(tile);
    scf::SCFTilingOptions options;
    options.setTileSizes(getAsIndexOpFoldResult(rw.getContext(), {1, 0, 1}))
        .setInterchange({2, 0, 1});
    auto tiled = scf::tileUsingSCF(rw, cast<TilingInterface>(tile.getOperation()), options);
    if (failed(tiled))
      return tile.emitOpError("cannot tile the selected register contraction");
    rw.eraseOp(tile);
    lowerOuterProduct(rw, cast<linalg::MatmulOp>(tiled->tiledOps.back()), rowType, zero);
    if (failed(loopUnrollByFactor(cast<scf::ForOp>(tiled->loops.back().getOperation()), m)))
      return panel->emitOpError("cannot unroll the selected register rows");
  }
  RewritePatternSet aliases(rw.getContext());
  memref::populateFoldMemRefAliasOpPatterns(aliases);
  memref::populateResolveRankedShapedTypeResultDimsPatterns(aliases);
  populateAffineToStdConversionPatterns(aliases);
  scf::ForOp::getCanonicalizationPatterns(aliases, rw.getContext());
  FrozenRewritePatternSet fold{std::move(aliases)};
  if (failed(applyPatternsGreedily(panel, fold)))
    return failure();
  panel->walk([&](memref::LoadOp load) {
    if (load.getMemRef() == lhs) {
      rw.setInsertionPoint(load);
      rw.replaceOpWithNewOp<PanelRead>(load, element, lhs, load.getIndices());
    }
  });
  panel->walk([&](vector::TransferReadOp read) {
    if (read.getSource() == rhs && matchPattern(read.getIndices().back(), m_Zero())) {
      rw.setInsertionPoint(read);
      rw.replaceOpWithNewOp<PanelRead>(read, rowType, rhs, read.getIndices().take_front());
    }
  });
  RewritePatternSet placement(rw.getContext());
  placement.add<CoalesceDepth>(rw.getContext());
  if (failed(applyPatternsGreedily(panel, std::move(placement))))
    return failure();
  linalg::hoistRedundantVectorTransfers(panel);
  vector::transferOpflowOpt(rw, panel);
  if (!llvm::all_of(out.getUsers(), [](Operation *user) {
        return isa<vector::TransferWriteOp>(user);
      }))
    return panel->emitOpError("incomplete promotion of the register accumulator");
  for (Operation *store : llvm::make_early_inc_range(out.getUsers()))
    rw.eraseOp(store);
  rw.eraseOp(out.getDefiningOp());
  if (failed(applyPatternsGreedily(panel, fold)))
    return failure();
  DominanceInfo dominance(panel);
  eliminateCommonSubExpressions(rw, dominance, panel);
  panel->walk([&](arith::AddIOp add) {
    rw.setInsertionPoint(add);
    rw.replaceOpWithNewOp<PanelAdd>(add, add.getType(), add.getLhs(), add.getRhs());
  });
  panel->walk([&](arith::ConstantOp op) {
    op->setAttr("cpu.register_tile", rw.getUnitAttr());
  });
  return success();
}
} // namespace intentdsl::cpu
