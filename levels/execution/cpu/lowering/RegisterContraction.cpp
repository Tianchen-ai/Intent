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
  Value broadcast = rw.create<vector::BroadcastOp>(loc, rowType, lhs);
  Value product = rw.create<arith::MulFOp>(loc, broadcast, rhs);
  Value sum = rw.create<arith::AddFOp>(loc, prior, product);
  rw.create<vector::TransferWriteOp>(loc, sum, op.getOutputs()[0], origin, ArrayRef<bool>{true});
  rw.eraseOp(op);
}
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
  Value initial = rw.create<vector::BroadcastOp>(loc, rowType, zero);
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
  // No data is placed between complete K blocks. Tile their joint interval
  // and the single partial block directly through the matmul interface.
  int64_t depth = a.getDimSize(1);
  if (depth > depthTile && depth % depthTile) {
    auto tiling = cast<TilingInterface>(dot.getOperation());
    scf::SCFTilingOptions blocking;
    blocking.setTileSizes(getAsIndexOpFoldResult(rw.getContext(), {0, 0, depthTile}));
    auto blocks = scf::tileUsingSCF(rw, tiling, blocking);
    if (failed(blocks))
      return dot.emitOpError("cannot partition its reduction interval");
    auto complete = cast<scf::ForOp>(blocks->loops.front().getOperation());
    scf::ForOp tail;
    if (failed(scf::peelForLoopAndSimplifyBounds(rw, complete, tail)))
      return dot.emitOpError("cannot peel its partial depth block");
    rw.setInsertionPoint(complete);
    auto offsets = getAsIndexOpFoldResult(rw.getContext(), {0, 0, 0});
    auto sizes = getAsIndexOpFoldResult(rw.getContext(), {m, n, depth - depth % depthTile});
    if (failed(tiling.getTiledImplementation(rw, offsets, sizes)))
      return dot.emitOpError("cannot tile its complete reduction interval");
    rw.eraseOp(complete);
    rw.eraseOp(dot);
  }
  SmallVector<linalg::MatmulOp> tiles;
  panel->walk([&](linalg::MatmulOp op) { tiles.push_back(op); });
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
  return success();
}
} // namespace intentdsl::cpu
