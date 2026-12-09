#include "intentdsl/levels/execution/cpu/ir/NativeVectors.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include <numeric>

namespace intentdsl::cpu {
using namespace mlir;

void populateNativeVectorUnroll(RewritePatternSet &patterns,
                                int64_t vectorBits) {
  vector::populateVectorUnrollPatterns(
      patterns, vector::UnrollVectorOptions().setNativeShapeFn(
                    [vectorBits](Operation *op)
                        -> std::optional<SmallVector<int64_t>> {
    VectorType type;
    if (auto transfer = dyn_cast<VectorTransferOpInterface>(op))
      type = transfer.getVectorType();
    else if (op->getNumResults() == 1)
      type = dyn_cast<VectorType>(op->getResult(0).getType());
    if (!type || type.isScalable() || type.getRank() < 2 ||
        !type.getElementType().isIntOrFloat())
      return std::nullopt;
    int64_t lanes = vectorBits / type.getElementTypeBitWidth();
    if (lanes <= 1)
      return std::nullopt;
    SmallVector<int64_t> shape(type.getRank(), 1);
    shape.back() = std::gcd(lanes, type.getShape().back());
    if (auto contract = dyn_cast<vector::ContractionOp>(op)) {
      if (op->hasAttr("ci.implementation"))
        return std::nullopt;
      // Keep the reduction intact and split only the projected output axes.
      auto iterations = contract.getShapeForUnroll();
      if (!iterations)
        return std::nullopt;
      for (auto [expr, extent] :
           llvm::zip(contract.getIndexingMapsArray().back().getResults(), shape))
        (*iterations)[cast<AffineDimExpr>(expr).getPosition()] = extent;
      return SmallVector<int64_t>(iterations->begin(), iterations->end());
    }
    return shape;
  }));
}

namespace {
struct LowerNativeVectors
    : PassWrapper<LowerNativeVectors, OperationPass<ModuleOp>> {
  explicit LowerNativeVectors(int64_t vectorBits) : vectorBits(vectorBits) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<memref::MemRefDialect, vector::VectorDialect>();
  }
  void runOnOperation() override {
    SmallVector<Operation *> panels;
    getOperation().walk([&](Operation *op) {
      if (auto transfer = dyn_cast<VectorTransferOpInterface>(op);
          transfer && transfer.getVectorType().getRank() > 1) {
        panels.push_back(op);
      } else if (op->getNumResults() == 1) {
        auto type = dyn_cast<VectorType>(op->getResult(0).getType());
        if (type && type.getRank() > 1)
          panels.push_back(op);
      }
    });
    if (panels.empty())
      return;
    RewritePatternSet patterns(&getContext());
    populateNativeVectorUnroll(patterns, vectorBits);
    vector::populateVectorTransferDropUnitDimsPatterns(patterns);
    vector::populateDropUnitDimWithShapeCastPatterns(patterns);
    vector::populateShapeCastFoldingPatterns(patterns);
    vector::populateVectorBroadcastLoweringPatterns(patterns);
    vector::populateVectorInsertExtractStridedSliceTransforms(patterns);
    GreedyRewriteConfig config;
    config.strictMode = GreedyRewriteStrictness::ExistingAndNewOps;
    if (failed(applyOpPatternsGreedily(panels, std::move(patterns), config)))
      signalPassFailure();
  }
  int64_t vectorBits;
};
} // namespace

void addNativeVectorLowering(OpPassManager &pm, int64_t vectorBits) {
  if (vectorBits > 0)
    pm.addPass(std::make_unique<LowerNativeVectors>(vectorBits));
}
} // namespace intentdsl::cpu
