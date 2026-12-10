#include "intentdsl/levels/execution/cpu/ir/NativeVectors.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/CSE.h"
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
void transposePackets(OpBuilder &b, Location loc, MutableArrayRef<Value> packets) {
  int64_t width = packets.size();
  for (int64_t bit = 1; bit < width; bit <<= 1) {
    SmallVector<int64_t> low, high;
    for (int64_t i = 0; i < width; ++i) {
      int64_t source = (i & ~bit) + ((i & bit) ? width : 0);
      low.push_back(source);
      high.push_back(source + bit);
    }
    for (int64_t i = 0; i < width; ++i) {
      if (i & bit)
        continue;
      Value a = packets[i], c = packets[i | bit];
      packets[i] = b.create<vector::ShuffleOp>(loc, a, c, low);
      packets[i | bit] = b.create<vector::ShuffleOp>(loc, a, c, high);
    }
  }
}

struct RegisterStrip : OpRewritePattern<vector::ContractionOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::ContractionOp op,
                                PatternRewriter &rw) const override {
    if (!op->hasAttr("cpu.register_strip"))
      return failure();
    auto lhs = op.getLhsType();
    auto rhs = op.getRhsType();
    auto acc = cast<VectorType>(op.getAcc().getType());
    if (!lhs.getElementType().isF32() || !rhs.getElementType().isF32())
      return failure();
    auto m = rw.getAffineDimExpr(0), n = rw.getAffineDimExpr(1);
    auto k = rw.getAffineDimExpr(2);
    auto maps = op.getIndexingMapsArray();
    auto map = [&](ArrayRef<AffineExpr> axes) {
      return AffineMap::get(3, 0, axes, rw.getContext());
    };
    bool transpose = maps[1] == map({n, k});
    if (maps[0] != map({m, k}) || maps[2] != map({m, n}) ||
        (!transpose && maps[1] != map({k, n})) ||
        op.getKind() != vector::CombiningKind::ADD ||
        (transpose && !llvm::isPowerOf2_64(rhs.getDimSize(0))))
      return failure();
    auto loc = op.getLoc();
    SmallVector<Value> right;
    for (int64_t i = 0; i < rhs.getDimSize(0); ++i)
      right.push_back(rw.create<vector::ExtractOp>(loc, op.getRhs(), i));
    if (transpose && rhs.getDimSize(1) != rhs.getDimSize(0)) {
      // A complete long reduction stays contiguous in both inputs. Keep
      // each partial in f32 until the single horizontal reduction.
      auto rowType = VectorType::get({acc.getDimSize(1)}, acc.getElementType());
      Value result = rw.create<arith::ConstantOp>(loc, acc, rw.getZeroAttr(acc));
      for (int64_t i = 0; i < acc.getDimSize(0); ++i) {
        Value left = rw.create<vector::ExtractOp>(loc, op.getLhs(), i);
        Value prior = rw.create<vector::ExtractOp>(loc, op.getAcc(), i);
        SmallVector<Value> sums;
        for (auto [j, packet] : llvm::enumerate(right)) {
          Value mul = rw.create<arith::MulFOp>(loc, left, packet);
          Value initial = rw.create<vector::ExtractOp>(loc, prior, int64_t(j));
          sums.push_back(rw.create<vector::ReductionOp>(
              loc, vector::CombiningKind::ADD, mul, initial));
        }
        Value row = rw.create<vector::FromElementsOp>(loc, rowType, sums);
        result = rw.create<vector::InsertOp>(loc, row, result, i);
      }
      rw.replaceOp(op, result);
      return success();
    }
    if (transpose)
      transposePackets(rw, loc, right);
    auto rowType = VectorType::get({acc.getDimSize(1)}, acc.getElementType());
    const auto flags = op->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
    bool contract = flags && arith::bitEnumContainsAll(
                                flags.getValue(), arith::FastMathFlags::contract);
    Value result = rw.create<arith::ConstantOp>(loc, acc, rw.getZeroAttr(acc));
    for (int64_t i = 0; i < acc.getDimSize(0); ++i) {
      Value left = rw.create<vector::ExtractOp>(loc, op.getLhs(), i);
      Value row = rw.create<vector::ExtractOp>(loc, op.getAcc(), i);
      for (auto [j, packet] : llvm::enumerate(right)) {
        Value scalar = rw.create<vector::ExtractOp>(loc, left, int64_t(j));
        Value broadcast = rw.create<vector::BroadcastOp>(loc, rowType, scalar);
        if (contract)
          row = rw.create<vector::FMAOp>(loc, broadcast, packet, row);
        else {
          Value product = rw.create<arith::MulFOp>(loc, broadcast, packet);
          row = rw.create<arith::AddFOp>(loc, row, product);
        }
      }
      result = rw.create<vector::InsertOp>(loc, row, result, i);
    }
    rw.replaceOp(op, result);
    return success();
  }
};

struct SplitRegisterTranspose : OpRewritePattern<vector::TransposeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::TransposeOp op,
                                PatternRewriter &rw) const override {
    if (!op->hasAttr("cpu.register_transpose") || !op.getVector().hasOneUse() ||
        !op->hasOneUse())
      return failure();
    auto read = op.getVector().getDefiningOp<vector::TransferReadOp>();
    auto write = dyn_cast<vector::TransferWriteOp>(*op->getUsers().begin());
    auto shape = op.getType().getShape();
    if (!read || !write || read.getMask() || write.getMask() ||
        shape.size() != 2 || shape[0] != shape[1] ||
        !llvm::isPowerOf2_64(shape[0]) ||
        op.getPermutation() != ArrayRef<int64_t>{1, 0})
      return failure();
    int64_t width = shape.front();
    auto type = VectorType::get({width}, op.getType().getElementType());
    auto map = AffineMap::get(2, 0, rw.getAffineDimExpr(1));
    auto inBounds = rw.getBoolArrayAttr({true});
    Location loc = op.getLoc();
    auto row = [&](Value base, int64_t i) -> Value {
      Value offset = rw.create<arith::ConstantIndexOp>(loc, i);
      return rw.createOrFold<arith::AddIOp>(loc, base, offset);
    };
    rw.setInsertionPoint(read);
    SmallVector<Value> packets;
    for (int64_t i = 0; i < width; ++i)
      packets.push_back(rw.create<vector::TransferReadOp>(
          loc, type, read.getSource(),
          ValueRange{row(read.getIndices()[0], i), read.getIndices()[1]}, map,
          read.getPadding(), Value(), inBounds));
    rw.setInsertionPoint(op);
    transposePackets(rw, loc, packets);
    rw.setInsertionPoint(write);
    for (auto [i, packet] : llvm::enumerate(packets))
      rw.create<vector::TransferWriteOp>(
          loc, Type{}, packet, write.getSource(),
          ValueRange{row(write.getIndices()[0], i), write.getIndices()[1]},
          map, Value(), inBounds);
    rw.eraseOp(write);
    rw.eraseOp(op);
    rw.eraseOp(read);
    return success();
  }
};

struct LowerNativeVectors
    : PassWrapper<LowerNativeVectors, OperationPass<ModuleOp>> {
  LowerNativeVectors(int64_t vectorBits, bool lowerRegisterStrips)
      : vectorBits(vectorBits), lowerRegisterStrips(lowerRegisterStrips) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<memref::MemRefDialect, vector::VectorDialect>();
  }
  void runOnOperation() override {
    getOperation().walk([&](Operation *op) {
      if (!op->removeAttr("cpu.reuse_row_packet"))
        return;
      IRRewriter rw(&getContext());
      for (auto loop : llvm::make_early_inc_range(
               op->getRegion(0).front().getOps<scf::ForOp>()))
        (void)loop.promoteIfSingleIteration(rw);
      DominanceInfo dominance(op);
      eliminateCommonSubExpressions(rw, dominance, op);
    });
    SmallVector<Operation *> registerTransposes;
    getOperation().walk([&](vector::TransposeOp op) {
      if (op->hasAttr("cpu.register_transpose"))
        registerTransposes.push_back(op);
    });
    if (!registerTransposes.empty()) {
      RewritePatternSet patterns(&getContext());
      patterns.add<SplitRegisterTranspose>(&getContext());
      if (failed(applyOpPatternsGreedily(registerTransposes, std::move(patterns))))
        return signalPassFailure();
    }
    SmallVector<Operation *> panels;
    SmallVector<Operation *> registerStrips;
    getOperation().walk([&](Operation *op) {
      if (lowerRegisterStrips && op->hasAttr("cpu.register_strip_group")) {
        registerStrips.push_back(op);
        return;
      }
      for (auto *parent = op->getParentOp(); parent; parent = parent->getParentOp())
        if (parent->hasAttr("cpu.explicit_owner_group") ||
            parent->hasAttr("cpu.group_once"))
          return;
      if (auto transfer = dyn_cast<VectorTransferOpInterface>(op);
          transfer && transfer.getVectorType().getRank() > 1) {
        panels.push_back(op);
      } else if (op->getNumResults() == 1) {
        auto type = dyn_cast<VectorType>(op->getResult(0).getType());
        if (type && type.getRank() > 1)
          panels.push_back(op);
      }
    });
    if (!registerStrips.empty()) {
      RewritePatternSet patterns(&getContext());
      patterns.add<RegisterStrip>(&getContext());
      vector::populateVectorInsertExtractStridedSliceTransforms(patterns);
      vector::populateVectorInsertExtractStridedSliceDecompositionPatterns(patterns);
      SmallVector<Operation *> ops;
      for (Operation *strip : registerStrips)
        strip->walk([&](Operation *op) {
          if (op->getName().getDialectNamespace() == "vector")
            ops.push_back(op);
        });
      GreedyRewriteConfig config;
      config.strictMode = GreedyRewriteStrictness::ExistingAndNewOps;
      if (failed(applyOpPatternsGreedily(ops, std::move(patterns), config)))
        return signalPassFailure();
    }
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
  bool lowerRegisterStrips;
};
} // namespace

void addNativeVectorLowering(OpPassManager &pm, int64_t vectorBits,
                             bool lowerRegisterStrips) {
  if (vectorBits > 0)
    pm.addPass(std::make_unique<LowerNativeVectors>(vectorBits, lowerRegisterStrips));
}
} // namespace intentdsl::cpu
