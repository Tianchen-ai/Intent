#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
using namespace intentdsl::rowmojo;
namespace {
Value stackPointer(Value view, int64_t elements, Type type) {
  auto bridge = view.getDefiningOp<UnrealizedConversionCastOp>();
  if (!bridge || bridge.getInputs().size() != 1)
    return {};
  auto alloc = bridge.getInputs().front().getDefiningOp<MojoStackAlloc>();
  if (!alloc || alloc.getCount() < elements || alloc.getDtype() != type)
    return {};
  return alloc.getBuffer();
}

struct StackTransferWrite : OpRewritePattern<vector::TransferWriteOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::TransferWriteOp op,
                                PatternRewriter &rw) const override {
    auto type = op.getVectorType();
    if (type.getRank() != 1 || type.isScalable() || op.getMask() ||
        !op.getPermutationMap().isMinorIdentity() || !op.isDimInBounds(0) ||
        op.getIndices().size() != 1)
      return failure();
    Value pointer = stackPointer(op.getSource(), type.getNumElements(), type.getElementType());
    if (!pointer)
      return failure();
    rw.replaceOpWithNewOp<MojoStoreSlice>(op, pointer, op.getIndices().front(),
                                        op.getVector(), IntegerAttr());
    return success();
  }
};

DenseI64ArrayAttr contiguousRows(vector::TransferReadOp read, int64_t width) {
  if (!read || !read.getPermutationMap().isMinorIdentity() ||
      !read.isDimInBounds(0) || !read.isDimInBounds(1))
    return {};
  auto arg = dyn_cast<BlockArgument>(read.getSource());
  auto fn = read->getParentOfType<func::FuncOp>();
  if (!arg || !fn || !isa<MojoOwnerFn>(arg.getOwner()->getParentOp()) ||
      arg.getArgNumber() >= fn.getNumArguments())
    return {};
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "cpu.strides");
  if (!strides || strides.size() != read.getIndices().size() || strides.size() < 2 ||
      strides[strides.size() - 2] != width || strides.asArrayRef().back() != 1)
    return {};
  return strides;
}

struct BrgemmScorePanel : OpRewritePattern<vector::ContractionOp> {
  BrgemmScorePanel(MLIRContext *ctx, const TargetProfile &profile)
      : OpRewritePattern(ctx), profile(profile) {}

  LogicalResult matchAndRewrite(vector::ContractionOp op,
                                PatternRewriter &rw) const override {
    if (!op->hasAttr("cpu.score_panel"))
      return failure();
    auto engine = op->getAttrOfType<StringAttr>("ci.implementation");
    if (!engine)
      return rw.notifyMatchFailure(op, "score matrix engine is unavailable");
    if (auto error = profile.checkImplementation(engine.getValue()))
      return rw.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto worker = op->getParentOfType<MojoOwnerFn>();
    if (!worker || !worker->hasAttr("brgemm") ||
        !matchPattern(op.getAcc(), m_PosZeroFloat()) || !op->hasOneUse())
      return failure();
    auto lhs = dyn_cast<VectorType>(op.getLhs().getType());
    auto rhs = dyn_cast<VectorType>(op.getRhs().getType());
    if (!lhs || !rhs || lhs.getRank() != 2 || rhs.getRank() != 2 ||
        lhs.isScalable() || rhs.isScalable() ||
        lhs.getElementType() != rhs.getElementType() ||
        lhs.getDimSize(1) != rhs.getDimSize(1))
      return failure();
    auto element = lhs.getElementType();
    bool packed = element.isBF16();
    StringRef expected = packed ? "exits/mojo::onednn-brgemm-bf16"
                       : element.isF16() ? "exits/mojo::onednn-brgemm-f16"
                                         : "exits/mojo::onednn-brgemm-f32";
    if ((!packed && !element.isF16() && !element.isF32()) ||
        engine.getValue() != expected ||
        (packed && !intentdsl::kir::permitsBf16Dot(op)))
      return failure();
    auto m = rw.getAffineDimExpr(0), n = rw.getAffineDimExpr(1), d = rw.getAffineDimExpr(2);
    auto map = [&](ArrayRef<AffineExpr> axes) {
      return AffineMap::get(3, 0, axes, getContext());
    };
    if (!llvm::equal(op.getIndexingMapsArray(),
                     ArrayRef<AffineMap>{map({m, d}), map({n, d}), map({m, n})}) ||
        op.getIteratorTypesArray() !=
            SmallVector<vector::IteratorType>{vector::IteratorType::parallel,
                vector::IteratorType::parallel, vector::IteratorType::reduction})
      return failure();
    int64_t rows = lhs.getDimSize(0), cols = rhs.getDimSize(0), depth = lhs.getDimSize(1);
    auto keys = op.getLhs().getDefiningOp<vector::TransferReadOp>();
    auto strideK = contiguousRows(keys, depth);
    if (!strideK || !matchPattern(keys.getIndices().back(), m_Zero()))
      return failure();
    Value activeRows;
    if (Value mask = keys.getMask()) {
      auto extent = mask.getDefiningOp<vector::CreateMaskOp>();
      if (packed || !extent || extent.getOperands().size() != 2)
        return failure();
      if (getConstantIntValue(extent.getOperands().back()) != depth)
        return failure();
      activeRows = extent.getOperands().front();
    }
    Value rhsPtr;
    vector::TransferReadOp queries;
    DenseI64ArrayAttr strideQ;
    Value input = op.getRhs();
    if (packed) {
      int64_t pairs = llvm::divideCeil(depth, int64_t(2));
      if (depth % 2) {
        auto slice = input.getDefiningOp<vector::ExtractStridedSliceOp>();
        if (!slice || slice.getOffsets() != rw.getI64ArrayAttr({0, 0}) ||
            slice.getStrides() != rw.getI64ArrayAttr({1, 1}))
          return failure();
        input = slice.getVector();
      }
      auto merge = input.getDefiningOp<vector::ShapeCastOp>();
      auto transpose = merge ? merge.getSource().getDefiningOp<vector::TransposeOp>()
                             : vector::TransposeOp{};
      auto split = transpose ? transpose.getVector().getDefiningOp<vector::ShapeCastOp>()
                             : vector::ShapeCastOp{};
      auto read = split ? split.getSource().getDefiningOp<vector::TransferReadOp>()
                        : vector::TransferReadOp{};
      if (!read || read.getMask() || !read.isDimInBounds(0) ||
          !read.getPermutationMap().isMinorIdentity() ||
          !matchPattern(read.getIndices().front(), m_Zero()) ||
          transpose.getPermutation() != ArrayRef<int64_t>{1, 0, 2} ||
          split.getResultVectorType().getShape() != ArrayRef<int64_t>{pairs, cols, 2})
        return failure();
      rhsPtr = stackPointer(read.getSource(), pairs * cols * 2, element);
      if (!rhsPtr)
        return failure();
    } else {
      queries = input.getDefiningOp<vector::TransferReadOp>();
      strideQ = contiguousRows(queries, depth);
      if (!strideQ || queries.getMask() ||
          !matchPattern(queries.getIndices().back(), m_Zero()))
        return failure();
    }
    auto store = dyn_cast<vector::TransferWriteOp>(*op->getUsers().begin());
    if (!store || store.getMask() || !store.isDimInBounds(0) || !store.isDimInBounds(1) ||
        !store.getPermutationMap().isMinorIdentity() ||
        store.getIndices().size() != 2 ||
        !llvm::all_of(store.getIndices(), [](Value v) { return matchPattern(v, m_Zero()); }))
      return failure();
    Value out = stackPointer(store.getSource(), rows * cols, rw.getF32Type());
    if (!out)
      return failure();
    auto loc = op.getLoc();
    auto pointer = [&](vector::TransferReadOp read, DenseI64ArrayAttr strides) -> Value {
      Value offset = rw.create<MojoAddress>(loc, read.getSource(), read.getIndices(),
          strides, rw.getI32IntegerAttr(64), DenseI64ArrayAttr(),
          DenseI64ArrayAttr(), DenseI64ArrayAttr());
      return rw.create<MojoPtrOffset>(loc, read.getSource(), offset);
    };
    auto operands = worker.getBody().front().getArguments();
    unsigned arity = worker.getUserArity();
    if (operands.size() < arity + 4)
      return failure();
    Value handle = operands[arity + 2], scratch = operands[arity + 3];
    Value lhsPtr = pointer(keys, strideK);
    if (!rhsPtr)
      rhsPtr = pointer(queries, strideQ);
    Operation *call;
    auto i64 = [&](int64_t value) { return rw.getI64IntegerAttr(value); };
    if (packed && depth % 2) {
      Value reduction = rw.create<arith::ConstantIndexOp>(loc, depth);
      OperationState state(loc, "mojo_row.value_prefix");
      state.addOperands({lhsPtr, rhsPtr, out, reduction, handle, scratch});
      state.addTypes(rw.getI32Type());
      state.addAttribute("rows", i64(rows));
      state.addAttribute("columns", i64(cols));
      state.addAttribute("lda", i64(depth));
      state.addAttribute("ldc", i64(cols));
      call = rw.create(state);
      engine = rw.getStringAttr("exits/mojo::bf16-value-prefix");
    } else if (packed) {
      call = rw.create<MojoBrgemmCall>(loc, rw.getI32Type(), handle, lhsPtr, rhsPtr,
                                      out, scratch, rw.getBoolAttr(true));
    } else {
      call = rw.create<MojoFoldGemm>(
          loc, rw.getI32Type(), handle, scratch, lhsPtr, rhsPtr, out, activeRows,
          i64(rows), i64(cols), i64(depth), i64(depth), i64(depth), i64(0));
      engine = rw.getStringAttr(element.isF16() ? "exits/mojo::f16-fold-gemm"
                                              : "exits/mojo::f32-fold-gemm");
    }
    call->setAttr("ci.implementation", engine);
    rw.create<MojoCheckStatus>(loc, call->getResult(0));
    rw.eraseOp(store);
    rw.eraseOp(op);
    return success();
  }

  const TargetProfile &profile;
};
} // namespace

void registerContractionPatterns(Unit &unit) {
  unit.patterns.push_back(
      {{"private-stack-transfer", "mojo@realized", PatternKind::Rewrite,
        {vector::TransferWriteOp::getOperationName().str()},
        [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &) {
          patterns.add<StackTransferWrite>(patterns.getContext());
        }, true, {},
        [](DialectRegistry &r) { r.insert<RowMojoDialect, vector::VectorDialect>(); }},
       COMPILERINFRA_SOURCE});
  unit.patterns.push_back(
      {{"score-panel-brgemm", "mojo@realized", PatternKind::Rewrite,
        {vector::ContractionOp::getOperationName().str()},
        [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &profile) {
          patterns.add<BrgemmScorePanel>(patterns.getContext(), profile);
        }, true, {},
        [](DialectRegistry &r) {
          r.insert<RowMojoDialect, arith::ArithDialect, vector::VectorDialect>();
        }}, COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
