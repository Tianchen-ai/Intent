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

Value stackOffset(PatternRewriter &rw, Location loc, Value pointer,
                  MemRefType storage, ValueRange indices) {
  if (storage.getRank() == 1)
    return indices.front();
  SmallVector<int64_t> strides(storage.getRank(), 1);
  for (int64_t i = storage.getRank() - 1; i > 0; --i)
    strides[i - 1] = strides[i] * storage.getDimSize(i);
  return rw.create<MojoAddress>(loc, pointer, indices,
      rw.getDenseI64ArrayAttr(strides), rw.getI32IntegerAttr(64),
      DenseI64ArrayAttr(), DenseI64ArrayAttr(), DenseI64ArrayAttr());
}

template <typename Transfer>
Value stackMask(Transfer op, PatternRewriter &rw, MemRefType storage) {
  Value mask = op.getMask();
  if (op.isDimInBounds(0))
    return mask;
  Location loc = op.getLoc();
  int64_t width = op.getVectorType().getNumElements();
  auto indices = VectorType::get({width}, rw.getIndexType());
  Value lanes = rw.create<MojoSimdIotaAdd>(loc, indices, op.getIndices().back(), width);
  Value size = rw.create<arith::ConstantIndexOp>(loc, storage.getShape().back());
  Value limit = rw.create<MojoSplatScalar>(loc, indices, size, rw.getI64IntegerAttr(width));
  Value valid = rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, lanes, limit);
  return mask ? rw.create<arith::AndIOp>(loc, mask, valid).getResult() : valid;
}

struct StackLoad : RewritePattern {
  StackLoad(MLIRContext *context, StringRef name)
      : RewritePattern(name, 1, context) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rw) const override {
    auto storage = dyn_cast<MemRefType>(op->getOperand(0).getType());
    Type type = op->getResult(0).getType();
    if (!storage || !storage.hasStaticShape() || !storage.getLayout().isIdentity() ||
        storage.getRank() < 1 || unsigned(storage.getRank()) + 1 != op->getNumOperands() ||
        storage.getElementType() != type)
      return failure();
    Value pointer = stackPointer(op->getOperand(0), storage.getNumElements(), type);
    if (!pointer)
      return failure();
    Value offset = stackOffset(rw, op->getLoc(), pointer, storage,
                               op->getOperands().drop_front());
    rw.replaceOpWithNewOp<MojoLoadScalar>(op, type, pointer, offset);
    return success();
  }
};

struct StackStore : RewritePattern {
  StackStore(MLIRContext *context, StringRef name)
      : RewritePattern(name, 1, context) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rw) const override {
    auto storage = dyn_cast<MemRefType>(op->getOperand(1).getType());
    Value value = op->getOperand(0);
    if (!storage || !storage.hasStaticShape() || !storage.getLayout().isIdentity() ||
        storage.getRank() < 1 || unsigned(storage.getRank()) + 2 != op->getNumOperands() ||
        storage.getElementType() != value.getType())
      return failure();
    Value pointer = stackPointer(op->getOperand(1), storage.getNumElements(), value.getType());
    if (!pointer)
      return failure();
    Value offset = stackOffset(rw, op->getLoc(), pointer, storage,
                               op->getOperands().drop_front(2));
    rw.replaceOpWithNewOp<MojoStoreScalar>(op, pointer, offset, value);
    return success();
  }
};

struct StackTransferWrite : OpRewritePattern<vector::TransferWriteOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::TransferWriteOp op,
                                PatternRewriter &rw) const override {
    auto type = op.getVectorType();
    if (type.getRank() != 1 || type.isScalable() ||
        !op.getPermutationMap().isMinorIdentity())
      return failure();
    Value pointer = stackPointer(op.getSource(), type.getNumElements(), type.getElementType());
    if (!pointer)
      return failure();
    auto storage = cast<MemRefType>(op.getSource().getType());
    if (!storage.hasStaticShape() || !storage.getLayout().isIdentity())
      return failure();
    Value offset = stackOffset(rw, op.getLoc(), pointer, storage, op.getIndices());
    if (Value mask = stackMask(op, rw, storage)) {
      rw.replaceOpWithNewOp<MojoMaskedStore>(op, pointer, offset, op.getVector(),
          mask, rw.getI64IntegerAttr(type.getNumElements()));
      return success();
    }
    rw.replaceOpWithNewOp<MojoStoreSlice>(op, pointer, offset, op.getVector(), IntegerAttr());
    return success();
  }
};

struct StackTransferRead : OpRewritePattern<vector::TransferReadOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::TransferReadOp op,
                                PatternRewriter &rw) const override {
    auto type = op.getVectorType();
    if (type.getRank() != 1 || type.isScalable() ||
        !op.getPermutationMap().isMinorIdentity())
      return failure();
    auto storage = dyn_cast<MemRefType>(op.getSource().getType());
    if (!storage || !storage.hasStaticShape() || !storage.getLayout().isIdentity())
      return failure();
    Value pointer = stackPointer(op.getSource(), storage.getNumElements(),
                                 type.getElementType());
    if (!pointer)
      return failure();
    // The score contraction consumes the packed transfer's layout before
    // legalization of the individual memory operations.
    if (auto role = pointer.getDefiningOp()->getAttrOfType<StringAttr>("role");
        role && role == "packed_queries")
      return failure();
    for (Operation *user : op->getUsers()) {
      if (user->getName().getStringRef() != "cpu.lane_vector")
        continue;
      auto result = cast<RankedTensorType>(user->getResult(0).getType());
      if (result.hasStaticShape() && result.getNumElements() != type.getNumElements())
        return failure();
    }
    Value offset = stackOffset(rw, op.getLoc(), pointer, storage, op.getIndices());
    auto width = rw.getI64IntegerAttr(type.getNumElements());
    if (Value mask = stackMask(op, rw, storage)) {
      auto pad = rw.create<MojoSplatScalar>(op.getLoc(), type, op.getPadding(), width);
      auto bytes = rw.getI64IntegerAttr(llvm::divideCeil(type.getElementTypeBitWidth(), 8));
      rw.replaceOpWithNewOp<MojoMaskedSlice>(
          op, type, pointer, offset, mask, pad, width, bytes);
      return success();
    }
    rw.replaceOpWithNewOp<MojoLoadSlice>(
        op, type, pointer, offset, width, IntegerAttr());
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

struct Bf16PairDot : OpRewritePattern<vector::ContractionOp> {
  Bf16PairDot(MLIRContext *ctx, const TargetProfile &profile)
      : OpRewritePattern(ctx, 2), profile(profile) {}

  LogicalResult matchAndRewrite(vector::ContractionOp op,
                                PatternRewriter &rw) const override {
    auto engine = op->getAttrOfType<StringAttr>("ci.implementation");
    auto packed = op.getRhs().getDefiningOp<vector::ShapeCastOp>();
    auto f32 = VectorType::get({16}, rw.getF32Type());
    auto bf16 = rw.getBF16Type();
    auto n = rw.getAffineDimExpr(0), k = rw.getAffineDimExpr(1);
    auto map = [&](ArrayRef<AffineExpr> axes) {
      return AffineMap::get(2, 0, axes, getContext());
    };
    if (!engine || engine != "exits/mojo::avx512-bf16-dot" ||
        !packed || packed.getSource().getType() != VectorType::get({32}, bf16) ||
        packed.getType() != VectorType::get({16, 2}, bf16) ||
        op.getLhs().getType() != VectorType::get({2}, bf16) ||
        op.getAcc().getType() != f32 || op.getResult().getType() != f32 ||
        op.getKind() != vector::CombiningKind::ADD ||
        !llvm::equal(op.getIndexingMapsArray(),
                     ArrayRef<AffineMap>{map({k}), map({n, k}), map({n})}) ||
        op.getIteratorTypesArray() != SmallVector<vector::IteratorType>{
            vector::IteratorType::parallel, vector::IteratorType::reduction} ||
        !intentdsl::kir::permitsBf16Dot(op))
      return failure();
    if (auto error = profile.checkImplementation(engine.getValue()))
      return rw.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto mode = op->getAttr("denormal-fp-math");
    auto dot = rw.replaceOpWithNewOp<MojoBf16Dot>(
        op, f32, op.getAcc(), op.getLhs(), packed.getSource());
    dot->setAttr("ci.implementation", engine);
    if (mode)
      dot->setAttr("denormal-fp-math", mode);
    return success();
  }

  const TargetProfile &profile;
};

struct FoldGemm : OpRewritePattern<vector::ContractionOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::ContractionOp op,
                                PatternRewriter &rw) const override {
    auto engine = op->getAttrOfType<StringAttr>("ci.implementation");
    if (!engine || (engine != "exits/mojo::bf16-fold-gemm" &&
                    engine != "exits/mojo::f16-fold-gemm"))
      return failure();
    auto a = op.getLhs().getDefiningOp<vector::TransferReadOp>();
    auto b = op.getRhs().getDefiningOp<vector::TransferReadOp>();
    auto out = op->hasOneUse() ? dyn_cast<vector::TransferWriteOp>(*op->getUsers().begin())
                              : vector::TransferWriteOp{};
    auto full = [](auto transfer) {
      return transfer && transfer.getVectorType().getRank() == 2 &&
             !transfer.getVectorType().isScalable() && !transfer.getMask() &&
             transfer.getPermutationMap().isMinorIdentity() &&
             transfer.isDimInBounds(0) && transfer.isDimInBounds(1);
    };
    auto atOrigin = [](auto transfer) {
      return llvm::all_of(transfer.getIndices(), [](Value v) { return matchPattern(v, m_Zero()); });
    };
    if (!full(a) || !full(b) || !full(out) || op->getNextNode() != out.getOperation())
      return failure();
    auto m = rw.getAffineDimExpr(0), n = rw.getAffineDimExpr(1), k = rw.getAffineDimExpr(2);
    auto map = [&](ArrayRef<AffineExpr> dims) {
      return AffineMap::get(3, 0, dims, getContext());
    };
    auto maps = op.getIndexingMapsArray();
    bool transposed = maps[1] == map({n, k});
    if (maps[0] != map({m, k}) || maps[2] != map({m, n}) ||
        (!transposed && maps[1] != map({k, n})) ||
        op.getKind() != vector::CombiningKind::ADD ||
        op.getIteratorTypesArray() != SmallVector<vector::IteratorType>{
            vector::IteratorType::parallel, vector::IteratorType::parallel,
            vector::IteratorType::reduction})
      return failure();
    auto lhs = a.getVectorType(), rhs = b.getVectorType(), result = out.getVectorType();
    auto element = lhs.getElementType();
    bool bf16 = engine == "exits/mojo::bf16-fold-gemm";
    if ((bf16 ? !element.isBF16() || !intentdsl::kir::permitsBf16Dot(op)
              : !element.isF16()) ||
        rhs.getElementType() != element || !result.getElementType().isF32())
      return failure();
    bool update = !matchPattern(op.getAcc(), m_PosZeroFloat());
    // The bridge uses add_c to select both the accumulator update and
    // the orientation of the right operand.
    if (update == transposed)
      return failure();
    if (update) {
      auto acc = op.getAcc().getDefiningOp<vector::TransferReadOp>();
      if (!full(acc) || acc.getSource() != out.getSource() || !atOrigin(acc) ||
          acc.getType() != result)
        return failure();
    }
    auto worker = op->getParentOfType<MojoOwnerFn>();
    if (!worker || !worker->hasAttr("brgemm"))
      return failure();
    auto args = worker.getBody().front().getArguments().drop_front(worker.getUserArity());
    auto stack = [&](auto transfer) -> Value {
      if (!atOrigin(transfer))
        return {};
      auto type = transfer.getVectorType();
      auto storage = dyn_cast<MemRefType>(transfer.getSource().getType());
      if (!storage || storage.getShape() != type.getShape() ||
          !storage.getLayout().isIdentity())
        return {};
      return stackPointer(transfer.getSource(), type.getNumElements(), type.getElementType());
    };
    Value dest = stack(out);
    auto rs = contiguousRows(b, rhs.getDimSize(1));
    auto ls = contiguousRows(a, lhs.getDimSize(1));
    Value packed = ls ? Value() : stack(a);
    if (args.size() < 4 || !dest || !rs || (!ls && !packed) ||
        !matchPattern(b.getIndices().back(), m_Zero()) ||
        !matchPattern(a.getIndices().back(), m_Zero()))
      return failure();
    Location loc = op.getLoc();
    auto ptr = [&](vector::TransferReadOp read, DenseI64ArrayAttr strides) -> Value {
      Value offset = rw.create<MojoAddress>(loc, read.getSource(), read.getIndices(),
          strides, rw.getI32IntegerAttr(64), DenseI64ArrayAttr(), DenseI64ArrayAttr(), DenseI64ArrayAttr());
      return rw.create<MojoPtrOffset>(loc, read.getSource(), offset);
    };
    auto num = [&](int64_t v) { return rw.getI64IntegerAttr(v); };
    auto call = rw.create<MojoFoldGemm>(
        loc, rw.getI32Type(), args[2], args[3], ls ? ptr(a, ls) : packed,
        ptr(b, rs), dest, Value(), num(result.getDimSize(0)), num(result.getDimSize(1)),
        num(lhs.getDimSize(1)), num(lhs.getDimSize(1)), num(rhs.getDimSize(1)), num(update));
    call->setAttr("ci.implementation", engine);
    for (StringRef name : {"fastmath", "denormal-fp-math", "denormal-fp-math-f32"})
      if (auto attr = op->getAttr(name))
        call->setAttr(name, attr);
    rw.create<MojoCheckStatus>(loc, call.getResult());
    rw.eraseOp(out);
    rw.eraseOp(op);
    return success();
  }
};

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

struct BrgemmValuePanel : OpRewritePattern<vector::ContractionOp> {
  BrgemmValuePanel(MLIRContext *ctx, const TargetProfile &profile)
      : OpRewritePattern(ctx), profile(profile) {}

  LogicalResult matchAndRewrite(vector::ContractionOp op,
                                PatternRewriter &rw) const override {
    if (!op->hasAttr("cpu.value_matrix"))
      return failure();
    auto a = op.getLhs().getDefiningOp<vector::TransferReadOp>();
    auto b = op.getRhs().getDefiningOp<vector::TransferReadOp>();
    auto c = op->hasOneUse() ? dyn_cast<vector::TransferWriteOp>(*op->getUsers().begin())
                             : vector::TransferWriteOp{};
    if (!a || !b || !c || !matchPattern(op.getAcc(), m_PosZeroFloat()))
      return failure();
    auto lhs = a.getVectorType(), rhs = b.getVectorType(), out = c.getVectorType();
    if (lhs.getRank() != 2 || rhs.getRank() != 2 || out.getRank() != 2 ||
        lhs.isScalable() || rhs.isScalable() || out.isScalable())
      return failure();
    auto element = rhs.getElementType();
    bool packed = element.isBF16();
    StringRef suffix = packed ? "bf16" : element.isF16() ? "f16" : "f32";
    if ((!packed && !element.isF16() && !element.isF32()) ||
        lhs.getElementType() != element || !out.getElementType().isF32() ||
        (packed && !intentdsl::kir::permitsBf16Dot(op)))
      return failure();
    auto engine = op->getAttrOfType<StringAttr>("ci.implementation");
    if (!engine || engine.getValue() != ("exits/mojo::onednn-brgemm-" + suffix).str())
      return failure();
    if (auto error = profile.checkImplementation(engine.getValue()))
      return rw.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto m = rw.getAffineDimExpr(0), n = rw.getAffineDimExpr(1), k = rw.getAffineDimExpr(2);
    auto map = [&](ArrayRef<AffineExpr> axes) {
      return AffineMap::get(3, 0, axes, getContext());
    };
    if (!llvm::equal(op.getIndexingMapsArray(),
                     ArrayRef<AffineMap>{map({k, m}), map({k, n}), map({m, n})}) ||
        op.getIteratorTypesArray() != SmallVector<vector::IteratorType>{
            vector::IteratorType::parallel, vector::IteratorType::parallel,
            vector::IteratorType::reduction})
      return failure();
    int64_t rows = lhs.getDimSize(1), cols = rhs.getDimSize(1), depth = lhs.getDimSize(0);
    auto stride = contiguousRows(b, cols);
    auto full = [](auto transfer) {
      return transfer.getPermutationMap().isMinorIdentity() &&
             transfer.isDimInBounds(0) && transfer.isDimInBounds(1);
    };
    auto zero = [](Value value) { return matchPattern(value, m_Zero()); };
    auto active = [](vector::TransferReadOp read, int64_t width) -> Value {
      Value mask = read.getMask();
      auto extent = mask ? mask.getDefiningOp<vector::CreateMaskOp>()
                         : vector::CreateMaskOp{};
      if (!extent || extent.getOperands().size() != 2 ||
          getConstantIntValue(extent.getOperands().back()) != width)
        return {};
      return extent.getOperands().front();
    };
    auto cStorage = cast<MemRefType>(c.getSource().getType());
    auto aStorage = cast<MemRefType>(a.getSource().getType());
    Value span = active(a, rows);
    if (!full(a) || !stride || !full(c) || !span || span != active(b, cols) ||
        !llvm::all_of(a.getIndices(), zero) || !llvm::all_of(c.getIndices(), zero) ||
        !zero(b.getIndices().back()) ||
        (packed && !zero(b.getIndices().drop_back().back())) || c.getMask() ||
        aStorage.getShape() != lhs.getShape() || !aStorage.getLayout().isIdentity() ||
        cStorage.getRank() != 2 || cStorage.getDimSize(0) != rows ||
        cStorage.getDimSize(1) < cols || !cStorage.getLayout().isIdentity())
      return failure();
    int64_t pitch = cStorage.getDimSize(1);
    Value weights = stackPointer(a.getSource(), rows * depth, element);
    Value dest = stackPointer(c.getSource(), rows * pitch, rw.getF32Type());
    auto worker = op->getParentOfType<MojoOwnerFn>();
    if (!weights || !dest || !worker || !worker->hasAttr("brgemm"))
      return failure();
    auto args = worker.getBody().front().getArguments().drop_front(worker.getUserArity());
    if (args.size() < (packed ? 5u : 4u) ||
        (packed && !worker->hasAttr("packed_values")))
      return failure();
    auto loc = op.getLoc();
    auto i64 = [&](int64_t num) { return rw.getI64IntegerAttr(num); };
    Value values = packed ? Value(args[4]) : Value(b.getSource());
    Value offset = rw.create<MojoAddress>(
        loc, values, b.getIndices(), stride, rw.getI32IntegerAttr(64),
        DenseI64ArrayAttr(), DenseI64ArrayAttr(), DenseI64ArrayAttr());
    if (packed && depth % 2) {
      auto plane = rw.create<arith::ConstantIndexOp>(loc, depth * cols);
      auto row = rw.create<arith::DivUIOp>(loc, offset, plane);
      auto padding = rw.create<arith::ConstantIndexOp>(loc, cols);
      offset = rw.create<arith::AddIOp>(
          loc, offset, rw.create<arith::MulIOp>(loc, row, padding));
    }
    if (packed) {
      auto tmp = rw.create<MojoStackAlloc>(loc, rw.getIndexType(),
          TypeAttr::get(element), i64(rows * depth), i64(64), StringAttr());
      auto transpose = rw.create<MojoTransposeWeights>(loc, weights, tmp.getBuffer(),
                                                       span, i64(rows), i64(depth));
      transpose->setAttr("ci.implementation", rw.getStringAttr("exits/mojo::transpose-bf16-weights"));
      weights = tmp.getBuffer();
    }
    Value rhsPtr = rw.create<MojoPtrOffset>(loc, values, offset);
    auto call = rw.create<MojoValuePrefix>(loc, rw.getI32Type(), weights,
        rhsPtr, dest, span, args[2], args[3], i64(rows), i64(cols), i64(depth), i64(pitch));
    call->setAttr("ci.implementation", rw.getStringAttr(("exits/mojo::" + suffix + "-value-prefix").str()));
    for (StringRef name : {"fastmath", "denormal-fp-math", "denormal-fp-math-f32"})
      if (auto attr = op->getAttr(name))
        call->setAttr(name, attr);
    rw.create<MojoCheckStatus>(loc, call.getResult());
    rw.eraseOp(c);
    rw.eraseOp(op);
    return success();
  }

  const TargetProfile &profile;
};
} // namespace

void registerContractionPatterns(Unit &unit) {
  compilerinfra::PatternContribution privateStackTransferPattern;
  privateStackTransferPattern.name = "private-stack-transfer";
  privateStackTransferPattern.at = "mojo@realized";
  privateStackTransferPattern.kind = PatternKind::Rewrite;
  privateStackTransferPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &) {
        auto *ctx = patterns.getContext();
        patterns.add<StackTransferWrite, StackTransferRead>(ctx);
        patterns.add<StackLoad>(ctx, "cpu.buffer_load");
        patterns.add<StackLoad>(ctx, "memref.load");
        patterns.add<StackStore>(ctx, "cpu.buffer_store");
        patterns.add<StackStore>(ctx, "memref.store");
      };
  privateStackTransferPattern.dependentDialects =
      [](DialectRegistry &r) { r.insert<RowMojoDialect, vector::VectorDialect>(); };
  unit.patterns.push_back(
      {std::move(privateStackTransferPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution scorePanelBrgemmPattern;
  scorePanelBrgemmPattern.name = "score-panel-brgemm";
  scorePanelBrgemmPattern.at = "mojo@realized";
  scorePanelBrgemmPattern.kind = PatternKind::Rewrite;
  scorePanelBrgemmPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &profile) {
        patterns.add<BrgemmScorePanel, BrgemmValuePanel>(patterns.getContext(), profile);
        patterns.add<FoldGemm>(patterns.getContext());
      };
  scorePanelBrgemmPattern.dependentDialects =
      [](DialectRegistry &r) {
        r.insert<RowMojoDialect, arith::ArithDialect, vector::VectorDialect>();
      };
  unit.patterns.push_back({std::move(scorePanelBrgemmPattern), COMPILERINFRA_SOURCE});
  PatternContribution pairDot;
  pairDot.name = "avx512-bf16-pair-dot";
  pairDot.at = "mojo@realized";
  pairDot.kind = PatternKind::Rewrite;
  pairDot.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &profile) {
        patterns.add<Bf16PairDot>(patterns.getContext(), profile);
      };
  pairDot.dependentDialects =
      [](DialectRegistry &r) { r.insert<RowMojoDialect, vector::VectorDialect>(); };
  unit.patterns.push_back({std::move(pairDot), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
