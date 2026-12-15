#include "../ir/WeftTypes.h"
#include "Matrix.h"
#include "Ordered.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/cpu/ir/Ops.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/execution/cpu/ir/NativeVectors.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerCodegen.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace intentdsl::wefthost;

namespace {
struct AssumeSliceBounds : OpConversionPattern<TaskSliceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(TaskSliceOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    ValueRange operands = adaptor.getOperands();
    auto type = dyn_cast<WeftType>(operands.front().getType());
    if (!type || type.getDims().size() != op.getSelectors().size())
      return rw.notifyMatchFailure(op, "missing slice extents");
    ValueRange indices = operands.drop_front();
    auto loc = op.getLoc();
    for (auto [selector, extent] : llvm::zip_equal(op.getSelectors(), type.getDims())) {
      if (cast<StringAttr>(selector) != "index")
        continue;
      Value index = indices.front();
      indices = indices.drop_front();
      if (extent <= 0)
        continue;
      Type ui64 = IntegerType::get(rw.getContext(), 64, IntegerType::Unsigned);
      index = rw.create<TaskCastOp>(loc, ui64, index, "cast");
      Value limit = rw.create<TaskConstOp>(loc, ui64, rw.getIntegerAttr(ui64, extent));
      Value inBounds = rw.create<TaskCompareOp>(loc, rw.getI1Type(), index, limit, "lt");
      rw.create<TaskAssumeOp>(loc, inBounds);
    }
    rw.modifyOpInPlace(op, [&] { op->removeAttr("weft_host.in_bounds"); });
    return success();
  }
};

template <typename Op, typename Pattern>
struct InWeftProgram : Pattern {
  using Pattern::Pattern;
  LogicalResult matchAndRewrite(Op op, PatternRewriter &rw) const override {
    for (Operation *parent = op->getParentOp(); parent; parent = parent->getParentOp())
      if (parent->getName().getStringRef() == "cpu.owner_task" ||
          isa<intentdsl::cpu::MatrixExecutable>(parent))
        return rw.notifyMatchFailure(op, "owner lanes are not materialized yet");
    return Pattern::matchAndRewrite(op, rw);
  }
};

Value castBetween(OpBuilder &b, Location loc, Type type, Value input) {
  if (input.getType() == type)
    return input;
  if (auto cast = input.getDefiningOp<UnrealizedConversionCastOp>();
      cast && cast->getNumOperands() == 1 && cast.getInputs().front().getType() == type)
    return cast.getInputs().front();
  return b.create<UnrealizedConversionCastOp>(loc, type, input).getResult(0);
}

Value native(OpBuilder &b, Location loc, Value value) {
  if (auto type = dyn_cast<VectorType>(value.getType()))
    return castBetween(b, loc, memberVectorType(type), value);
  return value;
}

struct Reconcile : OpRewritePattern<UnrealizedConversionCastOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(UnrealizedConversionCastOp op,
                                PatternRewriter &rw) const override {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return failure();
    if (op.getInputs().front().getType() == op.getResult(0).getType()) {
      rw.replaceOp(op, op.getInputs());
      return success();
    }
    auto inner = op.getInputs().front().getDefiningOp<UnrealizedConversionCastOp>();
    if (inner && inner->getNumOperands() == 1 &&
        inner.getInputs().front().getType() == op.getResult(0).getType()) {
      rw.replaceOp(op, inner.getInputs());
      return success();
    }
    auto input = dyn_cast<IntegerType>(op.getInputs().front().getType());
    auto output = dyn_cast<IntegerType>(op.getResult(0).getType());
    if (input && output && input.getWidth() == output.getWidth() &&
        (input.isSignless() || output.isSignless())) {
      // Both signed and signless carriers spell the same signed Weft type.
      if (!input.isUnsigned() && !output.isUnsigned())
        rw.replaceOp(op, op.getInputs());
      else
        rw.replaceOpWithNewOp<TaskCastOp>(op, output, op.getInputs().front(), "cast");
      return success();
    }
    return failure();
  }
};

Value splat(OpBuilder &b, Location loc, WeftType type, Value input) {
  if (input.getType() != type.getElementType())
    input = b.create<TaskCastOp>(loc, type.getElementType(), input, "cast");
  return b.create<TaskNewOp>(loc, type, input);
}

Value constant(OpBuilder &b, Location loc, int64_t n) {
  return b.create<TaskConstOp>(loc, b.getIndexType(), b.getIndexAttr(n));
}

Value binary(OpBuilder &b, Location loc, StringRef kind, Value lhs, Value rhs,
             arith::FastMathFlagsAttr fastmath = {}) {
  return b.create<TaskBinaryOp>(loc, lhs.getType(), lhs, rhs,
                                b.getStringAttr(kind), fastmath);
}

Value compare(OpBuilder &b, Location loc, StringRef pred, Value lhs, Value rhs) {
  Type type = b.getI1Type();
  if (auto shaped = dyn_cast<WeftType>(lhs.getType()))
    type = WeftType::getValue(b.getContext(), type, shaped.getDims(), shaped.getAxes());
  return b.create<TaskCompareOp>(loc, type, lhs, rhs, pred);
}

Value extract(OpBuilder &b, Location loc, Value vector, Value index) {
  return b.create<TaskExtractOp>(
      loc, cast<WeftType>(vector.getType()).getElementType(), vector, index,
      b.getStringAttr("index"), UnitAttr());
}

WeftType panelVectorType(VectorType type) {
  return memberVectorType(type);
}

Value relabel(OpBuilder &b, Location loc, WeftType type, Value input,
              ArrayRef<int64_t> order) {
  if (input.getType() == type &&
      cast<WeftType>(input.getType()).getAxes() == order)
    return input;
  return b.create<TaskReshapeOp>(loc, type, input, b.getDenseI64ArrayAttr(order));
}

Value panelNative(OpBuilder &b, Location loc, Value value) {
  auto type = cast<VectorType>(value.getType());
  auto nativeType = panelVectorType(type);
  if (auto bridge = value.getDefiningOp<UnrealizedConversionCastOp>())
    if (bridge.getInputs().size() == 1)
      if (auto original = dyn_cast<WeftType>(bridge.getInputs()[0].getType()))
        return relabel(b, loc, nativeType, bridge.getInputs()[0], original.getAxes());
  return castBetween(b, loc, nativeType, value);
}

struct PanelBridge : OpRewritePattern<UnrealizedConversionCastOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(UnrealizedConversionCastOp op,
                                PatternRewriter &rw) const override {
    if (op.getInputs().size() != 1 || op.getOutputs().size() != 1)
      return failure();
    auto result = dyn_cast<WeftType>(op.getResult(0).getType());
    auto input = op.getInputs()[0].getDefiningOp<UnrealizedConversionCastOp>();
    if (!result || !input || input.getInputs().size() != 1)
      return failure();
    Value origin = input.getInputs()[0];
    auto original = dyn_cast<WeftType>(origin.getType());
    if (!original || original.getDims() != result.getDims() ||
        original.getElementType() != result.getElementType())
      return failure();
    rw.replaceOp(op, relabel(rw, op.getLoc(), result, origin, original.getAxes()));
    return success();
  }
};

struct PanelTranspose : OpRewritePattern<vector::TransposeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::TransposeOp op,
                                PatternRewriter &rw) const override {
    Value input = panelNative(rw, op.getLoc(), op.getVector());
    auto axes = cast<WeftType>(input.getType()).getAxes();
    SmallVector<int64_t, 2> order;
    for (int64_t axis : op.getPermutation())
      order.push_back(axes[axis]);
    Value result = relabel(rw, op.getLoc(), panelVectorType(op.getResultVectorType()),
                           input, order);
    rw.replaceOp(op, castBetween(rw, op.getLoc(), op.getType(), result));
    return success();
  }
};

struct PanelShapeCast : OpRewritePattern<vector::ShapeCastOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::ShapeCastOp op,
                                PatternRewriter &rw) const override {
    auto source = op.getSourceVectorType();
    auto result = op.getResultVectorType();
    if (source.isScalable() || result.isScalable() ||
        std::max(source.getRank(), result.getRank()) != 2)
      return failure();
    auto loc = op.getLoc();
    Value input = panelNative(rw, loc, op.getSource());
    auto axes = cast<WeftType>(input.getType()).getAxes();
    Value reshaped = relabel(rw, loc, panelVectorType(result), input, axes);
    rw.replaceOp(op, castBetween(rw, loc, result, reshaped));
    return success();
  }
};

struct PanelExtract : OpRewritePattern<vector::ExtractOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::ExtractOp op,
                                PatternRewriter &rw) const override {
    auto positions = op.getStaticPosition();
    auto shape = op.getVector().getType().getShape();
    if (positions.empty() || positions.size() > 2 || shape.size() > 2 ||
        (!op.getDynamicPosition().empty() && positions.size() != 1))
      return failure();
    auto loc = op.getLoc();
    Value input = panelNative(rw, loc, op.getVector());
    Value index = op.getDynamicPosition().empty()
        ? constant(rw, loc, positions.front()) : op.getDynamicPosition().front();
    if (shape.size() == 1) {
      rw.replaceOp(op, extract(rw, loc, input, index));
      return success();
    }
    auto row = WeftType::getValue(rw.getContext(),
                                  op.getVector().getType().getElementType(),
                                  shape.take_back(), {2});
    Value selected = rw.create<TaskExtractOp>(loc, row, input, index,
                                              "index", rw.getUnitAttr());
    if (positions.size() == 2) {
      rw.replaceOp(op, extract(rw, loc, selected, constant(rw, loc, positions.back())));
    } else {
      auto type = cast<VectorType>(op.getType());
      Value result = relabel(rw, loc, panelVectorType(type), selected, row.getAxes());
      rw.replaceOp(op, castBetween(rw, loc, type, result));
    }
    return success();
  }
};

struct PanelInsert : OpRewritePattern<vector::InsertOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::InsertOp op,
                                PatternRewriter &rw) const override {
    auto row = dyn_cast<VectorType>(op.getSource().getType());
    if (op.getStaticPosition().size() != 1 || !op.getDynamicPosition().empty() ||
        (row && row.getRank() != 1))
      return failure();
    auto loc = op.getLoc();
    Value target = panelNative(rw, loc, op.getDest());
    Value source = op.getSource();
    if (row) {
      source = relabel(rw, loc, WeftType::getValue(rw.getContext(), row.getElementType(),
                                                   row.getShape(), {2}),
                       panelNative(rw, loc, source), {1});
    }
    Value inserted = rw.create<TaskUpdateOp>(
        loc, target.getType(), target, source,
        constant(rw, loc, op.getStaticPosition().front()),
        row ? rw.getUnitAttr() : UnitAttr());
    rw.replaceOp(op, castBetween(rw, loc, op.getType(), inserted));
    return success();
  }
};

struct ExtractWholePanelRow : OpRewritePattern<vector::ExtractStridedSliceOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::ExtractStridedSliceOp op,
                                PatternRewriter &rw) const override {
    auto type = op.getResult().getType();
    auto src = op.getVector().getType();
    auto offsets = op.getOffsets();
    if (type.getRank() != 2 || src.getRank() != 2 || type.getDimSize(0) != 1 ||
        type.getDimSize(1) != src.getDimSize(1) ||
        cast<IntegerAttr>(offsets[1]).getInt() != 0)
      return failure();
    auto loc = op.getLoc();
    auto offset = cast<IntegerAttr>(offsets[0]).getInt();
    Value row = rw.create<vector::ExtractOp>(loc, op.getVector(), offset);
    Value empty = rw.create<arith::ConstantOp>(loc, type, rw.getZeroAttr(type));
    rw.replaceOpWithNewOp<vector::InsertOp>(op, row, empty, 0);
    return success();
  }
};

struct InsertWholePanelRow : OpRewritePattern<vector::InsertStridedSliceOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::InsertStridedSliceOp op,
                                PatternRewriter &rw) const override {
    auto rowType = op.getSourceVectorType();
    auto destType = op.getDestVectorType();
    auto offsets = op.getOffsets();
    if (rowType.getRank() != 2 || destType.getRank() != 2 ||
        rowType.getDimSize(0) != 1 || rowType.getDimSize(1) != destType.getDimSize(1) ||
        cast<IntegerAttr>(offsets[1]).getInt() != 0)
      return failure();
    auto offset = cast<IntegerAttr>(offsets[0]).getInt();
    Value row = rw.create<vector::ExtractOp>(op.getLoc(), op.getSource(), 0);
    rw.replaceOpWithNewOp<vector::InsertOp>(op, row, op.getDest(), offset);
    return success();
  }
};

struct PanelShuffle : OpRewritePattern<vector::ShuffleOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::ShuffleOp op,
                                PatternRewriter &rw) const override {
    auto type = cast<VectorType>(op.getType());
    auto lhsType = op.getV1().getType();
    if (type.getRank() != 1 || lhsType.getRank() != 1 ||
        type.isScalable() || lhsType.isScalable())
      return failure();
    auto loc = op.getLoc();
    auto mask = op.getMask();
    int64_t left = lhsType.getNumElements();
    int64_t right = op.getV2().getType().getNumElements();
    int64_t count = type.getNumElements();
    auto element = type.getElementType();
    auto resultType = panelVectorType(type);
    auto inputOf = [&](int64_t i) {
      return panelNative(rw, loc, i < left ? op.getV1() : op.getV2());
    };
    auto lane = [&](int64_t i) {
      return extract(rw, loc, inputOf(i), constant(rw, loc, i < left ? i : i - left));
    };
    int64_t first = mask.front();
    Value result;
    if (first >= 0 && llvm::all_of(mask, [&](int64_t i) { return i == first; })) {
      result = splat(rw, loc, resultType, lane(first));
    } else {
      int64_t width = first < left ? left : right;
      int64_t offset = first < left ? first : first - left;
      bool contiguous = llvm::all_of(llvm::enumerate(mask), [&](auto entry) {
        return entry.value() == first + int64_t(entry.index());
      });
      if (first >= 0 && contiguous && width % count == 0 &&
          offset % count == 0 && offset + count <= width) {
        Value input = inputOf(first);
        auto tile = WeftType::getValue(rw.getContext(), element, {width / count, count}, {1, 2});
        auto row = WeftType::getValue(rw.getContext(), element, {count}, {2});
        Value rows = relabel(rw, loc, tile, input, {1});
        Value chunk = rw.create<TaskExtractOp>(loc, row, rows, constant(rw, loc, offset / count),
                                              "index", rw.getUnitAttr());
        result = relabel(rw, loc, resultType, chunk, {2});
      } else if (first == 0 && contiguous && left == right && count == 2 * left) {
        auto tile = WeftType::getValue(rw.getContext(), element, {2, left}, {1, 2});
        auto row = WeftType::getValue(rw.getContext(), element, {left}, {2});
        Value zero = rw.create<TaskConstOp>(loc, element, rw.getZeroAttr(element));
        Value pair = splat(rw, loc, tile, zero);
        pair = rw.create<TaskUpdateOp>(loc, tile, pair,
                                       relabel(rw, loc, row, inputOf(0), {1}),
                                       constant(rw, loc, 0), rw.getUnitAttr());
        pair = rw.create<TaskUpdateOp>(loc, tile, pair,
                                       relabel(rw, loc, row, inputOf(left), {1}),
                                       constant(rw, loc, 1), rw.getUnitAttr());
        result = relabel(rw, loc, resultType, pair, {1, 2});
      } else {
        Value zero = rw.create<TaskConstOp>(loc, element, rw.getZeroAttr(element));
        result = splat(rw, loc, resultType, zero);
        for (auto [i, index] : llvm::enumerate(mask))
          if (index >= 0)
            result = rw.create<TaskUpdateOp>(loc, resultType, result, lane(index),
                                            constant(rw, loc, i), UnitAttr());
      }
    }
    rw.replaceOp(op, castBetween(rw, loc, type, result));
    return success();
  }
};

struct PanelConstant : OpRewritePattern<arith::ConstantOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::ConstantOp op,
                                PatternRewriter &rw) const override {
    auto type = dyn_cast<VectorType>(op.getType());
    auto elements = dyn_cast<SplatElementsAttr>(op.getValue());
    if (!type || !elements)
      return failure();
    auto loc = op.getLoc();
    Value scalar = rw.create<TaskConstOp>(loc, type.getElementType(),
                                         elements.getSplatValue<TypedAttr>());
    rw.replaceOp(op, castBetween(rw, loc, type,
        splat(rw, loc, panelVectorType(type), scalar)));
    return success();
  }
};

struct PanelExtend : OpRewritePattern<arith::ExtFOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::ExtFOp op,
                                PatternRewriter &rw) const override {
    auto type = dyn_cast<VectorType>(op.getType());
    if (!type || type.getRank() != 1)
      return failure();
    auto loc = op.getLoc();
    Value extended = rw.create<TaskCastOp>(loc, panelVectorType(type),
                                           panelNative(rw, loc, op.getIn()), "cast");
    rw.replaceOp(op, castBetween(rw, loc, type, extended));
    return success();
  }
};

struct PanelFMA : OpRewritePattern<vector::FMAOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::FMAOp op,
                                PatternRewriter &rw) const override {
    auto type = dyn_cast<VectorType>(op.getType());
    if (!type || type.isScalable())
      return failure();
    auto loc = op.getLoc();
    Value lhs = panelNative(rw, loc, op.getLhs());
    Value rhs = panelNative(rw, loc, op.getRhs());
    Value acc = panelNative(rw, loc, op.getAcc());
    auto contract = arith::FastMathFlagsAttr::get(
        rw.getContext(), arith::FastMathFlags::contract);
    Value product = binary(rw, loc, "mul", lhs, rhs, contract);
    Value sum = binary(rw, loc, "add", acc, product, contract);
    rw.replaceOp(op, castBetween(rw, loc, op.getType(), sum));
    return success();
  }
};

struct Broadcast : OpRewritePattern<vector::BroadcastOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::BroadcastOp op, PatternRewriter &rw) const override {
    if (!op.getSource().getType().isIntOrIndexOrFloat())
      return failure();
    auto type = cast<VectorType>(op.getType());
    Value value = splat(rw, op.getLoc(), memberVectorType(type),
                        native(rw, op.getLoc(), op.getSource()));
    rw.replaceOp(op, castBetween(rw, op.getLoc(), type, value));
    return success();
  }
};

Value iota(OpBuilder &b, Location loc, int64_t width) {
  auto type = memberVectorType(VectorType::get({width}, b.getIndexType()));
  auto indices = WeftType::getValue(b.getContext(), b.getIndexType(),
                                    type.getDims(), type.getAxes());
  Value lanes = b.create<TaskIotaOp>(loc, indices, 0, width);
  return b.create<TaskCastOp>(loc, type, lanes, "cast");
}

struct Step : OpRewritePattern<vector::StepOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::StepOp op, PatternRewriter &rw) const override {
    auto type = op.getResult().getType();
    if (type.isScalable())
      return failure();
    rw.replaceOp(op, castBetween(rw, op.getLoc(), type,
                                  iota(rw, op.getLoc(), type.getNumElements())));
    return success();
  }
};

struct Mask : OpRewritePattern<vector::CreateMaskOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::CreateMaskOp op, PatternRewriter &rw) const override {
    auto type = op.getVectorType();
    if (type.isScalable() || type.getRank() != 1)
      return failure();
    auto loc = op.getLoc();
    Value lanes = iota(rw, loc, type.getNumElements());
    Value bound = splat(rw, loc, cast<WeftType>(lanes.getType()), op.getOperand(0));
    rw.replaceOp(op, castBetween(rw, loc, type, compare(rw, loc, "lt", lanes, bound)));
    return success();
  }
};

} // namespace

Value slice(OpBuilder &b, Location loc, Value view, ValueRange indices,
            unsigned remainingAxes, Type valueType, bool admit) {
  auto layout = cast<WeftType>(view.getType());
  auto dims = layout.getDims().take_back(remainingAxes);
  auto axes = layout.getAxes().take_back(remainingAxes);
  auto element = layout.getElementType();
  auto sliceType = WeftType::getSlice(b.getContext(), element, dims, axes);
  if (admit && !valueType)
    valueType = dims.empty() ? element : WeftType::getValue(b.getContext(), element, dims, axes);
  SmallVector<Value> operands{view};
  llvm::append_range(operands, indices);
  SmallVector<Attribute> selectors(indices.size(), b.getStringAttr("index"));
  selectors.append(remainingAxes, b.getStringAttr("all"));
  return b.create<TaskSliceOp>(loc, admit ? valueType : sliceType, operands,
                              b.getArrayAttr(selectors), sliceType, admit);
}

namespace {

// Owner projection keeps the source operand types until host-access
// legalization. Open the bridge to the already materialized ABI view.
Value physicalOperand(Value value) {
  auto bridge = value.getDefiningOp<UnrealizedConversionCastOp>();
  return bridge && bridge.getInputs().size() == 1 ? bridge.getInputs().front() : value;
}

struct PanelRead : OpRewritePattern<vector::TransferReadOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::TransferReadOp op,
                                PatternRewriter &rw) const override {
    auto type = op.getVectorType();
    Value view = physicalOperand(op.getSource());
    auto viewType = dyn_cast<WeftType>(view.getType());
    if (type.getRank() != 2 || type.isScalable() || op.getMask() ||
        !op.getPermutationMap().isMinorIdentity() || !op.isDimInBounds(0) ||
        !op.isDimInBounds(1) || !viewType ||
        viewType.getKind() != WeftTypeKind::View ||
        viewType.getDims().size() != op.getIndices().size())
      return failure();
    auto loc = op.getLoc();
    auto axes = viewType.getAxes().take_back(2);
    auto element = viewType.getElementType();
    auto sliceType = WeftType::getSlice(rw.getContext(), element,
                                        viewType.getDims().take_back(2), axes);
    auto indices = op.getIndices();
    SmallVector<Attribute> selectors(indices.size() - 2, rw.getStringAttr("index"));
    selectors.append(2, rw.getStringAttr("all"));
    SmallVector<Value> inputs{view};
    llvm::append_range(inputs, indices.drop_back(2));
    Value slice = rw.create<TaskSliceOp>(loc, sliceType, inputs,
                                        rw.getArrayAttr(selectors), sliceType, false);
    auto nativeType = WeftType::getValue(rw.getContext(), element, type.getShape(), axes);
    Value panel = rw.create<TaskSubviewOp>(
        loc, nativeType, ValueRange{slice, indices[indices.size() - 2], indices.back()},
        rw.getI64IntegerAttr(type.getDimSize(0)), rw.getDenseI64ArrayAttr(type.getShape()),
        IntegerAttr(), rw.getBoolAttr(true));
    rw.replaceOp(op, castBetween(rw, loc, type,
                                 relabel(rw, loc, panelVectorType(type), panel, axes)));
    return success();
  }
};

template <typename Op>
struct ScalarAccess : OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(Op op, PatternRewriter &rw) const override {
    Value view = physicalOperand(op.getMemref());
    auto type = dyn_cast<WeftType>(view.getType());
    if (!type || type.getKind() != WeftTypeKind::View)
      return rw.notifyMatchFailure(op, "ABI view is not materialized");
    auto loc = op.getLoc();
    SmallVector<Value> indices(op.getIndices());
    if (indices.empty())
      indices.push_back(constant(rw, loc, 0));
    if (indices.size() != type.getDims().size())
      return rw.notifyMatchFailure(op, "ABI view rank does not match the access");
    if constexpr (std::is_same_v<Op, memref::LoadOp>) {
      Type source = op.getType();
      Type element = parseWeftScalar(rw.getContext(), formatWeftScalar(source));
      Value loaded = slice(rw, loc, view, indices, false, element, true);
      rw.replaceOp(op, castBetween(rw, loc, source, loaded));
    } else {
      Value target = slice(rw, loc, view, indices, false, Type{}, false);
      if (op->hasAttr("cpu.in_bounds"))
        target.getDefiningOp()->setAttr("weft_host.in_bounds", rw.getUnitAttr());
      rw.create<TaskCommitOp>(loc, physicalOperand(op.getValue()), target);
      rw.eraseOp(op);
    }
    return success();
  }
};

struct ScalarAtomic : RewritePattern {
  explicit ScalarAtomic(MLIRContext *ctx)
      : RewritePattern("cpu.owner_atomic", 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rw) const override {
    intentdsl::cpu::OwnerAtomicAccess atomic(*op);
    auto view = physicalOperand(atomic.base).getDefiningOp<TaskBindAtomicView>();
    if (!view || view.getExtentsAndStrides().size() != 2 * atomic.indices.size())
      return rw.notifyMatchFailure(op, "atomic view has no materialized pointer and strides");
    auto loc = op->getLoc();
    auto si64 = IntegerType::get(rw.getContext(), 64, IntegerType::Signed);
    auto si32 = IntegerType::get(rw.getContext(), 32, IntegerType::Signed);
    auto asOffset = [&](Value value) {
      return rw.create<TaskCastOp>(loc, si64, value, "cast").getResult();
    };
    Value offset = rw.create<TaskConstOp>(loc, si64, rw.getIntegerAttr(si64, 0));
    auto strides = view.getExtentsAndStrides().drop_front(atomic.indices.size());
    for (auto [coord, stride] : llvm::zip_equal(atomic.indices, strides))
      offset = binary(rw, loc, "add", offset,
                      binary(rw, loc, "mul", asOffset(coord), asOffset(stride)));
    Value zero = rw.create<TaskConstOp>(loc, si32, rw.getIntegerAttr(si32, 0));
    Value active = rw.create<TaskConstOp>(loc, rw.getI1Type(), rw.getBoolAttr(true));
    bool cas = atomic.kind == "compare_exchange";
    Value update = atomic.kind == "load" ? zero : physicalOperand(atomic.data.back());
    Value expected = cas ? physicalOperand(atomic.data.front()) : zero;
    StringRef kind = cas ? "cas" : atomic.kind == "exchange" ? "xchg" : atomic.kind;
    Value result = rw.create<TaskPtrAtomic>(loc, si32, view.getPtr(), offset, active,
                                             update, expected, kind,
                                             cast<StringAttr>(atomic.ordering).getValue());
    rw.replaceOp(op, castBetween(rw, loc, op->getResult(0).getType(), result));
    return success();
  }
};

template <typename Op>
struct Transfer : OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;
  LogicalResult matchAndRewrite(Op op, PatternRewriter &rw) const override {
    constexpr bool read = std::is_same_v<Op, vector::TransferReadOp>;
    auto loc = op.getLoc();
    auto type = op.getVectorType();
    auto binding = op.getSource().template getDefiningOp<UnrealizedConversionCastOp>();
    if (!binding || binding.getInputs().size() != 1 || type.isScalable() ||
        type.getRank() != 1 || !op.getPermutationMap().isMinorIdentity() ||
        op.getIndices().empty())
      return failure();
    Value view = binding.getInputs().front();
    auto viewType = dyn_cast<WeftType>(view.getType());
    auto storage = cast<MemRefType>(op.getSource().getType());
    if (viewType && viewType.getKind() == WeftTypeKind::Pointer &&
        (op.getIndices().size() == 1 ||
         (storage.hasStaticShape() && storage.getLayout().isIdentity() &&
          op.getIndices().size() == size_t(storage.getRank())))) {
      auto vectorType = memberVectorType(type);
      Value lanes = iota(rw, loc, type.getNumElements());
      auto indexType = cast<WeftType>(lanes.getType());
      Value base = op.getIndices().front();
      for (size_t d = 1; d < op.getIndices().size(); ++d)
        base = binary(rw, loc, "add",
                      binary(rw, loc, "mul", base,
                             constant(rw, loc, storage.getDimSize(d))),
                      op.getIndices()[d]);
      Value offsets = binary(rw, loc, "add", lanes,
          splat(rw, loc, indexType, base));
      auto maskType = WeftType::getValue(rw.getContext(), rw.getI1Type(),
                                        vectorType.getDims(), vectorType.getAxes());
      Value mask = op.getMask() ? native(rw, loc, op.getMask()) : Value{};
      if (!op.isDimInBounds(0)) {
        Value laneOffsets = binary(rw, loc, "add", lanes,
            splat(rw, loc, indexType, op.getIndices().back()));
        Value valid = compare(rw, loc, "lt", laneOffsets,
            splat(rw, loc, indexType,
                  constant(rw, loc, storage.getDimSize(storage.getRank() - 1))));
        Value nonnegative = compare(rw, loc, "ge", laneOffsets,
            splat(rw, loc, indexType, constant(rw, loc, 0)));
        valid = binary(rw, loc, "and", valid, nonnegative);
        mask = mask ? binary(rw, loc, "and", mask, valid) : valid;
      }
      if (!mask) {
        Value yes = rw.create<TaskConstOp>(loc, rw.getI1Type(), rw.getBoolAttr(true));
        mask = splat(rw, loc, maskType, yes);
      }
      if constexpr (read) {
        Value result = rw.create<TaskPtrLoadOp>(
            loc, vectorType, view, offsets, mask,
            splat(rw, loc, vectorType, native(rw, loc, op.getPadding())));
        rw.replaceOp(op, castBetween(rw, loc, type, result));
      } else {
        rw.create<TaskPtrStoreOp>(loc, view, offsets, mask,
                                 native(rw, loc, op.getVector()));
        rw.eraseOp(op);
      }
      return success();
    }
    if (!viewType || viewType.getKind() != WeftTypeKind::View ||
        viewType.getDims().size() != op.getIndices().size() ||
        (!op.isDimInBounds(0) && viewType.getDims().back() <= 0))
      return failure();

    auto vectorType = memberVectorType(type);
    int64_t width = type.getNumElements();
    if (op.isDimInBounds(0) && !op.getMask()) {
      auto row = slice(rw, loc, view, op.getIndices().drop_back(), true, {}, false);
      int64_t axis = viewType.getAxes().back();
      auto rowVector = WeftType::getValue(rw.getContext(), vectorType.getElementType(),
                                          {width}, {axis});
      auto rowSlice = WeftType::getSlice(rw.getContext(), viewType.getElementType(),
                                         {width}, {axis});
      auto offset = op.getIndices().back();
      SmallVector<Value, 2> args{row, offset};
      // Use the slice dimension for the memory op, then relabel the local lanes.
      if constexpr (read) {
        Value values = rw.create<TaskSubviewOp>(
            loc, rowVector, args, rw.getI64IntegerAttr(width), DenseI64ArrayAttr(),
            IntegerAttr(), rw.getBoolAttr(true));
        Value local = rw.create<TaskReshapeOp>(loc, vectorType, values,
                                               rw.getDenseI64ArrayAttr({axis}));
        rw.replaceOp(op, castBetween(rw, loc, type, local));
      } else {
        Value target = rw.create<TaskSubviewOp>(
            loc, rowSlice, args, rw.getI64IntegerAttr(width), DenseI64ArrayAttr(),
            IntegerAttr(), rw.getBoolAttr(false));
        Value values = rw.create<TaskReshapeOp>(loc, rowVector,
            native(rw, loc, op.getVector()), rw.getDenseI64ArrayAttr(vectorType.getAxes()));
        rw.create<TaskCommitOp>(loc, values, target);
        rw.eraseOp(op);
      }
      return success();
    }

    // Views do not expose a masked vector commit. Visit one lane at a time
    // and execute the scalar access only inside its guard.
    Value lanes = iota(rw, loc, width);
    Value mask = op.getMask() ? native(rw, loc, op.getMask()) : Value();
    Value initial;
    if constexpr (read)
      initial = splat(rw, loc, vectorType, native(rw, loc, op.getPadding()));
    else
      initial = native(rw, loc, op.getVector());

    Value lo = constant(rw, loc, 0), hi = constant(rw, loc, width),
          one = constant(rw, loc, 1);
    auto loop = rw.create<TaskForOp>(loc,
        read ? TypeRange{vectorType} : TypeRange{}, lo, hi, one,
        read ? ValueRange{initial} : ValueRange{});
    auto &body = loop.getBody().emplaceBlock();
    Value lane = body.addArgument(rw.getIndexType(), loc);
    Value carried = read ? body.addArgument(vectorType, loc) : initial;
    rw.setInsertionPointToStart(&body);
    SmallVector<Value> indices(op.getIndices());
    indices.back() = binary(rw, loc, "add", indices.back(), lane);
    Value valid = mask ? extract(rw, loc, mask, lane) : Value();
    if (!op.isDimInBounds(0)) {
      auto ui64 = IntegerType::get(rw.getContext(), 64, IntegerType::Unsigned);
      Value point = rw.create<TaskCastOp>(loc, ui64, indices.back(), "cast");
      Value extent = rw.create<TaskConstOp>(
          loc, ui64, rw.getIntegerAttr(ui64, viewType.getDims().back()));
      Value inRange = compare(rw, loc, "lt", point, extent);
      valid = valid ? binary(rw, loc, "and", valid, inRange) : inRange;
    }
    auto guard = rw.create<TaskIfOp>(loc, read ? TypeRange{vectorType} : TypeRange{}, valid);
    auto &inside = guard.getThenRegion().emplaceBlock();
    auto &outside = guard.getElseRegion().emplaceBlock();
    rw.setInsertionPointToStart(&inside);
    if constexpr (read) {
      Value loaded = slice(rw, loc, view, indices, false, vectorType.getElementType(), true);
      Value isLane = compare(rw, loc, "eq", lanes, splat(rw, loc, cast<WeftType>(lanes.getType()), lane));
      Value next = rw.create<TaskSelectOp>(loc, vectorType, isLane,
          splat(rw, loc, vectorType, loaded), carried);
      rw.create<TaskYieldOp>(loc, next);
      rw.setInsertionPointToStart(&outside);
      rw.create<TaskYieldOp>(loc, carried);
    } else {
      rw.create<TaskCommitOp>(loc, extract(rw, loc, carried, lane),
                              slice(rw, loc, view, indices, false, {}, false));
      rw.create<TaskYieldOp>(loc, ValueRange{});
      rw.setInsertionPointToStart(&outside);
      rw.create<TaskYieldOp>(loc, ValueRange{});
    }
    rw.setInsertionPointToEnd(&body);
    rw.create<TaskYieldOp>(loc, guard.getResults());
    rw.setInsertionPoint(op);
    if constexpr (read)
      rw.replaceOp(op, castBetween(rw, loc, type, loop.getResult(0)));
    else
      rw.eraseOp(op);
    return success();
  }
};

struct Gather : OpRewritePattern<vector::GatherOp> {
  Gather(MLIRContext *ctx, bool hardwareGather)
      : OpRewritePattern(ctx), hardwareGather(hardwareGather) {}

  LogicalResult matchAndRewrite(vector::GatherOp op,
                                PatternRewriter &rw) const override {
    auto binding = op.getBase().getDefiningOp<UnrealizedConversionCastOp>();
    auto type = op.getVectorType();
    if (!binding || binding.getInputs().size() != 1 || type.isScalable() ||
        type.getRank() != 1 || op.getIndices().empty())
      return failure();
    Value view = binding.getInputs().front();
    auto viewType = dyn_cast<WeftType>(view.getType());
    if (!viewType || viewType.getKind() != WeftTypeKind::View ||
        viewType.getDims().size() != op.getIndices().size())
      return failure();

    auto loc = op.getLoc();
    auto vectorType = memberVectorType(type);
    auto width = type.getNumElements();
    Value offsets = native(rw, loc, op.getIndexVec());
    Value mask = native(rw, loc, op.getMask());

    // A Weft lookup from an admitted row forms a direct indexed snapshot
    // in the x86 exit. Lookup has no independent passthrough mask, so
    // partially active rows use guarded scalar accesses.
    auto stripCasts = [](Value value) {
      while (auto cast = value.getDefiningOp<UnrealizedConversionCastOp>()) {
        if (cast.getInputs().size() != 1)
          break;
        value = cast.getInputs().front();
      }
      return value;
    };
    Value maskScalar;
    Value maskProducer = stripCasts(mask);
    if (auto fill = maskProducer.getDefiningOp<TaskNewOp>())
      maskScalar = fill.getScalar();
    else if (auto fill = maskProducer.getDefiningOp<vector::BroadcastOp>())
      maskScalar = fill.getSource();
    auto active = maskScalar ? stripCasts(maskScalar).getDefiningOp<TaskConstOp>()
                             : TaskConstOp();
    auto all = active ? dyn_cast<IntegerAttr>(active.getValue()) : IntegerAttr();
    if (hardwareGather && all && all.getValue().isOne() &&
        viewType.getDims().back() > 0) {
      auto indexType = cast<WeftType>(offsets.getType());
      Value indices = binary(rw, loc, "add", offsets,
                             splat(rw, loc, indexType, op.getIndices().back()));
      auto unsignedIndex = IntegerType::get(rw.getContext(),
          indexType.getElementType().getIntOrFloatBitWidth(), IntegerType::Unsigned);
      auto unsignedType = WeftType::getValue(rw.getContext(), unsignedIndex,
                                             indexType.getDims(), indexType.getAxes());
      indices = rw.create<TaskCastOp>(loc, unsignedType, indices, "cast");
      auto rowType = WeftType::getValue(rw.getContext(), vectorType.getElementType(),
                                        viewType.getDims().take_back(),
                                        viewType.getAxes().take_back());
      Value row = slice(rw, loc, view, op.getIndices().drop_back(), true, rowType, true);
      Value result = rw.create<TaskLookupOp>(loc, vectorType, row, indices, "in_bounds");
      rw.replaceOp(op, castBetween(rw, loc, type, result));
      return success();
    }

    Value initial = native(rw, loc, op.getPassThru());
    Value lanes = iota(rw, loc, width);
    auto loop = rw.create<TaskForOp>(loc, TypeRange{vectorType},
        constant(rw, loc, 0), constant(rw, loc, width), constant(rw, loc, 1),
        ValueRange{initial});
    auto &body = loop.getBody().emplaceBlock();
    Value lane = body.addArgument(rw.getIndexType(), loc);
    Value carried = body.addArgument(vectorType, loc);
    rw.setInsertionPointToStart(&body);
    auto guard = rw.create<TaskIfOp>(loc, TypeRange{vectorType},
                                     extract(rw, loc, mask, lane));
    rw.setInsertionPointToStart(&guard.getThenRegion().emplaceBlock());
    Value offset = rw.create<TaskCastOp>(loc, rw.getIndexType(),
                                         extract(rw, loc, offsets, lane), "cast");
    SmallVector<Value> indices(op.getIndices());
    indices.back() = binary(rw, loc, "add", indices.back(), offset);
    Value loaded = slice(rw, loc, view, indices, false,
                         vectorType.getElementType(), true);
    Value isLane = compare(rw, loc, "eq", lanes,
                           splat(rw, loc, cast<WeftType>(lanes.getType()), lane));
    Value result = rw.create<TaskSelectOp>(loc, vectorType, isLane,
        splat(rw, loc, vectorType, loaded), carried);
    rw.create<TaskYieldOp>(loc, result);
    rw.setInsertionPointToStart(&guard.getElseRegion().emplaceBlock());
    rw.create<TaskYieldOp>(loc, carried);
    rw.setInsertionPointToEnd(&body);
    rw.create<TaskYieldOp>(loc, guard.getResults());
    rw.setInsertionPoint(op);
    rw.replaceOp(op, castBetween(rw, loc, type, loop.getResult(0)));
    return success();
  }

  bool hardwareGather;
};

struct Reduction : OpRewritePattern<vector::ReductionOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::ReductionOp op, PatternRewriter &rw) const override {
    auto loc = op.getLoc();
    auto type = op.getType();
    auto kind = op.getKind();
    using Kind = vector::CombiningKind;
    StringRef operation;
    switch (kind) {
    case Kind::ADD: operation = "add"; break;
    case Kind::MUL: operation = "mul"; break;
    case Kind::MINIMUMF: operation = "minimum"; break;
    case Kind::MAXIMUMF: operation = "maximum"; break;
    case Kind::MINNUMF: case Kind::MINSI: case Kind::MINUI: operation = "min"; break;
    case Kind::MAXNUMF: case Kind::MAXSI: case Kind::MAXUI: operation = "max"; break;
    case Kind::AND: operation = "and"; break;
    case Kind::OR: operation = "or"; break;
    case Kind::XOR: operation = "xor"; break;
    default: return failure();
    }
    Value input = native(rw, loc, op.getVector());
    Value accum = op.getAcc() ? native(rw, loc, op.getAcc()) : Value();
    if (kind == Kind::MINUI || kind == Kind::MAXUI) {
      type = IntegerType::get(rw.getContext(), type.getIntOrFloatBitWidth(), IntegerType::Unsigned);
      auto source = cast<WeftType>(input.getType());
      auto unsignedType = WeftType::getValue(rw.getContext(), type, source.getDims(), source.getAxes());
      input = rw.create<TaskCastOp>(loc, unsignedType, input, "cast");
      if (accum)
        accum = rw.create<TaskCastOp>(loc, type, accum, "cast");
    }
    if (kind == Kind::MUL) {
      auto shape = cast<WeftType>(input.getType()).getDims();
      for (int64_t i = 0; i < shape.front(); ++i) {
        Value element = extract(rw, loc, input, constant(rw, loc, i));
        accum = accum ? binary(rw, loc, operation, accum, element, op.getFastmathAttr())
                      : element;
      }
    } else {
      Value reduced = rw.create<TaskReduceOp>(loc, type, input, operation, 0);
      accum = accum ? binary(rw, loc, operation, accum, reduced, op.getFastmathAttr())
                    : reduced;
    }
    if (type != op.getType())
      accum = rw.create<TaskCastOp>(loc, op.getType(), accum, "cast");
    rw.replaceOp(op, castBetween(rw, loc, op.getType(), accum));
    return success();
  }
};

struct MemberExtract : OpRewritePattern<vector::ExtractOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::ExtractOp op,
                                PatternRewriter &rw) const override {
    if (op.getSourceVectorType().getRank() != 1 || op.getStaticPosition().size() != 1)
      return failure();
    auto loc = op.getLoc();
    Value position = op.getDynamicPosition().empty()
                         ? constant(rw, loc, op.getStaticPosition().front())
                         : op.getDynamicPosition().front();
    rw.replaceOp(op, extract(rw, loc, native(rw, loc, op.getVector()), position));
    return success();
  }
};

struct MemberFromElements : OpRewritePattern<vector::FromElementsOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::FromElementsOp op,
                                PatternRewriter &rw) const override {
    auto type = op.getType();
    if (type.isScalable() || type.getRank() != 1 || op.getElements().empty())
      return failure();
    auto loc = op.getLoc();
    auto vectorType = memberVectorType(type);
    int64_t width = type.getNumElements();
    Value lanes = iota(rw, loc, width);
    auto laneType = cast<WeftType>(lanes.getType());
    Value acc =
        splat(rw, loc, vectorType, native(rw, loc, op.getElements().front()));
    for (int64_t i = 1; i < width; ++i) {
      Value isLane = compare(
          rw, loc, "eq", lanes, splat(rw, loc, laneType, constant(rw, loc, i)));
      Value elem =
          splat(rw, loc, vectorType, native(rw, loc, op.getElements()[i]));
      acc = rw.create<TaskSelectOp>(loc, vectorType, isLane, elem, acc);
    }
    rw.replaceOp(op, castBetween(rw, loc, type, acc));
    return success();
  }
};

struct MemberShift : OpRewritePattern<vector::ShuffleOp> {
  MemberShift(MLIRContext *ctx) : OpRewritePattern(ctx, 2) {}
  LogicalResult matchAndRewrite(vector::ShuffleOp op,
                                PatternRewriter &rw) const override {
    auto type = op.getV1().getType();
    if (type.isScalable() || type.getRank() != 1 ||
        type != op.getV2().getType() || type != op.getType())
      return failure();
    int64_t width = type.getNumElements();
    auto mask = op.getMask();
    int64_t distance = llvm::count(mask, width);
    if (distance <= 0 || distance >= width ||
        !llvm::all_of(llvm::enumerate(mask), [&](auto entry) {
          int64_t i = entry.index();
          return entry.value() == (i < distance ? width : i - distance);
        }))
      return failure();
    Location loc = op.getLoc();
    auto vectorType = memberVectorType(type);
    Value lanes = iota(rw, loc, width);
    auto laneType = cast<WeftType>(lanes.getType());
    Value shift = splat(rw, loc, laneType, constant(rw, loc, distance));
    Value low = splat(rw, loc, laneType, constant(rw, loc, 0));
    Value index = binary(rw, loc, "max", binary(rw, loc, "sub", lanes, shift), low);
    auto unsignedIndex = IntegerType::get(rw.getContext(), 32, IntegerType::Unsigned);
    auto indexType = WeftType::getValue(rw.getContext(), unsignedIndex,
                                        vectorType.getDims(), vectorType.getAxes());
    index = rw.create<TaskCastOp>(loc, indexType, index, "cast");
    Value lookup = rw.create<TaskLookupOp>(
        loc, vectorType, native(rw, loc, op.getV1()), index, "in_bounds");
    Value before = compare(rw, loc, "lt", lanes, shift);
    Value pad = splat(rw, loc, vectorType,
                      extract(rw, loc, native(rw, loc, op.getV2()), constant(rw, loc, 0)));
    Value result = rw.create<TaskSelectOp>(loc, vectorType, before, pad, lookup);
    rw.replaceOp(op, castBetween(rw, loc, type, result));
    return success();
  }
};

struct ExchangeLaneBit : OpRewritePattern<vector::ShuffleOp> {
  ExchangeLaneBit(MLIRContext *ctx, int64_t registerBits)
      : OpRewritePattern(ctx, 2), registerBits(registerBits) {}
  LogicalResult matchAndRewrite(vector::ShuffleOp op,
                                PatternRewriter &rw) const override {
    auto type = op.getV1().getType();
    if (type.isScalable() || type.getRank() != 1 ||
        type != op.getV2().getType() || type != op.getType())
      return failure();
    int64_t width = type.getNumElements();
    auto mask = op.getMask();
    int64_t firstRight = llvm::find_if(mask, [&](int64_t i) { return i >= width; }) -
                         mask.begin();
    int64_t bit = firstRight == width ? mask.front() : firstRight;
    bool withinOne = op.getV1() == op.getV2() && firstRight == width;
    if (bit <= 0 || bit >= width || !llvm::isPowerOf2_64(bit) ||
        !llvm::isPowerOf2_64(width))
      return failure();
    int64_t inputBit = mask.front();
    if (!withinOne && inputBit != 0 && inputBit != bit)
      return failure();
    for (auto [i, index] : llvm::enumerate(mask)) {
      int64_t lane = i;
      int64_t expected = withinOne ? lane ^ bit
                                   : (lane & ~bit) + inputBit +
                                         ((lane & bit) ? width : 0);
      if (index != expected)
        return failure();
    }

    auto loc = op.getLoc();
    auto resultType = memberVectorType(type);
    Value lanes = iota(rw, loc, width);
    auto laneType = cast<WeftType>(lanes.getType());
    auto splatIndex = [&](int64_t n) -> Value {
      return splat(rw, loc, laneType, constant(rw, loc, n));
    };
    // PropagateRISCVLayouts requires equal SEW for register-table lookup.
    // Exchanging a bit in a power-of-two domain keeps all indices in range.
    unsigned bits = type.getElementType().isIntOrFloat() ? type.getElementTypeBitWidth() : 32;
    bool registerTable = bits >= 8 && width <= registerBits / bits &&
                         llvm::isUIntN(bits, width - 1);
    auto indexElement = IntegerType::get(rw.getContext(), registerTable ? bits : 32,
                                         IntegerType::Unsigned);
    auto indexType = WeftType::getValue(rw.getContext(), indexElement,
                                      resultType.getDims(), resultType.getAxes());
    Value index = withinOne
                      ? binary(rw, loc, "xor", lanes, splatIndex(bit))
                      : binary(rw, loc, "and", lanes, splatIndex(width - 1 - bit));
    if (!withinOne && inputBit)
      index = binary(rw, loc, "or", index, splatIndex(inputBit));
    index = rw.create<TaskCastOp>(loc, indexType, index, "cast");
    auto lookup = [&](Value from) -> Value {
      return rw.create<TaskLookupOp>(loc, resultType, native(rw, loc, from),
                                    index, "in_bounds");
    };
    Value result = lookup(op.getV1());
    if (!withinOne) {
      Value select = compare(rw, loc, "ne",
                            binary(rw, loc, "and", lanes, splatIndex(bit)),
                            splatIndex(0));
      result = rw.create<TaskSelectOp>(loc, resultType, select, lookup(op.getV2()),
                                       result);
    }
    rw.replaceOp(op, castBetween(rw, loc, type, result));
    return success();
  }
  int64_t registerBits;
};

// The native narrow outer product can do the widening transpose and consume
// it directly. Eliminate an explicit private pack only if this contraction
// is its sole reader and the complete store reaches it without interference.
struct FusePackedContraction : OpRewritePattern<vector::ContractionOp> {
  FusePackedContraction(MLIRContext *context, const compilerinfra::TargetProfile &p)
      : OpRewritePattern(context), profile(p) {}

  LogicalResult matchAndRewrite(vector::ContractionOp op,
                                PatternRewriter &rw) const override {
    if (!op->hasAttr("cpu.ordered_panel") || op->hasAttr("ci.implementation") ||
        op.getKind() != vector::CombiningKind::ADD)
      return failure();
    auto lhs = op.getLhs().getDefiningOp<arith::ExtFOp>();
    auto packed = op.getRhs().getDefiningOp<vector::ShapeCastOp>();
    auto read = packed ? packed.getSource().getDefiningOp<vector::TransferReadOp>()
                       : vector::TransferReadOp{};
    if (!lhs || !read || !packed.getResult().hasOneUse() ||
        !read.getResult().hasOneUse() || read.getMask() ||
        read.getVectorType().getRank() != 1 || !read.isDimInBounds(0) ||
        !read.getPermutationMap().isMinorIdentity() ||
        getConstantIntValue(read.getIndices().front()) != 0)
      return failure();
    Value buffer = read.getSource();
    auto *alloc = buffer.getDefiningOp();
    auto users = llvm::to_vector(buffer.getUsers());
    if (!alloc || alloc->getName().getStringRef() != "cpu.local_buffer" ||
        users.size() != 2)
      return failure();
    auto write = dyn_cast<vector::TransferWriteOp>(users[0] == read ? users[1] : users[0]);
    if (!write || write.getSource() != buffer || write.getMask() ||
        write.getVectorType() != read.getVectorType() || !write.isDimInBounds(0) ||
        write.getPermutationMap() != read.getPermutationMap() ||
        getConstantIntValue(write.getIndices().front()) != 0 ||
        write->getBlock() != read->getBlock() || !write->isBeforeInBlock(read))
      return failure();
    for (auto *between = write->getNextNode(); between != read; between = between->getNextNode())
      if (!isMemoryEffectFree(between))
        return failure();
    auto linear = write.getVector().getDefiningOp<vector::ShapeCastOp>();
    auto transpose = linear ? linear.getSource().getDefiningOp<vector::TransposeOp>()
                            : vector::TransposeOp{};
    auto rhs = transpose ? transpose.getVector().getDefiningOp<arith::ExtFOp>()
                         : arith::ExtFOp{};
    if (!rhs || transpose.getPermutation() != ArrayRef<int64_t>{1, 0} ||
        transpose.getType() != packed.getType())
      return failure();
    auto left = dyn_cast<VectorType>(lhs.getIn().getType());
    auto right = dyn_cast<VectorType>(rhs.getIn().getType());
    if (!left || !right || left.getRank() != 2 || right.getRank() != 2 ||
        left.getElementType() != right.getElementType() ||
        !(left.getElementType().isF16() ||
          (left.getElementType().isBF16() && intentdsl::kir::permitsBf16Dot(op))) ||
        !supportsNativeSimdPanel(profile, left.getDimSize(0), right.getDimSize(0),
                                 left.getDimSize(1)))
      return failure();
    auto m = rw.getAffineDimExpr(0), n = rw.getAffineDimExpr(1), k = rw.getAffineDimExpr(2);
    auto map = [&](ArrayRef<AffineExpr> dims) {
      return AffineMap::get(3, 0, dims, rw.getContext());
    };
    if (op.getIndexingMapsArray() !=
        SmallVector<AffineMap>{map({m, k}), map({k, n}), map({m, n})})
      return failure();

    auto narrow = rw.create<vector::ContractionOp>(
        op.getLoc(), op.getType(), lhs.getIn(), rhs.getIn(), op.getAcc(),
        rw.getAffineMapArrayAttr({map({m, k}), map({n, k}), map({m, n})}),
        op.getIteratorTypes());
    narrow->setAttr("cpu.ordered_panel", rw.getUnitAttr());
    narrow->setAttr("cpu.output_vectorized", rw.getUnitAttr());
    if (auto fastmath = op->getAttr("fastmath"))
      narrow->setAttr("fastmath", fastmath);
    rw.replaceOp(op, narrow.getResult());
    rw.eraseOp(packed);
    rw.eraseOp(read);
    rw.eraseOp(write);
    for (Operation *def : {linear.getOperation(), transpose.getOperation(),
                           rhs.getOperation(), lhs.getOperation(), alloc})
      if (def->use_empty())
        rw.eraseOp(def);
    return success();
  }

  const compilerinfra::TargetProfile &profile;
};

struct ValueContraction : OpRewritePattern<vector::ContractionOp> {
  ValueContraction(MLIRContext *ctx, const compilerinfra::TargetProfile &profile,
                   bool brgemm)
      : OpRewritePattern(ctx, brgemm ? 2 : 1), profile(profile), brgemm(brgemm) {}

  LogicalResult matchAndRewrite(vector::ContractionOp op,
                                PatternRewriter &rw) const override {
    auto maps = op.getIndexingMapsArray();
    auto m = getAffineDimExpr(0, op.getContext());
    auto n = getAffineDimExpr(1, op.getContext());
    auto k = getAffineDimExpr(2, op.getContext());
    auto map = [&](ArrayRef<AffineExpr> dims) {
      return AffineMap::get(3, 0, dims, op.getContext());
    };
    if (op.getKind() != vector::CombiningKind::ADD || maps.size() != 3 ||
        maps[0] != map({m, k}) || maps[2] != map({m, n}) ||
        (maps[1] != map({k, n}) && maps[1] != map({n, k})))
      return failure();
    unsigned rk = maps[1] == map({k, n}) ? 0 : 1;
    auto bound = [](Value v) -> Value {
      auto cast = v.getDefiningOp<UnrealizedConversionCastOp>();
      if (cast && cast.getInputs().size() == 1 &&
          isa<WeftType>(cast.getInputs().front().getType()))
        return cast.getInputs().front();
      return {};
    };
    Value lhs = bound(op.getLhs()), rhs = bound(op.getRhs()), acc = bound(op.getAcc());
    if (!lhs || !rhs || !acc)
      return failure();
    bool explicitPanel = op->hasAttr("cpu.ordered_panel");
    auto left = cast<WeftType>(lhs.getType()), right = cast<WeftType>(rhs.getType());
    auto result = cast<WeftType>(acc.getType());
    if (left.getAxes().size() != 2 || right.getAxes().size() != 2 ||
        result.getAxes().size() != 2 ||
        (!explicitPanel && (left.getAxes()[1] != right.getAxes()[rk] ||
                           left.getAxes()[0] != result.getAxes()[0] ||
                           right.getAxes()[1 - rk] != result.getAxes()[1])))
      return failure();
    if (op->hasAttr("weft.outer_product") || op->hasAttr("cpu.output_vectorized")) {
      // DenseOuterProduct packs a transposed FP16/BF16 right-hand strip into
      // FP32 once, then reuses it across the owner rows.
      auto element = left.getElementType();
      bool packedValue = rk == 0 && element.isF32() &&
                         rhs.getDefiningOp<TaskPtrLoadOp>();
      if (brgemm || !result.getElementType().isF32() ||
          element != right.getElementType() ||
          !(element.isBF16() || element.isF16() || packedValue) ||
          !supportsNativeSimdPanel(profile, left.getDims()[0], result.getDims()[1],
                                  left.getDims()[1]))
        return failure();
    }
    StringRef engine = "vector";
    StringAttr implementation = rw.getStringAttr("exits/weft::weft-simd-fma");
    bool matrixBF16 = false;
    if (brgemm) {
      auto selected = op->getAttrOfType<StringAttr>("ci.implementation");
      auto elt = left.getElementType();
      matrixBF16 = selected && selected.getValue() == "exits/weft::weft-amx-bf16";
      if (!selected || right.getElementType() != elt ||
          !result.getElementType().isF32() || left.getDims()[0] < 8 ||
          left.getDims()[1] < 2 || left.getDims()[1] % 2 ||
          (elt.isBF16() ? !matrixBF16 && selected != "exits/weft::onednn-brgemm-bf16"
                        : !elt.isF16() || selected != "exits/weft::onednn-brgemm-f16"))
        return rw.notifyMatchFailure(op, "BRGEMM requires an aligned BF16 or F16 strip");
      if (auto err = profile.checkImplementation(selected.getValue())) {
        llvm::consumeError(std::move(err));
        return rw.notifyMatchFailure(op, "BRGEMM engine is unavailable");
      }
      implementation = selected;
      engine = matrixBF16 ? "auto" : selected.getValue().split("::").second;
    }
    auto loc = op.getLoc();
    if (explicitPanel) {
      auto panelAxes = op->getAttrOfType<DenseI64ArrayAttr>("weft_host.panel_axes");
      if (panelAxes && panelAxes.size() != 3)
        return failure();
      int64_t row = panelAxes ? panelAxes[0] : 1;
      int64_t col = panelAxes ? panelAxes[1] : 2;
      int64_t red = panelAxes ? panelAxes[2] : 3;
      auto axisCast = [&](Value value, WeftType type, ArrayRef<int64_t> axes) {
        while (auto reshape = value.getDefiningOp<TaskReshapeOp>()) {
          Value input = reshape.getInput();
          auto source = cast<WeftType>(input.getType());
          if (source.getDims() != type.getDims() ||
              reshape.getOrder() != source.getAxes())
            break;
          if (source.getAxes() == axes)
            return input;
          value = input;
          type = source;
        }
        auto desired = WeftType::getValue(rw.getContext(), type.getElementType(),
                                          type.getDims(), axes);
        return relabel(rw, loc, desired, value, type.getAxes());
      };
      lhs = axisCast(lhs, left, {row, red});
      rhs = rk == 0 ? axisCast(rhs, right, {red, col}) : axisCast(rhs, right, {col, red});
      acc = axisCast(acc, result, {row, col});
      left = cast<WeftType>(lhs.getType());
      result = cast<WeftType>(acc.getType());
    }
    auto product = rw.create<TaskContractOp>(
        loc, result, ValueRange{lhs, rhs}, "outer_contract",
        ArrayRef<int64_t>{left.getAxes()[1]}, result.getElementType(), engine,
        brgemm && left.getElementType().isBF16());
    product->setAttr("ci.implementation", implementation);
    Value sum = binary(rw, loc, "add", acc, product,
                       op->getAttrOfType<arith::FastMathFlagsAttr>("fastmath"));
    rw.replaceOp(op, castBetween(rw, loc, op.getType(), sum));
    return success();
  }

  const compilerinfra::TargetProfile &profile;
  bool brgemm;
};
} // namespace

LogicalResult fuseWeftPackedContractions(Operation &space,
                                         const compilerinfra::TargetProfile &profile) {
  SmallVector<Operation *> contractions;
  space.walk([&](vector::ContractionOp op) { contractions.push_back(op); });
  RewritePatternSet patterns(space.getContext());
  patterns.add<FusePackedContraction>(space.getContext(), profile);
  GreedyRewriteConfig config;
  config.strictMode = GreedyRewriteStrictness::ExistingOps;
  config.fold = false;
  config.cseConstants = false;
  return applyOpPatternsGreedily(contractions, std::move(patterns), config);
}

LogicalResult realizeOrderedContractions(Operation &kernel,
                                         const compilerinfra::TargetProfile &profile) {
  SmallVector<Operation *> stripOps;
  SmallVector<Operation *> panels;
  kernel.walk([&](vector::ContractionOp contract) {
    for (Value operand : contract->getOperands())
      if (auto bridge = operand.getDefiningOp<UnrealizedConversionCastOp>())
        stripOps.push_back(bridge);
    stripOps.push_back(contract);
    llvm::append_range(stripOps, contract->getUsers());
  });
  kernel.walk([&](Operation *op) {
    if (isa<vector::TransferReadOp, vector::ShapeCastOp, vector::TransposeOp,
            vector::ExtractOp, vector::InsertOp,
            vector::BroadcastOp, UnrealizedConversionCastOp>(op) ||
        (isa<arith::ConstantOp>(op) && isa<VectorType>(op->getResult(0).getType())))
      panels.push_back(op);
  });
  RewritePatternSet patterns(kernel.getContext());
  patterns.add<ValueContraction>(kernel.getContext(), profile, true);
  patterns.add<ValueContraction>(kernel.getContext(), profile, false);
  patterns.add<Reconcile>(kernel.getContext());
  GreedyRewriteConfig config;
  config.strictMode = GreedyRewriteStrictness::ExistingAndNewOps;
  config.fold = false;
  config.cseConstants = false;
  if (llvm::any_of(stripOps, [](Operation *op) { return op->hasAttr("cpu.ordered_panel"); })) {
    patterns.add<PanelRead, PanelShapeCast, PanelTranspose, PanelConstant, PanelExtract,
                 PanelInsert, Broadcast, PanelBridge>(kernel.getContext());
    for (Operation *op : panels)
      stripOps.push_back(op);
  }
  if (!stripOps.empty() &&
      failed(applyOpPatternsGreedily(stripOps, std::move(patterns), config)))
    return failure();
  // Native panels reuse the original ABI axes. Drop the intermediate
  // relabels so the subsequent packed-view check sees the actual users.
  SmallVector<TaskReshapeOp> relabels;
  kernel.walk([&](TaskReshapeOp op) { relabels.push_back(op); });
  for (auto op : llvm::reverse(relabels))
    if (op->use_empty())
      op.erase();
  SmallVector<Operation *> outerOps;
  kernel.walk([&](vector::ContractionOp contract) {
    if (contract->hasAttr("weft.outer_product") || contract->hasAttr("cpu.output_vectorized"))
      outerOps.push_back(contract);
  });
  if (outerOps.empty())
    return success();

  RewritePatternSet lowering(kernel.getContext());
  if (auto *machine = profile.services.get<intentdsl::cpu::RowMachine>())
    intentdsl::cpu::populateNativeVectorUnroll(lowering, machine->vectorBits);
  vector::populateVectorContractLoweringPatterns(
      lowering, vector::VectorTransformsOptions().setVectorTransformsOptions(
                    vector::VectorContractLowering::OuterProduct),
      /*benefit=*/1, /*disableOuterProductLowering=*/true);
  if (failed(applyOpPatternsGreedily(outerOps, std::move(lowering), config)))
    return failure();

  // Keep the panel transpose as one permutation. Folding scalar extracts
  // through it first would lose the shared rearrangement of the loaded panel.
  SmallVector<Operation *> transposes;
  kernel.walk([&](vector::TransposeOp op) {
    transposes.push_back(op);
  });
  RewritePatternSet transpose(kernel.getContext());
  transpose.add<PanelTranspose>(kernel.getContext());
  if (failed(applyOpPatternsGreedily(transposes, std::move(transpose), config)))
    return failure();
  SmallVector<Operation *> products;
  kernel.walk([&](vector::OuterProductOp op) {
    products.push_back(op);
  });
  RewritePatternSet expand(kernel.getContext());
  vector::populateVectorOuterProductLoweringPatterns(expand);
  config.fold = true;
  if (failed(applyOpPatternsGreedily(products, std::move(expand), config)))
    return failure();

  SmallVector<Operation *> slices;
  kernel.walk([&](Operation *op) {
    if (isa<vector::ExtractStridedSliceOp, vector::InsertStridedSliceOp>(op))
      slices.push_back(op);
  });
  if (!slices.empty()) {
    RewritePatternSet simplify(kernel.getContext());
    simplify.add<ExtractWholePanelRow, InsertWholePanelRow>(kernel.getContext());
    vector::populateVectorInsertExtractStridedSliceTransforms(simplify);
    if (failed(applyOpPatternsGreedily(slices, std::move(simplify), config)))
      return failure();
  }

  SmallVector<Operation *> expanded;
  kernel.walk([&](Operation *op) {
    if (isa<vector::TransposeOp, vector::ExtractOp, vector::InsertOp, vector::ShuffleOp,
            vector::FMAOp, vector::BroadcastOp, UnrealizedConversionCastOp>(op) ||
        (isa<arith::ConstantOp, arith::ExtFOp>(op) &&
         isa<VectorType>(op->getResult(0).getType())))
      expanded.push_back(op);
  });
  RewritePatternSet conversion(kernel.getContext());
  conversion.add<PanelExtract, PanelInsert, PanelConstant,
                 PanelExtend, PanelFMA, PanelBridge, PanelShuffle, Broadcast, Reconcile>(
      kernel.getContext());
  config.fold = false;
  if (failed(applyOpPatternsGreedily(expanded, std::move(conversion), config)))
    return failure();
  return kernel.walk([](Operation *op) {
    if (op->getName().getDialectNamespace() != "vector" ||
        isa<vector::TransferReadOp, vector::TransferWriteOp, vector::ReductionOp,
            vector::GatherOp, vector::CreateMaskOp, vector::StepOp>(op))
      return WalkResult::advance();
    op->emitError("cannot legalize expanded panel operation");
    return WalkResult::interrupt();
  }).wasInterrupted() ? failure() : success();
}

template<class Op>
struct MatrixMemory : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;
  LogicalResult matchAndRewrite(Op op, typename Op::Adaptor args,
                                ConversionPatternRewriter &rw) const override {
    constexpr bool scalar = std::is_same_v<Op, memref::LoadOp> || std::is_same_v<Op, memref::StoreOp>;
    constexpr bool read = std::is_same_v<Op, memref::LoadOp> || std::is_same_v<Op, vector::TransferReadOp>;
    Value source;
    if constexpr (scalar) source = args.getMemref();
    else source = args.getSource();
    auto view = dyn_cast<WeftType>(source.getType());
    if (!view || view.getKind() != WeftTypeKind::View)
      return failure();
    ValueRange indices = args.getIndices();
    if constexpr (!scalar) {
      if (op.getMask() || op.getVectorType().getRank() != 1 || !op.isDimInBounds(0) ||
          !op.getPermutationMap().isMinorIdentity() || !matchPattern(op.getIndices().back(), m_Zero()) ||
          op.getVectorType().getDimSize(0) != view.getDims().back())
        return rw.notifyMatchFailure(op, "transfer does not span the bound panel row");
      indices = indices.drop_back();
    }
    Type result = view.getElementType();
    if constexpr (!scalar)
      result = WeftType::getValue(rw.getContext(), result, view.getDims().take_back(), view.getAxes().take_back());
    Value part = slice(rw, op.getLoc(), source, indices, !scalar, result, read);
    if constexpr (read)
      rw.replaceOp(op, part);
    else
      rw.template replaceOpWithNewOp<TaskCommitOp>(op, args.getOperands().front(), part);
    return success();
  }
};
void populateMatrixMemory(RewritePatternSet &patterns) {
  patterns.add<MatrixMemory<memref::LoadOp>, MatrixMemory<memref::StoreOp>,
               MatrixMemory<vector::TransferReadOp>, MatrixMemory<vector::TransferWriteOp>>(patterns.getContext());
}

void registerVectorPatterns(compilerinfra::Unit &unit, compilerinfra::DialectGate &gate) {
  gate.illegalDialects.insert(vector::VectorDialect::getDialectNamespace().str());
  gate.illegalOps.insert(UnrealizedConversionCastOp::getOperationName().str());
  std::vector<std::string> memory{
      memref::LoadOp::getOperationName().str(), memref::StoreOp::getOperationName().str(),
      "cpu.owner_atomic"};
  gate.illegalOps.insert(memory.begin(), memory.end());
  compilerinfra::PatternContribution scalarMemoryPattern;
  scalarMemoryPattern.name = "scalar-memory";
  scalarMemoryPattern.at = "weft@realized";
  scalarMemoryPattern.kind = compilerinfra::PatternKind::Rewrite;
  scalarMemoryPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const compilerinfra::TargetProfile &) {
        patterns.add<ScalarAccess<memref::LoadOp>, ScalarAccess<memref::StoreOp>,
                     ScalarAtomic>(patterns.getContext());
      };
  scalarMemoryPattern.dependentDialects =
      [](DialectRegistry &r) { r.insert<WeftHostDialect, memref::MemRefDialect>(); };
  unit.patterns.push_back({std::move(scalarMemoryPattern), COMPILERINFRA_SOURCE});
  gate.dynamicOps.emplace(TaskSliceOp::getOperationName().str(),
                          [](Operation *op, const compilerinfra::TargetProfile &) {
                            return !op->hasAttr("weft_host.in_bounds");
                          });
  compilerinfra::PatternContribution provenSliceBoundsPattern;
  provenSliceBoundsPattern.name = "proven-slice-bounds";
  provenSliceBoundsPattern.at = "weft@realized";
  provenSliceBoundsPattern.kind = compilerinfra::PatternKind::Conversion;
  provenSliceBoundsPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *types,
         const compilerinfra::TargetProfile &) {
        patterns.add<AssumeSliceBounds>(*types, patterns.getContext());
      };
  provenSliceBoundsPattern.dependentDialects =
      [](DialectRegistry &r) { r.insert<WeftHostDialect>(); };
  unit.patterns.push_back({std::move(provenSliceBoundsPattern), COMPILERINFRA_SOURCE});
  for (bool brgemm : {true, false}) {
    compilerinfra::PatternContribution valueContractionPattern;
    valueContractionPattern.name =
        brgemm ? "value-contraction-brgemm" : "value-contraction-vector";
    valueContractionPattern.at = "weft@realized";
    valueContractionPattern.kind = compilerinfra::PatternKind::Rewrite;
    valueContractionPattern.populate =
        [brgemm](RewritePatternSet &patterns, TypeConverter *,
                 const compilerinfra::TargetProfile &profile) {
          patterns.add<InWeftProgram<vector::ContractionOp, ValueContraction>>(
              patterns.getContext(), profile, brgemm);
        };
    valueContractionPattern.dependentDialects =
        [](DialectRegistry &r) { r.insert<WeftHostDialect, vector::VectorDialect>(); };
    unit.patterns.push_back({std::move(valueContractionPattern), COMPILERINFRA_SOURCE});
  }
  compilerinfra::PatternContribution memberVectorsPattern;
  memberVectorsPattern.name = "member-vectors";
  memberVectorsPattern.at = "weft@realized";
  memberVectorsPattern.kind = compilerinfra::PatternKind::Rewrite;
  memberVectorsPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const compilerinfra::TargetProfile &profile) {
        patterns.add<
            InWeftProgram<vector::TransferReadOp, Transfer<vector::TransferReadOp>>,
            InWeftProgram<vector::TransferWriteOp, Transfer<vector::TransferWriteOp>>,
            InWeftProgram<vector::BroadcastOp, Broadcast>,
            InWeftProgram<vector::FMAOp, PanelFMA>,
            InWeftProgram<arith::ConstantOp, PanelConstant>,
            InWeftProgram<vector::StepOp, Step>,
            InWeftProgram<vector::CreateMaskOp, Mask>,
            InWeftProgram<vector::ReductionOp, Reduction>,
            InWeftProgram<vector::ShuffleOp, MemberShift>,
            InWeftProgram<vector::ShuffleOp, PanelShuffle>,
            InWeftProgram<vector::ExtractOp, MemberExtract>,
            InWeftProgram<vector::FromElementsOp, MemberFromElements>,
            InWeftProgram<UnrealizedConversionCastOp, Reconcile>>(
                patterns.getContext());
        auto *record = profile.services.get<RecordFields>();
        auto *machine = profile.services.get<intentdsl::cpu::RowMachine>();
        int64_t registerBits = record && record->grouped && machine
                                   ? machine->vectorBits * std::min<int64_t>(64, record->maxLmulEighths) / 8
                                   : 0;
        patterns.add<InWeftProgram<vector::ShuffleOp, ExchangeLaneBit>>(
            patterns.getContext(), registerBits);
        patterns.add<InWeftProgram<vector::GatherOp, Gather>>(
            patterns.getContext(), profile.features.count("avx2") ||
                                       profile.features.count("avx512f"));
      };
  memberVectorsPattern.dependentDialects =
      [](DialectRegistry &r) { r.insert<WeftHostDialect, vector::VectorDialect>(); };
  unit.patterns.push_back({std::move(memberVectorsPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
