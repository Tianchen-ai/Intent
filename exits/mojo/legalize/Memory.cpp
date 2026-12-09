#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerCodegen.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Transforms/DialectConversion.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
using namespace intentdsl::rowmojo;

namespace {
DenseI64ArrayAttr argumentLayout(Operation *op, Value base, StringRef name) {
  auto arg = dyn_cast<BlockArgument>(base);
  auto fn = op->getParentOfType<func::FuncOp>();
  if (!arg || !fn || arg.getArgNumber() >= fn.getNumArguments())
    return {};
  auto *owner = arg.getOwner()->getParentOp();
  if (owner != fn.getOperation() && !isa<MojoOwnerFn>(owner))
    return {};
  return fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), name);
}

Value address(Operation *op, Value base, ValueRange indices,
              ConversionPatternRewriter &rw) {
  auto strides = argumentLayout(op, base, "cpu.strides");
  if (!strides || strides.size() != indices.size())
    return {};
  auto offset = rw.create<MojoAddress>(
      op->getLoc(), base, indices, strides, rw.getI32IntegerAttr(64),
      DenseI64ArrayAttr(), DenseI64ArrayAttr(), DenseI64ArrayAttr());
  auto program = op->getParentOfType<MojoOrderedProgram>();
  if (program && program->hasAttr("mojo_row.narrow_addresses") &&
      intentdsl::cpu::canNarrowLinearAddress(*offset))
    offset.setIndexBits(32);
  return offset;
}

template <typename Op>
struct ScalarAccess : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;

  LogicalResult matchAndRewrite(Op op, typename Op::Adaptor a,
                                ConversionPatternRewriter &rw) const override {
    auto offset = address(op, a.getMemref(), a.getIndices(), rw);
    if (!offset)
      return rw.notifyMatchFailure(op, "host view has no matching ABI strides");
    if constexpr (std::is_same_v<Op, memref::LoadOp>)
      rw.replaceOpWithNewOp<MojoLoadScalar>(op, op.getType(), a.getMemref(), offset);
    else
      rw.replaceOpWithNewOp<MojoStoreScalar>(op, a.getMemref(), offset, a.getValue());
    return success();
  }
};

struct StaticDim : OpConversionPattern<memref::DimOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(memref::DimOp op, OpAdaptor a,
                                ConversionPatternRewriter &rw) const override {
    auto dim = op.getConstantIndex();
    auto shape = argumentLayout(op, a.getSource(), "cpu.shape");
    if (!dim || !shape || *dim < 0 || *dim >= shape.size())
      return rw.notifyMatchFailure(op, "dimension has no static ABI extent");
    rw.replaceOpWithNewOp<arith::ConstantIndexOp>(op, shape[*dim]);
    return success();
  }
};

struct AtomicAccess : ConversionPattern {
  AtomicAccess(const TypeConverter &types, MLIRContext *ctx)
      : ConversionPattern(types, "cpu.owner_atomic", 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                                ConversionPatternRewriter &rw) const override {
    intentdsl::cpu::OwnerAtomicAccess atomic(*op);
    Value base = operands.front();
    auto indices = operands.drop_front().take_front(atomic.indices.size());
    auto offset = address(op, base, indices, rw);
    if (!offset)
      return rw.notifyMatchFailure(op, "atomic view has no matching ABI strides");
    rw.replaceOpWithNewOp<MojoScalarAtomic>(
        op, rw.getI32Type(), base, offset, operands.take_back(atomic.data.size()),
        op->getAttrOfType<StringAttr>("kind"), cast<StringAttr>(atomic.ordering));
    return success();
  }
};

template <typename Op>
struct ScalarCast : OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;

  LogicalResult matchAndRewrite(Op op, typename Op::Adaptor a,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<MojoScalarCast>(op, op.getType(), a.getIn());
    return success();
  }
};
} // namespace

void registerMemoryPatterns(Unit &unit, DialectGate &gate) {
  std::vector<std::string> roots{
      memref::LoadOp::getOperationName().str(), memref::StoreOp::getOperationName().str(),
      memref::DimOp::getOperationName().str(), "cpu.owner_atomic",
      arith::SIToFPOp::getOperationName().str(), arith::FPToSIOp::getOperationName().str()};
  gate.illegalOps.insert(roots.begin(), roots.end());
  unit.patterns.push_back(
      {{"scalar-access-and-conversion", "mojo@realized", PatternKind::Conversion,
        std::move(roots),
        [](RewritePatternSet &patterns, TypeConverter *types, const TargetProfile &) {
          patterns.add<ScalarAccess<memref::LoadOp>, ScalarAccess<memref::StoreOp>,
                       StaticDim, AtomicAccess, ScalarCast<arith::SIToFPOp>,
                       ScalarCast<arith::FPToSIOp>>(*types, patterns.getContext());
        }, true, {},
        [](DialectRegistry &r) {
          r.insert<RowMojoDialect, arith::ArithDialect, memref::MemRefDialect>();
        }}, COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
