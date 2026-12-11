#include "Rows.h"
#include "intentdsl/exits/bangc/ir/Dialect.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/storage/dsa/Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
using namespace intentdsl::bangc_src;
using intentdsl::dsa::PanelContractOp;
using intentdsl::dsa::Int8PanelContractOp;

namespace {
struct WramPanelContract : OpConversionPattern<PanelContractOp> {
  WramPanelContract(TypeConverter &converter, MLIRContext *context,
                    const TargetProfile &profile)
      : OpConversionPattern(converter, context, 2), profile(profile) {}

  LogicalResult matchAndRewrite(PanelContractOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto *storage = profile.services.get<intentdsl::dsa::MatrixStorage>();
    if (!storage || op.getColumns() != storage->coreGrid.filterColumns)
      return b.notifyMatchFailure(op, "columns do not match the target WRAM bank");
    if (op.getPreserveSubnormals())
      return b.notifyMatchFailure(op, "requires a subnormal-preserving product");
    Type element = cast<MemRefType>(args.getLhs().getType()).getElementType();
    StringRef mode = element.isF16() ? "f16" : element.isBF16() ? "bf16" : "f32";
    auto impl = ("exits/bangc::wram-conv-" + mode).str();
    if (auto error = profile.checkImplementation(impl))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    const auto loc = op.getLoc();
    Value accumulate = args.getCarry();
    if (!accumulate)
      accumulate = b.create<arith::ConstantIntOp>(loc, op.getAccumulate(), 1);
    auto conv = b.create<WramConvOp>(
        loc, args.getOutput(), args.getLhs(), args.getFilter(), accumulate,
        op.getRowsAttr(), op.getColumnsAttr(), op.getDepthAttr());
    conv->setAttr("ci.implementation", b.getStringAttr(impl));
    if (auto mode = op->getAttr("denormal-fp-math"))
      conv->setAttr("denormal-fp-math", mode);
    bindPatternRuntimeSource(b, *op, profile, impl);
    if (op.getGuarded())
      conv->setAttr("bangc.guarded_bf16_window", b.getBoolAttr(true));
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

struct IeeePanelContract : OpConversionPattern<PanelContractOp> {
  IeeePanelContract(TypeConverter &converter, MLIRContext *context,
                    const TargetProfile &profile)
      : OpConversionPattern(converter, context, 2), profile(profile) {}

  LogicalResult matchAndRewrite(PanelContractOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    if (!op.getPreserveSubnormals())
      return failure();
    if (!cast<MemRefType>(args.getLhs().getType()).getElementType().isBF16() ||
        args.getCarry() || !op.getAccumulate())
      return b.notifyMatchFailure(op, "requires initialized BF16 product output");
    constexpr StringLiteral implementation = "exits/bangc::bf16-ieee-dot";
    if (auto error = profile.checkImplementation(implementation))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto index = [&](int64_t value) -> Value {
      return b.create<arith::ConstantIntOp>(op.getLoc(), value, 64);
    };
    Value rows = index(op.getRows()), columns = index(op.getColumns());
    Value depth = index(op.getDepth());
    auto dot = b.create<Bf16IeeeDotOp>(op.getLoc(), args.getOutput(), args.getLhs(),
                                      args.getRhs(), rows, columns, depth, depth, columns);
    dot->setAttr("ci.implementation", b.getStringAttr(implementation));
    bindPatternRuntimeSource(b, *op, profile, implementation);
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

struct ScalarPanelContract : OpConversionPattern<PanelContractOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(PanelContractOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    Location loc = op.getLoc();
    Type element = cast<MemRefType>(args.getLhs().getType()).getElementType();
    auto f32 = b.getF32Type();
    auto i64 = b.getI64Type();
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    Value rows = b.create<arith::ConstantIndexOp>(loc, op.getRows());
    Value columns = b.create<arith::ConstantIndexOp>(loc, op.getColumns());
    Value depth = b.create<arith::ConstantIndexOp>(loc, op.getDepth());
    Value clear;
    if (Value carry = args.getCarry()) {
      Value on = b.create<arith::ConstantIntOp>(loc, 1, 1);
      clear = b.create<arith::XOrIOp>(loc, carry, on);
    }
    auto linear = [&](OpBuilder &builder, Value i, Value stride, Value j) {
      Value base = builder.create<arith::MulIOp>(loc, i, stride);
      Value index = builder.create<arith::AddIOp>(loc, base, j);
      return builder.create<arith::IndexCastOp>(loc, i64, index).getResult();
    };
    auto load = [&](OpBuilder &builder, Value ptr, Value index) -> Value {
      Value raw = builder.create<LoadScalarOp>(loc, element, ptr, index);
      if (element.isF32())
        return raw;
      if (element.isF16())
        return builder.create<arith::ExtFOp>(loc, f32, raw);
      Value bits = builder.create<arith::BitcastOp>(loc, builder.getIntegerType(16),
                                                   raw);
      Value word = builder.create<arith::ExtUIOp>(loc, builder.getI32Type(), bits);
      Value shift = builder.create<arith::ConstantIntOp>(loc, 16, 32);
      Value shifted = builder.create<arith::ShLIOp>(loc, word, shift);
      return builder.create<arith::BitcastOp>(loc, f32, shifted);
    };
    auto loop = [&](OpBuilder &builder, Value end, auto body) {
      builder.create<scf::ForOp>(loc, zero, end, one, ValueRange{},
          [&](OpBuilder &nested, Location loc, Value iv, ValueRange) {
            body(nested, iv);
            nested.create<scf::YieldOp>(loc);
          });
    };
    loop(b, rows, [&](OpBuilder &rowBuilder, Value r) {
      loop(rowBuilder, columns, [&](OpBuilder &colBuilder, Value c) {
        Value out = linear(colBuilder, r, columns, c);
        auto clearOutput = [&](OpBuilder &at) {
          Value initial = at.create<arith::ConstantFloatOp>(
              loc, llvm::APFloat(0.0f), f32);
          at.create<StoreScalarOp>(loc, args.getOutput(), out, initial);
        };
        if (clear) {
          colBuilder.create<scf::IfOp>(loc, clear, [&](OpBuilder &at, Location) {
            clearOutput(at);
            at.create<scf::YieldOp>(loc);
          });
        } else if (!op.getAccumulate()) {
          clearOutput(colBuilder);
        }
        loop(colBuilder, depth, [&](OpBuilder &inner, Value k) {
          Value l = load(inner, args.getLhs(), linear(inner, r, depth, k));
          Value right = load(inner, args.getRhs(), linear(inner, c, depth, k));
          Value acc = inner.create<LoadScalarOp>(loc, f32, args.getOutput(), out);
          Value term = inner.create<arith::MulFOp>(loc, l, right);
          Value sum = inner.create<arith::AddFOp>(loc, acc, term);
          inner.create<StoreScalarOp>(loc, args.getOutput(), out, sum);
        });
      });
    });
    b.eraseOp(op);
    return success();
  }
};

struct WramInt8Product : OpConversionPattern<Int8PanelContractOp> {
  WramInt8Product(TypeConverter &converter, MLIRContext *context,
                  const TargetProfile &profile)
      : OpConversionPattern(converter, context, 2), profile(profile) {}

  LogicalResult matchAndRewrite(Int8PanelContractOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto *storage = profile.services.get<intentdsl::dsa::MatrixStorage>();
    // The largest absolute signed byte product is 2^14. A partial of up
    // to 1024 products therefore fits the f32 integer precision exactly.
    if (!storage || op.getColumns() != storage->coreGrid.filterColumns ||
        op.getDepth() > 1024)
      return b.notifyMatchFailure(op, "panel does not fit the exact WRAM integer product");
    constexpr StringLiteral impl = "exits/bangc::wram-conv-i8";
    if (auto error = profile.checkImplementation(impl))
      return b.notifyMatchFailure(op, llvm::toString(std::move(error)));
    auto conv = b.create<WramConvI8Op>(
        op.getLoc(),
        args.getOutput(), args.getPartial(), args.getLhs(), args.getFilter(),
        op.getRowsAttr(), op.getColumnsAttr(), op.getDepthAttr());
    conv->setAttr("ci.implementation", b.getStringAttr(impl));
    b.eraseOp(op);
    return success();
  }

private:
  const TargetProfile &profile;
};

struct ScalarInt8Product : OpConversionPattern<Int8PanelContractOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(Int8PanelContractOp op, OpAdaptor args,
                                ConversionPatternRewriter &b) const override {
    auto loc = op.getLoc();
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    Value rows = b.create<arith::ConstantIndexOp>(loc, op.getRows());
    Value cols = b.create<arith::ConstantIndexOp>(loc, op.getColumns());
    Value depth = b.create<arith::ConstantIndexOp>(loc, op.getDepth());
    auto loop = [&](OpBuilder &at, Value end, auto body) {
      at.create<scf::ForOp>(loc, zero, end, one, ValueRange{},
          [&](OpBuilder &inner, Location, Value i, ValueRange) {
            body(inner, i);
            inner.create<scf::YieldOp>(loc);
          });
    };
    auto offset = [&](OpBuilder &at, Value row, Value pitch, Value col) {
      Value first = at.create<arith::MulIOp>(loc, row, pitch);
      Value index = at.create<arith::AddIOp>(loc, first, col);
      return at.create<arith::IndexCastOp>(loc, at.getI64Type(), index).getResult();
    };
    auto load = [&](OpBuilder &at, Value buffer, Value index) {
      auto elem = cast<MemRefType>(buffer.getType()).getElementType();
      Value value = at.create<LoadScalarOp>(loc, elem, buffer, index);
      return at.create<arith::ExtSIOp>(loc, at.getI32Type(), value).getResult();
    };
    loop(b, rows, [&](OpBuilder &at, Value row) {
      loop(at, cols, [&](OpBuilder &at, Value col) {
        Value out = offset(at, row, cols, col);
        loop(at, depth, [&](OpBuilder &at, Value k) {
          Value left = load(at, args.getLhs(), offset(at, row, depth, k));
          Value right = load(at, args.getRhs(), offset(at, col, depth, k));
          Value sum = at.create<LoadScalarOp>(loc, at.getI32Type(), args.getOutput(), out);
          Value product = at.create<arith::MulIOp>(loc, left, right);
          Value next = at.create<arith::AddIOp>(loc, sum, product);
          at.create<StoreScalarOp>(loc, args.getOutput(), out, next);
        });
      });
    });
    b.eraseOp(op);
    return success();
  }
};
} // namespace

void panelContractPatterns(Unit &u, DialectGate &gate) {
  std::string root = PanelContractOp::getOperationName().str();
  std::string intRoot = Int8PanelContractOp::getOperationName().str();
  gate.illegalOps.insert(root);
  gate.illegalOps.insert(intRoot);
  compilerinfra::PatternContribution panelMatrixUnitPattern;
  panelMatrixUnitPattern.name = "panel-matrix-unit";
  panelMatrixUnitPattern.at = "bangc@callable";
  panelMatrixUnitPattern.kind = PatternKind::Conversion;
  panelMatrixUnitPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        patterns.add<WramPanelContract>(*converter, patterns.getContext(), profile);
        patterns.add<WramInt8Product>(*converter, patterns.getContext(), profile);
      };
  panelMatrixUnitPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect>();
      };
  u.patterns.push_back({std::move(panelMatrixUnitPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution panelScalarProductPattern;
  panelScalarProductPattern.name = "panel-scalar-product";
  panelScalarProductPattern.at = "bangc@callable";
  panelScalarProductPattern.kind = PatternKind::Conversion;
  panelScalarProductPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const TargetProfile &profile) {
        patterns.add<IeeePanelContract>(*converter, patterns.getContext(), profile);
        patterns.add<ScalarPanelContract, ScalarInt8Product>(*converter, patterns.getContext());
      };
  panelScalarProductPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<BangcSrcDialect, arith::ArithDialect, scf::SCFDialect>();
      };
  u.patterns.push_back({std::move(panelScalarProductPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
