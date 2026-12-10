#include "MatrixEpilogue.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::block {
namespace {
struct AddColumns : OpConversionPattern<iblock::MatrixAddColumns> {
  AddColumns(Tiles &tiles, const MatrixOutput &output)
      : OpConversionPattern(tiles.b.getContext()), tiles(tiles), output(output) {}

  LogicalResult matchAndRewrite(iblock::MatrixAddColumns op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    OpBuilder::InsertionGuard guard(tiles.b);
    tiles.b.setInsertionPoint(op);
    bool matrix = bool(output.column);
    auto bias = args.getBias();
    auto index = matrix ? output.column : output.row;
    auto mask = matrix ? output.validColumn : output.validRow;
    auto input = args.getInput();
    Value delta = tiles.read(bias, tiles.address(bias, index, {0}), mask);
    delta = tiles.like(delta, input.getType(), 1);
    if (tiles.elem(input.getType()).isInteger(32))
      rw.replaceOpWithNewOp<arith::AddIOp>(op, input, delta);
    else
      rw.replaceOpWithNewOp<arith::AddFOp>(op, input, delta);
    return success();
  }

  Tiles &tiles;
  const MatrixOutput &output;
};

struct ConvertMatrix : OpConversionPattern<iblock::MatrixConvertMatrix> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(iblock::MatrixConvertMatrix op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    auto v = args.getInput();
    auto from = cast<RankedTensorType>(v.getType());
    auto to = from.clone(getElementTypeOrSelf(op.getType()));
    if (from == to)
      rw.replaceOp(op, v);
    else if (from.getElementType().isInteger(32))
      rw.replaceOpWithNewOp<arith::SIToFPOp>(op, to, v);
    else if (to.getElementType().isInteger(32))
      rw.replaceOpWithNewOp<arith::FPToSIOp>(op, to, v);
    else if (from.getElementTypeBitWidth() < to.getElementTypeBitWidth())
      rw.replaceOpWithNewOp<arith::ExtFOp>(op, to, v);
    else {
      if (from.getElementTypeBitWidth() == to.getElementTypeBitWidth())
        v = rw.create<arith::ExtFOp>(op.getLoc(), from.clone(rw.getF32Type()), v);
      rw.replaceOpWithNewOp<arith::TruncFOp>(op, to, v);
    }
    return success();
  }
};

struct Publish : OpConversionPattern<iblock::MatrixPublish> {
  Publish(Tiles &tiles, MatrixAccess &access, const MatrixTarget &caps,
          const MatrixOutput &output)
      : OpConversionPattern(tiles.b.getContext()), tiles(tiles), access(access),
        caps(caps), output(output) {}

  LogicalResult matchAndRewrite(iblock::MatrixPublish op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    OpBuilder::InsertionGuard guard(tiles.b);
    tiles.b.setInsertionPoint(op);
    Value view = args.getOutput(), value = args.getValues();
    if (output.directTransfer && output.column &&
        writeMatrixTile(tiles, access, caps, view, value, output.prefix)) {
      rw.eraseOp(op);
      return success();
    }
    SmallVector<Value> indices(output.prefix.begin(), output.prefix.end());
    SmallVector<int64_t> projection(indices.size(), -1);
    auto row = output.row;
    if (output.routeWidth) {
      indices.push_back(rw.create<arith::DivUIOp>(op.getLoc(), row,
                                                 output.routeWidth));
      projection.push_back(0);
      row = rw.create<arith::RemUIOp>(op.getLoc(), row, output.routeWidth);
    }
    indices.push_back(row);
    projection.push_back(0);
    Value mask = output.validRow;
    if (output.column) {
      indices.push_back(output.column);
      projection.push_back(1);
      if (output.fullTile)
        mask = {};
      else {
        auto type = cast<RankedTensorType>(value.getType()).clone(rw.getI1Type());
        mask = rw.create<arith::AndIOp>(
            op.getLoc(), tiles.like(output.validRow, type, 0),
            tiles.like(output.validColumn, type, 1));
      }
    }
    tiles.write(view, tiles.address(view, indices, projection), value, mask);
    rw.eraseOp(op);
    return success();
  }

  Tiles &tiles;
  MatrixAccess &access;
  const MatrixTarget &caps;
  const MatrixOutput &output;
};
} // namespace

LogicalResult lowerMatrixEpilogue(Tiles &tiles, MatrixAccess &access,
                                 const MatrixTarget &caps, Value accumulator,
                                 const MatrixOutput &output) {
  auto *ctx = tiles.b.getContext();
  IRMapping values;
  values.map(access.fold.getResult(0), accumulator);
  SmallVector<Operation *> epilogue;
  for (Operation *op = access.fold.getNextNode(); op; op = op->getNextNode())
    if (!op->hasTrait<OpTrait::IsTerminator>())
      epilogue.push_back(tiles.b.clone(*op, values));
  ConversionTarget target(*ctx);
  target.addIllegalOp<iblock::MatrixAddColumns, iblock::MatrixConvertMatrix,
                      iblock::MatrixPublish>();
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
  RewritePatternSet patterns(ctx);
  patterns.add<AddColumns>(tiles, output);
  patterns.add<ConvertMatrix>(ctx);
  patterns.add<Publish>(tiles, access, caps, output);
  return applyPartialConversion(epilogue, target, std::move(patterns));
}
} // namespace intentdsl::block
