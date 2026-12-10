#include "OwnerConversion.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/MappedProduct.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::block {
namespace {
template <class Op>
struct PanelConversion : OpConversionPattern<Op> {
  explicit PanelConversion(OwnerTiles &tiles)
      : OpConversionPattern<Op>(tiles.fn.getContext()), tiles(tiles) {}
  OwnerTiles &tiles;
};

struct PanelLiteral : PanelConversion<arith::ConstantOp> {
  using PanelConversion::PanelConversion;
  LogicalResult matchAndRewrite(arith::ConstantOp op, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    OpBuilder::InsertionGuard saved(tiles.b);
    tiles.b.setInsertionPoint(op);
    rw.replaceOp(op, tiles.constant(op));
    return success();
  }
};

struct PanelRead : PanelConversion<memref::LoadOp> {
  using PanelConversion::PanelConversion;
  LogicalResult matchAndRewrite(memref::LoadOp op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    OpBuilder::InsertionGuard saved(tiles.b);
    tiles.b.setInsertionPoint(op);
    SmallVector<int64_t> axes;
    for (Value index : args.getIndices())
      axes.push_back(isa<RankedTensorType>(index.getType()) ? 0 : -1);
    auto addr = tiles.address(args.getMemref(), args.getIndices(), axes);
    rw.replaceOp(op, tiles.read(args.getMemref(), addr));
    return success();
  }
};

struct PanelPoint : ConversionPattern {
  explicit PanelPoint(OwnerTiles &tiles)
      : ConversionPattern(MatchTraitOpTypeTag(),
                          TypeID::get<OpTrait::Elementwise>(), 1,
                          tiles.fn.getContext()),
        tiles(tiles) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> args,
                                ConversionPatternRewriter &rw) const override {
    if (op->getNumResults() != 1 || op->getNumRegions())
      return failure();
    OpBuilder::InsertionGuard saved(tiles.b);
    tiles.b.setInsertionPoint(op);
    RankedTensorType shape;
    for (Value arg : args)
      if (auto tensor = dyn_cast<RankedTensorType>(arg.getType())) {
        shape = tensor;
        break;
      }
    auto scalar = op->getResult(0).getType();
    if (scalar.isIndex())
      scalar = tiles.b.getI64Type();
    SmallVector<Value> inputs;
    for (Value arg : args)
      inputs.push_back(shape ? tiles.broadcast(
                                   arg, shape.clone(tiles.elem(arg.getType())))
                             : arg);
    auto value = buildTileElementwise(tiles, *op, inputs,
                                      shape ? Type(shape.clone(scalar)) : scalar);
    if (!shape && value.getDefiningOp()) {
      SmallVector<Value> folded;
      auto *replacement = value.getDefiningOp();
      if (replacement != op && succeeded(tiles.b.tryFold(replacement, folded)) &&
          folded.size() == 1) {
        value = folded.front();
        if (replacement->use_empty())
          replacement->erase();
      }
    }
    rw.replaceOp(op, value);
    return success();
  }

  OwnerTiles &tiles;
};

struct BroadcastPanel : PanelConversion<iblock::TileBroadcast> {
  using PanelConversion::PanelConversion;
  LogicalResult matchAndRewrite(iblock::TileBroadcast op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    OpBuilder::InsertionGuard saved(tiles.b);
    tiles.b.setInsertionPoint(op);
    rw.replaceOp(op, tiles.broadcast(args.getValue(), op.getExpanded().getType()));
    return success();
  }
};

FailureOr<Value> materializePanel(OwnerTiles &tiles, scf::ForOp source,
                                  Value root, Value owner, Value depth,
                                  unsigned side, int64_t rows, int64_t columns) {
  auto &b = tiles.b;
  auto loc = tiles.loc;
  auto &body = tiles.space.getRegion(0).front();
  auto flatten = [&](Value v, int axis) {
    return tiles.reshapeTile(
        tiles.broadcast(v, tiles.shaped({rows, columns}, tiles.elem(v.getType())),
                        axis),
        {rows * columns});
  };
  IRMapping map;
  map.map(body.getArgument(side), flatten(owner, side));
  map.map(source.getInductionVar(), flatten(depth, 1 - side));
  BackwardSliceOptions options;
  options.inclusive = true;
  options.omitBlockArguments = true;
  options.omitUsesFromAbove = false;
  options.filter = [&](Operation *op) {
    return op->getBlock() == source.getBody() || op->getBlock() == &body;
  };
  SetVector<Operation *> slice;
  getBackwardSlice(root, &slice, options);
  SmallVector<Operation *> work;
  for (Operation *op : slice)
    work.push_back(b.clone(*op, map));
  auto result = b.create<iblock::TileBroadcast>(
      loc, tiles.shaped({rows * columns}, root.getType()),
      map.lookupOrDefault(root), -1);
  work.push_back(result);
  Value panel = b.create<iblock::MatrixReshape>(
      loc, tiles.shaped({rows, columns}, root.getType()), result.getExpanded());

  DenseSet<Operation *> sourceOps(work.begin(), work.end());
  ConversionTarget target(*b.getContext());
  target.markUnknownOpDynamicallyLegal(
      [&](Operation *op) { return !sourceOps.contains(op); });
  RewritePatternSet patterns(b.getContext());
  patterns.add<PanelLiteral, PanelRead, PanelPoint, BroadcastPanel>(tiles);
  DenseSet<Operation *> unconverted;
  ConversionConfig config;
  config.unlegalizedOps = &unconverted;
  if (failed(applyPartialConversion(work, target, std::move(patterns), config)) ||
      !unconverted.empty())
    return failure();
  b.setInsertionPointAfter(panel.getDefiningOp());
  return panel;
}

LogicalResult placeProduct(OwnerTiles &t, DenseI64ArrayAttr tile,
                           MappedProduct product) {
  auto &b = t.b;
  auto loc = t.loc;
  int64_t bm = tile[0], bn = tile[1], bk = tile[2];
  auto columns = t.integer(product.n / bn);
  Value block = t.pid(0);
  Value row = t.stepped(b.create<arith::MulIOp>(
      loc, b.create<arith::DivUIOp>(loc, block, columns), t.integer(bm)), bm);
  Value col = t.stepped(b.create<arith::MulIOp>(
      loc, b.create<arith::RemUIOp>(loc, block, columns), t.integer(bn)), bn);
  Type type = t.shaped({bm, bn}, b.getF32Type());
  auto accum = b.create<scf::ForOp>(
      loc, t.integer(0), t.integer(product.k), t.integer(bk),
      ValueRange{t.broadcast(t.scalar(0), type)});
  accum->setAttr("block.runtime_range", b.getUnitAttr());
  b.setInsertionPointToStart(accum.getBody());
  Value depth = t.stepped(accum.getInductionVar(), bk);
  auto left = materializePanel(t, product.loop, product.left, row, depth, 0, bm, bk);
  auto right = materializePanel(t, product.loop, product.right, col, depth, 1, bk, bn);
  if (failed(left) || failed(right))
    return product.loop.emitOpError("could not convert a mapped matrix operand");
  b.create<scf::YieldOp>(
      loc, t.dot(*left, *right, false, accum.getRegionIterArgs()[0]));
  b.setInsertionPointAfter(accum);
  auto dst = product.store.getMemRef();
  auto value = t.castElement(accum.getResult(0),
                             cast<MemRefType>(dst.getType()).getElementType());
  t.write(dst, t.address(dst, {row, col}, {0, 1}), value);
  b.create<iblock::end>(loc);
  return success();
}

struct MaterializeProduct : OpRewritePattern<iblock::OrderedOwnerSpace> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(iblock::OrderedOwnerSpace op,
                                PatternRewriter &rw) const override {
    auto tile = op->getAttrOfType<DenseI64ArrayAttr>("block.product_tile");
    if (!tile)
      return failure();
    auto product = mappedProduct(op, nullptr);
    if (!product)
      return rw.notifyMatchFailure(op, "selected matrix product lost its access proof");
    OwnerTiles tiles(op->getParentOfType<func::FuncOp>(), *op, "", {});
    tiles.blockFragments = true;
    tiles.program->removeAttr("block.mapped_panel");
    if (failed(placeProduct(tiles, tile, *product))) {
      rw.eraseOp(tiles.program);
      return failure();
    }
    rw.eraseOp(op);
    return success();
  }
};
} // namespace

void registerMappedProduct(compilerinfra::Unit &unit) {
  using namespace compilerinfra;
  unit.patterns.push_back(
      {{"mapped-product", "block@normalized", PatternKind::Rewrite,
        {iblock::OrderedOwnerSpace::getOperationName().str()},
        [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &) {
          patterns.add<MaterializeProduct>(patterns.getContext());
        }, true, {},
        [](DialectRegistry &registry) {
          registry.insert<iblock::IblockDialect, arith::ArithDialect,
                          scf::SCFDialect>();
        }},
       COMPILERINFRA_SOURCE});
}
} // namespace intentdsl::block
