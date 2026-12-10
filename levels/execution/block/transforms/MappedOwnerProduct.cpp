#include "OwnerConversion.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/MappedProduct.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/algorithm/kir/Ops.h.inc"

namespace intentdsl::block {
std::pair<int64_t, int64_t> MappedProductShape::tile(int64_t owners) const {
  if (owners < 256 || owners > 8192 || !llvm::isPowerOf2_64(owners))
    return {};
  int64_t rows = int64_t{1} << (llvm::Log2_64(owners) / 2);
  int64_t cols = owners / rows;
  return m % rows || n % cols ? std::pair<int64_t, int64_t>{}
                             : std::pair{rows, cols};
}

namespace {
struct MappedProduct {
  MappedProductShape shape;
  scf::ForOp loop;
  Value left, right;
  memref::StoreOp store;
};

// Source operands must be projectable to [owner, depth]. Walk their SSA
// definitions and prove that each access reads a view disjoint from publication.
std::optional<unsigned> operandAxes(Value root, scf::ForOp loop, Block &owners,
                                    func::FuncOp fn, Value output,
                                    const CallFacts *facts) {
  DenseMap<Value, unsigned> known;
  known[owners.getArgument(0)] = 1;
  known[owners.getArgument(1)] = 2;
  known[loop.getInductionVar()] = 4;
  auto visit = [&](auto &&self, Value value) -> std::optional<unsigned> {
    if (auto it = known.find(value); it != known.end())
      return it->second;
    auto *op = value.getDefiningOp();
    if (value.getParentBlock() != loop.getBody() &&
        value.getParentBlock() != &owners)
      return 0;
    if (!op || !value.getType().isIntOrIndexOrFloat())
      return {};
    ValueRange inputs = op->getOperands();
    if (auto read = dyn_cast<memref::LoadOp>(op)) {
      auto view = dyn_cast<BlockArgument>(read.getMemRef());
      if (!view || view.getOwner() != &fn.front() ||
          !orderedViewsDisjoint(fn, facts, view, output))
        return {};
      inputs = read.getIndices();
    } else if (!isa<arith::ConstantOp>(op) &&
               !(op->hasTrait<OpTrait::Elementwise>() &&
                 !op->getNumRegions() && op->getNumResults() == 1 &&
                 isMemoryEffectFree(op))) {
      return {};
    }
    unsigned mask = 0;
    for (Value input : inputs) {
      auto axes = self(self, input);
      if (!axes)
        return {};
      mask |= *axes;
    }
    known[value] = mask;
    return mask;
  };
  return visit(visit, root);
}

std::optional<MappedProduct> analyzeMappedProduct(Operation &space,
                                                  const CallFacts *facts) {
  auto fn = space.getParentOfType<func::FuncOp>();
  if (!fn || fn->hasAttr("kir.strict_numerics") ||
      fn->getAttrOfType<StringAttr>("kir.normalization") == "source" ||
      fn->getAttrOfType<StringAttr>("kir.fp_contract") == "off")
    return {};
  auto &body = space.getRegion(0).front();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto stores = body.getOps<memref::StoreOp>();
  if (body.getNumArguments() != 2 || !axes ||
      axes.asArrayRef() != ArrayRef<int64_t>{0, 1} ||
      !llvm::hasSingleElement(stores))
    return {};
  auto store = *stores.begin();
  Value output = store.getMemRef(), result = store.getValue();
  if (output != space.getOperand(0) || output != space.getOperand(1) ||
      !llvm::equal(store.getIndices(), body.getArguments()))
    return {};
  if (result.getType().isF16() || result.getType().isBF16()) {
    if (auto truncate = result.getDefiningOp<arith::TruncFOp>()) {
      result = truncate.getIn();
    } else if (auto map = result.getDefiningOp<kir::Map>();
               map && map.getOpcode() == "cast" && !map->hasAttr("saturate") &&
               map->getNumOperands() == 1) {
      result = map->getOperand(0);
    }
  }
  auto loop = result.getDefiningOp<scf::ForOp>();
  if (!loop || loop->getBlock() != &body || !loop->hasAttr("block.native_product") ||
      loop.getNumResults() != 1 || !result.getType().isF32() ||
      !matchPattern(loop.getInitArgs()[0], m_PosZeroFloat()) ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1)
    return {};

  SmallVector<Operation *> combiners;
  Value term = matchReduction(loop.getRegionIterArgs(), 0, combiners);
  if (!term || combiners.size() != 1 || !isa<arith::AddFOp>(combiners.front()))
    return {};
  auto product = term.getDefiningOp<arith::MulFOp>();
  if (!product)
    return {};
  auto leftExt = product.getLhs().getDefiningOp<arith::ExtFOp>();
  auto rightExt = product.getRhs().getDefiningOp<arith::ExtFOp>();
  if (!leftExt || !rightExt)
    return {};
  Value left = leftExt.getIn(), right = rightExt.getIn();
  auto element = left.getType();
  if (!(element.isF16() || element.isBF16()) || right.getType() != element ||
      kir::requiresSourceDot(loop, element))
    return {};
  auto lhs = operandAxes(left, loop, body, fn, output, facts);
  auto rhs = operandAxes(right, loop, body, fn, output, facts);
  if (lhs == 6 && rhs == 5) {
    std::swap(left, right);
  } else if (lhs != 5 || rhs != 6) {
    return {};
  }

  // Replacing the owner region preserves its one publication. Read-only
  // siblings have no ordering effect once its operands are projected.
  for (Operation &op : body.without_terminator()) {
    if (&op == store.getOperation())
      continue;
    auto effects = getEffectsRecursively(&op);
    if (!effects || !llvm::all_of(*effects, [](const auto &effect) {
          return isa<MemoryEffects::Read>(effect.getEffect());
        }))
      return {};
  }
  auto m = orderedArgDim(fn, facts, output, 0);
  auto n = orderedArgDim(fn, facts, output, 1);
  auto k = orderedStaticLoopExtent(loop, fn, facts);
  if (!m || !n || !k || *m < 16 || *n < 32 || *k < 32 ||
      *m % 16 || *n % 32 || *k % 32)
    return {};
  return MappedProduct{{*m, *n, *k}, loop, left, right, store};
}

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
  auto columns = t.integer(product.shape.n / bn);
  Value block = t.pid(0);
  Value row = t.stepped(b.create<arith::MulIOp>(
      loc, b.create<arith::DivUIOp>(loc, block, columns), t.integer(bm)), bm);
  Value col = t.stepped(b.create<arith::MulIOp>(
      loc, b.create<arith::RemUIOp>(loc, block, columns), t.integer(bn)), bn);
  Type type = t.shaped({bm, bn}, b.getF32Type());
  auto accum = b.create<scf::ForOp>(
      loc, t.integer(0), t.integer(product.shape.k), t.integer(bk),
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
    auto product = analyzeMappedProduct(*op, nullptr);
    if (!product)
      return rw.notifyMatchFailure(op, "selected matrix product lost its access proof");
    auto width = op->getAttrOfType<IntegerAttr>("block.owner_tile");
    if (!width)
      return rw.notifyMatchFailure(op, "selected matrix product has no owner width");
    auto [rows, cols] = product->shape.tile(width.getInt());
    if (!rows || tile.asArrayRef() != ArrayRef<int64_t>{rows, cols, 32})
      return rw.notifyMatchFailure(op, "selected matrix product has invalid tile dimensions");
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

void planMappedProduct(Operation &space, const CallFacts *facts) {
  if (auto product = analyzeMappedProduct(space, facts)) {
    auto [m, n, k] = product->shape;
    space.setAttr("block.mapped_panel",
                  DenseI64ArrayAttr::get(space.getContext(), {m, n, k}));
  }
}

std::optional<MappedProductShape> mappedProductShape(Operation &space,
                                                     const CallFacts *facts) {
  if (auto shape = space.getAttrOfType<DenseI64ArrayAttr>("block.mapped_panel");
      shape && shape.size() == 3 && shape[0] > 0 && shape[1] > 0 && shape[2] > 0)
    return MappedProductShape{shape[0], shape[1], shape[2]};
  // Resumed owner decisions can carry the marker from an older compiler.
  if (space.hasAttrOfType<UnitAttr>("block.mapped_panel"))
    if (auto product = analyzeMappedProduct(space, facts))
      return product->shape;
  return {};
}

void registerMappedProduct(compilerinfra::Unit &unit) {
  using namespace compilerinfra;
  compilerinfra::PatternContribution mappedProductPattern;
  mappedProductPattern.name = "mapped-product";
  mappedProductPattern.at = "block@normalized";
  mappedProductPattern.kind = PatternKind::Rewrite;
  mappedProductPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &) {
        patterns.add<MaterializeProduct>(patterns.getContext());
      };
  mappedProductPattern.dependentDialects =
      [](DialectRegistry &registry) {
        registry.insert<iblock::IblockDialect, arith::ArithDialect,
                        scf::SCFDialect>();
      };
  unit.patterns.push_back({std::move(mappedProductPattern), COMPILERINFRA_SOURCE});
}
} // namespace intentdsl::block
