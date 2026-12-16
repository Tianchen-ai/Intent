#include "MatrixPlacement.h"
#include "MatrixTransfers.h"
#include "OwnerConversion.h"
#include "intentdsl/levels/algorithm/kir/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/ir/MappedProduct.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"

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

Type retypeTile(Type t, Type elem) {
  if (auto shaped = dyn_cast<RankedTensorType>(t))
    return shaped.clone(elem);
  return elem;
}

Value broadcastTile(Tiles &t, Value v, Type dest, int axis = -1) {
  return t.like(v, dest, isa<ShapedType>(v.getType()) ? axis : -1);
}

Value castTileElement(Tiles &t, Location loc, Value v, Type to) {
  if (to.isIndex())
    to = t.b.getI64Type();
  Type from = t.elem(v.getType()), dst = retypeTile(v.getType(), to);
  if (from == to)
    return v;
  if (from.isIndex())
    return t.b.createOrFold<arith::IndexCastOp>(loc, dst, v);
  if (isa<FloatType>(from) && isa<FloatType>(to)) {
    if (from.getIntOrFloatBitWidth() < to.getIntOrFloatBitWidth())
      return t.b.create<arith::ExtFOp>(loc, dst, v);
    return t.b.create<arith::TruncFOp>(loc, dst, v);
  }
  if (from.getIntOrFloatBitWidth() > to.getIntOrFloatBitWidth())
    return t.b.create<arith::TruncIOp>(loc, dst, v);
  if (from.isInteger(1))
    return t.b.create<arith::ExtUIOp>(loc, dst, v);
  return t.b.create<arith::ExtSIOp>(loc, dst, v);
}

Value constantTileLiteral(Tiles &t, arith::ConstantOp c) {
  if (auto i = dyn_cast<IntegerAttr>(c.getValue())) {
    auto ty = c.getType().isIndex() ? Type(t.b.getI64Type()) : c.getType();
    return t.b.create<arith::ConstantOp>(c.getLoc(),
                                         t.b.getIntegerAttr(ty, i.getInt()));
  }
  return t.b.create<arith::ConstantOp>(c.getLoc(), c.getValue());
}

std::optional<int64_t> constantScalarInt(Value v) {
  Operation *op = v.getDefiningOp();
  while (op && (op->getName().stripDialect() == "tile_broadcast" ||
                isa<iblock::MatrixReshape, iblock::MatrixExpand,
                    arith::IndexCastOp, arith::IndexCastUIOp>(op))) {
    v = op->getOperand(0);
    op = v.getDefiningOp();
  }
  auto c = dyn_cast_or_null<arith::ConstantOp>(op);
  if (!c)
    return std::nullopt;
  if (auto ia = dyn_cast<IntegerAttr>(c.getValue());
      ia && (ia.getType().isIndex() ||
             (ia.getType().isIntOrFloat() &&
              ia.getType().getIntOrFloatBitWidth() <= 64)))
    return ia.getInt();
  if (auto da = dyn_cast<DenseIntElementsAttr>(c.getValue());
      da && da.isSplat() && da.getElementType().getIntOrFloatBitWidth() <= 64)
    return da.getSplatValue<APInt>().getSExtValue();
  return std::nullopt;
}

bool isProvenNonNegativeTile(Value v, unsigned depth = 0) {
  if (!v || depth > 8)
    return false;
  if (auto k = constantScalarInt(v))
    return *k >= 0;
  Operation *op = v.getDefiningOp();
  if (!op) {
    if (auto barg = dyn_cast<BlockArgument>(v))
      if (auto loop = dyn_cast<scf::ForOp>(barg.getOwner()->getParentOp());
          loop && barg == loop.getInductionVar())
        if (auto lb = constantScalarInt(loop.getLowerBound()); lb && *lb >= 0)
          if (auto st = constantScalarInt(loop.getStep()); st && *st > 0)
            return true;
    return false;
  }
  auto kind = op->getName().stripDialect();
  if (kind == "tile_axis" || kind == "tile_pid")
    return true;
  if (kind == "tile_broadcast" ||
      isa<iblock::MatrixReshape, iblock::MatrixExpand, arith::ExtUIOp>(op))
    return isProvenNonNegativeTile(op->getOperand(0), depth + 1);
  if (isa<arith::DivUIOp, arith::RemUIOp, arith::ShRUIOp>(op))
    return true;
  if (auto andOp = dyn_cast<arith::AndIOp>(op))
    return isProvenNonNegativeTile(andOp.getLhs(), depth + 1) ||
           isProvenNonNegativeTile(andOp.getRhs(), depth + 1);
  if (auto shr = dyn_cast<arith::ShRSIOp>(op))
    return isProvenNonNegativeTile(shr.getLhs(), depth + 1);
  if (isa<arith::AddIOp, arith::MulIOp>(op))
    return isProvenNonNegativeTile(op->getOperand(0), depth + 1) &&
           isProvenNonNegativeTile(op->getOperand(1), depth + 1);
  return false;
}

Value buildMappedElementwise(Tiles &t, Operation &op, ValueRange operands,
                             Type resultType) {
  Location loc = op.getLoc();
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(op)) {
    Value value = operands.front();
    auto src = t.elem(value.getType());
    auto dst = t.elem(resultType);
    if (src.isIndex())
      return t.b.create<arith::IndexCastOp>(loc, resultType, value);
    if (src == dst)
      return value;
    if (isa<arith::IndexCastUIOp>(op) &&
        src.getIntOrFloatBitWidth() < dst.getIntOrFloatBitWidth())
      return t.b.create<arith::ExtUIOp>(loc, resultType, value);
    return castTileElement(t, loc, value, dst);
  }
  if (isa<arith::SelectOp>(op)) {
    Value cond = broadcastTile(t, operands[0],
                               retypeTile(operands[1].getType(), t.b.getI1Type()));
    return t.b.create<arith::SelectOp>(loc, cond, operands[1], operands[2]);
  }
  if (isa<arith::FloorDivSIOp, arith::RemSIOp>(op) &&
      t.elem(resultType).isInteger() && isProvenNonNegativeTile(operands[0])) {
    if (auto div = constantScalarInt(operands[1]);
        div && *div > 0 && llvm::isPowerOf2_64(*div)) {
      Type elemTy = t.elem(resultType);
      auto makeConst = [&](int64_t val) -> Value {
        Value scalar =
            t.b.create<arith::ConstantOp>(loc, t.b.getIntegerAttr(elemTy, val));
        return broadcastTile(t, scalar, resultType);
      };
      if (isa<arith::RemSIOp>(op))
        return t.b.create<arith::AndIOp>(loc, operands[0], makeConst(*div - 1));
      return t.b.create<arith::ShRUIOp>(loc, operands[0],
                                        makeConst(llvm::Log2_64(*div)));
    }
  }
  OperationState replacement(loc, op.getName(), operands, TypeRange{resultType},
                             op.getAttrs());
  return t.b.create(replacement)->getResult(0);
}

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

bool viewLayoutOf(func::FuncOp fn, const CallFacts *facts, BlockArgument arg,
                  SmallVectorImpl<int64_t> &shapeOut,
                  SmallVectorImpl<int64_t> &stridesOut,
                  std::optional<int64_t> &aliasOut) {
  if (!arg || arg.getOwner() != &fn.front() ||
      fn.getArgAttr(arg.getArgNumber(), "kir.indexing"))
    return false;
  unsigned slot = arg.getArgNumber();
  shapeOut.clear();
  stridesOut.clear();
  aliasOut = std::nullopt;
  if (auto sh = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape"))
    if (auto st =
            fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides")) {
      llvm::append_range(shapeOut, sh.asArrayRef());
      llvm::append_range(stridesOut, st.asArrayRef());
      if (auto ag = fn.getArgAttrOfType<IntegerAttr>(slot, "block.alias_group"))
        aliasOut = ag.getInt();
    }
  if ((shapeOut.empty() || !aliasOut) && facts &&
      slot < facts->arguments.size()) {
    auto *obj = facts->arguments[slot].getAsObject();
    auto *sh = obj ? obj->getArray("shape") : nullptr;
    auto *st = obj ? obj->getArray("strides") : nullptr;
    if (shapeOut.empty() && sh && st && sh->size() == st->size()) {
      for (const auto &v : *sh) {
        auto d = v.getAsInteger();
        if (!d)
          return false;
        shapeOut.push_back(*d);
      }
      for (const auto &v : *st) {
        auto d = v.getAsInteger();
        if (!d)
          return false;
        stridesOut.push_back(*d);
      }
    }
    if (!aliasOut && obj)
      aliasOut = obj->getInteger("alias_group");
  }
  auto mem = dyn_cast<MemRefType>(arg.getType());
  return mem && shapeOut.size() == size_t(mem.getRank()) &&
         stridesOut.size() == shapeOut.size();
}

void collectOperandSlice(Operation &space, scf::ForOp source, Value root,
                         SetVector<Operation *> &slice,
                         bool stopAtLoads = false) {
  auto &body = space.getRegion(0).front();
  BackwardSliceOptions options;
  options.inclusive = true;
  options.omitBlockArguments = true;
  options.omitUsesFromAbove = false;
  options.filter = [&](Operation *op) {
    if (stopAtLoads && isa<memref::LoadOp>(op))
      return false;
    return op->getBlock() == source.getBody() || op->getBlock() == &body;
  };
  getBackwardSlice(root, &slice, options);
}

template <class Op>
struct TilePanelConversion : OpConversionPattern<Op> {
  explicit TilePanelConversion(Tiles &tiles)
      : OpConversionPattern<Op>(tiles.fn.getContext()), tiles(tiles) {}
  Tiles &tiles;
};

struct TilePanelLiteral : TilePanelConversion<arith::ConstantOp> {
  using TilePanelConversion::TilePanelConversion;
  LogicalResult matchAndRewrite(arith::ConstantOp op, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    OpBuilder::InsertionGuard saved(tiles.b);
    tiles.b.setInsertionPoint(op);
    rw.replaceOp(op, constantTileLiteral(tiles, op));
    return success();
  }
};

struct TilePanelRead : TilePanelConversion<memref::LoadOp> {
  TilePanelRead(Tiles &tiles, Value validMask = {}, bool evictLast = false)
      : TilePanelConversion(tiles), validMask(validMask), evictLast(evictLast) {
  }
  LogicalResult matchAndRewrite(memref::LoadOp op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    OpBuilder::InsertionGuard saved(tiles.b);
    tiles.b.setInsertionPoint(op);
    SmallVector<int64_t> axes;
    bool hasVector = false;
    for (Value index : args.getIndices()) {
      bool vec = isa<RankedTensorType>(index.getType());
      hasVector |= vec;
      axes.push_back(vec ? 0 : -1);
    }
    auto addr = tiles.address(args.getMemref(), args.getIndices(), axes);
    Value mask = (hasVector && validMask) ? validMask : Value();
    Value loaded = tiles.read(args.getMemref(), addr, mask);
    if (evictLast && hasVector && loaded.getDefiningOp())
      loaded.getDefiningOp()->setAttr("eviction_policy",
                                      tiles.b.getStringAttr("evict_last"));
    rw.replaceOp(op, loaded);
    return success();
  }
  Value validMask;
  bool evictLast;
};

struct TilePanelPoint : ConversionPattern {
  explicit TilePanelPoint(Tiles &tiles)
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
      inputs.push_back(
          shape ? broadcastTile(tiles, arg,
                                shape.clone(tiles.elem(arg.getType())))
                : arg);
    auto value = buildMappedElementwise(
        tiles, *op, inputs, shape ? Type(shape.clone(scalar)) : scalar);
    if (!shape && value.getDefiningOp()) {
      SmallVector<Value> folded;
      auto *replacement = value.getDefiningOp();
      if (replacement != op &&
          succeeded(tiles.b.tryFold(replacement, folded)) &&
          folded.size() == 1) {
        value = folded.front();
        if (replacement->use_empty())
          replacement->erase();
      }
    }
    rw.replaceOp(op, value);
    return success();
  }

  Tiles &tiles;
};

struct TileBroadcastPanel : TilePanelConversion<iblock::TileBroadcast> {
  using TilePanelConversion::TilePanelConversion;
  LogicalResult matchAndRewrite(iblock::TileBroadcast op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    OpBuilder::InsertionGuard saved(tiles.b);
    tiles.b.setInsertionPoint(op);
    rw.replaceOp(op, broadcastTile(tiles, args.getValue(),
                                   op.getExpanded().getType()));
    return success();
  }
};

FailureOr<Value> materializePanel(OwnerTiles &tiles, scf::ForOp source,
                                  Value root, Value owner, Value depth,
                                  unsigned side, int64_t rows,
                                  int64_t columns) {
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
  SetVector<Operation *> slice;
  collectOperandSlice(tiles.space, source, root, slice);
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
  patterns.add<TilePanelLiteral, TilePanelRead, TilePanelPoint,
               TileBroadcastPanel>(tiles);
  DenseSet<Operation *> unconverted;
  ConversionConfig config;
  config.unlegalizedOps = &unconverted;
  if (failed(applyPartialConversion(work, target, std::move(patterns),
                                    config)) ||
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

Value stripIndexCasts(Value v) {
  while (auto cast = v.getDefiningOp<arith::IndexCastOp>())
    v = cast.getIn();
  while (auto cast = v.getDefiningOp<arith::IndexCastUIOp>())
    v = cast.getIn();
  return v;
}

struct RectAxisPlan {
  int64_t readExtent = 0;
  int64_t repeatFactor = 1;
  int64_t blockDivisor = 1;
};

bool matchRectAxis(Value idx, Value coordVar, int64_t tileExtent,
                   int64_t domainExtent, int64_t viewDim, RectAxisPlan &plan) {
  idx = stripIndexCasts(idx);
  if (idx == coordVar) {
    if (viewDim <= 0 || viewDim % tileExtent != 0 || domainExtent > viewDim)
      return false;
    plan = {tileExtent, 1, 1};
    return true;
  }
  Operation *def = idx.getDefiningOp();
  if (!def)
    return false;
  int64_t div = 0;
  if (isa<arith::FloorDivSIOp, arith::DivSIOp, arith::DivUIOp>(def)) {
    if (stripIndexCasts(def->getOperand(0)) != coordVar)
      return false;
    auto c = constantScalarInt(def->getOperand(1));
    if (!c || *c <= 0)
      return false;
    div = *c;
  } else if (isa<arith::ShRSIOp, arith::ShRUIOp>(def)) {
    if (stripIndexCasts(def->getOperand(0)) != coordVar)
      return false;
    auto sh = constantScalarInt(def->getOperand(1));
    if (!sh || *sh < 0 || *sh >= 62)
      return false;
    div = int64_t{1} << *sh;
  } else {
    return false;
  }
  if (div >= tileExtent && div % tileExtent == 0) {
    int64_t needed = llvm::divideCeil(domainExtent, div);
    if (viewDim <= 0 || needed > viewDim)
      return false;
    plan = {1, 0, div / tileExtent};
    return true;
  }
  if (div < tileExtent && tileExtent % div == 0 &&
      llvm::isPowerOf2_64(tileExtent / div)) {
    int64_t compact = tileExtent / div;
    int64_t needed = llvm::divideCeil(domainExtent, div);
    if (viewDim <= 0 || viewDim % compact != 0 || needed > viewDim)
      return false;
    plan = {compact, div, 1};
    return true;
  }
  return false;
}

LogicalResult splitMappedProductProgram(func::FuncOp fn, Operation &space,
                                        MappedProduct product,
                                        DenseI64ArrayAttr tile,
                                        const MatrixTarget &caps) {
  auto *ctx = fn.getContext();
  Builder fb(ctx);
  Location loc = fn.getLoc();
  int64_t tm = tile[0], tn = tile[1], tk = tile[2], splitKind = tile[3];
  int64_t M = product.shape.m, N = product.shape.n, K = product.shape.k;
  auto leftLoad = product.left.getDefiningOp<memref::LoadOp>();
  if (!leftLoad)
    return failure();
  Value lhsArg = leftLoad.getMemRef();
  Value outArg = product.store.getMemRef();
  Type lhsElem = cast<MemRefType>(lhsArg.getType()).getElementType();
  Type outElem = cast<MemRefType>(outArg.getType()).getElementType();
  int64_t lhsBytes = llvm::divideCeil(lhsElem.getIntOrFloatBitWidth(), 8u);

  SetVector<Operation *> fullSlice;
  collectOperandSlice(space, product.loop, product.right, fullSlice);
  SmallVector<BlockArgument, 4> dqOrigArgs;
  DenseMap<unsigned, unsigned> origToDqSlot;
  SmallVector<memref::LoadOp, 4> rhsLoads;
  for (Operation *op : fullSlice) {
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      auto arg = dyn_cast<BlockArgument>(load.getMemRef());
      if (!arg || arg.getOwner() != &fn.front())
        return failure();
      rhsLoads.push_back(load);
      if (!origToDqSlot.contains(arg.getArgNumber())) {
        origToDqSlot[arg.getArgNumber()] = dqOrigArgs.size();
        dqOrigArgs.push_back(arg);
      }
    }
  }
  if (dqOrigArgs.empty())
    return failure();

  auto origAbiAttr = fn->getAttrOfType<StringAttr>("kir.abi");
  if (!origAbiAttr)
    return failure();
  auto parsedAbi = llvm::json::parse(origAbiAttr.getValue());
  if (!parsedAbi || !parsedAbi->getAsArray()) {
    if (!parsedAbi)
      llvm::consumeError(parsedAbi.takeError());
    return failure();
  }
  const auto &origAbiArr = *parsedAbi->getAsArray();

  auto wsMemTy =
      MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic}, lhsElem);
  SmallVector<Type, 4> dqArgTypes;
  SmallVector<int64_t, 4> dqArgSlots;
  for (BlockArgument arg : dqOrigArgs) {
    dqArgTypes.push_back(arg.getType());
    dqArgSlots.push_back(int64_t(arg.getArgNumber()));
  }
  dqArgTypes.push_back(wsMemTy);

  OpBuilder modBuilder(fn);
  auto dqFn = modBuilder.create<func::FuncOp>(
      loc, "dequant_rhs", FunctionType::get(ctx, dqArgTypes, {}));
  dqFn->setAttr("block.entry", fb.getStringAttr("dequant_rhs"));
  dqFn->setAttr("kir.domain_arg", fb.getI64IntegerAttr(dqOrigArgs.size()));
  for (auto key :
       {"denormal-fp-math", "kir.fp_contract", "kir.matmul_precision",
        "kir.normalization", "kir.division", "ci.semantics"})
    if (auto attr = fn->getAttr(key))
      dqFn->setAttr(key, attr);
  {
    llvm::json::Array dqAbi;
    auto inferDtype = [](Type memTy) -> StringRef {
      Type el = cast<MemRefType>(memTy).getElementType();
      return el.isF16()         ? "f16"
             : el.isBF16()      ? "bf16"
             : el.isInteger(32) ? "i32"
             : el.isInteger(8)  ? "u8"
                                : "f32";
    };
    for (auto [i, arg] : llvm::enumerate(dqOrigArgs)) {
      unsigned origSlot = arg.getArgNumber();
      StringRef dtStr = inferDtype(arg.getType());
      if (origSlot < origAbiArr.size())
        if (auto *obj = origAbiArr[origSlot].getAsObject())
          if (auto s = obj->getString("dtype"))
            dtStr = *s;
      int64_t rank = cast<MemRefType>(arg.getType()).getRank();
      llvm::json::Array dims;
      for (int64_t d = 0; d < rank; ++d)
        dims.push_back("d" + std::to_string(d));
      dqAbi.push_back(llvm::json::Object{
          {"name", "in" + std::to_string(i)},
          {"dtype", dtStr.str()},
          {"direction", "In"},
          {"dims", std::move(dims)}});
    }
    dqAbi.push_back(llvm::json::Object{
        {"name", "ws"},
        {"dtype", inferDtype(wsMemTy).str()},
        {"direction", "Out"},
        {"dims", llvm::json::Array{"d0", "d1"}}});
    std::string abiStr;
    llvm::raw_string_ostream(abiStr) << llvm::json::Value(std::move(dqAbi));
    dqFn->setAttr("kir.abi", fb.getStringAttr(abiStr));
  }

  Block *dqEntry = dqFn.addEntryBlock();
  for (auto [i, arg] : llvm::enumerate(dqOrigArgs)) {
    unsigned origSlot = arg.getArgNumber();
    dqFn.setArgAttr(i, "block.shape",
                    fn.getArgAttr(origSlot, "block.shape"));
    dqFn.setArgAttr(i, "block.strides",
                    fn.getArgAttr(origSlot, "block.strides"));
  }
  unsigned wsIdx = dqOrigArgs.size();
  dqFn.setArgAttr(wsIdx, "block.shape", fb.getDenseI64ArrayAttr({K, N}));
  dqFn.setArgAttr(wsIdx, "block.strides", fb.getDenseI64ArrayAttr({N, 1}));
  {
    OpBuilder rb(dqEntry, dqEntry->end());
    rb.create<func::ReturnOp>(loc);
  }

  Value dqWs = dqFn.getArgument(wsIdx);
  bool isCutile =
      caps.globalTransfer == MatrixTarget::GlobalTransfer::Rectangular;
  constexpr int64_t kFlatBlock = 1024;
  constexpr int64_t kTileK = 16, kTileN = 256;
  Value kVar = product.loop.getInductionVar();
  Value nVar = space.getRegion(0).front().getArgument(1);

  SmallVector<std::pair<RectAxisPlan, RectAxisPlan>, 4> loadRectPlans;
  bool can2DRect = !caps.flatSplitDequant && isCutile && K % kTileK == 0 &&
                   N % kTileN == 0;
  if (can2DRect) {
    for (memref::LoadOp load : rhsLoads) {
      auto arg = cast<BlockArgument>(load.getMemRef());
      auto sh =
          fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
      auto st = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(),
                                                       "block.strides");
      RectAxisPlan p0, p1;
      if (!sh || !st || sh.size() != 2 || st.size() != 2 || st[1] != 1 ||
          st[0] != sh[1] || load.getIndices().size() != 2 ||
          !matchRectAxis(load.getIndices()[0], kVar, kTileK, K, sh[0], p0) ||
          !matchRectAxis(load.getIndices()[1], nVar, kTileN, N, sh[1], p1) ||
          (p0.readExtent == 1 && p1.readExtent == 1)) {
        can2DRect = false;
        break;
      }
      loadRectPlans.emplace_back(p0, p1);
    }
  }

  Tiles dt(dqFn, "split_dequant", "", "block", ValueRange{dqWs});
  dt.blockFragments = true;
  dt.program->setAttr("block.dequant_extents",
                      fb.getDenseI64ArrayAttr({K, N}));
  auto &db = dt.b;
  int64_t preGridX = 1, preGridY = 1, preRows = 1, preWidth = 1;

  if (can2DRect) {
    dt.program->setAttr("block.dequant_tile",
                        fb.getDenseI64ArrayAttr({kTileK, kTileN}));
    preGridX = K / kTileK;
    preGridY = N / kTileN;
    preRows = kTileK;
    preWidth = kTileN;
    Value pk = dt.pid(0), pn = dt.pid(1);
    Value kOffs =
        dt.stepped(db.create<arith::MulIOp>(loc, pk, dt.integer(kTileK)), kTileK);
    Value nOffs =
        dt.stepped(db.create<arith::MulIOp>(loc, pn, dt.integer(kTileN)), kTileN);
    Type coord2DTy = dt.shaped({kTileK, kTileN}, db.getI64Type());
    IRMapping map;
    map.map(kVar, dt.like(kOffs, coord2DTy, 0));
    map.map(nVar, dt.like(nOffs, coord2DTy, 1));
    for (auto [loadIdx, load] : llvm::enumerate(rhsLoads)) {
      auto origArg = cast<BlockArgument>(load.getMemRef());
      Value dqView = dqFn.getArgument(origToDqSlot.lookup(origArg.getArgNumber()));
      auto [p0, p1] = loadRectPlans[loadIdx];
      Value b0 = p0.blockDivisor == 1
                     ? pk
                     : db.create<arith::DivUIOp>(loc, pk,
                                                 dt.integer(p0.blockDivisor))
                           .getResult();
      Value b1 = p1.blockDivisor == 1
                     ? pn
                     : db.create<arith::DivUIOp>(loc, pn,
                                                 dt.integer(p1.blockDivisor))
                           .getResult();
      bool allowTma = caps.allowTensorMemory && p0.readExtent > 1;
      Value raw = readMatrixRectangle(dt, dqView, {b0, b1},
                                      {p0.readExtent, p1.readExtent}, allowTma);
      Type elTy = cast<MemRefType>(dqView.getType()).getElementType();
      int64_t cur0 = p0.readExtent;
      if (p0.repeatFactor > 1) {
        raw = reshapeMatrixTile(
            dt,
            expandMatrixTile(dt, raw,
                             {p0.readExtent, p0.repeatFactor, p1.readExtent}, 1),
            {kTileK, p1.readExtent});
        cur0 = kTileK;
      }
      int64_t cur1 = p1.readExtent;
      if (p1.repeatFactor > 1) {
        raw = reshapeMatrixTile(
            dt,
            expandMatrixTile(dt, raw, {cur0, p1.readExtent, p1.repeatFactor}, 2),
            {cur0, kTileN});
        cur1 = kTileN;
      }
      if (cur0 == 1 && cur1 == kTileN) {
        Value row1D = reshapeMatrixTile(dt, raw, {kTileN});
        raw = dt.like(row1D, dt.shaped({kTileK, kTileN}, elTy), 1);
      } else if (cur0 == kTileK && cur1 == 1) {
        Value col1D = reshapeMatrixTile(dt, raw, {kTileK});
        raw = dt.like(col1D, dt.shaped({kTileK, kTileN}, elTy), 0);
      }
      map.map(load.getResult(), raw);
    }
    SetVector<Operation *> pureSlice;
    collectOperandSlice(space, product.loop, product.right, pureSlice,
                        /*stopAtLoads=*/true);
    SmallVector<Operation *> work;
    for (Operation *op : pureSlice)
      work.push_back(db.clone(*op, map));
    auto result = db.create<iblock::TileBroadcast>(
        loc, dt.shaped({kTileK, kTileN}, lhsElem),
        map.lookupOrDefault(product.right), -1);
    work.push_back(result);
    db.create<iblock::MatrixRectWrite>(loc, dqWs, result.getExpanded(),
                                       ValueRange{pk, pn});
    DenseSet<Operation *> sourceOps(work.begin(), work.end());
    ConversionTarget target(*ctx);
    target.markUnknownOpDynamicallyLegal(
        [&](Operation *op) { return !sourceOps.contains(op); });
    RewritePatternSet patterns(ctx);
    patterns.add<TilePanelLiteral, TilePanelPoint, TileBroadcastPanel>(dt);
    DenseSet<Operation *> unconverted;
    ConversionConfig config;
    config.unlegalizedOps = &unconverted;
    if (failed(applyPartialConversion(work, target, std::move(patterns),
                                      config)) ||
        !unconverted.empty()) {
      dqFn.erase();
      return failure();
    }
    db.setInsertionPointToEnd(&dt.program->getRegion(0).front());
  } else {
    dt.program->setAttr("block.dequant_tile",
                        fb.getDenseI64ArrayAttr({kFlatBlock, 1}));
    int64_t total = K * N;
    preGridX = llvm::divideCeil(total, kFlatBlock);
    preGridY = 1;
    preRows = kFlatBlock;
    preWidth = 1;
    bool exactTotal = (total % kFlatBlock) == 0;
    Value base =
        db.create<arith::MulIOp>(loc, dt.pid(0), dt.integer(kFlatBlock));
    Value x = dt.stepped(base, kFlatBlock);
    Type xTy = x.getType();
    Value valid = exactTotal
                      ? Value()
                      : Value(db.create<arith::CmpIOp>(
                            loc, arith::CmpIPredicate::slt, x,
                            dt.like(dt.integer(total), xTy)));
    Value kIdx, nIdx;
    if (llvm::isPowerOf2_64(N)) {
      kIdx = db.create<arith::ShRUIOp>(
          loc, x, dt.like(dt.integer(llvm::Log2_64(N)), xTy));
      nIdx = db.create<arith::AndIOp>(loc, x, dt.like(dt.integer(N - 1), xTy));
    } else {
      kIdx = db.create<arith::DivUIOp>(loc, x, dt.like(dt.integer(N), xTy));
      nIdx = db.create<arith::RemUIOp>(loc, x, dt.like(dt.integer(N), xTy));
    }
    IRMapping map;
    map.map(kVar, kIdx);
    map.map(nVar, nIdx);
    for (auto [i, origArg] : llvm::enumerate(dqOrigArgs))
      map.map(origArg, dqFn.getArgument(i));
    SmallVector<Operation *> work;
    for (Operation *op : fullSlice)
      work.push_back(db.clone(*op, map));
    auto result = db.create<iblock::TileBroadcast>(
        loc, dt.shaped({kFlatBlock}, lhsElem),
        map.lookupOrDefault(product.right), -1);
    work.push_back(result);
    dt.write(dqWs, dt.address(dqWs, {kIdx, nIdx}, {0, 0}),
             result.getExpanded(), valid);
    DenseSet<Operation *> sourceOps(work.begin(), work.end());
    ConversionTarget target(*ctx);
    target.markUnknownOpDynamicallyLegal(
        [&](Operation *op) { return !sourceOps.contains(op); });
    RewritePatternSet patterns(ctx);
    bool evictLast =
        caps.globalTransfer == MatrixTarget::GlobalTransfer::Descriptor;
    patterns.add<TilePanelLiteral, TilePanelPoint, TileBroadcastPanel>(dt);
    patterns.add<TilePanelRead>(dt, valid, evictLast);
    DenseSet<Operation *> unconverted;
    ConversionConfig config;
    config.unlegalizedOps = &unconverted;
    if (failed(applyPartialConversion(work, target, std::move(patterns),
                                      config)) ||
        !unconverted.empty()) {
      dqFn.erase();
      return failure();
    }
    db.setInsertionPointToEnd(&dt.program->getRegion(0).front());
  }
  dt.b.create<iblock::end>(loc);

  // Stage 2: append workspace argument to @kernel and lower dense contraction.
  fn->removeAttr("block.owner_native_options");
  unsigned mainWsSlot = fn.getNumArguments();
  fn.insertArgument(mainWsSlot, wsMemTy, {}, loc);
  fn.setArgAttr(mainWsSlot, "block.shape", fb.getDenseI64ArrayAttr({K, N}));
  fn.setArgAttr(mainWsSlot, "block.strides", fb.getDenseI64ArrayAttr({N, 1}));
  Value mainWs = fn.getArgument(mainWsSlot);

  Tiles tiles(fn, "matrix", "", "block", ValueRange{outArg});
  tiles.blockFragments = true;
  tiles.program->setAttr("block.extents",
                         fb.getDenseI64ArrayAttr({M, N, K, 1}));
  if (splitKind == 2) {
    tiles.program->setAttr("block.output_tile",
                           fb.getDenseI64ArrayAttr({1, 1, 1}));
    tiles.program->setAttr(
        "block.native_row",
        fb.getDictionaryAttr(
            {fb.getNamedAttr("library_gemm", fb.getBoolAttr(true))}));
    tiles.program->setAttr("block.split_library", fb.getUnitAttr());
    fn->setAttr("block.library_gemm", fb.getUnitAttr());
    SmallVector<NamedAttribute, 1> implAttrs;
    if (!caps.libraryGemmImpl.empty())
      implAttrs.push_back(fb.getNamedAttr(
          "ci.implementation", fb.getStringAttr(caps.libraryGemmImpl)));
    tiles.b.create<iblock::MatrixLibraryGemm>(
        loc, TypeRange{}, ValueRange{lhsArg, mainWs, outArg}, implAttrs);
  } else {
    const MatrixTile *matched = nullptr;
    for (const auto &t : caps.tiles) {
      if (t.m == tm && t.n == tn && t.k == tk &&
          (t.operation.empty() || t.operation == "contract") && !t.accepts &&
          (!t.maxOperandBytes || lhsBytes <= t.maxOperandBytes)) {
        matched = &t;
        break;
      }
    }
    auto params = matched ? matched->parameters(ctx) : DictionaryAttr{};
    if (!params) {
      tiles.program->erase();
      fn.eraseArgument(mainWsSlot);
      dqFn.erase();
      return failure();
    }
    tiles.program->setAttr("block.output_tile",
                           fb.getDenseI64ArrayAttr({tm, tn, tk}));
    tiles.program->setAttr("block.native_row", params);

    auto &tb = tiles.b;
    Value pid0 = tiles.pid(0), pid1 = tiles.pid(1);
    Value rStart = tb.create<arith::MulIOp>(loc, pid0, tiles.integer(tm));
    Value cStart = tb.create<arith::MulIOp>(loc, pid1, tiles.integer(tn));
    Value row = tiles.stepped(rStart, tm);
    Value col = tiles.stepped(cStart, tn);
    auto less = [&](Value x, int64_t bound) -> Value {
      return tb.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, x,
                                      tiles.like(tiles.integer(bound), x.getType()));
    };
    auto mask2D = [&](Value rMask, Value cMask, int64_t nr, int64_t nc) -> Value {
      Type mTy = tiles.shaped({nr, nc}, tb.getI1Type());
      return tb.create<arith::AndIOp>(loc, tiles.like(rMask, mTy, 0),
                                      tiles.like(cMask, mTy, 1));
    };
    bool exactM = (M % tm == 0), exactN = (N % tn == 0), exactK = (K % tk == 0);
    Value validRow = less(row, M), validCol = less(col, N);
    auto mtTy = RankedTensorType::get({tm, tn}, tb.getF32Type());
    Value zero = tb.create<arith::ConstantOp>(
        loc, mtTy, DenseElementsAttr::get(mtTy, tb.getZeroAttr(tb.getF32Type())));
    int64_t kPanels = llvm::divideCeil(K, tk);
    Value lo = tb.create<arith::ConstantIndexOp>(loc, 0);
    Value hi = tb.create<arith::ConstantIndexOp>(loc, kPanels);
    Value stepOne = tb.create<arith::ConstantIndexOp>(loc, 1);
    auto loop = tb.create<scf::ForOp>(loc, lo, hi, stepOne, ValueRange{zero});
    loop->setAttr("block.runtime_range", tb.getUnitAttr());
    tb.setInsertionPointToStart(loop.getBody());
    Value panel =
        tb.create<arith::IndexCastOp>(loc, tb.getI64Type(), loop.getInductionVar());
    bool pow2Tiles = llvm::isPowerOf2_64(tm) && llvm::isPowerOf2_64(tn) &&
                     llvm::isPowerOf2_64(tk);
    bool useDesc =
        caps.globalTransfer == MatrixTarget::GlobalTransfer::Descriptor &&
        caps.allowTensorMemory &&
        (kPanels >= 8 || (tm * tn >= 4096 && kPanels >= 4)) &&
        matrixDescriptorCompatible({M, K}, {K, 1}, {tm, tk}, lhsBytes) &&
        matrixDescriptorCompatible({K, N}, {N, 1}, {tk, tn}, lhsBytes);
    Value left, right;
    if (isCutile && exactM && exactN && exactK && pow2Tiles) {
      left = readMatrixRectangle(tiles, lhsArg, {pid0, panel}, {tm, tk},
                                 caps.allowTensorMemory);
      right = readMatrixRectangle(tiles, mainWs, {panel, pid1}, {tk, tn},
                                  caps.allowTensorMemory);
    } else if (useDesc) {
      Value kOff0 = tb.create<arith::MulIOp>(loc, panel, tiles.integer(tk));
      Value kOff1 = tb.create<arith::MulIOp>(loc, panel, tiles.integer(tk));
      left = readMatrixDescriptor(tiles, lhsArg, {rStart, kOff0}, {M, K},
                                  {K, 1}, {tm, tk});
      right = readMatrixDescriptor(tiles, mainWs, {kOff1, cStart}, {K, N},
                                   {N, 1}, {tk, tn});
    } else {
      Value member = tiles.stepped(
          tb.create<arith::MulIOp>(loc, panel, tiles.integer(tk)), tk);
      Value km = less(member, K);
      left = tiles.read(lhsArg, tiles.address(lhsArg, {row, member}, {0, 1}),
                        (exactM && exactK) ? Value()
                                           : mask2D(validRow, km, tm, tk));
      right = tiles.read(mainWs, tiles.address(mainWs, {member, col}, {0, 1}),
                         (exactK && exactN) ? Value()
                                            : mask2D(km, validCol, tk, tn));
    }
    Value acc = tiles.dot(left, right, false, loop.getRegionIterArgs()[0]);
    tb.create<scf::YieldOp>(loc, acc);
    tb.setInsertionPointAfter(loop);
    Value outVal = castTileElement(tiles, loc, loop.getResult(0), outElem);
    if (isCutile && exactM && exactN && llvm::isPowerOf2_64(tm) &&
        llvm::isPowerOf2_64(tn)) {
      tb.create<iblock::MatrixRectWrite>(loc, outArg, outVal,
                                         ValueRange{pid0, pid1});
    } else {
      tiles.write(outArg, tiles.address(outArg, {row, col}, {0, 1}), outVal,
                  (exactM && exactN) ? Value()
                                     : mask2D(validRow, validCol, tm, tn));
    }
  }
  tiles.b.create<iblock::end>(loc);

  llvm::json::Array slotArr;
  for (int64_t s : dqArgSlots)
    slotArr.push_back(s);
  llvm::json::Object preNative =
      isCutile
          ? llvm::json::Object{{"num_ctas", 1}, {"occupancy", 4}, {"opt_level", 3}}
          : llvm::json::Object{{"num_warps", 4}, {"num_stages", 1}};
  StringRef wsDtype = lhsElem.isF16()    ? "f16"
                      : lhsElem.isBF16() ? "bf16"
                                         : "f32";
  llvm::json::Object preObj{
      {"entry", "dequant_rhs"},
      {"workspace",
       llvm::json::Object{{"shape", llvm::json::Array{K, N}},
                          {"dtype", wsDtype.str()}}},
      {"arg_slots", std::move(slotArr)},
      {"grid", llvm::json::Array{preGridX, preGridY, 1}},
      {"rows", preRows},
      {"width", preWidth},
      {"native", std::move(preNative)},
      {"lhs_slot", int64_t(cast<BlockArgument>(lhsArg).getArgNumber())},
      {"out_slot", int64_t(cast<BlockArgument>(outArg).getArgNumber())}};
  std::string preStr;
  llvm::raw_string_ostream(preStr) << llvm::json::Value(std::move(preObj));
  fn->setAttr("block.pre_stage", fb.getStringAttr(preStr));
  fn->setAttr("block.split_dequant", fb.getUnitAttr());
  finishMatrixPlacement(fn, caps);
  return success();
}

struct MaterializeProduct : OpRewritePattern<iblock::OrderedOwnerSpace> {
  MaterializeProduct(MLIRContext *ctx, const MatrixTarget *caps)
      : OpRewritePattern(ctx), caps(caps) {}

  LogicalResult matchAndRewrite(iblock::OrderedOwnerSpace op,
                                PatternRewriter &rw) const override {
    auto tile = op->getAttrOfType<DenseI64ArrayAttr>("block.product_tile");
    if (!tile)
      return failure();
    auto product = analyzeMappedProduct(*op, nullptr);
    if (!product)
      return rw.notifyMatchFailure(op, "selected matrix product lost its access proof");
    auto fn = op->getParentOfType<func::FuncOp>();
    if (tile.size() == 4) {
      if (!caps || !caps->supportsSplitGroupedRhs ||
          caps->globalTransfer == MatrixTarget::GlobalTransfer::None)
        return rw.notifyMatchFailure(
            op, "target does not support split mapped RHS workspace");
      if (failed(splitMappedProductProgram(fn, *op, *product, tile, *caps)))
        return failure();
      rw.eraseOp(op);
      return success();
    }
    auto width = op->getAttrOfType<IntegerAttr>("block.owner_tile");
    if (!width)
      return rw.notifyMatchFailure(op, "selected matrix product has no owner width");
    auto [rows, cols] = product->shape.tile(width.getInt());
    if (!rows || tile.asArrayRef() != ArrayRef<int64_t>{rows, cols, 32})
      return rw.notifyMatchFailure(op, "selected matrix product has invalid tile dimensions");
    OwnerTiles tiles(fn, *op, "", {});
    tiles.blockFragments = true;
    tiles.program->removeAttr("block.mapped_panel");
    if (failed(placeProduct(tiles, tile, *product))) {
      rw.eraseOp(tiles.program);
      return failure();
    }
    rw.eraseOp(op);
    return success();
  }

  const MatrixTarget *caps;
};
} // namespace

std::optional<SplitMappedProductInfo>
splitMappedProductInfo(Operation &space,
                       const compilerinfra::TargetProfile &profile) {
  if (!space.hasAttr("block.mapped_panel"))
    return std::nullopt;
  auto *machine = profile.services.get<OwnerMachine>();
  auto *caps = profile.services.get<MatrixTarget>();
  auto *facts = profile.services.get<CallFacts>();
  if (!machine || !machine->mappedPanelProducts || !caps ||
      !caps->supportsSplitGroupedRhs ||
      caps->globalTransfer == MatrixTarget::GlobalTransfer::None)
    return std::nullopt;
  auto fn = space.getParentOfType<func::FuncOp>();
  if (!fn || fn->hasAttr("kir.iteration"))
    return std::nullopt;
  auto product = analyzeMappedProduct(space, facts);
  if (!product || isa<memref::LoadOp>(product->right.getDefiningOp()))
    return std::nullopt;
  auto leftLoad = product->left.getDefiningOp<memref::LoadOp>();
  if (!leftLoad || leftLoad.getIndices().size() != 2 ||
      leftLoad.getIndices()[0] != space.getRegion(0).front().getArgument(0) ||
      leftLoad.getIndices()[1] != product->loop.getInductionVar())
    return std::nullopt;
  auto lhsArg = dyn_cast<BlockArgument>(leftLoad.getMemRef());
  auto outArg = dyn_cast<BlockArgument>(product->store.getMemRef());
  if (!lhsArg || !outArg || lhsArg.getOwner() != &fn.front() ||
      outArg.getOwner() != &fn.front())
    return std::nullopt;

  auto isContig2D = [&](BlockArgument arg, int64_t d0, int64_t d1,
                        std::optional<int64_t> &alias) -> bool {
    SmallVector<int64_t, 4> sh, st;
    if (!viewLayoutOf(fn, facts, arg, sh, st, alias))
      return false;
    return sh.size() == 2 && sh[0] == d0 && sh[1] == d1 && st[0] == d1 &&
           st[1] == 1;
  };
  std::optional<int64_t> lhsAlias, outAlias;
  if (!isContig2D(lhsArg, product->shape.m, product->shape.k, lhsAlias) ||
      !isContig2D(outArg, product->shape.m, product->shape.n, outAlias) ||
      !outAlias || *outAlias < 0)
    return std::nullopt;
  for (BlockArgument arg : fn.getArguments()) {
    if (arg == outArg)
      continue;
    if (!isa<MemRefType>(arg.getType()))
      return std::nullopt;
    SmallVector<int64_t, 4> sh, st;
    std::optional<int64_t> al;
    if (!viewLayoutOf(fn, facts, arg, sh, st, al) || !al || *al < 0 ||
        *al == *outAlias)
      return std::nullopt;
  }

  SetVector<Operation *> slice;
  collectOperandSlice(space, product->loop, product->right, slice);
  DenseSet<unsigned> seenSlots;
  double packedBytes = 0.0;
  for (Operation *op : slice) {
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      auto arg = dyn_cast<BlockArgument>(load.getMemRef());
      if (!arg || arg.getOwner() != &fn.front() || arg == outArg)
        return std::nullopt;
      Type el = cast<MemRefType>(arg.getType()).getElementType();
      if (!el.isF16() && !el.isBF16() && !el.isF32() && !el.isInteger(32) &&
          !el.isInteger(8))
        return std::nullopt;
      SmallVector<int64_t, 4> sh, st;
      std::optional<int64_t> al;
      if (!viewLayoutOf(fn, facts, arg, sh, st, al) || sh.empty())
        return std::nullopt;
      if (seenSlots.insert(arg.getArgNumber()).second) {
        double elems = 1.0;
        for (int64_t d : sh) {
          if (d <= 0)
            return std::nullopt;
          elems *= double(d);
        }
        packedBytes += elems * (el.getIntOrFloatBitWidth() / 8.0);
      }
    } else if (!isa<arith::ConstantOp>(op) &&
               !(op->hasTrait<OpTrait::Elementwise>() && !op->getNumRegions() &&
                 op->getNumResults() == 1 && isMemoryEffectFree(op))) {
      return std::nullopt;
    }
  }
  if (seenSlots.empty())
    return std::nullopt;

  Type lhsElem = cast<MemRefType>(lhsArg.getType()).getElementType();
  Type outElem = cast<MemRefType>(outArg.getType()).getElementType();
  if ((!lhsElem.isF16() && !lhsElem.isBF16() && !lhsElem.isF32()) ||
      (!outElem.isF16() && !outElem.isBF16() && !outElem.isF32()))
    return std::nullopt;
  double lhsElemBytes = llvm::divideCeil(lhsElem.getIntOrFloatBitWidth(), 8u);
  double outElemBytes = llvm::divideCeil(outElem.getIntOrFloatBitWidth(), 8u);
  return SplitMappedProductInfo{product->shape, packedBytes, lhsElemBytes,
                                outElemBytes, lhsElem == outElem};
}

bool validSplitMappedTile(Operation &space,
                          const compilerinfra::TargetProfile &profile,
                          int64_t tm, int64_t tn, int64_t tk,
                          int64_t splitKind) {
  auto info = splitMappedProductInfo(space, profile);
  if (!info)
    return false;
  auto *caps = profile.services.get<MatrixTarget>();
  if (!caps)
    return false;
  if (splitKind == 2)
    return tm == 1 && tn == 1 && tk == 1 && !caps->libraryGemmImpl.empty() &&
           info->sameLhsOutType;
  if (splitKind == 1) {
    int64_t opBytes = int64_t(info->lhsElemBytes);
    return llvm::any_of(caps->tiles, [&](const MatrixTile &t) {
      return t.m == tm && t.n == tn && t.k == tk &&
             (t.operation.empty() || t.operation == "contract") && !t.accepts &&
             (!t.maxOperandBytes || opBytes <= t.maxOperandBytes);
    });
  }
  return false;
}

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
      shape && shape.size() == 3 && shape[0] > 0 && shape[1] > 0 &&
      shape[2] > 0)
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
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &p) {
        patterns.add<MaterializeProduct>(patterns.getContext(),
                                         p.services.get<MatrixTarget>());
      };
  mappedProductPattern.dependentDialects =
      [](DialectRegistry &registry) {
        registry.insert<iblock::IblockDialect, arith::ArithDialect,
                        scf::SCFDialect>();
      };
  unit.patterns.push_back(
      {std::move(mappedProductPattern), COMPILERINFRA_SOURCE});
}
} // namespace intentdsl::block
