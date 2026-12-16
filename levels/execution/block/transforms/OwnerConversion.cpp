#include "OwnerConversion.h"
#include "IndexedCarries.h"
#include "OwnerPredication.h"
#include "StripPrefix.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::block {

shared::OwnerUniformity::ResultVariation
classifyOwnerVariation(Operation *op) {
  using Result = shared::OwnerUniformity::ResultVariation;
  if (isa<iblock::OwnerMax>(op))
    return Result::Uniform;
  if (isa<iblock::OwnerActive>(op))
    return Result::Varying;
  return Result::Infer;
}

Type OwnerConversion::typeFor(Value source) const {
  auto type = source.getType();
  if (auto ranked = dyn_cast<RankedTensorType>(type)) {
    auto width = llvm::PowerOf2Ceil(memberExtents.lookup(source));
    auto element = ranked.getElementType();
    if (element.isIndex())
      element = tiles.b.getI64Type();
    return tiles.shaped({tiles.rows, int64_t(width)}, element);
  }
  if (uniformity.varies(source))
    return tiles.lifted(source);
  return type.isIndex() ? tiles.b.getI64Type() : type;
}

Value OwnerConversion::materialize(ConversionPatternRewriter &rw, Location loc,
                                  Value value, Type type) const {
  if (value.getType() == type)
    return value;
  OpBuilder::InsertionGuard save(tiles.b);
  tiles.b.restoreInsertionPoint(rw.saveInsertionPoint());
  if (value.getType().isIndex())
    value = rw.create<arith::IndexCastOp>(loc, rw.getI64Type(), value);
  if (isa<RankedTensorType>(type))
    return tiles.broadcast(value, type);
  if (auto tensor = dyn_cast<RankedTensorType>(value.getType())) {
    // Some strip producers physically keep a tile for an invariant result.
    bool floating = isa<FloatType>(type);
    IntegerType bits = floating ? rw.getIntegerType(type.getIntOrFloatBitWidth())
                                : cast<IntegerType>(type);
    auto tileBits = tensor.clone(bits);
    if (floating)
      value = rw.create<arith::BitcastOp>(loc, tileBits, value);
    if (tiles.rows != 1 || !tiles.exactOwners) {
      // Take the first live owner's bits so padded rows and NaNs do not
      // affect the scalar forwarded to SCF.
      Value lanes = tiles.lanes(tiles.rows);
      Value limit = tiles.broadcast(tiles.integer(tiles.rows), lanes.getType());
      Value first = tiles.reduce(tiles.select(tiles.active, lanes, limit), "min", 0);
      Value leader = rw.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::eq, lanes,
          tiles.broadcast(first, lanes.getType()));
      Value zero = rw.create<arith::ConstantOp>(loc, rw.getZeroAttr(bits));
      value = tiles.select(leader, value, tiles.broadcast(zero, tileBits));
    }
    value = tiles.reduce(value, "sum", 0);
    if (floating)
      value = rw.create<arith::BitcastOp>(loc, type, value);
  }
  return value;
}

Value buildTileElementwise(OwnerTiles &t, Operation &op, ValueRange operands,
                           Type resultType) {
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(op)) {
    Value value = operands.front();
    auto src = t.elem(value.getType());
    auto dst = t.elem(resultType);
    if (src.isIndex())
      return t.b.create<arith::IndexCastOp>(op.getLoc(), resultType, value);
    if (src == dst)
      return value;
    if (isa<arith::IndexCastUIOp>(op) &&
        src.getIntOrFloatBitWidth() < dst.getIntOrFloatBitWidth())
      return t.b.create<arith::ExtUIOp>(op.getLoc(), resultType, value);
    return t.castElement(value, dst);
  }
  if (isa<arith::SelectOp>(op))
    return t.select(operands[0], operands[1], operands[2]);
  OperationState replacement(op.getLoc(), op.getName(), operands,
                             TypeRange{resultType}, op.getAttrs());
  return t.b.create(replacement)->getResult(0);
}

namespace {
template <class Op>
struct ValuePattern : OpConversionPattern<Op> {
  ValuePattern(MLIRContext *ctx, OwnerConversion &conversion)
      : OpConversionPattern<Op>(ctx), c(conversion) {}
  OwnerConversion &c;
};

struct OwnerLiteral : ValuePattern<arith::ConstantOp> {
  using ValuePattern::ValuePattern;
  LogicalResult matchAndRewrite(arith::ConstantOp op, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    auto &t = c.tiles;
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(op);
    Value result;
    if (auto extent = indexAxisExtent(op)) {
      auto width = llvm::PowerOf2Ceil(extent);
      result = t.broadcast(t.lanes(width),
                           t.shaped({t.rows, int64_t(width)}, rw.getI64Type()), 1);
    } else {
      result = t.constant(op);
    }
    rw.replaceOp(op, result);
    return success();
  }
};

struct OwnerActiveMask : ValuePattern<iblock::OwnerActive> {
  using ValuePattern::ValuePattern;
  LogicalResult matchAndRewrite(iblock::OwnerActive op, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOp(op, c.tiles.active);
    return success();
  }
};

struct OwnerMaximum : ValuePattern<iblock::OwnerMax> {
  using ValuePattern::ValuePattern;
  LogicalResult matchAndRewrite(iblock::OwnerMax op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto &t = c.tiles;
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(op);
    Value value = adaptor.getValue();
    rw.replaceOp(op, isa<RankedTensorType>(value.getType())
                         ? t.reduce(value, "max", 0)
                         : value);
    return success();
  }
};

struct OwnerElementwise : ConversionPattern {
  OwnerElementwise(MLIRContext *ctx, OwnerConversion &conversion)
      : ConversionPattern(MatchTraitOpTypeTag(),
                          TypeID::get<OpTrait::Elementwise>(), 1, ctx),
        c(conversion) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> inputs,
                                ConversionPatternRewriter &rw) const override {
    if (op->getNumResults() != 1 || op->getNumRegions())
      return failure();
    auto &t = c.tiles;
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(op);
    Type resultType = c.typeFor(op->getResult(0));
    // Converted coordinates can be scalar even when the original owner
    // argument was varying. Compute once when all the operands are scalar;
    // consumers materialize a broadcast if they need a tile.
    RankedTensorType shape;
    for (Value input : inputs)
      if (auto inputShape = dyn_cast<RankedTensorType>(input.getType());
          inputShape && (!shape || inputShape.getRank() > shape.getRank()))
        shape = inputShape;
    resultType = shape ? Type(shape.clone(t.elem(resultType))) : t.elem(resultType);
    SmallVector<Value> operands;
    for (Value input : inputs) {
      if (t.elem(input.getType()).isIndex())
        input = t.widen(input);
      operands.push_back(shape ? t.broadcast(input, shape.clone(t.elem(input.getType())))
                               : input);
    }

    rw.replaceOp(op, buildTileElementwise(t, *op, operands, resultType));
    return success();
  }
  OwnerConversion &c;
};

struct OwnerDim : ValuePattern<memref::DimOp> {
  using ValuePattern::ValuePattern;
  LogicalResult matchAndRewrite(memref::DimOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto index = op.getConstantIndex();
    if (!index)
      return failure();
    rw.replaceOpWithNewOp<arith::ConstantIntOp>(
        op, c.tiles.shape(adaptor.getSource())[*index], 64);
    return success();
  }
};

struct OwnerPhilox : ValuePattern<iblock::PhiloxUniform> {
  using ValuePattern::ValuePattern;
  LogicalResult matchAndRewrite(iblock::PhiloxUniform op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    Type type = rw.getF32Type();
    if (auto tile = dyn_cast<RankedTensorType>(adaptor.getPosition().getType()))
      type = tile.clone(type);
    rw.replaceOpWithNewOp<iblock::PhiloxUniform>(
        op, type, adaptor.getKey(), adaptor.getPosition());
    return success();
  }
};

Value payloadCell(OwnerTiles &t, Value tile, Value key) {
  auto type = cast<RankedTensorType>(tile.getType());
  auto indices = type.clone(t.b.getI64Type());
  Value axis = t.broadcast(t.lanes(type.getDimSize(1)), indices, 1);
  return t.b.create<arith::CmpIOp>(t.loc, arith::CmpIPredicate::eq, axis,
                                     t.broadcast(t.widen(key), indices));
}

struct OwnerExtract : ValuePattern<tensor::ExtractOp> {
  using ValuePattern::ValuePattern;
  LogicalResult matchAndRewrite(tensor::ExtractOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto &t = c.tiles;
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(op);
    Value tile = adaptor.getTensor(), index = adaptor.getIndices().front();
    Value value;
    if (t.access.extractColumn && !isa<ShapedType>(index.getType())) {
      value = t.access.extractColumn(t, tile, index);
    } else if (t.access.nativeTileGather) {
      Value key = t.broadcast(t.castElement(index, rw.getI32Type()),
                              t.shaped({t.rows}, rw.getI32Type()));
      value = t.reshapeTile(t.tileGather(tile, t.reshapeTile(key, {t.rows, 1}), 1),
                           {t.rows});
    } else {
      Value match = payloadCell(t, tile, index);
      Type elem = t.elem(tile.getType());
      auto bitsType = cast<RankedTensorType>(tile.getType()).clone(rw.getI32Type());
      Value bits = elem.isF32()
                       ? Value(rw.create<arith::BitcastOp>(op.getLoc(), bitsType, tile))
                       : tile;
      auto zero = rw.create<arith::ConstantIntOp>(op.getLoc(), 0, 32);
      value = t.reduce(t.select(match, bits, t.broadcast(zero, bitsType)), "sum", 1);
      if (elem.isF32())
        value = rw.create<arith::BitcastOp>(op.getLoc(), t.shaped({t.rows}, elem), value);
    }
    rw.replaceOp(op, value);
    return success();
  }
};

struct OwnerInsert : ValuePattern<tensor::InsertOp> {
  using ValuePattern::ValuePattern;
  LogicalResult matchAndRewrite(tensor::InsertOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto &t = c.tiles;
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(op);
    Value tile = adaptor.getDest();
    Value match = payloadCell(t, tile, adaptor.getIndices().front());
    rw.replaceOp(op, t.select(match, t.broadcast(adaptor.getScalar(), tile.getType()), tile));
    return success();
  }
};

struct OwnerSplat : OpInterfaceConversionPattern<kir::OwnerLaneSplat> {
  OwnerSplat(MLIRContext *ctx, OwnerConversion &c)
      : OpInterfaceConversionPattern(ctx), c(c) {}
  LogicalResult matchAndRewrite(kir::OwnerLaneSplat op, ArrayRef<Value> operands,
                                ConversionPatternRewriter &rw) const override {
    auto &t = c.tiles;
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(op);
    rw.replaceOp(op, t.broadcast(operands.front(), c.typeFor(op->getResult(0))));
    return success();
  }
  OwnerConversion &c;
};

struct OwnerSum : OpInterfaceConversionPattern<kir::OwnerLaneSum> {
  OwnerSum(MLIRContext *ctx, OwnerConversion &c)
      : OpInterfaceConversionPattern(ctx), c(c) {}
  LogicalResult matchAndRewrite(kir::OwnerLaneSum op, ArrayRef<Value> operands,
                                ConversionPatternRewriter &rw) const override {
    auto &t = c.tiles;
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(op);
    Value value = operands.front();
    auto matrix = cast<RankedTensorType>(value.getType());
    auto extent = c.memberExtents.lookup(op.getMembers());
    if (extent != matrix.getDimSize(1)) {
      Value lane = t.lanes(matrix.getDimSize(1));
      Value valid = rw.create<arith::CmpIOp>(
          op.getLoc(), arith::CmpIPredicate::slt, lane,
          t.broadcast(t.integer(extent), lane.getType()));
      value = t.select(t.broadcast(valid, matrix.clone(rw.getI1Type()), 1),
                       value, t.broadcast(t.scalar(0), matrix));
    }
    rw.replaceOp(op, t.reduce(value, "sum", 1));
    return success();
  }
  OwnerConversion &c;
};

Value ownerAddress(OwnerTiles &t, Value view, ValueRange indices, bool scalar) {
  auto coordType = t.shaped({t.rows}, t.b.getI64Type());
  SmallVector<Value> coords;
  for (Value index : indices) {
    index = t.widen(index);
    coords.push_back(scalar ? index : t.broadcast(index, coordType));
  }
  return t.address(view, coords, SmallVector<int64_t>(coords.size(), scalar ? -1 : 0));
}

Value convertAtomic(OwnerTiles &t, Operation &op, ValueRange operands,
                    Value mask) {
  Value base = operands.front();
  unsigned rank = cast<MemRefType>(base.getType()).getRank();
  auto valueType = t.shaped({t.rows}, t.b.getI32Type());
  Value address = ownerAddress(t, base, operands.slice(1, rank), false);
  SmallVector<Value> args{base, address, mask};
  for (Value operand : operands.drop_front(rank + 1))
    args.push_back(t.broadcast(operand, valueType));

  auto order = op.getAttr("ordering");
  if (!op.hasAttr("block.scalar_cas")) {
    auto *atomic = t.op(
        "tile_atomic_value", args, valueType,
        {t.b.getNamedAttr("kind", op.getAttr("block.atomic_method")),
         t.b.getNamedAttr("ordering", order)});
    if (op.hasAttr("block.zero_update"))
      atomic->setAttr("zero_update", t.b.getUnitAttr());
    return atomic->getResult(0);
  }

  Value laneIds = t.lanes(t.rows);
  Value zero = t.b.create<arith::ConstantIntOp>(t.loc, 0, 32);
  auto serial = t.b.create<scf::ForOp>(
      t.loc, t.integer(0), t.integer(t.rows), t.integer(1),
      ValueRange{t.broadcast(zero, valueType)});
  OpBuilder::InsertionGuard save(t.b);
  t.b.setInsertionPointToStart(serial.getBody());
  Value lane = t.b.create<arith::CmpIOp>(
      t.loc, arith::CmpIPredicate::eq, laneIds,
      t.broadcast(serial.getInductionVar(), laneIds.getType()));
  Value live = t.reduce(intersectOwnerMasks(t.b, t.loc, lane, mask), "max", 0);
  auto branch =
      t.b.create<scf::IfOp>(t.loc, TypeRange{t.b.getI32Type()}, live, true);
  t.b.setInsertionPointToStart(branch.thenBlock());
  auto extract = [&](Value value, Value neutral) {
    return t.reduce(t.select(lane, value, t.broadcast(neutral, value.getType())),
                    "sum", 0);
  };
  Value old = t.op("tile_scalar_cas",
                   {base, extract(address, t.integer(0)), extract(args[3], zero),
                    extract(args[4], zero)},
                   t.b.getI32Type(), {t.b.getNamedAttr("ordering", order)})
                  ->getResult(0);
  t.b.create<scf::YieldOp>(t.loc, old);
  t.b.setInsertionPointToStart(branch.elseBlock());
  t.b.create<scf::YieldOp>(t.loc, zero);
  t.b.setInsertionPointAfter(branch);
  t.b.create<scf::YieldOp>(
      t.loc, t.select(lane, t.broadcast(branch.getResult(0), valueType),
                      serial.getRegionIterArgs().front()));
  return serial.getResult(0);
}

FailureOr<Value> convertEffect(OwnerConversion &c, Operation &op,
                               ValueRange args, Value condition,
                               ConversionPatternRewriter &rw) {
  auto &t = c.tiles;
  auto i1 = t.shaped({t.rows}, t.b.getI1Type());
  Value predicate = condition ? t.broadcast(condition, i1) : Value();
  Value mask = t.exactOwners ? predicate
                             : intersectOwnerMasks(t.b, t.loc, t.active, predicate);
  if (isa<memref::LoadOp, memref::StoreOp>(op)) {
    bool writes = isa<memref::StoreOp>(op);
    Value view = args[writes ? 1 : 0];
    ValueRange indices = args.drop_front(writes ? 2 : 1);
    if (!writes && !condition) {
      Type result = c.typeFor(op.getResult(0));
      auto owners = t.program->getAttrOfType<IntegerAttr>("block.owners");
      bool sharedAddress = t.access.scalarBroadcastRead && owners &&
                           owners.getInt() > 0 &&
                           llvm::none_of(indices, [](Value index) {
                             return isa<ShapedType>(index.getType());
                           });
      if (!isa<RankedTensorType>(result) || sharedAddress) {
        SmallVector<Value> scalars;
        for (Value index : indices)
          scalars.push_back(c.materialize(rw, op.getLoc(), index, rw.getI64Type()));
        Value address = ownerAddress(t, view, scalars, /*scalar=*/true);
        return t.broadcast(t.read(view, address), result);
      }
    }
    Value address = ownerAddress(t, view, indices, /*scalar=*/false);
    if (!writes)
      return t.read(view, address, mask);
    Value data = t.broadcast(args.front(), t.shaped({t.rows}, t.elem(args.front().getType())));
    t.write(view, address, data, mask);
    return Value();
  }
  if (auto access = dyn_cast<kir::OwnerSlice>(op)) {
    bool writes = bool(access.getStoredMember());
    SmallVector<Value> coords;
    for (Value index : args.drop_front(writes ? 2 : 1))
      coords.push_back(t.widen(index));
    return t.slice(op, coords, mask ? mask : t.active,
                   writes ? args.front() : Value());
  }
  if (isa<kir::OwnerAtomicAccess>(op))
    return convertAtomic(t, op, args, mask ? mask : t.active);
  if (auto atomic = dyn_cast<memref::AtomicRMWOp>(op)) {
    if (!atomic->use_empty() ||
        (atomic.getKind() != arith::AtomicRMWKind::addi &&
         atomic.getKind() != arith::AtomicRMWKind::addf))
      return failure();
    Value view = args[1];
    Value address = ownerAddress(t, view, args.drop_front(2), false);
    Value data = t.broadcast(args.front(), t.shaped({t.rows}, t.elem(args.front().getType())));
    auto result = t.b.create<iblock::TileAtomicAdd>(
        op.getLoc(), view, address, data, mask, t.b.getStringAttr("relaxed"));
    if (atomic.getKind() == arith::AtomicRMWKind::addf)
      result->setAttr("fastmath",
                      arith::FastMathFlagsAttr::get(t.b.getContext(),
                                                    arith::FastMathFlags::reassoc));
    return Value();
  }
  return failure();
}

template <class Root, class Op>
struct OwnerEffect : Root {
  OwnerEffect(MLIRContext *ctx, OwnerConversion &c) : Root(ctx), c(c) {}
  LogicalResult convert(Op op, ValueRange operands,
                        ConversionPatternRewriter &rw) const {
    auto &t = c.tiles;
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(op);
    auto result = convertEffect(c, *op, operands, {}, rw);
    if (failed(result))
      return failure();
    if (*result)
      rw.replaceOp(op, *result);
    else
      rw.eraseOp(op);
    return success();
  }
  OwnerConversion &c;
};

template <class Op>
struct OwnerMemory : OwnerEffect<OpConversionPattern<Op>, Op> {
  using Base = OwnerEffect<OpConversionPattern<Op>, Op>;
  using Base::Base;
  LogicalResult matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    return this->convert(op, adaptor.getOperands(), rw);
  }
};

template <class Op>
struct OwnerMemoryInterface : OwnerEffect<OpInterfaceConversionPattern<Op>, Op> {
  using Base = OwnerEffect<OpInterfaceConversionPattern<Op>, Op>;
  using Base::Base;
  LogicalResult matchAndRewrite(Op op, ArrayRef<Value> operands,
                                ConversionPatternRewriter &rw) const override {
    return this->convert(op, operands, rw);
  }
};

struct OwnerGuard : ValuePattern<scf::IfOp> {
  using ValuePattern::ValuePattern;
  LogicalResult matchAndRewrite(scf::IfOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!op->hasAttr(ownerEffectGuard))
      return failure();
    Operation *effect = guardedOwnerEffect(op);
    if (!effect)
      return failure();
    SmallVector<Value> operands;
    if (failed(rw.getRemappedValues(effect->getOperands(), operands)))
      return failure();
    auto &t = c.tiles;
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(op);
    auto result = convertEffect(c, *effect, operands, adaptor.getCondition(), rw);
    if (failed(result))
      return failure();
    if (op.getNumResults() != 0 && *result)
      rw.replaceOp(op, *result);
    else
      rw.eraseOp(op);
    return success();
  }
};

struct GroupedOwnerRead : ConversionPattern {
  GroupedOwnerRead(MLIRContext *ctx, OwnerConversion &c)
      : ConversionPattern(MatchAnyOpTypeTag(), /*benefit=*/3, ctx), c(c) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value>,
                               ConversionPatternRewriter &rw) const override {
    auto plan = c.readGroups.find(op);
    if (plan == c.readGroups.end())
      return failure();
    auto &t = c.tiles;
    const auto &[first, induction, reads] = plan->second;
    OpBuilder::InsertionGuard save(t.b);
    t.b.setInsertionPoint(op);
    Value base = t.widen(rw.getRemappedValue(induction));
    if (isa<ShapedType>(base.getType()))
      return failure();
    SmallVector<Value> coords, slices;
    for (Value coordinate : first.coords)
      coords.push_back(coordinate ? t.widen(rw.getRemappedValue(coordinate)) : Value());
    if (!t.access.groupedPanel(t, first.view, coords, first.panelAxis, base,
                               reads.size(), first.sliceAxis, first.sliceWidth,
                               t.rows, slices))
      return failure();
    for (auto [read, slice] : llvm::zip_equal(reads, slices))
      rw.replaceOp(read, slice);
    return success();
  }
  OwnerConversion &c;
};

void planGroupedReads(OwnerConversion &c) {
  auto &t = c.tiles;
  if (!t.groupedPanelReads || !t.exactOwners)
    return;
  t.space.walk([&](scf::ForOp loop) {
    if (isOwnerStrip(*loop))
      return;
    auto step = getConstantIntValue(loop.getStep());
    if (!step || *step < t.groupedPanelReads || !llvm::isPowerOf2_64(*step) ||
        uint64_t(*step) > loop.getBody()->getOperations().size())
      return;
    DenseSet<Operation *> grouped;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (grouped.contains(&op))
        continue;
      auto first = panelRead(op, loop, *step, true);
      if (!first || first->offset || !readOnlyInLoop(first->view, loop))
        continue;
      SmallVector<Operation *> reads(*step, nullptr);
      reads.front() = &op;
      for (auto *peer = op.getNextNode(); peer; peer = peer->getNextNode()) {
        if (grouped.contains(peer))
          continue;
        auto read = panelRead(*peer, loop, *step, true);
        if (read && read->offset && !reads[read->offset] &&
            read->view == first->view && read->panelAxis == first->panelAxis &&
            read->sliceAxis == first->sliceAxis && read->coords == first->coords)
          reads[read->offset] = peer;
      }
      if (!llvm::is_contained(reads, nullptr)) {
        grouped.insert(reads.begin(), reads.end());
        c.readGroups.try_emplace(
            &op, OwnerReadGroup{*first, loop.getInductionVar(), std::move(reads)});
      }
    }
  });
}

struct BindOwnerCoordinates : ConversionPattern {
  BindOwnerCoordinates(Operation &space, ValueRange coordinates)
      : ConversionPattern(space.getName().getStringRef(), 1, space.getContext()),
        coordinates(coordinates) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value>,
                               ConversionPatternRewriter &rw) const override {
    auto *block = &op->getRegion(0).front();
    TypeConverter::SignatureConversion signature(block->getNumArguments());
    for (auto [i, coordinate] : llvm::enumerate(coordinates))
      signature.remapInput(i, coordinate);
    rw.applySignatureConversion(block, signature);
    return success();
  }
  ValueRange coordinates;
};

bool virtualPrefixInput(Operation *op) {
  auto slice = dyn_cast<kir::OwnerSlice>(op);
  if (!slice)
    return false;
  if (Value stored = slice.getStoredMember()) {
    auto loop = stored.getDefiningOp<scf::ForOp>();
    return stored.hasOneUse() && loop && isMemoryPrefix(loop);
  }
  if (!op->getResult(0).hasOneUse())
    return false;
  auto loop = dyn_cast<scf::ForOp>(*op->getResult(0).getUsers().begin());
  return loop && isMemoryPrefix(loop);
}

std::optional<int64_t> ownerMemberExtent(OwnerTiles &tiles, Value value) {
  if (auto select = value.getDefiningOp<arith::SelectOp>())
    return ownerMemberExtent(tiles, select.getTrueValue());
  if (auto axis = kir::memberAxis(value))
    return tiles.shape(axis->first)[axis->second];
  if (auto *op = value.getDefiningOp();
      op && op->hasTrait<OpTrait::Elementwise>())
    for (Value operand : op->getOperands())
      if (isa<RankedTensorType>(operand.getType()))
        if (auto extent = ownerMemberExtent(tiles, operand))
          return extent;
  auto type = cast<RankedTensorType>(value.getType());
  if (type.getRank() == 1 && !type.isDynamicDim(0))
    return type.getDimSize(0);
  return std::nullopt;
}

LogicalResult analyzeStripInputs(OwnerConversion &c) {
  auto &t = c.tiles;
  auto record = [&](Value value) {
    if (!isa<RankedTensorType>(value.getType()))
      return success();
    auto extent = ownerMemberExtent(t, value);
    if (!extent) {
      auto *site = value.getDefiningOp();
      if (!site)
        site = value.getParentBlock()->getParentOp();
      site->emitOpError("owner value has no logical member extent");
      return failure();
    }
    c.memberExtents.try_emplace(value, *extent);
    return success();
  };
  auto walk = t.space.walk([&](Operation *op) {
    for (Value value : op->getResults())
      if (failed(record(value)))
        return WalkResult::interrupt();
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (auto arg : block.getArguments())
          if (failed(record(arg)))
            return WalkResult::interrupt();
    auto loop = dyn_cast<scf::ForOp>(op);
    if (!loop)
      return WalkResult::advance();
    if (memberStrip(loop))
      c.extremes.try_emplace(loop, stableExtreme(loop));
    if (loop->hasAttr("block.contribution_width")) {
      auto fold = analyzeFold(loop, bool(t.pairOwner));
      if (!fold) {
        loop.emitOpError("lost contribution dependence proof");
        return WalkResult::interrupt();
      }
      c.panelFolds.try_emplace(loop, std::move(*fold));
      if (!t.space.hasAttr("block.retain_dense_scores"))
        c.panelRanges.try_emplace(loop, guardedOwnerRange(loop));
      if (t.pairOwner)
        loop.walk([&](Operation *site) {
          for (Value value : site->getResults())
            if (value.getType().isIndex() &&
                sharedCoordinate(value, t.pairOwner, loop, t.logical))
              c.sharedCoordinates.insert(value);
        });
    }
    return WalkResult::advance();
  });
  return failure(walk.wasInterrupted());
}

} // namespace

void populateOwnerValueConversions(RewritePatternSet &patterns,
                                   OwnerConversion &conversion) {
  patterns.add<OwnerLiteral, OwnerActiveMask, OwnerMaximum, OwnerElementwise,
               OwnerDim, OwnerPhilox, OwnerExtract, OwnerInsert, OwnerSplat, OwnerSum,
               OwnerMemory<memref::LoadOp>, OwnerMemory<memref::StoreOp>,
               OwnerMemory<memref::AtomicRMWOp>,
               OwnerMemoryInterface<kir::OwnerSlice>,
               OwnerMemoryInterface<kir::OwnerAtomicAccess>, OwnerGuard,
               GroupedOwnerRead>(
      patterns.getContext(), conversion);
}

LogicalResult convertOwnerRegion(OwnerTiles &tiles, ValueRange coordinates) {
  auto &space = tiles.space;
  shared::OwnerUniformity uniformity(space, classifyOwnerVariation);
  if (failed(uniformity.run()))
    return failure();
  OwnerConversion conversion(tiles, uniformity);
  if (failed(analyzeStripInputs(conversion)))
    return failure();
  planGroupedReads(conversion);
  auto selectionPlans = space.walk([&](scf::ForOp loop) {
    if (!selectionStripWidth(loop, tiles.rows))
      return WalkResult::advance();
    auto order = analyzeSelectionOrder(loop);
    if (!order) {
      loop.emitOpError("selection order proof lost before owner type conversion");
      return WalkResult::interrupt();
    }
    conversion.selections.try_emplace(loop, std::move(*order));
    return WalkResult::advance();
  });
  if (selectionPlans.wasInterrupted())
    return failure();
  RewritePatternSet patterns(space.getContext());
  patterns.add<BindOwnerCoordinates>(space, coordinates);
  populateOwnerSCFConversions(patterns, conversion);
  populateOwnerValueConversions(patterns, conversion);
  populateOwnerStripConversions(patterns, conversion);
  populateOwnerSelectionConversion(patterns, conversion);
  DenseSet<Operation *> source;
  space.walk([&](Operation *op) { source.insert(op); });
  ConversionTarget target(*space.getContext());
  target.markUnknownOpDynamicallyLegal([&](Operation *op) {
    if (op == &space)
      return space.getRegion(0).front().getNumArguments() == 0;
    return !source.contains(op) || virtualPrefixInput(op) ||
           (op == space.getRegion(0).front().getTerminator());
  });
  DenseSet<Operation *> unconverted;
  ConversionConfig config;
  config.unlegalizedOps = &unconverted;
  if (failed(applyPartialConversion(&space, target, std::move(patterns), config)))
    return failure();
  if (!unconverted.empty())
    return (*unconverted.begin())->emitOpError("no owner tile conversion");
  auto &body = space.getRegion(0).front();
  auto &program = tiles.program->getRegion(0).front();
  program.getOperations().splice(program.end(), body.getOperations(), body.begin(),
                                 body.getTerminator()->getIterator());
  tiles.b.setInsertionPointToEnd(&program);
  return success();
}

} // namespace intentdsl::block
