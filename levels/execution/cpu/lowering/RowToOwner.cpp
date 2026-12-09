#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Philox.h"
#include "intentdsl/levels/algorithm/kir/ir/ProjectedLayout.h"
#include "intentdsl/levels/algorithm/kir/ir/RowSemantics.h"
#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "intentdsl/levels/execution/cpu/ir/IndexedEffects.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/ir/RowToOwner.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include <numeric>

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::cpu {
namespace {
using namespace mlir;
using namespace shared::rows;

struct CpuRows {
  static constexpr llvm::StringLiteral projectionAttr = "cpu.row_projection";
  static constexpr llvm::StringLiteral momentsAttr = "cpu.moments";
  static constexpr llvm::StringLiteral momentSampleAttr = "cpu.moment_sample";
  static constexpr bool convertsScanCast = true;
  static constexpr bool linearCompact = true;
  using CastOp = cpu::cast;
  using OrderedOwnerSpace = cpu::OrderedOwnerSpace;
  using read = cpu::read;
  using write = cpu::write;
  using OrderedSliceWrite = cpu::OrderedSliceWrite;
  using OrderedSliceRead = cpu::OrderedSliceRead;
  using OrderedLaneSplat = cpu::OrderedLaneSplat;
  using OwnerReadOp = cpu::OwnerReadOp;
  using OwnerWriteOp = cpu::OwnerWriteOp;
  using constant = cpu::constant;
  using Dialect_ColumnSum = cpu::Dialect_ColumnSum;
  using Dialect_ScanSum = cpu::Dialect_ScanSum;
  using Dialect_PrefixScatter = cpu::Dialect_PrefixScatter;
  using Dialect_ColumnsI32 = cpu::Dialect_ColumnsI32;
  using Dialect_WriteOffsets = cpu::Dialect_WriteOffsets;
  using Dialect_Term = cpu::Dialect_Term;
  using Dialect_Length = cpu::Dialect_Length;
  using ordinal = cpu::ordinal;
  using Dialect_Ranges = cpu::Dialect_Ranges;
  using Dialect_GatherRow = cpu::Dialect_GatherRow;
  using Dialect_Input = cpu::Dialect_Input;
  using Dialect_Put = cpu::Dialect_Put;
  using Dialect_welfordOp = cpu::WelfordOp;
  using Dialect_fieldOp = cpu::FieldOp;
};

struct FormOwners : OpConversionPattern<cpu::parallel> {
  FormOwners(TypeConverter &converter, MLIRContext *ctx, const CallFacts &facts)
      : OpConversionPattern(converter, ctx), facts(facts) {}

  LogicalResult matchAndRewrite(cpu::parallel row, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto fn = row->getParentOfType<func::FuncOp>();
    auto domain = mlir::cast<BlockArgument>(adaptor.getDomain());
    int64_t rank = mlir::cast<MemRefType>(domain.getType()).getRank();
    auto &old = row.getBody().front();
    SmallVector<int64_t> axes;
    int64_t memberAxis = rank - 1;
    if (auto owner = fn->getAttrOfType<IntegerAttr>("kir.owner_axis")) {
      if (rank != 2 || owner.getInt() < 0 || owner.getInt() > 1)
        return rw.notifyMatchFailure(row, "expected a rank-two projection");
      axes.push_back(owner.getInt());
      memberAxis = 1 - owner.getInt();
    } else if (rank == 1 && (!old.getOps<cpu::Dialect_Ordered>().empty() ||
                             !old.getOps<cpu::Dialect_Ranges>().empty() ||
                             !old.getOps<cpu::Dialect_ColumnSum>().empty())) {
      axes.push_back(0);
    } else {
      for (int64_t axis = 0; axis < rank - 1; ++axis)
        axes.push_back(axis);
    }
    auto *shape = facts.shapeOf(domain);
    int64_t width = -1;
    if (auto projected = projectedLayout(fn, domain.getArgNumber(), facts, true))
      width = projected[memberAxis];
    else if (shape && memberAxis >= 0 && size_t(memberAxis) < shape->size())
      width = (*shape)[memberAxis].getAsInteger().value_or(-1);
    if (width < 0)
      return rw.notifyMatchFailure(row, "expected a bounded member axis");
    Location loc = row.getLoc();
    auto space = rw.create<OrderedOwnerSpace>(
        loc, SmallVector<Value>(axes.size(), domain), rw.getDenseI64ArrayAttr(axes));
    space->setAttr(CpuRows::projectionAttr, rw.getI64IntegerAttr(width));
    Block *body = rw.createBlock(&space.getBody());
    for (size_t axis = 0; axis < axes.size(); ++axis)
      body->addArgument(rw.getIndexType(), loc);
    Value rowIndex = body->getNumArguments()
                         ? Value(body->getArgument(0))
                         : rw.create<arith::ConstantIndexOp>(loc, 0).getResult();
    auto end = rw.create<cpu::end>(loc);
    rw.eraseOp(old.getTerminator());
    rw.inlineBlockBefore(&old, end, rowIndex);
    rw.eraseOp(row);
    return success();
  }
  const CallFacts &facts;
};

bool lowerSerialTickets(cpu::parallel source, const CallFacts &facts) {
  auto matched = matchReservations(source.getBody().front());
  if (!matched.update || !matched.scatter ||
      matched.update->getAttrOfType<StringAttr>("ordering") != "relaxed" ||
      !matched.update->hasAttr("in_bounds") ||
      !matched.scatter->hasAttr("in_bounds") ||
      source->getParentOfType<func::FuncOp>()->hasAttr("kir.iteration"))
    return false;
  Value input = matched.load->getOperand(0);
  Value counters = matched.update->getOperand(0);
  Value offsets = matched.offsets->getOperand(0);
  Value routes = matched.scatter->getOperand(0);
  auto shape = facts.shapeOf(input);
  auto keys = facts.shapeOf(counters);
  auto bases = facts.shapeOf(offsets);
  if (!shape || shape->size() != 2 || !keys || keys->size() != 1)
    return false;
  auto rows = (*shape)[0].getAsInteger();
  auto width = (*shape)[1].getAsInteger();
  auto bins = keys->front().getAsInteger();
  if (source.getDomain() != input || !rows || !width || !bins ||
      *rows <= 0 || *width <= 0 ||
      *bins <= 0 || *bins > 128 || *rows > 8192 / *width)
    return false;
  // When the ticket table fits in a few cache lines, a short traversal
  // costs less than having workers acquire ownership of the same lines.
  llvm::SmallDenseSet<int64_t, 4> groups;
  for (Value view : {input, counters, offsets, routes}) {
    auto arg = dyn_cast<BlockArgument>(view);
    if (!arg || arg.getArgNumber() >= facts.arguments.size())
      return false;
    auto *record = facts.arguments[arg.getArgNumber()].getAsObject();
    auto group = record ? record->getInteger("alias_group") : std::nullopt;
    if (!group || *group < 0 || !groups.insert(*group).second)
      return false;
  }
  OpBuilder builder(source);
  Location loc = source.getLoc();
  auto task = builder.create<OrderedOwnerSpace>(
      loc, ValueRange{}, builder.getDenseI64ArrayAttr({}));
  builder.setInsertionPointToStart(&task.getBody().emplaceBlock());
  Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value one = builder.create<arith::ConstantIndexOp>(loc, 1);
  Value outer = builder.create<arith::ConstantIndexOp>(loc, *rows);
  Value members = builder.create<arith::ConstantIndexOp>(loc, *width);
  Value increment = builder.create<arith::ConstantIntOp>(loc, 1, 32);
  Value cursors, keyEnd;
  auto baseCount = bases && bases->size() == 1
                       ? bases->front().getAsInteger()
                       : std::nullopt;
  if (baseCount && *baseCount >= *bins && *rows * *width >= 2 * *bins) {
    // Combine each expert's offset and initial ticket once. The hot loop
    // advances one private cursor and uses its old value as the position.
    auto storage = builder.create<memref::AllocaOp>(
        loc, MemRefType::get({*bins}, builder.getI32Type()));
    storage->setAttr("cpu.task_private", builder.getUnitAttr());
    cursors = storage;
    keyEnd = builder.create<arith::ConstantIndexOp>(loc, *bins);
    builder.create<scf::ForOp>(
        loc, zero, keyEnd, one, ValueRange{},
        [&](OpBuilder &b, Location at, Value bin, ValueRange) {
          Value ticket = b.create<memref::LoadOp>(at, counters, bin);
          Value offset = b.create<memref::LoadOp>(at, offsets, bin);
          Value position = b.create<arith::AddIOp>(at, offset, ticket);
          b.create<memref::StoreOp>(at, position, cursors, bin);
          b.create<scf::YieldOp>(at);
        });
  }
  builder.create<scf::ForOp>(
      loc, zero, outer, one, ValueRange{},
      [&](OpBuilder &b, Location loc, Value row, ValueRange) {
        Value base = b.create<arith::MulIOp>(loc, row, members);
        b.create<scf::ForOp>(
            loc, zero, members, one, ValueRange{},
            [&](OpBuilder &b, Location loc, Value member, ValueRange) {
              Value key = b.create<memref::LoadOp>(loc, input, ValueRange{row, member});
              Value bin = b.create<arith::IndexCastOp>(loc, b.getIndexType(), key);
              Value table = cursors ? cursors : counters;
              Value cursor = b.create<memref::LoadOp>(loc, table, bin);
              Value next = b.create<arith::AddIOp>(loc, cursor, increment);
              b.create<memref::StoreOp>(loc, next, table, bin);
              Value position = cursor;
              if (!cursors) {
                Value offset = b.create<memref::LoadOp>(loc, offsets, bin);
                position = b.create<arith::AddIOp>(loc, offset, cursor);
              }
              Value dest = b.create<arith::IndexCastOp>(loc, b.getIndexType(), position);
              Value ordinal = b.create<arith::AddIOp>(loc, base, member);
              Value payload = b.create<arith::IndexCastOp>(loc, b.getI32Type(), ordinal);
              auto store = b.create<memref::StoreOp>(loc, payload, routes, dest);
              store->setAttr("cpu.in_bounds", b.getUnitAttr());
              b.create<scf::YieldOp>(loc);
            });
        b.create<scf::YieldOp>(loc);
      });
  if (cursors)
    builder.create<scf::ForOp>(
        loc, zero, keyEnd, one, ValueRange{},
        [&](OpBuilder &b, Location at, Value bin, ValueRange) {
          Value cursor = b.create<memref::LoadOp>(at, cursors, bin);
          Value offset = b.create<memref::LoadOp>(at, offsets, bin);
          Value ticket = b.create<arith::SubIOp>(at, cursor, offset);
          Value initial = b.create<memref::LoadOp>(at, counters, bin);
          // At most 8192 tickets can be issued, so the changed bins are
          // identifiable even if the i32 addition crosses its signed limit.
          Value changed = b.create<arith::CmpIOp>(
              at, arith::CmpIPredicate::ne, ticket, initial);
          auto publish = b.create<scf::IfOp>(at, changed, false);
          b.create<scf::YieldOp>(at);
          OpBuilder::InsertionGuard guard(b);
          b.setInsertionPoint(publish.thenYield());
          b.create<memref::StoreOp>(at, ticket, counters, bin);
        });
  builder.create<cpu::end>(loc);
  source.erase();
  return true;
}

struct SegmentStore : OpConversionPattern<cpu::Dialect_Ordered> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(cpu::Dialect_Ordered op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!op.getValue().hasOneUse() || op.getTerms().front().getNumArguments() != 2 ||
        !op.getTerms().front().getArgument(1).use_empty())
      return rw.notifyMatchFailure(op, "expected a scalar term and one publication");
    auto write = mlir::dyn_cast<cpu::write>(*op.getValue().getUsers().begin());
    if (!write || mlir::cast<MemRefType>(write.getView().getType()).getRank() != 1)
      return rw.notifyMatchFailure(op, "expected a scalar segment output");
    Location loc = op.getLoc();
    Value row = adaptor.getOwner();
    auto [begin, end] = segmentBounds(rw, loc, adaptor.getOffsets(), row);
    Value step = rw.create<arith::ConstantIndexOp>(loc, 1);
    Value seed = rw.create<arith::ConstantFloatOp>(loc, APFloat(0.f), rw.getF32Type());
    auto loop = rw.create<scf::ForOp>(loc, begin, end, step, seed);
    loop->setAttr("cpu.segment_member", rw.getUnitAttr());
    if (bitEnumContainsAll(flags(op), arith::FastMathFlags::reassoc))
      loop->setAttr("kir.reassociate", rw.getUnitAttr());
    rw.setInsertionPointToEnd(loop.getBody());
    auto term = rw.create<scf::YieldOp>(loc, loop.getRegionIterArgs());
    rw.inlineBlockBefore(&op.getTerms().front(), term,
                         ValueRange{loop.getInductionVar(), step});
    rw.eraseOp(term);
    rw.setInsertionPoint(write);
    rw.replaceOpWithNewOp<memref::StoreOp>(write, loop.getResult(0),
                                          write.getView(), ValueRange{row});
    rw.eraseOp(op);
    return success();
  }
};

struct SegmentLoad : OpConversionPattern<cpu::Dialect_MemberLoad> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(cpu::Dialect_MemberLoad op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    SmallVector<Value> indices;
    for (Value coordinate : adaptor.getCoordinates()) {
      if (!coordinate.getType().isIndex())
        coordinate = rw.create<arith::IndexCastOp>(op.getLoc(), rw.getIndexType(),
                                                   coordinate);
      indices.push_back(coordinate);
    }
    rw.replaceOpWithNewOp<memref::LoadOp>(op, adaptor.getSource(), indices);
    return success();
  }
};

struct ColumnStore : OpConversionPattern<cpu::Dialect_ColumnSum> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(cpu::Dialect_ColumnSum op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!op.getCounts().hasOneUse())
      return rw.notifyMatchFailure(op, "expected one column publication");
    Operation *user = *op.getCounts().getUsers().begin();
    auto convert = dyn_cast<cpu::cast>(user);
    if (convert && convert.getResult().hasOneUse())
      user = *convert.getResult().getUsers().begin();
    auto write = dyn_cast<cpu::write>(user);
    auto space = op->getParentOfType<OrderedOwnerSpace>();
    if (!write || !space || space.getBody().front().getNumArguments() != 1)
      return rw.notifyMatchFailure(op, "expected one owner per published column");
    Location loc = op.getLoc();
    Value column = space.getBody().front().getArgument(0);
    Value source = adaptor.getSource();
    Value begin = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value end = rw.createOrFold<memref::DimOp>(loc, source, 0);
    Value step = rw.create<arith::ConstantIndexOp>(loc, 1);
    Value zero = rw.create<arith::ConstantIntOp>(loc, 0, 32);
    auto loop = rw.create<scf::ForOp>(
        loc, begin, end, step, zero,
        [&](OpBuilder &b, Location loc, Value row, ValueRange carry) {
          Value value = b.create<memref::LoadOp>(loc, source, ValueRange{row, column});
          Value sum = b.create<arith::AddIOp>(loc, carry.front(), value);
          b.create<scf::YieldOp>(loc, sum);
        });
    loop->setAttr("cpu.column_sum", rw.getUnitAttr());
    rw.setInsertionPoint(write);
    Value result = loop.getResult(0);
    if (convert)
      result = Cast{}(rw, convert, getElementTypeOrSelf(convert.getResult().getType()),
                      result);
    rw.replaceOpWithNewOp<memref::StoreOp>(write, result, write.getView(),
                                          ValueRange{column});
    if (convert)
      rw.eraseOp(convert);
    rw.eraseOp(op);
    return success();
  }
};

struct PrivateTickets : OpConversionPattern<cpu::Dialect_Ticket> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(cpu::Dialect_Ticket op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto space = op->getParentOfType<OrderedOwnerSpace>();
    auto width = space->getAttrOfType<IntegerAttr>(CpuRows::projectionAttr).getInt();
    if (width <= 0 || !op->hasAttr("in_bounds"))
      return rw.notifyMatchFailure(op, "ticket storage needs a bounded member domain");
    Location loc = op.getLoc();
    Value extent = rw.create<arith::ConstantIndexOp>(loc, width);
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value step = rw.create<arith::ConstantIndexOp>(loc, 1);
    Value buffer = rw.create<memref::AllocaOp>(
        loc, MemRefType::get({width}, rw.getI32Type()));
    rw.create<scf::ForOp>(loc, zero, extent, step, ValueRange{},
                         [&](OpBuilder &b, Location loc, Value i, ValueRange) {
      DenseMap<Value, Value> points;
      Value key = point(b, loc, adaptor.getKey(), i, points);
      Value idx = b.create<arith::IndexCastOp>(loc, b.getIndexType(), key);
      Value ticket = b.create<OrderedOwnerAtomic>(
          loc, rw.getI32Type(), adaptor.getBase(), ValueRange{idx, adaptor.getDelta()},
          b.getStringAttr("add"), adaptor.getOrderingAttr());
      b.create<cpu::BufferStore>(loc, ticket, buffer, i);
      b.create<scf::YieldOp>(loc);
    });
    auto type = mlir::cast<RankedTensorType>(op.getValues().getType());
    rw.replaceOp(op, generate(rw, loc, type, extent, [&](OpBuilder &b, Value i) {
      return b.create<memref::LoadOp>(loc, buffer, i).getResult();
    }));
    return success();
  }
};

struct UniformPoints : OpConversionPattern<cpu::uniform> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(cpu::uniform op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    Value seed = adaptor.getSeed();
    Value counter = adaptor.getCounter();
    auto bridge = counter.getDefiningOp<UnrealizedConversionCastOp>();
    if (bridge && bridge.getInputs().size() == 1)
      counter = bridge.getInputs().front();
    if (!seed.getType().isSignlessInteger(64) ||
        !getElementTypeOrSelf(counter.getType()).isSignlessInteger(64))
      return rw.notifyMatchFailure(op, "expected 64-bit Philox seed and counter");
    Location loc = op.getLoc();
    auto type = mlir::cast<RankedTensorType>(op.getResult().getType());
    auto extent = length(rw, loc, counter);
    rw.replaceOp(op, generate(rw, loc, type, extent, [&](OpBuilder &b, Value i) {
      DenseMap<Value, Value> points;
      Value idx = point(b, loc, counter, i, points);
      return kir::emitPhilox(b, loc, seed, idx, false,
                             [&](Value cond, Value yes, Value no) -> Value {
        return b.create<arith::SelectOp>(loc, cond, yes, no);
      });
    }));
    return success();
  }
};

struct PrivateHistogram : OpConversionPattern<cpu::Dialect_CountKeys> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(cpu::Dialect_CountKeys op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto space = op->getParentOfType<OrderedOwnerSpace>();
    auto extent = space->getAttrOfType<IntegerAttr>(CpuRows::projectionAttr).getInt();
    auto write = op.getCounts().hasOneUse()
                     ? dyn_cast<cpu::write>(*op.getCounts().getUsers().begin())
                     : cpu::write{};
    if (extent <= 0 || !write)
      return rw.notifyMatchFailure(op, "expected a nonempty private bin extent");
    Location loc = op.getLoc();
    Value source = adaptor.getSource();
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    Value step = rw.create<arith::ConstantIndexOp>(loc, 1);
    Value bins = rw.create<arith::ConstantIndexOp>(loc, extent);
    Value span = rw.create<arith::ConstantIndexOp>(loc, op.getSpan());
    Value length = rw.createOrFold<memref::DimOp>(loc, source, 0);
    Value begin = rw.create<arith::MulIOp>(loc, adaptor.getOwner(), span);
    Value end = rw.create<arith::MinSIOp>(
        loc, rw.create<arith::AddIOp>(loc, begin, span), length);
    Value initial = rw.create<arith::ConstantIntOp>(loc, 0, 32);
    Value one = rw.create<arith::ConstantIntOp>(loc, 1, 32);
    Value buffer = rw.create<memref::AllocaOp>(
        loc, MemRefType::get({extent}, rw.getI32Type()));
    rw.create<scf::ForOp>(loc, zero, bins, step, ValueRange{},
                         [&](OpBuilder &b, Location loc, Value bin, ValueRange) {
      b.create<cpu::BufferStore>(loc, initial, buffer, bin);
      b.create<scf::YieldOp>(loc);
    });
    rw.create<scf::ForOp>(loc, begin, end, step, ValueRange{},
                         [&](OpBuilder &b, Location loc, Value point, ValueRange) {
      Value key = b.create<memref::LoadOp>(loc, source, point);
      Value inRange;
      if (auto type = dyn_cast<FloatType>(key.getType())) {
        auto compare = (type.getWidth() == 64 || extent > (1 << 24))
                           ? b.getF64Type()
                           : b.getF32Type();
        if (type != compare)
          key = b.create<arith::ExtFOp>(loc, compare, key);
        auto fp = [&](double value) -> Value {
          return b.create<arith::ConstantOp>(loc, b.getFloatAttr(compare, value));
        };
        Value orderedLow =
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, key, fp(-1));
        Value orderedHigh =
            b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, key,
                                   fp(std::min<int64_t>(extent, int64_t{1} << 31)));
        inRange = b.create<arith::AndIOp>(loc, orderedLow, orderedHigh);
      } else {
        if (!key.getType().isIndex())
          key = b.create<arith::IndexCastOp>(loc, b.getIndexType(), key);
        inRange = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, key, bins);
      }
      b.create<scf::IfOp>(loc, inRange, [&](OpBuilder &b, Location loc) {
        if (isa<FloatType>(key.getType())) {
          key = b.create<arith::FPToSIOp>(loc, b.getI32Type(), key);
          key = b.create<arith::IndexCastOp>(loc, b.getIndexType(), key);
        }
        Value old = b.create<cpu::BufferLoad>(loc, b.getI32Type(), buffer, key);
        Value count = b.create<arith::AddIOp>(loc, old, one);
        b.create<cpu::BufferStore>(loc, count, buffer, key);
        b.create<scf::YieldOp>(loc);
      });
      b.create<scf::YieldOp>(loc);
    });
    Value view = write.getView();
    auto indices = coordinates<CpuRows>(write, view, bins);
    if (failed(indices))
      return rw.notifyMatchFailure(op, "private bins disagree with their publication");
    auto axis = llvm::find(*indices, bins) - indices->begin();
    rw.setInsertionPoint(write);
    rw.create<scf::ForOp>(loc, zero, bins, step, ValueRange{},
                         [&](OpBuilder &b, Location loc, Value bin, ValueRange) {
      Value count = b.create<cpu::BufferLoad>(loc, b.getI32Type(), buffer, bin);
      (*indices)[axis] = bin;
      b.create<memref::StoreOp>(loc, count, view, *indices);
      b.create<scf::YieldOp>(loc);
    });
    rw.eraseOp(write);
    rw.eraseOp(op);
    return success();
  }
};

// Resolve the virtual row views against the physical call ABI before owner
// layout and disjointness are decided. Broadcasts and permutations then use
// ordinary memref coordinates throughout the rest of the CPU path.
LogicalResult bindProjectedRows(func::FuncOp fn, OrderedOwnerSpace space,
                                const CallFacts &facts) {
  auto publicABI = fn->getAttrOfType<StringAttr>("kir.public_abi");
  if (!fn->hasAttr("kir.iteration") || !publicABI)
    return success();
  auto signature = llvm::json::parse(publicABI.getValue());
  if (!signature)
    return fn.emitError() << llvm::toString(signature.takeError());
  auto *entries = signature->getAsArray();
  if (!entries || entries->size() != fn.getNumArguments())
    return fn.emitError("projection and public signature disagree");

  SmallVector<AffineMap> maps(fn.getNumArguments());
  SmallVector<unsigned> sources;
  SmallVector<Type> types(fn.getArgumentTypes());
  for (BlockArgument binding : fn.getArguments()) {
    unsigned slot = binding.getArgNumber();
    auto source = fn.getArgAttrOfType<IntegerAttr>(slot, "kir.source");
    auto indexing = fn.getArgAttrOfType<AffineMapAttr>(slot, "kir.indexing");
    auto sourceSlot = source ? source.getInt() : int64_t(slot);
    if (sourceSlot < 0 || size_t(sourceSlot) >= fn.getNumArguments())
      return fn.emitError("projection refers to an absent public slot");
    sources.push_back(sourceSlot);
    if (indexing)
      maps[slot] = indexing.getValue();
    auto type = dyn_cast<MemRefType>(binding.getType());
    if (!type)
      continue;
    auto *shape = facts.shapeOf(binding);
    if (!shape)
      return fn.emitError("missing physical shape for projected view");
    SmallVector<int64_t> extents;
    for (const auto &extent : *shape) {
      auto size = extent.getAsInteger();
      if (!size || *size < 0)
        return fn.emitError("invalid physical shape for projected view");
      extents.push_back(*size);
    }
    auto layout = StridedLayoutAttr::get(
        fn.getContext(), ShapedType::kDynamic,
        SmallVector<int64_t>(extents.size(), ShapedType::kDynamic));
    types[slot] = MemRefType::get(extents, type.getElementType(), layout);
  }

  SmallVector<Value> domain;
  SmallVector<int64_t> axes;
  for (auto [view, logicalAxis] : llvm::zip_equal(space.getViews(), space.getAxes())) {
    unsigned slot = mlir::cast<BlockArgument>(view).getArgNumber();
    int64_t axis = logicalAxis;
    if (auto map = maps[slot]) {
      auto expression = getAffineDimExpr(logicalAxis, fn.getContext());
      auto physical = llvm::find(map.getResults(), expression);
      if (physical == map.getResults().end())
        return space.emitOpError("owner dimension needs a direct physical axis");
      axis = physical - map.getResults().begin();
    }
    domain.push_back(fn.getArgument(sources[slot]));
    axes.push_back(axis);
  }

  auto accesses = space.walk([&](Operation *op) {
    auto load = dyn_cast<memref::LoadOp>(op);
    auto store = dyn_cast<memref::StoreOp>(op);
    if (!load && !store)
      return WalkResult::advance();
    Value view = load ? load.getMemref() : store.getMemref();
    auto capture = dyn_cast<BlockArgument>(view);
    if (!capture || capture.getOwner() != &fn.front())
      return WalkResult::advance();
    unsigned slot = capture.getArgNumber();
    auto map = maps[slot];
    if (!map)
      return WalkResult::advance();
    auto indices = load ? load.getIndices() : store.getIndices();
    SmallVector<Value> operands;
    if (store)
      operands.push_back(store.getValue());
    operands.push_back(fn.getArgument(sources[slot]));
    bool scalarProjection = fn.getArgAttr(slot, "kir.owner_projection") &&
                            indices.size() == 1 && map.getNumResults() == 1;
    OpBuilder builder(op);
    for (AffineExpr expr : map.getResults()) {
      if (auto dim = dyn_cast<AffineDimExpr>(expr);
          dim && (scalarProjection || dim.getPosition() < indices.size())) {
        operands.push_back(indices[scalarProjection ? 0 : dim.getPosition()]);
      } else if (auto constant = dyn_cast<AffineConstantExpr>(expr)) {
        operands.push_back(builder.create<arith::ConstantIndexOp>(
            op->getLoc(), constant.getValue()));
      } else {
        op->emitError("owner access needs a direct view projection");
        return WalkResult::interrupt();
      }
    }
    op->setOperands(operands);
    return WalkResult::advance();
  });
  if (accesses.wasInterrupted())
    return failure();
  space->setOperands(domain);
  space.setAxesAttr(DenseI64ArrayAttr::get(fn.getContext(), axes));
  for (auto [arg, type] : llvm::zip_equal(fn.getArguments(), types)) {
    unsigned slot = arg.getArgNumber();
    arg.setType(type);
    fn.removeArgAttr(slot, "kir.indexing");
    fn.removeArgAttr(slot, "kir.source");
    fn.removeArgAttr(slot, "kir.owner_projection");
  }
  fn.setType(FunctionType::get(fn.getContext(), types, fn.getResultTypes()));
  fn->setAttr("kir.abi", publicABI);
  fn->removeAttr("kir.iteration");
  fn->removeAttr("kir.owner_axis");
  return success();
}

void preferContiguousOutputOwners(OrderedOwnerSpace space, const CallFacts &facts) {
  Block &owner = space.getBody().front();
  auto loops = owner.getOps<scf::ForOp>();
  if (owner.getNumArguments() != 1 || !llvm::hasSingleElement(loops) ||
      space.getAxes() != ArrayRef<int64_t>{0})
    return;
  auto loop = *loops.begin();
  if (loop.getNumRegionIterArgs() || loop.getBody()->getOperations().size() != 3 ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1 ||
      llvm::any_of(owner.without_terminator(), [&](Operation &op) {
        return &op != loop.getOperation() && !isa<arith::ConstantOp>(op);
      }))
    return;
  auto read = dyn_cast<memref::LoadOp>(loop.getBody()->front());
  auto write = dyn_cast<memref::StoreOp>(loop.getBody()->front().getNextNode());
  Value row = owner.getArgument(0), col = loop.getInductionVar();
  if (!read || !write || write.getValue() != read ||
      !llvm::equal(read.getIndices(), ValueRange{row, col}) ||
      !llvm::equal(write.getIndices(), ValueRange{col, row}) ||
      space.getViews().front() != read.getMemref())
    return;
  auto source = dyn_cast<BlockArgument>(read.getMemref());
  auto dest = dyn_cast<BlockArgument>(write.getMemref());
  if (!source || !dest || source == dest ||
      source.getArgNumber() >= facts.arguments.size() ||
      dest.getArgNumber() >= facts.arguments.size())
    return;
  auto *in = facts.arguments[source.getArgNumber()].getAsObject();
  auto *out = facts.arguments[dest.getArgNumber()].getAsObject();
  if (!in || !out)
    return;
  auto a = in->getInteger("alias_group"), b = out->getInteger("alias_group");
  auto *inShape = in->getArray("shape"), *outShape = out->getArray("shape");
  auto *outStrides = out->getArray("strides");
  if (!a || !b || *a < 0 || *b < 0 || a == b ||
      !inShape || !outShape || !outStrides || inShape->size() != 2 ||
      outShape->size() != 2 || outStrides->size() != 2 ||
      (*outStrides)[1].getAsInteger() != 1 ||
      (*inShape)[0] != (*outShape)[1] || (*inShape)[1] != (*outShape)[0] ||
      (*outShape)[0].getAsInteger() != getConstantIntValue(loop.getUpperBound()))
    return;
  auto columns = (*outShape)[1].getAsInteger();
  auto rowStride = (*outStrides)[0].getAsInteger();
  if (!columns || !rowStride || *rowStride < *columns || *columns <= 0)
    return;
  unsigned elementBits = read.getType().getIntOrFloatBitWidth();
  if (!elementBits || *rowStride % (512 / std::gcd(512u, elementBits)) == 0)
    return;
  // Give tasks complete, contiguous output rows when the row pitch cuts
  // through a cache line. Neighboring source rows otherwise update the same
  // dirty lines for nearly every column of the transpose.
  OpBuilder builder(loop);
  loop.getUpperBoundMutable().assign(
      builder.create<arith::ConstantIndexOp>(loop.getLoc(), *columns).getResult());
  read.getIndicesMutable().assign(ValueRange{col, row});
  write.getIndicesMutable().assign(ValueRange{row, col});
  space.getViewsMutable().assign(dest);
  space->setAttr(CpuRows::projectionAttr, builder.getI64IntegerAttr(*columns));
}

// The calibration measures launch, join and bandwidth for the bound team.
// Estimate the cost of adding workers to the serial SIMD sweep.
bool preferSerialColumnFold(const compilerinfra::TargetProfile &profile,
                            const RowMachine &machine, double bytes,
                            int64_t packets) {
  if (machine.workers <= 1 || packets <= 1)
    return true;
  auto rate = [&](StringRef name, StringRef unit) -> std::optional<double> {
    auto *fact = profile.services.facts.find(name);
    if (!fact || fact->unit != unit)
      return std::nullopt;
    auto value = fact->value.getAsNumber();
    return value && *value > 0 ? value : std::nullopt;
  };
  auto launch = rate("launch", "ns"), join = rate("sync", "ns");
  auto bandwidth = rate("read_1_private_bw", "B/ns");
  if (!launch || !join || !bandwidth)
    return false;
  double workerOverhead = (*launch + *join) / (machine.workers - 1);
  double serialWork = bytes * machine.workers / *bandwidth;
  for (int64_t workers = 2; workers <= std::min(machine.workers, packets);
       ++workers) {
    double work = serialWork * llvm::divideCeil(packets, workers) / packets;
    if (work + (workers - 1) * workerOverhead < serialWork)
      return false;
  }
  return true;
}

void keepSmallColumnFoldTogether(OrderedOwnerSpace space, const CallFacts &facts,
                                 const RowMachine &machine,
                                 const compilerinfra::TargetProfile &profile) {
  Block &owner = space.getBody().front();
  auto folds = owner.getOps<scf::ForOp>();
  auto stores = owner.getOps<memref::StoreOp>();
  if (owner.getNumArguments() != 1 || !llvm::hasSingleElement(folds) ||
      !llvm::hasSingleElement(stores))
    return;
  auto fold = *folds.begin();
  auto store = *stores.begin();
  auto convert = store.getValue().getDefiningOp<arith::SIToFPOp>();
  Value integer = convert ? convert.getIn() : store.getValue();
  if (!fold->hasAttr("cpu.column_sum") || !fold->hasOneUse() ||
      integer != fold.getResult(0) ||
      !llvm::equal(store.getIndices(), owner.getArguments()))
    return;
  auto load = dyn_cast<memref::LoadOp>(fold.getBody()->front());
  auto source = load ? dyn_cast<BlockArgument>(load.getMemref()) : BlockArgument{};
  auto output = dyn_cast<BlockArgument>(store.getMemref());
  if (!source || !output || source == output ||
      source.getArgNumber() >= facts.arguments.size() ||
      output.getArgNumber() >= facts.arguments.size())
    return;
  auto *in = facts.arguments[source.getArgNumber()].getAsObject();
  auto *out = facts.arguments[output.getArgNumber()].getAsObject();
  auto *inStrides = in ? in->getArray("strides") : nullptr;
  auto *outStrides = out ? out->getArray("strides") : nullptr;
  auto sourceAlias = in ? in->getInteger("alias_group") : std::nullopt;
  auto outputAlias = out ? out->getInteger("alias_group") : std::nullopt;
  auto rows = getConstantIntValue(fold.getUpperBound());
  auto *shape = facts.shapeOf(output);
  auto columns = shape && shape->size() == 1
                     ? shape->front().getAsInteger()
                     : std::nullopt;
  int64_t lanes = machine.vectorBits / 32;
  if (!sourceAlias || !outputAlias || *sourceAlias < 0 || *outputAlias < 0 ||
      sourceAlias == outputAlias || !inStrides || inStrides->size() != 2 ||
      inStrides->back().getAsInteger() != 1 ||
      !outStrides || outStrides->size() != 1 ||
      outStrides->front().getAsInteger() != 1 || !rows || *rows <= 0 ||
      !columns || *columns <= 0 || lanes < 4 || *columns % lanes)
    return;
  double bytes = double(*columns) * (double(*rows) + 1) * sizeof(int32_t);
  if (bytes > machine.l1CacheBytes / 2. ||
      !preferSerialColumnFold(profile, machine, bytes, *columns / lanes))
    return;
  if (llvm::any_of(owner.getArgument(0).getUsers(), [&](Operation *op) {
        return op != load.getOperation() && op != store.getOperation();
      }))
    return;
  OpBuilder b(fold);
  Value end = b.create<arith::ConstantIndexOp>(fold.getLoc(), *columns);
  auto outer = b.create<scf::ForOp>(fold.getLoc(), fold.getLowerBound(), end,
                                    fold.getStep());
  outer->setAttr("cpu.column_packets", b.getI64IntegerAttr(lanes));
  fold->moveBefore(outer.getBody()->getTerminator());
  if (convert)
    convert->moveBefore(outer.getBody()->getTerminator());
  store->moveBefore(outer.getBody()->getTerminator());
  owner.getArgument(0).replaceAllUsesWith(outer.getInductionVar());
  owner.eraseArgument(0);
  space.getViewsMutable().clear();
  space.setAxesAttr(b.getDenseI64ArrayAttr({}));
}

struct ConvertRows : PassWrapper<ConvertRows, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertRows)
  ConvertRows(const CallFacts &facts, const RowMachine *machine,
              const compilerinfra::TargetProfile &profile)
      : facts(facts), machine(machine), profile(profile) {}
  explicit ConvertRows(const ConvertRows &other)
      : facts(other.facts), machine(other.machine), profile(other.profile) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<CpuDialect, arith::ArithDialect, math::MathDialect,
                    memref::MemRefDialect, scf::SCFDialect, tensor::TensorDialect>();
  }
  void runOnOperation() override {
    auto fn = getOperation();
    if (fn.empty() || !isa<cpu::parallel>(fn.front().front()))
      return;
    MLIRContext &ctx = getContext();
    auto rows = mlir::cast<cpu::parallel>(fn.front().front());
    if (lowerSerialTickets(rows, facts))
      return;
    for (auto uniform : rows.getBody().getOps<cpu::uniform>()) {
      auto seed = dyn_cast<BlockArgument>(uniform.getSeed());
      if (seed && seed.getOwner() == &fn.front() && seed.getType().isUnsignedInteger(64))
        seed.setType(IntegerType::get(&ctx, 64));
    }
    fn.setType(FunctionType::get(&ctx, fn.front().getArgumentTypes(), fn.getResultTypes()));
    ConversionTarget target(ctx);
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
    target.addIllegalOp<cpu::parallel, cpu::read, cpu::write, cpu::cast, cpu::add,
                        cpu::sub, cpu::mul, cpu::div, cpu::exp, cpu::sqrt, cpu::rsqrt,
                        cpu::sum, cpu::max_num, cpu::WelfordOp, cpu::FieldOp,
                        cpu::constant, cpu::OwnerReadOp, cpu::OwnerWriteOp,
                        cpu::Dialect_ColumnSum, cpu::Dialect_CountKeys,
                        cpu::Dialect_ScanSum, cpu::Dialect_WriteOffsets,
                        cpu::Dialect_PrefixScatter, cpu::Dialect_ColumnsI32,
                        cpu::Dialect_Ordered, cpu::Dialect_Term, cpu::Dialect_MemberLoad,
                        cpu::Dialect_Length, cpu::Dialect_Ranges, cpu::Dialect_GatherRow,
                        cpu::Dialect_Input, cpu::Dialect_Put, cpu::Dialect_Ticket,
                        cpu::ordinal, cpu::uniform, cpu::Dialect_Different,
                        cpu::select, cpu::gtOp, cpu::andOp, cpu::xorOp, cpu::shlOp,
                        cpu::shrOp, cpu::maximum>();
    TypeConverter converter;
    converter.addConversion([](Type type) { return type; });
    RewritePatternSet patterns(&ctx);
    patterns.add<FormOwners>(converter, &ctx, facts);
    patterns.add<
        Read<CpuRows>, Write<CpuRows>, ReadOwner<CpuRows>, WriteOwner<CpuRows>,
        Constant<CpuRows>, Scan<CpuRows>, ColumnStore, PrivateHistogram, PrivateTickets,
        SegmentStore, SegmentLoad, SegmentTerm<CpuRows>, SegmentLength<CpuRows>,
        MemberIndex<CpuRows>, GatherRow<CpuRows>, Gather<CpuRows>, FillRanges<CpuRows>,
        Ordinal<CpuRows>, UniformPoints, ScatterUnique<CpuRows>,
        Welford<CpuRows>, SummaryField<CpuRows>,
        Pointwise<cpu::andOp, BitAnd>, Pointwise<cpu::select, Select>,
        Pointwise<cpu::xorOp, IntegerBinary<arith::XOrIOp>>,
        Pointwise<cpu::shlOp, IntegerBinary<arith::ShLIOp>>,
        Pointwise<cpu::shrOp, IntegerBinary<arith::ShRUIOp>>,
        Pointwise<cpu::gtOp, Compare<arith::CmpFPredicate::OGT, arith::CmpIPredicate::sgt>>,
        Pointwise<cpu::Dialect_Different,
                  Compare<arith::CmpFPredicate::UNE, arith::CmpIPredicate::ne>>,
        Pointwise<cpu::maximum, Binary<arith::MaximumFOp, arith::MaxSIOp>>,
        Pointwise<cpu::cast, Cast>, Pointwise<cpu::add, Add>,
        Pointwise<cpu::sub, Binary<arith::SubFOp, arith::SubIOp>>,
        Pointwise<cpu::mul, Binary<arith::MulFOp, arith::MulIOp>>,
        Pointwise<cpu::div, Binary<arith::DivFOp, arith::DivSIOp>>,
        Pointwise<cpu::exp, Unary<math::ExpOp>>, Pointwise<cpu::sqrt, Unary<math::SqrtOp>>,
        Pointwise<cpu::rsqrt, Unary<math::RsqrtOp>>, Fold<cpu::sum, Add>,
        Fold<cpu::max_num, MaxNum, true>>(converter, &ctx);
    if (failed(applyPartialConversion(fn, target, std::move(patterns))))
      return signalPassFailure();
    auto space = mlir::cast<OrderedOwnerSpace>(fn.front().front());
    RewritePatternSet cleanup(&ctx);
    for (auto *dialect : ctx.getLoadedDialects())
      dialect->getCanonicalizationPatterns(cleanup);
    for (auto op : ctx.getRegisteredOperations())
      op.getCanonicalizationPatterns(cleanup, &ctx);
    GreedyRewriteConfig config;
    config.fold = false;
    config.cseConstants = false;
    if (failed(applyPatternsGreedily(space.getBody(), std::move(cleanup), config)) ||
        failed(bindProjectedRows(fn, space, facts)))
      return signalPassFailure();
    preferContiguousOutputOwners(space, facts);
    if (machine)
      keepSmallColumnFoldTogether(space, facts, *machine, profile);
  }
  const CallFacts &facts;
  const RowMachine *machine;
  const compilerinfra::TargetProfile &profile;
};
} // namespace

void addRowToOwnerPass(OpPassManager &pm, const compilerinfra::TargetProfile &profile) {
  if (auto *facts = profile.services.get<CallFacts>())
    pm.addNestedPass<func::FuncOp>(
        std::make_unique<ConvertRows>(*facts, profile.services.get<RowMachine>(),
                                      profile));
}
} // namespace intentdsl::cpu
