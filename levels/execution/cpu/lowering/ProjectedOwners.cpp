#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/Philox.h"
#include "intentdsl/levels/algorithm/kir/ir/ProjectedLayout.h"
#include "intentdsl/levels/algorithm/kir/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/Domain.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "intentdsl/levels/structured/shared/ir/MemberProjection.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include <numeric>

#define GET_OP_CLASSES
#include "intentdsl/levels/algorithm/kir/Ops.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::cpu {
namespace {
using namespace mlir;
using namespace shared::rows;

struct CpuMembers {
  static constexpr llvm::StringLiteral projectionAttr = "cpu.row_projection";
  static constexpr llvm::StringLiteral momentsAttr = "cpu.moments";
  static constexpr llvm::StringLiteral momentSampleAttr = "cpu.moment_sample";
  static constexpr bool convertsScanCast = true;
  static constexpr bool linearCompact = true;
  static bool isPublicationCast(Operation *op) {
    auto map = dyn_cast<kir::Map>(op);
    return map && map.getOpcode() == "cast";
  }
  using OrderedOwnerSpace = cpu::OrderedOwnerSpace;
  using read = kir::MemberRead;
  using write = kir::MemberWrite;
  using OrderedSliceWrite = cpu::OrderedSliceWrite;
  using OrderedSliceRead = cpu::OrderedSliceRead;
  using OrderedLaneSplat = cpu::OrderedLaneSplat;
  using OwnerReadOp = kir::OwnerRead;
  using OwnerWriteOp = kir::OwnerWrite;
  using Dialect_ColumnSum = kir::MemberColumnSum;
  using Dialect_ScanSum = kir::MemberScan;
  using Dialect_PrefixScatter = kir::MemberCompact;
  using Dialect_ColumnsI32 = kir::MemberIndex;
  using Dialect_WriteOffsets = kir::MemberOffsets;
  using ordinal = kir::MemberOrdinal;
  using Dialect_Input = kir::MemberGather;
  using Dialect_Put = kir::MemberScatter;
  using Dialect_welfordOp = kir::MemberMoments;
  using Dialect_fieldOp = kir::MomentField;
};

// A serial traversal keeps a small ticket table private to one task.
bool formSerialTickets(kir::OrderedOwnerSpace source, const CallFacts &facts) {
  Block &body = source.getBody().front();
  auto tickets = body.getOps<kir::MemberTicket>();
  auto scatters = body.getOps<kir::MemberScatter>();
  auto gathers = body.getOps<kir::MemberGather>();
  if (!llvm::hasSingleElement(tickets) || !llvm::hasSingleElement(scatters) ||
      !llvm::hasSingleElement(gathers) ||
      source->getParentOfType<func::FuncOp>()->hasAttr("kir.iteration"))
    return false;
  auto ticket = *tickets.begin();
  auto scatter = *scatters.begin();
  auto gather = *gathers.begin();
  auto load = ticket.getKey().getDefiningOp<kir::MemberRead>();
  auto position = scatter.getKey().getDefiningOp<kir::Map>();
  auto ordinal = scatter.getValue().getDefiningOp<kir::MemberOrdinal>();
  if (!load || !position || position.getOpcode() != "add" || !ordinal ||
      position.getInputs()[0] != gather.getValues() ||
      position.getInputs()[1] != ticket.getValues() ||
      gather.getKey() != load.getResult() ||
      getConstantIntValue(ticket.getDelta()) != 1 ||
      ticket.getOrdering() != "relaxed" || !ticket.getInBounds() ||
      !scatter.getInBounds() ||
      llvm::any_of(body.without_terminator(), [&](Operation &op) {
        return &op != load.getOperation() && &op != ticket.getOperation() &&
               &op != scatter.getOperation() && &op != gather.getOperation() &&
               &op != position.getOperation() && &op != ordinal.getOperation() &&
               !isa<arith::ConstantOp>(op);
      }))
    return false;
  Value input = load.getView();
  Value counters = ticket.getBase();
  Value offsets = gather.getBase();
  Value routes = scatter.getBase();
  auto shape = facts.shapeOf(input);
  auto keys = facts.shapeOf(counters);
  auto bases = facts.shapeOf(offsets);
  if (!shape || shape->size() != 2 || !keys || keys->size() != 1)
    return false;
  auto rows = (*shape)[0].getAsInteger();
  auto width = (*shape)[1].getAsInteger();
  auto bins = keys->front().getAsInteger();
  if (!llvm::equal(source.getViews(), ValueRange{input}) || !rows || !width || !bins ||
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

struct SegmentStore : OpConversionPattern<kir::MemberSegmentSum> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(kir::MemberSegmentSum op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto &termBody = op.getTerms().front();
    auto term = dyn_cast<kir::MemberSegmentYield>(termBody.getTerminator());
    if (!op.getValue().hasOneUse() || termBody.getNumArguments() != 1 || !term)
      return rw.notifyMatchFailure(op, "expected a scalar term and one publication");
    auto write = mlir::dyn_cast<kir::MemberWrite>(*op.getValue().getUsers().begin());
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
    auto placeholder = rw.create<scf::YieldOp>(loc, loop.getRegionIterArgs());
    rw.inlineBlockBefore(&termBody, placeholder, loop.getInductionVar());
    rw.eraseOp(placeholder);
    rw.setInsertionPoint(write);
    rw.replaceOpWithNewOp<memref::StoreOp>(write, loop.getResult(0),
                                          write.getView(), ValueRange{row});
    rw.eraseOp(op);
    return success();
  }
};

struct AccumulateSegmentTerm : OpConversionPattern<kir::MemberSegmentYield> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(kir::MemberSegmentYield op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto loop = dyn_cast<scf::ForOp>(op->getParentOp());
    if (!loop || loop.getNumRegionIterArgs() != 1)
      return rw.notifyMatchFailure(op, "expected a segment accumulator");
    Value sum = rw.create<arith::AddFOp>(
        op.getLoc(), loop.getRegionIterArgs().front(), adaptor.getValue());
    rw.replaceOpWithNewOp<scf::YieldOp>(op, sum);
    return success();
  }
};

struct ColumnStore : OpConversionPattern<kir::MemberColumnSum> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(kir::MemberColumnSum op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    if (!op.getCounts().hasOneUse())
      return rw.notifyMatchFailure(op, "expected one column publication");
    Operation *user = *op.getCounts().getUsers().begin();
    auto convert = dyn_cast<kir::Map>(user);
    if (convert && convert.getOpcode() == "cast" && convert.getValue().hasOneUse())
      user = *convert.getValue().getUsers().begin();
    else
      convert = {};
    auto write = dyn_cast<kir::MemberWrite>(user);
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
      result = Cast{}(rw, convert, getElementTypeOrSelf(convert.getValue().getType()),
                      result);
    rw.replaceOpWithNewOp<memref::StoreOp>(write, result, write.getView(),
                                          ValueRange{column});
    if (convert)
      rw.eraseOp(convert);
    rw.eraseOp(op);
    return success();
  }
};

struct PrivateTickets : OpConversionPattern<kir::MemberTicket> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(kir::MemberTicket op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto space = op->getParentOfType<OrderedOwnerSpace>();
    auto width = space->getAttrOfType<IntegerAttr>(CpuMembers::projectionAttr).getInt();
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

bool isUnitRampTensor(Value value) {
  while (true) {
    if (auto cast = value.getDefiningOp<tensor::CastOp>()) {
      value = cast.getSource();
      continue;
    }
    if (auto bridge = value.getDefiningOp<UnrealizedConversionCastOp>();
        bridge && bridge.getInputs().size() == 1) {
      value = bridge.getInputs().front();
      continue;
    }
    break;
  }
  auto gen = value.getDefiningOp<tensor::GenerateOp>();
  if (!gen || gen.getBody().empty() ||
      gen.getBody().front().getNumArguments() != 1)
    return false;
  Block &block = gen.getBody().front();
  Value iv = block.getArgument(0);
  auto invariant = [&](Value v) {
    return v.getParentRegion() != &gen.getBody() ||
           matchPattern(v, m_Constant());
  };
  auto isUnitExpr = [&](auto &self, Value expr) -> bool {
    if (expr == iv)
      return true;
    Operation *def = expr.getDefiningOp();
    if (!def || def->getParentRegion() != &gen.getBody())
      return false;
    if (auto ext = dyn_cast<tensor::ExtractOp>(def))
      return ext.getIndices().size() == 1 && ext.getIndices().front() == iv &&
             isUnitRampTensor(ext.getTensor());
    if (auto cast = dyn_cast<arith::IndexCastOp>(def))
      return ((cast.getIn().getType().isIndex() &&
               cast.getType().isSignlessInteger(64)) ||
              (cast.getIn().getType().isSignlessInteger(64) &&
               cast.getType().isIndex())) &&
             self(self, cast.getIn());
    if (auto cast = dyn_cast<arith::IndexCastUIOp>(def))
      return ((cast.getIn().getType().isIndex() &&
               cast.getType().isSignlessInteger(64)) ||
              (cast.getIn().getType().isSignlessInteger(64) &&
               cast.getType().isIndex())) &&
             self(self, cast.getIn());
    if (auto add = dyn_cast<arith::AddIOp>(def)) {
      if (!add.getType().isIndex() && !add.getType().isSignlessInteger(64))
        return false;
      return (invariant(add.getLhs()) && self(self, add.getRhs())) ||
             (invariant(add.getRhs()) && self(self, add.getLhs()));
    }
    return false;
  };
  return isUnitExpr(isUnitExpr, block.back().getOperand(0));
}

std::array<Value, 4> emitPhiloxQuad(OpBuilder &b, Location loc, Value seed,
                                    Value ctr, bool wideningMultiply) {
  auto word = [&](uint32_t v) -> Value {
    return b.create<arith::ConstantIntOp>(loc, v, 32);
  };
  auto shift64 = [&](Value x, unsigned s) -> Value {
    return b.create<arith::ShRUIOp>(
        loc, x, b.create<arith::ConstantIntOp>(loc, s, 64));
  };
  auto low = [&](Value x) -> Value {
    return b.create<arith::TruncIOp>(loc, b.getI32Type(), x);
  };
  Value x = low(ctr), y = low(shift64(ctr, 32)), z = word(0), w = word(0),
        k0 = low(seed), k1 = low(shift64(seed, 32));
  for (unsigned round = 0; round < 10; ++round) {
    auto product = [&](Value n, uint32_t m) -> std::pair<Value, Value> {
      if (wideningMultiply) {
        Value wide = b.create<arith::ExtUIOp>(loc, b.getI64Type(), n);
        Value factor = b.create<arith::ConstantIntOp>(loc, m, 64);
        Value full = b.create<arith::MulIOp>(loc, wide, factor);
        return {low(shift64(full, 32)), low(full)};
      }
      auto hi = [&](Value v) -> Value {
        return b.create<arith::ShRUIOp>(loc, v, word(16));
      };
      auto lo = [&](Value v) -> Value {
        return b.create<arith::AndIOp>(loc, v, word(65535));
      };
      auto mul = [&](Value a, uint32_t c) -> Value {
        return b.create<arith::MulIOp>(loc, a, word(c));
      };
      auto add = [&](Value a, Value c) -> Value {
        return b.create<arith::AddIOp>(loc, a, c);
      };
      Value a = hi(n), d = lo(n);
      Value cross = add(mul(a, m & 65535), hi(mul(d, m & 65535)));
      Value high = add(add(mul(a, m >> 16), hi(cross)),
                       hi(add(lo(cross), mul(d, m >> 16))));
      return {high, mul(n, m)};
    };
    auto left = product(x, 0xd2511f53), right = product(z, 0xcd9e8d57);
    x = b.create<arith::XOrIOp>(loc, right.first,
                                b.create<arith::XOrIOp>(loc, y, k0));
    z = b.create<arith::XOrIOp>(loc, left.first,
                                b.create<arith::XOrIOp>(loc, w, k1));
    y = right.second;
    w = left.second;
    k0 = b.create<arith::AddIOp>(loc, k0, word(0x9e3779b9));
    k1 = b.create<arith::AddIOp>(loc, k1, word(0xbb67ae85));
  }
  Value scale = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0x1p-24f));
  Value shift8 = word(8);
  auto toUniform = [&](Value bits) -> Value {
    Value mant = b.create<arith::ShRUIOp>(loc, bits, shift8);
    return b.create<arith::MulFOp>(
        loc, b.create<arith::SIToFPOp>(loc, b.getF32Type(), mant), scale);
  };
  return {toUniform(x), toUniform(y), toUniform(z), toUniform(w)};
}

struct UniformPoints : OpConversionPattern<kir::MemberUniform> {
  UniformPoints(TypeConverter &converter, MLIRContext *ctx, bool wideningMultiply)
      : OpConversionPattern(converter, ctx), wideningMultiply(wideningMultiply) {}
  LogicalResult matchAndRewrite(kir::MemberUniform op, OpAdaptor adaptor,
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
    auto space = op->getParentOfType<OrderedOwnerSpace>();
    auto widthAttr =
        space ? space->getAttrOfType<IntegerAttr>(CpuMembers::projectionAttr)
              : IntegerAttr{};
    int64_t width = widthAttr ? widthAttr.getInt() : 0;
    if (width >= 16 && width * int64_t(sizeof(float)) <= 16384 &&
        getConstantIntValue(extent) == width && isUnitRampTensor(counter)) {
      int64_t activeBlocks = (width + 6) / 4;
      int64_t paddedBlocks = llvm::alignTo(activeBlocks, 16);
      auto allocPrivate = [&](int64_t n) -> Value {
        auto buf = rw.create<memref::AllocaOp>(
            loc, MemRefType::get({n}, rw.getF32Type()));
        buf->setAttr("cpu.task_private", rw.getUnitAttr());
        return buf.getResult();
      };
      std::array<Value, 4> lanes = {
          allocPrivate(paddedBlocks), allocPrivate(paddedBlocks),
          allocPrivate(paddedBlocks), allocPrivate(paddedBlocks)};
      Value staged = allocPrivate(4 * activeBlocks);

      Value c0 = rw.create<arith::ConstantIndexOp>(loc, 0);
      Value c1 = rw.create<arith::ConstantIndexOp>(loc, 1);
      Value c2 = rw.create<arith::ConstantIndexOp>(loc, 2);
      Value c3 = rw.create<arith::ConstantIndexOp>(loc, 3);
      Value c4 = rw.create<arith::ConstantIndexOp>(loc, 4);
      Value cActive = rw.create<arith::ConstantIndexOp>(loc, activeBlocks);
      Value cPadded = rw.create<arith::ConstantIndexOp>(loc, paddedBlocks);

      DenseMap<Value, Value> points0;
      Value base = point(rw, loc, counter, c0, points0);
      Value c3_64 = rw.create<arith::ConstantIntOp>(loc, 3, 64);
      Value cMask4 = rw.create<arith::ConstantIntOp>(loc, -4, 64);
      Value c2_64 = rw.create<arith::ConstantIntOp>(loc, 2, 64);
      Value shift = rw.create<arith::IndexCastOp>(
          loc, rw.getIndexType(), rw.create<arith::AndIOp>(loc, base, c3_64));
      Value alignedBase = rw.create<arith::AndIOp>(loc, base, cMask4);

      rw.create<scf::ForOp>(
          loc, c0, cPadded, c1, ValueRange{},
          [&](OpBuilder &b, Location at, Value blk, ValueRange) {
            Value blk64 = b.create<arith::IndexCastOp>(at, b.getI64Type(), blk);
            Value byteStep = b.create<arith::ShLIOp>(at, blk64, c2_64);
            Value blockIdx = b.create<arith::AddIOp>(at, alignedBase, byteStep);
            Value ctr = b.create<arith::ShRUIOp>(at, blockIdx, c2_64);
            auto quad = emitPhiloxQuad(b, at, seed, ctr, wideningMultiply);
            for (unsigned r = 0; r < 4; ++r)
              b.create<memref::StoreOp>(at, quad[r], lanes[r], ValueRange{blk});
            b.create<scf::YieldOp>(at);
          });

      rw.create<scf::ForOp>(
          loc, c0, cActive, c1, ValueRange{},
          [&](OpBuilder &b, Location at, Value blk, ValueRange) {
            Value baseOff = b.create<arith::MulIOp>(at, blk, c4);
            Value off1 = b.create<arith::AddIOp>(at, baseOff, c1);
            Value off2 = b.create<arith::AddIOp>(at, baseOff, c2);
            Value off3 = b.create<arith::AddIOp>(at, baseOff, c3);
            Value u0 = b.create<memref::LoadOp>(at, lanes[0], ValueRange{blk});
            Value u1 = b.create<memref::LoadOp>(at, lanes[1], ValueRange{blk});
            Value u2 = b.create<memref::LoadOp>(at, lanes[2], ValueRange{blk});
            Value u3 = b.create<memref::LoadOp>(at, lanes[3], ValueRange{blk});
            b.create<memref::StoreOp>(at, u0, staged, ValueRange{baseOff});
            b.create<memref::StoreOp>(at, u1, staged, ValueRange{off1});
            b.create<memref::StoreOp>(at, u2, staged, ValueRange{off2});
            b.create<memref::StoreOp>(at, u3, staged, ValueRange{off3});
            b.create<scf::YieldOp>(at);
          });

      rw.replaceOp(op, generate(rw, loc, type, extent, [&](OpBuilder &b, Value i) {
        Value idx = b.create<arith::AddIOp>(loc, i, shift);
        return b.create<memref::LoadOp>(loc, staged, ValueRange{idx}).getResult();
      }));
      return success();
    }
    rw.replaceOp(op, generate(rw, loc, type, extent, [&](OpBuilder &b, Value i) {
      DenseMap<Value, Value> points;
      Value idx = point(b, loc, counter, i, points);
      return kir::emitPhilox(b, loc, seed, idx, false,
                             [&](Value cond, Value yes, Value no) -> Value {
        return b.create<arith::SelectOp>(loc, cond, yes, no);
      }, wideningMultiply);
    }));
    return success();
  }

private:
  bool wideningMultiply;
};

struct PrivateHistogram : OpConversionPattern<kir::MemberHistogram> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(kir::MemberHistogram op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto space = op->getParentOfType<OrderedOwnerSpace>();
    auto extent = space->getAttrOfType<IntegerAttr>(CpuMembers::projectionAttr).getInt();
    auto write = op.getCounts().hasOneUse()
                     ? dyn_cast<kir::MemberWrite>(*op.getCounts().getUsers().begin())
                     : kir::MemberWrite{};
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
    auto indices = coordinates<CpuMembers>(write, view, bins);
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
  space->setAttr(CpuMembers::projectionAttr, builder.getI64IntegerAttr(*columns));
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

struct FormProjectedOwner : OpConversionPattern<kir::OrderedOwnerSpace> {
  FormProjectedOwner(TypeConverter &converter, MLIRContext *ctx, int64_t width)
      : OpConversionPattern(converter, ctx), width(width) {}

  LogicalResult matchAndRewrite(kir::OrderedOwnerSpace source, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    auto owner = rw.create<OrderedOwnerSpace>(source.getLoc(), adaptor.getViews(),
                                              source.getAxesAttr());
    owner->setAttr(CpuMembers::projectionAttr, rw.getI64IntegerAttr(width));
    rw.inlineRegionBefore(source.getBody(), owner.getBody(), owner.getBody().end());
    rw.eraseOp(source);
    return success();
  }
  int64_t width;
};

struct FormOwnerEnd : OpConversionPattern<kir::OwnerEnd> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(kir::OwnerEnd op, OpAdaptor,
                                ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<cpu::end>(op);
    return success();
  }
};

struct MaterializeMemberProjection
    : PassWrapper<MaterializeMemberProjection, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MaterializeMemberProjection)
  explicit MaterializeMemberProjection(const compilerinfra::TargetProfile &profile)
      : profile(profile) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<kir::KirDialect, CpuDialect, arith::ArithDialect,
                    math::MathDialect, memref::MemRefDialect, scf::SCFDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() override {
    auto fn = getOperation();
    if (fn.empty() || fn.front().empty())
      return;
    auto source = dyn_cast<kir::OrderedOwnerSpace>(fn.front().front());
    if (!source || !source->hasAttr("kir.member_projection"))
      return;
    auto *facts = profile.services.get<CallFacts>();
    if (!facts) {
      source.emitOpError("missing call facts for member projection");
      return signalPassFailure();
    }
    if (formSerialTickets(source, *facts))
      return;

    auto slot = domainSlot(fn);
    if (slot < 0 || size_t(slot) >= fn.getNumArguments() ||
        !isa<MemRefType>(fn.getArgument(slot).getType())) {
      source.emitOpError("expected a bound member projection view");
      return signalPassFailure();
    }
    auto domain = fn.getArgument(slot);
    auto rank = mlir::cast<MemRefType>(domain.getType()).getRank();
    auto ownerAxis = fn->getAttrOfType<IntegerAttr>("kir.owner_axis");
    int64_t memberAxis = ownerAxis ? 1 - ownerAxis.getInt() : rank - 1;
    auto *shape = facts->shapeOf(domain);
    int64_t width = -1;
    if (memberAxis >= 0 && memberAxis < rank) {
      if (auto projected = projectedLayout(fn, slot, *facts, true))
        width = projected[memberAxis];
      else if (shape && size_t(memberAxis) < shape->size())
        width = (*shape)[memberAxis].getAsInteger().value_or(-1);
    }
    if (width < 0) {
      source.emitOpError("expected a bounded member axis");
      return signalPassFailure();
    }

    auto &ctx = getContext();
    for (auto uniform : source.getBody().getOps<kir::MemberUniform>()) {
      auto seed = dyn_cast<BlockArgument>(uniform.getSeed());
      if (seed && seed.getOwner() == &fn.front() && seed.getType().isUnsignedInteger(64))
        seed.setType(IntegerType::get(&ctx, 64));
    }
    fn.setType(FunctionType::get(&ctx, fn.front().getArgumentTypes(), fn.getResultTypes()));

    // Legalize member expressions before binding projected views to the call
    // ABI. The patterns use the logical member extent and the owner indices.
    ConversionTarget target(ctx);
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
    target.addIllegalOp<kir::OrderedOwnerSpace, kir::OwnerEnd,
                        kir::MemberRead, kir::MemberWrite, kir::OwnerRead,
                        kir::OwnerWrite, kir::MemberSum, kir::MemberMaxNum,
                        kir::MemberMoments, kir::MomentField, kir::MemberColumnSum,
                        kir::MemberHistogram, kir::MemberScan, kir::MemberOffsets,
                        kir::MemberCompact, kir::MemberIndex, kir::MemberSegmentSum,
                        kir::MemberSegmentYield, kir::MemberGather, kir::MemberScatter,
                        kir::MemberTicket, kir::MemberOrdinal, kir::MemberUniform>();
    target.addDynamicallyLegalOp<kir::Map>(
        [](kir::Map map) { return !map->hasAttr("kir.member_projection"); });
    TypeConverter converter;
    converter.addConversion([](Type type) { return type; });
    RewritePatternSet patterns(&ctx);
    patterns.add<FormProjectedOwner>(converter, &ctx, width);
    patterns.add<UniformPoints>(converter, &ctx, profile.features.count("avx2") != 0);
    patterns.add<FormOwnerEnd, Read<CpuMembers>, Write<CpuMembers>, ReadOwner<CpuMembers>,
                 WriteOwner<CpuMembers>, Scan<CpuMembers>, ColumnStore,
                 PrivateHistogram, PrivateTickets, SegmentStore, AccumulateSegmentTerm,
                 MemberIndex<CpuMembers>,
                 Gather<CpuMembers>, Ordinal<CpuMembers>,
                 ScatterUnique<CpuMembers>, Welford<CpuMembers>, SummaryField<CpuMembers>,
                 FormMemberMap<kir::Map>, Fold<kir::MemberSum, Add>,
                 Fold<kir::MemberMaxNum, MaxNum, true>>(converter, &ctx);
    if (failed(applyPartialConversion(source, target, std::move(patterns))))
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
        failed(bindProjectedRows(fn, space, *facts)))
      return signalPassFailure();
    preferContiguousOutputOwners(space, *facts);
    if (auto *machine = profile.services.get<RowMachine>())
      keepSmallColumnFoldTogether(space, *facts, *machine, profile);
  }
  const compilerinfra::TargetProfile &profile;
};
} // namespace

void materializeMemberProjection(OpPassManager &pm,
                                 const compilerinfra::TargetProfile &profile) {
  pm.addNestedPass<func::FuncOp>(std::make_unique<MaterializeMemberProjection>(profile));
}
} // namespace intentdsl::cpu
