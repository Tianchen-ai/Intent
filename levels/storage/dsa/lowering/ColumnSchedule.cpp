#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/MathExtras.h"
#include <numeric>

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
using namespace mlir;
namespace {
struct View {
  Value base;
  DenseI64ArrayAttr shape, strides;
};

std::optional<View> boundView(func::FuncOp fn, Value value) {
  auto arg = dyn_cast<BlockArgument>(value);
  if (!arg || arg.getOwner() != &fn.front())
    return {};
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.shape");
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), "block.strides");
  if (!shape || !strides || shape.size() != strides.size())
    return {};
  return View{value, shape, strides};
}

Type element(Value buffer) {
  return cast<MemRefType>(buffer.getType()).getElementType();
}
} // namespace

LogicalResult materializeColumnOwnerSchedule(
    func::FuncOp fn, const compilerinfra::TargetProfile &profile,
    RewriterBase &b) {
  auto &space = fn.front().front();
  auto &owner = space.getRegion(0).front();
  if (owner.getNumArguments() != 1 || space.hasAttr("dsa.product_tile") ||
      space.hasAttr("dsa.vector_pool"))
    return success();
  auto write = dyn_cast_or_null<memref::StoreOp>(owner.getTerminator()->getPrevNode());
  auto loop = write ? write.getValue().getDefiningOp<scf::ForOp>() : scf::ForOp();
  if (!loop || !loop->hasAttr("kir.reassociate") || loop.getNumResults() != 1 ||
      !loop.getResult(0).hasOneUse() || !loop.getResult(0).getType().isF32() ||
      !llvm::equal(write.getIndices(), owner.getArguments()) ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()) ||
      !matchPattern(loop.getInitArgs().front(), m_PosZeroFloat()))
    return success();
  auto depth = getConstantIntValue(loop.getUpperBound());
  auto output = boundView(fn, write.getMemref());
  auto caps = profile.services.get<LocalSupply>();
  if (!depth || *depth < 2 || !output || output->shape.size() != 1 ||
      output->strides[0] != 1 || !caps || caps->alignment <= 0 ||
      caps->consumers <= 0)
    return success();
  for (Operation &site : owner.without_terminator())
    if (&site != loop.getOperation() && &site != write.getOperation() &&
        !isa<arith::ConstantOp>(site))
      return success();
  auto sum = cast<scf::YieldOp>(loop.getBody()->getTerminator())
                 .getOperand(0).getDefiningOp<arith::AddFOp>();
  Value iter = loop.getRegionIterArgs().front();
  if (!sum || !iter.hasOneUse() ||
      (sum.getLhs() != iter && sum.getRhs() != iter))
    return success();
  Value term = sum.getLhs() == iter ? sum.getRhs() : sum.getLhs();
  if (!term.getDefiningOp() || term.getDefiningOp()->getBlock() != loop.getBody() ||
      isa<arith::ConstantOp>(term.getDefiningOp()))
    return success();
  auto alias = [&](Value base) -> IntegerAttr {
    return fn.getArgAttrOfType<IntegerAttr>(cast<BlockArgument>(base).getArgNumber(),
                                           "block.alias_group");
  };
  int64_t columns = output->shape[0];
  auto launch = space.getAttrOfType<DenseI64ArrayAttr>("dsa.owner_launch");
  if (columns < 1 || columns > INT32_MAX || !launch || launch.size() != 2 ||
      launch[0] != columns || launch[1] != 1)
    return success();
  Value row = loop.getInductionVar(), col = owner.getArgument(0);
  int64_t laneAlignment = std::lcm<int64_t>(32, caps->alignment / 2);
  int64_t lanes = llvm::alignTo(llvm::divideCeil(columns, caps->consumers),
                               laneAlignment);
  if (columns < laneAlignment || lanes > INT32_MAX)
    return success();
  SmallVector<std::pair<Value, Type>> buffers, rowBuffers;
  llvm::DenseSet<Value> columnValues, rowDependent;
  bool hasRowDependentCompute = false;
  for (auto &site : loop.getBody()->without_terminator()) {
    if (&site == sum.getOperation() || isa<arith::ConstantOp>(site))
      continue;
    if (site.getNumResults() != 1)
      return success();
    Value result = site.getResult(0);
    if (auto read = dyn_cast<memref::LoadOp>(site)) {
      auto input = boundView(fn, read.getMemref());
      int64_t elemBytes =
          llvm::divideCeil(read.getType().getIntOrFloatBitWidth(), 8u);
      if (!input || input->shape.empty() || !alias(input->base) || !alias(output->base) ||
          alias(input->base).getInt() < 0 || alias(output->base).getInt() < 0 ||
          alias(input->base) == alias(output->base) || input->shape[0] < *depth ||
          input->strides[0] < 0 ||
          uint64_t(input->strides[0]) * uint64_t(elemBytes) > INT32_MAX ||
          !isa<FloatType>(read.getType()))
        return success();
      if (llvm::equal(read.getIndices(), ValueRange{row}) &&
          input->shape.size() == 1) {
        rowBuffers.push_back({result, read.getType()});
        rowDependent.insert(result);
        continue;
      }
      if (!llvm::equal(read.getIndices(), ValueRange{row, col}) ||
          input->shape.size() != 2 || input->shape[1] < columns ||
          input->strides[1] != 1)
        return success();
    } else {
      if (!isa<arith::ExtFOp, arith::MulFOp, arith::SubFOp, arith::AddFOp>(site) ||
          !result.getType().isF32() ||
          !llvm::any_of(site.getOperands(), [&](Value v) { return columnValues.contains(v); }))
        return success();
      for (Value operand : site.getOperands()) {
        auto def = operand.getDefiningOp();
        if (!def || def->getBlock() != loop.getBody())
          return success();
        if (rowDependent.contains(operand)) {
          rowDependent.insert(result);
          hasRowDependentCompute = true;
        }
      }
    }
    columnValues.insert(result);
    if (result != term)
      buffers.push_back({result, result.getType()});
  }
  if (!columnValues.contains(term))
    return success();

  int64_t limit = std::min(caps->capacity, caps->budget);
  auto bytesFor = [&](int64_t width, int64_t height) -> int64_t {
    int64_t total = 3 * llvm::alignTo(width * 4, caps->alignment) +
                    llvm::alignTo(height * width * 4, caps->alignment);
    for (auto [value, type] : buffers)
      total += llvm::alignTo(
          height * width * llvm::divideCeil(type.getIntOrFloatBitWidth(), 8u),
          caps->alignment);
    for (auto [value, type] : rowBuffers)
      total += llvm::alignTo(
          height * llvm::divideCeil(type.getIntOrFloatBitWidth(), 8u),
          caps->alignment);
    return total;
  };
  int64_t targetRows = std::min<int64_t>(*depth, 16);
  while (lanes > laneAlignment && bytesFor(lanes, targetRows) > limit)
    lanes = llvm::alignTo(lanes / 2, laneAlignment);
  int64_t fixed = 3 * llvm::alignTo(lanes * 4, caps->alignment);
  if (limit <= fixed)
    return success();
  int64_t perRow = lanes * 4;
  for (auto [value, type] : buffers)
    perRow += lanes * llvm::divideCeil(type.getIntOrFloatBitWidth(), 8u);
  for (auto [value, type] : rowBuffers)
    perRow += llvm::divideCeil(type.getIntOrFloatBitWidth(), 8u);
  int64_t rows = std::min<int64_t>(*depth, (limit - fixed) / perRow);
  while (rows >= 2 && bytesFor(lanes, rows) > limit)
    --rows;
  if (rows < 2)
    return success();
  int64_t jobs = llvm::divideCeil(columns, lanes);
  Location loc = space.getLoc();
  LocalMemory layout(fn);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(&space);
  auto schedule = b.create<OwnerScheduleOp>(loc, jobs * lanes, lanes,
                                             caps->consumers, 0, 0);
  b.createBlock(&schedule.getBody());
  Type i64 = b.getI64Type();
  auto participant = b.create<ParticipantRangeOp>(loc, i64, i64, i64, false);
  auto alloc = [&](StringRef name, Type type, int64_t length) -> Value {
    layout.privateBuffer(name, type, length);
    auto mem = MemRefType::get({length}, type, AffineMap{}, b.getStringAttr("private"));
    return b.create<LocalAllocOp>(loc, mem, length);
  };
  llvm::DenseMap<Value, Value> slots, rowSlots;
  for (auto [i, entry] : llvm::enumerate(buffers))
    slots[entry.first] =
        alloc("column_input_" + std::to_string(i), entry.second, rows * lanes);
  for (auto [i, entry] : llvm::enumerate(rowBuffers))
    rowSlots[entry.first] =
        alloc("column_row_" + std::to_string(i), entry.second, rows);
  Value panel = alloc("column_panel", b.getF32Type(), rows * lanes);
  slots[term] = panel;
  Value totals = alloc("column_totals", b.getF32Type(), lanes);
  Value partials = alloc("column_partials", b.getF32Type(), lanes);
  Value castScratch = alloc("column_cast", b.getF32Type(), lanes);
  auto number = [&](int64_t n) -> Value {
    return b.create<arith::ConstantIntOp>(loc, n, 64);
  };
  auto index = [&](Value v) -> Value {
    return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
  };
  auto wide = [&](Value v) -> Value {
    return b.create<arith::IndexCastOp>(loc, i64, v);
  };
  auto address = [&](Value base, ValueRange coords, ArrayRef<int64_t> pitches,
                     StringRef memory) -> Value {
    SmallVector<Value> strides;
    for (auto pitch : pitches)
      strides.push_back(number(pitch));
    auto type = MemRefType::get({ShapedType::kDynamic}, element(base), AffineMap{},
                                b.getStringAttr(memory));
    return b.create<LinearAddressOp>(loc, type, base, coords, strides);
  };
  auto forRange = [&](Value lb, Value ub, Value step, auto body) {
    b.create<scf::ForOp>(loc, index(lb), index(ub), index(step), ValueRange{},
        [&](OpBuilder &at, Location, Value iv, ValueRange) {
          OpBuilder::InsertionGuard guard(b);
          b.restoreInsertionPoint(at.saveInsertionPoint());
          body(wide(iv));
          b.create<scf::YieldOp>(loc);
        });
  };
  Value zero = number(0), one = number(1), width = number(lanes);
  Value height = number(rows), count = number(*depth);
  Value panelElements = number(rows * lanes);
  auto zeroOf = [&](Type type) -> Value {
    return b.create<arith::ConstantOp>(loc, b.getZeroAttr(type));
  };
  forRange(participant.getId(), participant.getLimit(), participant.getStride(),
      [&](Value job) {
        Value first = b.create<arith::MulIOp>(loc, job, width);
        Value remaining = b.create<arith::SubIOp>(loc, number(columns), first);
        Value live = b.create<arith::MinUIOp>(loc, remaining, width);
        b.create<LocalFillOp>(loc, totals, width, zeroOf(b.getF32Type()));
        if (columns % lanes) {
          for (auto &site : loop.getBody()->without_terminator())
            if (auto read = dyn_cast<memref::LoadOp>(site)) {
              auto view = *boundView(fn, read.getMemref());
              if (view.shape.size() == 2)
                b.create<LocalFillOp>(loc, slots.lookup(read.getResult()),
                                      panelElements, zeroOf(read.getType()));
            }
        }
        b.create<FenceOp>(loc, FenceScope::Compute);
        forRange(zero, count, height, [&](Value start) {
          Value rest = b.create<arith::SubIOp>(loc, count, start);
          Value batch = b.create<arith::MinUIOp>(loc, rest, height);
          Value addRows = b.create<arith::SubIOp>(loc, batch, one);
          Value batchLanes = b.create<arith::MulIOp>(loc, batch, width);
          bool filledBroadcastRow = false;
          for (auto &site : loop.getBody()->without_terminator()) {
            auto read = dyn_cast<memref::LoadOp>(site);
            if (!read)
              continue;
            auto view = *boundView(fn, read.getMemref());
            if (view.shape.size() == 1 && view.strides[0] == 0) {
              Value src = address(view.base, zero, view.strides, "external");
              Value val = b.create<LoadElementOp>(loc, read.getType(), src, zero);
              b.create<LocalFillOp>(loc, rowSlots.lookup(read.getResult()), batch, val);
              filledBroadcastRow = true;
            }
          }
          if (filledBroadcastRow)
            b.create<FenceOp>(loc, FenceScope::Compute);
          bool issuedTransfer = false;
          for (auto &site : loop.getBody()->without_terminator()) {
            auto read = dyn_cast<memref::LoadOp>(site);
            if (!read)
              continue;
            auto view = *boundView(fn, read.getMemref());
            if (view.shape.size() == 1) {
              if (view.strides[0] == 0)
                continue;
              Value dst = rowSlots.lookup(read.getResult());
              Value src = address(view.base, start, view.strides, "external");
              if (view.strides[0] == 1)
                b.create<TransferOp>(loc, dst, src, batch, true);
              else
                b.create<StridedTransferOp>(loc, dst, src, one, one,
                                            number(view.strides[0]), addRows, true);
              issuedTransfer = true;
            } else {
              Value dst = slots.lookup(read.getResult());
              Value src = address(view.base, {start, first}, view.strides, "external");
              b.create<StridedTransferOp>(loc, dst, src, live, width,
                                          number(view.strides[0]), addRows, true);
              issuedTransfer = true;
            }
          }
          if (issuedTransfer)
            b.create<FenceOp>(loc, FenceScope::Transfer);
          llvm::DenseMap<Value, Value> batchInputs(slots);
          for (auto &site : loop.getBody()->without_terminator()) {
            if (&site == sum.getOperation() || isa<memref::LoadOp>(site))
              continue;
            Value result = site.getResult(0);
            if (auto c = dyn_cast<arith::ConstantOp>(site)) {
              batchInputs[result] = b.create<arith::ConstantOp>(loc, c.getValue());
            } else if (!rowDependent.contains(result)) {
              SmallVector<Value> operands;
              for (Value v : site.getOperands())
                operands.push_back(batchInputs.lookup(v));
              emitLocalMap(b, site, batchInputs.lookup(result), batchLanes, true,
                           operands, {},
                           isa<arith::ExtFOp>(site) ? castScratch : Value{});
            }
          }
          if (hasRowDependentCompute) {
            b.create<FenceOp>(loc, FenceScope::Compute);
            forRange(zero, batch, one, [&](Value j) {
              llvm::DenseMap<Value, Value> rowInputs(batchInputs);
              for (auto &site : loop.getBody()->without_terminator()) {
                if (&site == sum.getOperation())
                  continue;
                Value result = site.getResult(0);
                if (auto read = dyn_cast<memref::LoadOp>(site)) {
                  auto view = *boundView(fn, read.getMemref());
                  if (view.shape.size() == 1)
                    rowInputs[result] = b.create<LoadElementOp>(
                        loc, read.getType(), rowSlots.lookup(result), j);
                } else if (rowDependent.contains(result)) {
                  SmallVector<Value> operands;
                  for (Value v : site.getOperands()) {
                    if (columnValues.contains(v))
                      operands.push_back(
                          address(slots.lookup(v), j, {lanes}, "private"));
                    else
                      operands.push_back(rowInputs.lookup(v));
                  }
                  Value dst =
                      address(slots.lookup(result), j, {lanes}, "private");
                  emitLocalMap(b, site, dst, width, true, operands, {},
                               isa<arith::ExtFOp>(site) ? castScratch
                                                        : Value{});
                }
              }
            });
            b.create<FenceOp>(loc, FenceScope::Compute);
          } else {
            b.create<FenceOp>(loc, FenceScope::Compute);
          }
          b.create<ColumnSumOp>(loc, partials, panel, batch, width);
          emitLocalMap(b, *sum, totals, width, true, {totals, partials});
          b.create<FenceOp>(loc, FenceScope::Compute);
        });
        Value dst = address(output->base, first, output->strides, "external");
        b.create<TransferOp>(loc, dst, totals, live, false);
        b.create<FenceOp>(loc, FenceScope::Transfer);
      });
  b.eraseOp(&space);
  return layout.bind(fn, true);
}
} // namespace intentdsl::dsa
