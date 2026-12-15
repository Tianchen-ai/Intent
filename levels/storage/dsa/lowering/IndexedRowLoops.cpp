#include "PhiloxStrip.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/MathExtras.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace intentdsl::dsa {
void addScalarRowStripPatterns(mlir::RewritePatternSet &, mlir::scf::ForOp,
                               mlir::Value, int64_t, LocalMemory &, int64_t &, int64_t);
void promoteLocalRowScans(mlir::scf::ForOp, mlir::Value, int64_t, LocalMemory &,
                          int64_t &, int64_t,
                          const compilerinfra::NumericalOptions &);
namespace {
using namespace mlir;

// Accept packed, independently owned rows. Check all uses because a different
// participant must not be able to observe the temporarily resident updates.
std::optional<int64_t> packedRow(func::FuncOp fn, Value base, Value row,
                                 int64_t rows) {
  auto arg = dyn_cast<BlockArgument>(base);
  if (!arg || arg.getOwner() != &fn.front())
    return {};
  unsigned slot = arg.getArgNumber();
  auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
  auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides");
  auto group = fn.getArgAttrOfType<IntegerAttr>(slot, "block.alias_group");
  if (!shape || shape.size() != 2 || shape[0] != rows ||
      shape[1] <= 0 || shape[1] > INT32_MAX || !strides ||
      strides.asArrayRef() != ArrayRef<int64_t>{shape[1], 1} ||
      !group || group.getInt() < 0)
    return {};
  for (unsigned other = 0; other < fn.getNumArguments(); ++other)
    if (other != slot && isa<MemRefType>(fn.getArgument(other).getType())) {
      auto alias = fn.getArgAttrOfType<IntegerAttr>(other, "block.alias_group");
      if (!alias || alias.getInt() < 0 || alias == group)
        return {};
    }
  for (Operation *use : base.getUsers()) {
    ValueRange coords;
    if (auto load = dyn_cast<memref::LoadOp>(use))
      coords = load.getIndices();
    else if (auto store = dyn_cast<memref::StoreOp>(use))
      coords = store.getIndices();
    else if (auto address = dyn_cast<LinearAddressOp>(use)) {
      auto indices = address.getCoordinates();
      auto cast = indices.size() == 1
                      ? indices.front().getDefiningOp<arith::IndexCastOp>()
                      : arith::IndexCastOp();
      if (cast && cast.getIn() == row)
        continue;
    }
    if (coords.size() != 2 || coords.front() != row)
      return {};
  }
  return shape[1];
}

// Recognize the standard view index normalization. Its input is returned only
// for an exact select of x or x + extent.
Value beforeWrap(Value coordinate, int64_t extent) {
  auto select = coordinate.getDefiningOp<arith::SelectOp>();
  auto sign = select ? select.getCondition().getDefiningOp<arith::CmpIOp>()
                     : arith::CmpIOp();
  auto wrap = select ? select.getTrueValue().getDefiningOp<arith::AddIOp>()
                     : arith::AddIOp();
  if (!sign || !wrap || sign.getPredicate() != arith::CmpIPredicate::slt ||
      !matchPattern(sign.getRhs(), m_Zero()) ||
      sign.getLhs() != select.getFalseValue() || sign.getLhs() != wrap.getLhs() ||
      getConstantIntValue(wrap.getRhs()) != extent)
    return {};
  return sign.getLhs();
}

struct IndexedLoop {
  memref::LoadOp old;
  memref::StoreOp update;
  SmallVector<memref::LoadOp> inputs;
  SmallVector<memref::StoreOp> publications;
  int64_t length, bins;
  scf::IfOp guard;
};

std::optional<IndexedLoop> matchLoop(scf::ForOp loop, func::FuncOp fn,
                                    Value row, int64_t rows) {
  auto length = getConstantIntValue(loop.getUpperBound());
  if (!length || *length < 2 || *length > UINT16_MAX ||
      loop.getNumRegionIterArgs() || !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()))
    return {};
  IndexedLoop plan{{}, {}, {}, {}, *length, 0, {}};
  SmallVector<memref::LoadOp> loads;
  SmallVector<memref::StoreOp> stores;
  if (loop.getRegion().walk([&](Operation *op) {
        if (auto load = dyn_cast<memref::LoadOp>(op))
          loads.push_back(load);
        else if (auto store = dyn_cast<memref::StoreOp>(op))
          stores.push_back(store);
        else if (!isa<scf::IfOp, scf::YieldOp>(op) && !isPure(op))
          return WalkResult::interrupt();
        return WalkResult::advance();
      }).wasInterrupted())
    return {};
  for (auto store : stores) {
    auto add = store.getValue().getDefiningOp<arith::AddIOp>();
    auto old = add && matchPattern(add.getRhs(), m_One())
                   ? add.getLhs().getDefiningOp<memref::LoadOp>()
                   : memref::LoadOp();
    if (old && old.getMemRef() == store.getMemRef() &&
        llvm::equal(old.getIndices(), store.getIndices()) &&
        old->getBlock() == store->getBlock() && old.getType().isInteger(32)) {
      if (plan.update)
        return {};
      plan.old = old;
      plan.update = store;
    }
  }
  if (!plan.update)
    return {};
  auto bins = packedRow(fn, plan.update.getMemRef(), row, rows);
  if (!bins || *bins >= *length)
    return {};
  // Publishing the complete private counter row can only replace stores on a
  // row that this owner already initialized in full.
  bool initialized = false;
  for (Operation *prior = loop->getPrevNode(); prior; prior = prior->getPrevNode()) {
    auto fill = dyn_cast<scf::ForOp>(prior);
    if (!fill || !matchPattern(fill.getLowerBound(), m_Zero()) ||
        !matchPattern(fill.getStep(), m_One()) ||
        getConstantIntValue(fill.getUpperBound()) != bins)
      continue;
    for (auto store : fill.getBody()->getOps<memref::StoreOp>())
      initialized |= store.getMemRef() == plan.update.getMemRef() &&
                     store.getIndices().back() == fill.getInductionVar();
  }
  if (!initialized)
    return {};
  plan.bins = *bins;
  Value key = plan.update.getIndices().back();
  bool guarded = false;
  if (auto branch = dyn_cast<scf::IfOp>(plan.update->getParentOp())) {
    auto check = branch.getCondition().getDefiningOp<arith::CmpIOp>();
    guarded = branch->getBlock() == loop.getBody() &&
              plan.update->getBlock() == branch.thenBlock() && check &&
              check.getPredicate() == arith::CmpIPredicate::ult &&
              check.getLhs() == key && getConstantIntValue(check.getRhs()) == bins;
  }
  Value raw = beforeWrap(key, *bins);
  auto signedKey = raw ? raw.getDefiningOp<arith::IndexCastOp>() : arith::IndexCastOp();
  auto remainder = signedKey ? signedKey.getIn().getDefiningOp<arith::RemSIOp>()
                             : arith::RemSIOp();
  bool wrapped = remainder && getConstantIntValue(remainder.getRhs()) == bins &&
                 plan.update->getBlock() == loop.getBody();
  if (!guarded && !wrapped)
    return {};
  if (guarded)
    plan.guard = cast<scf::IfOp>(plan.update->getParentOp());
  for (auto load : loads) {
    if (load == plan.old)
      continue;
    auto width = packedRow(fn, load.getMemRef(), row, rows);
    if (!width || *width < *length || load.getMemRef() == plan.old.getMemRef() ||
        load.getIndices().back() != loop.getInductionVar() ||
        !load.getType().isInteger(32))
      return {};
    plan.inputs.push_back(load);
  }
  for (auto store : stores) {
    if (store == plan.update)
      continue;
    auto width = packedRow(fn, store.getMemRef(), row, rows);
    if (!width || *width != *length || store->getBlock() != loop.getBody() ||
        !store.getValue().getType().isInteger(32) ||
        store.getMemRef() == plan.update.getMemRef() ||
        llvm::any_of(loads, [&](memref::LoadOp read) {
          return read.getMemRef() == store.getMemRef();
        }) ||
        llvm::any_of(plan.publications, [&](memref::StoreOp prior) {
          return prior.getMemRef() == store.getMemRef();
        }))
      return {};
    Value index = beforeWrap(store.getIndices().back(), *width);
    auto ticket = index ? index.getDefiningOp<arith::IndexCastOp>()
                        : arith::IndexCastOp();
    if (!ticket || ticket.getIn() != plan.old.getResult() ||
        (!plan.publications.empty() &&
         store.getIndices().back() != plan.publications.front().getIndices().back()))
      return {};
    plan.publications.push_back(store);
  }
  if (plan.inputs.empty())
    return {};
  return plan;
}

struct StageIndexedLoop : OpRewritePattern<scf::ForOp> {
  StageIndexedLoop(func::FuncOp fn, Value row, int64_t rows, scf::ForOp jobs,
                   LocalMemory &memory, int64_t &remaining, int64_t &weights,
                   int64_t alignment, bool histogram)
      : OpRewritePattern(fn.getContext()), fn(fn), row(row), rows(rows),
        jobs(jobs), memory(memory), remaining(remaining), weights(weights),
        alignment(alignment), histogram(histogram) {}

  LogicalResult matchAndRewrite(scf::ForOp loop, PatternRewriter &b) const override {
    auto owner = jobs;
    auto function = fn;
    if (loop->getBlock() != owner.getBody())
      return failure();
    auto plan = matchLoop(loop, fn, row, rows);
    if (!plan)
      return b.notifyMatchFailure(loop, "expected an independently owned bounded indexed increment");
    SmallVector<Value> inputs;
    for (auto load : plan->inputs)
      if (!llvm::is_contained(inputs, load.getMemRef()))
        inputs.push_back(load.getMemRef());
    int64_t bytes = llvm::alignTo(plan->bins * 4, alignment) +
                    inputs.size() * llvm::alignTo(plan->length * 4, alignment);
    // CNAS mtp_372 requires a multiple of 64 for both i32 LUT lengths.
    int64_t publicationLength = llvm::alignTo(plan->length, 64);
    if (!plan->publications.empty())
      bytes += plan->publications.size() *
                   llvm::alignTo(publicationLength * 4, alignment) +
               llvm::alignTo(plan->length * 4, alignment) +
               llvm::alignTo(2 * publicationLength * 4, alignment);
    // CNCC's equality histogram consumes 64 bins per WRAM filter bank and
    // counts aligned i16 words. The precondition filters lanes before the
    // narrowing, including negative i32 remainders.
    constexpr int64_t filterWords = 64 * 32;
    int64_t padded = llvm::alignTo(plan->length, 32);
    int64_t histogramBytes = llvm::alignTo(2 * padded, alignment) +
                             llvm::alignTo(2 * filterWords, alignment) +
                             llvm::alignTo(4 * plan->bins, alignment);
    bool count = histogram && plan->guard && plan->guard.getNumResults() == 0 &&
                 plan->guard.getElseRegion().empty() &&
                 plan->bins % 64 == 0 && plan->bins <= INT16_MAX &&
                 plan->publications.empty() && weights >= 2 * filterWords &&
                 llvm::all_of(plan->inputs, [&](memref::LoadOp load) {
                   return load->getBlock() == loop.getBody();
                 }) && bytes + histogramBytes <= remaining;
    if (count) {
      bytes += histogramBytes;
      weights -= 2 * filterWords;
    }
    if (bytes > remaining)
      return b.notifyMatchFailure(loop, "indexed slices exceed private storage");
    remaining -= bytes;
    auto loc = loop.getLoc();
    auto i32 = b.getI32Type();
    auto number = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 64);
    };
    auto wide = [&](Value v) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getI64Type(), v);
    };
    auto allocBuffer = [&](int64_t count, Type type, StringRef space) -> Value {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPoint(jobs);
      auto name = ("indexed_" + Twine(buffer++)).str();
      if (space == "private")
        memory.privateBuffer(name, type, count);
      else
        memory.add(name, space, type, count, 1);
      auto mem = MemRefType::get({count}, type, AffineMap{}, b.getStringAttr(space));
      return b.create<LocalAllocOp>(loc, mem, count);
    };
    auto alloc = [&](int64_t count) -> Value {
      return allocBuffer(count, i32, "private");
    };
    auto view = [&](Value base) -> Value {
      auto slot = cast<BlockArgument>(base).getArgNumber();
      int64_t pitch = function.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides")[0];
      auto type = MemRefType::get({ShapedType::kDynamic}, i32, AffineMap{},
                                  b.getStringAttr("external"));
      return b.create<LinearAddressOp>(loc, type, base, ValueRange{wide(row)},
                                      ValueRange{number(pitch)});
    };
    b.setInsertionPoint(loop);
    Value length = number(plan->length), bins = number(plan->bins);
    Value counter = view(plan->old.getMemRef()), resident = alloc(plan->bins);
    b.create<TransferOp>(loc, resident, counter, bins, false);
    llvm::SmallMapVector<Value, Value, 2> locals;
    for (Value base : inputs) {
      Value source = view(base), local = alloc(plan->length);
      locals.insert({base, local});
      b.create<TransferOp>(loc, local, source, length, false);
    }
    b.create<FenceOp>(loc, FenceScope::Transfer);
    for (auto load : plan->inputs) {
      b.setInsertionPoint(load);
      Value at = wide(loop.getInductionVar());
      b.replaceOpWithNewOp<LoadElementOp>(load, i32, locals.lookup(load.getMemRef()), at);
    }
    if (count) {
      auto i16 = b.getIntegerType(16);
      Value keys = allocBuffer(padded, i16, "private");
      Value axis = allocBuffer(filterWords, i16, "private");
      Value filters = allocBuffer(filterWords, i16, "weights");
      Value counts = alloc(plan->bins);
      b.setInsertionPoint(loop);
      Value inactive = b.create<arith::ConstantIntOp>(loc, -1, 16);
      if (padded != plan->length) {
        b.create<LocalFillOp>(loc, keys, number(padded), inactive);
        b.create<FenceOp>(loc, FenceScope::Compute);
      }
      b.setInsertionPoint(plan->guard);
      Value digit = b.create<arith::IndexCastOp>(loc, i16, plan->old.getIndices().back());
      Value encoded = b.create<arith::SelectOp>(loc, plan->guard.getCondition(),
                                                digit, inactive);
      b.create<StoreElementOp>(loc, keys, wide(loop.getInductionVar()), encoded);
      b.eraseOp(plan->guard);
      b.setInsertionPointAfter(loop);
      b.create<CountEncodedKeysOp>(loc, resident, keys, axis, filters, counts,
                                    number(padded), bins);
      b.create<TransferOp>(loc, counter, resident, bins, false);
      b.create<FenceOp>(loc, FenceScope::Transfer);
      return success();
    }
    b.setInsertionPoint(plan->old);
    Value key = wide(plan->old.getIndices().back());
    b.replaceOpWithNewOp<LoadElementOp>(plan->old, i32, resident, key);
    b.setInsertionPoint(plan->update);
    b.replaceOpWithNewOp<StoreElementOp>(plan->update, resident, key,
                                         plan->update.getValue());
    Value positions, scratch;
    SmallVector<std::pair<Value, Value>> outputs;
    for (auto store : plan->publications) {
      b.setInsertionPoint(loop);
      Value destination = view(store.getMemRef());
      Value payload = alloc(publicationLength);
      b.setInsertionPoint(store);
      Value lane = wide(loop.getInductionVar());
      if (!positions) {
        positions = alloc(plan->length);
        scratch = alloc(2 * publicationLength);
        Value index = b.create<arith::IndexCastOp>(loc, i32, store.getIndices().back());
        b.create<StoreElementOp>(loc, positions, lane, index);
      }
      b.replaceOpWithNewOp<StoreElementOp>(store, payload, lane, store.getValue());
      outputs.emplace_back(destination, payload);
    }
    b.setInsertionPointAfter(loop);
    for (auto [destination, payload] : outputs)
      b.create<OrderedScatterOp>(loc, destination, payload, positions, scratch, length,
                                 number(publicationLength));
    b.create<TransferOp>(loc, counter, resident, bins, false);
    b.create<FenceOp>(loc, FenceScope::Transfer);
    return success();
  }

  func::FuncOp fn;
  Value row;
  int64_t rows;
  scf::ForOp jobs;
  LocalMemory &memory;
  int64_t &remaining;
  int64_t &weights;
  int64_t alignment;
  bool histogram;
  mutable unsigned buffer = 0;
};

struct StagePartitionCounts : OpRewritePattern<iblock::PartitionCounts> {
  StagePartitionCounts(MLIRContext *context, LocalMemory &memory,
                       int64_t &remaining, int64_t &weights,
                       int64_t alignment, bool native)
      : OpRewritePattern(context), memory(memory), remaining(remaining),
        weights(weights), alignment(alignment), native(native) {}

  LogicalResult matchAndRewrite(iblock::PartitionCounts op,
                                PatternRewriter &b) const override {
    Location loc = op.getLoc();
    auto index = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIndexOp>(loc, n);
    };
    Value first = b.create<arith::MulIOp>(loc, op.getPartition(), index(op.getSpan()));
    Value end = b.create<arith::MinSIOp>(
        loc, b.create<arith::AddIOp>(loc, first, index(op.getSpan())),
        index(op.getExtent()));
    Type element = cast<MemRefType>(op.getSource().getType()).getElementType();
    int64_t span = std::min(op.getSpan(), op.getExtent()), bins = op.getBins();
    constexpr int64_t filterWords = 64 * 32;
    int64_t padded = llvm::alignTo(std::min<int64_t>(span, UINT16_MAX), 64);
    int64_t paddedBins = llvm::alignTo(bins, 64);
    int64_t keyWords = padded * (element.isInteger(64) || element.isBF16() ? 4 : 2);
    int64_t bytes = llvm::alignTo(padded * (element.getIntOrFloatBitWidth() / 8), alignment) +
                    llvm::alignTo(2 * keyWords, alignment) +
                    llvm::alignTo(4 * paddedBins, alignment) +
                    llvm::alignTo(2 * filterWords, alignment);
    if (native && (element.isF32() || element.isBF16() || element.isInteger(64)) &&
        span > 0 && span < UINT16_MAX && paddedBins <= INT16_MAX &&
        bytes <= remaining && 2 * filterWords <= weights) {
      auto number = [&](int64_t n) -> Value {
        return b.create<arith::ConstantIntOp>(loc, n, 64);
      };
      auto i64 = [&](Value value) -> Value {
        return b.create<arith::IndexCastOp>(loc, b.getI64Type(), value);
      };
      auto local = [&](StringRef name, Type type, int64_t n,
                       StringRef space = "private") -> Value {
        memory.add((name + Twine(buffer)).str(), space, type, n);
        auto memref = MemRefType::get({n}, type, AffineMap{}, b.getStringAttr(space));
        return b.create<LocalAllocOp>(loc, memref, n);
      };
      auto address = [&](Value base, Value start, int64_t stride) -> Value {
        Type type = cast<MemRefType>(base.getType()).getElementType();
        auto ptr = MemRefType::get({ShapedType::kDynamic}, type, AffineMap{},
                                   b.getStringAttr("external"));
        return b.create<LinearAddressOp>(loc, ptr, base, ValueRange{start},
                                         ValueRange{number(stride)});
      };
      remaining -= bytes;
      weights -= 2 * filterWords;
      Value samples = local("partition_samples_", element, padded);
      Value keys = local("partition_keys_", b.getI16Type(), keyWords);
      Value counts = local("partition_counts_", b.getI32Type(), paddedBins);
      Value axis = local("partition_axis_", b.getI16Type(), filterWords);
      Value filters = local("partition_filters_", b.getI16Type(), filterWords, "weights");
      ++buffer;
      auto fn = op->getParentOfType<func::FuncOp>();
      auto dest = cast<BlockArgument>(op.getDestination());
      int64_t stride = fn.getArgAttrOfType<DenseI64ArrayAttr>(
          dest.getArgNumber(), "block.strides")[0];
      Value start = b.create<arith::MinSIOp>(loc, first, end);
      Value live = i64(b.create<arith::SubIOp>(loc, end, start));
      Value input = address(op.getSource(), i64(start), 1);
      Value output = address(dest, i64(op.getRow()), stride);
      b.create<TransferOp>(loc, samples, input, live, false);
      b.create<FenceOp>(loc, FenceScope::Transfer);
      b.create<KeyHistogramOp>(loc, counts, samples, keys, filters, axis, live,
                               number(paddedBins));
      b.create<FenceOp>(loc, FenceScope::Compute);
      b.create<TransferOp>(loc, output, counts, number(bins), false);
    } else {
      Value step = index(1);
      Value zero = b.create<arith::ConstantIntOp>(loc, 0, 32);
      Value one = b.create<arith::ConstantIntOp>(loc, 1, 32);
      b.create<scf::ForOp>(loc, index(0), index(bins), step, ValueRange{},
          [&](OpBuilder &at, Location loc, Value bin, ValueRange) {
            auto loop = at.create<scf::ForOp>(loc, first, end, step, zero,
                [&](OpBuilder &body, Location loc, Value pos, ValueRange carry) {
                  Value key = body.create<memref::LoadOp>(loc, op.getSource(), pos);
                  if (element.isBF16())
                    key = body.create<arith::ExtFOp>(loc, body.getF32Type(), key);
                  if (isa<FloatType>(element))
                    key = body.create<arith::FPToSIOp>(loc, body.getI32Type(), key);
                  if (!key.getType().isIndex())
                    key = body.create<arith::IndexCastOp>(loc, body.getIndexType(), key);
                  Value eq = body.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, key, bin);
                  Value delta = body.create<arith::SelectOp>(loc, eq, one, zero);
                  body.create<scf::YieldOp>(
                      loc, body.create<arith::AddIOp>(loc, carry.front(), delta).getResult());
                });
            at.create<memref::StoreOp>(loc, loop.getResult(0), op.getDestination(),
                                       ValueRange{op.getRow(), bin});
            at.create<scf::YieldOp>(loc);
          });
    }
    b.eraseOp(op);
    return success();
  }

  LocalMemory &memory;
  int64_t &remaining, &weights;
  int64_t alignment;
  bool native;
  mutable unsigned buffer = 0;
};

struct StagePhiloxStrip : OpRewritePattern<iblock::PhiloxUniform> {
  StagePhiloxStrip(scf::ForOp jobs, LocalMemory &memory, int64_t &remaining,
                   int64_t alignment, int64_t scratchBytes)
      : OpRewritePattern(jobs.getContext()), jobs(jobs), memory(memory),
        remaining(remaining), alignment(alignment), scratchBytes(scratchBytes) {}

  LogicalResult matchAndRewrite(iblock::PhiloxUniform op,
                                PatternRewriter &b) const override {
    auto loop = dyn_cast<scf::ForOp>(op->getParentOp());
    auto owners = jobs;
    if (!loop || loop->getBlock() != owners.getBody() ||
        !op.getValue().getType().isF32() ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()) ||
        !loop.isDefinedOutsideOfLoop(op.getKey()))
      return failure();
    auto width = getConstantIntValue(loop.getUpperBound());
    if (!width || *width < 256 || *width >= INT32_MAX - 3)
      return failure();
    auto initialCounter = linearPhiloxBase(op.getPosition(), loop);
    if (!initialCounter)
      return failure();
    Value lane = loop.getInductionVar(), base = *initialCounter;
    auto entry = llvm::find_if(strips, [&](const Strip &strip) {
      return strip.seed == op.getKey() && strip.base == base &&
             strip.width == *width && strip.shift.getDefiningOp()->isBeforeInBlock(loop);
    });
    Location loc = op.getLoc();
    auto number = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 64);
    };
    auto i64 = [&](Value v) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getI64Type(), v);
    };
    if (entry == strips.end()) {
      // Generate from the preceding Philox group for a nonaligned logical
      // counter, then read only the original interval.
      auto bytes = llvm::alignTo((*width + 3) * 4, alignment);
      auto extra = scratch ? 0 : llvm::alignTo(scratchBytes, alignment);
      if (bytes + extra > remaining)
        return failure();
      remaining -= bytes + extra;
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPoint(owners);
      auto allocate = [&](StringRef name, Type type, int64_t count) -> Value {
        memory.privateBuffer(name, type, count);
        auto memref = MemRefType::get({count}, type, AffineMap{}, b.getStringAttr("private"));
        return b.create<LocalAllocOp>(loc, memref, count);
      };
      if (!scratch)
        scratch = allocate("philox_scratch", b.getI32Type(), scratchBytes / 4);
      Value samples = allocate("philox_samples_" + std::to_string(strips.size()),
                               b.getF32Type(), *width + 3);
      b.setInsertionPoint(loop);
      Value initial = base ? i64(base) : number(0);
      Value shift = b.create<arith::AndIOp>(loc, initial, number(3));
      Value aligned = b.create<arith::AndIOp>(loc, initial, number(-4));
      Value count = b.create<arith::AddIOp>(loc, number(*width), shift);
      b.create<PhiloxStripOp>(loc, samples, scratch, op.getKey(), aligned, count);
      b.create<FenceOp>(loc, FenceScope::Compute);
      strips.push_back({op.getKey(), base, *width, samples, shift});
      entry = std::prev(strips.end());
    }
    Value offset = b.create<arith::AddIOp>(loc, i64(lane), entry->shift);
    b.replaceOpWithNewOp<LoadElementOp>(op, b.getF32Type(), entry->samples, offset);
    return success();
  }

  struct Strip {
    Value seed, base;
    int64_t width;
    Value samples, shift;
  };
  scf::ForOp jobs;
  LocalMemory &memory;
  int64_t &remaining;
  int64_t alignment, scratchBytes;
  mutable SmallVector<Strip, 2> strips;
  mutable Value scratch;
};
} // namespace

LogicalResult stageIndexedRowLoops(func::FuncOp fn, scf::ForOp jobs, Value row,
                                   int64_t rows, const compilerinfra::TargetProfile &profile,
                                   RewriterBase &rewriter) {
  auto &caps = *profile.services.get<LocalSupply>();
  if (rows <= 0 || caps.alignment <= 0)
    return success();
  auto publishUnavailable = profile.checkImplementation("exits/bangc::ordered-indexed-publish");
  bool publish = !publishUnavailable;
  llvm::consumeError(std::move(publishUnavailable));
  auto matrix = profile.services.get<MatrixStorage>();
  int64_t weights = matrix ? matrix->wramBytes : 0;
  auto unavailable = profile.checkImplementation("exits/bangc::encoded-bin-accumulate");
  bool histogram = !unavailable;
  llvm::consumeError(std::move(unavailable));
  int64_t remaining = std::min(caps.capacity, caps.budget);
  int64_t initial = remaining;
  LocalMemory memory(fn);
  // Match indexed updates before strip staging can turn their input loads
  // into local accesses. The indexed pattern supplies its own resident rows.
  RewritePatternSet indexed(rewriter.getContext());
  if (publish)
    indexed.add<StageIndexedLoop>(fn, row, rows, jobs, memory, remaining,
                                  weights, caps.alignment, histogram);
  auto nativeUnavailable = profile.checkImplementation("exits/bangc::wram-key-count");
  indexed.add<StagePartitionCounts>(fn.getContext(), memory, remaining, weights,
                                    caps.alignment, !nativeUnavailable);
  llvm::consumeError(std::move(nativeUnavailable));
  walkAndApplyPatterns(jobs, FrozenRewritePatternSet(std::move(indexed)));
  RewritePatternSet patterns(rewriter.getContext());
  auto philoxUnavailable = profile.checkImplementation("exits/bangc::philox4x32-linear");
  if (!philoxUnavailable && caps.randomScratchBytes > 0)
    patterns.add<StagePhiloxStrip>(jobs, memory, remaining, caps.alignment,
                                  caps.randomScratchBytes);
  llvm::consumeError(std::move(philoxUnavailable));
  addScalarRowStripPatterns(patterns, jobs, row, rows, memory, remaining, caps.alignment);
  walkAndApplyPatterns(jobs, FrozenRewritePatternSet(std::move(patterns)));
  compilerinfra::NumericalOptions opts = profile.numerical;
  if (auto *fmp = profile.services.get<intentdsl::kir::FastMathPolicy>())
    opts.defaultFastMath = opts.defaultFastMath | fmp->defaultFlags;
  promoteLocalRowScans(jobs, row, rows, memory, remaining, caps.alignment, opts);
  if (remaining == initial)
    return success();
  return memory.bind(fn, true);
}
} // namespace intentdsl::dsa
