#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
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

namespace intentdsl::dsa {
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
} // namespace

LogicalResult stageIndexedRowLoops(func::FuncOp fn, scf::ForOp jobs, Value row,
                                   int64_t rows, const compilerinfra::TargetProfile &profile,
                                   RewriterBase &rewriter) {
  auto &caps = *profile.services.get<LocalSupply>();
  if (rows <= 0 || caps.alignment <= 0)
    return success();
  if (auto error = profile.checkImplementation("exits/bangc::ordered-indexed-publish")) {
    llvm::consumeError(std::move(error));
    return success();
  }
  auto matrix = profile.services.get<MatrixStorage>();
  int64_t weights = matrix ? matrix->wramBytes : 0;
  auto unavailable = profile.checkImplementation("exits/bangc::encoded-bin-accumulate");
  bool histogram = !unavailable;
  llvm::consumeError(std::move(unavailable));
  int64_t remaining = std::min(caps.capacity, caps.budget);
  int64_t initial = remaining;
  LocalMemory memory(fn);
  RewritePatternSet patterns(rewriter.getContext());
  patterns.add<StageIndexedLoop>(fn, row, rows, jobs, memory, remaining,
                                 weights, caps.alignment, histogram);
  walkAndApplyPatterns(jobs, FrozenRewritePatternSet(std::move(patterns)));
  if (remaining == initial)
    return success();
  return memory.bind(fn, true);
}
} // namespace intentdsl::dsa
