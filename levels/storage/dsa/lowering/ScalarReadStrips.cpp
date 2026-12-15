#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "compilerinfra/Contract.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "llvm/Support/MathExtras.h"

#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace intentdsl::dsa {
namespace {
using namespace mlir;

bool hasIndependentView(func::FuncOp fn, BlockArgument base) {
  auto group = fn.getArgAttrOfType<IntegerAttr>(base.getArgNumber(),
                                                "block.alias_group");
  if (!group || group.getInt() < 0)
    return false;
  for (auto argument : fn.getArguments()) {
    if (argument == base || !isa<MemRefType>(argument.getType()))
      continue;
    auto alias = fn.getArgAttrOfType<IntegerAttr>(argument.getArgNumber(),
                                                 "block.alias_group");
    if (!alias || alias.getInt() < 0 || alias == group)
      return false;
  }
  return true;
}

// A participant can retain a row across indexed reads and sibling sweeps.
// Keep the buffers scoped to that row so each iteration of the outer sweep
// replaces them before use.
struct StageRepeatedRowRead : OpRewritePattern<memref::LoadOp> {
  StageRepeatedRowRead(scf::ForOp jobs, LocalMemory &memory, int64_t &remaining,
                       int64_t alignment)
      : OpRewritePattern(jobs.getContext()), jobs(jobs), memory(memory),
        remaining(remaining), alignment(alignment) {}

  LogicalResult matchAndRewrite(memref::LoadOp read,
                                PatternRewriter &b) const override {
    auto loop = read->getParentOfType<scf::ForOp>();
    auto bound = loop ? dyn_cast<scf::ForOp>(loop->getParentOp()) : scf::ForOp();
    auto owners = jobs;
    if (!bound || (bound != owners && bound->getParentOp() != owners) ||
        !read.getType().isIntOrFloat() ||
        read.getIndices().empty())
      return failure();
    auto fn = read->getParentOfType<func::FuncOp>();
    auto base = dyn_cast<BlockArgument>(read.getMemref());
    if (!base || base.getOwner() != &fn.front())
      return failure();
    auto arg = base.getArgNumber();
    auto layout = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg, "block.strides");
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(arg, "block.shape");
    auto rank = read.getIndices().size();
    if (!layout || !shape || layout.size() != rank || shape.size() != rank ||
        layout[rank - 1] != 1 || shape[rank - 1] <= 0 ||
        !hasIndependentView(fn, base))
      return failure();
    int64_t width = shape[rank - 1];
    int64_t bytesPerElement = read.getType().getIntOrFloatBitWidth() / 8;
    if (bytesPerElement == 0 || width > remaining / bytesPerElement)
      return failure();
    if (width * bytesPerElement < alignment)
      return failure();
    int64_t bytes = llvm::alignTo(width * bytesPerElement, alignment);
    if (bytes > remaining)
      return failure();

    auto prefix = read.getIndices().drop_back();
    // A nonempty loop with an unconditional load proves the prefix is
    // live. Copy the declared row and retain the original lane expressions.
    auto accesses = [&](memref::LoadOp other) -> int64_t {
      auto member = dyn_cast<scf::ForOp>(other->getParentOp());
      if (!member || member->getBlock() != loop->getBlock() ||
          other.getIndices().drop_back() != prefix ||
          !llvm::all_of(prefix, [&](Value v) { return member.isDefinedOutsideOfLoop(v); }) ||
          !matchPattern(member.getStep(), m_One()))
        return 0;
      auto lo = getConstantIntValue(member.getLowerBound());
      auto hi = getConstantIntValue(member.getUpperBound());
      return lo && hi && *lo >= 0 && *hi > *lo ? *hi - *lo : 0;
    };
    if (!accesses(read))
      return failure();
    SmallVector<memref::LoadOp> uses;
    scf::ForOp first = loop;
    int64_t uncovered = width;
    for (Operation *user : base.getUsers()) {
      auto load = dyn_cast<memref::LoadOp>(user);
      if (!load)
        return failure();
      int64_t count = accesses(load);
      if (!count)
        continue;
      auto member = cast<scf::ForOp>(load->getParentOp());
      uncovered -= std::min(count, uncovered);
      if (member->isBeforeInBlock(first))
        first = member;
      uses.push_back(load);
    }
    if (uncovered || (uses.size() == 1 && bound != owners))
      return failure();

    remaining -= bytes;
    auto name = "resident_read_" + std::to_string(buffer++);
    auto type = read.getType();
    Location loc = read.getLoc();
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(owners);
    memory.privateBuffer(name, type, width);
    auto localType = MemRefType::get({width}, type, AffineMap{}, b.getStringAttr("private"));
    Value local = b.create<LocalAllocOp>(loc, localType, width);
    auto number = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 64);
    };
    auto i64 = [&](Value index) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getI64Type(), index);
    };
    b.setInsertionPoint(first);
    SmallVector<Value> coordinates, strides;
    for (auto [axis, index] : llvm::enumerate(prefix)) {
      coordinates.push_back(i64(index));
      strides.push_back(number(layout[axis]));
    }
    if (coordinates.empty()) {
      coordinates.push_back(number(0));
      strides.push_back(number(1));
    }
    auto external = MemRefType::get({ShapedType::kDynamic}, type, AffineMap{},
                                    b.getStringAttr("external"));
    Value src = b.create<LinearAddressOp>(loc, external, base, coordinates, strides);
    b.create<TransferOp>(loc, local, src, number(width), false);
    b.create<FenceOp>(loc, FenceScope::Transfer);
    for (auto load : uses) {
      b.setInsertionPoint(load);
      Value lane = i64(load.getIndices().back());
      b.replaceOpWithNewOp<LoadElementOp>(load, type, local, lane);
    }
    return success();
  }

  scf::ForOp jobs;
  LocalMemory &memory;
  int64_t &remaining;
  int64_t alignment;
  mutable unsigned buffer = 0;
};

struct PublishOwnerRow : OpRewritePattern<memref::StoreOp> {
  PublishOwnerRow(scf::ForOp jobs, Value row, int64_t rows, LocalMemory &memory,
                  int64_t &remaining, int64_t alignment)
      : OpRewritePattern(jobs.getContext()), jobs(jobs), row(row), rows(rows),
        memory(memory), remaining(remaining), alignment(alignment) {}

  LogicalResult matchAndRewrite(memref::StoreOp store,
                                PatternRewriter &b) const override {
    Operation *parent = store->getParentOp();
    while (isa_and_nonnull<scf::IfOp>(parent))
      parent = parent->getParentOp();
    auto loop = dyn_cast_or_null<scf::ForOp>(parent);
    auto type = store.getValue().getType();
    auto indices = store.getIndices();
    auto base = dyn_cast<BlockArgument>(store.getMemref());
    auto fn = store->getParentOfType<func::FuncOp>();
    auto owners = jobs;
    auto sweep = loop ? dyn_cast<scf::ForOp>(loop->getParentOp()) : scf::ForOp();
    if (!sweep || (sweep != owners && sweep->getParentOp() != owners) ||
        !type.isIntOrFloat() || indices.size() != 2 ||
        loop.isDefinedOutsideOfLoop(indices.back()) || !base ||
        base.getOwner() != &fn.front() ||
        !hasIndependentView(fn, base))
      return failure();
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(base.getArgNumber(), "block.shape");
    auto layout = fn.getArgAttrOfType<DenseI64ArrayAttr>(base.getArgNumber(), "block.strides");
    auto trip = getConstantIntValue(loop.getUpperBound());
    if (!shape || shape.size() != 2 || shape[1] < 256 ||
        !layout || layout.asArrayRef() != ArrayRef<int64_t>{shape[1], 1} ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()) ||
        !trip || *trip <= 0)
      return failure();
    bool fullSequentialWrite = store->getParentOp() == loop.getOperation() &&
                               indices.back() == loop.getInductionVar() &&
                               *trip == shape[1];
    if (indices.back() == loop.getInductionVar() && *trip != shape[1] &&
        store->getParentOp() == loop.getOperation())
      return failure();
    // Each participant owns a distinct residue class of rows. A nested
    // sweep may update its own row repeatedly or publish rows in that class.
    Value coordinate = indices.front();
    if (!loop.isDefinedOutsideOfLoop(coordinate))
      return failure();
    if (coordinate == row) {
      if (shape[0] != rows)
        return failure();
    } else {
      auto add = coordinate.getDefiningOp<arith::AddIOp>();
      auto offset = add && add.getRhs() == row
                        ? add.getLhs().getDefiningOp<arith::MulIOp>()
                        : arith::MulIOp();
      if (sweep == owners || !offset || offset.getLhs() != sweep.getInductionVar() ||
          getConstantIntValue(offset.getRhs()) != rows)
        return failure();
    }
    memref::LoadOp previous;
    for (Operation *user : base.getUsers()) {
      if (user == store)
        continue;
      auto load = dyn_cast<memref::LoadOp>(user);
      if (sweep == owners || previous || !load || load->getBlock() != loop.getBody() ||
          !load->isBeforeInBlock(store) || load.getIndices() != indices)
        return failure();
      previous = load;
    }
    int64_t width = shape[1], elementBytes = type.getIntOrFloatBitWidth() / 8;
    if (!elementBytes || width > remaining / elementBytes)
      return failure();
    int64_t bytes = llvm::alignTo(width * elementBytes, alignment);
    if (bytes > remaining)
      return failure();

    remaining -= bytes;
    int64_t padded = bytes / elementBytes;
    Location loc = store.getLoc();
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(owners);
    memory.privateBuffer("resident_write_" + std::to_string(base.getArgNumber()), type, padded);
    auto localType = MemRefType::get({padded}, type, AffineMap{}, b.getStringAttr("private"));
    Value local = b.create<LocalAllocOp>(loc, localType, padded);
    auto i64 = [&](Value index) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getI64Type(), index);
    };
    b.setInsertionPoint(loop);
    Value pitch = b.create<arith::ConstantIntOp>(loc, width, 64);
    auto external = MemRefType::get({ShapedType::kDynamic}, type, AffineMap{},
                                   b.getStringAttr("external"));
    Value destination = b.create<LinearAddressOp>(loc, external, base, i64(coordinate), pitch);
    if (previous || !fullSequentialWrite) {
      b.create<TransferOp>(loc, local, destination, pitch, false);
      b.create<FenceOp>(loc, FenceScope::Transfer);
      if (previous) {
        b.setInsertionPoint(previous);
        b.replaceOpWithNewOp<LoadElementOp>(previous, type, local,
                                            i64(previous.getIndices().back()));
      }
    }
    b.setInsertionPoint(store);
    b.replaceOpWithNewOp<StoreElementOp>(store, local, i64(indices.back()), store.getValue());
    b.setInsertionPointAfter(loop);
    b.create<TransferOp>(loc, destination, local, pitch, false);
    b.create<FenceOp>(loc, FenceScope::Transfer);
    return success();
  }

  scf::ForOp jobs;
  Value row;
  int64_t rows;
  LocalMemory &memory;
  int64_t &remaining;
  int64_t alignment;
};

struct PublishPairedStrips : OpRewritePattern<memref::StoreOp> {
  PublishPairedStrips(Block &owners, ArrayRef<int64_t> axes,
                      ArrayRef<int64_t> extents, Operation *anchor,
                      LocalMemory &memory, int64_t &remaining, int64_t alignment)
      : OpRewritePattern(anchor->getContext()), owners(owners), axes(axes),
        extents(extents), anchor(anchor), memory(memory), remaining(remaining),
        alignment(alignment) {}

  LogicalResult matchAndRewrite(memref::StoreOp second,
                                PatternRewriter &b) const override {
    auto lanes = dyn_cast<scf::ForOp>(second->getParentOp());
    auto rows = lanes ? dyn_cast<scf::ForOp>(lanes->getParentOp()) : scf::ForOp();
    auto base = dyn_cast<BlockArgument>(second.getMemref());
    auto fn = second->getParentOfType<func::FuncOp>();
    if (!rows || rows->getBlock() != &owners || lanes->hasAttr("dsa.stream_tile") || !base ||
        base.getOwner() != &fn.front() || !hasIndependentView(fn, base))
      return failure();
    auto slot = base.getArgNumber();
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
    auto strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides");
    auto coords = second.getIndices();
    if (!shape || !strides || shape.size() != axes.size() + 2 ||
        shape.size() != coords.size() || strides.size() != coords.size() ||
        !matchPattern(rows.getLowerBound(), m_Zero()) ||
        !matchPattern(rows.getStep(), m_One()) ||
        !matchPattern(lanes.getLowerBound(), m_Zero()) ||
        !matchPattern(lanes.getStep(), m_One()))
      return failure();
    int64_t width = shape.asArrayRef().back();
    Type type = second.getValue().getType();
    auto shifted = coords.back().getDefiningOp<arith::AddIOp>();
    if (!isa<FloatType>(type) || width < 64 || width % 2 ||
        getConstantIntValue(lanes.getUpperBound()) != width / 2 || !shifted ||
        shifted.getLhs() != lanes.getInductionVar() ||
        getConstantIntValue(shifted.getRhs()) != width / 2)
      return failure();
    int64_t pitch = 1;
    for (unsigned dim = shape.size(); dim-- > 0;) {
      if (shape[dim] <= 0 || strides[dim] != pitch ||
          llvm::MulOverflow(pitch, shape[dim], pitch))
        return failure();
    }
    auto prefix = coords.drop_back();
    bool hasRow = false;
    for (auto [dim, coord] : llvm::enumerate(prefix)) {
      auto axis = llvm::find(axes, dim);
      if (axis == axes.end()) {
        if (hasRow || coord != rows.getInductionVar() ||
            getConstantIntValue(rows.getUpperBound()) != shape[dim])
          return failure();
        hasRow = true;
      } else {
        unsigned index = axis - axes.begin();
        if (coord != owners.getArgument(index) || shape[dim] != extents[index])
          return failure();
      }
    }
    if (!hasRow)
      return failure();
    // Match the later store so the forward walk has visited both uses
    // before the rewrite removes them.
    memref::StoreOp first;
    for (Operation *user : base.getUsers()) {
      if (user == second)
        continue;
      auto store = dyn_cast<memref::StoreOp>(user);
      if (first || !store || store->getBlock() != lanes.getBody() ||
          !store->isBeforeInBlock(second) || store.getIndices().drop_back() != prefix ||
          store.getIndices().back() != lanes.getInductionVar())
        return failure();
      first = store;
    }
    int64_t elementBytes = type.getIntOrFloatBitWidth() / 8;
    if (!first || !elementBytes || width > remaining / elementBytes)
      return failure();
    int64_t bytes = llvm::alignTo(width * elementBytes, alignment);
    if (bytes > remaining)
      return failure();
    remaining -= bytes;

    Location loc = first.getLoc();
    OpBuilder::InsertionGuard guard(b);
    auto number = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 64);
    };
    auto i64 = [&](Value index) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getI64Type(), index);
    };
    b.setInsertionPoint(anchor);
    memory.privateBuffer("paired_output_" + std::to_string(slot), type, width);
    auto local = MemRefType::get({width}, type, AffineMap{}, b.getStringAttr("private"));
    Value buffer = b.create<LocalAllocOp>(loc, local, width);
    b.setInsertionPointAfter(lanes);
    SmallVector<Value> address, pitchValues;
    for (auto [axis, index] : llvm::enumerate(prefix)) {
      address.push_back(i64(index));
      pitchValues.push_back(number(strides[axis]));
    }
    auto external = MemRefType::get({ShapedType::kDynamic}, type, AffineMap{},
                                   b.getStringAttr("external"));
    Value destination = b.create<LinearAddressOp>(loc, external, base, address, pitchValues);
    b.create<TransferOp>(loc, destination, buffer, number(width), false);
    b.create<FenceOp>(loc, FenceScope::Transfer);
    for (auto store : {first, second}) {
      b.setInsertionPoint(store);
      b.replaceOpWithNewOp<StoreElementOp>(store, buffer, i64(store.getIndices().back()),
                                          store.getValue());
    }
    return success();
  }

  Block &owners;
  ArrayRef<int64_t> axes, extents;
  Operation *anchor;
  LocalMemory &memory;
  int64_t &remaining;
  int64_t alignment;
};

struct PromoteLocalInclusiveScan : OpRewritePattern<scf::ForOp> {
  PromoteLocalInclusiveScan(scf::ForOp jobs, LocalMemory &memory,
                            int64_t &remaining, int64_t alignment,
                            const compilerinfra::NumericalOptions &numerical)
      : OpRewritePattern(jobs.getContext()), jobs(jobs), memory(memory),
        remaining(remaining), alignment(alignment), numerical(numerical) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &b) const override {
    auto sweep = dyn_cast<scf::ForOp>(loop->getParentOp());
    if (!sweep || (sweep != jobs && sweep->getParentOp() != jobs) ||
        loop.getNumRegionIterArgs() != 1 ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()))
      return failure();
    auto liveAttr = getConstantIntValue(loop.getUpperBound());
    if (!liveAttr || *liveAttr <= 0 || *liveAttr > INT32_MAX)
      return failure();
    int64_t live = *liveAttr;
    Type type = loop.getResult(0).getType();
    Value init = loop.getInitArgs()[0];
    if (type.isSignlessInteger(32)) {
      if (!matchPattern(init, m_Zero()))
        return failure();
    } else if (type.isF32()) {
      if (!matchPattern(init, m_AnyZeroFloat()))
        return failure();
    } else {
      return failure();
    }

    auto yield = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
    if (!yield || yield.getNumOperands() != 1)
      return failure();
    Value sum = yield.getOperand(0);
    Operation *addOp = sum.getDefiningOp();
    if (!addOp || addOp->getBlock() != loop.getBody())
      return failure();
    if (type.isSignlessInteger(32)) {
      if (!isa<arith::AddIOp>(addOp))
        return failure();
    } else {
      if (!isa<arith::AddFOp>(addOp) ||
          !compilerinfra::hasFastMath(
              addOp, arith::FastMathFlags::reassoc | arith::FastMathFlags::nsz,
              numerical) ||
          !compilerinfra::allowsSubnormalFlush(addOp, numerical))
        return failure();
    }

    Value carry = loop.getRegionIterArgs()[0];
    if (!carry.hasOneUse())
      return failure();
    Value elem = addOp->getOperand(0) == carry
                     ? addOp->getOperand(1)
                     : (addOp->getOperand(1) == carry ? addOp->getOperand(0)
                                                      : Value{});
    auto load = elem ? elem.getDefiningOp<LoadElementOp>() : LoadElementOp{};
    if (!load || load->getBlock() != loop.getBody())
      return failure();
    auto isIvIndex = [&](Value idx) {
      auto cast = idx.getDefiningOp<arith::IndexCastOp>();
      return cast && cast.getIn() == loop.getInductionVar();
    };
    if (!isIvIndex(load.getIndex()) ||
        !loop.isDefinedOutsideOfLoop(load.getSource()))
      return failure();
    auto srcAlloc = load.getSource().getDefiningOp<LocalAllocOp>();
    if (!srcAlloc)
      return failure();

    StoreElementOp store;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (&op == load.getOperation())
        continue;
      if (auto s = dyn_cast<StoreElementOp>(op)) {
        if (store)
          return failure();
        store = s;
        continue;
      }
      if (!isMemoryEffectFree(&op) || op.getNumRegions() != 0)
        return failure();
    }
    if (!store || store.getValue() != sum || !isIvIndex(store.getIndex()) ||
        !loop.isDefinedOutsideOfLoop(store.getDestination()))
      return failure();
    auto dstAlloc = store.getDestination().getDefiningOp<LocalAllocOp>();
    if (!dstAlloc || dstAlloc == srcAlloc)
      return failure();

    int64_t alignElems = std::max<int64_t>(1, alignment / 4);
    int64_t lanes = llvm::alignTo(live, alignElems);
    if (int64_t(srcAlloc.getElements()) < live ||
        int64_t(dstAlloc.getElements()) < lanes)
      return failure();
    int64_t scratchBytes = llvm::alignTo(lanes * 4, alignment);
    if (scratchBytes > remaining)
      return failure();
    remaining -= scratchBytes;

    Location loc = loop.getLoc();
    auto fn = loop->getParentOfType<func::FuncOp>();
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(jobs);
    memory.privateBuffer("scan_scratch_" + std::to_string(scratchId++), type,
                         lanes);
    auto scratchType =
        MemRefType::get({lanes}, type, AffineMap{}, b.getStringAttr("private"));
    Value scratch = b.create<LocalAllocOp>(loc, scratchType, lanes);

    b.setInsertionPoint(loop);
    auto number = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 64);
    };
    auto scan = b.create<InclusiveScanOp>(loc, dstAlloc, srcAlloc, scratch,
                                          number(lanes), number(live));
    if (type.isF32()) {
      compilerinfra::propagateNumericalFlags({addOp}, scan,
                                             numerical.defaultFastMath);
      if (auto dm = fn->getAttr("denormal-fp-math"))
        scan->setAttr("denormal-fp-math", dm);
    }
    if (loop.getResult(0).use_empty()) {
      b.eraseOp(loop);
    } else {
      Value total =
          b.create<LoadElementOp>(loc, type, dstAlloc, number(live - 1));
      b.replaceOp(loop, total);
    }
    return success();
  }

  scf::ForOp jobs;
  LocalMemory &memory;
  int64_t &remaining;
  int64_t alignment;
  compilerinfra::NumericalOptions numerical;
  mutable unsigned scratchId = 0;
};
} // namespace

void addScalarRowStripPatterns(mlir::RewritePatternSet &patterns, mlir::scf::ForOp jobs,
                               mlir::Value row, int64_t rows, LocalMemory &memory,
                               int64_t &remaining, int64_t alignment) {
  patterns.add<StageRepeatedRowRead>(jobs, memory, remaining, alignment);
  patterns.add<PublishOwnerRow>(jobs, row, rows, memory, remaining, alignment);
}

void promoteLocalRowScans(mlir::scf::ForOp jobs, LocalMemory &memory,
                          int64_t &remaining, int64_t alignment,
                          const compilerinfra::NumericalOptions &numerical) {
  RewritePatternSet patterns(jobs.getContext());
  patterns.add<PromoteLocalInclusiveScan>(jobs, memory, remaining, alignment,
                                          numerical);
  walkAndApplyPatterns(jobs, FrozenRewritePatternSet(std::move(patterns)));
}

LogicalResult stagePairedStripWrites(func::FuncOp fn, Operation &space,
                                    Operation *anchor, const LocalSupply &caps) {
  int64_t remaining = std::min(caps.budget, caps.capacity);
  LocalMemory memory(fn);
  auto buffers = fn->getAttrOfType<DictionaryAttr>("dsa.buffers");
  memory.buffers.assign(buffers.getValue());
  if (auto layout = fn->getAttrOfType<DictionaryAttr>("dsa.storage_layout"))
    memory.layout.assign(layout.getValue());
  for (auto entry : buffers) {
    auto buffer = cast<MemRefType>(cast<TypeAttr>(entry.getValue()).getValue());
    if (cast<StringAttr>(buffer.getMemorySpace()).getValue() == "private")
      remaining -= llvm::alignTo(buffer.getDimSize(1) *
                                     llvm::divideCeil(buffer.getElementTypeBitWidth(), 8u),
                                 caps.alignment) * buffer.getDimSize(0);
  }
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes").asArrayRef();
  SmallVector<int64_t> extents;
  for (auto [i, axis] : llvm::enumerate(axes)) {
    auto base = cast<BlockArgument>(space.getOperand(i));
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(base.getArgNumber(), "block.shape");
    extents.push_back(shape[axis]);
  }
  int64_t before = remaining;
  RewritePatternSet patterns(fn.getContext());
  // The BANG C transfer uses CNCC's one-dimensional __memcpy, NRAM2GDRAM,
  // declared in bang_device_functions_decls.h.
  patterns.add<PublishPairedStrips>(space.getRegion(0).front(), axes, extents, anchor,
                                    memory, remaining, caps.alignment);
  walkAndApplyPatterns(&space, FrozenRewritePatternSet(std::move(patterns)));
  return remaining == before ? success() : memory.bind(fn, true);
}
} // namespace intentdsl::dsa
