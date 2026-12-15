#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "compilerinfra/Contract.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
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

bool isReadOrPure(Operation *op) {
  return isMemoryEffectFree(op) || isa<LoadElementOp, memref::LoadOp>(op);
}

bool sameLaneExpr(Value a, scf::ForOp loopA, Value b, scf::ForOp loopB) {
  if (a == loopA.getInductionVar() && b == loopB.getInductionVar())
    return true;
  if (a == b && loopA.isDefinedOutsideOfLoop(a) &&
      loopB.isDefinedOutsideOfLoop(b))
    return true;
  Operation *da = a.getDefiningOp(), *db = b.getDefiningOp();
  if (!da || !db || da->getBlock() != loopA.getBody() ||
      db->getBlock() != loopB.getBody() || !isReadOrPure(da) ||
      !isReadOrPure(db) || da->getNumRegions() != 0 ||
      db->getNumRegions() != 0 || da->getName() != db->getName() ||
      da->getNumResults() != 1 || db->getNumResults() != 1 ||
      a.getType() != b.getType() ||
      da->getAttrDictionary() != db->getAttrDictionary() ||
      da->getNumOperands() != db->getNumOperands())
    return false;
  for (auto [oa, ob] : llvm::zip(da->getOperands(), db->getOperands()))
    if (!sameLaneExpr(oa, loopA, ob, loopB))
      return false;
  return true;
}

struct PromoteLocalRowCompact : OpRewritePattern<scf::ForOp> {
  PromoteLocalRowCompact(scf::ForOp jobs, Value row, int64_t rows,
                         LocalMemory &memory, int64_t &remaining,
                         int64_t alignment)
      : OpRewritePattern(jobs.getContext()), jobs(jobs), row(row), rows(rows),
        memory(memory), remaining(remaining), alignment(alignment) {}

  LogicalResult matchAndRewrite(scf::ForOp scatterLoop,
                                PatternRewriter &b) const override {
    auto sweep = dyn_cast<scf::ForOp>(scatterLoop->getParentOp());
    if (!sweep || (sweep != jobs && sweep->getParentOp() != jobs) ||
        scatterLoop.getNumRegionIterArgs() != 1 ||
        !scatterLoop.getResult(0).getType().isSignlessInteger(32) ||
        !scatterLoop.getResult(0).use_empty() ||
        !matchPattern(scatterLoop.getLowerBound(), m_Zero()) ||
        !matchPattern(scatterLoop.getStep(), m_One()) ||
        !matchPattern(scatterLoop.getInitArgs()[0], m_Zero()))
      return failure();
    int64_t alignElems = std::max<int64_t>(1, alignment / 4);
    auto liveAttr = getConstantIntValue(scatterLoop.getUpperBound());
    if (!liveAttr || *liveAttr < alignElems || *liveAttr > INT32_MAX)
      return failure();
    int64_t live = *liveAttr;
    int64_t lanes = llvm::alignTo(live, alignElems);

    auto yield = dyn_cast<scf::YieldOp>(scatterLoop.getBody()->getTerminator());
    if (!yield || yield.getNumOperands() != 1)
      return failure();
    auto prefixAdd = yield.getOperand(0).getDefiningOp<arith::AddIOp>();
    if (!prefixAdd || prefixAdd->getBlock() != scatterLoop.getBody())
      return failure();
    Value carry = scatterLoop.getRegionIterArgs()[0];
    if (!carry.hasOneUse())
      return failure();
    Value delta = prefixAdd.getLhs() == carry
                      ? prefixAdd.getRhs()
                      : (prefixAdd.getRhs() == carry ? prefixAdd.getLhs()
                                                     : Value{});
    auto deltaExt = delta ? delta.getDefiningOp<arith::ExtUIOp>()
                          : arith::ExtUIOp{};
    if (!deltaExt || deltaExt->getBlock() != scatterLoop.getBody() ||
        !deltaExt.getIn().getType().isInteger(1))
      return failure();
    Value keepBit = deltaExt.getIn();

    StoreElementOp localStore;
    memref::StoreOp extStore;
    for (Operation &op : scatterLoop.getBody()->without_terminator()) {
      if (auto s = dyn_cast<StoreElementOp>(op)) {
        if (localStore || extStore)
          return failure();
        localStore = s;
        continue;
      }
      if (auto s = dyn_cast<memref::StoreOp>(op)) {
        if (localStore || extStore)
          return failure();
        extStore = s;
        continue;
      }
      if (!isReadOrPure(&op) || op.getNumRegions() != 0)
        return failure();
    }
    if (!localStore && !extStore)
      return failure();
    for (Operation &op : scatterLoop.getBody()->without_terminator()) {
      if (auto ld = dyn_cast<LoadElementOp>(op))
        if (localStore && ld.getSource() == localStore.getDestination())
          return failure();
      if (auto ld = dyn_cast<memref::LoadOp>(op))
        if (extStore && ld.getMemref() == extStore.getMemref())
          return failure();
    }

    Value storedValue, slotIndex, extRowCoord;
    if (localStore) {
      storedValue = localStore.getValue();
      auto idxCast = localStore.getIndex().getDefiningOp<arith::IndexCastOp>();
      if (!idxCast || !idxCast.getIn().getType().isIndex())
        return failure();
      slotIndex = idxCast.getIn();
    } else {
      if (extStore.getIndices().size() != 2)
        return failure();
      storedValue = extStore.getValue();
      extRowCoord = extStore.getIndices()[0];
      slotIndex = extStore.getIndices()[1];
    }

    Value iv = scatterLoop.getInductionVar();
    auto isPresentCond = [&](Value cond) {
      if (cond == keepBit)
        return true;
      auto cmp = cond.getDefiningOp<arith::CmpIOp>();
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ne)
        return false;
      return (cmp.getLhs() == delta && matchPattern(cmp.getRhs(), m_Zero())) ||
             (cmp.getRhs() == delta && matchPattern(cmp.getLhs(), m_Zero()));
    };
    auto valSel = storedValue.getDefiningOp<arith::SelectOp>();
    if (!valSel || !isPresentCond(valSel.getCondition()))
      return failure();
    auto posCast = valSel.getTrueValue().getDefiningOp<arith::IndexCastOp>();
    if (!posCast || posCast.getIn() != iv ||
        !posCast.getType().isSignlessInteger(32))
      return failure();
    Value fillVal = valSel.getFalseValue();
    if (!scatterLoop.isDefinedOutsideOfLoop(fillVal) ||
        !fillVal.getType().isSignlessInteger(32))
      return failure();

    auto slotSel = slotIndex.getDefiningOp<arith::SelectOp>();
    if (!slotSel || !isPresentCond(slotSel.getCondition()))
      return failure();
    auto validSub = slotSel.getTrueValue().getDefiningOp<arith::SubIOp>();
    if (!validSub || !matchPattern(validSub.getRhs(), m_One()))
      return failure();
    auto countCast = validSub.getLhs().getDefiningOp<arith::IndexCastOp>();
    if (!countCast || countCast.getIn() != prefixAdd.getResult())
      return failure();
    auto tailAdd = slotSel.getFalseValue().getDefiningOp<arith::AddIOp>();
    if (!tailAdd)
      return failure();
    auto matchTail = [&](Value lhs, Value rhs) -> arith::IndexCastOp {
      auto missingSub = rhs.getDefiningOp<arith::SubIOp>();
      auto totalCast = lhs.getDefiningOp<arith::IndexCastOp>();
      if (!missingSub || missingSub.getLhs() != iv ||
          missingSub.getRhs() != countCast.getResult() || !totalCast ||
          !scatterLoop.isDefinedOutsideOfLoop(totalCast.getIn()))
        return {};
      return totalCast;
    };
    arith::IndexCastOp totalCast = matchTail(tailAdd.getLhs(), tailAdd.getRhs());
    if (!totalCast)
      totalCast = matchTail(tailAdd.getRhs(), tailAdd.getLhs());
    if (!totalCast)
      return failure();

    auto countLoop = totalCast.getIn().getDefiningOp<scf::ForOp>();
    if (!countLoop || countLoop->getBlock() != scatterLoop->getBlock() ||
        !countLoop->isBeforeInBlock(scatterLoop) ||
        countLoop.getNumRegionIterArgs() != 1 ||
        !matchPattern(countLoop.getLowerBound(), m_Zero()) ||
        !matchPattern(countLoop.getStep(), m_One()) ||
        getConstantIntValue(countLoop.getUpperBound()) != live ||
        !matchPattern(countLoop.getInitArgs()[0], m_Zero()))
      return failure();
    for (Operation &op : countLoop.getBody()->without_terminator())
      if (!isReadOrPure(&op) || op.getNumRegions() != 0)
        return failure();
    auto countYield = dyn_cast<scf::YieldOp>(countLoop.getBody()->getTerminator());
    if (!countYield || countYield.getNumOperands() != 1)
      return failure();
    auto countAdd = countYield.getOperand(0).getDefiningOp<arith::AddIOp>();
    Value countCarry = countLoop.getRegionIterArgs()[0];
    if (!countAdd || countAdd->getBlock() != countLoop.getBody() ||
        !countCarry.hasOneUse())
      return failure();
    Value countDelta =
        countAdd.getLhs() == countCarry
            ? countAdd.getRhs()
            : (countAdd.getRhs() == countCarry ? countAdd.getLhs() : Value{});
    if (!countDelta ||
        !sameLaneExpr(countDelta, countLoop, delta, scatterLoop))
      return failure();

    for (Operation *user : countLoop.getResult(0).getUsers()) {
      if (user == totalCast.getOperation()) {
        if (!llvm::all_of(totalCast->getUsers(), [&](Operation *u) {
              return scatterLoop->isProperAncestor(u);
            }))
          return failure();
        continue;
      }
      Operation *top = user;
      while (top && top->getBlock() != scatterLoop->getBlock())
        top = top->getParentOp();
      if (!top || !scatterLoop->isBeforeInBlock(top))
        return failure();
    }

    auto fn = scatterLoop->getParentOfType<func::FuncOp>();
    Value dstAlloc;
    TransferOp preloadTransfer;
    FenceOp preloadFence;
    BlockArgument extBase;
    int64_t dstExtraBytes = 0;
    if (localStore) {
      auto alloc = localStore.getDestination().getDefiningOp<LocalAllocOp>();
      if (!alloc || !scatterLoop.isDefinedOutsideOfLoop(alloc) ||
          int64_t(alloc.getElements()) < lanes)
        return failure();
      TransferOp writeback;
      for (Operation *user : alloc->getUsers()) {
        if (user == localStore.getOperation())
          continue;
        auto xfer = dyn_cast<TransferOp>(user);
        if (!xfer || xfer->getBlock() != scatterLoop->getBlock())
          return failure();
        if (xfer.getDestination() == alloc.getResult() &&
            xfer->isBeforeInBlock(scatterLoop) && !preloadTransfer) {
          preloadTransfer = xfer;
        } else if (xfer.getSource() == alloc.getResult() &&
                   scatterLoop->isBeforeInBlock(xfer) && !writeback) {
          writeback = xfer;
        } else {
          return failure();
        }
      }
      if (!writeback)
        return failure();
      if (preloadTransfer) {
        if (auto fence = dyn_cast_or_null<FenceOp>(preloadTransfer->getNextNode());
            fence && fence.getScope() == FenceScope::Transfer)
          preloadFence = fence;
      }
      dstAlloc = alloc.getResult();
    } else {
      extBase = dyn_cast<BlockArgument>(extStore.getMemref());
      if (!extBase || extBase.getOwner() != &fn.front() ||
          !extBase.hasOneUse() || !hasIndependentView(fn, extBase) ||
          !scatterLoop.isDefinedOutsideOfLoop(extRowCoord) || extRowCoord != row)
        return failure();
      auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(extBase.getArgNumber(),
                                                          "block.shape");
      auto layout = fn.getArgAttrOfType<DenseI64ArrayAttr>(extBase.getArgNumber(),
                                                           "block.strides");
      if (!shape || shape.asArrayRef() != ArrayRef<int64_t>{rows, live} ||
          !layout || layout.asArrayRef() != ArrayRef<int64_t>{live, 1})
        return failure();
      dstExtraBytes = llvm::alignTo(lanes * 4, alignment);
    }

    auto isIvIndex = [&](Value idx) {
      auto cast = idx.getDefiningOp<arith::IndexCastOp>();
      return cast && cast.getIn() == iv;
    };
    Value directF32Pred;
    if (auto cmp = keepBit.getDefiningOp<arith::CmpFOp>();
        cmp && cmp.getPredicate() == arith::CmpFPredicate::UNE) {
      Value cand = matchPattern(cmp.getRhs(), m_AnyZeroFloat())
                       ? cmp.getLhs()
                       : (matchPattern(cmp.getLhs(), m_AnyZeroFloat())
                              ? cmp.getRhs()
                              : Value{});
      auto load = cand ? cand.getDefiningOp<LoadElementOp>() : LoadElementOp{};
      auto srcAlloc =
          load && load.getType().isF32() &&
                  load->getBlock() == scatterLoop.getBody() &&
                  isIvIndex(load.getIndex()) &&
                  scatterLoop.isDefinedOutsideOfLoop(load.getSource())
              ? load.getSource().getDefiningOp<LocalAllocOp>()
              : LocalAllocOp{};
      if (srcAlloc && srcAlloc.getResult() != dstAlloc &&
          int64_t(srcAlloc.getElements()) >= live)
        directF32Pred = srcAlloc.getResult();
    }

    int64_t laneBytes = llvm::alignTo(lanes * 4, alignment);
    int64_t maskBytes = directF32Pred ? 0 : laneBytes;
    int64_t totalExtra = dstExtraBytes + maskBytes + 2 * laneBytes;
    if (totalExtra > remaining)
      return failure();
    remaining -= totalExtra;

    DenseSet<Operation *> deltaNeeded;
    if (!directF32Pred) {
      SmallVector<Operation *> worklist{deltaExt.getOperation()};
      while (!worklist.empty()) {
        Operation *cur = worklist.pop_back_val();
        if (!cur || cur->getBlock() != scatterLoop.getBody() ||
            !deltaNeeded.insert(cur).second)
          continue;
        for (Value operand : cur->getOperands())
          if (Operation *def = operand.getDefiningOp())
            worklist.push_back(def);
      }
    }

    Location loc = scatterLoop.getLoc();
    Type i32 = b.getI32Type();
    auto number = [&](int64_t n) -> Value {
      return b.create<arith::ConstantIntOp>(loc, n, 64);
    };
    auto allocPrivate = [&](StringRef prefix) -> Value {
      auto name = (prefix + "_" + Twine(compactId)).str();
      memory.privateBuffer(name, i32, lanes);
      auto memType = MemRefType::get({lanes}, i32, AffineMap{},
                                     b.getStringAttr("private"));
      return b.create<LocalAllocOp>(loc, memType, lanes);
    };

    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(jobs);
    if (!dstAlloc)
      dstAlloc = allocPrivate("compact_dst");
    Value maskAlloc = directF32Pred ? Value{} : allocPrivate("compact_mask");
    Value rampAlloc = allocPrivate("compact_ramp");
    Value scratchAlloc = allocPrivate("compact_scratch");
    ++compactId;
    b.create<MemberRampOp>(loc, rampAlloc, number(0), number(live));
    b.create<FenceOp>(loc, FenceScope::Compute);

    b.setInsertionPoint(scatterLoop);
    if (!directF32Pred) {
      Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
      Value step = b.create<arith::ConstantIndexOp>(loc, 1);
      Value end = b.create<arith::ConstantIndexOp>(loc, live);
      b.create<scf::ForOp>(
          loc, zero, end, step, ValueRange{},
          [&](OpBuilder &mb, Location loc, Value mIv, ValueRange) {
            IRMapping mapping;
            mapping.map(iv, mIv);
            for (Operation &inst : scatterLoop.getBody()->without_terminator())
              if (deltaNeeded.contains(&inst))
                mb.clone(inst, mapping);
            Value idx64 =
                mb.create<arith::IndexCastOp>(loc, mb.getI64Type(), mIv);
            mb.create<StoreElementOp>(loc, maskAlloc, idx64,
                                      mapping.lookup(delta));
            mb.create<scf::YieldOp>(loc);
          });
      b.create<FenceOp>(loc, FenceScope::All);
    }

    b.create<LocalFillOp>(loc, dstAlloc, number(lanes), fillVal);
    b.create<FenceOp>(loc, FenceScope::Compute);
    auto filter = b.create<StableFilterOp>(
        loc, i32, dstAlloc, rampAlloc,
        directF32Pred ? directF32Pred : maskAlloc, scratchAlloc, number(live));
    b.create<FenceOp>(loc, FenceScope::Compute);

    if (extStore) {
      Value row64 = b.create<arith::IndexCastOp>(loc, b.getI64Type(), extRowCoord);
      auto external = MemRefType::get({ShapedType::kDynamic}, i32, AffineMap{},
                                      b.getStringAttr("external"));
      Value destination =
          b.create<LinearAddressOp>(loc, external, extBase, row64, number(live));
      b.create<TransferOp>(loc, destination, dstAlloc, number(live), false);
      b.create<FenceOp>(loc, FenceScope::Transfer);
    }

    b.eraseOp(scatterLoop);
    if (totalCast && totalCast.use_empty())
      b.eraseOp(totalCast);
    b.replaceOp(countLoop, filter.getCount());
    if (preloadFence)
      b.eraseOp(preloadFence);
    if (preloadTransfer)
      b.eraseOp(preloadTransfer);
    return success();
  }

  scf::ForOp jobs;
  Value row;
  int64_t rows;
  LocalMemory &memory;
  int64_t &remaining;
  int64_t alignment;
  mutable unsigned compactId = 0;
};

bool isReadOnlyIndependentView(func::FuncOp fn, BlockArgument base) {
  if (!hasIndependentView(fn, base))
    return false;
  for (Operation *user : base.getUsers()) {
    if (isa<memref::LoadOp>(user))
      continue;
    StringRef name = user->getName().getStringRef();
    if (name == "block.owner_space" || name == "block.slice_read" ||
        name == "block.lane_splat")
      continue;
    if (auto addr = dyn_cast<LinearAddressOp>(user)) {
      bool writeUse = false;
      for (Operation *u2 : addr->getUsers()) {
        if (auto tr = dyn_cast<TransferOp>(u2))
          writeUse |= tr.getDestination() == addr.getAddress();
        else if (auto str = dyn_cast<StridedTransferOp>(u2))
          writeUse |= str.getDestination() == addr.getAddress();
        else if (!isa<LoadElementOp>(u2))
          writeUse = true;
      }
      if (!writeUse)
        continue;
    }
    return false;
  }
  return true;
}

bool isLinearLoopIv(Value expr, Value iv) {
  if (expr == iv)
    return true;
  if (auto add = expr.getDefiningOp<arith::AddIOp>())
    return (add.getLhs() == iv && matchPattern(add.getRhs(), m_Zero())) ||
           (add.getRhs() == iv && matchPattern(add.getLhs(), m_Zero()));
  return false;
}

bool isLoopRemConst(Value expr, Value iv, int64_t width) {
  if (auto rem = expr.getDefiningOp<arith::RemUIOp>())
    return isLinearLoopIv(rem.getLhs(), iv) &&
           getConstantIntValue(rem.getRhs()) == width;
  if (auto rem = expr.getDefiningOp<arith::RemSIOp>())
    return isLinearLoopIv(rem.getLhs(), iv) &&
           getConstantIntValue(rem.getRhs()) == width;
  if (llvm::isPowerOf2_64(uint64_t(width)))
    if (auto mask = expr.getDefiningOp<arith::AndIOp>())
      return isLinearLoopIv(mask.getLhs(), iv) &&
             getConstantIntValue(mask.getRhs()) == width - 1;
  return false;
}

bool isLoopDivConst(Value expr, Value iv, int64_t width) {
  if (auto div = expr.getDefiningOp<arith::DivUIOp>())
    return isLinearLoopIv(div.getLhs(), iv) &&
           getConstantIntValue(div.getRhs()) == width;
  if (auto div = expr.getDefiningOp<arith::DivSIOp>())
    return isLinearLoopIv(div.getLhs(), iv) &&
           getConstantIntValue(div.getRhs()) == width;
  if (llvm::isPowerOf2_64(uint64_t(width)))
    if (auto shr = expr.getDefiningOp<arith::ShRUIOp>())
      return isLinearLoopIv(shr.getLhs(), iv) &&
             getConstantIntValue(shr.getRhs()) ==
                 int64_t(llvm::Log2_64(uint64_t(width)));
  return false;
}

struct StageTiledScalarRead : OpRewritePattern<memref::LoadOp> {
  StageTiledScalarRead(Block &owners, Operation *anchor, LocalMemory &memory,
                       int64_t &remaining, int64_t alignment)
      : OpRewritePattern(anchor->getContext()), owners(owners), anchor(anchor),
        memory(memory), remaining(remaining), alignment(alignment) {}

  LogicalResult matchAndRewrite(memref::LoadOp read,
                                PatternRewriter &b) const override {
    auto loop = dyn_cast<scf::ForOp>(read->getParentOp());
    if (!loop || loop->getBlock() != &owners ||
        loop->hasAttr("dsa.vector_stream") ||
        loop->hasAttr("dsa.stream_tile") || !read.getType().isIntOrFloat() ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()))
      return failure();
    auto tripOpt = getConstantIntValue(loop.getUpperBound());
    if (!tripOpt || *tripOpt <= 1)
      return failure();
    int64_t trip = *tripOpt;

    auto fn = read->getParentOfType<func::FuncOp>();
    auto base = dyn_cast<BlockArgument>(read.getMemref());
    if (!base || base.getOwner() != &fn.front() ||
        !isReadOnlyIndependentView(fn, base))
      return failure();
    unsigned slot = base.getArgNumber();
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
    auto strides =
        fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides");
    auto coords = read.getIndices();
    size_t rank = coords.size();
    if (!shape || !strides || rank < 2 || shape.size() != rank ||
        strides.size() != rank || strides[rank - 1] != 1)
      return failure();
    int64_t width = shape[rank - 1];
    if (width <= 0 || trip % width != 0)
      return failure();
    int64_t height = trip / width;
    if (height < 2)
      return failure();

    Value iv = loop.getInductionVar();
    if (!isLoopRemConst(coords[rank - 1], iv, width))
      return failure();
    std::optional<size_t> outerAxis;
    for (size_t d = 0; d + 1 < rank; ++d) {
      if (loop.isDefinedOutsideOfLoop(coords[d]))
        continue;
      if (outerAxis || !isLoopDivConst(coords[d], iv, width))
        return failure();
      outerAxis = d;
    }
    if (!outerAxis || height > shape[*outerAxis] ||
        strides[*outerAxis] < width)
      return failure();

    Type type = read.getType();
    int64_t elemBytes = type.getIntOrFloatBitWidth() / 8;
    if (elemBytes <= 0 ||
        uint64_t(strides[*outerAxis]) >
            uint64_t(INT32_MAX) / uint64_t(elemBytes) ||
        trip > remaining / elemBytes || trip * elemBytes < alignment)
      return failure();
    int64_t paddedTrip = llvm::alignTo(trip, int64_t(64));
    int64_t bytes = llvm::alignTo(paddedTrip * elemBytes, alignment);
    if (bytes > remaining)
      return failure();

    SmallVector<memref::LoadOp, 2> uses;
    for (Operation &op : loop.getBody()->without_terminator())
      if (auto other = dyn_cast<memref::LoadOp>(op);
          other && other.getMemref() == base && other.getIndices() == coords)
        uses.push_back(other);
    if (uses.empty())
      return failure();

    remaining -= bytes;
    Location loc = read.getLoc();
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(anchor);
    memory.privateBuffer("tiled_read_" + std::to_string(tiledId++), type,
                         paddedTrip);
    auto localType = MemRefType::get({paddedTrip}, type, AffineMap{},
                                     b.getStringAttr("private"));
    Value local = b.create<LocalAllocOp>(loc, localType, paddedTrip);

    b.setInsertionPoint(loop);
    auto number = [&](int64_t v) -> Value {
      return b.create<arith::ConstantIntOp>(loc, v, 64);
    };
    auto toI64 = [&](Value v) -> Value {
      return b.create<arith::IndexCastOp>(loc, b.getI64Type(), v);
    };
    if (paddedTrip > trip && isa<FloatType>(type)) {
      Value zeroElem = b.create<arith::ConstantOp>(loc, b.getZeroAttr(type));
      b.create<LocalFillOp>(loc, local, number(paddedTrip), zeroElem);
      b.create<FenceOp>(loc, FenceScope::Compute);
    }
    SmallVector<Value> startCoords, strideVals;
    Value zero64 = number(0);
    for (size_t d = 0; d < rank; ++d) {
      startCoords.push_back(
          (d == *outerAxis || d == rank - 1) ? zero64 : toI64(coords[d]));
      strideVals.push_back(number(strides[d]));
    }
    auto extType = MemRefType::get({ShapedType::kDynamic}, type, AffineMap{},
                                   b.getStringAttr("external"));
    Value src = b.create<LinearAddressOp>(loc, extType, base, startCoords,
                                          strideVals);
    b.create<StridedTransferOp>(loc, local, src, number(width), number(width),
                                number(strides[*outerAxis]),
                                number(height - 1), false);
    b.create<FenceOp>(loc, FenceScope::Transfer);

    SmallVector<Operation *, 4> maybeDead;
    auto recordDead = [&](Value v) {
      if (Operation *def = v.getDefiningOp();
          def && def->getBlock() == loop.getBody()) {
        maybeDead.push_back(def);
        for (Value opnd : def->getOperands())
          if (Operation *sub = opnd.getDefiningOp();
              sub && sub->getBlock() == loop.getBody())
            maybeDead.push_back(sub);
      }
    };
    recordDead(coords[rank - 1]);
    recordDead(coords[*outerAxis]);

    for (memref::LoadOp ld : uses) {
      b.setInsertionPoint(ld);
      Value lane = b.create<arith::IndexCastOp>(loc, b.getI64Type(), iv);
      b.replaceOpWithNewOp<LoadElementOp>(ld, type, local, lane);
    }
    for (Operation *dead : maybeDead)
      if (dead && dead->use_empty() && isMemoryEffectFree(dead))
        b.eraseOp(dead);
    return success();
  }

  Block &owners;
  Operation *anchor;
  LocalMemory &memory;
  int64_t &remaining;
  int64_t alignment;
  mutable unsigned tiledId = 0;
};

struct StageDynamicStripScalarRead : OpRewritePattern<memref::LoadOp> {
  StageDynamicStripScalarRead(Block &owners, Operation *anchor,
                              LocalMemory &memory, int64_t &remaining,
                              int64_t alignment)
      : OpRewritePattern(anchor->getContext()), owners(owners), anchor(anchor),
        memory(memory), remaining(remaining), alignment(alignment) {}

  LogicalResult matchAndRewrite(memref::LoadOp read,
                                PatternRewriter &b) const override {
    auto loop = dyn_cast<scf::ForOp>(read->getParentOp());
    if (!loop || loop->getBlock() != &owners ||
        loop->hasAttr("dsa.vector_stream") ||
        loop->hasAttr("dsa.stream_tile") || !read.getType().isIntOrFloat() ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()) ||
        getConstantIntValue(loop.getUpperBound()).has_value())
      return failure();

    auto fn = read->getParentOfType<func::FuncOp>();
    auto base = dyn_cast<BlockArgument>(read.getMemref());
    if (!base || base.getOwner() != &fn.front() ||
        !isReadOnlyIndependentView(fn, base))
      return failure();
    unsigned slot = base.getArgNumber();
    auto shape = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
    auto strides =
        fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides");
    auto coords = read.getIndices();
    size_t rank = coords.size();
    if (!shape || !strides || rank < 1 || shape.size() != rank ||
        strides.size() != rank || strides[rank - 1] != 1 ||
        shape[rank - 1] <= 0)
      return failure();
    for (size_t d = 0; d + 1 < rank; ++d)
      if (!loop.isDefinedOutsideOfLoop(coords[d]))
        return failure();

    Value iv = loop.getInductionVar();
    Value baseOffset;
    if (coords[rank - 1] != iv) {
      auto add = coords[rank - 1].getDefiningOp<arith::AddIOp>();
      if (!add)
        return failure();
      if (add.getLhs() == iv && loop.isDefinedOutsideOfLoop(add.getRhs()))
        baseOffset = add.getRhs();
      else if (add.getRhs() == iv && loop.isDefinedOutsideOfLoop(add.getLhs()))
        baseOffset = add.getLhs();
      else
        return failure();
    }

    Type type = read.getType();
    int64_t elemBytes = type.getIntOrFloatBitWidth() / 8;
    constexpr int64_t chunkElems = 256;
    if (elemBytes <= 0 || chunkElems > remaining / elemBytes)
      return failure();
    int64_t bytes = llvm::alignTo(chunkElems * elemBytes, alignment);
    if (bytes > remaining)
      return failure();

    SmallVector<memref::LoadOp, 2> uses;
    for (Operation &op : loop.getBody()->without_terminator())
      if (auto other = dyn_cast<memref::LoadOp>(op);
          other && other.getMemref() == base && other.getIndices() == coords)
        uses.push_back(other);
    if (uses.empty())
      return failure();

    remaining -= bytes;
    Location loc = read.getLoc();
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(anchor);
    memory.privateBuffer("dynamic_read_" + std::to_string(stripId++), type,
                         chunkElems);
    auto localType = MemRefType::get({chunkElems}, type, AffineMap{},
                                     b.getStringAttr("private"));
    Value local = b.create<LocalAllocOp>(loc, localType, chunkElems);

    b.setInsertionPoint(uses.front());
    Type i64 = b.getI64Type();
    Value iv64 = b.create<arith::IndexCastOp>(loc, i64, iv);
    Value ub64 = b.create<arith::IndexCastOp>(loc, i64, loop.getUpperBound());
    Value mask = b.create<arith::ConstantIntOp>(loc, chunkElems - 1, 64);
    Value zero64 = b.create<arith::ConstantIntOp>(loc, 0, 64);
    Value remSlot = b.create<arith::AndIOp>(loc, iv64, mask);
    Value isStart = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                            remSlot, zero64);
    auto extType = MemRefType::get({ShapedType::kDynamic}, type, AffineMap{},
                                   b.getStringAttr("external"));
    b.create<scf::IfOp>(loc, isStart, [&](OpBuilder &thenB, Location loc) {
      Value left = thenB.create<arith::SubIOp>(loc, ub64, iv64);
      Value chunkVal = thenB.create<arith::ConstantIntOp>(loc, chunkElems, 64);
      Value cnt = thenB.create<arith::MinUIOp>(loc, left, chunkVal);
      Value startOff =
          baseOffset
              ? thenB
                    .create<arith::AddIOp>(
                        loc,
                        thenB.create<arith::IndexCastOp>(loc, i64, baseOffset),
                        iv64)
                    .getResult()
              : iv64;
      SmallVector<Value> addrCoords, strideVals;
      for (size_t d = 0; d + 1 < rank; ++d) {
        addrCoords.push_back(
            thenB.create<arith::IndexCastOp>(loc, i64, coords[d]));
        strideVals.push_back(
            thenB.create<arith::ConstantIntOp>(loc, strides[d], 64));
      }
      addrCoords.push_back(startOff);
      strideVals.push_back(thenB.create<arith::ConstantIntOp>(loc, 1, 64));
      Value src = thenB.create<LinearAddressOp>(loc, extType, base, addrCoords,
                                                strideVals);
      thenB.create<TransferOp>(loc, local, src, cnt, false);
      thenB.create<FenceOp>(loc, FenceScope::Transfer);
      thenB.create<scf::YieldOp>(loc);
    });

    Operation *deadCoordOp = coords[rank - 1].getDefiningOp();
    for (memref::LoadOp ld : uses) {
      b.setInsertionPoint(ld);
      b.replaceOpWithNewOp<LoadElementOp>(ld, type, local, remSlot);
    }
    if (deadCoordOp && deadCoordOp->getBlock() == loop.getBody() &&
        deadCoordOp->use_empty() && isMemoryEffectFree(deadCoordOp))
      b.eraseOp(deadCoordOp);
    return success();
  }

  Block &owners;
  Operation *anchor;
  LocalMemory &memory;
  int64_t &remaining;
  int64_t alignment;
  mutable unsigned stripId = 0;
};

struct PromoteLocalMoments : OpRewritePattern<scf::ForOp> {
  PromoteLocalMoments(Block &owners, Operation *anchor, LocalMemory &memory,
                      int64_t &remaining, int64_t alignment)
      : OpRewritePattern(anchor->getContext()), owners(owners), anchor(anchor),
        memory(memory), remaining(remaining), alignment(alignment) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &b) const override {
    if (loop->getBlock() != &owners || !loop->hasAttr("block.moments") ||
        loop->hasAttr("dsa.vector_stream") ||
        loop->hasAttr("dsa.stream_tile") || loop.getNumResults() != 3 ||
        !loop.getResult(0).getType().isInteger(32) ||
        !loop.getResult(1).getType().isF32() ||
        !loop.getResult(2).getType().isF32() ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()) ||
        !matchPattern(loop.getInitArgs()[0], m_Zero()) ||
        !matchPattern(loop.getInitArgs()[1], m_PosZeroFloat()) ||
        !matchPattern(loop.getInitArgs()[2], m_PosZeroFloat()))
      return failure();
    auto tripOpt = getConstantIntValue(loop.getUpperBound());
    if (!tripOpt || *tripOpt < 64)
      return failure();
    int64_t trip = *tripOpt;
    int64_t paddedTrip = llvm::alignTo(trip, int64_t(64));

    Value sample = block::momentSample(*loop.getBody());
    auto terms = block::momentTerms(loop);
    if (!sample || terms.empty())
      return failure();

    arith::ExtFOp momentExt = sample.getDefiningOp<arith::ExtFOp>();
    LoadElementOp loadOp =
        momentExt ? momentExt.getIn().getDefiningOp<LoadElementOp>()
                  : sample.getDefiningOp<LoadElementOp>();
    if (!loadOp || loadOp->getBlock() != loop.getBody())
      return failure();
    auto laneCast = loadOp.getIndex().getDefiningOp<arith::IndexCastOp>();
    if (!laneCast || laneCast.getIn() != loop.getInductionVar())
      return failure();
    auto localAlloc = loadOp->getOperand(0).getDefiningOp<LocalAllocOp>();
    if (!localAlloc ||
        !loop.isDefinedOutsideOfLoop(localAlloc.getResult()) ||
        int64_t(localAlloc.getElements()) < paddedTrip)
      return failure();
    Type elemTy = loadOp.getType();
    if (momentExt) {
      if (!(elemTy.isF16() || elemTy.isBF16()) ||
          !momentExt.getType().isF32() || !loadOp.getValue().hasOneUse())
        return failure();
    } else if (!elemTy.isF32()) {
      return failure();
    }
    if (!llvm::all_of(loop.getBody()->without_terminator(),
                      [&](Operation &op) {
                        return &op == loadOp.getOperation() ||
                               llvm::is_contained(terms, &op) ||
                               isMemoryEffectFree(&op);
                      }))
      return failure();

    int64_t samplesBytes =
        elemTy.isF32() ? 0 : llvm::alignTo(paddedTrip * 4, alignment);
    int64_t scratchBytes = llvm::alignTo(2 * paddedTrip * 4, alignment);
    if (samplesBytes + scratchBytes > remaining)
      return failure();
    remaining -= (samplesBytes + scratchBytes);

    unsigned curId = momentId++;
    Location loc = loop.getLoc();
    Type f32 = b.getF32Type();
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(anchor);
    Value samplesF32;
    if (!elemTy.isF32()) {
      memory.privateBuffer("tiled_moment_samples_" + std::to_string(curId), f32,
                           paddedTrip);
      samplesF32 = b.create<LocalAllocOp>(
          loc,
          MemRefType::get({paddedTrip}, f32, AffineMap{},
                          b.getStringAttr("private")),
          paddedTrip);
    }
    memory.privateBuffer("tiled_moment_scratch_" + std::to_string(curId), f32,
                         2 * paddedTrip);
    Value momentScratch = b.create<LocalAllocOp>(
        loc,
        MemRefType::get({2 * paddedTrip}, f32, AffineMap{},
                        b.getStringAttr("private")),
        2 * paddedTrip);

    b.setInsertionPoint(loop);
    auto number = [&](int64_t v) -> Value {
      return b.create<arith::ConstantIntOp>(loc, v, 64);
    };
    Value f32Input = localAlloc.getResult();
    if (!elemTy.isF32()) {
      emitLocalMap(b, *momentExt, samplesF32, number(paddedTrip), true,
                   ValueRange{f32Input});
      b.create<FenceOp>(loc, FenceScope::Compute);
      f32Input = samplesF32;
    }
    auto summaryType =
        b.getTupleType({b.getI32Type(), b.getF32Type(), b.getF32Type()});
    Value summary = b.create<MomentStripOp>(loc, summaryType, f32Input,
                                            momentScratch, number(trip));
    b.create<FenceOp>(loc, FenceScope::Compute);
    SmallVector<Value, 3> fields;
    for (auto [pos, resTy] : llvm::enumerate(loop.getResultTypes()))
      fields.push_back(b.create<MomentFieldOp>(loc, resTy, summary,
                                               b.getI64IntegerAttr(pos)));
    b.replaceOp(loop, fields);
    return success();
  }

  Block &owners;
  Operation *anchor;
  LocalMemory &memory;
  int64_t &remaining;
  int64_t alignment;
  mutable unsigned momentId = 0;
};
} // namespace

void addScalarRowStripPatterns(mlir::RewritePatternSet &patterns, mlir::scf::ForOp jobs,
                               mlir::Value row, int64_t rows, LocalMemory &memory,
                               int64_t &remaining, int64_t alignment) {
  patterns.add<StageRepeatedRowRead>(jobs, memory, remaining, alignment);
  patterns.add<StageTiledScalarRead>(*jobs.getBody(), jobs.getOperation(),
                                     memory, remaining, alignment);
  patterns.add<StageDynamicStripScalarRead>(*jobs.getBody(),
                                            jobs.getOperation(), memory,
                                            remaining, alignment);
  patterns.add<PublishOwnerRow>(jobs, row, rows, memory, remaining, alignment);
}

void promoteLocalRowScans(mlir::scf::ForOp jobs, mlir::Value row, int64_t rows,
                          LocalMemory &memory, int64_t &remaining,
                          int64_t alignment,
                          const compilerinfra::NumericalOptions &numerical) {
  RewritePatternSet patterns(jobs.getContext());
  patterns.add<PromoteLocalInclusiveScan>(jobs, memory, remaining, alignment,
                                          numerical);
  patterns.add<PromoteLocalRowCompact>(jobs, row, rows, memory, remaining,
                                       alignment);
  patterns.add<PromoteLocalMoments>(*jobs.getBody(), jobs.getOperation(),
                                    memory, remaining, alignment);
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
  patterns.add<StageTiledScalarRead>(space.getRegion(0).front(), anchor, memory,
                                     remaining, caps.alignment);
  patterns.add<StageDynamicStripScalarRead>(space.getRegion(0).front(), anchor,
                                            memory, remaining, caps.alignment);
  walkAndApplyPatterns(&space, FrozenRewritePatternSet(std::move(patterns)));
  RewritePatternSet momentPatterns(fn.getContext());
  momentPatterns.add<PromoteLocalMoments>(space.getRegion(0).front(), anchor,
                                          memory, remaining, caps.alignment);
  walkAndApplyPatterns(&space,
                       FrozenRewritePatternSet(std::move(momentPatterns)));
  return remaining == before ? success() : memory.bind(fn, true);
}
} // namespace intentdsl::dsa
