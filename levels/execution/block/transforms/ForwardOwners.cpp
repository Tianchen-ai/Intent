#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/MapVector.h"
using namespace mlir;
namespace intentdsl::block {
// Expand a bounded private slab into SSA. The dry run and the rewrite use
// the same interpreter for induction values, memory addresses and work limit.
namespace {
// An unbatched ordered region may run under a single-owner guard. Rewrite
// only the guarded block, leaving the launch predicate and its prologue intact.
Block &workingBlock(Operation &space) {
  Block &bb = space.getRegion(0).front();
  if (bb.getNumArguments() == 1) {
    for (auto branch : bb.getOps<scf::IfOp>()) {
      auto cmp = branch.getCondition().getDefiningOp<arith::CmpIOp>();
      if (cmp && cmp.getPredicate() == arith::CmpIPredicate::eq &&
          cmp.getLhs() == bb.getArgument(0) && matchPattern(cmp.getRhs(), m_Zero()) &&
          branch.getNumResults() == 0)
        return *branch.thenBlock();
    }
  }
  return bb;
}

BlockArgument storedView(Block &bb) {
  BlockArgument arg;
  bb.walk([&](memref::StoreOp store) {
    arg = dyn_cast<BlockArgument>(store.getMemref());
    return WalkResult::interrupt();
  });
  return arg;
}

struct Forward {
  Operation &space;
  ArrayRef<int64_t> dims, strides;
  OpBuilder *build;
  BlockArgument view;
  bool singleOwner;
  int64_t capacity;
  SmallVector<Value> projection;
  llvm::SmallDenseSet<int64_t> addresses;
  llvm::SmallDenseSet<int64_t> written;
  size_t accesses = 0, initialReads = 0;
  size_t work = 0;
  llvm::SmallDenseMap<Value, int64_t> integers;
  IRMapping ssa;
  llvm::MapVector<int64_t, std::pair<SmallVector<Value>, Value>> writes;
  llvm::DenseMap<int64_t, Value> memory;
  llvm::DenseMap<Attribute, Value> constants;
  void index(Value v, int64_t i) {
    integers[v] = i;
    if (build) {
      auto attr = build->getIntegerAttr(v.getType(), i);
      auto &value = constants[attr];
      if (!value)
        value = build->create<arith::ConstantOp>(space.getLoc(), attr);
      ssa.map(v, value);
    }
  }
  std::optional<int64_t> known(Value v) const {
    if (auto it = integers.find(v); it != integers.end())
      return it->second;
    IntegerAttr attr;
    if (matchPattern(v, m_Constant(&attr)) && attr.getValue().getBitWidth() <= 64)
      return attr.getInt();
    return std::nullopt;
  }

  bool foldIndex(Operation &op) {
    if (op.getName().getDialectNamespace() != "arith" || op.getNumResults() != 1 ||
        !(op.getResult(0).getType().isIndex() || op.getResult(0).getType().isInteger(1)))
      return false;
    SmallVector<Attribute> attrs;
    for (auto v : op.getOperands()) {
      auto n = known(v);
      if (!n)
        return false;
      attrs.push_back(IntegerAttr::get(v.getType(), *n));
    }
    // fold hooks may update their operation in place; probing a candidate
    // must leave the input program intact.
    Operation *copy = op.clone();
    SmallVector<OpFoldResult> folded;
    std::optional<int64_t> result;
    if (succeeded(copy->fold(attrs, folded)) && folded.size() == 1) {
      if (auto attr = dyn_cast_if_present<IntegerAttr>(folded[0].dyn_cast<Attribute>()))
        result = attr.getInt();
      else if (Value v = folded[0].dyn_cast<Value>())
        result = known(v);
    }
    copy->destroy();
    if (result)
      index(op.getResult(0), *result);
    return result.has_value();
  }

  bool body(Block &block) {
    for (auto &op : block.without_terminator()) {
      for (Value result : op.getResults())
        integers.erase(result);
      constexpr size_t maxWork = 24576;
      if (++work > maxWork)
        return false;
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        auto lo = known(loop.getLowerBound()), hi = known(loop.getUpperBound());
        if (!lo || !hi || known(loop.getStep()) != 1)
          return false;
        auto lower = *lo, upper = *hi;
        if (upper > lower) {
          uint64_t iterations = uint64_t(upper) - uint64_t(lower);
          if (iterations > maxWork - work)
            return false;
          work += iterations;
        }
        SmallVector<Value> carry;
        if (build)
          for (auto v : loop.getInitArgs())
            carry.push_back(ssa.lookupOrDefault(v));
        for (int64_t i = lower; i < upper; ++i) {
          index(loop.getInductionVar(), i);
          if (build)
            ssa.map(loop.getRegionIterArgs(), carry);
          if (!body(*loop.getBody()))
            return false;
          if (build) {
            carry.clear();
            for (auto v : loop.getBody()->getTerminator()->getOperands())
              carry.push_back(ssa.lookupOrDefault(v));
          }
        }
        if (build)
          ssa.map(loop.getResults(), carry);
        continue;
      }
      if (auto c = dyn_cast<arith::ConstantIndexOp>(op)) {
        index(c, c.value());
        continue;
      }
      if (auto d = dyn_cast<memref::DimOp>(op)) {
        if (!d.getConstantIndex() || d.getSource() != view)
          return false;
        index(d, dims[*d.getConstantIndex()]);
        continue;
      }
      if (foldIndex(op))
        continue;
      auto load = dyn_cast<memref::LoadOp>(op);
      auto store = dyn_cast<memref::StoreOp>(op);
      if (load || store) {
        auto coords = load ? load.getIndices() : store.getIndices();
        if ((load ? load.getMemref() : store.getMemref()) != view ||
            coords.size() != dims.size())
          return false;
        auto &owners = space.getRegion(0).front();
        SmallVector<Value> origin(coords.size());
        int64_t address = 0;
        for (auto [i, coord] : llvm::enumerate(coords)) {
          if (auto arg = dyn_cast<BlockArgument>(coord); arg && arg.getOwner() == &owners) {
            origin[i] = arg;
            continue;
          }
          auto n = known(coord);
          int64_t term;
          if (!n || *n < 0 || *n >= dims[i] ||
              __builtin_mul_overflow(*n, strides[i], &term) ||
              __builtin_add_overflow(address, term, &address))
            return false;
        }
        if (projection.empty()) {
          projection = origin;
          if (!singleOwner && llvm::any_of(owners.getArguments(), [&](Value iv) {
                return !llvm::is_contained(origin, iv);
              }))
            return false;
        } else if (origin != projection) {
          return false;
        }
        bool first = addresses.insert(address).second;
        if (int64_t(addresses.size()) > capacity)
          return false;
        ++accesses;
        if (store)
          written.insert(address);
        else if (first)
          ++initialReads;
        if (build) {
          auto &value = memory[address];
          if (load) {
            if (!value)
              value = build->clone(op, ssa)->getResult(0);
            ssa.map(load.getResult(), value);
          } else {
            value = ssa.lookupOrDefault(store.getValue());
            SmallVector<Value> mapped;
            for (auto v : coords)
              mapped.push_back(ssa.lookupOrDefault(v));
            writes[address] = {mapped, value};
          }
        }
        continue;
      }
      if (op.getNumRegions() || !isMemoryEffectFree(&op) ||
          op.getNumResults() != 1)
        return false;
      if (build)
        build->clone(op, ssa);
    }
    return true;
  }
};
} // namespace
bool canForwardOwners(Operation *space,
                      const compilerinfra::TargetProfile &target, double *gain) {
  auto caps = target.services.get<OwnerMachine>();
  auto fn = space->getParentOfType<func::FuncOp>();
  auto f = target.services.get<CallFacts>();
  if (!caps || !f || caps->residentElements <= 0)
    return false;
  auto &bb = workingBlock(*space);
  auto view = storedView(bb);
  if (!view || view.getOwner() != &fn.front() || view.getArgNumber() >= f->arguments.size())
    return false;
  auto *desc = f->arguments[view.getArgNumber()].getAsObject();
  auto *shape = desc ? desc->getArray("shape") : nullptr;
  auto *layout = desc ? desc->getArray("strides") : nullptr;
  if (!shape || !layout || shape->empty() || shape->size() != layout->size())
    return false;
  SmallVector<int64_t> dims, strides;
  SmallVector<std::pair<int64_t,int64_t>> spans;
  for (auto [extent, stride] : llvm::zip(*shape, *layout)) {
    auto n = extent.getAsInteger(), s = stride.getAsInteger();
    if (!n || !s || *n <= 0 || *s == INT64_MIN)
      return false;
    dims.push_back(*n);
    strides.push_back(*s);
    if (*n > 1)
      spans.emplace_back(std::abs(*s), *n);
  }
  bool single = &bb != &space->getRegion(0).front();
  if (!single) {
    // Distinct logical owner coordinates must name disjoint storage.
    llvm::sort(spans);
    int64_t covered = 0;
    for (auto [stride, count] : spans) {
      int64_t span;
      if (stride <= covered || __builtin_mul_overflow(count - 1, stride, &span) ||
          __builtin_add_overflow(covered, span, &covered))
        return false;
    }
  }
  Forward plan{*space, dims, strides, nullptr, view, single, caps->residentElements};
  if (!plan.body(bb))
    return false;
  size_t transfers = plan.initialReads + plan.written.size();
  if (!transfers || transfers >= plan.accesses)
    return false;
  if (gain)
    *gain = double(plan.accesses) / transfers;
  return true;
}
LogicalResult forwardOwners(func::FuncOp fn) {
  auto &space = fn.front().front();
  if (!space.hasAttr("block.forward_slab"))
    return success();
  auto &bb = workingBlock(space);
  auto view = storedView(bb);
  if (!view || view.getOwner() != &fn.front())
    return space.emitError("missing resident view");
  auto slot = view.getArgNumber();
  auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape"),
       strides = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.strides");
  if (!dims || !strides || dims.size() != strides.size())
    return space.emitError("missing resident view layout");
  Block next;
  OpBuilder b(fn.getContext());
  b.setInsertionPointToEnd(&next);
  Forward plan{space, dims.asArrayRef(), strides.asArrayRef(), &b, view,
               &bb != &space.getRegion(0).front(), INT64_MAX};
  if (!plan.body(bb))
    return space.emitError("invalid static owner working set");
  for (auto &[key, write] : plan.writes)
    b.create<memref::StoreOp>(space.getLoc(), write.second, view,
                              write.first);
  while (auto *last = bb.back().getPrevNode())
    last->erase();
  bb.getOperations().splice(bb.begin(), next.getOperations());
  return success();
}
} // namespace intentdsl::block
