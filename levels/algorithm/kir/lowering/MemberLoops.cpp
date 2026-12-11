#include "BoundExtent.h"
#include "OwnerAssembly.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"

namespace intentdsl::kir {
using namespace mlir;
namespace {
// C(x-y) equals C(x)-C(y) for round-to-nearest binary32 when both
// nonnegative indices and the signed difference fit its exact integer range.
// Expose the affine coordinates to panel access analysis only in that range.
void exposeExactDifferences(Operation &space, const CallFacts *facts, bool narrow) {
  auto exact = [&](Value v) {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || !v.getType().isIndex())
      return false;
    if (arg.getOwner() == &space.getRegion(0).front()) {
      unsigned i = arg.getArgNumber();
      auto n =
          boundExtent(space.getOperand(i),
                      space.getAttrOfType<DenseI64ArrayAttr>("axes")[i], facts);
      return n && *n > 0 && *n <= (1 << 24);
    }
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    APInt n;
    return loop && loop.getInductionVar() == v &&
           matchPattern(loop.getLowerBound(), m_Zero()) &&
           matchPattern(loop.getUpperBound(), m_ConstantInt(&n)) &&
           n.isStrictlyPositive() && n.ule(1 << 24);
  };
  space.walk([&](Operation *op) {
    if (op->getName().getStringRef() != "kir.map" ||
        op->getAttrOfType<StringAttr>("opcode") != "cast" ||
        op->hasAttr("saturate") || !op->getResult(0).getType().isF32())
      return;
    auto sub = op->getOperand(0).getDefiningOp<arith::SubIOp>();
    if (!sub || !exact(sub.getLhs()) || !exact(sub.getRhs()))
      return;
    OpBuilder b(op);
    auto cvt = [&](Value v) {
      return b.create<arith::SIToFPOp>(
          op->getLoc(), b.getF32Type(),
          b.create<arith::IndexCastOp>(op->getLoc(), narrow ? b.getI32Type() : b.getI64Type(), v));
    };
    auto value = b.create<arith::SubFOp>(op->getLoc(), cvt(sub.getLhs()),
                                         cvt(sub.getRhs()));
    op->getResult(0).replaceAllUsesWith(value.getResult());
    op->erase();
  });
}
bool readOnly(Operation *op) {
  return !op->walk([](Operation *nested) {
              return isa<memref::LoadOp, scf::ForOp, scf::IfOp>(nested) ||
                             nested->getName().stripDialect() == "slice_read" ||
                             isMemoryEffectFree(nested)
                         ? WalkResult::advance()
                         : WalkResult::interrupt();
            }).wasInterrupted();
}

// Read-only expressions may be shared across disjoint Out publications. In
// particular, a normalization consumed by two stores has a common peak and
// mass even if another publication appears between the SSA uses. Restrict the
// proof to immutable ABI inputs and spaces whose only effects are reads and
// independent output stores.
bool shareInputExpressions(Operation &space, const llvm::json::Array &abi) {
  auto fn = space.getParentOfType<func::FuncOp>();
  auto direction = [&](Value v, StringRef expected) {
    auto arg = dyn_cast<BlockArgument>(v);
    return arg && arg.getOwner() == &fn.front() &&
           abi[arg.getArgNumber()].getAsObject()->getString("direction") == expected;
  };
  auto safe = [&](Operation *op) {
    if (auto load = dyn_cast<memref::LoadOp>(op))
      return direction(load.getMemref(), "In");
    if (auto store = dyn_cast<memref::StoreOp>(op))
      return direction(store.getMemref(), "Out");
    if (op->getName().stripDialect() == "slice_read")
      return direction(op->getOperand(0), "In");
    if (op->getName().stripDialect() == "slice_write")
      return direction(op->getOperand(1), "Out");
    return isa<scf::IfOp, scf::ForOp>(op) || isMemoryEffectFree(op) ||
           op == &space || op->getName().stripDialect() == "end";
  };
  if (space.walk([&](Operation *op) {
        return safe(op) ? WalkResult::advance() : WalkResult::interrupt();
      }).wasInterrupted())
    return false;
  space.walk([&](Block *body) {
    DenseMap<llvm::hash_code, SmallVector<Operation *, 1>> known;
    for (Operation &op : llvm::make_early_inc_range(body->without_terminator())) {
      if (!op.getNumResults() || !readOnly(&op))
        continue;
      // Region-internal SSA numbers differ between duplicate folds. External
      // bounds and identities form an inexpensive key before the full check.
      auto key = llvm::hash_combine(op.getName(), llvm::hash_combine_range(
          op.operand_begin(), op.operand_end()));
      auto &candidates = known[key];
      auto hit = llvm::find_if(candidates, [&](Operation *v) {
        return OperationEquivalence::isEquivalentTo(
            v, &op, OperationEquivalence::IgnoreLocations);
      });
      if (hit == candidates.end()) {
        candidates.push_back(&op);
      } else {
        op.replaceAllUsesWith((*hit)->getResults());
        op.erase();
      }
    }
  });
  return true;
}

// Combine independent folds over the same member interval. Both regions
// execute the same reads in the same per-result order; values derived from
// the first fold may move past the second only if it does not consume them.
void fuseReadFolds(Block &body, bool disjointOutputs) {
  auto publication = [&](Operation *op) {
    return disjointOutputs && (isa<memref::StoreOp>(op) || op->getName().stripDialect() == "slice_write");
  };
  scf::ForOp first;
  for (Operation &op : llvm::make_early_inc_range(body.without_terminator())) {
    if (!readOnly(&op) && !publication(&op)) {
      first = nullptr;
      continue;
    }
    auto next = dyn_cast<scf::ForOp>(op);
    if (!next)
      continue;
    if (!first || !first->hasAttr("kir.reassociate") ||
        !next->hasAttr("kir.reassociate") ||
        first.getLowerBound() != next.getLowerBound() ||
        first.getUpperBound() != next.getUpperBound() ||
        first.getStep() != next.getStep()) {
      first = next;
      continue;
    }
    if (OperationEquivalence::isEquivalentTo(
            first, next, OperationEquivalence::IgnoreLocations)) {
      next->replaceAllUsesWith(first->getResults());
      next.erase();
      continue;
    }
    if (first.getNumResults() != 1 || next.getNumResults() != 1 ||
        (!first.getResult(0).getType().isF32() &&
         !(disjointOutputs && isa<RankedTensorType>(first.getResult(0).getType()))) ||
        !isa<RankedTensorType>(next.getResult(0).getType())) {
      first = next;
      continue;
    }
    llvm::SmallDenseSet<Value> later(first.getResults().begin(),
                                     first.getResults().end());
    SmallVector<Operation *> after;
    bool barrier = false;
    auto depends = [&](Value v) { return later.contains(v); };
    for (auto *p = first->getNextNode(); p != next; p = p->getNextNode()) {
      bool branch = isa<scf::IfOp>(p) && isMemoryEffectFree(p);
      if (!branch && (p->getNumRegions() || (!isPure(p) && !publication(p)))) {
        barrier = true;
        break;
      }
      // Even if its condition is independent, a guarded epilogue can
      // consume the result of the first fold in its body. Keep it after
      // the fused loop so it still sees the completed reduction.
      if (branch || publication(p) || llvm::any_of(p->getOperands(), depends)) {
        after.push_back(p);
        later.insert(p->getResults().begin(), p->getResults().end());
      }
    }
    llvm::SetVector<Value> used;
    getUsedValuesDefinedAbove(next->getRegions(), used);
    if (barrier || llvm::any_of(used, depends) ||
        llvm::any_of(next->getOperands(), depends)) {
      first = next;
      continue;
    }
    SmallVector<Value> inits(first.getInitArgs());
    llvm::append_range(inits, next.getInitArgs());
    OpBuilder b(next);
    auto fused = b.create<scf::ForOp>(
        next.getLoc(), next.getLowerBound(), next.getUpperBound(),
        next.getStep(), inits,
        [&](OpBuilder &at, Location l, Value iv, ValueRange args) {
          SmallVector<Value> yield;
          for (auto src : {first, next}) {
            IRMapping map;
            map.map(src.getInductionVar(), iv);
            map.map(src.getRegionIterArgs(),
                    args.take_front(src.getNumResults()));
            args = args.drop_front(src.getNumResults());
            for (auto &inst : src.getBody()->without_terminator())
              at.clone(inst, map);
            for (Value v : src.getBody()->getTerminator()->getOperands())
              yield.push_back(map.lookupOrDefault(v));
          }
          at.create<scf::YieldOp>(l, yield);
        });
    fused->setAttr("kir.reassociate", b.getUnitAttr());
    first->replaceAllUsesWith(
        fused.getResults().take_front(first.getNumResults()));
    next->replaceAllUsesWith(
        fused.getResults().drop_front(first.getNumResults()));
    for (auto *p : llvm::reverse(after))
      p->moveAfter(fused);
    first.erase();
    next.erase();
    first = fused;
  }
}
// Interchange a complete output member axis with its inner reduction. A
// carried scalar becomes one vector of independent states. The reduction
// order of every original member is preserved.
bool widenPublication(scf::ForOp outer, StringRef dialect,
                      const CallFacts *facts, int64_t limit,
                      const llvm::json::Array &abi) {
  if (outer.getNumResults() || !matchPattern(outer.getLowerBound(), m_Zero()) ||
      !matchPattern(outer.getStep(), m_One()))
    return false;
  auto &body = *outer.getBody();
  auto iv = outer.getInductionVar();
  auto stores = llvm::to_vector(body.getOps<memref::StoreOp>());
  auto loops = llvm::to_vector(body.getOps<scf::ForOp>());
  if (stores.size() != 1 || loops.size() != 1 ||
      stores[0]->getNextNode() != body.getTerminator())
    return false;
  auto store = stores[0];
  auto out = dyn_cast<BlockArgument>(store.getMemref());
  APInt extent;
  if (!out || store.getIndices().empty() || store.getIndices().back() != iv ||
      !matchPattern(outer.getUpperBound(), m_ConstantInt(&extent)) ||
      extent.isNegative() || extent.isZero() || extent.getSExtValue() > limit ||
      boundExtent(out, store.getIndices().size() - 1, facts) !=
          extent.getSExtValue())
    return false;
  auto desc = [&](BlockArgument arg) {
    return abi[arg.getArgNumber()].getAsObject();
  };
  if (desc(out)->getString("direction") != "Out")
    return false;
  auto &outShape = *desc(out)->getArray("dims");
  auto fold = loops[0];
  if (fold.getNumResults() != 1 || !fold.getResult(0).getType().isF32() ||
      !(fold->hasAttr("kir.contract_fold") || fold->hasAttr("kir.ordered_members") ||
        fold->hasAttr("kir.reassociate")))
    return false;
  DenseSet<Value> varying{iv, fold.getRegionIterArgs()[0], fold.getResult(0)};
  auto uniform = [&](Value x) { return !varying.contains(x); };
  auto check = [&](Operation &op) {
    if (auto read = dyn_cast<memref::LoadOp>(op)) {
      auto view = dyn_cast<BlockArgument>(read.getMemRef());
      if (!view || desc(view)->getString("direction") != "In")
        return false;
      if (llvm::all_of(read.getIndices(), uniform))
        return true;
      auto &inShape = *desc(view)->getArray("dims");
      // Block vectors take their lanes from the explicit induction variable.
      // CPU vectors also name each repeated ABI dimension by its occurrence.
      if (read.getIndices().back() != iv ||
          !llvm::all_of(read.getIndices().drop_back(), uniform) ||
          (dialect == "block" ? inShape.back() != outShape.back()
                              : !sameLastMember(inShape, outShape)))
        return false;
      varying.insert(read.getResult());
      return true;
    }
    if (op.getName().stripDialect() == "slice_read") {
      auto view = dyn_cast<BlockArgument>(op.getOperand(0));
      return view && desc(view)->getString("direction") == "In" &&
             llvm::all_of(op.getOperands(), uniform);
    }
    if (!isMemoryEffectFree(&op) || op.getNumRegions() ||
        op.getNumResults() != 1)
      return false;
    if (llvm::all_of(op.getOperands(), uniform))
      return true;
    if (llvm::is_contained(op.getOperands(), iv) ||
        !(op.getName().getDialectNamespace() == "arith" ||
          op.getName().getDialectNamespace() == "math") ||
        !llvm::all_of(op.getOperandTypes(),
                      [](Type t) { return isa<FloatType>(t) && !t.isF64(); }) ||
        !isa<FloatType>(op.getResult(0).getType()))
      return false;
    varying.insert(op.getResult(0));
    return true;
  };
  for (Operation &op : body.without_terminator()) {
    if (&op == store.getOperation())
      continue;
    if (&op == fold.getOperation()) {
      if (!llvm::all_of(fold->getOperands(), uniform) ||
          !llvm::all_of(fold.getBody()->without_terminator(), check))
        return false;
    } else if (!check(op))
      return false;
  }
  if (!llvm::all_of(store.getIndices().drop_back(), uniform) ||
      !varying.contains(store.getValue()))
    return false;
  OpBuilder b(outer);
  auto loc = outer.getLoc();
  auto type = [&](Type elem) {
    return RankedTensorType::get({ShapedType::kDynamic}, elem);
  };
  IRMapping map;
  auto axis = [&](size_t rank) {
    return b.getNamedAttr("axis", b.getI64IntegerAttr(rank - 1));
  };
  auto splat = [&](Value x) -> Value {
    if (isa<RankedTensorType>(x.getType()))
      return x;
    return b.create<OrderedLaneSplat>(loc, TypeRange{type(x.getType())},
               ValueRange{x, out}, ArrayRef<NamedAttribute>{axis(store.getIndices().size())})
        ->getResult(0);
  };
  auto lower = [&](Operation &op) {
    auto v = op.getResult(0);
    if (!varying.contains(v)) {
      b.clone(op, map);
      return;
    }
    SmallVector<Value> args;
    if (auto read = dyn_cast<memref::LoadOp>(op)) {
      args.push_back(read.getMemRef());
      for (Value i : read.getIndices().drop_back())
        args.push_back(map.lookupOrDefault(i));
      map.map(v, b.create<OrderedSliceRead>(loc, TypeRange{type(v.getType())},
                     args, ArrayRef<NamedAttribute>{axis(args.size())})->getResult(0));
      return;
    }
    for (Value x : op.getOperands())
      args.push_back(splat(map.lookupOrDefault(x)));
    auto *member = op.clone();
    member->setOperands(args);
    member->getResult(0).setType(type(v.getType()));
    map.map(v, b.insert(member)->getResult(0));
  };
  for (Operation &op : body.without_terminator()) {
    if (&op == fold.getOperation()) {
      auto vectorLoop = b.create<scf::ForOp>(
          loc, map.lookupOrDefault(fold.getLowerBound()),
          map.lookupOrDefault(fold.getUpperBound()),
          map.lookupOrDefault(fold.getStep()),
          ValueRange{splat(map.lookupOrDefault(fold.getInitArgs()[0]))},
          [&](OpBuilder &at, Location l, Value k, ValueRange carry) {
            OpBuilder::InsertionGuard guard(b);
            b.restoreInsertionPoint(at.saveInsertionPoint());
            map.map(fold.getInductionVar(), k);
            map.map(fold.getRegionIterArgs()[0], carry.front());
            for (Operation &term : fold.getBody()->without_terminator())
              lower(term);
            b.create<scf::YieldOp>(
                l, map.lookup(fold.getBody()->getTerminator()->getOperand(0)));
          });
      vectorLoop->setAttrs(fold->getAttrDictionary());
      if (vectorLoop->removeAttr("kir.contract_fold"))
        vectorLoop->setAttr("kir.reassociate", b.getUnitAttr());
      if (vectorLoop->removeAttr("kir.ordered_members"))
        vectorLoop->setAttr("block.ordered_members", b.getUnitAttr());
      map.map(fold.getResult(0), vectorLoop.getResult(0));
    } else if (&op == store.getOperation()) {
      SmallVector<Value> args{map.lookup(store.getValue()), out};
      for (Value i : store.getIndices().drop_back())
        args.push_back(map.lookupOrDefault(i));
      b.create<OrderedSliceWrite>(loc, TypeRange{}, args,
                                       ArrayRef<NamedAttribute>{axis(store.getIndices().size())});
    } else {
      lower(op);
    }
  }
  outer.erase();
  return true;
}
} // namespace

void widenMemberLoops(func::FuncOp fn, StringRef dialect,
                      const CallFacts *facts, int64_t limit) {
  fn.walk([](scf::ForOp loop) {
    if (loop->removeAttr("kir.reduce_fold") &&
        llvm::all_of(loop.getBody()->without_terminator(), [](Operation &op) {
          return !op.getNumRegions() && readOnly(&op);
        }))
      loop->setAttr("kir.reassociate", UnitAttr::get(loop.getContext()));
  });
  if (!limit)
    return;
  auto abi = llvm::json::parse(fn->getAttrOfType<StringAttr>("kir.abi"));
  if (!abi) {
    llvm::consumeError(abi.takeError());
    return;
  }
  for (auto &space : fn.front().without_terminator()) {
    if (space.getName().stripDialect() != "owner_space")
      continue;
    auto &body = space.getRegion(0).front();
    for (auto loop : llvm::make_early_inc_range(body.getOps<scf::ForOp>()))
      widenPublication(loop, dialect, facts, limit, *abi->getAsArray());
    exposeExactDifferences(space, facts, dialect == "block");
    if (dialect == "block")
      space.walk([](Operation *op) {
        if (op->getName().getStringRef() != "kir.map" ||
            op->getAttrOfType<StringAttr>("opcode") != "cast" ||
            op->hasAttr("saturate") || !op->getOperand(0).getType().isIndex() ||
            !op->getResult(0).getType().isF32())
          return;
        // Panel legality and tiling consume typed arithmetic. Keep the signed
        // difference in index precision through to the one floating conversion.
        OpBuilder b(op);
        auto wide = b.create<arith::IndexCastOp>(op->getLoc(), b.getI64Type(), op->getOperand(0));
        auto result = b.create<arith::SIToFPOp>(op->getLoc(), b.getF32Type(), wide);
        op->getResult(0).replaceAllUsesWith(result);
        op->erase();
      });
    bool disjointOutputs = dialect == "block" && shareInputExpressions(space, *abi->getAsArray());
    fuseReadFolds(body, disjointOutputs);
  }
}
} // namespace intentdsl::kir
