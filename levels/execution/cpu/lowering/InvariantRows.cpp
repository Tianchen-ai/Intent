#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
void deduplicateReadOnlyPrefix(Block &blk, Operation *stopBefore) {
  auto sameAttrs = [](Operation *a, Operation *b) {
    auto filter = [](Operation *op) {
      SmallVector<NamedAttribute, 4> out;
      for (NamedAttribute na : op->getAttrs())
        if (na.getName() != "cpu.owner_common")
          out.push_back(na);
      return out;
    };
    return filter(a) == filter(b);
  };
  SmallVector<Operation *> seen;
  for (Operation &op : llvm::make_early_inc_range(blk)) {
    if (&op == stopBefore)
      break;
    if (op.getNumRegions() != 0 || op.getNumResults() == 0 ||
        (!isMemoryEffectFree(&op) && !isa<memref::LoadOp>(&op) &&
         op.getName().stripDialect() != "slice_read"))
      continue;
    Operation *match = nullptr;
    for (Operation *prev : seen) {
      if (prev->getName() == op.getName() &&
          prev->getResultTypes() == op.getResultTypes() &&
          prev->getOperands() == op.getOperands() && sameAttrs(prev, &op)) {
        match = prev;
        break;
      }
    }
    if (match) {
      if (!op.hasAttr("cpu.owner_common"))
        match->removeAttr("cpu.owner_common");
      op.replaceAllUsesWith(match);
      op.erase();
    } else {
      seen.push_back(&op);
    }
  }
}

void fuseSiblingReassociateFolds(func::FuncOp fn, const CallFacts &facts) {
  if (!kir::orderedOwners(fn))
    return;
  auto &space = fn.front().front();
  Block &body = space.getRegion(0).front();

  auto aliasGroup = [&](Value view) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(view);
    if (!arg || arg.getOwner() != &fn.front() ||
        arg.getArgNumber() >= facts.arguments.size())
      return std::nullopt;
    auto *desc = facts.arguments[arg.getArgNumber()].getAsObject();
    auto g = desc ? desc->getInteger("alias_group") : std::nullopt;
    return (g && *g >= 0) ? g : std::nullopt;
  };

  auto sameBound = [](Value a, Value b) {
    if (a == b)
      return true;
    auto ca = getConstantIntValue(a), cb = getConstantIntValue(b);
    if (ca && cb)
      return *ca == *cb;
    auto da = a.getDefiningOp<memref::DimOp>(),
         db = b.getDefiningOp<memref::DimOp>();
    return da && db && da.getSource() == db.getSource() &&
           da.getConstantIndex() &&
           da.getConstantIndex() == db.getConstantIndex();
  };

  auto isReassociateVectorSum = [](scf::ForOp loop) {
    if (!loop->hasAttr("kir.reassociate") || loop.getNumResults() == 0 ||
        !matchPattern(loop.getStep(), m_One()))
      return false;
    auto yieldOp = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    for (auto [init, iterArg, yielded] :
         llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs(),
                   yieldOp.getOperands())) {
      if (!isa<RankedTensorType>(init.getType()))
        return false;
      auto *initOp = init.getDefiningOp();
      auto add = yielded.getDefiningOp<arith::AddFOp>();
      if (!initOp || initOp->getName().stripDialect() != "lane_splat" ||
          !matchPattern(initOp->getOperand(0), m_PosZeroFloat()) || !add ||
          !kir::hasFastMath(add, arith::FastMathFlags::reassoc) ||
          (add.getLhs() != iterArg && add.getRhs() != iterArg))
        return false;
    }
    return true;
  };

  auto collectBodyReads = [&](Block &blk, DenseSet<int64_t> &reads) {
    for (Operation &op : blk.without_terminator()) {
      if (op.getNumRegions() != 0)
        return false;
      if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        auto g = aliasGroup(ld.getMemref());
        if (!g)
          return false;
        reads.insert(*g);
      } else if (op.getName().stripDialect() == "slice_read") {
        auto g = aliasGroup(op.getOperand(0));
        if (!g)
          return false;
        reads.insert(*g);
      } else if (!isMemoryEffectFree(&op)) {
        return false;
      }
    }
    return true;
  };

  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<scf::ForOp, 4> loops;
    for (auto loop : body.getOps<scf::ForOp>())
      loops.push_back(loop);
    for (size_t idx = 0; idx + 1 < loops.size() && !changed; ++idx) {
      scf::ForOp first = loops[idx], second = loops[idx + 1];
      if (!isReassociateVectorSum(first) || !isReassociateVectorSum(second) ||
          !sameBound(first.getLowerBound(), second.getLowerBound()) ||
          !sameBound(first.getUpperBound(), second.getUpperBound()))
        continue;

      DenseSet<int64_t> firstReads, secondReads, hoistedReads, writtenBetween;
      if (!collectBodyReads(*first.getBody(), firstReads) ||
          !collectBodyReads(*second.getBody(), secondReads))
        continue;

      DenseSet<Operation *> dependsOnFirst{first.getOperation()};
      SmallVector<Operation *> hoistBeforeFirst;
      bool validMid = true;
      for (Operation *cur = first->getNextNode();
           cur && cur != second.getOperation(); cur = cur->getNextNode()) {
        if (cur->getNumRegions() != 0) {
          validMid = false;
          break;
        }
        bool usesFirst = llvm::any_of(cur->getOperands(), [&](Value v) {
          Operation *def = v.getDefiningOp();
          return def && dependsOnFirst.contains(def);
        });
        if (usesFirst) {
          if (cur->getName().stripDialect() == "slice_write") {
            auto g = aliasGroup(cur->getOperand(1));
            if (!g) {
              validMid = false;
              break;
            }
            writtenBetween.insert(*g);
          } else if (auto ld = dyn_cast<memref::LoadOp>(cur)) {
            if (!aliasGroup(ld.getMemref())) {
              validMid = false;
              break;
            }
          } else if (cur->getName().stripDialect() == "slice_read") {
            if (!aliasGroup(cur->getOperand(0))) {
              validMid = false;
              break;
            }
          } else if (!isMemoryEffectFree(cur)) {
            validMid = false;
            break;
          }
          dependsOnFirst.insert(cur);
        } else {
          if (auto ld = dyn_cast<memref::LoadOp>(cur)) {
            auto g = aliasGroup(ld.getMemref());
            if (!g) {
              validMid = false;
              break;
            }
            hoistedReads.insert(*g);
          } else if (cur->getName().stripDialect() == "slice_read") {
            auto g = aliasGroup(cur->getOperand(0));
            if (!g) {
              validMid = false;
              break;
            }
            hoistedReads.insert(*g);
          } else if (!isMemoryEffectFree(cur)) {
            validMid = false;
            break;
          }
          hoistBeforeFirst.push_back(cur);
        }
      }
      if (!validMid)
        continue;

      bool secondDepends = llvm::any_of(second->getOperands(), [&](Value v) {
        Operation *def = v.getDefiningOp();
        return def && dependsOnFirst.contains(def);
      });
      if (!secondDepends) {
        secondDepends = second.getBody()
                            ->walk([&](Operation *op) {
                              for (Value v : op->getOperands())
                                if (Operation *def = v.getDefiningOp();
                                    def && dependsOnFirst.contains(def))
                                  return WalkResult::interrupt();
                              return WalkResult::advance();
                            })
                            .wasInterrupted();
      }
      if (secondDepends)
        continue;

      bool aliasConflict = llvm::any_of(writtenBetween, [&](int64_t g) {
        return firstReads.contains(g) || secondReads.contains(g) ||
               hoistedReads.contains(g);
      });
      if (aliasConflict)
        continue;

      for (Operation *op : hoistBeforeFirst)
        op->moveBefore(first);
      deduplicateReadOnlyPrefix(body, first.getOperation());

      OpBuilder b(first);
      SmallVector<Value> inits(first.getInitArgs());
      llvm::append_range(inits, second.getInitArgs());
      unsigned n1 = first.getNumResults(), n2 = second.getNumResults();
      auto fused = b.create<scf::ForOp>(
          first.getLoc(), first.getLowerBound(), first.getUpperBound(),
          first.getStep(), inits,
          [&](OpBuilder &nb, Location nloc, Value iv, ValueRange args) {
            IRMapping map1, map2;
            map1.map(first.getInductionVar(), iv);
            for (unsigned i = 0; i < n1; ++i)
              map1.map(first.getRegionIterArgs()[i], args[i]);
            map2.map(second.getInductionVar(), iv);
            for (unsigned i = 0; i < n2; ++i)
              map2.map(second.getRegionIterArgs()[i], args[n1 + i]);
            for (Operation &op : first.getBody()->without_terminator())
              nb.clone(op, map1);
            for (Operation &op : second.getBody()->without_terminator())
              nb.clone(op, map2);
            SmallVector<Value> yielded;
            for (Value y : first.getBody()->getTerminator()->getOperands())
              yielded.push_back(map1.lookupOrDefault(y));
            for (Value y : second.getBody()->getTerminator()->getOperands())
              yielded.push_back(map2.lookupOrDefault(y));
            nb.create<scf::YieldOp>(nloc, yielded);
          });
      fused->setAttr("kir.reassociate", b.getUnitAttr());
      deduplicateReadOnlyPrefix(*fused.getBody(),
                                fused.getBody()->getTerminator());
      for (unsigned i = 0; i < n1; ++i)
        first.getResult(i).replaceAllUsesWith(fused.getResult(i));
      for (unsigned i = 0; i < n2; ++i)
        second.getResult(i).replaceAllUsesWith(fused.getResult(n1 + i));
      second.erase();
      first.erase();
      changed = true;
    }
  }
}
// A computed matrix column can be packed before traversing independent
// output rows. Keep the conversion in the pack and the original multiply,
// accumulator type and evaluation order in the consumer.
void packInvariantColumn(func::FuncOp fn, const CallFacts &facts,
                         const RowMachine &machine) {
  if (!kir::orderedOwners(fn))
    return;
  auto &space = fn.front().front();
  auto &body = space.getRegion(0).front();
  if (body.getNumArguments() != 2)
    return;
  auto stores = body.getOps<memref::StoreOp>();
  auto folds = body.getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(stores) || !llvm::hasSingleElement(folds))
    return;
  auto write = *stores.begin();
  auto fold = *folds.begin();
  Value m = body.getArgument(0), k = fold.getInductionVar();
  if (!llvm::equal(write.getIndices(), body.getArguments()) ||
      !matchPattern(fold.getLowerBound(), m_Zero()) ||
      !matchPattern(fold.getStep(), m_One()) || fold.getNumResults() != 1)
    return;
  auto shape = facts.shapeOf(write.getMemref());
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!axes || !llvm::equal(axes.asArrayRef(), ArrayRef<int64_t>{0, 1}) ||
      space.getOperand(0) != write.getMemref() || space.getOperand(1) != write.getMemref())
    return;
  APInt depth;
  if (!shape || shape->size() != 2 ||
      (*shape)[1].getAsInteger().value_or(0) < facts.participants ||
      (*shape)[0].getAsInteger().value_or(0) < 2 ||
      !matchPattern(fold.getUpperBound(), m_ConstantInt(&depth)) ||
      !depth.isStrictlyPositive())
    return;
  auto group = [&](Value v) -> std::optional<int64_t> {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &fn.front() || arg.getArgNumber() >= facts.arguments.size())
      return {};
    auto *desc = facts.arguments[arg.getArgNumber()].getAsObject();
    return desc ? desc->getInteger("alias_group") : std::nullopt;
  };
  auto dst = group(write.getMemref());
  if (!dst || *dst < 0 ||
      body.walk([&](Operation *op) {
        if (auto read = dyn_cast<memref::LoadOp>(op)) {
          auto g = group(read.getMemref());
          return g && *g >= 0 && g != dst ? WalkResult::advance() : WalkResult::interrupt();
        }
        return op == write || op == fold || op->hasTrait<OpTrait::IsTerminator>() ||
                       (!op->getNumRegions() && isMemoryEffectFree(op))
                   ? WalkResult::advance() : WalkResult::interrupt();
      }).wasInterrupted())
    return;
  auto sum = fold.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
  if (!sum || !llvm::is_contained(sum.getOperands(), fold.getRegionIterArgs()[0]))
    return;
  auto product = sum.getOperand(sum.getLhs() == fold.getRegionIterArgs()[0] ? 1 : 0)
                     .getDefiningOp<arith::MulFOp>();
  if (!product)
    return;
  for (unsigned side : {0u, 1u}) {
    Value activation = product.getOperand(side);
    if (auto cv = activation.getDefiningOp<arith::ExtFOp>())
      activation = cv.getIn();
    auto lhs = activation.getDefiningOp<memref::LoadOp>();
    if (!lhs || !llvm::equal(lhs.getIndices(), SmallVector<Value>{m, k}))
      continue;
    Value rhs = product.getOperand(1 - side);
    auto widen = rhs.getDefiningOp<arith::ExtFOp>();
    if (widen && widen->getBlock() == fold.getBody())
      rhs = widen.getIn();
    else
      widen = nullptr;
    DenseSet<Operation *> slice;
    unsigned loads = 0;
    auto collect = [&](auto &&self, Value v) -> bool {
      if (v == m || v == fold.getRegionIterArgs()[0]) return false;
      auto *def = v.getDefiningOp();
      if (!def || !slice.insert(def).second) return true;
      loads += isa<memref::LoadOp>(def);
      return !def->getNumRegions() && llvm::all_of(def->getOperands(),
            [&](Value input) { return self(self, input); });
    };
    if (!collect(collect, rhs) || loads < 2)
      continue;
    auto width = rhs.getType().getIntOrFloatBitWidth() / 8;
    int64_t budget = machine.l1CacheBytes;
    if (machine.ownerStackBytes)
      budget = std::min(budget, machine.ownerStackBytes);
    if (!width || budget <= 0 || depth.getZExtValue() > uint64_t(budget / width))
      return;
    Location loc = fold.getLoc();
    int64_t depthVal = depth.getSExtValue();
    int64_t allocElems = depthVal;
    if ((allocElems * width) % 2048 == 0 && 64 % width == 0)
      allocElems += 64 / width;
    int64_t l1Budget = machine.l1CacheBytes ? (machine.l1CacheBytes * 3) / 4
                                            : budget;
    if (machine.ownerStackBytes)
      l1Budget = std::min(l1Budget, machine.ownerStackBytes);
    int64_t maxCols = std::min<int64_t>(
        std::max<int64_t>(1, machine.packedOwners),
        std::max<int64_t>(1, l1Budget / (allocElems * width)));
    int64_t colBatch = llvm::bit_floor(static_cast<uint64_t>(maxCols));
    int64_t totalRows = *(*shape)[0].getAsInteger();
    Operation *cvOp = activation != product.getOperand(side)
                          ? product.getOperand(side).getDefiningOp()
                          : nullptr;
    bool exactDotBody = llvm::all_of(
        fold.getBody()->without_terminator(), [&](Operation &op) {
          return slice.contains(&op) || &op == lhs.getOperation() ||
                 &op == cvOp || &op == widen.getOperation() ||
                 &op == product.getOperation() || &op == sum.getOperation();
        });
    int64_t rowTile = 1;
    if (exactDotBody && machine.ownerRegisters > 0) {
      for (int64_t cand : {4, 2}) {
        if (cand <= totalRows &&
            cand * colBatch + cand + colBatch + 2 <= machine.ownerRegisters) {
          rowTile = cand;
          break;
        }
      }
    }

    SmallVector<Operation *> original;
    for (auto &op : body.without_terminator()) original.push_back(&op);
    OpBuilder b(body.getTerminator());
    auto buffer = b.create<memref::AllocaOp>(loc, MemRefType::get(
        {allocElems}, rhs.getType()));
    buffer->setAttr("cpu.packed_column", b.getUnitAttr());
    auto zero = b.create<arith::ConstantIndexOp>(loc, 0);
    auto one = b.create<arith::ConstantIndexOp>(loc, 1);
    auto end = b.create<arith::ConstantIndexOp>(loc, depthVal);
    auto pack = b.create<scf::ForOp>(loc, zero, end, one);
    IRMapping map;
    map.map(k, pack.getInductionVar());
    for (auto *op : original)
      if (slice.contains(op)) op->moveBefore(pack);
    b.setInsertionPoint(pack.getBody()->getTerminator());
    for (auto &op : fold.getBody()->without_terminator())
      if (slice.contains(&op)) b.clone(op, map);
    b.create<memref::StoreOp>(loc, map.lookupOrDefault(rhs), buffer,
                             ValueRange{pack.getInductionVar()});
    b.setInsertionPointAfter(pack);
    if (rowTile == 1) {
      auto rows = b.create<arith::ConstantIndexOp>(loc, totalRows);
      auto consume = b.create<scf::ForOp>(loc, zero, rows, one);
      for (auto *op : original)
        if (!slice.contains(op)) op->moveBefore(consume.getBody()->getTerminator());
      Operation *consumer = widen ? widen.getOperation() : product.getOperation();
      b.setInsertionPoint(consumer);
      Value packed = b.create<memref::LoadOp>(loc, buffer, ValueRange{k});
      consumer->setOperand(widen ? 0 : 1 - side, packed);
      SmallVector<Operation *> packedOps;
      for (auto &op : fold.getBody()->without_terminator())
        if (slice.contains(&op)) packedOps.push_back(&op);
      for (auto *op : llvm::reverse(packedOps))
        if (op->use_empty()) op->erase();
      m.replaceAllUsesWith(consume.getInductionVar());
    } else {
      SmallVector<Operation *> preFold, postFold;
      bool seenFold = false;
      for (auto *op : original) {
        if (slice.contains(op))
          continue;
        if (op == fold.getOperation()) {
          seenFold = true;
          continue;
        }
        (seenFold ? postFold : preFold).push_back(op);
      }
      Value carryArg = fold.getRegionIterArgs()[0];
      Value otherTerm = sum.getLhs() == carryArg ? sum.getRhs() : sum.getLhs();
      auto emitConsume = [&](Value lb, Value ub, int64_t tile) {
        OpBuilder::InsertionGuard guard(b);
        auto stepVal = b.create<arith::ConstantIndexOp>(loc, tile);
        auto consume = b.create<scf::ForOp>(loc, lb, ub, stepVal);
        b.setInsertionPoint(consume.getBody()->getTerminator());
        SmallVector<Value, 4> rowCoords{consume.getInductionVar()};
        for (int64_t r = 1; r < tile; ++r)
          rowCoords.push_back(b.create<arith::AddIOp>(
              loc, consume.getInductionVar(),
              b.create<arith::ConstantIndexOp>(loc, r)));
        SmallVector<IRMapping, 4> rowMaps(tile);
        SmallVector<Value, 4> inits;
        for (int64_t r = 0; r < tile; ++r) {
          rowMaps[r].map(m, rowCoords[r]);
          for (Operation *op : preFold)
            b.clone(*op, rowMaps[r]);
          inits.push_back(rowMaps[r].lookupOrDefault(fold.getInitArgs()[0]));
        }
        auto tiledFold = b.create<scf::ForOp>(
            loc, rowMaps[0].lookupOrDefault(fold.getLowerBound()),
            rowMaps[0].lookupOrDefault(fold.getUpperBound()),
            rowMaps[0].lookupOrDefault(fold.getStep()), inits,
            [&](OpBuilder &fb, Location, Value iv, ValueRange iterArgs) {
              Value packedVal =
                  fb.create<memref::LoadOp>(loc, buffer, ValueRange{iv});
              if (widen) {
                IRMapping wm;
                wm.map(widen.getIn(), packedVal);
                packedVal = fb.clone(*widen, wm)->getResult(0);
              }
              SmallVector<Value, 4> yields;
              for (int64_t r = 0; r < tile; ++r) {
                IRMapping fm = rowMaps[r];
                fm.map(k, iv);
                fm.map(carryArg, iterArgs[r]);
                Value lhsVal = fb.clone(*lhs.getOperation(), fm)->getResult(0);
                fm.map(lhs.getResult(), lhsVal);
                Value actVal = lhsVal;
                if (cvOp) {
                  actVal = fb.clone(*cvOp, fm)->getResult(0);
                  fm.map(cvOp->getResult(0), actVal);
                }
                fm.map(product.getOperand(side), actVal);
                fm.map(product.getOperand(1 - side), packedVal);
                Value prodVal =
                    fb.clone(*product.getOperation(), fm)->getResult(0);
                fm.map(otherTerm, prodVal);
                Value sumVal = fb.clone(*sum.getOperation(), fm)->getResult(0);
                yields.push_back(sumVal);
              }
              fb.create<scf::YieldOp>(loc, yields);
            });
        tiledFold->setAttrs(fold->getAttrs());
        for (int64_t r = 0; r < tile; ++r) {
          rowMaps[r].map(fold.getResult(0), tiledFold.getResult(r));
          for (Operation *op : postFold)
            b.clone(*op, rowMaps[r]);
        }
      };
      int64_t fullRows = (totalRows / rowTile) * rowTile;
      if (fullRows > 0)
        emitConsume(zero, b.create<arith::ConstantIndexOp>(loc, fullRows),
                    rowTile);
      if (fullRows < totalRows)
        emitConsume(b.create<arith::ConstantIndexOp>(loc, fullRows),
                    b.create<arith::ConstantIndexOp>(loc, totalRows), 1);
      for (Operation *op : llvm::reverse(postFold))
        op->erase();
      fold.erase();
      for (Operation *op : llvm::reverse(preFold))
        if (op->use_empty())
          op->erase();
    }
    body.eraseArgument(0);
    space.eraseOperand(0);
    space.setAttr("axes", b.getDenseI64ArrayAttr(axes.asArrayRef().drop_front()));
    return;
  }
}
// Scalar owner formation can rematerialize a whole reduction for each
// element in its epilogue. Distribute rows to workers and run only the
// dependent scalar epilogue in the member loop. No reduction is reordered.
void shareReductions(func::FuncOp fn, const CallFacts &facts) {
  if (!kir::orderedOwners(fn))
    return;
  auto &space = fn.front().front();
  auto &body = space.getRegion(0).front();
  if (body.getNumArguments() < 2)
    return;
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  unsigned last = body.getNumArguments() - 1;
  auto *shape = facts.shapeOf(space.getOperand(last));
  if (!axes || !shape || axes[last] < 0 || size_t(axes[last]) >= shape->size())
    return;
  int64_t members = (*shape)[axes[last]].getAsInteger().value_or(0);
  if (members < 2 ||
      kir::ownerCount(&space, facts) / members < facts.participants)
    return;

  llvm::DenseSet<int64_t> reads, writes;
  auto record = [&](Value view, llvm::DenseSet<int64_t> &groups) {
    auto arg = dyn_cast<BlockArgument>(view);
    if (!arg || arg.getOwner() != &fn.front() ||
        arg.getArgNumber() >= facts.arguments.size())
      return false;
    auto *desc = facts.arguments[arg.getArgNumber()].getAsObject();
    auto group = desc ? desc->getInteger("alias_group") : std::nullopt;
    if (!group || *group < 0)
      return false;
    groups.insert(*group);
    return true;
  };
  DenseSet<Value> varying{body.getArgument(last)};
  SmallVector<Operation *> epilogue;
  bool reduction = false;
  for (auto &op : body.without_terminator()) {
    bool varies = false;
    if (op.walk([&](Operation *inner) {
            varies |= llvm::any_of(inner->getOperands(), [&](Value v) {
              return varying.contains(v);
            });
            bool safe;
            if (auto read = dyn_cast<memref::LoadOp>(inner))
              safe = record(read.getMemref(), reads);
            else if (auto store = dyn_cast<memref::StoreOp>(inner))
              safe = inner == &op && record(store.getMemref(), writes) &&
                     llvm::is_contained(store.getIndices(),
                                        body.getArgument(last));
            else
              safe = isa<scf::ForOp, scf::YieldOp>(inner) ||
                     (!inner->getNumRegions() && isMemoryEffectFree(inner));
            return safe ? WalkResult::advance() : WalkResult::interrupt();
          }).wasInterrupted())
      return;
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (varies)
        return;
      reduction |= loop.getNumRegionIterArgs() != 0;
    }
    if (varies) {
      varying.insert(op.getResults().begin(), op.getResults().end());
      epilogue.push_back(&op);
    }
  }
  if (!reduction || writes.empty() ||
      llvm::any_of(reads, [&](int64_t g) { return writes.contains(g); }))
    return;

  OpBuilder b(body.getTerminator());
  auto loc = space.getLoc();
  auto constant = [&](int64_t i) {
    return b.create<arith::ConstantIndexOp>(loc, i);
  };
  Value zero = constant(0), upper = constant(members), one = constant(1);
  auto loop = b.create<scf::ForOp>(loc, zero, upper, one);
  body.getArgument(last).replaceAllUsesWith(loop.getInductionVar());
  for (auto *op : epilogue)
    op->moveBefore(loop.getBody()->getTerminator());
  body.eraseArgument(last);
  space.eraseOperand(last);
  space.setAttr("axes", b.getDenseI64ArrayAttr(axes.asArrayRef().drop_back()));
}

struct InvariantRowsPass
    : PassWrapper<InvariantRowsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InvariantRowsPass)
  const CallFacts *facts;
  const RowMachine *machine;
  InvariantRowsPass(const CallFacts *facts, const RowMachine *machine) : facts(facts), machine(machine) {}
  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      fuseSiblingReassociateFolds(fn, *facts);
      shareReductions(fn, *facts);
      if (machine) packInvariantColumn(fn, *facts, *machine);
    }
  }
};
} // namespace

void addInvariantRowsPass(OpPassManager &pm, const CallFacts *facts, const RowMachine *machine) {
  pm.addPass(std::make_unique<InvariantRowsPass>(facts, machine));
}
} // namespace intentdsl::cpu
