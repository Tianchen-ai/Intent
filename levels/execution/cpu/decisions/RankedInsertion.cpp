#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/ScoreCache.h"
#include "intentdsl/levels/structured/shared/analysis/SelectionOrder.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {

void cloneAndFoldRegionBlock(Block &block, RewriterBase &rw, IRMapping &map) {
  for (Operation &op : block.without_terminator()) {
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      Value cond = map.lookupOrDefault(branch.getCondition());
      if (auto c = getConstantIntValue(cond)) {
        if (*c) {
          cloneAndFoldRegionBlock(*branch.thenBlock(), rw, map);
          for (auto [res, y] :
               llvm::zip(branch.getResults(), branch.thenYield().getOperands()))
            map.map(res, map.lookupOrDefault(y));
        } else if (!branch.getElseRegion().empty()) {
          cloneAndFoldRegionBlock(*branch.elseBlock(), rw, map);
          for (auto [res, y] :
               llvm::zip(branch.getResults(), branch.elseYield().getOperands()))
            map.map(res, map.lookupOrDefault(y));
        }
        continue;
      }
      auto pureFlat = [](Block &b) {
        return llvm::all_of(b.without_terminator(), [](Operation &nested) {
          return nested.getNumRegions() == 0 && isSpeculatable(&nested) &&
                 isMemoryEffectFree(&nested);
        });
      };
      if (!branch.getElseRegion().empty() && pureFlat(*branch.thenBlock()) &&
          pureFlat(*branch.elseBlock())) {
        IRMapping thenMap(map), elseMap(map);
        cloneAndFoldRegionBlock(*branch.thenBlock(), rw, thenMap);
        cloneAndFoldRegionBlock(*branch.elseBlock(), rw, elseMap);
        for (auto [res, ty, ey] :
             llvm::zip(branch.getResults(), branch.thenYield().getOperands(),
                       branch.elseYield().getOperands())) {
          Value tv = thenMap.lookupOrDefault(ty);
          Value fv = elseMap.lookupOrDefault(ey);
          map.map(res, tv == fv ? tv
                                : rw.create<arith::SelectOp>(branch.getLoc(),
                                                             cond, tv, fv)
                                      .getResult());
        }
        continue;
      }
    }
    Operation *cloned = rw.clone(op, map);
    if (cloned->getNumRegions() == 0 && isMemoryEffectFree(cloned)) {
      SmallVector<Value, 2> folded;
      if (succeeded(rw.tryFold(cloned, folded)) &&
          folded.size() == op.getNumResults()) {
        map.map(op.getResults(), folded);
        if (cloned->use_empty() && !llvm::is_contained(folded, cloned->getResult(0)))
          rw.eraseOp(cloned);
      }
    }
  }
}

Value reduceAnyLane(OpBuilder &b, Location loc, Value mask) {
  auto maskTy = cast<VectorType>(mask.getType());
  auto byteTy = VectorType::get(maskTy.getShape(), b.getI8Type());
  Value bytes = b.create<arith::ExtUIOp>(loc, byteTy, mask);
  Value maxByte =
      b.create<vector::ReductionOp>(loc, vector::CombiningKind::MAXUI, bytes);
  Value zero = b.create<arith::ConstantIntOp>(loc, 0, 8);
  return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, maxByte, zero);
}

struct UnrollIndexedCarries : OpRewritePattern<scf::ForOp> {
  UnrollIndexedCarries(MLIRContext *ctx, const RowMachine &machine)
      : OpRewritePattern(ctx, 3), machine(machine) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    auto count = getConstantIntValue(loop.getUpperBound());
    bool hasCarries = loop.getNumRegionIterArgs() != 0;
    if (!count || *count < 2 ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1 ||
        !loop.getInductionVar().getType().isIndex() ||
        !ownerTask(loop->getParentOfType<func::FuncOp>()) ||
        loop->hasAttr("cpu.panel_engine"))
      return failure();
    if (hasCarries) {
      if (loop.getNumRegionIterArgs() > machine.ownerRegisters ||
          !loop->getParentOfType<scf::ForOp>())
        return failure();
    } else {
      if (*count > 16 ||
          loop->getParentOp()->getName().getStringRef() != "cpu.owner_space" ||
          !loop.getBody()->getOps<scf::ForOp>().empty() ||
          !loop.getBody()->getOps<scf::WhileOp>().empty())
        return failure();
    }
    unsigned bits = 0;
    for (Type type : loop.getResultTypes()) {
      if (!type.isIntOrFloat())
        return failure();
      bits = std::max(bits, type.getIntOrFloatBitWidth());
    }

    // Registerized storage uses one select per possible slot. Exposing a
    // constant slot on each iteration lets canonicalization fold the dispatch.
    Value iv = loop.getInductionVar();
    DenseSet<int64_t> slots;
    for (auto cmp : loop.getBody()->getOps<arith::CmpIOp>()) {
      if (cmp.getPredicate() != arith::CmpIPredicate::eq)
        continue;
      Value index = cmp.getLhs(), slot = cmp.getRhs();
      if (getConstantIntValue(index))
        std::swap(index, slot);
      if (auto add = index.getDefiningOp<arith::AddIOp>();
          add && getConstantIntValue(add.getRhs()) == 0)
        index = add.getLhs();
      auto position = getConstantIntValue(slot);
      if (index != iv || !position || *position < 0 || *position >= *count)
        continue;
      if (llvm::any_of(cmp->getUsers(), [&](Operation *user) {
            auto select = dyn_cast<arith::SelectOp>(user);
            if (!select || select.getCondition() != cmp ||
                !select.getType().isIntOrFloat())
              return false;
            if (hasCarries)
              return llvm::is_contained(loop.getRegionIterArgs(),
                                        select.getTrueValue()) ||
                     llvm::is_contained(loop.getRegionIterArgs(),
                                        select.getFalseValue());
            if (loop.isDefinedOutsideOfLoop(select.getTrueValue()) ||
                loop.isDefinedOutsideOfLoop(select.getFalseValue())) {
              bits = std::max(bits, select.getType().getIntOrFloatBitWidth());
              return true;
            }
            return false;
          }))
        slots.insert(*position);
    }
    if (!bits || *count > machine.vectorBits / bits ||
        slots.size() < unsigned(*count - 1))
      return rw.notifyMatchFailure(
          loop, "loop has no induction-indexed register carry dispatch");

    SmallVector<Value> state(loop.getInitArgs());
    for (int64_t i = 0; i < *count; ++i) {
      IRMapping map;
      map.map(iv, rw.create<arith::ConstantIndexOp>(loop.getLoc(), i));
      if (hasCarries)
        map.map(loop.getRegionIterArgs(), state);
      cloneAndFoldRegionBlock(*loop.getBody(), rw, map);
      if (hasCarries) {
        state.clear();
        for (Value value : loop.getYieldedValues())
          state.push_back(map.lookupOrDefault(value));
      }
    }
    rw.replaceOp(loop, state);
    return success();
  }

  const RowMachine &machine;
};

bool supportsVectorScreenType(Type elem) {
  return elem.isF32() || elem.isF16() || elem.isBF16() ||
         elem.isSignlessInteger(32) || elem.isSignlessInteger(64);
}

std::optional<int64_t> contiguousRowExtent(memref::LoadOp ld, scf::ForOp loop,
                                           const CallFacts &facts) {
  auto arg = dyn_cast<BlockArgument>(ld.getMemRef());
  if (!arg || arg.getOwner() != &loop->getParentOfType<func::FuncOp>().front() ||
      !ld.getType().isIntOrFloat() || ld.getIndices().empty() ||
      ld.getIndices().back() != loop.getInductionVar() ||
      !llvm::all_of(ld.getIndices().drop_back(), [&](Value x) {
        return loop.isDefinedOutsideOfLoop(x);
      }))
    return {};
  if (arg.getArgNumber() >= facts.arguments.size())
    return {};
  auto *rec = facts.arguments[arg.getArgNumber()].getAsObject();
  auto strides = rec ? rec->getArray("strides") : nullptr;
  if (!strides || strides->empty() || strides->back().getAsInteger() != 1)
    return {};
  int64_t extent = 0;
  if (auto *shape = facts.shapeOf(arg); shape && !shape->empty())
    extent = shape->back().getAsInteger().value_or(0);
  return extent;
}

struct InsertionFold {
  memref::LoadOp input;
  int64_t inputExtent;
  Operation *comparison;
  Value compare(OpBuilder &b, Value lhs, Value rhs) const {
    IRMapping map;
    map.map(comparison->getOperand(0), lhs);
    map.map(comparison->getOperand(1), rhs);
    return b.clone(*comparison, map)->getResult(0);
  }
  Value compareVector(OpBuilder &b, Location loc, Value vec,
                      Value threshold) const {
    auto vecTy = cast<VectorType>(vec.getType());
    Value bound = b.create<vector::BroadcastOp>(loc, vecTy, threshold);
    if (auto fp = dyn_cast<arith::CmpFOp>(comparison))
      return b.create<arith::CmpFOp>(loc, fp.getPredicate(), vec, bound);
    auto ip = cast<arith::CmpIOp>(comparison);
    return b.create<arith::CmpIOp>(loc, ip.getPredicate(), vec, bound);
  }
  unsigned lastSlot;
};

// Each comparator retains the better key in its slot and passes the other
// key to the next comparator. For sorted initial keys, the last slot remains
// the weakest. Also prove that every other carry is unchanged on a miss.
std::optional<InsertionFold> insertionFold(scf::ForOp loop,
                                           const CallFacts &facts) {
  auto args = loop.getRegionIterArgs();
  if (args.empty() || !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()))
    return {};
  auto yielded = loop.getBody()->getTerminator()->getOperands();
  memref::LoadOp input;
  int64_t inputExtent = 0;
  Operation *prev = nullptr;
  llvm::DenseSet<Value> guards;
  Value prevInit;
  unsigned lastSlot = 0;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      auto extent = contiguousRowExtent(ld, loop, facts);
      if (input || !extent)
        return {};
      input = ld;
      inputExtent = *extent;
      continue;
    }
    if (auto s = dyn_cast<arith::SelectOp>(op)) {
      if (!guards.contains(s.getCondition()))
        return {};
      continue;
    }
    if (auto cast = dyn_cast<arith::IndexCastOp>(op)) {
      if (cast.getIn() != loop.getInductionVar())
        return {};
      continue;
    }
    auto fp = dyn_cast<arith::CmpFOp>(op);
    auto ip = dyn_cast<arith::CmpIOp>(op);
    if (!input || !(fp || ip))
      return {};
    if (fp && fp.getPredicate() != arith::CmpFPredicate::OGT &&
        fp.getPredicate() != arith::CmpFPredicate::OLT)
      return {};
    if (ip &&
        !llvm::is_contained(
            ArrayRef{arith::CmpIPredicate::slt, arith::CmpIPredicate::sgt,
                     arith::CmpIPredicate::ult, arith::CmpIPredicate::ugt},
            ip.getPredicate()))
      return {};
    auto slot = dyn_cast<BlockArgument>(op.getOperand(1));
    if (!slot || slot.getOwner() != loop.getBody() || slot.getArgNumber() == 0)
      return {};
    lastSlot = slot.getArgNumber() - 1;
    Value init = loop.getInitArgs()[lastSlot];
    if (!prev) {
      if (op.getOperand(0) != input.getResult())
        return {};
    } else {
      auto loser = op.getOperand(0).getDefiningOp<arith::SelectOp>();
      if (!loser || loser.getCondition() != prev->getResult(0) ||
          loser.getTrueValue() != prev->getOperand(1) ||
          loser.getFalseValue() != prev->getOperand(0) ||
          op.getName() != prev->getName() ||
          op.getAttr("predicate") != prev->getAttr("predicate"))
        return {};
      if (init != prevInit) {
        auto a = init.getDefiningOp<arith::ConstantOp>();
        auto b = prevInit.getDefiningOp<arith::ConstantOp>();
        if (!a || !b)
          return {};
        if (fp) {
          auto lhs = cast<FloatAttr>(a.getValue()).getValue();
          auto rhs = cast<FloatAttr>(b.getValue()).getValue();
          if (lhs.isNaN() || rhs.isNaN() ||
              arith::applyCmpPredicate(fp.getPredicate(), lhs, rhs))
            return {};
        } else if (arith::applyCmpPredicate(
                       ip.getPredicate(),
                       cast<IntegerAttr>(a.getValue()).getValue(),
                       cast<IntegerAttr>(b.getValue()).getValue())) {
          return {};
        }
      }
    }
    auto winner = yielded[lastSlot].getDefiningOp<arith::SelectOp>();
    if (!winner || winner.getCondition() != op.getResult(0) ||
        winner.getTrueValue() != op.getOperand(0) ||
        winner.getFalseValue() != slot)
      return {};
    guards.insert(op.getResult(0));
    prev = &op;
    prevInit = init;
  }
  if (!prev)
    return {};
  for (auto [next, old] : llvm::zip(yielded, args)) {
    Value v = next;
    while (auto s = v.getDefiningOp<arith::SelectOp>()) {
      if (!guards.contains(s.getCondition()))
        break;
      v = s.getFalseValue();
    }
    if (v != old)
      return {};
  }
  return InsertionFold{input, inputExtent, prev, lastSlot};
}

void screen(scf::ForOp loop, InsertionFold fold, int64_t count, int64_t width,
            RewriterBase &rw) {
  OpBuilder::InsertionGuard guard(rw);
  rw.setInsertionPoint(loop);
  Location loc = loop.getLoc();
  Value lo = loop.getLowerBound(), hi = loop.getUpperBound(),
        one = loop.getStep();
  int64_t stopIdx = count - count % width;
  Value widthVal = rw.create<arith::ConstantIndexOp>(loc, width);
  Value stop = rw.create<arith::ConstantIndexOp>(loc, stopIdx);
  SmallVector<Value> coords(fold.input.getIndices());
  auto keyAt = [&](OpBuilder &b, Value iv) -> Value {
    coords.back() = iv;
    return b.create<memref::LoadOp>(loc, fold.input.getMemRef(), coords);
  };
  auto replay = [&](OpBuilder &b, Value beg, Value end, ValueRange initial) {
    return b.create<scf::ForOp>(
        loc, beg, end, one, initial,
        [&](OpBuilder &ib, Location, Value iv, ValueRange state) {
          auto x = keyAt(ib, iv);
          auto update = [&](OpBuilder &tb, Location) {
            IRMapping map;
            map.map(loop.getInductionVar(), iv);
            map.map(loop.getRegionIterArgs(), state);
            map.map(fold.input.getResult(), x);
            for (Operation &op : *loop.getBody())
              if (&op != fold.input.getOperation())
                tb.clone(op, map);
          };

          Value hit = fold.compare(ib, x, state[fold.lastSlot]);
          auto step = ib.create<scf::IfOp>(
              loc, hit, update,
              [&](OpBuilder &eb, Location) { eb.create<scf::YieldOp>(loc, state); });
          ib.create<scf::YieldOp>(loc, step.getResults());
        });
  };
  // On monotonically improving input every key enters the chain. A probe
  // of one full vector selects the original recurrence for that row.
  Value dense, prev = keyAt(rw, lo);
  for (int64_t lane = 1; lane < width; ++lane) {
    Value x = keyAt(rw, rw.create<arith::ConstantIndexOp>(loc, lane));
    Value better = fold.compare(rw, x, prev);
    dense = dense ? rw.create<arith::AndIOp>(loc, dense, better).getResult()
                  : better;
    prev = x;
  }
  Type elem = fold.input.getType();
  bool vectorScreen =
      supportsVectorScreenType(elem) && fold.inputExtent >= stopIdx;
  auto row = rw.create<scf::IfOp>(loc, loop.getResultTypes(), dense, true);
  rw.setInsertionPointToStart(row.thenBlock());
  auto *ordered = rw.clone(*loop.getOperation());
  rw.create<scf::YieldOp>(loc, ordered->getResults());
  rw.setInsertionPointToStart(row.elseBlock());
  auto panels = rw.create<scf::ForOp>(
      loc, lo, stop, widthVal, loop.getInitArgs(),
      [&](OpBuilder &b, Location, Value start, ValueRange state) {
        Value hit;
        if (vectorScreen) {
          coords.back() = start;
          auto vecTy = VectorType::get({width}, elem);
          Value pad = b.create<arith::ConstantOp>(loc, b.getZeroAttr(elem));
          Value vec = b.create<vector::TransferReadOp>(
              loc, vecTy, fold.input.getMemRef(), coords, pad,
              ArrayRef<bool>{true});
          Value mask = fold.compareVector(b, loc, vec, state[fold.lastSlot]);
          hit = reduceAnyLane(b, loc, mask);
        } else {
          for (int64_t lane = 0; lane < width; ++lane) {
            Value iv = start;
            if (lane)
              iv = b.create<arith::AddIOp>(
                  loc, start, b.create<arith::ConstantIndexOp>(loc, lane));
            Value qualifies =
                fold.compare(b, keyAt(b, iv), state[fold.lastSlot]);
            hit = hit ? b.create<arith::OrIOp>(loc, hit, qualifies).getResult()
                      : qualifies;
          }
        }
        auto filtered = b.create<scf::IfOp>(
            loc, hit,
            [&](OpBuilder &tb, Location) {
              auto end = tb.create<arith::AddIOp>(loc, start, widthVal);
              auto inner = replay(tb, start, end, state);
              tb.create<scf::YieldOp>(loc, inner.getResults());
            },
            [&](OpBuilder &eb, Location) {
              eb.create<scf::YieldOp>(loc, state);
            });
        b.create<scf::YieldOp>(loc, filtered.getResults());
      });
  auto result =
      count % width ? replay(rw, stop, hi, panels.getResults()) : panels;
  rw.create<scf::YieldOp>(loc, result.getResults());
  rw.replaceOp(loop, row.getResults());
}

bool canProjectCandidateStrip(scf::ForOp loop,
                              const shared::SelectionOrder &order,
                              const CallFacts &facts, int64_t stopIdx) {
  bool varyingLoad = false;
  for (Operation *op : order.producers) {
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      if (llvm::all_of(ld.getIndices(), [&](Value idx) {
            return loop.isDefinedOutsideOfLoop(idx);
          }))
        continue;
      auto extent = contiguousRowExtent(ld, loop, facts);
      if (!extent || *extent < stopIdx ||
          !supportsVectorScreenType(ld.getType()))
        return false;
      varyingLoad = true;
      continue;
    }
    if (isa<arith::ConstantOp>(op))
      continue;
    if (!op->hasTrait<OpTrait::Vectorizable>() || !isSpeculatable(op) ||
        !supportsVectorScreenType(op->getResult(0).getType()) ||
        !llvm::all_of(op->getOperandTypes(), supportsVectorScreenType))
      return false;
  }
  return varyingLoad;
}

Value projectCandidateStrip(OpBuilder &b, Location loc, scf::ForOp loop,
                            const shared::SelectionOrder &order, Value start,
                            int64_t width) {
  DenseMap<Value, Value> vecMap;
  auto asVec = [&](Value v) -> Value {
    if (Value mapped = vecMap.lookup(v))
      return mapped;
    return vecMap[v] = b.create<vector::BroadcastOp>(
               loc, VectorType::get({width}, v.getType()), v);
  };
  for (Operation *op : order.producers) {
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      if (llvm::all_of(ld.getIndices(), [&](Value idx) {
            return loop.isDefinedOutsideOfLoop(idx);
          })) {
        Value s = b.clone(*op)->getResult(0);
        vecMap[ld.getResult()] = b.create<vector::BroadcastOp>(
            loc, VectorType::get({width}, ld.getType()), s);
      } else {
        SmallVector<Value> coords(ld.getIndices());
        coords.back() = start;
        auto vecTy = VectorType::get({width}, ld.getType());
        Value pad = b.create<arith::ConstantOp>(loc, b.getZeroAttr(ld.getType()));
        vecMap[ld.getResult()] = b.create<vector::TransferReadOp>(
            loc, vecTy, ld.getMemRef(), coords, pad, ArrayRef<bool>{true});
      }
      continue;
    }
    if (isa<arith::ConstantOp>(op)) {
      Value c = b.clone(*op)->getResult(0);
      vecMap[op->getResult(0)] = b.create<vector::BroadcastOp>(
          loc, VectorType::get({width}, c.getType()), c);
      continue;
    }
    SmallVector<Value> operands;
    for (Value operand : op->getOperands())
      operands.push_back(asVec(operand));
    Operation *cloned = b.clone(*op);
    cloned->setOperands(operands);
    cloned->getResult(0).setType(
        VectorType::get({width}, op->getResult(0).getType()));
    vecMap[op->getResult(0)] = cloned->getResult(0);
  }
  return asVec(order.candidate);
}

// Populate all k slots on an aligned prefix first. Once every slot holds a
// non-NaN key with oldIndex >= 0, strictly increasing indices cannot win ties
// or empty-slot checks, so only keys strictly beating slot k-1 can enter.
void screenSelection(scf::ForOp loop, const shared::SelectionOrder &order,
                     int64_t count, int64_t width, const CallFacts &facts,
                     RewriterBase &rw) {
  int64_t prefix =
      std::max<int64_t>(width, llvm::alignTo<int64_t>(order.k, width));
  int64_t stopIdx = prefix + ((count - prefix) / width) * width;
  bool vectorScreen = canProjectCandidateStrip(loop, order, facts, stopIdx);
  auto pred =
      order.descending ? arith::CmpFPredicate::OGT : arith::CmpFPredicate::OLT;

  OpBuilder::InsertionGuard guard(rw);
  rw.setInsertionPoint(loop);
  Location loc = loop.getLoc();
  Value lo = loop.getLowerBound(), hi = loop.getUpperBound(),
        one = loop.getStep();
  Value prefixVal = rw.create<arith::ConstantIndexOp>(loc, prefix);
  Value widthVal = rw.create<arith::ConstantIndexOp>(loc, width);
  Value stop = rw.create<arith::ConstantIndexOp>(loc, stopIdx);

  auto keyAt = [&](OpBuilder &b, Value iv) -> Value {
    IRMapping map;
    map.map(loop.getInductionVar(), iv);
    for (Operation *op : order.producers)
      b.clone(*op, map);
    return map.lookupOrDefault(order.candidate);
  };
  auto compare = [&](OpBuilder &b, Value lhs, Value rhs) -> Value {
    if (!lhs.getType().isF32()) {
      lhs = b.create<arith::ExtFOp>(loc, b.getF32Type(), lhs);
      rhs = b.create<arith::ExtFOp>(loc, b.getF32Type(), rhs);
    }
    return b.create<arith::CmpFOp>(loc, pred, lhs, rhs);
  };
  auto directLoad = order.candidate.getDefiningOp<memref::LoadOp>();
  auto replay = [&](OpBuilder &b, Value beg, Value end, ValueRange initial) {
    return b.create<scf::ForOp>(
        loc, beg, end, one, initial,
        [&](OpBuilder &ib, Location, Value iv, ValueRange state) {
          Value x = keyAt(ib, iv);
          auto update = [&](OpBuilder &tb, Location) {
            IRMapping map;
            map.map(loop.getInductionVar(), iv);
            map.map(loop.getRegionIterArgs(), state);
            if (directLoad)
              map.map(directLoad.getResult(), x);
            for (Operation &op : *loop.getBody())
              if (!directLoad || &op != directLoad.getOperation())
                tb.clone(op, map);
          };
          Value hit = compare(ib, x, state[order.k - 1]);
          auto step = ib.create<scf::IfOp>(
              loc, hit, update,
              [&](OpBuilder &eb, Location) { eb.create<scf::YieldOp>(loc, state); });
          ib.create<scf::YieldOp>(loc, step.getResults());
        });
  };

  auto warmup = cast<scf::ForOp>(rw.clone(*loop.getOperation()));
  warmup.setUpperBound(prefixVal);

  Value dense, prev = keyAt(rw, lo);
  for (int64_t lane = 1; lane < width; ++lane) {
    Value x = keyAt(rw, rw.create<arith::ConstantIndexOp>(loc, lane));
    Value better = compare(rw, x, prev);
    dense = dense ? rw.create<arith::AndIOp>(loc, dense, better).getResult()
                  : better;
    prev = x;
  }
  Value fallback = dense;
  if (order.replayUnordered) {
    Value oneBit = rw.create<arith::ConstantIntOp>(loc, 1, 1);
    for (unsigned s = 0; s < order.k; ++s) {
      Value v = warmup.getResult(s);
      if (!v.getType().isF32())
        v = rw.create<arith::ExtFOp>(loc, rw.getF32Type(), v);
      Value ordered =
          rw.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, v, v);
      Value nan = rw.create<arith::XOrIOp>(loc, ordered, oneBit);
      fallback = rw.create<arith::OrIOp>(loc, fallback, nan);
    }
  }

  auto row = rw.create<scf::IfOp>(loc, loop.getResultTypes(), fallback, true);
  rw.setInsertionPointToStart(row.thenBlock());
  auto rest = cast<scf::ForOp>(rw.clone(*loop.getOperation()));
  rest.setLowerBound(prefixVal);
  rest.getInitArgsMutable().assign(warmup.getResults());
  rw.create<scf::YieldOp>(loc, rest.getResults());

  rw.setInsertionPointToStart(row.elseBlock());
  auto panels = rw.create<scf::ForOp>(
      loc, prefixVal, stop, widthVal, warmup.getResults(),
      [&](OpBuilder &b, Location, Value start, ValueRange state) {
        Value hit;
        if (vectorScreen) {
          Value vec = projectCandidateStrip(b, loc, loop, order, start, width);
          Value threshold = state[order.k - 1];
          auto cmpVecTy = cast<VectorType>(vec.getType());
          if (!cmpVecTy.getElementType().isF32()) {
            cmpVecTy = VectorType::get({width}, b.getF32Type());
            vec = b.create<arith::ExtFOp>(loc, cmpVecTy, vec);
            threshold = b.create<arith::ExtFOp>(loc, b.getF32Type(), threshold);
          }
          Value bound = b.create<vector::BroadcastOp>(loc, cmpVecTy, threshold);
          Value mask = b.create<arith::CmpFOp>(loc, pred, vec, bound);
          hit = reduceAnyLane(b, loc, mask);
        } else {
          for (int64_t lane = 0; lane < width; ++lane) {
            Value iv = start;
            if (lane)
              iv = b.create<arith::AddIOp>(
                  loc, start, b.create<arith::ConstantIndexOp>(loc, lane));
            Value qualifies = compare(b, keyAt(b, iv), state[order.k - 1]);
            hit = hit ? b.create<arith::OrIOp>(loc, hit, qualifies).getResult()
                      : qualifies;
          }
        }
        auto filtered = b.create<scf::IfOp>(
            loc, hit,
            [&](OpBuilder &tb, Location) {
              auto end = tb.create<arith::AddIOp>(loc, start, widthVal);
              auto inner = replay(tb, start, end, state);
              tb.create<scf::YieldOp>(loc, inner.getResults());
            },
            [&](OpBuilder &eb, Location) {
              eb.create<scf::YieldOp>(loc, state);
            });
        b.create<scf::YieldOp>(loc, filtered.getResults());
      });
  auto result =
      stopIdx < count ? replay(rw, stop, hi, panels.getResults()) : panels;
  rw.create<scf::YieldOp>(loc, result.getResults());
  rw.replaceOp(loop, row.getResults());
}

struct ScreenRankedInsertion : OpRewritePattern<scf::ForOp> {
  ScreenRankedInsertion(MLIRContext *ctx, int64_t vectorBits,
                        const CallFacts &facts)
      : OpRewritePattern(ctx, 2), vectorBits(vectorBits), facts(facts) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    Operation *parent = loop->getParentOp();
    if (!parent || parent->getName().getStringRef() != "cpu.owner_space" ||
        parent->hasAttr("cpu.score_cache") ||
        parent->hasAttr("cpu.batch_score_window"))
      return failure();
    auto count = detail::staticIndexValue(loop.getUpperBound(), facts);
    if (!count)
      return failure();
    if (auto plan = insertionFold(loop, facts)) {
      int64_t bits = plan->input.getType().getIntOrFloatBitWidth();
      int64_t width = vectorBits / bits;
      if (width < 2 || *count < width)
        return failure();
      screen(loop, *plan, *count, width, rw);
      return success();
    }
    if (auto order = shared::analyzeSelectionOrder(loop);
        order && !order->producers.empty()) {
      int64_t bits = order->candidate.getType().getIntOrFloatBitWidth();
      int64_t width = vectorBits / bits;
      int64_t prefix =
          std::max<int64_t>(width, llvm::alignTo<int64_t>(order->k, width));
      if (width < 2 || *count < 2 * prefix ||
          (!canProjectCandidateStrip(loop, *order, facts,
                                     prefix + ((*count - prefix) / width) * width) &&
           !order->candidate.getDefiningOp<memref::LoadOp>()))
        return failure();
      screenSelection(loop, *order, *count, width, facts, rw);
      return success();
    }
    return failure();
  }

  int64_t vectorBits;
  CallFacts facts;
};
} // namespace

void addIndexedCarryUnroll(RewritePatternSet &patterns,
                           const compilerinfra::TargetProfile &p) {
  if (auto *machine = p.services.get<RowMachine>())
    patterns.add<UnrollIndexedCarries>(patterns.getContext(), *machine);
}

void addRankedInsertions(RewritePatternSet &patterns,
                         const compilerinfra::TargetProfile &p) {
  auto *machine = p.services.get<RowMachine>();
  auto *facts = p.services.get<CallFacts>();
  if (machine && facts)
    patterns.add<ScreenRankedInsertion>(patterns.getContext(),
                                        machine->vectorBits, *facts);
}
} // namespace intentdsl::cpu
