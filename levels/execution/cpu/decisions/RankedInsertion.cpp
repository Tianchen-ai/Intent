#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "intentdsl/levels/execution/cpu/ir/ScoreCache.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::cpu {
using namespace mlir;
namespace {
struct UnrollIndexedCarries : OpRewritePattern<scf::ForOp> {
  UnrollIndexedCarries(MLIRContext *ctx, const RowMachine &machine)
      : OpRewritePattern(ctx, 3), machine(machine) {}

  LogicalResult matchAndRewrite(scf::ForOp loop, PatternRewriter &rw) const override {
    auto count = getConstantIntValue(loop.getUpperBound());
    if (!count || *count < 2 || getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1 || !loop.getInductionVar().getType().isIndex() ||
        !loop.getNumRegionIterArgs() ||
        loop.getNumRegionIterArgs() > machine.ownerRegisters ||
        !loop->getParentOfType<scf::ForOp>() ||
        !ownerTask(loop->getParentOfType<func::FuncOp>()) ||
        loop->hasAttr("cpu.panel_engine"))
      return failure();
    unsigned bits = 0;
    for (Type type : loop.getResultTypes()) {
      if (!type.isIntOrFloat())
        return failure();
      bits = std::max(bits, type.getIntOrFloatBitWidth());
    }
    if (*count > machine.vectorBits / bits)
      return failure();

    // Registerized storage uses one select per possible slot. Exposing a
    // constant slot on each iteration folds this dispatch to direct SSA uses.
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
            return select && select.getCondition() == cmp &&
                   (llvm::is_contained(loop.getRegionIterArgs(), select.getTrueValue()) ||
                    llvm::is_contained(loop.getRegionIterArgs(), select.getFalseValue()));
          }))
        slots.insert(*position);
    }
    if (slots.size() < unsigned(*count - 1))
      return rw.notifyMatchFailure(loop, "loop has no induction-indexed register carry dispatch");

    SmallVector<Value> state(loop.getInitArgs());
    for (int64_t i = 0; i < *count; ++i) {
      IRMapping map;
      map.map(iv, rw.create<arith::ConstantIndexOp>(loop.getLoc(), i));
      map.map(loop.getRegionIterArgs(), state);
      for (Operation &op : loop.getBody()->without_terminator())
        rw.clone(op, map);
      state.clear();
      for (Value value : loop.getYieldedValues())
        state.push_back(map.lookupOrDefault(value));
    }
    rw.replaceOp(loop, state);
    return success();
  }

  const RowMachine &machine;
};

struct InsertionFold {
  memref::LoadOp input;
  Operation *comparison;
  Value compare(OpBuilder &b, Value lhs, Value rhs) const {
    IRMapping map;
    map.map(comparison->getOperand(0), lhs);
    map.map(comparison->getOperand(1), rhs);
    return b.clone(*comparison, map)->getResult(0);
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
  Operation *prev = nullptr;
  llvm::DenseSet<Value> guards;
  Value prevInit;
  unsigned lastSlot = 0;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      auto arg = dyn_cast<BlockArgument>(ld.getMemRef());
      if (input || !arg ||
          arg.getOwner() != &loop->getParentOfType<func::FuncOp>().front() ||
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
      input = ld;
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
  return InsertionFold{input, prev, lastSlot};
}

void screen(scf::ForOp loop, InsertionFold fold, int64_t count, int64_t width,
            RewriterBase &rw) {
  OpBuilder::InsertionGuard guard(rw);
  rw.setInsertionPoint(loop);
  Location loc = loop.getLoc();
  Value lo = loop.getLowerBound(), hi = loop.getUpperBound(),
        one = loop.getStep();
  Value widthVal = rw.create<arith::ConstantIndexOp>(loc, width);
  Value stop = rw.create<arith::ConstantIndexOp>(loc, count - count % width);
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
              loc, hit, update, [&](OpBuilder &eb, Location) {
                eb.create<scf::YieldOp>(loc, state);
              });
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
  auto row = rw.create<scf::IfOp>(loc, loop.getResultTypes(), dense, true);
  rw.setInsertionPointToStart(row.thenBlock());
  auto *ordered = rw.clone(*loop.getOperation());
  rw.create<scf::YieldOp>(loc, ordered->getResults());
  rw.setInsertionPointToStart(row.elseBlock());
  auto panels = rw.create<scf::ForOp>(
      loc, lo, stop, widthVal, loop.getInitArgs(),
      [&](OpBuilder &b, Location, Value start, ValueRange state) {
        Value hit;
        for (int64_t lane = 0; lane < width; ++lane) {
          Value iv = start;
          if (lane)
            iv = b.create<arith::AddIOp>(
                loc, start, b.create<arith::ConstantIndexOp>(loc, lane));
          Value qualifies = fold.compare(b, keyAt(b, iv), state[fold.lastSlot]);
          hit = hit ? b.create<arith::OrIOp>(loc, hit, qualifies).getResult()
                    : qualifies;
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
void screenRankedInsertions(Block &body, RewriterBase &rw,
                            const CallFacts &facts, int64_t vectorBits) {
  for (auto loop : llvm::to_vector(body.getOps<scf::ForOp>())) {
    auto count = detail::staticIndexValue(loop.getUpperBound(), facts);
    if (!count)
      continue;
    auto plan = insertionFold(loop, facts);
    if (!plan)
      continue;
    int64_t bits = plan->input.getType().getIntOrFloatBitWidth();
    int64_t width = vectorBits / bits;
    if (width >= 2 && *count >= width)
      screen(loop, *plan, *count, width, rw);
  }
}
struct RankedInsertions
    : PassWrapper<RankedInsertions, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RankedInsertions)
  int64_t vectorBits;
  CallFacts facts;
  RankedInsertions(int64_t bits, const CallFacts &facts)
      : vectorBits(bits), facts(facts) {}
  void runOnOperation() final {
    IRRewriter rw(&getContext());
    getOperation().walk([&](Operation *op) {
      if (op->getName().getStringRef() == "cpu.owner_space" &&
          !op->hasAttr("cpu.score_cache") &&
          !op->hasAttr("cpu.batch_score_window"))
        screenRankedInsertions(op->getRegion(0).front(), rw, facts, vectorBits);
    });
  }
};
} // namespace

void addIndexedCarryUnroll(RewritePatternSet &patterns, const compilerinfra::TargetProfile &p) {
  if (auto *machine = p.services.get<RowMachine>())
    patterns.add<UnrollIndexedCarries>(patterns.getContext(), *machine);
}

void addRankedInsertions(OpPassManager &pm,
                         const compilerinfra::TargetProfile &p) {
  auto *machine = p.services.get<RowMachine>();
  auto *facts = p.services.get<CallFacts>();
  if (machine && facts)
    pm.addPass(std::make_unique<RankedInsertions>(machine->vectorBits, *facts));
}
} // namespace intentdsl::cpu
