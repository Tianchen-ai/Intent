#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/FoldAnalysis.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "GroupReads.h"
#include "ValueBounds.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"

namespace intentdsl::block {
using namespace mlir;
namespace {
Value guardedTerm(Value term, Operation *combine, scf::ForOp loop) {
  if (combine->hasAttr("block.masked_dot_update") &&
      !combine->hasAttr("block.literal_product"))
    if (auto dot = tileAccumulate(term, loop))
      return unwrapMaskedWeight(dot->weights, loop);
  return term;
}

bool onlineLoop(scf::ForOp loop) {
  return loop->hasAttr("block.online_normalization");
}

// Evaluate the guard's independent slice cooperatively, then retain the
// original loop region for the ordered updates between the two endpoints.
struct ClampDataGuard : OpRewritePattern<scf::ForOp> {
  ClampDataGuard(MLIRContext *ctx, int64_t width)
      : OpRewritePattern(ctx), width(width) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    auto extent = getConstantIntValue(loop.getUpperBound());
    if (!extent || *extent < width || *extent > INT64_MAX - width ||
        !loop.getInductionVar().getType().isIndex() ||
        getConstantIntValue(loop.getLowerBound()) != 0 ||
        getConstantIntValue(loop.getStep()) != 1 ||
        memberStrip(loop) ||
        loop->hasAttr("block.contribution_width"))
      return failure();
    auto guards = shared::iterationGuards(loop, guardedTerm);
    if (guards.empty() ||
        !llvm::all_of(guards, [&](Value v) { return v == guards.front(); }))
      return failure();
    Value condition = guards.front();
    llvm::SetVector<Operation *> slice;
    bool data = false;
    auto inspect = [&](auto &self, Value v) -> bool {
      if (loop.isDefinedOutsideOfLoop(v) || v == loop.getInductionVar())
        return true;
      Operation *op = v.getDefiningOp();
      if (!op || op->getBlock() != loop.getBody() || op->getNumRegions() ||
          op->getNumResults() != 1)
        return false;
      if (slice.contains(op))
        return true;
      if (auto load = dyn_cast<memref::LoadOp>(op)) {
        // Speculate only direct in-bounds reads of stable data.
        auto fn = loop->getParentOfType<func::FuncOp>();
        if (load.getIndices() != ValueRange{loop.getInductionVar()} ||
            orderedArgDim(fn, nullptr, load.getMemRef(), 0).value_or(0) < *extent ||
            !readOnlyInLoop(load.getMemRef(), loop))
          return false;
        data = true;
      } else if (!isPure(op) ||
                 !llvm::all_of(op->getOperands(),
                               [&](Value x) { return self(self, x); })) {
        return false;
      }
      slice.insert(op);
      return true;
    };
    if (!inspect(inspect, condition) || !data)
      return failure();

    auto [panels, points] = stripMineOwner(rw, loop, width);
    Value base = panels.getInductionVar(), end = points.getUpperBound();
    // Both bounds are nonnegative and every panel starts below the limit.
    // The remaining distance fits a signed index at this exit.
    auto increment = end.getDefiningOp<arith::AddIOp>().getRhs()
                         .getDefiningOp<arith::MinUIOp>();
    rw.setInsertionPoint(increment);
    rw.replaceOpWithNewOp<arith::MinSIOp>(
        increment, increment.getLhs(), increment.getRhs());
    auto loc = points.getLoc();
    rw.setInsertionPoint(points);
    auto index = [&](int64_t value) {
      return rw.create<arith::ConstantIndexOp>(loc, value).getResult();
    };
    Value zero = index(0), one = index(1), span = index(width);
    auto offset = [&](int32_t value) {
      return rw.create<arith::ConstantIntOp>(loc, value, 32).getResult();
    };
    // No match leaves [width, 0) after converting the end back to exclusive.
    Value noFirst = offset(width), noLast = offset(-1);
    auto scan = rw.create<scf::ForOp>(
        loc, zero, span, one, ValueRange{noFirst, noLast},
        [&](OpBuilder &b, Location loc, Value lane, ValueRange carry) {
          Value candidate = b.create<arith::AddIOp>(loc, base, lane);
          Value live = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                               candidate, end);
          Value clamped = b.create<arith::MinSIOp>(
              loc, candidate, b.create<arith::SubIOp>(loc, end, one));
          IRMapping mapping;
          mapping.map(points.getInductionVar(), clamped);
          for (Operation *op : slice)
            b.clone(*op, mapping);
          Value hit = b.create<arith::AndIOp>(
              loc, live, mapping.lookupOrDefault(condition));
          Value pos = b.create<arith::IndexCastOp>(loc, b.getI32Type(), lane);
          Value first = b.create<arith::MinSIOp>(
              loc, carry[0], b.create<arith::SelectOp>(loc, hit, pos, noFirst));
          Value last = b.create<arith::MaxSIOp>(
              loc, carry[1], b.create<arith::SelectOp>(loc, hit, pos, noLast));
          b.create<scf::YieldOp>(loc, ValueRange{first, last});
        });
    setMemberStrip(scan, width);
    auto bound = [&](Value pos) {
      return rw.create<arith::AddIOp>(
          loc, base, rw.create<arith::IndexCastOp>(loc, rw.getIndexType(), pos));
    };
    points.setLowerBound(bound(scan.getResult(0)));
    points.setUpperBound(rw.create<arith::AddIOp>(loc, bound(scan.getResult(1)), one));
    return success();
  }
  int64_t width;
};
} // namespace

OwnerGuardRange guardedOwnerRange(scf::ForOp loop) {
  return shared::guardedOwnerRange(loop, guardedTerm, onlineLoop);
}

void clampGuardedOwnerRanges(Operation &scope) {
  shared::clampGuardedOwnerRanges(scope, guardedTerm, onlineLoop,
                                 [](scf::ForOp loop) {
                                   return loop->hasAttr("block.contribution_width");
                                 });
}

void clampDataGuardedOwnerRanges(Operation &scope, int64_t width) {
  if (width <= 1 || width > INT32_MAX || !llvm::isPowerOf2_64(width))
    return;
  // The rewrite transfers the region to a new loop. Visit original points
  // once, from the inside out.
  ClampDataGuard clamp(scope.getContext(), width);
  PatternRewriter rw(scope.getContext());
  scope.walk([&](scf::ForOp loop) {
    rw.setInsertionPoint(loop);
    (void)clamp.matchAndRewrite(loop, rw);
  });
}
} // namespace intentdsl::block
