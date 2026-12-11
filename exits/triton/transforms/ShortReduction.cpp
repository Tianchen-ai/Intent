#include "compilerinfra/Assembly.h"
#include "../capabilities/Target.h"
#include "intentdsl/exits/triton/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using intentdsl::itsrc::TileRead;
using intentdsl::itsrc::TileReduce;

std::optional<int64_t> shortIntegerReductionTrips(scf::ForOp loop) {
  if ((!loop->hasAttr("triton_src.runtime_range") &&
       !loop->hasAttr("block.runtime_range")) ||
      loop->hasAttr("triton_src.pipeline_stages") ||
      loop->hasAttr("block.pipeline_stages") || loop.getNumResults() != 1)
    return std::nullopt;
  auto lower = getConstantIntValue(loop.getLowerBound());
  auto upper = getConstantIntValue(loop.getUpperBound());
  auto step = getConstantIntValue(loop.getStep());
  if (!lower || !upper || !step || *lower < 0 || *upper <= *lower ||
      *step <= 0 || (*upper - *lower) % *step)
    return std::nullopt;
  auto tripCount = (*upper - *lower) / *step;
  if (tripCount <= 1)
    return std::nullopt;

  auto carry = loop.getRegionIterArgs().front();
  auto type = dyn_cast<RankedTensorType>(carry.getType());
  if (!type || type.getRank() != 1 || !type.getElementType().isInteger(32))
    return std::nullopt;
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  auto add = yield.getOperand(0).getDefiningOp<arith::AddIOp>();
  if (!add)
    return std::nullopt;
  auto terms = add.getLhs() == carry ? add.getRhs()
               : add.getRhs() == carry ? add.getLhs()
                                        : Value();
  auto sum = terms ? terms.getDefiningOp<TileReduce>() : TileReduce();
  if (!sum || sum->getBlock() != loop.getBody() || sum.getAlgebra() != "sum")
    return std::nullopt;
  auto fragment = dyn_cast<RankedTensorType>(sum.getFragment().getType());
  if (!fragment || fragment.getRank() != 2 || sum.getAxis() != 1 ||
      fragment.getDimSize(1) != *step)
    return std::nullopt;
  return tripCount;
}

namespace {
struct UnrollShortIntegerReduction : OpRewritePattern<scf::ForOp> {
  UnrollShortIntegerReduction(MLIRContext *ctx, unsigned expandedOps)
      : OpRewritePattern(ctx), expandedOps(expandedOps) {}

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    auto tripCount = shortIntegerReductionTrips(loop);
    if (!tripCount)
      return failure();

    // Each iteration reduces one regular strip. Unrolling lets Triton
    // specialize its packed address arithmetic for the strip ordinal.
    // Keep the amount of replicated IR bounded and leave pipelined loops alone.
    DenseSet<Value> varies{loop.getInductionVar()};
    bool specializesRead = false;
    unsigned bodyOps = 0;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (++bodyOps > expandedOps / uint64_t(*tripCount))
        return rw.notifyMatchFailure(loop, "expanded reduction exceeds the Triton frontend budget");
      if (op.getNumRegions() ||
          (!isa<TileRead>(op) && !isMemoryEffectFree(&op)))
        return failure();
      if (llvm::any_of(op.getOperands(), [&](Value v) { return varies.contains(v); })) {
        if (isa<TileRead>(op))
          specializesRead = true;
        else
          varies.insert(op.result_begin(), op.result_end());
      }
    }
    if (!specializesRead)
      return rw.notifyMatchFailure(loop, "unrolling would not specialize strip reads");

    rw.modifyOpInPlace(loop, [&] {
      loop->removeAttr("block.runtime_range");
      loop->removeAttr("triton_src.runtime_range");
    });
    return success();
  }
  unsigned expandedOps;
};
} // namespace

void registerShortReduction(compilerinfra::Unit &unit) {
  using namespace compilerinfra;
  compilerinfra::PatternContribution unrollShortIntegerReductionPattern;
  unrollShortIntegerReductionPattern.name = "unroll-short-integer-reduction";
  unrollShortIntegerReductionPattern.at = "triton@callable";
  unrollShortIntegerReductionPattern.kind = PatternKind::Rewrite;
  unrollShortIntegerReductionPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &profile) {
        if (auto *target = profile.services.get<intentdsl::itsrc::TritonTarget>())
          patterns.add<UnrollShortIntegerReduction>(
              patterns.getContext(), target->expandedReductionOps);
      };
  unit.patterns.push_back(
      {std::move(unrollShortIntegerReductionPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
