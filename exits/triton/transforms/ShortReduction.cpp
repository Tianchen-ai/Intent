#include "compilerinfra/Assembly.h"
#include "intentdsl/exits/triton/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using intentdsl::itsrc::TileRead;
using intentdsl::itsrc::TileReduce;

namespace {
struct UnrollShortIntegerReduction : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    if ((!loop->hasAttr("triton_src.runtime_range") &&
         !loop->hasAttr("block.runtime_range")) ||
        loop->hasAttr("triton_src.pipeline_stages") ||
        loop->hasAttr("block.pipeline_stages") || loop.getNumResults() != 1)
      return failure();
    auto lower = getConstantIntValue(loop.getLowerBound());
    auto upper = getConstantIntValue(loop.getUpperBound());
    auto step = getConstantIntValue(loop.getStep());
    if (!lower || !upper || !step || *lower < 0 || *upper <= *lower ||
        *step <= 0 || (*upper - *lower) % *step)
      return failure();
    auto tripCount = (*upper - *lower) / *step;
    if (tripCount < 2 || tripCount > 4)
      return failure();

    auto carry = loop.getRegionIterArgs().front();
    auto type = dyn_cast<RankedTensorType>(carry.getType());
    if (!type || type.getRank() != 1 || !type.getElementType().isInteger(32))
      return failure();
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    auto add = yield.getOperand(0).getDefiningOp<arith::AddIOp>();
    if (!add)
      return failure();
    auto terms = add.getLhs() == carry ? add.getRhs()
                 : add.getRhs() == carry ? add.getLhs()
                                          : Value();
    auto sum = terms ? terms.getDefiningOp<TileReduce>() : TileReduce();
    if (!sum || sum->getBlock() != loop.getBody() || sum.getAlgebra() != "sum")
      return failure();
    auto fragment = dyn_cast<RankedTensorType>(sum.getFragment().getType());
    if (!fragment || fragment.getRank() != 2 || sum.getAxis() != 1 ||
        fragment.getDimSize(1) != *step)
      return failure();

    // Each iteration reduces one regular strip. Unrolling lets Triton
    // specialize its packed address arithmetic for the strip ordinal.
    // Keep the amount of replicated IR bounded and leave pipelined loops alone.
    unsigned count = 0;
    for (Operation &op : loop.getBody()->without_terminator())
      if (++count * tripCount > 512 || op.getNumRegions() ||
          (!isa<TileRead>(op) && !isMemoryEffectFree(&op)))
        return failure();

    rw.modifyOpInPlace(loop, [&] {
      loop->removeAttr("block.runtime_range");
      loop->removeAttr("triton_src.runtime_range");
    });
    return success();
  }
};
} // namespace

void registerShortReduction(compilerinfra::Unit &unit) {
  using namespace compilerinfra;
  unit.patterns.push_back(
      {{"unroll-short-integer-reduction", "triton@callable", PatternKind::Rewrite,
        {scf::ForOp::getOperationName().str()},
        [](RewritePatternSet &patterns, TypeConverter *, const TargetProfile &) {
          patterns.add<UnrollShortIntegerReduction>(patterns.getContext());
        }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
