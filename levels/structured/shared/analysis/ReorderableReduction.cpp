#include "intentdsl/levels/structured/shared/analysis/ReorderableReduction.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

namespace intentdsl::shared {
using namespace mlir;

bool isReorderableSum(Operation *combiner, scf::ForOp loop) {
  if (auto sum = dyn_cast_or_null<arith::AddIOp>(combiner))
    return sum.getOverflowFlags() == arith::IntegerOverflowFlags::none;
  return isa_and_nonnull<arith::AddFOp>(combiner) &&
         (loop->hasAttr("kir.reassociate") ||
          kir::hasFastMath(combiner, arith::FastMathFlags::reassoc));
}

std::optional<vector::CombiningKind> reorderableReduction(
    Operation *combiner, scf::ForOp loop) {
  using Kind = vector::CombiningKind;
  // Arith's integer arithmetic is modulo 2^N. When forming the new
  // combination, do not copy nsw/nuw: a different tree may overflow.
  if (isa<arith::AddIOp>(combiner))
    return Kind::ADD;
  if (isa<arith::MulIOp>(combiner))
    return Kind::MUL;
  if (isa<arith::AndIOp>(combiner))
    return Kind::AND;
  if (isa<arith::OrIOp>(combiner))
    return Kind::OR;
  if (isa<arith::XOrIOp>(combiner))
    return Kind::XOR;
  if (isa<arith::MinSIOp>(combiner))
    return Kind::MINSI;
  if (isa<arith::MaxSIOp>(combiner))
    return Kind::MAXSI;
  if (isa<arith::MinUIOp>(combiner))
    return Kind::MINUI;
  if (isa<arith::MaxUIOp>(combiner))
    return Kind::MAXUI;

  auto fastMath = dyn_cast<arith::ArithFastMathInterface>(combiner);
  if (!(loop->hasAttr("kir.reassociate") ||
        (fastMath && bitEnumContainsAll(fastMath.getFastMathFlagsAttr().getValue(),
                                        arith::FastMathFlags::reassoc))))
    return std::nullopt;
  if (isa<arith::AddFOp>(combiner))
    return Kind::ADD;
  if (isa<arith::MulFOp>(combiner))
    return Kind::MUL;
  if (isa<arith::MinNumFOp>(combiner))
    return Kind::MINNUMF;
  if (isa<arith::MaxNumFOp>(combiner))
    return Kind::MAXNUMF;
  if (isa<arith::MinimumFOp>(combiner))
    return Kind::MINIMUMF;
  if (isa<arith::MaximumFOp>(combiner))
    return Kind::MAXIMUMF;
  return std::nullopt;
}

} // namespace intentdsl::shared
