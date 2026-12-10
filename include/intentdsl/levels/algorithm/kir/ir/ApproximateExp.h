#pragma once

#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/PatternMatch.h"

namespace intentdsl::kir {
struct ApproximateExp : mlir::OpRewritePattern<mlir::math::ExpOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::math::ExpOp op,
                                      mlir::PatternRewriter &rw) const override {
    using namespace mlir;
    auto flags = op.getFastmath();
    if (!bitEnumContainsAll(flags, arith::FastMathFlags::afn))
      return failure();
    Type type = op.getType();
    auto factor = rw.getFloatAttr(getElementTypeOrSelf(type),
                                  1.44269504088896340736);
    TypedAttr constant = factor;
    if (auto shape = dyn_cast<ShapedType>(type))
      constant = DenseElementsAttr::get(shape, factor);
    auto log2e = rw.create<arith::ConstantOp>(op.getLoc(), constant);
    auto scaled = rw.create<arith::MulFOp>(op.getLoc(), op.getOperand(),
                                           log2e, flags);
    auto baseTwo = rw.create<math::Exp2Op>(op.getLoc(), scaled, flags);
    for (NamedAttribute attr : op->getDiscardableAttrs())
      baseTwo->setAttr(attr.getName(), attr.getValue());
    rw.replaceOp(op, baseTwo.getResult());
    return success();
  }
};

inline void registerApproximateExp(compilerinfra::Unit &unit, const char *at) {
  compilerinfra::PatternContribution approximateExpPattern;
  approximateExpPattern.name = "approximate-exp";
  approximateExpPattern.at = at;
  approximateExpPattern.kind = compilerinfra::PatternKind::Rewrite;
  approximateExpPattern.populate =
      [](mlir::RewritePatternSet &patterns, mlir::TypeConverter *,
         const compilerinfra::TargetProfile &) {
        patterns.add<ApproximateExp>(patterns.getContext());
      };
  approximateExpPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<mlir::arith::ArithDialect, mlir::math::MathDialect>();
      };
  unit.patterns.push_back({std::move(approximateExpPattern), COMPILERINFRA_SOURCE});
}
} // namespace intentdsl::kir
