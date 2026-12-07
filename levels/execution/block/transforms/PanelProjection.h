#pragma once
#include "mlir/IR/PatternMatch.h"

namespace intentdsl::block {
// Use the generated operation/interface as the pattern root, including when
// the destination dialect implements the same source interface as block.
template <typename Op, template <typename> class Root = mlir::OpRewritePattern>
struct PanelProjection : Root<Op> {
  using Rewrite =
      llvm::function_ref<mlir::LogicalResult(Op, mlir::PatternRewriter &)>;
  PanelProjection(mlir::MLIRContext *ctx, unsigned benefit, Rewrite rewrite)
      : Root<Op>(ctx, benefit), rewrite(rewrite) {}
  mlir::LogicalResult
  matchAndRewrite(Op op, mlir::PatternRewriter &rw) const override {
    return rewrite(op, rw);
  }
  Rewrite rewrite;
};
struct PanelElementwise : mlir::RewritePattern {
  using Rewrite = llvm::function_ref<mlir::LogicalResult(
      mlir::Operation *, mlir::PatternRewriter &)>;
  PanelElementwise(mlir::MLIRContext *ctx, Rewrite rewrite)
      : RewritePattern(MatchTraitOpTypeTag(),
                       mlir::TypeID::get<mlir::OpTrait::Elementwise>(), 1, ctx),
        rewrite(rewrite) {}
  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rw) const override {
    return rewrite(op, rw);
  }
  Rewrite rewrite;
};
} // namespace intentdsl::block
