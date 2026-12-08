#pragma once
#include "mlir/Transforms/DialectConversion.h"

namespace intentdsl::block {
// Both GPU exits use the fragment ABI from MemberTileInstructions.td. Target
// implementation contracts are bound here, after the block operation exists.
template <class Source, class Target>
struct ConvertRegisterTile : mlir::OpConversionPattern<Source> {
  ConvertRegisterTile(mlir::TypeConverter &converter, mlir::MLIRContext *ctx,
                      llvm::StringRef implementation = {})
      : mlir::OpConversionPattern<Source>(converter, ctx),
        implementation(implementation) {
  }
  mlir::LogicalResult
  matchAndRewrite(Source op, typename Source::Adaptor args,
                  mlir::ConversionPatternRewriter &rw) const override {
    auto native = rw.template create<Target>(
        op.getLoc(), op->getResultTypes(), args.getOperands(), op->getAttrs());
    if (!implementation.empty())
      native->setAttr("ci.implementation", rw.getStringAttr(implementation));
    rw.replaceOp(op, native->getResults());
    return mlir::success();
  }
  llvm::StringRef implementation;
};
} // namespace intentdsl::block
