#pragma once

#include "compilerinfra/Assembly.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

namespace intentdsl::dsa {
inline bool isDirectOwnerSupply(mlir::Operation *owner) {
  auto choice = owner->getAttrOfType<mlir::DictionaryAttr>("dsa.owner_choice");
  // The library alternative carries its implementation and ABI instead of a mode.
  auto mode = choice ? choice.getAs<mlir::StringAttr>("mode") : mlir::StringAttr{};
  return mode && mode.getValue() == "direct";
}

template <typename Pattern>
struct RewriteOwners
    : mlir::PassWrapper<RewriteOwners<Pattern>, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RewriteOwners<Pattern>)

  explicit RewriteOwners(const compilerinfra::TargetProfile &profile)
      : profile(profile) {}

  void runOnOperation() override {
    mlir::RewritePatternSet patterns(&this->getContext());
    patterns.add<Pattern>(patterns.getContext(), profile);
    // An unmatched owner must reach the existing supply realizer verbatim.
    // The walk driver only edits operations that the pattern rewrites.
    mlir::walkAndApplyPatterns(
        this->getOperation(), mlir::FrozenRewritePatternSet(std::move(patterns)));
  }

  compilerinfra::TargetProfile profile;
};

template <typename Pattern>
compilerinfra::Contribution ownerRewrite(llvm::StringRef name) {
  return {name.str(), "dsa@supplied",
          [](mlir::OpPassManager &pm, const compilerinfra::TargetProfile &profile) {
            pm.addPass(std::make_unique<RewriteOwners<Pattern>>(profile));
            return llvm::Error::success();
          }, {}, {}, true};
}
} // namespace intentdsl::dsa
