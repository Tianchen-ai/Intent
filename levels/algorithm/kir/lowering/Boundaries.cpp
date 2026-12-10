#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/algorithm/kir/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/algorithm/kir/ir/Matrix.h"
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

using namespace compilerinfra;
using namespace mlir;
namespace intentdsl {
void registerCollapseBatch(compilerinfra::Unit &);
void foldUnitOwners(func::FuncOp);
void addBatchBinding(OpPassManager &, const TargetProfile &, bool emptyPack);
LogicalResult verifyStructuredKernel(func::FuncOp);
} // namespace intentdsl
namespace {
struct Canonicalize : PassWrapper<Canonicalize, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Canonicalize)
  intentdsl::kir::FastMathPolicy policy;
  const TargetProfile *target;
  Canonicalize(intentdsl::kir::FastMathPolicy p, const TargetProfile &profile)
      : policy(std::move(p)), target(&profile) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect>();
  }

  void runOnOperation() final {
    auto *ctx = &getContext();
    for(auto fn:getOperation().getOps<func::FuncOp>()) {
      intentdsl::foldUnitOwners(fn);
      auto configured =
          policy.explicitFastMath || target->numerical.explicitFastMath;
      bool strict = fn->hasAttr("kir.strict_numerics") ||
                    (configured &&
                     policy.defaultFlags == arith::FastMathFlags::none);
      if (strict)
        fn->setAttr("kir.strict_numerics", UnitAttr::get(ctx));
      if (strict) {
        fn->setAttr("kir.fp_contract", StringAttr::get(ctx, "off"));
      } else if (!fn->hasAttr("kir.fp_contract")) {
        bool fuse =
            !configured || bitEnumContainsAll(policy.defaultFlags,
                                              arith::FastMathFlags::contract);
        fn->setAttr("kir.fp_contract",
                    StringAttr::get(ctx, fuse ? "on" : "off"));
      }
      if (!fn->hasAttr("denormal-fp-math") &&
          (policy.explicitDenormal || target->numerical.explicitDenormal))
        fn->setAttr("denormal-fp-math",
                    StringAttr::get(ctx, policy.denormalFpMath));
      if (strict) {
        fn->setAttr("kir.normalization", StringAttr::get(ctx, "source"));
      } else if (!fn->hasAttr("kir.normalization")) {
        fn->setAttr("kir.normalization",
                    StringAttr::get(ctx, "online-eligible"));
      }
      if (!fn->hasAttr("kir.matmul_precision"))
        fn->setAttr("kir.matmul_precision",
                    StringAttr::get(ctx, policy.matmulPrecision.empty() ? "highest" : policy.matmulPrecision));
      bool preserve =
          fn->hasAttr("denormal-fp-math") && !allowsSubnormalFlush(fn);
      for (StringRef attr : {"kir.f16_dot", "kir.bf16_dot", "kir.fp8_dot"})
        if (!fn->hasAttr(attr))
          fn->setAttr(attr, StringAttr::get(ctx, strict     ? "fp32-product"
                                                 : preserve ? "source"
                                                            : "native"));
      bool author = fn->hasAttr("kir.author_fastmath");
      if (configured || author) {
        auto flags =
            author ? (fn->getAttrOfType<StringAttr>("kir.fp_contract") == "on"
                          ? arith::FastMathFlags::fast
                          : arith::FastMathFlags::none)
                   : policy.defaultFlags;
        fn.walk([&](Operation *op) {
          auto code = op->getAttrOfType<StringAttr>("opcode");
          if (op->getName().getStringRef() == "kir.map" &&
              !op->hasAttr("fastmath") && code && code != "select" &&
              code != "mask" && code != "cast" && code != "bitcast" &&
              isa<FloatType>(
                  getElementTypeOrSelf(op->getOperand(0).getType())) &&
              isa<FloatType>(
                  getElementTypeOrSelf(op->getResult(0).getType())))
            op->setAttr("fastmath",
                        arith::FastMathFlagsAttr::get(ctx, flags));
        });
      }
    }
  }
};
} // namespace
namespace CI_UNIT_NAMESPACE {
void bind(Unit &unit) {
  intentdsl::registerCollapseBatch(unit);
  unit.dialects = [](DialectRegistry &r) {
    r.insert<intentdsl::kir::KirDialect, func::FuncDialect, arith::ArithDialect,
             scf::SCFDialect, memref::MemRefDialect, math::MathDialect>();
  };
  for (bool canonical : {false, true})
    unit.boundaries.push_back(
        {{canonical ? "canonical" : "imported",
          [canonical](OpPassManager &pm, const TargetProfile &profile) {
            if (canonical) {
              // A scalar row result still needs its single publication owner.
              intentdsl::addBatchBinding(pm, profile, /*emptyPack=*/true);
              intentdsl::kir::FastMathPolicy p;
              if (auto *svc =
                      profile.services.get<intentdsl::kir::FastMathPolicy>())
                p = *svc;
              if (!p.explicitFastMath && profile.numerical.defaultFastMath !=
                  arith::FastMathFlags::none)
                p.defaultFlags =
                    p.defaultFlags | profile.numerical.defaultFastMath;
              if (p.denormalFpMath == "ieee" &&
                  profile.numerical.defaultDenormal !=
                      llvm::DenormalMode::getIEEE())
                p.denormalFpMath = intentdsl::kir::canonicalDenormalName(
                    profile.numerical.defaultDenormal);
              pm.addPass(std::make_unique<Canonicalize>(std::move(p), profile));
            }
            return llvm::Error::success();
          },
          [](ModuleOp m, const TargetProfile &) -> LogicalResult {
            auto kernels = m.getOps<func::FuncOp>();
            if (!llvm::hasSingleElement(kernels))
              return m.emitError("expected one author kernel");
            auto fn = *kernels.begin();
            if (!fn->hasAttr("kir.structured"))
              return fn.emitError("expected canonical structured KIR");
            return intentdsl::verifyStructuredKernel(fn);
          }},
         COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
