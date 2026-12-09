#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "Dialect.h.inc"
using namespace mlir;
#include "NaturalExp.h"
namespace CI_UNIT_NAMESPACE {
LogicalResult lowerMojoMatrix(func::FuncOp);
void dialect(DialectRegistry &r) {
  r.insert<intentdsl::rowmojo::RowMojoDialect, mlir::arith::ArithDialect,
           mlir::math::MathDialect, mlir::scf::SCFDialect>();
}
namespace {
struct Realize : PassWrapper<Realize, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Realize)
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::rowmojo::RowMojoDialect, arith::ArithDialect,
                    math::MathDialect, scf::SCFDialect>();
  }

  void runOnOperation() final {
    auto &first =
        (*getOperation().getOps<func::FuncOp>().begin()).front().front();
    if (first.getName().getStringRef() == "cpu.owner_task")
      return;
    if (intentdsl::cpu::findMatrixTask(first.getParentOfType<func::FuncOp>())) {
      auto fn = first.getParentOfType<func::FuncOp>();
      if (failed(lowerMojoMatrix(fn))) {
        signalPassFailure();
      } else {
        IRRewriter rewriter(&getContext());
        bindNaturalExp(fn.front().front(), rewriter);
        intentdsl::cpu::narrowMaterializedAddresses(getOperation());
      }
      return;
    }
    first.emitError("expected an owner or matrix task for Mojo");
    signalPassFailure();
  }
};
} // namespace
void realizeMatrix(OpPassManager &pm) {
  pm.addPass(std::make_unique<Realize>());
}
} // namespace CI_UNIT_NAMESPACE
