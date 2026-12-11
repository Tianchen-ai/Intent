#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "intentdsl/levels/execution/cpu/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "Dialect.h.inc"
using namespace mlir;
namespace CI_UNIT_NAMESPACE {
void dialect(DialectRegistry &r) {
  r.insert<intentdsl::rowmojo::RowMojoDialect, mlir::arith::ArithDialect,
           mlir::math::MathDialect, mlir::scf::SCFDialect>();
}
namespace {
struct Realize : PassWrapper<Realize, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Realize)
  explicit Realize(const intentdsl::cpu::MatrixMachine *machine) : machine(machine) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::rowmojo::RowMojoDialect, arith::ArithDialect,
                    intentdsl::cpu::CpuDialect, math::MathDialect, scf::SCFDialect,
                    vector::VectorDialect>();
  }

  void runOnOperation() final {
    auto fn = *getOperation().getOps<func::FuncOp>().begin();
    if (intentdsl::cpu::ownerTask(fn))
      return;
    if (failed(intentdsl::cpu::bindMatrixExecutable(fn, machine)))
      signalPassFailure();
  }
  const intentdsl::cpu::MatrixMachine *machine;
};
} // namespace
void realizeMatrix(OpPassManager &pm, const compilerinfra::TargetProfile &p) {
  auto *machine = p.services.get<intentdsl::cpu::MatrixMachine>();
  pm.addPass(std::make_unique<Realize>(machine));
}
} // namespace CI_UNIT_NAMESPACE
