#include "../capabilities/Target.h"
#include "intentdsl/levels/execution/block/ir/Access.h"
#include "intentdsl/levels/execution/block/ir/MatrixAccess.h"
#include "intentdsl/levels/execution/block/ir/ScaleDispatch.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/exits/triton/ir/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Pass/Pass.h"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
bool tritonPanelPermitsTma(Operation *, func::FuncOp, bool);
bool tritonPagePermitsTma(Operation *, func::FuncOp, bool);

LogicalResult verifyMatrixExit(func::FuncOp fn,const compilerinfra::TargetProfile &profile){
  auto cap = profile.services.get<intentdsl::itsrc::TritonTarget>();
  if (!cap || fn->hasAttr("triton_src.tma") != cap->permitTma)
    return fn.emitError("invalid Triton transfer capability");
  return intentdsl::block::verifyScaleDispatch(fn, profile, "triton_src");
}
struct Legalize : PassWrapper<Legalize, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Legalize)
  bool tma = false;
  Legalize() = default;
  explicit Legalize(bool tma) : tma(tma) {}
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<intentdsl::itsrc::ItsrcDialect, arith::ArithDialect>();
  }

  void runOnOperation() final {
    auto entryFn = *getOperation().getOps<func::FuncOp>().begin();
    if (tma)
      entryFn->setAttr("triton_src.tma", UnitAttr::get(&getContext()));
    getOperation().walk<WalkOrder::PostOrder>([&](Operation *op) {
      if (op->getName().getDialectNamespace() != "block" ||
          op->getName().getStringRef() == "block.philox_uniform")
        return;
      OpBuilder b(op);
      OperationState state(
          op->getLoc(), ("triton_src." + op->getName().stripDialect()).str());
      state.addOperands(op->getOperands());
      state.addTypes(op->getResultTypes());
      state.addAttributes(op->getAttrs());
      auto fn = op->getParentOfType<func::FuncOp>();
      if (tritonPagePermitsTma(op, fn, tma))
        state.addAttribute("triton_src.page_tma", b.getUnitAttr());
      if (tritonPanelPermitsTma(op, fn, tma))
        state.addAttribute("triton_src.panel_tma", b.getUnitAttr());
      for (auto &region : op->getRegions())
        state.addRegion()->takeBody(region);
      auto *newOp = b.create(state);
      op->replaceAllUsesWith(newOp);
      op->erase();
    });
  }
};
void legalize(OpPassManager &pm, const compilerinfra::TargetProfile &profile) {
  auto cap = profile.services.get<intentdsl::itsrc::TritonTarget>();
  pm.addPass(std::make_unique<Legalize>(cap && cap->permitTma));
}
} // namespace CI_UNIT_NAMESPACE
