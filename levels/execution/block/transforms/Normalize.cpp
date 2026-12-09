#include "IndexedCarries.h"
#include "StripProjection.h"
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/PanelBounds.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/block/ir/Contraction.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"


namespace CI_UNIT_NAMESPACE {
using namespace mlir;
struct Normalize : PassWrapper<Normalize, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Normalize)
  void runOnOperation() final {
    getOperation().walk([](Operation *op) {
      if (op->getName().getDialectNamespace() != "block" ||
          op->getNumResults() != 1)
        return;
      auto result = dyn_cast<RankedTensorType>(op->getResult(0).getType());
      if (!result || result.getRank() != 2)
        return;
      auto name = op->getName().stripDialect();
      if (name != "add" && name != "sub" && name != "mul" && name != "div")
        return;
      OpBuilder b(op);
      for (auto &operand : op->getOpOperands()) {
        auto t = dyn_cast<RankedTensorType>(operand.get().getType());
        if (!t || t.getRank() != 1)
          continue;
        OperationState expand(op->getLoc(), "block.broadcast_rows");
        expand.addOperands(operand.get());
        expand.addTypes(RankedTensorType::get({ShapedType::kDynamic, 1},
                                              t.getElementType()));
        operand.set(b.create(expand)->getResult(0));
      }
    });
  }
};
void normalize(OpPassManager &pm) {
  pm.addPass(std::make_unique<Normalize>());
}

using FnTransform = LogicalResult (*)(func::FuncOp, const compilerinfra::TargetProfile &);

struct TransformFunction : PassWrapper<TransformFunction, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TransformFunction)
  FnTransform transform;
  compilerinfra::TargetProfile profile;
  TransformFunction(FnTransform transform, const compilerinfra::TargetProfile &profile)
      : transform(transform), profile(profile) {}
  void runOnOperation() final {
    if (failed(transform(getOperation(), profile))) signalPassFailure();
  }
};

void registerRowTransforms(compilerinfra::Unit &u) {
  intentdsl::block::registerIndexedCarries(u);
  auto add = [&](StringRef name, StringRef stage, FnTransform transform, std::vector<std::string> after) {
    u.contributions.push_back({{name.str(), stage.str(),
        [transform](OpPassManager &pm, const compilerinfra::TargetProfile &p) {
          pm.addNestedPass<func::FuncOp>(std::make_unique<TransformFunction>(transform, p));
          return llvm::Error::success();
        }, {}, std::move(after), true}, COMPILERINFRA_SOURCE});
  };
  add("expose-fold-arithmetic", "block@formed", [](func::FuncOp fn, const compilerinfra::TargetProfile &) {
    if (!intentdsl::kir::orderedOwners(fn)) return success();
    auto loops = fn.front().front().getRegion(0).front().getOps<scf::ForOp>();
    if (!llvm::any_of(loops, [](scf::ForOp l) { return l->hasAttr("kir.reassociate"); })) return success();
    fn.walk([](Operation *op) {
      if (op->getNumResults() != 1 || op->getNumOperands() == 0 ||
          op->getName().getDialectNamespace() != "arith" ||
          !op->getResult(0).getType().isIntOrIndexOrFloat()) return;
      OpBuilder b(op);
      if (auto cvt = dyn_cast<arith::UIToFPOp>(op); cvt && cvt.getIn().getType().isInteger(1)) {
        auto one = b.create<arith::ConstantOp>(op->getLoc(), b.getOneAttr(cvt.getType()));
        auto zero = b.create<arith::ConstantOp>(op->getLoc(), b.getZeroAttr(cvt.getType()));
        cvt.replaceAllUsesWith(b.create<arith::SelectOp>(op->getLoc(), cvt.getIn(), one, zero).getResult());
        cvt.erase();
      } else {
        SmallVector<Value> folded;
        if (succeeded(b.tryFold(op, folded)) && folded.size() == 1 && folded.front() != op->getResult(0)) {
          op->getResult(0).replaceAllUsesWith(folded.front());
          op->erase();
        }
      }
    });
    return success();
  }, {});
  add("form-atomic-folds", "block@formed", [](func::FuncOp fn, const compilerinfra::TargetProfile &p) {
    return intentdsl::block::formAtomicFolds(fn, p, true);
  }, {u.qualify("expose-fold-arithmetic")});
  add("plan-selection-strips", "block@formed",
      [](func::FuncOp fn, const compilerinfra::TargetProfile &p) {
        if (auto *machine = p.services.get<intentdsl::block::OwnerMachine>();
            machine && intentdsl::kir::orderedOwners(fn))
          intentdsl::block::planSelectionStrips(fn.front().front(), *machine);
        return success();
      }, {u.qualify("plan-indexed-carries")});
  add("plan-indexed-carries", "block@formed", [](func::FuncOp fn, const compilerinfra::TargetProfile &p) {
    intentdsl::block::planIndexedCarries(fn, p);
    return success();
  }, {u.qualify("expand-recurrence-carries")});
  add("expand-recurrence-carries", "block@formed", [](func::FuncOp fn, const compilerinfra::TargetProfile &p) {
    intentdsl::block::expandRecurrenceCarries(fn, p);
    return success();
  }, {u.qualify("form-atomic-folds")});
  add("form-memory-atomics", "block@normalized", [](func::FuncOp fn, const compilerinfra::TargetProfile &p) {
    return intentdsl::block::formAtomicFolds(fn, p, false);
  }, {u.qualify("promote-indexed-carries")});
  add("online-reduction", "block@normalized", [](func::FuncOp fn, const compilerinfra::TargetProfile &p) {
    if (intentdsl::kir::orderedOwners(fn)) {
      auto &space = fn.front().front();
      auto *facts = p.services.get<intentdsl::CallFacts>();
      if (facts && fn->getAttrOfType<StringAttr>("kir.normalization") == "online-eligible" &&
          !space.hasAttr("block.fold_split")) {
        for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>()) {
          auto span = loop->getAttrOfType<IntegerAttr>("block.contribution_width");
          if (!span || !loop->hasAttr("kir.reassociate")) continue;
          auto lo = intentdsl::block::panelRange(loop.getLowerBound(), space, *facts);
          auto hi = intentdsl::block::panelRange(loop.getUpperBound(), space, *facts);
          if (lo && hi && (__int128(hi->hi) - lo->lo) > span.getInt())
            loop->setAttr("block.online_normalization", UnitAttr::get(fn.getContext()));
        }
      }
    }
    return success();
  }, {});
}
} // namespace CI_UNIT_NAMESPACE
