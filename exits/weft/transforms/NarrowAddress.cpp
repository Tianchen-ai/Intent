#include "compilerinfra/Assembly.h"
#include "compilerinfra/Proofs.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include <memory>

namespace CI_UNIT_NAMESPACE {
using namespace mlir;

namespace {
Operation *findIsolatedScope(Operation *op) {
  Operation *cur = op;
  while (cur && cur->getParentOp() &&
         !cur->hasTrait<OpTrait::IsIsolatedFromAbove>())
    cur = cur->getParentOp();
  return cur;
}
} // namespace

bool canNarrowWeftAddress(Operation &op) {
  if (op.getName().getStringRef() != "weft_host.address")
    return false;
  compilerinfra::AddressProofOptions opts;
  opts.targetBitwidth = 32;
  opts.fallbackBitwidth = 64;
  opts.isSigned = true;
  return compilerinfra::proveNarrowAddress(&op, opts).proven;
}

namespace {
struct NarrowWeft : PassWrapper<NarrowWeft, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NarrowWeft)
  void runOnOperation() final {
    ModuleOp m = getOperation();
    llvm::DenseMap<Operation *,
                   std::unique_ptr<compilerinfra::IntegerRangeContext>>
        scopeRanges;
    compilerinfra::AddressProofOptions opts;
    opts.targetBitwidth = 32;
    opts.fallbackBitwidth = 64;
    opts.isSigned = true;
    Builder b(&getContext());
    m.walk([&](Operation *op) {
      if (op->getName().getStringRef() != "weft_host.address")
        return;
      Operation *scope = findIsolatedScope(op);
      if (!scope)
        return;
      auto &ctxPtr = scopeRanges[scope];
      if (!ctxPtr)
        ctxPtr = std::make_unique<compilerinfra::IntegerRangeContext>(scope);
      if (ctxPtr->valid() &&
          compilerinfra::proveNarrowAddress(op, opts, ctxPtr.get()).proven)
        op->setAttr("index_bits", b.getI32IntegerAttr(32));
    });
  }
};
} // namespace

void registerWeftAddressOptimization(compilerinfra::Unit &u) {
  u.contributions.push_back(
      {{"narrow-proven-addresses",
        "weft@realized",
        [](OpPassManager &pm, const compilerinfra::TargetProfile &) {
          pm.addPass(std::make_unique<NarrowWeft>());
          return llvm::Error::success();
        }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
