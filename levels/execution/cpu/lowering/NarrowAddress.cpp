#include "intentdsl/levels/execution/cpu/ir/NarrowAddress.h"
#include "compilerinfra/Proofs.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include <memory>

namespace intentdsl::cpu {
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

bool canNarrowLinearAddress(Operation &op, const compilerinfra::IntegerRangeContext *ranges) {
  if (!isa<compilerinfra::AddressOpInterface>(&op) || !op.hasAttr("strides"))
    return false;
  compilerinfra::AddressProofOptions opts;
  opts.targetBitwidth = 32;
  opts.fallbackBitwidth = 64;
  opts.isSigned = true;
  return compilerinfra::proveNarrowAddress(&op, opts, ranges).proven;
}

void narrowMaterializedAddresses(ModuleOp module) {
  auto funcs = module.getOps<func::FuncOp>();
  if (!llvm::hasSingleElement(funcs))
    return;
  func::FuncOp fn = *funcs.begin();
  if (!fn->hasAttr("cpu.narrow_address"))
    return;
  fn->removeAttr("cpu.narrow_address");

  llvm::DenseMap<Operation *, std::unique_ptr<compilerinfra::IntegerRangeContext>>
      scopeRanges;
  compilerinfra::AddressProofOptions opts;
  opts.targetBitwidth = 32;
  opts.fallbackBitwidth = 64;
  opts.isSigned = true;
  Builder b(module.getContext());
  module.walk([&](Operation *op) {
    if (!isa<compilerinfra::AddressOpInterface>(op) || !op->hasAttr("strides"))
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

namespace {
struct NarrowCpuAddressPass
    : PassWrapper<NarrowCpuAddressPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NarrowCpuAddressPass)
  void runOnOperation() final {
    Builder b(&getContext());
    // Concrete address ops acquire their strides and bounds during exit lowering.
    for (auto fn : getOperation().getOps<func::FuncOp>())
      fn->setAttr("cpu.narrow_address", b.getUnitAttr());
  }
};
} // namespace

void addNarrowAddressPass(OpPassManager &pm) {
  pm.addPass(std::make_unique<NarrowCpuAddressPass>());
}

} // namespace intentdsl::cpu
