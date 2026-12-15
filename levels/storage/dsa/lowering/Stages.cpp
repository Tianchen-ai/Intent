#include "intentdsl/levels/storage/dsa/ir/LocalMemory.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/block/ir/Access.h"
#include "../decisions/Plan.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
using namespace mlir;
namespace intentdsl::dsa {
namespace {
Operation *inst(OpBuilder &b, Location l, StringRef name, ValueRange args = {},
                TypeRange types = {}, ArrayRef<NamedAttribute> attrs = {}) {
  OperationState s(l, name);
  s.addOperands(args);
  s.addTypes(types);
  s.addAttributes(attrs);
  return b.create(s);
}
} // namespace
llvm::Error stageTransfers(Operation *op, Attribute a,
                           const compilerinfra::TargetProfile &profile,
                           RewriterBase &b) {
  auto fn = cast<func::FuncOp>(op);
  auto decision = cast<DictionaryAttr>(a);
  // Load the registered dialect also when resuming from a Block checkpoint.
  if (auto lib = decision.getAs<StringAttr>("library_impl")) {
    auto kind = decision.getAs<StringAttr>("library_kind");
    if (!kind)
      return llvm::createStringError("missing library_kind in supply decision");
    SmallVector<Operation *> mathOps;
    fn.walk([&](Operation *inner) {
      auto code = inner->getName().stripDialect();
      if (llvm::is_contained(
              ArrayRef<StringRef>{"add", "sub", "mul", "div", "exp", "rsqrt",
                                  "sqrt", "reduce", "combine", "summary_reduce",
                                  "summary_merge"},
              code))
        mathOps.push_back(inner);
    });
    SmallVector<Operation *> oldOps;
    for (auto &item : fn.front())
      if (item.getName().getStringRef() != "func.return")
        oldOps.push_back(&item);
    b.setInsertionPointToStart(&fn.front());
    SmallVector<Value> args;
    for (int64_t slot : decision.getAs<DenseI64ArrayAttr>("library_slots").asArrayRef())
      args.push_back(fn.getArgument(slot));
    auto *call = inst(b, fn.getLoc(), "dsa.library_call", args, {},
                      {b.getNamedAttr("kind", kind),
                       b.getNamedAttr("implementation", lib)});
    auto effDefault = profile.numerical.defaultFastMath;
    if (auto *fmp = profile.services.get<intentdsl::kir::FastMathPolicy>())
      effDefault = effDefault | fmp->defaultFlags;
    if (!mathOps.empty())
      compilerinfra::propagateNumericalFlags(mathOps, call, effDefault);
    else if (effDefault != mlir::arith::FastMathFlags::none)
      compilerinfra::setFastMath(call, effDefault);
    for (auto *oldOp : llvm::reverse(oldOps))
      b.eraseOp(oldOp);
    fn->setAttr("dsa.layout", decision);
    fn->removeAttr("dsa.pending");
    if (failed(bindLocalMemory(fn, profile, true)))
      return llvm::createStringError("invalid library storage");
    return llvm::Error::success();
  }
  return llvm::createStringError("expected an external library supply decision");
}
} // namespace intentdsl::dsa
namespace intentdsl::dsa {
void reuseFragments(mlir::OpPassManager &, const compilerinfra::TargetProfile &);
}
namespace intentdsl::dsa {
void singleReductionPanel(compilerinfra::Unit &);
}

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
void dialect(DialectRegistry &);
void supply(Unit &);
void supplyCost(Unit &);
void matrixSupply(Unit &);
void matrixSupplyCost(Unit &);
void ownerSupply(Unit &);
void ownerSupplyCost(Unit &);
void residentStrips(Unit &);
void haloStrips(Unit &);
void pairedStrips(Unit &);
void indexedUpdates(Unit &);
void orderedSelection(Unit &);
void segmentedProducts(Unit &);
void bind(Unit &u) {
  supplyCost(u);
  matrixSupply(u);
  matrixSupplyCost(u);
  ownerSupply(u);
  ownerSupplyCost(u);
  residentStrips(u);
  indexedUpdates(u);
  orderedSelection(u);
  segmentedProducts(u);
  haloStrips(u);
  pairedStrips(u);
  intentdsl::dsa::singleReductionPanel(u);
  for (auto [name, cat, summary] :
       {std::tuple{"double-buffered-dma", "memory",
                   "Double-buffered asynchronous NRAM/GDRAM DMA staging and writeback overlap"},
        {"wram-filter-staging", "contraction",
         "Explicit WRAM 64-channel filter bank staging and layout transposition"},
        {"certified-ieee-math", "numerics",
         "Unconditional endpoint-certified 0-ULP IEEE-754 div/sqrt and validated exp/exp2"},
        {"hardware-vector-gather-dma", "memory",
         "Hardware 64-bit indirect index vector gather DMA"}}) {
    u.capabilities.push_back(
        {CapabilityDeclaration{name, cat, summary}, COMPILERINFRA_SOURCE});
  }
  u.dialects = dialect;
  supply(u);
  u.contributions.push_back({{"reuse-fragments", "dsa@formed",
      [](OpPassManager &pm, const TargetProfile &p) {
        intentdsl::dsa::reuseFragments(pm, p);
        return llvm::Error::success();
      }, {}, {}, true}, COMPILERINFRA_SOURCE});
  for (bool ready : {false, true})
    u.boundaries.push_back({{ready ? "supplied" : "formed",
                             [](OpPassManager &, const TargetProfile &) {
                               return llvm::Error::success();
                             },
                             [ready](ModuleOp m, const TargetProfile &p) {
                               return intentdsl::dsa::verifyProgram(m, p,
                                                                    ready);
                             }, {},
                             [](DialectRegistry &registry) {
                               dialect(registry);
                               registry.insert<arith::ArithDialect>();
                             }},
                            COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
