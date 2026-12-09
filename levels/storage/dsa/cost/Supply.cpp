#include "intentdsl/levels/storage/dsa/ir/Supply.h"
namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
void supplyCost(Unit &u) {
  u.costModels.push_back(
      {{"pipeline-time", u.qualify("supply"), "3",
        [](Operation *, const StructuralCandidate &c,
           CostContext &ctx) -> llvm::Expected<CostEstimate> {
          auto d = cast<DictionaryAttr>(c.value);
          auto *caps = ctx.target.services.get<intentdsl::dsa::LocalSupply>();
          if (!d.contains("library_impl") || !caps ||
              caps->libraryEstimator.empty())
            return llvm::createStringError("missing target library supply estimator");
          return ctx.local(caps->libraryEstimator);
        }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
