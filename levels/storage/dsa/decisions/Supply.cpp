#include "Plan.h"
#include "intentdsl/levels/algorithm/kir/ir/Matrix.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
using namespace compilerinfra;
void supply(Unit &u) {
  DecisionFamily family;
  family.name = "supply";
  family.applies = [](Operation *op) {
    return isa<func::FuncOp>(op) && op->hasAttr("block.configs") &&
           !op->hasAttr("dsa.layout") &&
           !intentdsl::kir::orderedOwners(cast<func::FuncOp>(op)) &&
           !intentdsl::dsa::hasOwnerSchedule(cast<func::FuncOp>(op)) &&
           !intentdsl::kir::matrixDomain(cast<func::FuncOp>(op));
  };
  family.read = [](Operation *op) { return op->getAttr("dsa.pending"); };
  family.write = [](Operation *op, Attribute a) {
    op->setAttr("dsa.pending", a);
    return llvm::Error::success();
  };
  family.verify = [](Operation *op, Attribute a,
                     const TargetProfile &p) -> llvm::Error {
    auto facts = p.services.get<intentdsl::dsa::LocalSupply>();
    auto d = dyn_cast<DictionaryAttr>(a);
    if (!d || !facts || !d.getAs<IntegerAttr>("depth") ||
        !d.getAs<IntegerAttr>("participants") ||
        !d.getAs<BoolAttr>("persistent") || !d.getAs<IntegerAttr>("batch"))
      return llvm::createStringError("missing private supply facts");
    auto lib = d.getAs<StringAttr>("library_impl");
    auto expected = intentdsl::dsa::planLibrary(cast<func::FuncOp>(op), p);
    if (!lib || !expected || *expected != d)
      return llvm::createStringError("library supply layout mismatch");
    return p.checkImplementationForOp(lib.getValue(), op);
  };
  family.verifyCandidate = [](Operation *, const StructuralCandidate &c,
                              const TargetProfile &) -> llvm::Error {
    auto d = cast<DictionaryAttr>(c.value);
    auto lib = d.getAs<StringAttr>("library_impl");
    if (!lib || c.id != "library-cnnl" || c.topology != "external-library" ||
        c.preconditions != std::vector<std::string>{"exact-library-abi"} ||
        c.implementations != std::vector<std::string>{lib.getValue().str()})
      return llvm::createStringError("library supply candidate mismatch");
    return llvm::Error::success();
  };
  u.families.push_back({{std::move(family), "dsa@formed", "dsa@supplied"},
                        COMPILERINFRA_SOURCE});
  Strategy libS;
  libS.name = "library";
  libS.family = u.qualify("supply");
  libS.enumerate = [](Operation *op, const TargetProfile &p, AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    std::vector<StructuralCandidate> cs;
    if (auto d = intentdsl::dsa::planLibrary(cast<func::FuncOp>(op), p)) {
      auto impl = d->getAs<StringAttr>("library_impl").getValue().str();
      cs.push_back({"library-cnnl",
                    "external-library",
                    *d,
                    {"exact-library-abi"},
                    {impl}});
    }
    return cs;
  };
  u.strategies.push_back({std::move(libS), COMPILERINFRA_SOURCE});
  Realizer r;
  r.name = "stage-transfers";
  r.family = u.qualify("supply");
  r.apply = intentdsl::dsa::stageTransfers;
  u.realizers.push_back({std::move(r), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
