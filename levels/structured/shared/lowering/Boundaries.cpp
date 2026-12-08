#include "compilerinfra/Assembly.h"

namespace CI_UNIT_NAMESPACE {
void bind(compilerinfra::Unit &unit) {
  unit.boundaries.push_back(
      {{"ready", {}, [](mlir::ModuleOp, const compilerinfra::TargetProfile &) {
          return mlir::success();
        }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
