#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/OpImplementation.h"
#include "Enums.h.inc"
#include "Enums.cpp.inc"
#include "Dialect.h.inc"
#include "Dialect.cpp.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "Ops.cpp.inc"
void intentdsl::dsa::SupplyDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >();
}
mlir::Block &intentdsl::dsa::createKeyFilter(mlir::OpBuilder &b, mlir::Location loc) {
  b.getContext()->getOrLoadDialect<SupplyDialect>();
  return b.create<KeyFilter>(loc).getBody().emplaceBlock();
}
llvm::SmallVector<mlir::Operation *, 1> intentdsl::dsa::keyFilters(mlir::Block &block) {
  auto filters = block.getOps<KeyFilter>();
  return {filters.begin(), filters.end()};
}
namespace CI_UNIT_NAMESPACE {
void dialect(mlir::DialectRegistry &r) {
  r.insert<intentdsl::dsa::SupplyDialect>();
}
} // namespace CI_UNIT_NAMESPACE
