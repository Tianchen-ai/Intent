#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "intentdsl/levels/algorithm/kir/ir/Dialect.h"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"
#include "Dialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "Storage.cpp.inc"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "Ops.cpp.inc"
namespace {
template <typename... Ops> constexpr bool allCanonical() {
  return (Ops::template hasTrait<mlir::OpTrait::IsCanonicalKIR>() && ...);
}
} // namespace

void intentdsl::kir::KirDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "Storage.cpp.inc"
      >();
  static_assert(allCanonical<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >(), "KirDialect accepts canonical author operations only");
  addOperations<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >();
}
