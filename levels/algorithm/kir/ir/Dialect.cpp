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
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "Ops.cpp.inc"
namespace {
template <typename... Ops> constexpr bool allKIROps() {
  return ((Ops::template hasTrait<mlir::OpTrait::IsCanonicalKIR>() ||
           Ops::template hasTrait<mlir::OpTrait::IsKIROwner>()) && ...);
}
} // namespace

void intentdsl::kir::KirDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "Storage.cpp.inc"
      >();
  static_assert(allKIROps<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >(), "each KIR op belongs to the author or owner representation");
  addOperations<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >();
}
