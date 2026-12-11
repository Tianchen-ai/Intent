#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/OpImplementation.h"
#include "Enums.cpp.inc"
#include "llvm/ADT/TypeSwitch.h"
#include "Dialect.h.inc"
#define GET_ATTRDEF_CLASSES
#include "Attrs.cpp.inc"
#include "Dialect.cpp.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "Ops.cpp.inc"
void intentdsl::dsa::SupplyDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "Attrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >();
}
mlir::Block &intentdsl::dsa::createKeyFilter(mlir::OpBuilder &b, mlir::Location loc) {
  return b.create<KeyFilter>(loc).getBody().emplaceBlock();
}
llvm::SmallVector<mlir::Operation *, 1> intentdsl::dsa::keyFilters(mlir::Block &block) {
  auto filters = block.getOps<KeyFilter>();
  return {filters.begin(), filters.end()};
}
namespace CI_UNIT_NAMESPACE {
void dialect(mlir::DialectRegistry &r) {
  r.insert<intentdsl::dsa::SupplyDialect>();
  mlir::arith::registerValueBoundsOpInterfaceExternalModels(r);
  mlir::memref::registerValueBoundsOpInterfaceExternalModels(r);
}
} // namespace CI_UNIT_NAMESPACE

mlir::LogicalResult intentdsl::dsa::OwnerChoiceAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
    OwnerSupplyMode mode, mlir::IntegerAttr bytes, mlir::IntegerAttr batch,
    mlir::IntegerAttr depth, mlir::BoolAttr shared,
    mlir::DictionaryAttr libraryLayout) {
  if (!symbolizeOwnerSupplyMode(static_cast<uint32_t>(mode)))
    return emitError() << "invalid DSA owner mode";
  bool library = mode == OwnerSupplyMode::Library;
  bool batched = mode == OwnerSupplyMode::Batch;
  if (bool(bytes) == library || bool(libraryLayout) != library ||
      bool(batch) != batched || bool(depth) != batched || bool(shared) != batched)
    return emitError() << "owner choice fields do not match its mode";
  for (auto field : {bytes, batch, depth})
    if (field && !field.getType().isSignlessInteger(64))
      return emitError() << "owner choice sizes must be i64";
  if (library &&
      (!libraryLayout.getAs<mlir::StringAttr>("library_impl") ||
       !libraryLayout.getAs<mlir::StringAttr>("library_kind") ||
       !libraryLayout.getAs<mlir::DenseI64ArrayAttr>("library_slots")))
    return emitError() << "missing library implementation, kind, or ABI slots";
  return mlir::success();
}
