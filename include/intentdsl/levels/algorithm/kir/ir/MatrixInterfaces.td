include "mlir/IR/OpBase.td"

def MatrixSegments : OpInterface<"MatrixSegments"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [
    InterfaceMethod<"Optional group boundaries", "::mlir::Value", "getOffsets">,
    InterfaceMethod<"Optional routed token indices", "::mlir::Value", "getRoutes">
  ];
}
