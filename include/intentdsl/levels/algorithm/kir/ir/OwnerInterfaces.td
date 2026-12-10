#ifndef INTENTDSL_OWNER_INTERFACES
#define INTENTDSL_OWNER_INTERFACES
include "mlir/IR/OpBase.td"

def OwnerRegion : OpInterface<"OwnerRegion"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [
    InterfaceMethod<"Supports owner-private allocations", "bool",
                    "supportsPrivateStorage">
  ];
}

def OwnerSlice : OpInterface<"OwnerSlice"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [
    InterfaceMethod<"Backing view", "::mlir::Value", "getOwnerView", (ins),
                    [{}], [{ return $_op.getView(); }]>,
    InterfaceMethod<"Unprojected coordinates", "::mlir::ValueRange", "getOwnerIndices", (ins),
                    [{}], [{ return $_op.getIndices(); }]>,
    InterfaceMethod<"Member axis", "int64_t", "getMemberAxis", (ins),
                    [{}], [{ return $_op.getAxis(); }]>,
    InterfaceMethod<"Published value, empty for a read", "::mlir::Value", "getStoredMember">
  ];
}
def OwnerLaneSum : OpInterface<"OwnerLaneSum"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [InterfaceMethod<"Member values", "::mlir::Value", "getMembers", (ins),
                                  [{}], [{ return $_op.getValues(); }]>];
}
def OwnerLaneSplat : OpInterface<"OwnerLaneSplat"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [
    InterfaceMethod<"Splat source", "::mlir::Value", "getSplatValue", (ins),
                    [{}], [{ return $_op.getScalar(); }]>,
    InterfaceMethod<"Shape view", "::mlir::Value", "getSplatView", (ins),
                    [{}], [{ return $_op.getShapeView(); }]>,
    InterfaceMethod<"Member axis", "int64_t", "getSplatAxis", (ins),
                    [{}], [{ return $_op.getAxis(); }]>
  ];
}
def OwnerAtomicAccess : OpInterface<"OwnerAtomicAccess"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [InterfaceMethod<"Backing view", "::mlir::Value", "getAtomicView", (ins),
                                  [{}], [{ return $_op.getBase(); }]>];
}
def OwnerRowPublication : OpInterface<"OwnerRowPublication"> {
  let cppNamespace = "::intentdsl::kir";
  let methods = [
    InterfaceMethod<"Read-only source view", "::mlir::Value", "getReadView",
                    (ins), [{}], [{ return $_op.getSource(); }]>,
    InterfaceMethod<"Destination view", "::mlir::Value", "getWriteView",
                    (ins), [{}], [{ return $_op.getDestination(); }]>,
    InterfaceMethod<"Destination row coordinate", "::mlir::Value", "getRowIndex",
                    (ins), [{}], [{ return $_op.getRow(); }]>
  ];
}
#endif
