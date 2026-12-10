include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
def Kir_Dialect : Dialect {
  let name = "kir";
  let cppNamespace = "::intentdsl::kir";
  let useDefaultTypePrinterParser = 1;
}
class StorageFormat<string name, string spelling> : TypeDef<Kir_Dialect, name> {
  let mnemonic = spelling;
  let assemblyFormat = "";
}
def Q4K : StorageFormat<"Q4K", "q4_k"> {
  let extraClassDeclaration = [{ ::intentdsl::kir::Q4KRecord getLayout() const { return {}; } }];
}
def Q8K : StorageFormat<"Q8K", "q8_k"> {
  let extraClassDeclaration = [{ ::intentdsl::kir::Q8KRecord getLayout() const { return {}; } }];
}
def MX8 : StorageFormat<"MX8", "mx_e4m3_e8m0"> {
  let extraClassDeclaration = [{ ::intentdsl::kir::MX8Block getLayout() const { return {}; } }];
}
def MX8E5M2 : StorageFormat<"MX8E5M2", "mx_e5m2_e8m0">;
def QuantFormat : TypeDef<Kir_Dialect, "QuantFormat"> {
  let mnemonic = "quant";
  let parameters = (ins "::mlir::StringAttr":$format);
  let assemblyFormat = "`<` $format `>`";
  let extraClassDeclaration = [{
    const ::intentdsl::kir::QuantFormatSpec *getSpec() const {
      return ::intentdsl::kir::lookupQuantFormat(getFormat().getValue());
    }
  }];
}
class Inst<string mnemonic, list<Trait> traits = []>
    : Op<Kir_Dialect, mnemonic, traits>;
include "intentdsl/levels/algorithm/kir/ir/Canonical.td"
include "intentdsl/levels/algorithm/kir/ir/Ordered.td"
include "intentdsl/levels/algorithm/kir/ir/Matrix.td"

// Formed programs are internal to lowering. The author input verifier
// accepts only operations with IsCanonicalKIR.
def KIROwner : NativeOpTrait<"IsKIROwner">;
include "intentdsl/levels/algorithm/kir/ir/OwnerMembers.td"
defm Ordered : OrderedOwners<Kir_Dialect, [KIROwner]>;
defm Matrix : MatrixExpressions<Kir_Dialect, [KIROwner]>;
def PanelProgram : Inst<"panel_program", [KIROwner, SingleBlock, RecursiveMemoryEffects]> {
  let regions = (region AnyRegion:$body);
}
def OwnerEnd : Inst<"end", [KIROwner, Terminator]>;
def PrivateLoad : Inst<"private_load", [KIROwner]> {
  let arguments = (ins AnyMemRef:$buffer, Variadic<Index>:$indices);
  let results = (outs AnyType:$value);
}
def PrivateStore : Inst<"private_store", [KIROwner]> {
  let arguments = (ins AnyType:$value, AnyMemRef:$buffer, Variadic<Index>:$indices);
}
