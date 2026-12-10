include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// Each coordinate identifies an independent logical owner. Its body can keep
// SSA values across ordered scf.for iterations and read or write captured views.
multiclass OrderedOwners<Dialect d, list<Trait> traits = [],
                         bit privateStorage = 0> {
  def OwnerSpace : Op<d,"owner_space",!listconcat(traits, [OwnerRegion, RecursiveMemoryEffects, SingleBlock])> {
    let extraClassDeclaration = "bool supportsPrivateStorage() { return " #
                                !if(privateStorage, "true", "false") # "; }";
    let arguments=(ins Variadic<AnyMemRef>:$views,DenseI64ArrayAttr:$axes);
    let regions=(region AnyRegion:$body);
  }
  def OwnerAtomic : Op<d,"owner_atomic",!listconcat(traits, [OwnerAtomicAccess])> {
    let arguments=(ins Arg<AnyMemRef, "", [MemRead,MemWrite]>:$base, Variadic<AnyType>:$coordinatesAndData, StrAttr:$kind, StrAttr:$ordering);
    let results=(outs I32:$old);
  }
  def SliceRead : Op<d,"slice_read",!listconcat(traits, [OwnerSlice])> {
    let extraClassDeclaration = [{ ::mlir::Value getStoredMember() { return {}; } }];
    let arguments=(ins Arg<AnyMemRef, "", [MemRead]>:$view,Variadic<Index>:$indices,I64Attr:$axis);
    let results=(outs AnyRankedTensor:$values);
  }
  def SliceWrite : Op<d,"slice_write",!listconcat(traits, [OwnerSlice])> {
    let extraClassDeclaration = [{ ::mlir::Value getStoredMember() { return getValues(); } }];
    let arguments=(ins AnyRankedTensor:$values,Arg<AnyMemRef, "", [MemWrite]>:$view,Variadic<Index>:$indices,I64Attr:$axis);
  }
  def LaneSplat : Op<d,"lane_splat",!listconcat(traits, [Pure, OwnerLaneSplat])> {
    let arguments=(ins AnyType:$scalar,AnyMemRef:$shapeView,I64Attr:$axis);
    let results=(outs AnyRankedTensor:$values);
  }
  def LaneSum : Op<d,"lane_sum",!listconcat(traits, [Pure, OwnerLaneSum])> {
    let arguments=(ins AnyRankedTensor:$values);
    let results=(outs F32:$sum);
  }
}
