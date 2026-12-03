def Domain : StorageFormat<"Domain", "domain">;
def Record : TypeDef<Kir_Dialect, "Record"> {
  let mnemonic = "record";
  let parameters = (ins "::mlir::DictionaryAttr":$fields);
  let assemblyFormat = "`<` $fields `>`";
  let genVerifyDecl = 1;
}
def E2M1 : StorageFormat<"E2M1", "e2m1">;
def E4M3 : StorageFormat<"E4M3", "e4m3">;
def E5M2 : StorageFormat<"E5M2", "e5m2">;
def E8M0 : StorageFormat<"E8M0", "e8m0">;
def TwoOfFour : StorageFormat<"TwoOfFour", "sparse_2_4">;

class CanonicalOp<string mnemonic, list<Trait> traits = []>
    : Inst<mnemonic, !listconcat([NativeOpTrait<"IsCanonicalKIR">], traits)>;
def Constant : CanonicalOp<"constant", [Pure]> {
  let arguments = (ins AnyAttr:$value);
  let results = (outs AnyType:$result);
}
def Map : CanonicalOp<"map", [Pure]> {
  let arguments = (ins Variadic<AnyType>:$inputs, StrAttr:$opcode);
  let results = (outs AnyType:$value);
  let hasVerifier = 1;
}
def Range : CanonicalOp<"domain", [Pure]> {
  let arguments = (ins Index:$lo, Index:$hi, Index:$step);
  let results = (outs Domain:$domain);
}
def Subregion : CanonicalOp<"subregion", [Pure]> {
  let arguments = (ins Domain:$parent, Index:$lo, Index:$hi, Index:$step);
  let results = (outs Domain:$domain);
}
def SliceDomain : CanonicalOp<"slice_domain", [Pure]> {
  let arguments = (ins Index:$extent, Variadic<Index>:$limits, StrAttr:$bounds);
  let results = (outs Domain:$domain);
  let hasVerifier = 1;
}
def AxisIndices : CanonicalOp<"axis_indices", [Pure]> {
  let arguments = (ins AnyRankedTensor:$tensor, I64Attr:$axis);
  let results = (outs RankedTensorOf<[Index]>:$indices);
  let hasVerifier = 1;
}
def Indices : CanonicalOp<"indices", [Pure]> {
  let arguments = (ins Domain:$domain);
  let results = (outs 1DTensorOf<[Index]>:$coordinates);
}
def DomainSize : CanonicalOp<"domain_size", [Pure]> {
  let arguments = (ins Domain:$domain);
  let results = (outs Index:$size);
}
def Coordinate : CanonicalOp<"coordinate", [Pure]> {
  let arguments = (ins Domain:$domain, Index:$ordinal);
  let results = (outs Index:$coordinate);
}
def Extent : CanonicalOp<"dim", [Pure]> {
  let arguments = (ins AnyShaped:$input, I64Attr:$axis);
  let results = (outs Index:$size);
  let hasVerifier = 1;
}
def Pack : CanonicalOp<"pack", [Pure]> {
  let arguments = (ins Variadic<AnyType>:$fields, OptionalAttr<StrArrayAttr>:$names);
  let results = (outs AnyType:$aggregate);
  let hasVerifier = 1;
}
def Project : CanonicalOp<"project", [Pure]> {
  let arguments = (ins AnyType:$aggregate, AnyAttr:$key);
  let results = (outs AnyType:$field);
  let hasVerifier = 1;
}
def Yield : CanonicalOp<"yield", [Pure, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values);
}
def Forall : CanonicalOp<"forall", [SingleBlock, RecursiveMemoryEffects]> {
  let arguments = (ins Domain:$domain);
  let regions = (region SizedRegion<1>:$body);
  let hasVerifier = 1;
}
foreach name = ["view_load", "buffer_load", "slice"] in {
  def Load_#name : CanonicalOp<name, !if(!eq(name,"slice"), [Pure], [MemoryEffects<[MemRead]>])> {
    let arguments = (ins AnyShaped:$base, Variadic<AnyType>:$coordinates, StrAttr:$layout);
    let results = (outs AnyType:$value);
    let hasVerifier = 1;
  }
}
foreach name = ["view_store", "buffer_store"] in {
  def Store_#name : CanonicalOp<name, [MemoryEffects<[MemWrite]>]> {
    let arguments = (ins AnyShaped:$base, AnyType:$value, Variadic<AnyType>:$coordinates, StrAttr:$layout);
    let hasVerifier = 1;
  }
}
def Buffer : CanonicalOp<"buffer", [MemoryEffects<[MemAlloc]>]> {
  let arguments = (ins Variadic<Index>:$extents);
  let results = (outs AnyMemRef:$buffer);
  let hasVerifier = 1;
}
def Tensor_tensor_contract : CanonicalOp<"tensor_contract", [Pure]> {
  let arguments = (ins AnyRankedTensor:$lhs, AnyRankedTensor:$rhs, Optional<AnyType>:$init);
  let results = (outs AnyType:$value);
  let hasVerifier = 1;
}
foreach name = ["reshape", "broadcast", "full", "transpose", "join",
                "tensor_scaled_contract", "sparse_contract",
                "random_bits", "philox_uniform"] in {
  def Tensor_#name : CanonicalOp<name, [Pure]> {
    let arguments = (ins Variadic<AnyType>:$inputs);
    let results = (outs AnyType:$value);
    let hasVerifier = 1;
  }
}
foreach name = ["reduce", "scan", "reduce_by_key", "scatter_reduce"] in {
  def Combine_#name : CanonicalOp<name, !if(!eq(name, "scatter_reduce"), [IsolatedFromAbove, MemoryEffects<[MemRead, MemWrite]>], [IsolatedFromAbove, Pure])> {
    let arguments = (ins Variadic<AnyType>:$inputs, I64Attr:$axis);
    let results = (outs Variadic<AnyType>:$values);
    let regions = (region SizedRegion<1>:$combine);
    let hasVerifier = 1;
  }
}
class Segmented<string name> : CanonicalOp<name, [IsolatedFromAbove, Pure]> {
  let arguments = (ins Variadic<AnyType>:$inputs, I64Attr:$axis, I64Attr:$sources);
  let results = (outs AnyType:$value);
  let hasVerifier = 1;
}
def RegionFold : Segmented<"region_fold"> {
  let regions = (region SizedRegion<1>:$summarize, SizedRegion<1>:$combine);
}
def RegionScan : Segmented<"region_scan"> {
  let regions = (region SizedRegion<1>:$summarize, SizedRegion<1>:$combine,
                        SizedRegion<1>:$apply, SizedRegion<1>:$emit);
}
def Gather : CanonicalOp<"gather", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins AnyMemRef:$base, AnyType:$indices, AnyType:$valid, AnyType:$fill);
  let results = (outs AnyType:$value);
  let hasVerifier = 1;
}
def ScatterUnique : CanonicalOp<"scatter_unique", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins AnyMemRef:$base, AnyType:$indices, AnyType:$valid, AnyType:$value);
  let hasVerifier = 1;
}
foreach name = ["load", "store", "rmw", "compare_exchange"] in {
  def Atomic_#name : CanonicalOp<!strconcat("atomic.",name), [MemoryEffects<[MemRead, MemWrite]>]> {
    let arguments = (ins AnyMemRef:$base, AnyType:$indices, Variadic<AnyType>:$args, StrAttr:$ordering);
    let results = (outs Variadic<AnyType>:$values);
    let hasVerifier = 1;
  }
}
def Require : CanonicalOp<"require"> { let arguments = (ins I1:$condition); }
def Assume : CanonicalOp<"assume_in_bounds"> { let arguments = (ins AnyType:$indices, AnyMemRef:$base); }
