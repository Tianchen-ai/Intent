include "mlir/IR/OpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
def TileSource : Dialect { let name="ct_src"; let cppNamespace="::intentdsl::cutile"; }
class Inst<string name,dag args,dag outputs,list<Trait> traits=[]> : Op<TileSource,name,traits> {
  let arguments=args; let results=outputs;
}
def ExtractHalf : Inst<"extract_half",(ins AnyRankedTensor:$input,I64Attr:$side,I64Attr:$groups,I64Attr:$span),(outs AnyRankedTensor:$result),[Pure]>;
def CatPair : Inst<"cat_pair",(ins AnyRankedTensor:$left,AnyRankedTensor:$right),(outs AnyRankedTensor:$result),[Pure]>;
def RunLengthScan : Inst<"run_length_scan",(ins I32Tensor:$sorted,I32Tensor:$ones,I64Attr:$reverse),(outs I32Tensor:$result),[Pure]>;
def Uniform : Inst<"uniform",(ins UI64:$key,AnyTypeOf<[I64,RankedTensorOf<[I64,UI64]>]>:$position),(outs AnyTypeOf<[F32,RankedTensorOf<[F32]>]>:$value),[Pure]>;
def UniformQuad : Inst<"uniform_quad",(ins UI64:$key,RankedTensorOf<[I64,UI64]>:$position),(outs RankedTensorOf<[F32]>:$value),[Pure]>;
def TileSource_summary_fieldOp : Op<TileSource,"summary_field"> {
  let arguments = (ins AnyTuple:$state, I64Attr:$position); let results = (outs AnyRankedTensor:$element);
}
def TileSource_summary_reduceOp : Op<TileSource,"summary_reduce", [Pure]> {
  let arguments = (ins AnyRankedTensor:$samples, I1Tensor:$mask); let results = (outs AnyTuple:$summary);
}
def TileSource_ScanSum : Op<TileSource, "scan_sum", [Pure, SameOperandsAndResultType]> {
  let arguments=(ins AnyRankedTensor:$input); let results=(outs AnyRankedTensor:$prefix);
}

include "intentdsl/levels/algorithm/kir/ir/Matrix.td"
defm Matrix : MatrixExpressions<TileSource>;
include "intentdsl/levels/algorithm/kir/ir/Ordered.td"
defm Ordered : OrderedOwners<TileSource>;

defm NativePanels : MatrixPanelLoop<TileSource>;
def MatrixEnd : Op<TileSource,"end",[Terminator]>;
class TileInstruction<string mnemonic, list<Trait> traits = []> : Op<TileSource, mnemonic, traits>;
include "intentdsl/levels/execution/block/ir/TileInstructions.td"
def NativeRectRead : Op<TileSource,"rect_read",[MemoryEffects<[MemRead]>]> {
  let arguments=(ins AnyMemRef:$base, Variadic<I64>:$indices,BoolAttr:$allow_tma,OptionalAttr<I32Attr>:$latency);
  let results=(outs AnyRankedTensor:$tile);
}
def NativeScaleMMA : Op<TileSource,"scaled_mma",[Pure]> {
  let arguments=(ins AnyRankedTensor:$lhs,AnyRankedTensor:$ls,AnyRankedTensor:$rhs,AnyRankedTensor:$rs,AnyRankedTensor:$acc);
  let results=(outs AnyRankedTensor:$value);
}
def ArrayReshape : Inst<"reshape",(ins AnyRankedTensor:$value),(outs AnyRankedTensor:$result),[Pure]>;
def ArrayTranspose : Inst<"transpose",(ins AnyRankedTensor:$value),(outs AnyRankedTensor:$result),[Pure]>;
def PanelExtract : Inst<"panel_extract",(ins AnyRankedTensor:$panel,I64Attr:$axis,I64Attr:$index),(outs AnyRankedTensor:$slice),[Pure]>;
def ExtractColumn : Inst<"extract_column",(ins AnyRankedTensor:$tile,I64:$column),(outs AnyRankedTensor:$values),[Pure]>;
def ExpandScale : Inst<"expand_scale",(ins AnyRankedTensor:$value,I64Attr:$axis),(outs AnyRankedTensor:$result),[Pure]>;
def RuntimeSource : Op<TileSource,"runtime_source"> {let arguments=(ins FlatSymbolRefAttr:$implementation);}
def RectWrite : Op<TileSource,"rect_write",[MemoryEffects<[MemWrite]>]> {let arguments=(ins AnyMemRef:$base, AnyRankedTensor:$value, Variadic<I64>:$indices);}
