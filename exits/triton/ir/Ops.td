include "mlir/IR/OpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
def Itsrc_Dialect : Dialect {
  let name = "triton_src";
  let cppNamespace = "::intentdsl::itsrc";
}
def ErfcOp : Op<Itsrc_Dialect, "erfc", [Pure, Elementwise, SameOperandsAndResultType]> {
  let arguments = (ins TypeOrContainer<F32, "f32 scalar or tile">:$input);
  let results = (outs TypeOrContainer<F32, "f32 scalar or tile">:$result);
}
class Inst<string mnemonic, list<Trait> traits = []>
    : Op<Itsrc_Dialect, mnemonic, traits>;
def Itsrc_uniform : Inst<"uniform", [Pure]> {
  let arguments = (ins UI64:$key, AnyTypeOf<[I64, RankedTensorOf<[I64, UI64]>]>:$position);
  let results = (outs AnyTypeOf<[F32, RankedTensorOf<[F32]>]>:$value);
}
def Itsrc_Fma : Inst<"fma", [Pure]> {
  let arguments = (ins AnyType:$a, AnyType:$b, AnyType:$c);
  let results = (outs AnyType:$result);
}
def Itsrc_CtaBarrier : Op<Itsrc_Dialect, "cta_barrier">;
def Itsrc_Dialect_summary_fieldOp : Op<Itsrc_Dialect,"summary_field"> {
  let arguments = (ins AnyTuple:$state, I64Attr:$position); let results = (outs AnyRankedTensor:$element);
}
def Itsrc_Dialect_summary_reduceOp : Op<Itsrc_Dialect,"summary_reduce", [Pure]> {
  let arguments = (ins AnyRankedTensor:$samples, I1Tensor:$mask); let results = (outs AnyTuple:$summary);
}
def Itsrc_Dialect_ScanSum : Op<Itsrc_Dialect, "scan_sum", [Pure, SameOperandsAndResultType]> {
  let arguments=(ins AnyRankedTensor:$input); let results=(outs AnyRankedTensor:$prefix);
}

include "intentdsl/levels/algorithm/kir/ir/Matrix.td"
defm Matrix : MatrixExpressions<Itsrc_Dialect>;
include "intentdsl/levels/algorithm/kir/ir/Ordered.td"
defm Ordered : OrderedOwners<Itsrc_Dialect>;

defm NativePanels : MatrixPanelLoop<Itsrc_Dialect>;
include "intentdsl/levels/execution/block/ir/ScaleDispatch.td"
defm Scale : ScaleDispatch<Itsrc_Dialect>;
class TileInstruction<string mnemonic, list<Trait> traits = []> : Op<Itsrc_Dialect, mnemonic, traits>;
include "intentdsl/levels/execution/block/ir/TileInstructions.td"
def Itsrc_MakeDesc : Op<Itsrc_Dialect, "make_desc", [Pure]> {
  let arguments = (ins AnyMemRef:$base,
                       DenseI64ArrayAttr:$view_shape,
                       DenseI64ArrayAttr:$view_strides,
                       DenseI64ArrayAttr:$block_shape);
  let results = (outs AnyMemRef:$desc);
}
def Itsrc_DescRead : Op<Itsrc_Dialect, "desc_read", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins AnyMemRef:$base, Variadic<I64>:$offsets,
                       DenseI64ArrayAttr:$view_shape,
                       DenseI64ArrayAttr:$view_strides,
                       DenseI64ArrayAttr:$block_shape);
  let results = (outs AnyRankedTensor:$tile);
}
def Itsrc_DescWrite : Op<Itsrc_Dialect, "desc_write", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins AnyMemRef:$base, AnyRankedTensor:$value,
                       Variadic<I64>:$offsets,
                       DenseI64ArrayAttr:$view_shape,
                       DenseI64ArrayAttr:$view_strides,
                       DenseI64ArrayAttr:$block_shape);
}
def Itsrc_Reshape : Op<Itsrc_Dialect, "reshape", [Pure]> {
  let arguments = (ins AnyRankedTensor:$value);
  let results = (outs AnyRankedTensor:$result);
}
def Itsrc_Transpose : Op<Itsrc_Dialect, "transpose", [Pure]> {
  let arguments = (ins AnyRankedTensor:$value);
  let results = (outs AnyRankedTensor:$result);
}
def Itsrc_ExpandScale : Op<Itsrc_Dialect, "expand_scale", [Pure]> {
  let arguments = (ins AnyRankedTensor:$value, I64Attr:$axis);
  let results = (outs AnyRankedTensor:$result);
}
def Itsrc_ScaledMMA : Op<Itsrc_Dialect, "scaled_mma", [Pure]> {
  let arguments = (ins AnyRankedTensor:$lhs, AnyRankedTensor:$ls,
                       AnyRankedTensor:$rhs, AnyRankedTensor:$rs,
                       AnyRankedTensor:$acc);
  let results = (outs AnyRankedTensor:$value);
}
def Itsrc_TileSort : Op<Itsrc_Dialect, "tile_sort", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins AnyRankedTensor:$keys);
  let results = (outs AnyRankedTensor:$sorted);
}
def Itsrc_TileGather : Op<Itsrc_Dialect, "tile_gather", [Pure]> {
  let arguments = (ins AnyRankedTensor:$src, AnyRankedTensor:$indices,
                       I64Attr:$axis);
  let results = (outs AnyRankedTensor:$result);
}
def Itsrc_TileHistogram : Op<Itsrc_Dialect, "tile_histogram", [Pure]> {
  let arguments = (ins AnyRankedTensor:$keys, I1Tensor:$mask, I64Attr:$bins);
  let results = (outs I32Tensor:$counts);
}
def Itsrc_RuntimeSource : Op<Itsrc_Dialect,"runtime_source"> {
  let arguments=(ins FlatSymbolRefAttr:$implementation);
}
def MatrixEnd : Op<Itsrc_Dialect,"end",[Terminator]>;
