// Address coordinates are i64 scalars or i64 tile axes. Each axis of a
// memref is projected into the result tile (-1 denotes a scalar).
def TileAddr : TileInstruction<"tile_address", [Pure]> {
  let arguments=(ins AnyMemRef:$view, Variadic<AnyType>:$coordinates,
                     DenseI64ArrayAttr:$projection, DenseI64ArrayAttr:$strides, I32Attr:$index_bits);
  let results=(outs AnyType:$offset);
}
def TileRead : TileInstruction<"tile_read", [MemoryEffects<[MemRead]>]> {
  let arguments=(ins AnyMemRef:$view, AnyType:$offset, Optional<AnyType>:$mask);
  let results=(outs AnyType:$fragment);
}
def TileWrite : TileInstruction<"tile_write", [MemoryEffects<[MemWrite]>]> {
  let arguments=(ins AnyMemRef:$view, AnyType:$offset, AnyType:$fragment, Optional<AnyType>:$mask);
}
def TileAxis : TileInstruction<"tile_axis", [Pure]> {let results=(outs AnyRankedTensor:$lane);}
def TileBroadcast : TileInstruction<"tile_broadcast", [Pure]> {
  let arguments=(ins AnyType:$value, I64Attr:$axis); let results=(outs AnyRankedTensor:$expanded);
}
def TileDot : TileInstruction<"tile_dot", [Pure]> {
  let arguments=(ins AnyRankedTensor:$a, AnyRankedTensor:$b, Optional<AnyRankedTensor>:$acc,
                     BoolAttr:$transpose_rhs);
  let results=(outs AnyRankedTensor:$sum);
}
def TileReduce : TileInstruction<"tile_reduce", [Pure]> {
  let arguments=(ins AnyRankedTensor:$fragment, StrAttr:$algebra, I64Attr:$axis); let results=(outs AnyType:$result);
}
def TileCat : TileInstruction<"tile_cat", [Pure]> {
  let arguments=(ins AnyRankedTensor:$left, AnyRankedTensor:$right);
  let results=(outs AnyRankedTensor:$joined);
}
def TileHalf : TileInstruction<"tile_half", [Pure]> {
  let arguments=(ins AnyRankedTensor:$tile, I64Attr:$side, I64Attr:$width);
  let results=(outs AnyRankedTensor:$half);
}
def TileRunSum : TileInstruction<"tile_run_sum", [Pure]> {
  let arguments=(ins I32Tensor:$keys, I32Tensor:$values, I64Attr:$reverse);
  let results=(outs I32Tensor:$sums);
}
