include "intentdsl/levels/execution/block/ir/MemberTileInstructions.td"

def TileScalarCAS : TileInstruction<"tile_scalar_cas"> {
  let arguments=(ins Arg<AnyMemRef,"",[MemRead,MemWrite]>:$view,I64:$offset,I32:$expected,I32:$desired,StrAttr:$ordering);
  let results=(outs I32:$old);
}
def TileAtomicValue : TileInstruction<"tile_atomic_value"> {
  let arguments=(ins Arg<AnyMemRef,"",[MemRead,MemWrite]>:$view,AnyRankedTensor:$offset,AnyRankedTensor:$mask,Variadic<AnyRankedTensor>:$data,StrAttr:$kind,StrAttr:$ordering);
  let results=(outs AnyRankedTensor:$old);
}
def TileAtomicAdd : TileInstruction<"tile_atomic_add"> {
  let arguments=(ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$view, AnyType:$offset, AnyType:$fragment, Optional<AnyType>:$mask, StrAttr:$order);
}
def TileAtomicFetchAdd : TileInstruction<"tile_atomic_fetch_add"> {
  let arguments=(ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$view, AnyType:$offset, AnyType:$fragment, Optional<AnyType>:$mask, StrAttr:$order, StrAttr:$scope);
  let results=(outs AnyType:$old);
}
def TileAtomicXchg : TileInstruction<"tile_atomic_xchg"> {
  let arguments=(ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$view, AnyType:$offset, AnyType:$fragment, Optional<AnyType>:$mask, StrAttr:$order, StrAttr:$scope);
}

def DropOwner : TileInstruction<"drop_unit_owner", [Pure]> {let arguments=(ins AnyRankedTensor:$tile);let results=(outs AnyRankedTensor:$members);}
def TilePid : TileInstruction<"tile_pid", [Pure]> {let arguments=(ins I64Attr:$axis);let results=(outs I64:$id);}
def TilePrefix : TileInstruction<"tile_prefix", [Pure]> {let arguments=(ins AnyRankedTensor:$tile); let results=(outs AnyRankedTensor:$logical);}
def FromLEHalf : TileInstruction<"from_le_half",[Pure]> {let arguments=(ins AnyRankedTensor:$lo,AnyRankedTensor:$hi);let results=(outs AnyRankedTensor:$number);}
def E8M0 : TileInstruction<"e8m0",[Pure]> {let arguments=(ins AnyRankedTensor:$code);let results=(outs AnyRankedTensor:$factor);}



def TileProgram : TileInstruction<"tile_program", [SingleBlock]> {
  let arguments=(ins Variadic<AnyMemRef>:$domain, StrAttr:$calling_convention);
  let regions=(region AnyRegion:$program);
}
def LibraryGemm : TileInstruction<"library_gemm"> {
  let arguments=(ins Arg<AnyMemRef, "", [MemRead]>:$lhs,
                     Arg<AnyMemRef, "", [MemRead]>:$rhs,
                     Arg<AnyMemRef, "", [MemWrite]>:$out);
}
