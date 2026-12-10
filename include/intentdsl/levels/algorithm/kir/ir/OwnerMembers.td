// An owner can express member fragments independently of execution width.
class IndexedOwnerOp<string name, list<Trait> traits = []>
    : Inst<name, !listconcat([KIROwner], traits)>;

def MemberRead : IndexedOwnerOp<"member_read"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$view,
                       Variadic<Index>:$indices);
  let results = (outs AnyRankedTensor:$result);
}
def MemberWrite : IndexedOwnerOp<"member_write"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemWrite]>:$view,
                       Index:$owner, AnyRankedTensor:$value);
}
def MemberOrdinal : IndexedOwnerOp<"member_ordinal", [Pure]> {
  let arguments = (ins AnyMemRef:$domain, Index:$row);
  let results = (outs AnyRankedTensor:$result);
}
def MemberIndex : IndexedOwnerOp<"member_index", [Pure]> {
  let arguments = (ins AnyMemRef:$domain, Index:$owner);
  let results = (outs I32Tensor:$members);
}
def MemberGather : IndexedOwnerOp<"member_gather"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$base, I32Tensor:$key,
                       UnitAttr:$in_bounds);
  let results = (outs I32Tensor:$values);
}
def MemberTicket : IndexedOwnerOp<"member_ticket"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$base,
                       I32Tensor:$key, I32:$delta, StrAttr:$ordering,
                       UnitAttr:$in_bounds);
  let results = (outs I32Tensor:$values);
}
def MemberScatter : IndexedOwnerOp<"member_scatter"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemWrite]>:$base,
                       I32Tensor:$key, I32Tensor:$value, UnitAttr:$in_bounds);
}
def MemberHistogram : IndexedOwnerOp<"member_histogram"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$source, Index:$owner,
                       I64Attr:$span);
  let results = (outs I32Tensor:$counts);
}
def OwnerRead : IndexedOwnerOp<"owner_read"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$source, Index:$owner);
  let results = (outs AnyType:$scalar);
}
def OwnerWrite : IndexedOwnerOp<"owner_write"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemWrite]>:$destination,
                       Index:$owner, AnyType:$scalar);
}
class MemberReduction<string name> : IndexedOwnerOp<name, [Pure]> {
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyType:$result);
}
def MemberSum : MemberReduction<"member_sum">;
def MemberMaxNum : MemberReduction<"member_max_num">;
def MemberColumnSum : IndexedOwnerOp<"member_column_sum"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$source, Index:$owner);
  let results = (outs I32Tensor:$counts);
}
def MemberScan : IndexedOwnerOp<"member_scan", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$prefix);
}
def MemberCompact : IndexedOwnerOp<"member_compact"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemWrite]>:$output,
                       Arg<AnyMemRef, "", [MemWrite]>:$counts, Index:$owner,
                       I1Tensor:$predicate, I32Tensor:$prefix,
                       I32Tensor:$values, I32Attr:$fill);
}
def MemberOffsets : IndexedOwnerOp<"member_offsets"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemWrite]>:$offsets,
                       Arg<AnyMemRef, "", [MemWrite]>:$total,
                       Index:$owner, I32Tensor:$prefix);
}
def MemberUniform : IndexedOwnerOp<"member_uniform", [Pure]> {
  let arguments = (ins UI64:$seed, AnyRankedTensor:$counter);
  let results = (outs AnyRankedTensor:$result);
}
def MemberMoments : IndexedOwnerOp<"member_moments", [Pure]> {
  let arguments = (ins AnyRankedTensor:$samples);
  let results = (outs AnyTuple:$summary);
}
def MomentField : IndexedOwnerOp<"moment_field", [Pure]> {
  let arguments = (ins AnyTuple:$state, I64Attr:$position);
  let results = (outs AnyType:$element);
}
// A segment is an ordered traversal of the adjacent offsets for one owner.
def MemberSegmentSum : IndexedOwnerOp<"member_segment_sum", [SingleBlock, RecursiveMemoryEffects]> {
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$offsets, Index:$owner);
  let results = (outs F32Tensor:$value);
  let regions = (region AnyRegion:$terms);
}
def MemberSegmentYield : IndexedOwnerOp<"member_segment_yield", [Pure, Terminator]> {
  let arguments = (ins F32:$value);
}
