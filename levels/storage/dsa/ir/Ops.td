include "mlir/IR/OpBase.td"
include "intentdsl/levels/structured/shared/ir/OwnerChoice.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def SupplyDialect : Dialect {
  let name = "dsa";
  let useDefaultAttributePrinterParser = 1;
  let cppNamespace = "::intentdsl::dsa";
}

def OwnerSupplyModeDirect : I32EnumAttrCase<"Direct", 0, "direct">;
def OwnerSupplyModeSlab : I32EnumAttrCase<"Slab", 1, "stage-slab">;
def OwnerSupplyModeStreamed : I32EnumAttrCase<"Streamed", 2, "streamed-owner-views">;
def OwnerSupplyModePrivateRows : I32EnumAttrCase<"PrivateRows", 3, "private-rows">;
def OwnerSupplyModeBatch : I32EnumAttrCase<"Batch", 4, "owner-batch">;
def OwnerSupplyModeTickets : I32EnumAttrCase<"Tickets", 5, "reserved-owner-tickets">;
def OwnerSupplyModePanelFold : I32EnumAttrCase<"PanelFold", 6, "panel-fold">;
def OwnerSupplyModeLibrary : I32EnumAttrCase<"Library", 7, "library-cnnl">;
def OwnerSupplyMode : I32EnumAttr<"OwnerSupplyMode", "ordered owner supply",
    [OwnerSupplyModeDirect, OwnerSupplyModeSlab, OwnerSupplyModeStreamed, OwnerSupplyModePrivateRows, OwnerSupplyModeBatch, OwnerSupplyModeTickets, OwnerSupplyModePanelFold, OwnerSupplyModeLibrary]> {
  let cppNamespace = "::intentdsl::dsa";
}

def DsaOwnerChoice : OwnerChoice<SupplyDialect, OwnerSupplyMode,
    (ins OptionalParameter<"::mlir::IntegerAttr">:$bytes,
         OptionalParameter<"::mlir::IntegerAttr">:$batch,
         OptionalParameter<"::mlir::IntegerAttr">:$depth,
         OptionalParameter<"::mlir::BoolAttr">:$shared,
         OptionalParameter<"::mlir::DictionaryAttr">:$libraryLayout)>;

def MemberModePoolMembers : I32EnumAttrCase<"PoolMembers", 0, "pool-members">;
def MemberModeReduceProduct : I32EnumAttrCase<"ReduceProduct", 1, "reduce32-reuse-product">;
def MemberModeStreamView : I32EnumAttrCase<"StreamView", 2, "stream-view">;
def MemberModeBroadcastMultiplier : I32EnumAttrCase<"BroadcastMultiplier", 3, "broadcast-multiplier">;
def MemberModeWidenBits : I32EnumAttrCase<"WidenBits", 4, "widen-bits">;
def MemberModeWidenHalf : I32EnumAttrCase<"WidenHalf", 5, "widen-half">;
def MemberModeNarrowHalf : I32EnumAttrCase<"NarrowHalf", 6, "narrow-half">;
def MemberModeSingleCarry : I32EnumAttrCase<"SingleCarry", 7, "single-carry">;
def MemberModeDeferredReduction : I32EnumAttrCase<"DeferredReduction", 8, "deferred-row-reduction">;
def MemberMode : I32EnumAttr<"MemberMode", "local member instruction mode",
    [MemberModePoolMembers, MemberModeReduceProduct, MemberModeStreamView, MemberModeBroadcastMultiplier, MemberModeWidenBits, MemberModeWidenHalf, MemberModeNarrowHalf, MemberModeSingleCarry, MemberModeDeferredReduction]> {
  let cppNamespace = "::intentdsl::dsa";
}

def CacheAccessReadRow : I32EnumAttrCase<"ReadRow", 0, "read_cached_row">;
def CacheAccessReduceRow : I32EnumAttrCase<"ReduceRow", 1, "reduce_cached_row">;
def CacheAccessReuseShift : I32EnumAttrCase<"ReuseShift", 2, "reuse_shift">;
def CacheAccessReuseExp : I32EnumAttrCase<"ReuseExp", 3, "reuse_exp">;
def CacheAccessWriteExp : I32EnumAttrCase<"WriteExp", 4, "write_exp">;
def CacheAccessPublishExp : I32EnumAttrCase<"PublishExp", 5, "publish_exp">;
def CacheAccessWritePhilox : I32EnumAttrCase<"WritePhilox", 6, "write_philox">;
def CacheAccessReusePhilox : I32EnumAttrCase<"ReusePhilox", 7, "reuse_philox">;
def CacheAccess : I32EnumAttr<"CacheAccess", "resident row access mode",
    [CacheAccessReadRow, CacheAccessReduceRow, CacheAccessReuseShift, CacheAccessReuseExp, CacheAccessWriteExp, CacheAccessPublishExp, CacheAccessWritePhilox, CacheAccessReusePhilox]> {
  let cppNamespace = "::intentdsl::dsa";
}


def StreamAccess : AttrDef<SupplyDialect, "StreamAccess"> {
  let mnemonic = "stream_access";
  let parameters = (ins "int64_t":$offset, "int64_t":$axis,
                        "int64_t":$steps, "int64_t":$width);
  let assemblyFormat = "`<` $offset `,` $axis `,` $steps `,` $width `>`";
}

def StreamTile : AttrDef<SupplyDialect, "StreamTile"> {
  let mnemonic = "stream_tile";
  let parameters = (ins "int64_t":$extent, "int64_t":$chunk);
  let assemblyFormat = "`<` $extent `,` $chunk `>`";
}

// Stable compaction program evaluated once for each key bucket. Its inputs
// are private key/index slots, the bucket, trip count, zero and unit stride.
def KeyFilter : Op<SupplyDialect,"key_filter",[SingleBlock,IsolatedFromAbove]> {
  let regions = (region AnyRegion:$body);
}

def MatrixSetup : Op<SupplyDialect,"panel_supply",[SingleBlock]> {
 let arguments=(ins I64Attr:$participants,I64Attr:$scratch_bytes,
                    OptionalAttr<StrAttr>:$library_impl,OptionalAttr<StrAttr>:$placement);
 let regions=(region AnyRegion:$transfers);
}
def MatrixStage : Op<SupplyDialect,"stage_operand"> {
 let arguments=(ins AnyMemRef:$source, I64Attr:$slot, StrAttr:$access);
 let results=(outs Index:$completion);
}
def MatrixReady : Op<SupplyDialect,"panel_ready",[Terminator]> {
 let arguments=(ins Variadic<Index>:$completed);
}

class Inst<string mnemonic, dag inspec, dag outspec, list<Trait> traits = []>
    : Op<SupplyDialect, mnemonic, traits> {
  let arguments = inspec;
  let results = outspec;
}

// The issue region runs lookahead iterations ahead of its compute region.
// Its returned fragment tokens are ready only after the corresponding await.
def Phase : Inst<"phase", (ins Variadic<AnyType>:$initial, StrAttr:$axis,
                               I32Attr:$slots, I32Attr:$lookahead,
                               StrAttr:$visibility),
                          (outs Variadic<AnyType>:$summary),
                          [RecursiveMemoryEffects]> {
  let regions = (region AnyRegion:$supply, AnyRegion:$compute, AnyRegion:$schedule);
}
def LoadShared : Inst<"load_shared", (ins Index:$start,Index:$limit), (outs)>;
def Window : Inst<"window", (ins AnyMemRef:$domain), (outs IndexTensor:$rows, IndexTensor:$columns, I1Tensor:$mask)>;
def OwnerRows : Inst<"owner_rows", (ins AnyMemRef:$domain), (outs IndexTensor:$rows)>;
// Project a flattened instance-row coordinate into one logical prefix axis.
def MemberAxis : Inst<"member_axis",(ins IndexTensor:$flat,AnyMemRef:$domain,I64Attr:$axis),(outs IndexTensor:$members)>;
def SlabAxis : Inst<"slab_axis",(ins IndexTensor:$flat,AnyMemRef:$domain,I64Attr:$axis),(outs IndexTensor:$members)>;
def OwnerRead : Inst<"owner_read",(ins Arg<AnyMemRef,"owner view",[MemRead]>:$view,IndexTensor:$rows),(outs AnyTensor:$values)>;
def OwnerWrite : Inst<"owner_write",(ins Arg<AnyMemRef,"owner view",[MemWrite]>:$view,IndexTensor:$rows,AnyTensor:$values),(outs I1:$done)>;
def Copy : Inst<"copy_in", (ins Arg<AnyMemRef, "device view", [MemRead]>:$source,
                                I1Tensor:$mask, Variadic<IndexTensor>:$coordinates), (outs AnyTensor:$pending)>;
def Ready : Inst<"await", (ins AnyTensor:$pending), (outs AnyTensor:$value)>;
def Write : Inst<"write_back", (ins Arg<AnyMemRef, "device view", [MemWrite]>:$dest,
                                     AnyTensor:$value, I1Tensor:$mask, Variadic<IndexTensor>:$coordinates, BoolAttr:$async), (outs I1:$completion)>;
def Finish : Inst<"yield", (ins Variadic<AnyType>:$values), (outs), [Terminator]>;
def Send : Inst<"issued", (ins Variadic<AnyType>:$pending), (outs), [Terminator]>;
def Drain : Inst<"drain", (ins Variadic<I1>:$completions), (outs I1:$done)>;
def Complete : Inst<"complete", (ins I1:$done, Variadic<AnyType>:$values), (outs), [Terminator]>;
def GroupLoop : Inst<"task_groups",(ins Index:$first,Index:$end,Index:$step),(outs),[RecursiveMemoryEffects]> {let regions=(region AnyRegion:$body);}
def Cursor : Inst<"range",(ins StrAttr:$source,OptionalAttr<I64Attr>:$batch),(outs Index:$start,Index:$limit,Index:$step)>;
def SlotZero : Inst<"slot_zero",(ins),(outs Index:$slot)>;
def Next : Inst<"next",(ins Index:$current,Index:$step),(outs Index:$next)>;
def Flip : Inst<"other_slot",(ins Index:$slot),(outs Index:$alternate)>;
def Submit : Inst<"issue_if_in_bounds",(ins Index:$position,Index:$end,Index:$slot),(outs)>;
def Wait : Inst<"wait_slot",(ins Index:$slot),(outs)>;
def Execute : Inst<"compute_members",(ins Index:$position,Index:$slot),(outs)>;
def Iterate : Inst<"iterate",(ins Index:$start,Index:$end,Index:$step,Index:$initialSlot),(outs),[RecursiveMemoryEffects]> {let regions=(region AnyRegion:$body);}
def Latch : Inst<"advance",(ins Index:$slot),(outs),[Terminator]>;
def End : Inst<"end",(ins),(outs),[Terminator]>;
def Summary : Inst<"reduce", (ins AnyTensor:$value, I1Tensor:$mask, StrAttr:$algebra),
                             (outs AnyTensor:$result)>;
def LookupAxis : Inst<"lookup_axis",(ins AnyMemRef:$indices,AnyTensor:$rows),(outs AnyTensor:$coordinates)>;
def SupplyDialect_ScatterDrain : Op<SupplyDialect,"scatter_fragment"> {let arguments=(ins AnyMemRef:$output,AnyMemRef:$counts,AnyTensor:$rows,AnyTensor:$columns,I1Tensor:$active,I1Tensor:$predicate,I32Tensor:$prefix,I32Tensor:$values,I32Attr:$fill);let results=(outs I1:$done);}
def SupplyIndexedPut : Op<SupplyDialect,"unique_put"> {let arguments=(ins AnyMemRef:$base,I32Tensor:$indices,I32Tensor:$values,I1Tensor:$valid,UnitAttr:$in_bounds);let results=(outs I1:$done);}
def SupplyDialect_PublishOffsets : Op<SupplyDialect,"publish_offsets"> {let arguments=(ins AnyMemRef:$offsets,AnyMemRef:$total,AnyTensor:$columns,I1Tensor:$active,I32Tensor:$prefix);let results=(outs I1:$done);}
def SupplyDialect_RangesAt : Op<SupplyDialect,"fill_ranges_at"> {let arguments=(ins AnyMemRef:$out,AnyMemRef:$offsets,AnyTensor:$columns,I1Tensor:$active,I64Attr:$unit,UnitAttr:$disjoint_in_bounds);let results=(outs I1:$done);}
def LibraryCall : Inst<"library_call", (ins Variadic<AnyType>:$args, StrAttr:$kind, StrAttr:$implementation), (outs)>;
def LibraryMatmulOp : Inst<"library_matmul",
    (ins Variadic<AnyType>:$args, I64Attr:$lhs_slot, I64Attr:$rhs_slot,
         I64Attr:$dst_slot, I64Attr:$batch, I64Attr:$m, I64Attr:$n, I64Attr:$k,
         I32Attr:$trans_a, I32Attr:$trans_b, I64Attr:$lhs_batch_stride,
         I64Attr:$rhs_batch_stride, I64Attr:$dst_batch_stride, I32Attr:$in_dtype,
         I32Attr:$out_dtype, DenseI64ArrayAttr:$tile, DenseI64ArrayAttr:$extents,
         I64Attr:$launch_tiles, StrAttr:$implementation, StrAttr:$denormal_mode),
    (outs), [MemoryEffects<[MemRead, MemWrite]>]> {
  let hasVerifier = 1;
}

// An owner schedule has one device body. SCF in the body describes the
// actual participant, owner and strip loops before target instruction binding.
def OwnerScheduleOp : Inst<"owner_schedule",
    (ins I64Attr:$owners, I64Attr:$tile, I64Attr:$participants,
         I64Attr:$owner_bytes, I64Attr:$dispatch_span, UnitAttr:$cooperative),
    (outs),
    [SingleBlock, NoTerminator, RecursiveMemoryEffects]> {
  let regions = (region AnyRegion:$body);
  let builders = [
    OpBuilder<(ins "int64_t":$owners, "int64_t":$tile, "int64_t":$participants,
                   "int64_t":$owner_bytes, "int64_t":$dispatch_span), [{
      build($_builder, $_state, owners, tile, participants, owner_bytes,
            dispatch_span, false);
    }]>
  ];
}
def MatrixLaunchOp : Inst<"matrix_launch",
    (ins DenseI64ArrayAttr:$tile, DenseI64ArrayAttr:$extents,
         I64Attr:$launch_tiles, I64Attr:$participants, I64Attr:$scratch_bytes,
         StrAttr:$denormal_mode, UnitAttr:$cooperative), (outs),
    [SingleBlock, NoTerminator, RecursiveMemoryEffects]> {
  let regions = (region AnyRegion:$body);
  let hasVerifier = 1;
}

def ParticipantRangeOp : Inst<"participant_range",
    (ins BoolAttr:$dispatch_subset), (outs I64:$id, I64:$limit, I64:$stride), [Pure]>;
def EncodeQ8KPanelOp : Inst<"encode_q8k_panel",
    (ins Arg<AnyMemRef, "", [MemRead]>:$input,
         Arg<AnyMemRef, "", [MemWrite]>:$codes,
         Arg<AnyMemRef, "", [MemWrite]>:$sums,
         Arg<AnyMemRef, "", [MemWrite]>:$scratch), (outs F32:$scale)>;
def Q4KPanelDotOp : Inst<"q4k_panel_dot",
    (ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$accumulator,
         Arg<AnyMemRef, "", [MemRead]>:$records,
         Arg<AnyMemRef, "", [MemRead]>:$codes,
         Arg<AnyMemRef, "", [MemRead]>:$sums,
         Arg<AnyMemRef, "", [MemWrite]>:$scratch, F32:$scale, I64:$rows,
         I32:$pitch, I32:$packed, I32:$factors, I32:$d, I32:$dmin,
         I32:$half_groups, I32:$scale_bits, I32:$nibble_bits), (outs)>;
def Record2PlaneLutOp : Inst<"record_2plane_lut",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$lut,
         I32:$shift_unit0, I32:$bits0, I32:$zero_bias,
         I32:$shift_unit1, I32:$bits1, I32:$dest_offset1), (outs)>;
def Record2PlaneDotOp : Inst<"record_2plane_dot",
    (ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$accumulator,
         Arg<AnyMemRef, "", [MemRead]>:$records,
         Arg<AnyMemRef, "", [MemWrite]>:$transposed,
         Arg<AnyMemRef, "", [MemRead]>:$codes,
         Arg<AnyMemRef, "", [MemRead]>:$lut,
         Arg<AnyMemRef, "", [MemWrite]>:$indices,
         Arg<AnyMemRef, "", [MemWrite]>:$low_plane,
         Arg<AnyMemRef, "", [MemWrite]>:$high_plane,
         Arg<AnyMemRef, "", [MemWrite]>:$weights,
         F32:$scale, I64:$rows, I32:$pitch,
         I32:$sub_scale_offset, I32:$super_scale_offset, I32:$zero_bias,
         I32:$base0, I32:$half_stride0, I32:$quad_step0, I32:$quad_mode0,
         I32:$shift_unit0, I32:$bits0,
         I32:$base1, I32:$half_stride1, I32:$quad_step1, I32:$quad_mode1,
         I32:$shift_unit1, I32:$bits1, I32:$dest_offset1), (outs)>;
def ClusterRangeOp : Inst<"cluster_range", (ins),
    (outs I64:$id, I64:$limit, I64:$stride, I64:$core, I1:$memory_core), [Pure]>;

def LocalAllocOp : Inst<"local_alloc", (ins I64Attr:$elements),
    (outs Res<AnyMemRef, "", [MemAlloc]>:$buffer)>;
def LocalViewOp : Inst<"local_view", (ins AnyMemRef:$base, I64:$byte_offset),
    (outs AnyMemRef:$view), [Pure]>;
def SelectPanelOp : Inst<"select_panel", (ins I1:$condition, AnyMemRef:$on_true,
    AnyMemRef:$on_false), (outs AnyMemRef:$panel),
    [Pure, AllTypesMatch<["on_true", "on_false", "panel"]>]>;
def LinearAddressOp : Inst<"linear_address",
    (ins AnyMemRef:$base, Variadic<I64>:$coordinates, Variadic<I64>:$strides),
    (outs AnyMemRef:$address), [Pure, AttrSizedOperandSegments]>;

def TransferOp : Inst<"transfer",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$destination,
         Arg<AnyMemRef, "", [MemRead]>:$source, I64:$elements, BoolAttr:$async),
    (outs)>;
def StridedTransferOp : Inst<"strided_transfer",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$destination,
         Arg<AnyMemRef, "", [MemRead]>:$source, I64:$width, I64:$destination_stride,
         I64:$source_stride, I64:$additional_rows, BoolAttr:$async), (outs)>;

def WaitTransfer : I32EnumAttrCase<"Transfer", 0, "transfer">;
def WaitCompute : I32EnumAttrCase<"Compute", 1, "compute">;
def WaitAll : I32EnumAttrCase<"All", 2, "all">;
def WaitGlobalRead : I32EnumAttrCase<"GlobalRead", 3, "global_read">;
def WaitSharedRead : I32EnumAttrCase<"SharedRead", 4, "sram_to_nram">;
def WaitSharedWeights : I32EnumAttrCase<"SharedWeights", 5, "sram_to_wram">;
def WaitCluster : I32EnumAttrCase<"Cluster", 6, "cluster">;
def FenceScope : I32EnumAttr<"FenceScope", "operations completed at the fence",
    [WaitTransfer, WaitCompute, WaitAll, WaitGlobalRead, WaitSharedRead,
     WaitSharedWeights, WaitCluster]> {
  let cppNamespace = "::intentdsl::dsa";
}
def FenceOp : Inst<"fence", (ins FenceScope:$scope), (outs)>;

def LocalFillOp : Inst<"local_fill",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$destination, I64:$elements,
         AnyType:$value), (outs)>;
def LoadElementOp : Inst<"load_element",
    (ins Arg<AnyMemRef, "", [MemRead]>:$source, I64:$index), (outs AnyType:$value)>;
def StoreElementOp : Inst<"store_element",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$destination, I64:$index, AnyType:$value),
    (outs)>;

def AtomicLoad : I32EnumAttrCase<"Load", 0, "load">;
def AtomicStore : I32EnumAttrCase<"Store", 1, "store">;
def AtomicAdd : I32EnumAttrCase<"Add", 2, "add">;
def AtomicExchange : I32EnumAttrCase<"Exchange", 3, "exchange">;
def AtomicMin : I32EnumAttrCase<"Min", 4, "min">;
def AtomicMax : I32EnumAttrCase<"Max", 5, "max">;
def AtomicAnd : I32EnumAttrCase<"And", 6, "and">;
def AtomicOr : I32EnumAttrCase<"Or", 7, "or">;
def AtomicXor : I32EnumAttrCase<"Xor", 8, "xor">;
def AtomicCompareExchange : I32EnumAttrCase<"CompareExchange", 9, "compare_exchange">;
def AtomicUpdateKind : I32EnumAttr<"AtomicUpdateKind", "atomic update",
    [AtomicLoad, AtomicStore, AtomicAdd, AtomicExchange, AtomicMin, AtomicMax,
     AtomicAnd, AtomicOr, AtomicXor, AtomicCompareExchange]> {
  let cppNamespace = "::intentdsl::dsa";
}

def AtomicUpdateOp : Inst<"atomic_update",
    (ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$address,
         Variadic<I32>:$data, AtomicUpdateKind:$kind),
    (outs I32:$old)>;

// Publish independent contiguous lanes. The private staging slice is
// disposable and may also hold the old values returned by the target.
def AtomicAddSliceOp : Inst<"atomic_add_slice",
    (ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$destination,
         Arg<AnyMemRef, "", [MemRead, MemWrite]>:$staging, I64:$elements),
    (outs)>;

def OrderedSelectionOp : Inst<"ordered_selection",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$values,
         Arg<AnyMemRef, "", [MemWrite]>:$indices,
         Arg<AnyMemRef, "", [MemRead, MemWrite]>:$row,
         Arg<AnyMemRef, "", [MemWrite]>:$scratch,
         I64:$length, I64:$count, I64:$scratch_width), (outs)>;
def OrderedScatterOp : Inst<"ordered_scatter",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$destination,
         Arg<AnyMemRef, "", [MemRead]>:$values,
         Arg<AnyMemRef, "", [MemRead]>:$positions,
         Arg<AnyMemRef, "", [MemWrite]>:$scratch, I64:$length, I64:$padded), (outs)>;
def CountEncodedKeysOp : Inst<"count_encoded_keys",
    (ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$destination,
         Arg<AnyMemRef, "", [MemRead]>:$keys,
         Arg<AnyMemRef, "", [MemWrite]>:$axis,
         Arg<AnyMemRef, "", [MemWrite]>:$filters,
         Arg<AnyMemRef, "", [MemWrite]>:$counts,
         I64:$length, I64:$bins), (outs)>;
def KeyHistogramOp : Inst<"key_histogram",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$destination,
         Arg<AnyMemRef, "", [MemRead, MemWrite]>:$samples,
         Arg<AnyMemRef, "", [MemWrite]>:$keys,
         Arg<AnyMemRef, "", [MemWrite]>:$filters,
         Arg<AnyMemRef, "", [MemWrite]>:$axis,
         I64:$length, I64:$bins), (outs)>;
def PhiloxStripOp : Inst<"philox_strip",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$destination,
         Arg<AnyMemRef, "", [MemWrite]>:$scratch,
         UI64:$seed, I64:$base, I64:$length), (outs)>;
def InclusiveScanOp : Inst<"inclusive_scan",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$destination,
         Arg<AnyMemRef, "", [MemRead]>:$source,
         Arg<AnyMemRef, "", [MemWrite]>:$scratch,
         I64:$lanes, I64:$live), (outs)>;
def MemberRampOp : Inst<"member_ramp",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$destination, I64:$first, I64:$live),
    (outs)>;
def StableFilterOp : Inst<"stable_filter",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$destination,
         Arg<AnyMemRef, "", [MemRead]>:$payload,
         Arg<AnyMemRef, "", [MemRead]>:$predicate,
         Arg<AnyMemRef, "", [MemWrite]>:$scratch,
         I64:$live),
    (outs I32:$count)>;

def SegmentedProductOp : Inst<"segmented_product",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$output,
         Arg<AnyMemRef, "", [MemRead]>:$offsets,
         Arg<AnyMemRef, "", [MemRead]>:$coefficients,
         Arg<AnyMemRef, "", [MemRead]>:$indices,
         Arg<AnyMemRef, "", [MemRead]>:$table,
         Arg<AnyMemRef, "", [MemWrite]>:$edges,
         Arg<AnyMemRef, "", [MemWrite]>:$scratch,
         I64:$rows, I64:$span, I64:$table_elements), (outs)>;

def ReserveTicketBatchOp : Inst<"reserve_ticket_batch",
    (ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$counters,
         Arg<AnyMemRef, "", [MemRead]>:$keys,
         Arg<AnyMemRef, "", [MemWrite]>:$counts,
         Arg<AnyMemRef, "", [MemWrite]>:$bases,
         Arg<AnyMemRef, "", [MemWrite]>:$tickets,
         I64:$rows, I64:$columns, I64:$pitch, I64:$bins, I1:$replay),
    (outs)>;

def TransposePanelOp : Inst<"transpose_panel",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$output, Arg<AnyMemRef, "", [MemRead]>:$input,
         I64:$rows, I64:$columns), (outs)>;

def PeriodicScaleOp : Inst<"periodic_scale",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$output,
         Arg<AnyMemRef, "", [MemRead]>:$input,
         Arg<AnyMemRef, "", [MemRead]>:$scales,
         I64:$elements, I64:$period), (outs)> {
  let hasVerifier = 1;
}

// Codec primitives used by the placed MXFP4 issue program. The lexicographic
// record and scale layouts are explicit even when a tile has a short edge.
def Mxfp4LutOp : Inst<"mxfp4_lut",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$lut, I32:$low_shift, I32:$high_shift),
    (outs)>;

def E8M0PanelRangeOp : Inst<"e8m0_panel_range",
    (ins Arg<AnyMemRef, "", [MemRead]>:$left, I64:$left_elements,
         Arg<AnyMemRef, "", [MemRead]>:$right, I64:$right_elements,
         Arg<AnyMemRef, "", [MemWrite]>:$scratch, I32:$minimum, I32:$maximum),
    (outs I1:$valid)>;

def DecodeMxfp4PanelOp : Inst<"decode_mxfp4_panel",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$output,
         Arg<AnyMemRef, "", [MemRead]>:$packed,
         Arg<AnyMemRef, "", [MemRead, MemWrite]>:$scales,
         Arg<AnyMemRef, "", [MemRead]>:$lut,
         Arg<AnyMemRef, "", [MemWrite]>:$indices,
         Arg<AnyMemRef, "", [MemWrite]>:$scale_scratch,
         Arg<AnyMemRef, "", [MemWrite]>:$transpose,
         I64:$live, I64:$rows, I64:$groups, I64:$lanes, I32:$scale_bias,
         I1:$group_scales,
         Arg<Optional<AnyMemRef>, "", [MemWrite]>:$dense_output,
         BoolAttr:$column_records), (outs),
    [SingleBlock, NoTerminator, RecursiveMemoryEffects]> {
  let regions = (region AnyRegion:$scalar);
}

// Sum the live rows of a dense row-major f32 panel into its columns.
def ColumnSumOp : Inst<"column_sum",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$output,
         Arg<AnyMemRef, "", [MemRead]>:$input, I64:$rows, I64:$columns), (outs)>;

def FragmentSumOp : Inst<"fragment_sum",
    (ins Arg<AnyMemRef, "", [MemRead]>:$input, I64:$lanes), (outs F32:$sum)>;

// Welford summaries carry (count, mean, M2) across placed strips.
def MomentIdentityOp : Inst<"moment_identity", (ins), (outs AnyTuple:$summary), [Pure]>;
def MomentStripOp : Inst<"moment_strip",
    (ins Arg<AnyMemRef, "", [MemRead]>:$input,
         Arg<AnyMemRef, "", [MemWrite]>:$scratch, I64:$lanes),
    (outs AnyTuple:$summary)>;
def MomentMergeOp : Inst<"moment_merge",
    (ins AnyTuple:$lhs, AnyTuple:$rhs), (outs AnyTuple:$summary), [Pure]>;
def MomentFieldOp : Inst<"moment_field",
    (ins AnyTuple:$summary, I64Attr:$position), (outs AnyType:$value), [Pure]>;

// Scratch for panel predicates is explicitly placed. Both tests inspect all
// resident elements, including any padding established by a preceding fill.
def FinitePanelOp : Inst<"finite_panel",
    (ins Arg<AnyMemRef, "", [MemRead]>:$input,
         Arg<AnyMemRef, "", [MemWrite]>:$scratch, I64:$elements), (outs I1:$valid)>;
def PanelMagnitudeOp : Inst<"panel_magnitude",
    (ins Arg<AnyMemRef,"",[MemRead]>:$input, Arg<AnyMemRef,"",[MemWrite]>:$bits,
         Arg<AnyMemRef,"",[MemWrite]>:$work, I64:$elements), (outs I32:$magnitude)>;
def NormalProductPanelOp : Inst<"normal_product_panel",
    (ins Arg<AnyMemRef, "", [MemRead]>:$input,
         Arg<AnyMemRef, "", [MemWrite]>:$magnitude_scratch,
         Arg<AnyMemRef, "", [MemWrite]>:$flag_scratch, I64:$elements,
         I64Attr:$scratch_elements), (outs I1:$valid)>;
def SubnormalBf16ProductOp : Inst<"subnormal_bf16_product",
    (ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$accumulator,
         Arg<AnyMemRef, "", [MemRead]>:$lhs,
         Arg<AnyMemRef, "", [MemRead]>:$rhs,
         I64:$rows, I64:$columns, I64:$depth, I64:$input_pitch,
         I64:$accumulator_pitch), (outs)>;
def NarrowBf16AccumulatorOp : Inst<"narrow_bf16_accumulator",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$output,
         Arg<AnyMemRef, "", [MemRead]>:$accumulator,
         I64:$elements, I1:$preserve_subnormals), (outs)>;
// Publish the native convolution's complete accumulator bank before DMA.
def NarrowF16AccumulatorOp : Inst<"narrow_f16_accumulator",
    (ins Arg<AnyMemRef, "", [MemWrite]>:$output,
         Arg<AnyMemRef, "", [MemRead]>:$accumulator, I64:$elements), (outs)>;

// Compute one bank of a contraction. The schedule supplies both the NRAM
// panel and its staged WRAM view. The NRAM operands also define the scalar
// implementation.
def PanelContractOp : Op<SupplyDialect, "panel_contract"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$output,
                       Arg<AnyMemRef, "", [MemRead]>:$lhs,
                       Arg<AnyMemRef, "", [MemRead]>:$rhs,
                       Arg<AnyMemRef, "", [MemRead]>:$filter,
                       Optional<I1>:$carry,
                       I64Attr:$rows, I64Attr:$columns, I64Attr:$depth,
                       BoolAttr:$accumulate, UnitAttr:$guarded,
                       UnitAttr:$preserve_subnormals);
  let hasVerifier = 1;
}

// Add one signed byte panel product to an initialized i32 accumulator. The
// NRAM scratch is the exact f32 partial used by the native matrix instruction.
def Int8PanelContractOp : Inst<"int8_panel_contract",
    (ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$output,
         Arg<AnyMemRef, "", [MemWrite]>:$partial,
         Arg<AnyMemRef, "", [MemRead]>:$lhs,
         Arg<AnyMemRef, "", [MemRead]>:$rhs,
         Arg<AnyMemRef, "", [MemRead]>:$filter,
         I64Attr:$rows, I64Attr:$columns, I64Attr:$depth), (outs)> {
  let hasVerifier = 1;
}

// Fold each row's nonempty live prefix into output. With no initial value,
// the first element is the seed and the combiner can be reassociated.
def PanelReduceOp : Op<SupplyDialect, "panel_reduce", [SingleBlock, NoTerminator]> {
  let arguments = (ins Arg<AnyMemRef, "", [MemWrite]>:$output,
                       Arg<AnyMemRef, "", [MemWrite]>:$scratch,
                       Arg<AnyMemRef, "", [MemRead]>:$input,
                       I64:$rows, I64:$pitch, I64:$live, Optional<F32>:$initial);
  let regions = (region AnyRegion:$combine);
  let hasVerifier = 1;
}

// Fold a local expression over depth for each output cell. The body receives
// the row, column, depth coordinate, and current accumulator.
def PanelMemberFoldOp : Op<SupplyDialect, "panel_member_fold",
                               [SingleBlock, RecursiveMemoryEffects]> {
  let arguments = (ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$output,
                       I64:$rows, I64:$pitch, I64:$columns, I64:$depth,
                       UnitAttr:$read_initial);
  let regions = (region AnyRegion:$term);
  let hasVerifier = 1;
}

def PanelValueOp : Op<SupplyDialect, "panel_value",
                         [Pure, Terminator, HasParent<"PanelMemberFoldOp">]> {
  let arguments = (ins F32:$value);
}

// Pointwise computation on private strips. A memref supplies one element per
// lane (or group); a scalar is broadcast, or supplies an indexed base. The
// body may use upstream shaped operations or their single-lane equivalents.
def LocalMapOp : Op<SupplyDialect, "local_map",
                          [AttrSizedOperandSegments, SingleBlock, IsolatedFromAbove]> {
  let arguments = (ins AnyMemRef:$output, I64:$lanes, I64:$live, UnitAttr:$full,
                       OptionalAttr<DenseI64ArrayAttr>:$indexed_inputs,
                       OptionalAttr<DenseI64ArrayAttr>:$input_divisors,
                       Optional<AnyMemRef>:$scratch, Variadic<AnyType>:$inputs);
  let regions = (region AnyRegion:$body);
  let hasVerifier = 1;
}

def LocalYieldOp : Inst<"local_yield", (ins AnyType:$value), (outs),
    [Pure, Terminator, HasParent<"LocalMapOp">]>;
