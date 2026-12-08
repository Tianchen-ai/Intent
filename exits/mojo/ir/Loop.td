include "mlir/IR/OpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
def RowMojo_Dialect : Dialect {let name="mojo_row"; let cppNamespace="::intentdsl::rowmojo";}
def ErfcOp : Op<RowMojo_Dialect, "erfc", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins TypeOrContainer<F32, "f32 scalar or tile">:$input);
  let results = (outs TypeOrContainer<F32, "f32 scalar or tile">:$result);
}
class RowInst<string mnemonic,list<Trait> traits=[]> : Op<RowMojo_Dialect,mnemonic,traits>;
def ScanColumns : RowInst<"sweep",[SingleBlock]> {
 let arguments=(ins Variadic<AnyType>:$initial, StrAttr:$range, I64Attr:$width, StrAttr:$algebra);
 let results=(outs Variadic<AnyType>:$result);let regions=(region AnyRegion:$body);
}
def LaneRead : RowInst<"read"> {let arguments=(ins AnyMemRef:$source,Index:$row,Index:$column);let results=(outs AnyFixedVectorOfNonZeroRank:$result);}
def LaneWrite : RowInst<"write"> {let arguments=(ins AnyMemRef:$dest,Index:$row,Index:$column,AnyFixedVectorOfNonZeroRank:$value);}
def RowCacheStore : RowInst<"row_cache_store"> {let arguments=(ins Index:$column,AnyType:$value,I64Attr:$slot);}
def RowCacheLoad : RowInst<"row_cache_load"> {let arguments=(ins Index:$column,I64Attr:$slot);let results=(outs AnyType:$value);}
def ValueExpr : RowInst<"apply"> {let arguments=(ins Variadic<AnyType>:$inputs,StrAttr:$kind);let results=(outs AnyType:$result);}
def StepYield : RowInst<"yield",[Terminator]> {let arguments=(ins Variadic<AnyType>:$values);}
def OwnerRead : RowInst<"owner_read"> {let arguments=(ins AnyMemRef:$source,Index:$row);let results=(outs AnyType:$value);}
def MojoSegmentFold : RowInst<"segment_fold",[SingleBlock]> {
  let arguments=(ins AnyMemRef:$offsets,Index:$row,Index:$column);
  let results=(outs AnyVectorOfAnyRank:$values);let regions=(region AnyRegion:$body);
}
def MojoSegmentSize : RowInst<"segment_size"> {
  let arguments=(ins AnyMemRef:$offsets,Index:$row,Index:$column);let results=(outs AnyVectorOfAnyRank:$values);
}
def OwnerWrite : RowInst<"owner_write"> {let arguments=(ins AnyMemRef:$destination,Index:$row,AnyType:$value);}
def MojoIndirectRead : Op<RowMojo_Dialect,"indexed_read"> {
  let arguments=(ins AnyMemRef:$table,AnyMemRef:$ids,Index:$row,Index:$col);
  let results=(outs AnyVectorOfAnyRank:$lanes);
}
def RowMojo_Dialect_KeyCounts : Op<RowMojo_Dialect,"key_counts"> {
  let arguments=(ins AnyMemRef:$source,Index:$row,Index:$column,I64Attr:$extent,I64Attr:$span);let results=(outs AnyVectorOfAnyRank:$counts);
}
def RowMojo_Dialect_SumColumns : Op<RowMojo_Dialect,"sum_columns"> {
  let arguments=(ins AnyMemRef:$source,Index:$row,Index:$column,I64Attr:$extent);let results=(outs AnyVectorOfAnyRank:$counts);
}

// Terminal matrix operations
def MojoMatrixProgram : RowInst<"matrix_program",[SingleBlock]> {
  let regions=(region AnyRegion:$panel, AnyRegion:$host);
}
def MojoPanelFn : RowInst<"panel_fn",[SingleBlock, IsolatedFromAbove]> {
  let arguments=(ins ArrayAttr:$param_dtypes, BoolAttr:$uses_brgemm, BoolAttr:$uses_round_bf16, BoolAttr:$uses_vnni, BoolAttr:$uses_stack, OptionalAttr<DenseI64ArrayAttr>:$tile_bounds, OptionalAttr<BoolAttr>:$external_c_buf);
  let regions=(region AnyRegion:$body);
}
def MojoIfFullTile : RowInst<"if_full_tile",[SingleBlock]> {
  let arguments=(ins AnyType:$rows_val, AnyType:$cols_val, I64Attr:$rows, I64Attr:$cols, BoolAttr:$check_cols);
  let regions=(region AnyRegion:$body);
}
def MojoForRange : RowInst<"for_range",[SingleBlock]> {
  let arguments=(ins AnyType:$lb, AnyType:$ub, AnyType:$step);
  let regions=(region AnyRegion:$body);
}
def MojoWhile : RowInst<"while_state",[SingleBlock]> {
  let arguments=(ins I1:$condition_slot);let regions=(region AnyRegion:$body);
}
def MojoWhileLt : RowInst<"while_lt",[SingleBlock]> {
  let arguments=(ins AnyType:$init, AnyType:$bound, AnyType:$step, BoolAttr:$check_step);
  let regions=(region AnyRegion:$body);
}
def MojoAsInt : RowInst<"as_int"> {
  let arguments=(ins AnyType:$input);
  let results=(outs Index:$result);
}
def MojoAddress : RowInst<"address"> {
  let arguments=(ins AnyType:$base, Variadic<AnyType>:$indices, DenseI64ArrayAttr:$strides, I32Attr:$index_bits, OptionalAttr<DenseI64ArrayAttr>:$extents, OptionalAttr<DenseI64ArrayAttr>:$tile_axes, OptionalAttr<DenseI64ArrayAttr>:$tile_sizes);
  let results=(outs Index:$offset);
}
def MojoStackAlloc : RowInst<"stack_alloc"> {
  let arguments=(ins TypeAttr:$dtype, I64Attr:$count, OptionalAttr<StrAttr>:$role);
  let results=(outs Index:$buffer);
}
def MojoAccDecl : RowInst<"acc_decl"> {
  let arguments=(ins Variadic<AnyType>:$init, I64Attr:$width);
  let results=(outs AnyType:$slot);
}
def MojoAccRead : RowInst<"acc_read"> {
  let arguments=(ins AnyType:$slot);
  let results=(outs AnyType:$value);
}
def MojoAccWrite : RowInst<"acc_write"> {
  let arguments=(ins AnyType:$slot, AnyType:$value);
}
def MojoLoadVec : RowInst<"load_vec"> {
  let arguments=(ins AnyType:$ptr, Index:$offset, I64Attr:$width, I64Attr:$lane_stride);
  let results=(outs AnyType:$value);
}
def MojoLoadI32Xor : RowInst<"load_i32_xor"> {
  let arguments=(ins AnyType:$ptr, Index:$offset);
  let results=(outs AnyType:$value);
}
def MojoLoadBitcastVec : RowInst<"load_bitcast_vec"> {
  let arguments=(ins AnyType:$ptr, Index:$offset, TypeAttr:$scalar_type, I64Attr:$width);
  let results=(outs AnyType:$value);
}
def MojoSplatCast : RowInst<"splat_cast"> {
  let arguments=(ins AnyType:$input, I64Attr:$width, BoolAttr:$from_scalar);
  let results=(outs AnyType:$value);
}
def MojoSplatLane : RowInst<"splat_lane"> {
  let arguments=(ins AnyType:$input, I64Attr:$width, I64Attr:$lane);
  let results=(outs AnyType:$value);
}
def MojoStoreVec : RowInst<"store_vec"> {
  let arguments=(ins AnyType:$ptr, Index:$offset, AnyType:$value, I64Attr:$width, I64Attr:$lane_stride);
}
def MojoSimdFma : RowInst<"simd_fma", [Pure]> {
  let arguments=(ins AnyFixedVectorOfNonZeroRank:$acc,
                     AnyFixedVectorOfNonZeroRank:$lhs,
                     AnyFixedVectorOfNonZeroRank:$rhs,
                     BoolAttr:$is_int,
                     DenseI64ArrayAttr:$lhs_strides,
                     DenseI64ArrayAttr:$rhs_strides);
  let results=(outs AnyFixedVectorOfNonZeroRank:$result);
}
def MojoVnniDot4 : RowInst<"vnni_dot4", [Pure]> {
  let arguments=(ins AnyFixedVectorOfNonZeroRank:$acc,
                     AnyFixedVectorOfNonZeroRank:$lhs,
                     AnyFixedVectorOfNonZeroRank:$rhs,
                     DenseI64ArrayAttr:$lhs_strides,
                     StrAttr:$rhs_packing,
                     I64Attr:$rhs_panel_width,
                     I64Attr:$k_extent);
  let results=(outs AnyFixedVectorOfNonZeroRank:$result);
}
def MojoPtrOffset : RowInst<"ptr_offset"> {
  let arguments=(ins AnyType:$ptr, Index:$offset);
  let results=(outs Index:$shifted);
}
def MojoBrgemmCall : RowInst<"brgemm_call", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments=(ins AnyType:$handle, AnyType:$a_ptr, AnyType:$b_ptr, AnyType:$c_ptr, AnyType:$scratch, BoolAttr:$allow_subnormal_ftz);
  let results=(outs I32:$status);
}
def MojoFoldGemm : RowInst<"fold_gemm", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments=(ins Index:$plan, Index:$scratch, AnyType:$lhs, AnyType:$rhs, AnyType:$output,
      Optional<Index>:$active_rows, I64Attr:$rows, I64Attr:$cols,
      I64Attr:$depth, I64Attr:$lda, I64Attr:$ldb, I64Attr:$add_c);
  let results=(outs I32:$status);
}
def MojoCheckStatus : RowInst<"check_status"> {
  let arguments=(ins I32:$status);
}
def MojoPanelReturn : RowInst<"panel_return"> {
  let arguments=(ins I32Attr:$code);
}
def MojoEpilogueAdd : RowInst<"epilogue_add"> {
  let arguments=(ins AnyType:$lhs, AnyType:$rhs);
  let results=(outs AnyType:$result);
}
def MojoEpilogueRoundBf16 : RowInst<"epilogue_round_bf16"> {
  let arguments=(ins AnyType:$input, I64Attr:$width);
  let results=(outs AnyType:$result);
}
def MojoEpilogueCast : RowInst<"epilogue_cast"> {
  let arguments=(ins AnyType:$input);
  let results=(outs AnyType:$result);
}
def MojoIf : RowInst<"if"> {
  let arguments=(ins I1:$cond, BoolAttr:$has_else);
  let regions=(region AnyRegion:$then_region, AnyRegion:$else_region);
}
def MojoVarDecl : RowInst<"var_decl"> {
  let results=(outs AnyType:$slot);
}
def MojoVarAssign : RowInst<"var_assign"> {
  let arguments=(ins AnyType:$slot, AnyType:$value);
}
def MojoPass : RowInst<"pass"> {}
def MojoEnd : RowInst<"end",[Pure, ReturnLike, Terminator]> {}

// Host C region ops (typed SSA operands, TypeAttrs, and closed symbolic enums)
def MojoHostFn : RowInst<"host_fn",[SingleBlock]> {
  let arguments=(ins DenseI64ArrayAttr:$extents, DenseI64ArrayAttr:$tile,
                     BoolAttr:$uses_brgemm, BoolAttr:$uses_bf16_math,
                     BoolAttr:$uses_f16_math, BoolAttr:$uses_mx8_math,
                     BoolAttr:$uses_u16_pack_transpose,
                     OptionalAttr<ArrayAttr>:$quant_formats,
                     I64Attr:$panel_arity,
                     OptionalAttr<BoolAttr>:$external_c_buf);
  let regions=(region AnyRegion:$body);
}
def MojoHostAlloc : RowInst<"host_alloc"> {
  let arguments=(ins Index:$count, Variadic<Index>:$cleanup_ptrs,
                     TypeAttr:$elem_type, I64Attr:$ws_slot, StrAttr:$placement,
                     I64Attr:$elem_bytes,
                     OptionalAttr<DenseI64ArrayAttr>:$cleanup_slots);
  let results=(outs Index:$buf);
}
def MojoHostIf : RowInst<"host_if",[SingleBlock]> {
  let arguments=(ins I1:$cond);
  let regions=(region AnyRegion:$body);
}
def MojoHostOmpParallel : RowInst<"host_omp_parallel",[SingleBlock]> {
  let arguments=(ins Index:$num_threads, I1:$if_cond, BoolAttr:$reduce_rc);
  let regions=(region AnyRegion:$body);
}
def MojoHostOmpThreadInfo : RowInst<"host_omp_thread_info"> {
  let results=(outs Index:$tid, Index:$nth);
}
def MojoHostOmpFor : RowInst<"host_omp_for",[SingleBlock]> {
  let arguments=(ins Index:$lb, Index:$ub, Index:$step,
                     BoolAttr:$nowait, BoolAttr:$simd,
                     StrAttr:$schedule, OptionalAttr<I64Attr>:$chunk_size);
  let regions=(region AnyRegion:$body);
}
def MojoHostFor : RowInst<"host_for",[SingleBlock]> {
  let arguments=(ins Index:$lb, Index:$ub, Index:$step);
  let regions=(region AnyRegion:$body);
}
def MojoHostThrOk : RowInst<"host_thr_ok"> {
  let results=(outs I1:$ok);
}
def MojoHostPtrValid : RowInst<"host_ptr_valid"> {
  let arguments=(ins AnyType:$ptr);
  let results=(outs I1:$valid);
}
def MojoHostGuardContinue : RowInst<"host_guard_continue"> {
  let arguments=(ins I1:$cond);
}
def MojoHostLoadScalar : RowInst<"host_load_scalar"> {
  let arguments=(ins AnyType:$base_ptr, Index:$index, TypeAttr:$elem_type);
  let results=(outs AnyType:$val);
}
def MojoHostPtrOffset : RowInst<"host_ptr_offset"> {
  let arguments=(ins AnyType:$base_ptr, Index:$offset, TypeAttr:$elem_type, BoolAttr:$is_const);
  let results=(outs Index:$ptr);
}
def MojoHostSpanOp : RowInst<"host_span_op"> {
  let arguments=(ins Variadic<AnyType>:$args, StrAttr:$op, I64Attr:$elem_bytes,
                     OptionalAttr<DenseI64ArrayAttr>:$params,
                     OptionalAttr<StrAttr>:$format);
}
def MojoHostElemOp : RowInst<"host_elem_op"> {
  let arguments=(ins Variadic<AnyType>:$args, StrAttr:$op, I64Attr:$elem_bytes,
                     OptionalAttr<TypeAttr>:$dst_type,
                     OptionalAttr<TypeAttr>:$src_type,
                     OptionalAttr<DenseI64ArrayAttr>:$strides);
}
def MojoHostPanelYield : RowInst<"host_panel_yield"> {
  let arguments=(ins AnyType:$dst_ptr, Index:$index, AnyType:$value,
                     TypeAttr:$dst_type, BoolAttr:$widen_bf16);
}
def MojoHostBrgemmPlanDecl : RowInst<"host_brgemm_plan_decl"> {
  let arguments=(ins OptionalAttr<BoolAttr>:$kc_split);
}
def MojoHostBrgemmMarkRows : RowInst<"host_brgemm_mark_rows"> {
  let arguments=(ins Index:$len);
}
def MojoHostBrgemmLookup : RowInst<"host_brgemm_lookup"> {
  let arguments=(ins Index:$rt, Index:$ci, Index:$n_val, Index:$k_val,
                     Variadic<Index>:$cleanup_ptrs,
                     I64Attr:$a_dt, I64Attr:$b_dt, I64Attr:$c_dt,
                     I64Attr:$lda, I64Attr:$ldb,
                     DenseI64ArrayAttr:$cleanup_slots,
                     StrAttr:$plan_kind, I64Attr:$add_c);
}
def MojoHostThreadScratchAlloc : RowInst<"host_thread_scratch_alloc"> {
  let arguments=(ins I64Attr:$stack_bytes, I64Attr:$alignment);
  let results=(outs Index:$scratch);
}
def MojoHostThreadScratchFree : RowInst<"host_thread_scratch_free"> {
  let arguments=(ins Index:$scratch, I64Attr:$stack_bytes);
}
def MojoHostBrgemmCtxDecl : RowInst<"host_brgemm_ctx_decl"> {}
def MojoHostBrgemmCtxSwitch : RowInst<"host_brgemm_ctx_switch"> {
  let arguments=(ins Index:$r_val, Index:$c_val, Variadic<Index>:$k0_val,
                     StrAttr:$plan_kind, OptionalAttr<BoolAttr>:$enter_once);
  let results=(outs Index:$bh);
}
def MojoHostBrgemmAccCall : RowInst<"host_brgemm_acc_call"> {
  let arguments=(ins Index:$bh, Index:$a_ptr, Index:$b_ptr, Index:$c_ptr, Index:$scratch);
}
def MojoHostBrgemmCtxRelease : RowInst<"host_brgemm_ctx_release"> {}
def MojoHostTileCoords : RowInst<"host_tile_coords"> {
  let arguments=(ins Index:$job, BoolAttr:$windowed, BoolAttr:$grouped,
                     I64Attr:$head_extent, I64Attr:$chunk_extent, I64Attr:$col_group);
  let results=(outs Index:$g, Index:$c, Index:$r_init, Index:$end_init,
                    Index:$batch, Index:$chunk, Index:$head);
}
def MojoHostGroupedBounds : RowInst<"host_grouped_bounds"> {
  let arguments=(ins Index:$r_in, Index:$g, AnyType:$offsets_ptr, I64Attr:$offsets_stride);
  let results=(outs Index:$r_out, Index:$end_out);
}
def MojoHostRouteCoords : RowInst<"host_route_coords"> {
  let arguments=(ins Index:$r_in, Index:$end_in, Index:$c_in, Variadic<AnyType>:$routes_ptr,
                     BoolAttr:$routed, I64Attr:$routes_stride, I64Attr:$multiplicity);
  let results=(outs Index:$dest, Index:$src, Index:$row_span, Index:$col_span);
}
def MojoHostCallPanel : RowInst<"host_call_panel"> {
  let arguments=(ins Variadic<AnyType>:$args, I64Attr:$arity,
                     BoolAttr:$uses_brgemm, BoolAttr:$has_ext_c);
}
def MojoHostFree : RowInst<"host_free"> {
  let arguments=(ins Index:$buf, I64Attr:$ws_slot);
}

// Terminal ordered operations
def MojoOrderedProgram : RowInst<"ordered_program",[SingleBlock]> {
  let regions=(region AnyRegion:$kernel, AnyRegion:$host);
}
def MojoOwnerFn : RowInst<"owner_fn",[SingleBlock]> {
  let arguments=(ins I64Attr:$user_arity, BoolAttr:$uses_stack, OptionalAttr<I64Attr>:$owners);
  let regions=(region AnyRegion:$body);
}
def MojoOwnerCoord : RowInst<"owner_coord"> {
  let arguments=(ins AnyType:$owner, I64Attr:$pitch, I64Attr:$extent);
  let results=(outs Index:$coord);
}
def MojoScalarDecl : RowInst<"scalar_decl"> {
  let arguments=(ins Variadic<AnyType>:$init);
  let results=(outs AnyType:$slot);
}
def MojoLoadScalar : RowInst<"load_scalar"> {
  let arguments=(ins AnyType:$ptr, Index:$offset);
  let results=(outs AnyType:$value);
}
def MojoStoreScalar : RowInst<"store_scalar"> {
  let arguments=(ins AnyType:$ptr, Index:$offset, AnyType:$value);
}
def MojoLoadSlice : RowInst<"load_slice"> {
  let arguments=(ins AnyType:$ptr, Index:$offset, I64Attr:$width, OptionalAttr<I64Attr>:$slice_axis);
  let results=(outs AnyType:$value);
}
def MojoMaskedSlice : RowInst<"masked_slice"> {
  let arguments=(ins AnyType:$ptr, Index:$offset, AnyShaped:$mask, AnyShaped:$pad, I64Attr:$width, I64Attr:$bytes);
  let results=(outs AnyShaped:$value);
}
def MojoGatherSlice : RowInst<"gather_slice"> {
  let arguments=(ins AnyType:$ptr, AnyType:$offsets);
  let results=(outs AnyType:$value);
}
def MojoMaskedGather : RowInst<"masked_gather"> {
  let arguments=(ins AnyType:$ptr, Index:$base, AnyShaped:$offsets,
                    AnyShaped:$mask, AnyShaped:$pad, BoolAttr:$native);
  let results=(outs AnyShaped:$value);
}
def MojoStoreSlice : RowInst<"store_slice"> {
  let arguments=(ins AnyType:$ptr, Index:$offset, AnyType:$value, OptionalAttr<I64Attr>:$slice_axis);
}
def MojoMaskedStore : RowInst<"masked_store"> {
  let arguments=(ins AnyType:$ptr, Index:$offset, AnyType:$value, AnyShaped:$mask, I64Attr:$width);
}
def MojoAccInsertLane : RowInst<"acc_insert_lane"> {
  let arguments=(ins AnyType:$slot, AnyType:$lane, AnyType:$scalar);
}
def MojoExtractLaneDyn : RowInst<"extract_lane_dyn"> {
  let arguments=(ins AnyType:$vec, AnyType:$lane);
  let results=(outs AnyType:$scalar);
}
def MojoSplatScalar : RowInst<"splat_scalar"> {
  let arguments=(ins AnyType:$scalar, I64Attr:$width);
  let results=(outs AnyType:$value);
}
def MojoLaneSum : RowInst<"lane_sum"> {
  let arguments=(ins AnyType:$input);
  let results=(outs AnyTypeOf<[F32, I32]>:$result);
}
def MojoLaneMax : RowInst<"lane_max"> {
  let arguments=(ins AnyType:$input, I64Attr:$width);
  let results=(outs F32:$result);
}
def MojoHorizontalReduce : RowInst<"horizontal_reduce", [Pure]> {
  let arguments=(ins AnyShaped:$input, StrAttr:$kind);
  let results=(outs AnyType:$result);
}
def MojoSimdShuffle : RowInst<"simd_shuffle", [Pure]> {
  let arguments=(ins AnyShaped:$lhs, AnyShaped:$rhs, DenseI64ArrayAttr:$mask);
  let results=(outs AnyShaped:$result);
}
def MojoLaneAll : RowInst<"lane_all", [Pure]> {
  let arguments=(ins AnyType:$input);
  let results=(outs I1:$result);
}
def MojoLaneAny : RowInst<"lane_any", [Pure]> {
  let arguments=(ins AnyType:$input);
  let results=(outs I1:$result);
}
def MojoReduceSum16x16 : RowInst<"reduce_sum_16x16", [Pure]> {
  let arguments=(ins Variadic<AnyType>:$inputs);
  let results=(outs AnyType:$result);
}
def MojoSimdBitcast : RowInst<"simd_bitcast", [Pure]> {
  let arguments=(ins AnyType:$input);
  let results=(outs AnyType:$result);
}
def MojoSimdCmpI : RowInst<"simd_cmpi"> {
  let arguments=(ins AnyType:$lhs, AnyType:$rhs, StrAttr:$pred);
  let results=(outs AnyType:$result);
}
def MojoPackApply : RowInst<"pack_apply"> {
  let arguments=(ins Variadic<AnyType>:$scalars, StrAttr:$kind);
  let results=(outs AnyType:$packed);
}
def MojoExpU10 : RowInst<"exp_u10", [Pure]> {
  let arguments=(ins AnyType:$input);
  let results=(outs AnyType:$result);
}
def MojoExtractLane : RowInst<"extract_lane"> {
  let arguments=(ins AnyType:$packed, I64Attr:$lane);
  let results=(outs AnyType:$scalar);
}
def MojoCHostFn : RowInst<"c_host_fn",[SingleBlock]> {
  let arguments=(ins ArrayAttr:$arg_types,
                     OptionalAttr<ArrayAttr>:$atomic_kinds,
                     OptionalAttr<ArrayAttr>:$atomic_orderings);
  let regions=(region AnyRegion:$body);
}
def MojoCOmpFor : RowInst<"c_omp_for",[SingleBlock]> {
  let arguments=(ins I64Attr:$count, I64Attr:$grain, BoolAttr:$cyclic);
  let regions=(region AnyRegion:$body);
}
def MojoPackValueTable : RowInst<"pack_value_table",[DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments=(ins I64Attr:$slot, I64Attr:$rows, I64Attr:$columns,I64Attr:$plane_rows);
}
def MojoTransposeWeights : RowInst<"transpose_weights",[DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments=(ins Index:$src,Index:$dst,Index:$rows,I64Attr:$columns,I64Attr:$pitch);
}
def MojoValuePrefix : RowInst<"value_prefix",[DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments=(ins Index:$weights,Index:$values,Index:$out,Index:$count,Index:$restore,Index:$scratch,
    I64Attr:$rows,I64Attr:$columns,I64Attr:$lda,I64Attr:$ldc);
  let results=(outs I32:$status);
}
def MojoOwnerBrgemmPlan : RowInst<"owner_brgemm_plan"> {
  let arguments=(ins I64Attr:$rows, I64Attr:$cols, I64Attr:$depth, I64Attr:$dtype);
}
def MojoCOwnerCall : RowInst<"c_owner_call"> {
  let arguments=(ins I64Attr:$arity, OptionalAttr<I64Attr>:$private_slot,
                     BoolAttr:$cyclic, I64Attr:$count, I64Attr:$grain);
}

// Terminal row operations
def MojoRowProgram : RowInst<"row_program",[SingleBlock]> {
  let regions=(region AnyRegion:$kernel, AnyRegion:$host);
}
def MojoRuntimeSource : RowInst<"runtime_source"> {
  let arguments=(ins FlatSymbolRefAttr:$implementation);
}
def MojoRowFn : RowInst<"row_fn",[SingleBlock]> {
  let arguments=(ins BoolAttr:$uses_atomic, BoolAttr:$uses_stack,
                     BoolAttr:$uses_memcpy, BoolAttr:$has_key_bounds);
  let regions=(region AnyRegion:$body);
}
def MojoDynAddress : RowInst<"dyn_address"> {
  let arguments=(ins AnyType:$base, Variadic<AnyType>:$coords_and_strides, I64Attr:$terms, I32Attr:$index_bits);
  let results=(outs Index:$offset);
}
def MojoScalarAtomic : RowInst<"scalar_atomic"> {
  let arguments=(ins AnyType:$ptr,Index:$offset,Variadic<I32>:$data,StrAttr:$kind,StrAttr:$ordering);
  let results=(outs I32:$old_value);
}
def MojoAtomicFetchAddI32 : RowInst<"atomic_fetch_add_i32"> {
  let arguments=(ins AnyType:$ptr, Index:$offset, I32:$delta);
  let results=(outs I32:$old_value);
}
def MojoMemcpyElems : RowInst<"memcpy_elems"> {
  let arguments=(ins AnyType:$dst, Index:$dst_off, AnyType:$src, Index:$src_off, Index:$count);
}
def MojoSimdIotaAdd : RowInst<"simd_iota_add"> {
  let arguments=(ins AnyType:$base_idx, I64Attr:$width);
  let results=(outs AnyType:$result);
}
def MojoSimdSelect : RowInst<"simd_select"> {
  let arguments=(ins AnyType:$cond, AnyType:$on_true, AnyType:$on_false);
  let results=(outs AnyType:$result);
}
def MojoSimdCmpGt : RowInst<"simd_cmp_gt"> {
  let arguments=(ins AnyType:$lhs, AnyType:$rhs);
  let results=(outs AnyType:$result);
}
def MojoScalarCast : RowInst<"scalar_cast"> {
  let arguments=(ins AnyType:$input);
  let results=(outs AnyType:$result);
}
def MojoScalarConst : RowInst<"scalar_const"> {
  let arguments=(ins AnyAttr:$value);
  let results=(outs AnyType:$result);
}
def MojoTupleDecl : RowInst<"tuple_decl"> {
  let arguments=(ins Variadic<AnyType>:$init);
  let results=(outs AnyType:$slot);
}
def MojoTupleRead : RowInst<"tuple_read"> {
  let arguments=(ins AnyType:$slot);
  let results=(outs AnyType:$value);
}
def MojoTupleWrite : RowInst<"tuple_write"> {
  let arguments=(ins AnyType:$slot, AnyType:$value);
}
def MojoTupleField : RowInst<"tuple_field"> {
  let arguments=(ins AnyType:$tuple_val, I64Attr:$position);
  let results=(outs AnyType:$field);
}
def MojoUniform : RowInst<"uniform", [Pure]> {
  let arguments=(ins UI64:$seed, AnyType:$counter, I64Attr:$width);
  let results=(outs AnyType:$samples);
}
def MojoWelfordVecStep : RowInst<"welford_vec_step", [Pure]> {
  let arguments=(ins AnyType:$x, AnyType:$mean, AnyType:$m2, I32:$step_n, I64Attr:$width);
  let results=(outs AnyType:$next_mean, AnyType:$next_m2);
}
def MojoWelfordVecReduce : RowInst<"welford_vec_reduce", [Pure]> {
  let arguments=(ins I32:$step_n, AnyType:$mean, AnyType:$m2, I64Attr:$width);
  let results=(outs AnyType:$summary);
}
def MojoWelfordScalarStep : RowInst<"welford_scalar_step", [Pure]> {
  let arguments=(ins AnyType:$state, F32:$sample);
  let results=(outs AnyType:$summary);
}
def MojoTranspose8x8 : RowInst<"transpose_8x8", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments=(ins AnyType:$src, Index:$src_off, Index:$src_s0,
                     AnyType:$dst, Index:$dst_off, Index:$dst_s0, TypeAttr:$dtype);
}
def MojoSimdScanSum : RowInst<"simd_scan_sum", [Pure]> {
  let arguments=(ins AnyType:$input, AnyType:$carry, I64Attr:$width);
  let results=(outs AnyType:$prefix, AnyType:$next_carry);
}
def MojoCRowHostFn : RowInst<"c_row_host_fn",[SingleBlock]> {
  let arguments=(ins ArrayAttr:$arg_types, BoolAttr:$has_key_bounds);
  let regions=(region AnyRegion:$body);
}
def MojoCRowPrep : RowInst<"c_row_prep"> {
  let arguments=(ins BoolAttr:$single_dispatcher, BoolAttr:$member_tasks,
                     BoolAttr:$swap_dest, OptionalAttr<DenseI64ArrayAttr>:$transpose_slots);
}
def MojoCKeyOmpFor : RowInst<"c_key_omp_for",[SingleBlock]> {
  let arguments=(ins I64Attr:$key_extent);
  let regions=(region AnyRegion:$body);
}
def MojoCTile2DOmp : RowInst<"c_tile_2d_omp",[SingleBlock]> {
  let arguments=(ins I64Attr:$tile);
  let regions=(region AnyRegion:$body);
}
def MojoCRowSingleThread : RowInst<"c_row_single_thread",[SingleBlock]> {
  let regions=(region AnyRegion:$body);
}
def MojoCRowOmpParallel : RowInst<"c_row_omp_parallel",[SingleBlock]> {
  let arguments=(ins StrAttr:$schedule, I64Attr:$chunk_size);
  let regions=(region AnyRegion:$body);
}
def MojoCFlatColOmp : RowInst<"c_flat_col_omp",[SingleBlock]> {
  let arguments=(ins I64Attr:$col_grain);
  let regions=(region AnyRegion:$body);
}
def MojoCProjectedWhile : RowInst<"c_projected_while",[SingleBlock]> {
  let arguments=(ins I64Attr:$proj_rank);
  let regions=(region AnyRegion:$body);
}
def MojoCRowCall : RowInst<"c_row_call"> {
  let arguments=(ins ArrayAttr:$arg_types, StrAttr:$mode,
                     I64Attr:$proj_rank, BoolAttr:$member_tasks,
                     BoolAttr:$has_seg, I64Attr:$dom_slot, I64Attr:$elem_bytes,
                     OptionalAttr<I64Attr>:$transpose_dst);
}
