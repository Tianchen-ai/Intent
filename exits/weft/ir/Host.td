include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Dialect/Arith/IR/ArithBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def WeftHost_Dialect : Dialect {
  let name = "weft_host";
  let cppNamespace = "::intentdsl::wefthost";
  let useDefaultTypePrinterParser = 0;
  let extraClassDeclaration = [{
    ::mlir::Type parseType(::mlir::DialectAsmParser &parser) const override;
    void printType(::mlir::Type type,
                   ::mlir::DialectAsmPrinter &printer) const override;
  }];
}

// ---------------- Terminal Program Containers ----------------

def MatrixProgramOp : Op<WeftHost_Dialect, "matrix_program"> {
  let arguments = (ins DenseI64ArrayAttr:$tile, DenseI64ArrayAttr:$extents,
                       FlatSymbolRefAttr:$implementation, BoolAttr:$uses_brgemm,
                       ArrayAttr:$slot_types, ArrayAttr:$slot_writes,
                       DenseI64ArrayAttr:$task_ranks,
                       DenseI64ArrayAttr:$contiguous_slots);
  let regions = (region AnyRegion:$task, AnyRegion:$host);
}

def OwnerProgramOp : Op<WeftHost_Dialect, "owner_program"> {
  let arguments = (ins I64Attr:$owners, I64Attr:$grain,
                       ArrayAttr:$shape_parameters,
                       DenseI64ArrayAttr:$contiguous_slots,
                       DenseI64ArrayAttr:$task_ranks);
  let regions = (region AnyRegion:$task, AnyRegion:$host);
}

def EndOp : Op<WeftHost_Dialect, "end", [Pure, ReturnLike, Terminator]> {}

// ---------------- Region 0 ("task.weftir") Terminal Ops ----------------

def TaskKernelOp : Op<WeftHost_Dialect, "task_kernel", [IsolatedFromAbove]> {
  let arguments = (ins FlatSymbolRefAttr:$sym,
                       I32Attr:$source_kind,
                       ArrayAttr:$view_types,
                       ArrayAttr:$arg_access,
                       DenseI64ArrayAttr:$arg_aliases,
                       ArrayAttr:$shape_symbols,
                       DenseI64ArrayAttr:$strided_slots);
  let regions = (region AnyRegion:$body);
}

def TaskConstOp : Op<WeftHost_Dialect, "task_const"> {
  let arguments = (ins AnyAttr:$value);
  let results = (outs AnyType:$res);
}

def TaskNewOp : Op<WeftHost_Dialect, "task_new"> {
  let arguments = (ins AnyType:$scalar);
  let results = (outs AnyType:$res);
}

def TaskSliceOp : Op<WeftHost_Dialect, "task_slice"> {
  let arguments = (ins Variadic<AnyType>:$operands, ArrayAttr:$selectors,
                       TypeAttr:$slice_type, BoolAttr:$admit);
  let results = (outs AnyType:$res);
}

def TaskSubviewOp : Op<WeftHost_Dialect, "task_subview"> {
  let arguments = (ins Variadic<AnyType>:$operands, I64Attr:$static_extent,
                       OptionalAttr<DenseI64ArrayAttr>:$static_extents,
                       OptionalAttr<I64Attr>:$container_extent,
                       BoolAttr:$admit);
  let results = (outs AnyType:$res);
}

def TaskReshapeOp : Op<WeftHost_Dialect, "task_reshape"> {
  let arguments = (ins AnyType:$input, DenseI64ArrayAttr:$order);
  let results = (outs AnyType:$res);
}

def TaskUnaryOp : Op<WeftHost_Dialect, "task_unary"> {
  let arguments = (ins AnyType:$input, StrAttr:$kind);
  let results = (outs AnyType:$res);
}

def TaskBinaryOp : Op<WeftHost_Dialect, "task_binary"> {
  let arguments = (ins AnyType:$lhs, AnyType:$rhs, StrAttr:$kind,
                       OptionalAttr<Arith_FastMathAttr>:$fastmath);
  let results = (outs AnyType:$res);
}

def TaskCompareOp : Op<WeftHost_Dialect, "task_compare"> {
  let arguments = (ins AnyType:$lhs, AnyType:$rhs, StrAttr:$predicate);
  let results = (outs AnyType:$res);
}

def TaskAssumeOp : Op<WeftHost_Dialect, "task_assume"> {
  let arguments = (ins AnyType:$cond);
}

def TaskSelectOp : Op<WeftHost_Dialect, "task_select"> {
  let arguments = (ins AnyType:$cond, AnyType:$true_val, AnyType:$false_val);
  let results = (outs AnyType:$res);
}

def TaskCastOp : Op<WeftHost_Dialect, "task_cast"> {
  let arguments = (ins AnyType:$input, StrAttr:$op_kind);
  let results = (outs AnyType:$res);
}

def TaskReduceOp : Op<WeftHost_Dialect, "task_reduce"> {
  let arguments = (ins AnyType:$input, StrAttr:$kind, I64Attr:$axis);
  let results = (outs AnyType:$res);
}

def TaskScanOp : Op<WeftHost_Dialect, "task_scan"> {
  let arguments = (ins AnyType:$input, I64Attr:$axis, BoolAttr:$reverse);
  let results = (outs AnyType:$res);
  let regions = (region AnyRegion:$combine);
}

def TaskScanYieldOp : Op<WeftHost_Dialect, "task_scan_yield",
                         [Pure, ReturnLike, Terminator]> {
  let arguments = (ins AnyType:$value);
}

def TaskLocalShapeOp : Op<WeftHost_Dialect, "task_local_shape"> {
  let arguments = (ins Index:$extent, I64Attr:$id);
  let results = (outs Index:$res);
}

def TaskDynamicIotaOp : Op<WeftHost_Dialect, "task_dynamic_iota"> {
  let arguments = (ins Index:$bound);
  let results = (outs AnyType:$res);
}

def TaskIotaOp : Op<WeftHost_Dialect, "task_iota"> {
  let arguments = (ins I64Attr:$start, I64Attr:$end);
  let results = (outs AnyType:$res);
}

def TaskLocalAllocOp : Op<WeftHost_Dialect, "task_local_alloc"> {
  let arguments = (ins I64Attr:$elements, I64Attr:$alignment);
  let results = (outs AnyType:$res);
}

def TaskPtrLoadOp : Op<WeftHost_Dialect, "task_ptr_load"> {
  let arguments = (ins AnyType:$ptr, AnyType:$offset, AnyType:$mask,
                       AnyType:$other);
  let results = (outs AnyType:$res);
}

def TaskPtrStoreOp : Op<WeftHost_Dialect, "task_ptr_store"> {
  let arguments = (ins AnyType:$ptr, AnyType:$offset, AnyType:$mask,
                       AnyType:$value);
}

def TaskBindAtomicView : Op<WeftHost_Dialect, "task_bind_atomic_view"> {
  let arguments = (ins AnyType:$ptr, Variadic<Index>:$extentsAndStrides);
  let results = (outs AnyType:$view);
}

def TaskPtrAtomic : Op<WeftHost_Dialect, "task_ptr_atomic"> {
  let arguments = (ins AnyType:$ptr, AnyType:$offset, AnyType:$mask,
                       AnyType:$update, AnyType:$expected, StrAttr:$kind,
                       StrAttr:$ordering);
  let results = (outs AnyType:$old);
}

def TaskAtomicRmwOp : Op<WeftHost_Dialect, "task_atomic_rmw"> {
  let arguments = (ins AnyType:$value, AnyType:$slice, StrAttr:$kind,
                       StrAttr:$ordering);
  let results = (outs AnyType:$res);
}

def TaskContractOp : Op<WeftHost_Dialect, "task_contract", [Pure]> {
  let arguments = (ins Variadic<AnyType>:$inputs, StrAttr:$kind,
                       DenseI64ArrayAttr:$over, TypeAttr:$acc_type,
                       StrAttr:$engine, BoolAttr:$allow_subnormal_ftz);
  let results = (outs AnyType:$res);
}

def TaskWhileOp : Op<WeftHost_Dialect, "task_while"> {
  let arguments = (ins Variadic<AnyType>:$inits);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region AnyRegion:$body);
}

def TaskForOp : Op<WeftHost_Dialect, "task_for"> {
  let arguments = (ins Index:$lb, Index:$ub, Index:$step,
                       Variadic<AnyType>:$inits);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region AnyRegion:$body);
}

def TaskIfOp : Op<WeftHost_Dialect, "task_if"> {
  let arguments = (ins AnyType:$cond);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region AnyRegion:$thenRegion, AnyRegion:$elseRegion);
}

def TaskYieldOp : Op<WeftHost_Dialect, "task_yield",
                     [Pure, ReturnLike, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values);
}

def TaskExtractOp : Op<WeftHost_Dialect, "task_extract"> {
  let arguments = (ins AnyType:$input, AnyType:$point, StrAttr:$selector,
                       OptionalAttr<UnitAttr>:$keep_columns);
  let results = (outs AnyType:$res);
}

def TaskUpdateOp : Op<WeftHost_Dialect, "task_update"> {
  let arguments = (ins AnyType:$input, AnyType:$value, Index:$point,
                       OptionalAttr<UnitAttr>:$keep_columns);
  let results = (outs AnyType:$res);
}

def TaskLookupOp : Op<WeftHost_Dialect, "task_lookup"> {
  let arguments = (ins AnyType:$table, AnyType:$indices, StrAttr:$bounds);
  let results = (outs AnyType:$res);
}

def TaskCommitOp : Op<WeftHost_Dialect, "task_commit"> {
  let arguments = (ins AnyType:$value, AnyType:$slice);
}

// ---------------- Region 1 ("host.c") Terminal Ops ----------------

def AddressOp : Op<WeftHost_Dialect, "address"> {
  let arguments = (ins Variadic<Index>:$indices, DenseI64ArrayAttr:$strides,
                       I32Attr:$index_bits);
  let results = (outs Index:$offset);
}

def HostFnOp : Op<WeftHost_Dialect, "host_fn", [IsolatedFromAbove]> {
  let arguments = (ins ArrayAttr:$arg_types, DenseI64ArrayAttr:$extents,
                       DenseI64ArrayAttr:$tile, BoolAttr:$uses_bf16_math,
                       BoolAttr:$uses_f16_math, BoolAttr:$uses_mx8_math,
                       BoolAttr:$uses_u16_pack_transpose,
                       OptionalAttr<ArrayAttr>:$quant_formats);
  let regions = (region AnyRegion:$body);
}

def HostRowFnOp : Op<WeftHost_Dialect, "host_row_fn", [IsolatedFromAbove]> {
  let arguments = (ins ArrayAttr:$arg_types);
  let regions = (region AnyRegion:$body);
}

def HostOwnerFnOp : Op<WeftHost_Dialect, "host_owner_fn", [IsolatedFromAbove]> {
  let arguments = (ins ArrayAttr:$arg_types, I64Attr:$owners, I64Attr:$grain,
                       OptionalAttr<UnitAttr>:$checked_tasks);
  let regions = (region AnyRegion:$body);
}

def HostCollectTaskStatusOp : Op<WeftHost_Dialect, "host_collect_task_status">;

def HostOmpTidOp : Op<WeftHost_Dialect, "host_omp_tid"> {
  let results = (outs Index:$tid);
}

def HostOmpNthOp : Op<WeftHost_Dialect, "host_omp_nth"> {
  let results = (outs Index:$nth);
}

def HostStatusNonzeroOp : Op<WeftHost_Dialect, "host_status_nonzero"> {
  let results = (outs I1:$bad);
}

def HostInitPartialOp : Op<WeftHost_Dialect, "host_init_partial"> {
  let arguments = (ins AnyType:$slot_ptr, I64Attr:$elements);
  let results = (outs Index:$partial);
}

def HostAllocOp : Op<WeftHost_Dialect, "host_alloc"> {
  let arguments = (ins Index:$count, Variadic<Index>:$cleanup,
                       TypeAttr:$elem_type, I64Attr:$ws_slot,
                       StrAttr:$placement, I64Attr:$elem_bytes,
                       OptionalAttr<I64Attr>:$static_count,
                       OptionalAttr<DenseI64ArrayAttr>:$cleanup_slots);
  let results = (outs Index:$buf);
}

def HostStackBufferOp : Op<WeftHost_Dialect, "host_stack_buffer"> {
  let arguments = (ins Index:$count, TypeAttr:$elem_type, I64Attr:$alignment,
                       OptionalAttr<I64Attr>:$static_count);
  let results = (outs Index:$buf);
}

def HostWorkspaceBufferOp : Op<WeftHost_Dialect, "host_workspace_buffer"> {
  let arguments = (ins Index:$count, Variadic<Index>:$cleanup,
                       TypeAttr:$elem_type, I64Attr:$ws_slot,
                       DenseI64ArrayAttr:$cleanup_slots);
  let results = (outs Index:$buf);
}

def HostInvocationBufferOp : Op<WeftHost_Dialect, "host_invocation_buffer"> {
  let arguments = (ins Index:$count, Variadic<Index>:$cleanup,
                       TypeAttr:$elem_type);
  let results = (outs Index:$buf);
}

def HostIfOp : Op<WeftHost_Dialect, "host_if"> {
  let arguments = (ins I1:$cond);
  let regions = (region AnyRegion:$body);
}

def HostOmpParallelOp : Op<WeftHost_Dialect, "host_omp_parallel"> {
  let arguments = (ins Variadic<AnyType>:$extra_operands,
                       BoolAttr:$has_num_threads, BoolAttr:$has_if_cond,
                       BoolAttr:$release_hw_ctx);
  let regions = (region AnyRegion:$body);
}

def HostOmpForOp : Op<WeftHost_Dialect, "host_omp_for"> {
  let arguments = (ins Index:$lb, Index:$ub, Index:$step,
                       Variadic<AnyType>:$extra_operands,
                       BoolAttr:$parallel, BoolAttr:$simd, BoolAttr:$x86_simd,
                       StrAttr:$schedule, OptionalAttr<I64Attr>:$chunk_size,
                       BoolAttr:$has_num_threads, BoolAttr:$has_if_cond,
                       BoolAttr:$has_or_reduction,
                       OptionalAttr<BoolAttr>:$nowait,
                       OptionalAttr<DenseI64ArrayAttr>:$private_columns);
  let regions = (region AnyRegion:$body);
}

def HostForOp : Op<WeftHost_Dialect, "host_for"> {
  let arguments = (ins Index:$lb, Index:$ub, Index:$step);
  let regions = (region AnyRegion:$body);
}

def HostWhileOp : Op<WeftHost_Dialect, "host_while"> {
  let arguments = (ins Index:$var, Index:$ub);
  let regions = (region AnyRegion:$body);
}

def HostGuardReturnOp : Op<WeftHost_Dialect, "host_guard_return"> {
  let arguments = (ins I1:$cond, I32Attr:$code);
}

def HostGuardContinueOp : Op<WeftHost_Dialect, "host_guard_continue"> {
  let arguments = (ins I1:$cond);
}

def HostDefI64Op : Op<WeftHost_Dialect, "host_def_i64"> {
  let arguments = (ins Index:$input, OptionalAttr<BoolAttr>:$is_mut,
                       OptionalAttr<I64Attr>:$max_bound);
  let results = (outs Index:$val);
}

def HostAssignOp : Op<WeftHost_Dialect, "host_assign"> {
  let arguments = (ins Index:$dst, Index:$val);
}

def HostLoadScalarOp : Op<WeftHost_Dialect, "host_load_scalar"> {
  let arguments = (ins AnyType:$base, Index:$index, TypeAttr:$elem_type);
  let results = (outs AnyType:$val);
}

def HostPtrOffsetOp : Op<WeftHost_Dialect, "host_ptr_offset"> {
  let arguments = (ins AnyType:$base, Index:$offset, TypeAttr:$elem_type,
                       BoolAttr:$is_const);
  let results = (outs Index:$ptr);
}

def HostSpanOp : Op<WeftHost_Dialect, "host_span_op"> {
  let arguments = (ins Variadic<AnyType>:$args, StrAttr:$op,
                       I64Attr:$elem_bytes,
                       OptionalAttr<DenseI64ArrayAttr>:$params,
                       OptionalAttr<StrAttr>:$format);
}

def HostCopySpanOp : Op<WeftHost_Dialect, "host_span_op_memcpy"> {
  let arguments = (ins AnyType:$dst, AnyType:$src, AnyType:$count, I64Attr:$elem_bytes);
}
def HostZeroSpanOp : Op<WeftHost_Dialect, "host_span_op_zero"> {
  let arguments = (ins AnyType:$dst, AnyType:$count, I64Attr:$elem_bytes);
}
def HostWidenBf16SpanOp : Op<WeftHost_Dialect, "host_span_op_widen_bf16"> {
  let arguments = (ins AnyType:$dst, AnyType:$src, AnyType:$count);
}
def HostWidenF16SpanOp : Op<WeftHost_Dialect, "host_span_op_widen_f16"> {
  let arguments = (ins AnyType:$dst, AnyType:$src, AnyType:$count);
}
def HostWidenTransposeBf16SpanOp : Op<WeftHost_Dialect, "host_span_op_widen_transpose_bf16"> {
  let arguments = (ins AnyType:$dst, AnyType:$src, AnyType:$depth, AnyType:$valid, AnyType:$width, AnyType:$pitch);
}
def HostWidenTransposeF16SpanOp : Op<WeftHost_Dialect, "host_span_op_widen_transpose_f16"> {
  let arguments = (ins AnyType:$dst, AnyType:$src, AnyType:$depth, AnyType:$valid, AnyType:$width, AnyType:$pitch);
}
def HostPackTransposeU16SpanOp : Op<WeftHost_Dialect, "host_span_op_pack_transpose_u16"> {
  let arguments = (ins AnyType:$dst, AnyType:$src, AnyType:$depth, AnyType:$valid, AnyType:$width, AnyType:$pitch);
}
def HostDecodeLhsSpanOp : Op<WeftHost_Dialect, "host_span_op_decode_quant_block_lhs"> {
  let arguments = (ins Variadic<AnyType>:$args, DenseI64ArrayAttr:$params, StrAttr:$format);
}
def HostDecodeRhsSpanOp : Op<WeftHost_Dialect, "host_span_op_decode_quant_block_rhs"> {
  let arguments = (ins Variadic<AnyType>:$args, DenseI64ArrayAttr:$params, StrAttr:$format);
}

def HostElemOp : Op<WeftHost_Dialect, "host_elem_op"> {
  let arguments = (ins Variadic<AnyType>:$args, StrAttr:$op,
                       I64Attr:$elem_bytes, OptionalAttr<TypeAttr>:$dst_type,
                       OptionalAttr<TypeAttr>:$src_type);
}

def HostCopyElementOp : Op<WeftHost_Dialect, "host_elem_assign"> {
  let arguments = (ins AnyType:$dst, AnyType:$dst_index, AnyType:$src, AnyType:$src_index, TypeAttr:$dst_type, TypeAttr:$src_type);
}
def HostStoreElementOp : Op<WeftHost_Dialect, "host_elem_store"> {
  let arguments = (ins AnyType:$dst, AnyType:$dst_index, AnyType:$value, TypeAttr:$dst_type);
}
def HostExpandBf16ElementOp : Op<WeftHost_Dialect, "host_elem_expand_bf"> {
  let arguments = (ins AnyType:$dst, AnyType:$dst_index, AnyType:$src, AnyType:$src_index, TypeAttr:$dst_type, TypeAttr:$src_type);
}
def HostExpandF16ElementOp : Op<WeftHost_Dialect, "host_elem_expand_f16"> {
  let arguments = (ins AnyType:$dst, AnyType:$dst_index, AnyType:$src, AnyType:$src_index, TypeAttr:$dst_type, TypeAttr:$src_type);
}
def HostCopyBytesOp : Op<WeftHost_Dialect, "host_elem_memcpy"> {
  let arguments = (ins AnyType:$dst, AnyType:$src, I64Attr:$elem_bytes);
}
def HostMx8ScaleElementOp : Op<WeftHost_Dialect, "host_elem_mx8_scale"> {
  let arguments = (ins AnyType:$dst, AnyType:$dst_index, AnyType:$src, AnyType:$src_index);
}
def HostMx8MulElementOp : Op<WeftHost_Dialect, "host_elem_mx8_mul"> {
  let arguments = (ins AnyType:$dst, AnyType:$dst_index, AnyType:$src, AnyType:$src_index, AnyType:$scale);
}
def HostOrNonfiniteBf16Op : Op<WeftHost_Dialect, "host_elem_or_nonfinite_bf16"> {
  let arguments = (ins AnyType:$flag, AnyType:$src, AnyType:$index);
}

def HostMx8ScaleOp : Op<WeftHost_Dialect, "host_mx8_scale"> {
  let arguments = (ins AnyType:$src_ptr, Index:$index);
  let results = (outs F32:$scale);
}

def HostPanelYieldOp : Op<WeftHost_Dialect, "host_panel_yield"> {
  let arguments = (ins AnyType:$value, Index:$dst_ptr, Index:$dst_idx,
                       TypeAttr:$dst_type, BoolAttr:$widen_bf16);
}

def HostViewPtrOp : Op<WeftHost_Dialect, "host_view_ptr"> {
  let arguments = (ins Variadic<AnyType>:$inputs, TypeAttr:$elem_type,
                       BoolAttr:$is_const, I64Attr:$byte_offset,
                       OptionalAttr<UnitAttr>:$routed_temp);
  let results = (outs Index:$ptr);
}

def HostCallTaskOp : Op<WeftHost_Dialect, "host_call_task"> {
  let arguments = (ins Variadic<Index>:$operands, DenseI64ArrayAttr:$strides);
}

def HostCallRowTaskOp : Op<WeftHost_Dialect, "host_call_row_task"> {
  let arguments = (ins Variadic<AnyType>:$operands, FlatSymbolRefAttr:$callee,
                       I64Attr:$num_slots);
}

def HostCallOwnerTaskOp : Op<WeftHost_Dialect, "host_call_owner_task"> {
  let arguments = (ins Variadic<AnyType>:$operands, FlatSymbolRefAttr:$callee,
                       I64Attr:$num_slots, BoolAttr:$empty_extent,
                       OptionalAttr<I64Attr>:$finite_slot);
}

def HostFreeOp : Op<WeftHost_Dialect, "host_free"> {
  let arguments = (ins Index:$buf, I64Attr:$ws_slot,
                       OptionalAttr<UnitAttr>:$invocation);
}
