include "mlir/IR/OpBase.td"
include "intentdsl/levels/structured/shared/ir/OwnerChoice.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
def Cpu_Dialect : Dialect {
  let name = "cpu";
  let cppNamespace = "::intentdsl::cpu";
  let useDefaultAttributePrinterParser = 1;
}
def CpuOwnerMode : I32EnumAttr<"OwnerMode", "ordered task traversal", [
    I32EnumAttrCase<"Independent", 0, "independent">,
    I32EnumAttrCase<"Column", 1, "column">,
    I32EnumAttrCase<"Product", 2, "product">,
    I32EnumAttrCase<"Retained", 3, "retained">,
    I32EnumAttrCase<"Shared", 4, "shared">
]> {
  let cppNamespace = "::intentdsl::cpu";
  let genSpecializedAttr = 0;
}
def CpuOwnerChoice : OwnerChoice<Cpu_Dialect, CpuOwnerMode,
    (ins "::mlir::IntegerAttr":$grain,
         OptionalParameter<"::mlir::IntegerAttr">:$columnPartitions,
         OptionalParameter<"::mlir::DenseI64ArrayAttr">:$foldTile,
         OptionalParameter<"::mlir::IntegerAttr">:$scores,
         OptionalParameter<"::mlir::IntegerAttr">:$inner,
         OptionalParameter<"::mlir::IntegerAttr">:$batch,
         OptionalParameter<"::mlir::IntegerAttr">:$window,
         OptionalParameter<"::mlir::StringAttr">:$engine,
         OptionalParameter<"::mlir::IntegerAttr">:$scoreTile,
         OptionalParameter<"::mlir::IntegerAttr">:$valueWidth)>;
class Inst<string mnemonic, list<Trait> traits = []>
    : Op<Cpu_Dialect, mnemonic, traits>;
def CPU_AllFiniteOp : Inst<"all_finite"> {
  let arguments = (ins Arg<AnyMemRef, "packed input", [MemRead]>:$view);
  let results = (outs I1:$finite);
}
def CPU_LaneVectorOp : Inst<"lane_vector", [Pure]> {
  let arguments = (ins AnyFixedVectorOfNonZeroRank:$input,
                       AnyMemRef:$shapeView, I64Attr:$axis);
  let results = (outs AnyRankedTensor:$values);
  let hasVerifier = 1;
}
def PanelProgram : Op<Cpu_Dialect, "panel_program", [SingleBlock, RecursiveMemoryEffects]> {
  let regions = (region SizedRegion<1>:$body);
}
def Cpu_end : Inst<"end", [Pure, Terminator]> {
  let arguments = (ins);
  let results = (outs);
}
// The half-open, in-bounds interval assigned to this worker by the launch.
def CPU_TaskIntervalOp : Inst<"task_interval", [Pure]> {
  let results = (outs Index:$lower, Index:$upper);
  let hasVerifier = 1;
}

def Cpu_task : Inst<"task", [IsolatedFromAbove, SingleBlock]> {
  let arguments = (ins Variadic<AnyType>:$captures, I64Attr:$domain_arg, ArrayAttr:$rows);
  let results = (outs Index:$completion);
  let regions = (region AnyRegion:$body);
}
def Cpu_join : Inst<"join"> { let arguments=(ins Index:$completion); }

include "intentdsl/levels/algorithm/kir/ir/Matrix.td"
defm Matrix : MatrixExpressions<Cpu_Dialect>;
include "intentdsl/levels/algorithm/kir/ir/Ordered.td"
defm Ordered : OrderedOwners<Cpu_Dialect, [], 1>;
def OwnerTasks : Inst<"owner_task",[SingleBlock]> {
  let arguments=(ins Variadic<AnyType>:$captures);let results=(outs Index:$completion);let regions=(region AnyRegion:$body);
}
def MatrixTasks : Inst<"matrix_task",[SingleBlock]> {
  let arguments=(ins Variadic<AnyMemRef>:$captures);let results=(outs Index:$completion);let regions=(region AnyRegion:$body);
}
def Cpu_AllocBuffer : Inst<"alloc_buffer"> {
  let arguments = (ins Variadic<AnyTypeOf<[AnyMemRef, Index]>>:$cleanup,
                       StrAttr:$placement, I64Attr:$elements,
                       I64Attr:$element_bytes, I64Attr:$alignment, StrAttr:$role,
                       OptionalAttr<I64Attr>:$workspace_slot,
                       OptionalAttr<TypeAttr>:$storage_type,
                       OptionalAttr<DenseI64ArrayAttr>:$cleanup_slots,
                       OptionalAttr<UnitAttr>:$stream_local);
  let results = (outs AnyTypeOf<[AnyMemRef, Index]>:$buffer);
}
def Cpu_PreparePanels : Inst<"prepare_panels"> {
  let arguments=(ins Variadic<AnyMemRef>:$operands, StrAttr:$kind,
                     OptionalAttr<I64Attr>:$host_region);
  let results=(outs Index:$completion);
  let regions=(region VariadicRegion<AnyRegion>:$map);
}
def Cpu_PanelView : Inst<"panel_view"> {
  let summary = "Physical layout and origin of a bound matrix panel parameter";
  let arguments = (ins AnyMemRef:$source, TypeAttr:$element_type,
                       I32Attr:$storage, DenseI64ArrayAttr:$extents,
                       DenseI64ArrayAttr:$axes, DenseI64ArrayAttr:$strides,
                       DenseI64ArrayAttr:$origin, BoolAttr:$writes,
                       I64Attr:$private_bytes, I32Attr:$address_mode,
                       I64Attr:$address_scale);
  let results = (outs AnyMemRef:$view);
  let hasVerifier = 1;
}
// Typed pointer to an element inside a packed panel or a source view.
def Cpu_PanelAddress : Inst<"panel_address", [Pure]> {
  let arguments = (ins AnyTypeOf<[AnyMemRef, Index]>:$base, Index:$offset,
                       BoolAttr:$is_const, OptionalAttr<TypeAttr>:$element_type);
  let results = (outs AnyTypeOf<[AnyMemRef, Index]>:$pointer);
}
def Cpu_PanelOffset : Inst<"panel_offset", [Pure]> {
  let arguments = (ins Variadic<Index>:$indices, DenseI64ArrayAttr:$strides,
                       I32Attr:$index_bits);
  let results = (outs Index:$offset);
}
def Cpu_PanelViewPointer : Inst<"panel_view_pointer"> {
  let arguments = (ins Variadic<AnyType>:$inputs, TypeAttr:$element_type,
                       BoolAttr:$is_const, I64Attr:$private_bytes);
  let results = (outs Index:$pointer);
}
def Cpu_HostThreadInfo : Inst<"host_thread_info"> {
  let results = (outs Index:$id, Index:$count);
}
def Cpu_HostThreadId : Inst<"host_thread_id"> {
  let results = (outs Index:$id);
}
def Cpu_HostErrorPending : Inst<"host_error_pending"> {
  let results = (outs I1:$pending);
}
def Cpu_HostWorkerOk : Inst<"host_worker_ok"> {
  let results = (outs I1:$ok);
}
def Cpu_HostPointerValid : Inst<"host_pointer_valid"> {
  let arguments = (ins AnyType:$pointer);
  let results = (outs I1:$valid);
}
def Cpu_HostTileCoordinates : Inst<"host_tile_coordinates"> {
  let arguments = (ins Index:$job, BoolAttr:$windowed, BoolAttr:$grouped,
                       I64Attr:$head_extent, I64Attr:$chunk_extent,
                       I64Attr:$col_group);
  let results = (outs Index:$group, Index:$column, Index:$initial_row,
                       Index:$initial_end, Index:$batch, Index:$chunk, Index:$head);
}
def Cpu_HostGroupedBounds : Inst<"host_grouped_bounds"> {
  let arguments = (ins Index:$row, Index:$group, AnyType:$offsets,
                       I64Attr:$offsets_stride);
  let results = (outs Index:$start, Index:$end);
}
def Cpu_HostRouteCoordinates : Inst<"host_route_coordinates"> {
  let arguments = (ins Index:$row, Index:$end, Index:$column,
                       Variadic<AnyType>:$routes, BoolAttr:$routed,
                       I64Attr:$routes_stride, I64Attr:$multiplicity);
  let results = (outs Index:$destination, Index:$source, Index:$rows, Index:$columns);
}
def Cpu_HostContinueIf : Inst<"host_continue_if"> {
  let arguments = (ins I1:$condition);
}
def Cpu_HostIndexVar : Inst<"host_index_var"> {
  let arguments = (ins Index:$input, BoolAttr:$is_mutable,
                       OptionalAttr<I64Attr>:$max_bound);
  let results = (outs Index:$value);
}
def Cpu_HostIndexAssign : Inst<"host_index_assign"> {
  let arguments = (ins Index:$target, Index:$value);
}
def Cpu_PanelWorkspaceAcquire : Inst<"panel_workspace_acquire"> {
  let arguments = (ins Index:$count, Variadic<Index>:$cleanup, TypeAttr:$element,
                       I64Attr:$slot, StrAttr:$placement, I64Attr:$element_bytes,
                       OptionalAttr<I64Attr>:$static_count,
                       OptionalAttr<DenseI64ArrayAttr>:$cleanup_slots);
  let results = (outs Index:$pointer);
}
def Cpu_PanelWorkspaceRelease : Inst<"panel_workspace_release"> {
  let arguments = (ins Index:$pointer, I64Attr:$slot);
}
def Cpu_HostSchedule : Inst<"host_schedule", [SingleBlock, IsolatedFromAbove]> {
  let regions = (region SizedRegion<1>:$body);
}
def Cpu_HostThreadPartition : Inst<"host_thread_partition",
                                     [SingleBlock, IsolatedFromAbove]> {
  let regions = (region SizedRegion<1>:$body);
}
def Cpu_ThreadPartitionYield : Inst<"thread_partition_yield", [Terminator]> {
  let arguments = (ins Variadic<Index>:$bounds);
}
def Cpu_RoutedScatter : Inst<"routed_scatter", [SingleBlock, IsolatedFromAbove]> {
  let summary = "Publish a private output panel in route-table order";
  let regions = (region SizedRegion<1>:$body);
}
def Cpu_HostWorksharing : AttrDef<Cpu_Dialect, "HostWorksharing"> {
  let mnemonic = "host_worksharing";
  let parameters = (ins "::mlir::BoolAttr":$nowait, "::mlir::BoolAttr":$simd,
                        "::mlir::BoolAttr":$x86Simd, "::mlir::StringAttr":$schedule,
                        OptionalParameter<"::mlir::IntegerAttr">:$chunk);
  let assemblyFormat = "`<` struct(params) `>`";
}
def Cpu_HostTeam : Inst<"host_team", [SingleBlock]> {
  let arguments = (ins Index:$workers, I1:$condition, BoolAttr:$combined,
                       BoolAttr:$release_hardware, BoolAttr:$check_worker,
                       BoolAttr:$reduce_status);
  let regions = (region SizedRegion<1>:$body);
}
def Cpu_PanelSpan : Inst<"panel_span"> {
  let arguments = (ins Variadic<AnyType>:$operands, StrAttr:$op,
                       I64Attr:$elem_bytes, OptionalAttr<DenseI64ArrayAttr>:$params,
                       OptionalAttr<StrAttr>:$format);
}
def Cpu_PanelLoadScalar : Inst<"panel_load_scalar"> {
  let arguments = (ins AnyType:$base, Index:$offset, TypeAttr:$elem_type);
  let results = (outs AnyType:$value);
}
def Cpu_PanelMapStore : Inst<"panel_map_store"> {
  let arguments = (ins AnyType:$value, AnyType:$destination, Index:$offset,
                       TypeAttr:$element_type, BoolAttr:$widen_bf16);
}
def Cpu_PanelScratch : Inst<"panel_scratch"> {
  let arguments = (ins Index:$count, OptionalAttr<I64Attr>:$static_count);
  let results = (outs Index:$pointer);
}
def Cpu_Mx8Scale : Inst<"mx8_scale"> {
  let arguments = (ins AnyType:$source, Index:$offset);
  let results = (outs F32:$scale);
}
def Cpu_Mx8StoreScale : Inst<"mx8_store_scale"> {
  let arguments = (ins AnyType:$destination, Index:$index, AnyType:$source,
                       Index:$offset);
}
def Cpu_Mx8StoreProduct : Inst<"mx8_store_product"> {
  let arguments = (ins AnyType:$destination, Index:$index, AnyType:$source,
                       Index:$offset, F32:$scale);
}
def Cpu_Mx8DecodeElement : Inst<"mx8_decode_element"> {
  let arguments = (ins AnyType:$destination, Index:$index, Index:$value,
                       Index:$scale);
}
def Cpu_PackDot4Quad : Inst<"pack_dot4_quad"> {
  let arguments = (ins AnyType:$destination, AnyType:$source,
                       AnyType:$correction, Index:$column,
                       DenseI64ArrayAttr:$strides);
}
def Cpu_PanelRow : Inst<"panel_row", [Pure]> {
  let summary = "Input row of a live or sanitized route-table entry";
  let arguments = (ins Index:$route, Index:$multiplicity);
  let results = (outs Index:$row);
}
def Cpu_PanelElement : Inst<"panel_element"> {
  let arguments = (ins Variadic<AnyType>:$operands, StrAttr:$op, I64Attr:$elem_bytes,
                        OptionalAttr<TypeAttr>:$dst_type, OptionalAttr<TypeAttr>:$src_type);
}
def Cpu_PanelAdd : Inst<"panel_add", [Pure, AllTypesMatch<["lhs", "result"]>]> {
  let arguments = (ins AnyType:$lhs, AnyType:$rhs);
  let results = (outs AnyType:$result);
}
def Cpu_PanelConvert : Inst<"panel_convert", [Pure]> {
  let arguments = (ins AnyType:$input, BoolAttr:$round_bf16);
  let results = (outs AnyType:$result);
}
def Cpu_RegisterTile : Inst<"register_tile", [SingleBlock, IsolatedFromAbove]> {
  let regions = (region AnyRegion:$body);
}
def Cpu_RegisterTileYield : Inst<"register_tile_yield", [Pure, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$row_coordinates_and_values);
}
def Cpu_PanelLaneAccess : AttrDef<Cpu_Dialect, "PanelLaneAccess"> {
  let mnemonic = "panel_lane_access";
  let parameters = (ins "::mlir::DenseI64ArrayAttr":$strides, "int64_t":$laneStride,
                         OptionalParameter<"::mlir::DenseI64ArrayAttr">:$extents,
                         OptionalParameter<"::mlir::DenseI64ArrayAttr">:$tileAxes,
                         OptionalParameter<"::mlir::DenseI64ArrayAttr">:$tileSizes);
  let assemblyFormat = "`<` struct(params) `>`";
}
def Cpu_PanelRead : Inst<"panel_read"> {
  let summary = "Read a slice or a group of lanes at panel coordinates";
  let arguments = (ins AnyType:$view, Variadic<Index>:$coordinates,
                       OptionalAttr<Cpu_PanelLaneAccess>:$lanes);
  let results = (outs AnyType:$value);
  let builders = [OpBuilder<(ins "::mlir::Type":$value, "::mlir::Value":$view,
                               "::mlir::ValueRange":$coordinates), [{
    build($_builder, $_state, value, view, coordinates, PanelLaneAccessAttr{});
  }]>];
}
def Cpu_PanelSplat : Inst<"panel_splat", [Pure]> {
  let arguments = (ins AnyType:$scalar);
  let results = (outs AnyType:$result);
}
def Cpu_PanelScale : Inst<"panel_scale", [Pure, AllTypesMatch<["panel", "result"]>]> {
  let arguments = (ins AnyType:$scalar, AnyType:$panel);
  let results = (outs AnyType:$result);
}
def Cpu_PanelMultiply : Inst<"panel_multiply", [Pure, AllTypesMatch<["lhs", "result"]>]> {
  let arguments = (ins AnyType:$lhs, AnyType:$rhs);
  let results = (outs AnyType:$result);
}
def Cpu_PanelWrite : Inst<"panel_write"> {
  let arguments = (ins AnyType:$view, AnyType:$value, Variadic<Index>:$coordinates,
                       OptionalAttr<Cpu_PanelLaneAccess>:$lanes);
  let builders = [OpBuilder<(ins "::mlir::Value":$view, "::mlir::Value":$value,
                               "::mlir::ValueRange":$coordinates), [{
    build($_builder, $_state, view, value, coordinates, PanelLaneAccessAttr{});
  }]>];
}
def Cpu_PanelEncoding : AttrDef<Cpu_Dialect, "PanelEncoding"> {
  let mnemonic = "panel_encoding";
  let parameters = (ins "::mlir::DenseI64ArrayAttr":$axes, "bool":$slice);
  let assemblyFormat = "`<` struct(params) `>`";
}
def Cpu_PanelSlice : Inst<"panel_slice", [Pure]> {
  let arguments = (ins AnyType:$view, Variadic<Index>:$coordinates);
  let results = (outs AnyType:$slice);
}
def Cpu_PanelAssume : Inst<"panel_assume"> {
  let arguments = (ins Index:$value, Index:$bound, BoolAttr:$upper);
}
def Cpu_PanelFullTile : Inst<"panel_full_tile", [SingleBlock]> {
  let arguments = (ins I64:$rows_val, I64:$cols_val, I64Attr:$rows,
                       I64Attr:$cols, BoolAttr:$check_cols);
  let regions = (region SizedRegion<1>:$body);
}
def Cpu_PanelTailLoop : Inst<"panel_tail_loop", [SingleBlock]> {
  let arguments = (ins Index:$init, Index:$bound, Index:$step, BoolAttr:$check_step);
  let regions = (region SizedRegion<1>:$body);
}
def Cpu_PanelAccumulatorBuffer : Inst<"panel_accumulator_buffer"> {
  let arguments = (ins TypeAttr:$dtype, I64Attr:$count, I64Attr:$alignment);
  let results = (outs Index:$buffer);
}
def Cpu_PanelAccumulatorInit : Inst<"panel_accumulator_init"> {
  let arguments = (ins Optional<AnyFixedVectorOfNonZeroRank>:$init, I64Attr:$width);
  let results = (outs AnyFixedVectorOfNonZeroRank:$value);
}
def Cpu_PanelAccumulatorRead : Inst<"panel_accumulator_read", [Pure]> {
  let arguments = (ins AnyFixedVectorOfNonZeroRank:$accumulator);
  let results = (outs AnyFixedVectorOfNonZeroRank:$value);
}
def Cpu_PanelAccumulatorUpdate : Inst<"panel_accumulator_update", [Pure]> {
  let arguments = (ins AnyFixedVectorOfNonZeroRank:$accumulator, AnyFixedVectorOfNonZeroRank:$value);
  let results = (outs AnyFixedVectorOfNonZeroRank:$next);
}
def Cpu_PanelLoadDot4Lhs : Inst<"panel_load_dot4_lhs"> {
  let arguments = (ins AnyType:$view, Variadic<Index>:$coordinates,
                       Cpu_PanelLaneAccess:$lanes);
  let results = (outs AnyFixedVectorOfNonZeroRank:$value);
}
def Cpu_PanelLoadBitcast : Inst<"panel_load_bitcast"> {
  let arguments = (ins AnyType:$view, Variadic<Index>:$coordinates,
                       Cpu_PanelLaneAccess:$lanes, TypeAttr:$scalar_type);
  let results = (outs AnyFixedVectorOfNonZeroRank:$value);
}
def Cpu_PanelVectorCast : Inst<"panel_vector_cast", [Pure]> {
  let arguments = (ins AnyFixedVectorOfNonZeroRank:$input, I64Attr:$width, BoolAttr:$from_scalar);
  let results = (outs AnyFixedVectorOfNonZeroRank:$value);
}
def Cpu_PanelBroadcastLane : Inst<"panel_broadcast_lane", [Pure]> {
  let arguments = (ins AnyFixedVectorOfNonZeroRank:$input, I64Attr:$width, I64Attr:$lane);
  let results = (outs AnyFixedVectorOfNonZeroRank:$value);
}
def Cpu_PanelFma : Inst<"panel_fma", [Pure]> {
  let arguments = (ins AnyFixedVectorOfNonZeroRank:$acc, AnyFixedVectorOfNonZeroRank:$lhs, AnyFixedVectorOfNonZeroRank:$rhs,
                       BoolAttr:$is_int, DenseI64ArrayAttr:$lhs_strides,
                       DenseI64ArrayAttr:$rhs_strides);
  let results = (outs AnyFixedVectorOfNonZeroRank:$result);
}
def Cpu_PanelDot4 : Inst<"panel_dot4", [Pure]> {
  let arguments = (ins AnyFixedVectorOfNonZeroRank:$acc, AnyFixedVectorOfNonZeroRank:$lhs, AnyFixedVectorOfNonZeroRank:$rhs,
                       DenseI64ArrayAttr:$lhs_strides, StrAttr:$rhs_packing,
                       I64Attr:$rhs_panel_width, I64Attr:$k_extent);
  let results = (outs AnyFixedVectorOfNonZeroRank:$result);
}
def Cpu_PanelReturn : Inst<"panel_return"> {
  let arguments = (ins I32Attr:$code);
}
def Cpu_PanelContract : Inst<"panel_contract", [Pure]> {
  let summary = "Contract two resident panels under the selected engine contract";
  let arguments = (ins AnyType:$lhs, AnyType:$rhs,
                       DenseI64ArrayAttr:$reduction_axes,
                       TypeAttr:$accumulator_type, I32Attr:$engine,
                       FlatSymbolRefAttr:$implementation,
                       BoolAttr:$allow_subnormal_ftz);
  let results = (outs AnyType:$accumulator);
}
def Cpu_PanelBrgemm : Inst<"panel_brgemm"> {
  let arguments = (ins Index:$context, AnyType:$lhs, AnyType:$rhs,
                       AnyType:$output, Index:$scratch,
                       TypeAttr:$input_type, FlatSymbolRefAttr:$implementation,
                       BoolAttr:$allow_subnormal_ftz);
  let results = (outs I32:$status);
}
def Cpu_CheckPanelStatus : Inst<"check_panel_status"> {
  let arguments = (ins I32:$status);
}
def Cpu_BoundPanel : Inst<"bound_panel", [SingleBlock, IsolatedFromAbove]> {
  let regions = (region SizedRegion<1>:$body);
}
def Cpu_BoundPanelYield : Inst<"bound_panel_yield", [Pure, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$results);
}
def Cpu_MatrixExecutable : Inst<"matrix_executable", [SingleBlock]> {
  let arguments = (ins DenseI64ArrayAttr:$extents, DenseI64ArrayAttr:$tile,
                       FlatSymbolRefAttr:$implementation, I32Attr:$engine,
                       StrAttr:$denormal_mode, BoolAttr:$split_reduction,
                       BoolAttr:$rounds_bf16, BoolAttr:$uses_bf16_math,
                       BoolAttr:$uses_f16_math, BoolAttr:$uses_mx8_math,
                       BoolAttr:$uses_u16_pack_transpose,
                       OptionalAttr<UnitAttr>:$uses_minimumf,
                       OptionalAttr<ArrayAttr>:$quant_formats);
  let regions = (region SizedRegion<1>:$slots, SizedRegion<1>:$panel,
                       SizedRegion<1>:$host);
  let hasVerifier = 1;
}
def Cpu_PanelInvoke : Inst<"panel_invoke"> {
  let arguments = (ins Variadic<AnyType>:$arguments, I64Attr:$arity,
                       DenseI64ArrayAttr:$strides, BoolAttr:$uses_brgemm,
                       BoolAttr:$has_external_accumulator);
}
def Cpu_BrgemmPlan : Inst<"brgemm_plan", [SingleBlock, IsolatedFromAbove]> {
  let regions = (region SizedRegion<1>:$body);
}
def Cpu_BrgemmPlanDecl : Inst<"brgemm_plan_decl"> {
  let arguments = (ins BoolAttr:$split_reduction);
}
def Cpu_BrgemmMarkRows : Inst<"brgemm_mark_rows"> {
  let arguments = (ins Index:$rows);
}
def Cpu_BrgemmLookup : Inst<"brgemm_lookup"> {
  let arguments = (ins Index:$rows, Index:$column_class, Index:$columns,
                       Index:$depth, Variadic<Index>:$cleanup,
                       TypeAttr:$input_type, I64Attr:$lhs_stride,
                       I64Attr:$rhs_stride, DenseI64ArrayAttr:$cleanup_slots,
                       I32Attr:$segment, BoolAttr:$accumulate);
}
def Cpu_BrgemmSelect : Inst<"brgemm_select"> {
  let arguments = (ins Index:$rows, Index:$columns, Optional<Index>:$reduction_offset,
                       BoolAttr:$enter_once);
  let results = (outs Index:$context_slot);
}
def Cpu_BrgemmScratchAcquire : Inst<"brgemm_scratch_acquire"> {
  let arguments = (ins I64Attr:$stack_bytes, I64Attr:$alignment);
  let results = (outs Index:$scratch);
}
def Cpu_BrgemmScratchRelease : Inst<"brgemm_scratch_release"> {
  let arguments = (ins Index:$scratch, I64Attr:$stack_bytes);
}
def Cpu_BrgemmContextBegin : Inst<"brgemm_context_begin">;
def Cpu_BrgemmContextEnd : Inst<"brgemm_context_end">;
def Cpu_BrgemmAccumulate : Inst<"brgemm_accumulate"> {
  let arguments = (ins Index:$handle, Index:$lhs, Index:$rhs, Index:$output,
                       Index:$scratch);
}
def Cpu_ReleaseBuffer : Inst<"release_buffer"> {
  let arguments = (ins AnyTypeOf<[AnyMemRef, Index]>:$buffer, StrAttr:$placement,
                       OptionalAttr<I64Attr>:$workspace_slot);
}
def Cpu_LocalBuffer : Inst<"local_buffer"> {
  let arguments=(ins I64Attr:$elements, TypeAttr:$element_type, StrAttr:$role);
  let results=(outs AnyMemRef:$buffer);
}
def Cpu_OwnerLane : Inst<"owner_lane", [Pure]> {
  let summary = "Position of this owner within the scheduled group";
  let results = (outs Index:$lane);
}
def Cpu_BufferLoad : Inst<"buffer_load"> {
  let arguments=(ins AnyMemRef:$buffer, Variadic<Index>:$indices);
  let results=(outs AnyType:$value);
}
def Cpu_BufferStore : Inst<"buffer_store"> {
  let arguments=(ins AnyType:$value, AnyMemRef:$buffer, Variadic<Index>:$indices);
}
