include "mlir/IR/OpBase.td"
include "intentdsl/levels/structured/shared/ir/OwnerChoice.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
def Cpu_Dialect : Dialect {
  let name = "cpu";
  let dependentDialects = ["::mlir::bufferization::BufferizationDialect", "::mlir::tensor::TensorDialect",
                           "::mlir::linalg::LinalgDialect", "::mlir::affine::AffineDialect",
                           "::mlir::LLVM::LLVMDialect", "::mlir::emitc::EmitCDialect"];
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
  let arguments = (ins Arg<AnyMemRef, "packed input", [MemRead]>:$view,
                       OptionalAttr<I64Attr>:$magnitude_limit);
  let results = (outs I1:$finite);
}
def CPU_LaneVectorOp : Inst<"lane_vector", [Pure]> {
  let arguments = (ins AnyFixedVectorOfNonZeroRank:$input,
                       AnyMemRef:$shapeView, I64Attr:$axis);
  let results = (outs AnyRankedTensor:$values);
  let hasVerifier = 1;
}
def PanelProgram : Op<Cpu_Dialect, "panel_program", [SingleBlock, RecursiveMemoryEffects]> {
  let description = [{Groups author matrix domains before the CPU engine and its panel layout are selected.}];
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
  let description = [{Selects and binds the storage and preparation regions required by the chosen matrix engine.}];
  let arguments=(ins Variadic<AnyMemRef>:$operands, StrAttr:$kind,
                     OptionalAttr<I64Attr>:$host_region);
  let results=(outs Index:$completion);
  let regions=(region VariadicRegion<AnyRegion>:$map);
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
def Cpu_HostContinueIf : Inst<"host_continue_if"> {
  let arguments = (ins I1:$condition);
}
def Cpu_PanelWorkspaceAcquire : Inst<"panel_workspace_acquire"> {
  let description = [{The host runtime leases a numbered workspace per call or
    per worker. If allocation fails it releases the earlier leases in cleanup order.}];
  let arguments = (ins Index:$count, Variadic<AnyTypeOf<[AnyMemRef, Index]>>:$cleanup, TypeAttr:$element,
                       I64Attr:$slot, StrAttr:$placement, I64Attr:$element_bytes,
                       OptionalAttr<I64Attr>:$static_count,
                       OptionalAttr<DenseI64ArrayAttr>:$cleanup_slots);
  let results = (outs AnyMemRef:$pointer);
}
def Cpu_HostSchedule : Inst<"host_schedule", [SingleBlock, IsolatedFromAbove]> {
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
  let description = [{Packs the native VNNI group and accumulates the corresponding column correction.}];
  let arguments = (ins AnyType:$destination, AnyType:$source,
                       AnyType:$correction, Index:$column,
                       DenseI64ArrayAttr:$strides);
}
def Cpu_PanelEncoding : AttrDef<Cpu_Dialect, "PanelEncoding"> {
  let description = [{Preserves the logical owner axes of dynamic row and column values across tensor operations.}];
  let mnemonic = "panel_encoding";
  let parameters = (ins "::mlir::DenseI64ArrayAttr":$axes);
  let assemblyFormat = "`<` struct(params) `>`";
}
def Cpu_PanelDot4 : Inst<"panel_dot4", [Pure]> {
  let description = [{The VNNI engine consumes unsigned shifted LHS bytes and signed
    packed RHS groups of four with the plan's column-sum correction.}];
  let arguments = (ins AnyFixedVectorOfNonZeroRank:$acc, AnyFixedVectorOfNonZeroRank:$lhs, AnyFixedVectorOfNonZeroRank:$rhs,
                       DenseI64ArrayAttr:$lhs_strides, StrAttr:$rhs_packing,
                       I64Attr:$rhs_panel_width, I64Attr:$k_extent);
  let results = (outs AnyFixedVectorOfNonZeroRank:$result);
}
def Cpu_PanelContract : Inst<"panel_contract", [Pure]> {
  let description = [{The selected engine consumes the full reduction axes
    of both resident panels, including packed axes and its FTZ contract.}];
  let arguments = (ins AnyType:$lhs, AnyType:$rhs,
                       DenseI64ArrayAttr:$reduction_axes,
                       TypeAttr:$accumulator_type, I32Attr:$engine,
                       FlatSymbolRefAttr:$implementation,
                       BoolAttr:$allow_subnormal_ftz);
  let results = (outs AnyType:$accumulator);
}
def Cpu_PanelBrgemm : Inst<"panel_brgemm"> {
  let description = [{The prepared oneDNN handle owns the entire reduction.
    The caller supplies one M/N tile, scratch storage, and receives the runtime status.}];
  let arguments = (ins Index:$context, AnyType:$lhs, AnyType:$rhs,
                       AnyType:$output, Index:$scratch,
                       TypeAttr:$input_type, FlatSymbolRefAttr:$implementation,
                       BoolAttr:$allow_subnormal_ftz);
  let results = (outs I32:$status);
}
def Cpu_CheckPanelStatus : Inst<"check_panel_status"> {
  let description = [{Propagates a failed runtime engine status through the synchronous panel ABI.}];
  let arguments = (ins I32:$status);
}
def Cpu_BoundPanel : Inst<"bound_panel", [SingleBlock, IsolatedFromAbove]> {
  let description = [{Binds engine parameters and logical axes for the separately compiled panel entry point.}];
  let arguments = (ins ArrayAttr:$axes);
  let regions = (region SizedRegion<1>:$body);
}
def Cpu_MatrixExecutable : Inst<"matrix_executable", [SingleBlock]> {
  let arguments = (ins DenseI64ArrayAttr:$extents, DenseI64ArrayAttr:$tile,
                       FlatSymbolRefAttr:$implementation, I32Attr:$engine,
                       ArrayAttr:$axes, StrAttr:$denormal_mode,
                       BoolAttr:$rounds_bf16, BoolAttr:$uses_bf16_math,
                       BoolAttr:$uses_f16_math, BoolAttr:$uses_mx8_math,
                       BoolAttr:$uses_u16_pack_transpose,
                       OptionalAttr<UnitAttr>:$uses_minimumf,
                       OptionalAttr<ArrayAttr>:$quant_formats);
  let regions = (region SizedRegion<1>:$panel,
                       SizedRegion<1>:$host);
  let hasVerifier = 1;
}
def Cpu_PanelInvoke : Inst<"panel_invoke"> {
  let description = [{Invokes the selected compiled panel entry with its parameter layout and optional engine context.}];
  let arguments = (ins Variadic<AnyType>:$arguments, I64Attr:$arity,
                       DenseI64ArrayAttr:$strides, BoolAttr:$uses_brgemm);
}
def Cpu_BrgemmPlanDecl : Inst<"brgemm_plan_decl"> {
  let description = [{Owns the per-call oneDNN handle table for live tile shapes.}];
}
def Cpu_BrgemmMarkRows : Inst<"brgemm_mark_rows"> {
  let description = [{Records which row tails occur in this invocation before preparing kernels.}];
  let arguments = (ins Index:$rows);
}
def Cpu_BrgemmLookup : Inst<"brgemm_lookup"> {
  let description = [{Binds a oneDNN kernel and scratch requirement for a live shape.
    The RHS stride counts logical columns in one independently packed panel.}];
  let arguments = (ins Index:$rows, Index:$column_class, Index:$columns,
                       Index:$depth, Variadic<AnyTypeOf<[AnyMemRef, Index]>>:$cleanup,
                       TypeAttr:$input_type, I64Attr:$lhs_stride,
                       I64Attr:$rhs_stride, DenseI64ArrayAttr:$cleanup_slots);
}
def Cpu_BrgemmSelect : Inst<"brgemm_select"> {
  let description = [{Selects the prepared handle and activates its worker-local hardware context.}];
  let arguments = (ins Index:$rows, Index:$columns,
                       BoolAttr:$enter_once);
  let results = (outs Index:$context_slot);
}
def Cpu_BrgemmScratchAcquire : Inst<"brgemm_scratch_acquire"> {
  let description = [{Leases one aligned scratchpad per worker sized by the prepared kernels.}];
  let arguments = (ins I64Attr:$stack_bytes, I64Attr:$alignment);
  let results = (outs Index:$scratch);
}
def Cpu_BrgemmScratchRelease : Inst<"brgemm_scratch_release"> {
  let description = [{Returns scratch storage owned by the worker's oneDNN plan.}];
  let arguments = (ins Index:$scratch, I64Attr:$stack_bytes);
}
def Cpu_BrgemmContextBegin : Inst<"brgemm_context_begin"> {
  let description = [{Begins tracking the worker's active oneDNN hardware configuration.}];
}
def Cpu_BrgemmContextEnd : Inst<"brgemm_context_end"> {
  let description = [{Releases the worker's active oneDNN hardware configuration.}];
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
