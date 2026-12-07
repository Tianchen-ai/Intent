include "mlir/IR/OpBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/InferIntRangeInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def BangcSrc_Dialect : Dialect {
  let name = "bangc_src";
  let cppNamespace = "::intentdsl::bangc_src";
  let useDefaultAttributePrinterParser = 1;
}

class BangcEnum<string name, string summary, list<I32EnumAttrCase> cases>
    : I32EnumAttr<name, summary, cases> {
  let cppNamespace = "::intentdsl::bangc_src";
  let genSpecializedAttr = 0;
}

def VecAdd : I32EnumAttrCase<"Add", 0, "add">;
def VecSub : I32EnumAttrCase<"Sub", 1, "sub">;
def VecMul : I32EnumAttrCase<"Mul", 2, "mul">;
def VecAnd : I32EnumAttrCase<"And", 3, "and">;
def VecOr : I32EnumAttrCase<"Or", 4, "or">;
def VecXor : I32EnumAttrCase<"Xor", 5, "xor">;
def VecBitAnd : I32EnumAttrCase<"BitAnd", 6, "band">;
def VecBitOr : I32EnumAttrCase<"BitOr", 7, "bor">;
def VecBitXor : I32EnumAttrCase<"BitXor", 8, "bxor">;
def VecEq : I32EnumAttrCase<"Eq", 9, "eq">;
def VecNe : I32EnumAttrCase<"Ne", 10, "ne">;
def VecLt : I32EnumAttrCase<"Lt", 11, "lt">;
def VecLe : I32EnumAttrCase<"Le", 12, "le">;
def VecGt : I32EnumAttrCase<"Gt", 13, "gt">;
def VecGe : I32EnumAttrCase<"Ge", 14, "ge">;
def VecMax : I32EnumAttrCase<"Max", 15, "max">;
def VecMin : I32EnumAttrCase<"Min", 16, "min">;
def VecArithmeticShiftRight : I32EnumAttrCase<"ArithmeticShiftRight", 17, "ashr">;
def VecShiftLeft : I32EnumAttrCase<"ShiftLeft", 18, "shl">;

defvar VectorBinaryCases = [
  VecAdd, VecSub, VecMul, VecAnd, VecOr, VecXor, VecBitAnd, VecBitOr, VecBitXor,
  VecEq, VecNe, VecLt, VecLe, VecGt, VecGe, VecMax, VecMin
];
def VecBinaryOpcode : BangcEnum<"VecBinaryOpcode", "binary vector instruction",
                                VectorBinaryCases>;
def VecScalarOpcode : BangcEnum<"VecScalarOpcode", "vector-scalar instruction",
    !listconcat(VectorBinaryCases, [VecArithmeticShiftRight, VecShiftLeft])>;
def VecBinaryOpcodeAttr : EnumAttr<BangcSrc_Dialect, VecBinaryOpcode, "vec_binary_opcode">;
def VecScalarOpcodeAttr : EnumAttr<BangcSrc_Dialect, VecScalarOpcode, "vec_scalar_opcode">;

def VecCastI32ToU8 : I32EnumAttrCase<"I32ToU8", 0, "i32_to_u8">;
def VecCastI32ToF32 : I32EnumAttrCase<"I32ToF32", 1, "i32_to_f32">;
def VecCastF32ToF16IEEE : I32EnumAttrCase<"F32ToF16IEEE", 2, "f32_to_f16_ieee">;
def VecCastF32ToF16 : I32EnumAttrCase<"F32ToF16", 3, "f32_to_f16">;
def VecCastF16ToF32 : I32EnumAttrCase<"F16ToF32", 4, "f16_to_f32">;

def VecCastKind : BangcEnum<"VecCastKind", "vector conversion instruction",
    [VecCastI32ToU8, VecCastI32ToF32, VecCastF32ToF16IEEE, VecCastF32ToF16, VecCastF16ToF32]>;
def VecCastKindAttr : EnumAttr<BangcSrc_Dialect, VecCastKind, "vec_cast_kind">;

def ErfcOp : Op<BangcSrc_Dialect, "erfc", [Pure]> {
  let arguments = (ins TypeOrContainer<F32, "f32 scalar or tile">:$input);
  let results = (outs TypeOrContainer<F32, "f32 scalar or tile">:$result);
}
class BangcOp<string mnemonic, list<Trait> traits = []>
    : Op<BangcSrc_Dialect, mnemonic, traits>;

def RowProgramOp : BangcOp<"row_program", [NoTerminator]> {
  let arguments = (ins I64Attr:$batch, I64Attr:$depth);
  let regions = (region AnyRegion:$sources, AnyRegion:$device, AnyRegion:$host);
}

def MatrixProgramOp : BangcOp<"matrix_program", [NoTerminator]> {
  let arguments = (ins I64Attr:$tile_m, I64Attr:$tile_n, I64Attr:$tile_k);
  let regions = (region AnyRegion:$sources, AnyRegion:$device, AnyRegion:$host);
}

def OrderedProgramOp : BangcOp<"ordered_program", [NoTerminator]> {
  let arguments = (ins I64Attr:$owner_tile, I64Attr:$owners,
                       I64Attr:$participants, I64Attr:$owner_bytes);
  let regions = (region AnyRegion:$sources, AnyRegion:$device, AnyRegion:$host);
}

def NramBufferOp : BangcOp<"nram_buffer",
                           [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins I64Attr:$elements);
  let results = (outs AnyMemRef:$buffer);
}

def WramBufferOp : BangcOp<"wram_buffer",
                           [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins I64Attr:$elements);
  let results = (outs AnyMemRef:$buffer);
}

def SramBufferOp : BangcOp<"sram_buffer",
                           [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins I64Attr:$elements);
  let results = (outs AnyMemRef:$buffer);
}

def IsMpuOp : BangcOp<"is_mpu", [Pure]> {
  let results = (outs I1:$flag);
}

def WramConvOp : BangcOp<"wram_conv",
                         [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Variadic<AnyType>:$inputs, I64Attr:$bm, I64Attr:$bn,
                       I64Attr:$bk, StrAttr:$mode);
}

// Compute one bank of a contraction. The schedule supplies both the NRAM
// panel and its staged WRAM view. The NRAM operands also define the scalar
// implementation.
def PanelContractOp : BangcOp<"panel_contract"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$output,
                       Arg<AnyMemRef, "", [MemRead]>:$lhs,
                       Arg<AnyMemRef, "", [MemRead]>:$rhs,
                       Arg<AnyMemRef, "", [MemRead]>:$filter,
                       I64Attr:$rows, I64Attr:$columns, I64Attr:$depth,
                       BoolAttr:$accumulate, UnitAttr:$guarded);
  let hasVerifier = 1;
}

// Fold each row's nonempty live prefix into output. With no initial value,
// the first element is the seed and the combiner can be reassociated.
def PanelReduceOp : BangcOp<"panel_reduce", [SingleBlock, NoTerminator]> {
  let arguments = (ins Arg<AnyMemRef, "", [MemWrite]>:$output,
                       Arg<AnyMemRef, "", [MemWrite]>:$scratch,
                       Arg<AnyMemRef, "", [MemRead]>:$input,
                       I64:$rows, I64:$pitch, I64:$live, Optional<F32>:$initial);
  let regions = (region AnyRegion:$combine);
  let hasVerifier = 1;
}

// Fold a local expression over depth for each output cell. The body receives
// the row, column, depth coordinate, and current accumulator.
def PanelMemberFoldOp : BangcOp<"panel_member_fold",
                               [SingleBlock, RecursiveMemoryEffects]> {
  let arguments = (ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$output,
                       I64:$rows, I64:$pitch, I64:$columns, I64:$depth,
                       UnitAttr:$read_initial);
  let regions = (region AnyRegion:$term);
  let hasVerifier = 1;
}

def PanelValueOp : BangcOp<"panel_value",
                         [Pure, Terminator, HasParent<"PanelMemberFoldOp">]> {
  let arguments = (ins F32:$value);
}

def CycleMulOp : BangcOp<"cycle_mul",
                         [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$src, AnyMemRef:$cycle,
                       I64:$lanes, I64:$period);
}

def VecMinScalarOp : BangcOp<"vec_min_scalar",
                             [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$scratch, AnyMemRef:$src,
                       F32:$bound, I64:$live, I64:$lanes);
}

def Bf16PanelGuardOp : BangcOp<"bf16_panel_ok",
                               [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$panel, AnyMemRef:$mag_scratch,
                       AnyMemRef:$flag_scratch, I64:$elements, I64Attr:$scratch_elements);
  let results = (outs I1:$ok);
}

def Bf16IeeeDotOp : BangcOp<"bf16_ieee_dot",
                            [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$acc, AnyMemRef:$lhs, AnyMemRef:$rhs_t,
                       I64:$nr, I64:$nc, I64:$nk, I64:$bk, I64:$bn);
}

def Bf16AccNarrowOp : BangcOp<"bf16_acc_narrow",
                              [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$acc, I64:$elements,
                       I1:$strict);
}

def I32ToBf16Op : BangcOp<"i32_to_bf16", [Pure]> {
  let arguments = (ins I32:$value);
  let results = (outs BF16:$result);
}

def FromLeHalfOp : BangcOp<"from_le_half", [Pure]> {
  let arguments = (ins I32:$lo, I32:$hi);
  let results = (outs F32:$result);
}

def RuntimeSourceOp : BangcOp<"runtime_source"> {
  let arguments = (ins FlatSymbolRefAttr:$implementation);
}

def DeviceKernelOp : BangcOp<"device_kernel", [SingleBlock, NoTerminator]> {
  let arguments = (ins Variadic<AnyType>:$args, OptionalAttr<I64Attr>:$dispatch_span);
  let regions = (region AnyRegion:$body);
}

def HostEnqueueOp : BangcOp<"host_enqueue"> {
  let arguments = (ins Variadic<AnyType>:$args,
                       OptionalAttr<StrAttr>:$func_type, OptionalAttr<I64Attr>:$dispatch_span);
}

def NramAllocOp : BangcOp<"nram_alloc",
                          [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let results = (outs AnyMemRef:$storage);
}

def NramPtrOp : BangcOp<"nram_ptr", [Pure]> {
  let arguments = (ins AnyMemRef:$storage, I64:$byte_offset);
  let results = (outs AnyMemRef:$ptr);
}

def AddressOp : BangcOp<"address", [Pure, AttrSizedOperandSegments]> {
  let arguments = (ins AnyMemRef:$base, Variadic<I64>:$coords,
                       Variadic<I64>:$strides, I32Attr:$index_bits);
  let results = (outs AnyMemRef:$ptr);
}

def DimOp : BangcOp<"dim", [Pure]> {
  let arguments = (ins AnyMemRef:$view, I64Attr:$axis);
  let results = (outs I64:$extent);
}

def StrideOp : BangcOp<"stride", [Pure]> {
  let arguments = (ins AnyMemRef:$view, I64Attr:$axis);
  let results = (outs I64:$step);
}

def SymbolOp : BangcOp<"symbol",
                       [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface,
                                                        ["inferResultRanges"]>]> {
  let arguments = (ins StrAttr:$name);
  let results = (outs I64:$value);
}

def LocalVarOp : BangcOp<"local_var",
                         [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins OptionalAttr<I64Attr>:$elements,
                       OptionalAttr<StrAttr>:$extent_symbol);
  let results = (outs AnyMemRef:$slot);
}

def MomentArrayOp : BangcOp<"moment_array",
                            [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins StrAttr:$extent_symbol);
  let results = (outs AnyTuple:$array);
}

def MomentGetOp : BangcOp<"moment_get",
                          [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyTuple:$array, I64:$index);
  let results = (outs AnyTuple:$moment);
}

def MomentSetOp : BangcOp<"moment_set",
                          [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyTuple:$array, I64:$index, AnyTuple:$moment);
}

def SummaryZeroOp : BangcOp<"summary_zero", [Pure]> {
  let results = (outs AnyTuple:$moment);
}

def SummaryReduceOp : BangcOp<"summary_reduce",
                              [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$input, AnyMemRef:$scratch, I64:$live);
  let results = (outs AnyTuple:$moment);
}

def SummaryMergeOp : BangcOp<"summary_merge", [Pure]> {
  let arguments = (ins AnyTuple:$lhs, AnyTuple:$rhs);
  let results = (outs AnyTuple:$moment);
}

def SummaryFieldOp : BangcOp<"summary_field", [Pure]> {
  let arguments = (ins AnyTuple:$moment, I64Attr:$position);
  let results = (outs AnyType:$value);
}

def Memcpy1DOp : BangcOp<"memcpy_1d",
                         [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$src, I64:$elements,
                       StrAttr:$direction, BoolAttr:$async);
}

def Memcpy2DOp : BangcOp<"memcpy_2d",
                         [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$src, I64:$width,
                       I64:$dst_stride, I64:$src_stride, I64:$seg_num,
                       StrAttr:$direction, BoolAttr:$async);
}

def LoadScalarOp : BangcOp<"load_scalar",
                           [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$ptr, I64:$index);
  let results = (outs AnyType:$value);
}

def StoreScalarOp : BangcOp<"store_scalar",
                            [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$ptr, I64:$index, AnyType:$value);
}

def SyncOp : BangcOp<"sync",
                     [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins StrAttr:$domain);
}

def FillOp : BangcOp<"fill",
                     [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, I64:$lanes, AnyType:$value);
}

def KeyHistogramOp : BangcOp<"key_histogram", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$samples, AnyMemRef:$narrow, AnyMemRef:$filters, AnyMemRef:$axis, I64:$count, I64:$bins);
}
def ScalarAtomicOp : BangcOp<"scalar_atomic"> {
  let arguments=(ins Arg<AnyMemRef,"",[MemRead,MemWrite]>:$address,Variadic<I32>:$data,StrAttr:$kind);
  let results=(outs I32:$old);
}
def AtomicAddOp : BangcOp<"atomic_add",
                          [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$old_nram, AnyMemRef:$global_addr,
                       AnyMemRef:$delta_nram, I64:$lanes);
}

def VecBinaryOp : BangcOp<"vec_binary",
                          [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$lhs, AnyMemRef:$rhs,
                       I64:$lanes, VecBinaryOpcodeAttr:$op);
}

def VecScalarOp : BangcOp<"vec_scalar",
                          [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$src, AnyType:$scalar,
                       I64:$lanes, VecScalarOpcodeAttr:$op);
}

def VecHalfRnOp : BangcOp<"vec_half_rn"> {
  let arguments = (ins Arg<AnyMemRef,"",[MemWrite]>:$dst, Arg<AnyMemRef,"",[MemRead]>:$src, I64:$lanes);
}

// A single scalar operation over a strip. A memref input supplies one value
// per lane, a scalar input is broadcast. The region arguments have the
// original scalar types and its sole operation produces the stored value.
def LocalApplyOp : BangcOp<"local_apply",
                          [AttrSizedOperandSegments, SingleBlock, NoTerminator]> {
  let arguments = (ins AnyMemRef:$output, I64:$lanes, I64:$live, UnitAttr:$full,
                       OptionalAttr<DenseI64ArrayAttr>:$indexed_inputs,
                       OptionalAttr<DenseI64ArrayAttr>:$input_divisors,
                       Optional<AnyMemRef>:$scratch, Variadic<AnyType>:$inputs);
  let regions = (region AnyRegion:$body);
  let hasVerifier = 1;
}

def VecCastOp : BangcOp<"vec_cast",
                        [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$src, I64:$lanes,
                       VecCastKindAttr:$kind);
}

def MaskZeroB16Op : BangcOp<"mask_zero_b16", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$scratch, AnyMemRef:$mask, AnyMemRef:$value, I64:$lanes);
}

def PositiveHalfOrNanOp : BangcOp<"positive_half_or_nan",
                                  [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$src, I64:$lanes);
}

def ScalarMathOp : BangcOp<"scalar_math", [Pure]> {
  let arguments = (ins Variadic<AnyType>:$inputs, StrAttr:$op);
  let results = (outs AnyType:$result);
}

def RowReduceOp : BangcOp<"row_reduce",
                          [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$out, AnyMemRef:$scratch, AnyMemRef:$input,
                       I64:$members, I64:$pitch, I64:$live, StrAttr:$algebra,
                       DefaultValuedStrAttr<StrAttr, "full">:$mode);
}

def RowExpOp : BangcOp<"row_exp",
                       [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$out, AnyMemRef:$scratch, AnyMemRef:$input,
                       I64:$active, I64:$lanes);
}

def RowExp2Op : BangcOp<"row_exp2",
                        [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$out, AnyMemRef:$scratch, AnyMemRef:$input,
                       I64:$active, I64:$lanes);
}

def RowExpAfnOp : BangcOp<"row_exp_afn",
                          [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$out, AnyMemRef:$scratch, AnyMemRef:$input,
                       I64:$active, I64:$lanes);
}

def RowExp2AfnOp : BangcOp<"row_exp2_afn",
                           [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$out, AnyMemRef:$scratch, AnyMemRef:$input,
                       I64:$active, I64:$lanes);
}

def RowLogOp : BangcOp<"row_log",
                       [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$out, AnyMemRef:$scratch, AnyMemRef:$input,
                       I64:$active, I64:$lanes);
}

def VecCmpMaskOp : BangcOp<"vec_cmpf_mask",
                           [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$mask_out, AnyMemRef:$scratch, AnyMemRef:$lhs,
                       AnyType:$rhs, I64:$lanes, I32Attr:$pred_code,
                       BoolAttr:$rhs_is_vec);
}

def VecBitSelectOp : BangcOp<"vec_bitselect",
                             [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$scratch, AnyMemRef:$mask,
                       AnyType:$true_val, AnyType:$false_val, I64:$lanes,
                       StrAttr:$mode);
}

def QuantInitLutOp : BangcOp<"quant_init_lut",
                             [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$lut, I32:$value_code, I32:$pack_bits,
                       I32:$zero_bias, I32:$s0, I32:$s1);
}

def QuantE8m0GuardOp : BangcOp<"quant_e8m0_ok",
                               [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$sa, I64:$na, AnyMemRef:$sb, I64:$nb,
                       AnyMemRef:$scratch, I32:$min_exp, I32:$max_exp);
  let results = (outs I1:$ok);
}

def QuantDecodeBlockScaledOp
    : BangcOp<"quant_decode_block_scaled",
              [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$raw, AnyMemRef:$scales,
                       AnyMemRef:$lut, AnyMemRef:$idx_scratch,
                       AnyMemRef:$scale_scratch, AnyMemRef:$tr_scratch,
                       I64:$active_rows, I64:$padded_rows,
                       I64:$groups_per_panel, I64:$block_elems,
                       I32:$scale_bias, I32:$col_major);
}

def Reduce32SumOp : BangcOp<"reduce32_sum",
                            [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$buffer);
  let results = (outs F32:$sum);
}

def SumpoolOp : BangcOp<"sumpool",
                        [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$src, I64:$channel,
                       I64:$height);
}

def TileTransposeOp : BangcOp<"tile_transpose",
                              [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$src, I64:$rows, I64:$cols);
}

def Bf16TileOp : BangcOp<"bf16_tile",
                         [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Variadic<AnyMemRef>:$buffers, I64:$live, I64:$lanes,
                       StrAttr:$mode);
}

def Bf16ProductOp : BangcOp<"bf16_product",
                            [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$lhs, AnyMemRef:$rhs,
                       AnyMemRef:$scratch, I64:$live, I64:$lanes);
}

def VecSqrtOp : BangcOp<"vec_sqrt", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$src, I64:$lanes);
}

def VecDivApproxOp : BangcOp<"vec_div_approx", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyType:$lhs, AnyType:$rhs, AnyMemRef:$scratch, I64:$lanes);
}

def VecSqrtRnOp : BangcOp<"vec_sqrt_rn",
                          [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$src, AnyMemRef:$scratch,
                       I64:$live, I64:$lanes);
}

def VecGuardedDivOp : BangcOp<"vec_guarded_div", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyType:$lhs, AnyType:$rhs, AnyMemRef:$scratch,
                       I64:$live, I64:$lanes);
}

def VecDivRnOp : BangcOp<"vec_div_rn",
                         [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyType:$lhs, AnyType:$rhs, AnyMemRef:$scratch,
                       I64:$live, I64:$lanes, StrAttr:$mode);
}

def DivRnOp : BangcOp<"div_rn", [Pure]> {
  let arguments = (ins F32:$lhs, F32:$rhs);
  let results = (outs F32:$result);
}

def Bf16ScalarOp : BangcOp<"bf16_scalar", [Pure]> {
  let arguments = (ins Variadic<AnyType>:$inputs, StrAttr:$mode);
  let results = (outs AnyType:$result);
}

def SegmentProductOp : BangcOp<"segment_product",[DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments=(ins AnyMemRef:$dst,AnyMemRef:$offsets,AnyMemRef:$weights,AnyMemRef:$indices,AnyMemRef:$table,
                     AnyMemRef:$row_offsets,AnyMemRef:$scratch,I64:$n,I64:$span,I64:$tableLength);
}
def ReserveTicketsOp : BangcOp<"reserve_tickets", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments=(ins AnyMemRef:$counter, AnyMemRef:$keys, AnyMemRef:$counts, AnyMemRef:$bases, AnyMemRef:$tickets,
                     I64:$rows,I64:$cols,I64:$pitch,I64:$bins,I1:$replay);
}
def MemberRampOp : BangcOp<"member_ramp",[DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments=(ins AnyMemRef:$dst,I64:$first,I64:$live);
}
def StableFilterOp : BangcOp<"stable_filter", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments=(ins AnyMemRef:$dst, AnyMemRef:$src, AnyMemRef:$mask, AnyMemRef:$scratch,I64:$live);
  let results=(outs I32:$count);
}
def FinitePanelOp : BangcOp<"finite_panel", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments=(ins AnyMemRef:$src, AnyMemRef:$scratch, I64:$elements, I32:$exp);
  let results=(outs I1:$ok);
}
def OrderedSelectOp : BangcOp<"ordered_select", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments=(ins AnyMemRef:$values, AnyMemRef:$indices, AnyMemRef:$src, AnyMemRef:$scratch, I64:$n, I64:$k, I64:$width);
}
def ScanSumOp : BangcOp<"scan_sum",
                        [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$src, AnyMemRef:$scratch,
                       I64:$lanes, I64:$live);
}

def PhiloxUniformOp : BangcOp<"philox_uniform",
                              [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$scratch, AnyInteger:$seed,
                       I64:$base_index, I64:$live);
}

def PhiloxAtOp : BangcOp<"philox_at", [Pure]> {
  let arguments = (ins AnyInteger:$seed, AnyInteger:$index);
  let results = (outs F32:$value);
}

def CnnlMatmulOp : BangcOp<"cnnl_matmul",
                           [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Variadic<AnyType>:$args,
                       I64Attr:$lhs_slot, I64Attr:$rhs_slot, I64Attr:$dst_slot,
                       I64Attr:$batch, I64Attr:$m, I64Attr:$n, I64Attr:$k,
                       I32Attr:$trans_a, I32Attr:$trans_b,
                       I64Attr:$lhs_batch_stride, I64Attr:$rhs_batch_stride,
                       I64Attr:$dst_batch_stride,
                       I32Attr:$in_dtype, I32Attr:$out_dtype);
}

def LibraryEntryOp : BangcOp<"library_entry", [SingleBlock, NoTerminator, RecursiveMemoryEffects]> {
  let arguments = (ins Variadic<AnyType>:$args, StrAttr:$kind);
  let regions = (region AnyRegion:$body);
}
def CnnlRowOp : BangcOp<"cnnl_row_op",
                        [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Variadic<AnyType>:$args, StrAttr:$kind,
                       I32Attr:$dtype_code, I32Attr:$elem_bytes);
}
