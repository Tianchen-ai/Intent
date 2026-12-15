include "mlir/IR/OpBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/InferIntRangeInterface.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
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

defvar VectorBinaryCases = [
  VecAdd, VecSub, VecMul, VecAnd, VecOr, VecXor, VecBitAnd, VecBitOr, VecBitXor,
  VecEq, VecNe, VecLt, VecLe, VecGt, VecGe, VecMax, VecMin
];
def VecBinaryOpcode : BangcEnum<"VecBinaryOpcode", "binary vector instruction",
                                VectorBinaryCases>;
def VecScalarOpcode : BangcEnum<"VecScalarOpcode", "vector-scalar instruction",
    [VecAdd, VecMul, VecAnd, VecOr, VecXor, VecBitAnd, VecBitOr, VecBitXor,
     VecEq, VecNe, VecLt, VecLe, VecGt, VecGe, VecMax, VecMin]>;
def VecBinaryOpcodeAttr : EnumAttr<BangcSrc_Dialect, VecBinaryOpcode, "vec_binary_opcode">;
def VecScalarOpcodeAttr : EnumAttr<BangcSrc_Dialect, VecScalarOpcode, "vec_scalar_opcode">;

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
  let arguments = (ins I64Attr:$elements, I64Attr:$alignment);
  let results = (outs AnyMemRef:$buffer);
}

def WramBufferOp : BangcOp<"wram_buffer",
                           [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins I64Attr:$elements, I64Attr:$alignment);
  let results = (outs AnyMemRef:$buffer);
}

def SramBufferOp : BangcOp<"sram_buffer",
                           [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins I64Attr:$elements, I64Attr:$alignment);
  let results = (outs AnyMemRef:$buffer);
}

def IsMpuOp : BangcOp<"is_mpu", [Pure]> {
  let results = (outs I1:$flag);
}

def WramConvOp : BangcOp<"wram_conv",
                         [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$acc, AnyMemRef:$lhs, AnyMemRef:$filter,
                       I1:$accumulate, I64Attr:$bm, I64Attr:$bn, I64Attr:$bk);
}

def WramConvI8Op : BangcOp<"wram_conv_i8", [MemoryEffectsOpInterface]> {
  let arguments = (ins Arg<AnyMemRef,"",[MemRead,MemWrite]>:$acc,
                       Arg<AnyMemRef,"",[MemWrite]>:$partial,
                       Arg<AnyMemRef,"",[MemRead]>:$lhs,
                       Arg<AnyMemRef,"",[MemRead]>:$filter,
                       I64Attr:$bm, I64Attr:$bn, I64Attr:$bk);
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

def BlockEnqueueOp : BangcOp<"block_enqueue"> {
  let arguments = (ins Variadic<AnyType>:$args);
}
def UnionEnqueueOp : BangcOp<"union_enqueue"> {
  let arguments = (ins Variadic<AnyType>:$args);
}
def ChunkedEnqueueOp : BangcOp<"chunked_enqueue"> {
  let arguments = (ins Variadic<AnyType>:$args, I64Attr:$dispatch_span);
}

def NramAllocOp : BangcOp<"nram_alloc",
                          [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins I64Attr:$alignment);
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
                       OptionalAttr<StrAttr>:$extent_symbol, I64Attr:$alignment);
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

def SummaryReduceFastOp : BangcOp<"summary_reduce_fast",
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

def FenceInstruction : BangcEnum<"FenceInstruction", "hardware barrier", [
  I32EnumAttrCase<"Io", 0, "__sync_io">,
  I32EnumAttrCase<"Compute", 1, "__sync_compute">,
  I32EnumAttrCase<"All", 2, "__sync">,
  I32EnumAttrCase<"DramToNram", 3, "__sync_copy_dram_to_nram">,
  I32EnumAttrCase<"SramToNram", 4, "__sync_copy_sram_to_nram">,
  I32EnumAttrCase<"SramToWram", 5, "__sync_copy_sram_to_wram">,
  I32EnumAttrCase<"Cluster", 6, "__sync_cluster">
]>;
def FenceInstructionAttr : EnumAttr<BangcSrc_Dialect, FenceInstruction, "fence_instruction">;

def SyncOp : BangcOp<"sync",
                     [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins FenceInstructionAttr:$instruction);
}

def FillOp : BangcOp<"fill",
                     [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, I64:$lanes, AnyType:$value);
}

def KeyHistogramOp : BangcOp<"key_histogram", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$samples, AnyMemRef:$narrow, AnyMemRef:$filters, AnyMemRef:$axis, I64:$count, I64:$bins);
}
def AtomicInstruction : BangcEnum<"AtomicInstruction", "CNCC atomic instruction", [
  I32EnumAttrCase<"Add", 0, "add">,
  I32EnumAttrCase<"Exchange", 1, "exch">,
  I32EnumAttrCase<"CompareExchange", 2, "cas">,
  I32EnumAttrCase<"And", 3, "and">,
  I32EnumAttrCase<"Or", 4, "or">,
  I32EnumAttrCase<"Xor", 5, "xor">,
  I32EnumAttrCase<"Min", 6, "min">,
  I32EnumAttrCase<"Max", 7, "max">
]>;
def AtomicInstructionAttr : EnumAttr<BangcSrc_Dialect, AtomicInstruction, "atomic_instruction">;

def ScalarAtomicOp : BangcOp<"scalar_atomic"> {
  let arguments=(ins Arg<AnyMemRef,"",[MemRead,MemWrite]>:$address,
                     Variadic<I32>:$data, AtomicInstructionAttr:$instruction);
  let results=(outs I32:$old);
}
def AtomicReadByAddOp : BangcOp<"atomic_read_by_add"> {
  let arguments = (ins Arg<AnyMemRef,"",[MemRead,MemWrite]>:$address);
  let results = (outs I32:$old);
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

class VectorScalarInstruction<string mnemonic>
    : BangcOp<mnemonic, [MemoryEffectsOpInterface]> {
  let arguments = (ins Arg<AnyMemRef,"",[MemWrite]>:$dst,
                       Arg<AnyMemRef,"",[MemRead]>:$src,
                       AnyType:$scalar, I64:$lanes);
}
def VecShiftRightArithmeticOp : VectorScalarInstruction<"vec_shift_right_arithmetic">;
def VecShiftRightArithmeticVecOp
    : BangcOp<"vec_shift_right_arithmetic_vec", [MemoryEffectsOpInterface]> {
  let arguments = (ins Arg<AnyMemRef,"",[MemWrite]>:$dst,
                       Arg<AnyMemRef,"",[MemRead]>:$lhs,
                       Arg<AnyMemRef,"",[MemRead]>:$rhs, I64:$lanes);
}
def VecAddNegatedScalarOp : VectorScalarInstruction<"vec_add_negated_scalar">;

def VecHalfRnOp : BangcOp<"vec_half_rn"> {
  let arguments = (ins Arg<AnyMemRef,"",[MemWrite]>:$dst, Arg<AnyMemRef,"",[MemRead]>:$src, I64:$lanes);
}

class VectorCast<string mnemonic> : BangcOp<mnemonic, [MemoryEffectsOpInterface]> {
  let arguments = (ins Arg<AnyMemRef,"",[MemWrite]>:$dst,
                       Arg<AnyMemRef,"",[MemRead]>:$src, I64:$lanes);
}
def VecI32ToF32Op : VectorCast<"vec_i32_to_f32">;
def VecF32ToF16RneOp : VectorCast<"vec_f32_to_f16_rne">;
def VecF32ToF16Op : VectorCast<"vec_f32_to_f16">;
def VecF16ToF32Op : VectorCast<"vec_f16_to_f32">;

def MaskZeroB16Op : BangcOp<"mask_zero_b16", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$scratch, AnyMemRef:$mask, AnyMemRef:$value, I64:$lanes);
}

def PositiveHalfOrNanOp : BangcOp<"positive_half_or_nan",
                                  [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$src, I64:$lanes);
}

class ScalarUnaryMath<string mnemonic>
    : BangcOp<mnemonic, [Pure, SameOperandsAndResultType]> {
  let arguments = (ins AnyFloat:$input);
  let results = (outs AnyFloat:$result);
}
def ScalarSqrtOp : ScalarUnaryMath<"scalar_sqrt">;
def ScalarRsqrtOp : ScalarUnaryMath<"scalar_rsqrt">;
def ScalarExpOp : ScalarUnaryMath<"scalar_exp">;
def ScalarExp2Op : ScalarUnaryMath<"scalar_exp2">;
def ScalarLogOp : ScalarUnaryMath<"scalar_log">;
def ScalarAbsOp : ScalarUnaryMath<"scalar_abs">;
def ScalarFloorOp : ScalarUnaryMath<"scalar_floor">;
def ScalarMinimumOp : BangcOp<"scalar_minimum", [Pure]> {
  let arguments = (ins F32:$lhs, F32:$rhs);
  let results = (outs F32:$result);
}

def RowReduction : BangcEnum<"RowReduction", "row reduction implementation", [
  I32EnumAttrCase<"Sum", 0, "group_sum">,
  I32EnumAttrCase<"MaxNum", 1, "group_max_num">
]>;
def RowReductionAttr : EnumAttr<BangcSrc_Dialect, RowReduction, "row_reduction">;

def RowReduceOp : BangcOp<"row_reduce",
                          [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$out, AnyMemRef:$scratch, AnyMemRef:$input,
                       I64:$members, I64:$pitch, I64:$live,
                       RowReductionAttr:$reduction);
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

def VectorOperands : BangcEnum<"VectorOperands", "vector or scalar operands", [
  I32EnumAttrCase<"VV", 0, "vv">,
  I32EnumAttrCase<"VS", 1, "vs">,
  I32EnumAttrCase<"SV", 2, "sv">,
  I32EnumAttrCase<"SS", 3, "ss">
]>;
def VectorOperandsAttr : EnumAttr<BangcSrc_Dialect, VectorOperands, "vector_operands">;

def VecBitSelectOp : BangcOp<"vec_bitselect",
                             [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$scratch, AnyMemRef:$mask,
                       AnyType:$true_val, AnyType:$false_val, I64:$lanes,
                       VectorOperandsAttr:$mode);
}

class Q8KEncode<string mnemonic> : BangcOp<mnemonic> {
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$input,
                       Arg<AnyMemRef, "", [MemWrite]>:$codes,
                       Arg<AnyMemRef, "", [MemWrite]>:$sums,
                       Arg<AnyMemRef, "", [MemWrite]>:$scratch);
  let results = (outs F32:$scale);
}
def Q8KEncodeOp : Q8KEncode<"encode_q8k_panel">;
def Q8KEncodeScalarOp : Q8KEncode<"encode_q8k_scalar">;
class Q4KDot<string mnemonic> : BangcOp<mnemonic> {
  let arguments = (ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$accumulator,
                       Arg<AnyMemRef, "", [MemRead]>:$records,
                       Arg<AnyMemRef, "", [MemRead]>:$codes,
                       Arg<AnyMemRef, "", [MemRead]>:$sums,
                       Arg<AnyMemRef, "", [MemWrite]>:$scratch, F32:$scale,
                       I64:$rows, I32:$pitch, I32:$packed, I32:$factors,
                       I32:$d, I32:$dmin, I32:$half_groups, I32:$scale_bits,
                       I32:$nibble_bits);
}
def Q4KDotOp : Q4KDot<"q4k_panel_dot">;
def Q4KDotScalarOp : Q4KDot<"q4k_scalar_dot">;

def QuantInit2PlaneLutOp : BangcOp<"quant_init_2plane_lut"> {
  let arguments = (ins Arg<AnyMemRef, "", [MemWrite]>:$lut,
                       I32:$shift_unit0, I32:$bits0, I32:$zero_bias,
                       I32:$shift_unit1, I32:$bits1, I32:$dest_offset1);
}
class Record2PlaneDot<string mnemonic> : BangcOp<mnemonic> {
  let arguments = (ins Arg<AnyMemRef, "", [MemRead, MemWrite]>:$accumulator,
                       Arg<AnyMemRef, "", [MemRead]>:$records,
                       Arg<AnyMemRef, "", [MemWrite]>:$transposed,
                       Arg<AnyMemRef, "", [MemRead]>:$codes,
                       Arg<AnyMemRef, "", [MemRead]>:$lut,
                       Arg<AnyMemRef, "", [MemWrite]>:$indices,
                       Arg<AnyMemRef, "", [MemWrite]>:$low_plane,
                       Arg<AnyMemRef, "", [MemWrite]>:$high_plane,
                       Arg<AnyMemRef, "", [MemWrite]>:$weights,
                       F32:$scale, I64:$rows, I32:$pitch,
                       I32:$sub_scale_offset, I32:$super_scale_offset,
                       I32:$zero_bias,
                       I32:$base0, I32:$half_stride0, I32:$quad_step0,
                       I32:$quad_mode0, I32:$shift_unit0, I32:$bits0,
                       I32:$base1, I32:$half_stride1, I32:$quad_step1,
                       I32:$quad_mode1, I32:$shift_unit1, I32:$bits1,
                       I32:$dest_offset1);
}
def Record2PlaneDotOp : Record2PlaneDot<"record_2plane_panel_dot">;
def Record2PlaneDotScalarOp : Record2PlaneDot<"record_2plane_scalar_dot">;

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

def TransposeInstruction : BangcEnum<"TransposeInstruction", "tile transpose helper", [
  I32EnumAttrCase<"B8", 0, "transpose_tile_b8">,
  I32EnumAttrCase<"B16", 1, "transpose_tile_b16">,
  I32EnumAttrCase<"B32", 2, "transpose_tile_b32">
]>;
def TransposeInstructionAttr : EnumAttr<BangcSrc_Dialect, TransposeInstruction, "transpose_instruction">;

def TileTransposeOp : BangcOp<"tile_transpose",
                              [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyMemRef:$src, I64:$rows, I64:$cols,
                       TransposeInstructionAttr:$instruction);
}

def Bf16TileConversion : BangcEnum<"Bf16TileConversion", "BF16 tile implementation", [
  I32EnumAttrCase<"Widen", 0, "widen_bf16_tile">,
  I32EnumAttrCase<"Narrow", 1, "narrow_bf16_tile">,
  I32EnumAttrCase<"NarrowWithScratch", 2, "narrow_bf16_tile_fast">
]>;
def Bf16TileConversionAttr : EnumAttr<BangcSrc_Dialect, Bf16TileConversion, "bf16_tile_conversion">;

def Bf16TileOp : BangcOp<"bf16_tile",
                         [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Variadic<AnyMemRef>:$buffers, I64:$live, I64:$lanes,
                       Bf16TileConversionAttr:$conversion);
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

def DivisionOperands : BangcEnum<"DivisionOperands", "division operand mapping", [
  I32EnumAttrCase<"VV", 0, "vv">,
  I32EnumAttrCase<"VS", 1, "vs">,
  I32EnumAttrCase<"SV", 2, "sv">,
  I32EnumAttrCase<"VG", 3, "vg">
]>;
def DivisionOperandsAttr : EnumAttr<BangcSrc_Dialect, DivisionOperands, "division_operands">;

def VecDivRnOp : BangcOp<"vec_div_rn",
                         [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyMemRef:$dst, AnyType:$lhs, AnyType:$rhs, AnyMemRef:$scratch,
                       I64:$live, I64:$lanes, DivisionOperandsAttr:$mode);
}

def DivRnOp : BangcOp<"div_rn", [Pure]> {
  let arguments = (ins F32:$lhs, F32:$rhs);
  let results = (outs F32:$result);
}

def Bf16ScalarConversion : BangcEnum<"Bf16ScalarConversion", "BF16 scalar implementation", [
  I32EnumAttrCase<"Widen", 0, "widen_bf16">,
  I32EnumAttrCase<"Narrow", 1, "round_bf16">
]>;
def Bf16ScalarConversionAttr : EnumAttr<BangcSrc_Dialect, Bf16ScalarConversion, "bf16_scalar_conversion">;

def Bf16ScalarOp : BangcOp<"bf16_scalar", [Pure]> {
  let arguments = (ins AnyType:$input, Bf16ScalarConversionAttr:$conversion);
  let results = (outs AnyType:$result);
}

def SegmentProductOp : BangcOp<"segment_product",[DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments=(ins AnyMemRef:$dst,AnyMemRef:$offsets,AnyMemRef:$weights,AnyMemRef:$indices,AnyMemRef:$table,
                     AnyMemRef:$row_offsets,AnyMemRef:$scratch,I64:$n,I64:$span,I64:$tableLength);
}
def OrderedScatterOp : BangcOp<"ordered_scatter", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments=(ins AnyMemRef:$dst, AnyMemRef:$values, AnyMemRef:$positions,
                     AnyMemRef:$scratch, I64:$length, I64:$padded);
}
def CountEncodedKeysOp : BangcOp<"count_encoded_keys", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments=(ins AnyMemRef:$dst, AnyMemRef:$keys, AnyMemRef:$axis,
                     AnyMemRef:$filters, AnyMemRef:$counts, I64:$length, I64:$bins);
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
def PanelMagnitudeOp : BangcOp<"panel_magnitude"> {
  let arguments=(ins Arg<AnyMemRef,"",[MemRead]>:$input,Arg<AnyMemRef,"",[MemWrite]>:$bits,
                     Arg<AnyMemRef,"",[MemWrite]>:$work,I64:$elements);
  let results=(outs I32:$magnitude);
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

class CnnlEntry<string mnemonic>
    : BangcOp<mnemonic, [SingleBlock, NoTerminator, RecursiveMemoryEffects]> {
  let arguments = (ins Variadic<AnyType>:$args);
  let regions = (region AnyRegion:$body);
}
def CnnlGatherRowsEntryOp : CnnlEntry<"cnnl_gather_rows_entry">;
def CnnlTransposeEntryOp : CnnlEntry<"cnnl_transpose_entry">;
def CnnlSoftmaxEntryOp : CnnlEntry<"cnnl_softmax_entry">;
def CnnlLayerNormEntryOp : CnnlEntry<"cnnl_layer_norm_entry">;

class CnnlRowCall<string mnemonic, dag operands>
    : BangcOp<mnemonic, [MemoryEffectsOpInterface]> {
  let arguments = !con(operands, (ins I32Attr:$dtype_code, I32Attr:$elem_bytes));
}
def CnnlGatherRowsOp : CnnlRowCall<"cnnl_gather_rows",
    (ins Arg<AnyMemRef,"",[MemRead]>:$table, Arg<AnyMemRef,"",[MemRead]>:$indices,
         Arg<AnyMemRef,"",[MemWrite]>:$out, I32Attr:$index_bits)>;
def CnnlTransposeOp : CnnlRowCall<"cnnl_transpose",
    (ins Arg<AnyMemRef,"",[MemRead]>:$src, Arg<AnyMemRef,"",[MemWrite]>:$out)>;
def CnnlSoftmaxOp : CnnlRowCall<"cnnl_softmax",
    (ins Arg<AnyMemRef,"",[MemRead]>:$src, Arg<AnyMemRef,"",[MemWrite]>:$out)>;
def CnnlLayerNormOp : CnnlRowCall<"cnnl_layer_norm",
    (ins Arg<AnyMemRef,"",[MemRead]>:$src, Arg<AnyMemRef,"",[MemRead]>:$gain,
         Arg<AnyMemRef,"",[MemRead]>:$bias, Arg<AnyMemRef,"",[MemWrite]>:$out,
         F32:$epsilon)>;
