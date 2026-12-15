"""Regression tests for Q6_K 2-plane quantized record contraction lowering."""

import json
from compilerinfra import Compiler
from conftest import resolve_compiler_library
import intentdsl as I
from examples.quantization.ops import awq_int4_gemm, q6k_gemv


def _mlu370_options(shapes, **extra):
    args = []
    for shape in shapes:
        strides = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
        args.append({"shape": list(shape), "strides": strides, "alias_group": len(args)})
    opts = dict(
        calibration="mlu370",
        clusters=4,
        cores=4,
        isa=372,
        nram_bytes=786432,
        wram_bytes=1048576,
        sram_bytes=4194304,
        arguments=args,
    )
    opts.update(extra)
    return opts


def test_q6k_gemv_folds_to_typed_2plane_record_ops_and_coalesced_slab():
    with Compiler(resolve_compiler_library()) as base:
        full_ir = I.canonical_ir(q6k_gemv, dimensions={"N": 4096, "G": 16})
        full_opts = _mlu370_options([(4096, 16, 210), (16, 256), (4096,)])
        with base.derive({"exits": {"bangc": {"options": full_opts}}}) as cc:
            dsa_ir = cc.compile(
                full_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            pkg = json.loads(cc.compile(full_ir, exit="bangc"))
        assert "dsa.record_2plane_lut" in dsa_ir
        assert "dsa.record_2plane_dot" in dsa_ir
        assert "records_slab" in dsa_ir
        assert "preencode_q8" in dsa_ir
        assert "quant_init_record_2plane_lut(" in pkg["source"]
        assert "quant_record_gemv_2plane_q8k(" in pkg["source"]
        assert "NRAM2NRAM" in pkg["source"]

        tail_ir = I.canonical_ir(q6k_gemv, dimensions={"N": 70, "G": 4})
        tail_opts = _mlu370_options([(70, 4, 210), (4, 256), (70,)])
        with base.derive({"exits": {"bangc": {"options": tail_opts}}}) as tail_cc:
            tail_dsa = tail_cc.compile(
                tail_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            tail_pkg = json.loads(tail_cc.compile(tail_ir, exit="bangc"))
        assert "dsa.record_2plane_dot" in tail_dsa
        assert "dsa.local_fill" in tail_dsa
        assert "quant_record_gemv_2plane_q8k(" in tail_pkg["source"]

        single_ir = I.canonical_ir(q6k_gemv, dimensions={"N": 70, "G": 1})
        single_opts = _mlu370_options([(70, 1, 210), (1, 256), (70,)])
        with base.derive({"exits": {"bangc": {"options": single_opts}}}) as single_cc:
            single_dsa = single_cc.compile(
                single_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            single_pkg = json.loads(single_cc.compile(single_ir, exit="bangc"))
        assert "records_slab" not in single_dsa
        assert "preencode_q8" not in single_dsa
        assert "quant_record_gemv_2plane_q8k(" in single_pkg["source"]


def test_awq_int4_gemm_vectorizes_2d_rhs_panel_with_tail_fallback():
    with Compiler(resolve_compiler_library()) as base:
        full_ir = I.canonical_ir(
            awq_int4_gemm,
            dimensions={"M": 256, "K": 4096, "NP": 512, "G": 32, "N": 4096},
        )
        full_opts = _mlu370_options(
            [(256, 4096), (4096, 512), (32, 4096), (32, 512), (256, 4096)]
        )
        with base.derive({"exits": {"bangc": {"options": full_opts}}}) as cc:
            dsa_ir = cc.compile(
                full_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            pkg = json.loads(cc.compile(full_ir, exit="bangc"))
        assert "dsa.transpose_panel" in dsa_ir
        assert "shared_activation" in dsa_ir
        assert "cnrtFuncTypeUnion4" in pkg["source"]
        assert "GDRAM2SRAM" in pkg["source"]
        assert "__cn_vector_shift_right_arithmetic_s32(" in pkg["source"]
        assert "__bang_sub(" in pkg["source"]

        tail_ir = I.canonical_ir(
            awq_int4_gemm,
            dimensions={"M": 70, "K": 224, "NP": 17, "G": 7, "N": 136},
        )
        tail_opts = _mlu370_options(
            [(70, 224), (224, 17), (7, 136), (7, 17), (70, 136)]
        )
        with base.derive({"exits": {"bangc": {"options": tail_opts}}}) as tail_cc:
            tail_dsa = tail_cc.compile(
                tail_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            tail_pkg = json.loads(tail_cc.compile(tail_ir, exit="bangc"))
        assert "dsa.transpose_panel" in tail_dsa
        assert "shared_activation" not in tail_dsa
        assert "cnrtFuncTypeBlock" in tail_pkg["source"]

