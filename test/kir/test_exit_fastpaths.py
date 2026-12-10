"""Regression tests for Weft, Mojo, and BANG C exit fastpaths and lowering invariants."""

import ctypes
import json
import os
import re
import subprocess
import tempfile

import examples
import intentdsl as I
import pytest
import torch
from compilerinfra import Compiler
from conftest import resolve_compiler_library
from test_structured_ops_e2e import compile_package


@I.kernel
def linear_f32(
    lhs: I.In[I.f32, ("M", "K")],
    rhs: I.In[I.f32, ("N", "K")],
    out: I.Out[I.f32, ("M", "N")],
):
    out[:, :] = I.contract(lhs[:, :], rhs[:, :], axes=((1,), (1,)), acc=I.f32)


@I.kernel
def roundeven_f32(x: I.In[I.f32, ("N",)], y: I.Out[I.f32, ("N",)]):
    y[:] = I.rint(x[:])


@I.kernel
def flat_adamw_step(
    p: I.In[I.f32, ("N",)],
    g: I.In[I.f32, ("N",)],
    m: I.In[I.f32, ("N",)],
    v: I.In[I.f32, ("N",)],
    p_out: I.Out[I.f32, ("N",)],
    m_out: I.Out[I.f32, ("N",)],
    v_out: I.Out[I.f32, ("N",)],
    lr: I.f32,
    beta1: I.f32,
    beta2: I.f32,
    eps: I.f32,
    wd: I.f32,
):
    m_new = beta1 * m[:] + (1.0 - beta1) * g[:]
    v_new = beta2 * v[:] + (1.0 - beta2) * g[:] * g[:]
    p_decayed = p[:] * (1.0 - lr * wd)
    p_out[:] = p_decayed - lr * (m_new / (I.sqrt(v_new) + eps))
    m_out[:] = m_new
    v_out[:] = v_new


@I.kernel
def rotary_half_split(
    x: I.In[I.bf16, ("S", "H", "D")],
    cos: I.In[I.f32, ("S", "HALF")],
    sin: I.In[I.f32, ("S", "HALF")],
    y: I.Out[I.bf16, ("S", "H", "D")],
):
    half = cos.dim(1)
    for s in I.parallel(x.dim(0)):
        c = cos[s, :]
        sn = sin[s, :]
        for h in I.parallel(x.dim(1)):
            lo = I.cast(x[s, h, 0:half], I.f32)
            hi = I.cast(x[s, h, half : 2 * half], I.f32)
            y[s, h, 0:half] = I.cast(lo * c - hi * sn, I.bf16)
            y[s, h, half : 2 * half] = I.cast(hi * c + lo * sn, I.bf16)


def test_weft_rvv_small_m_gemm_cost_model():
    """SG2044 RVV avoids full B-matrix heap packing at M=1 while keeping packed SIMD at M=128."""
    library = resolve_compiler_library()
    rvv_base = {
        "arch": "riscv64",
        "vector_bits": 256,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "sg2044",
        "features": ["rv64gc", "v", "zfh", "zvfh"],
    }
    root = I.canonical_ir(linear_f32)
    with Compiler(library) as base:
        decode_args = [
            {"shape": [1, 1024], "strides": [1024, 1]},
            {"shape": [128, 1024], "strides": [1024, 1]},
            {"shape": [1, 128], "strides": [128, 1]},
        ]
        with base.derive({"exits": {"weft": {"options": {**rvv_base, "arguments": decode_args}}}}) as cc:
            decode_ir = cc.compile(root, exit="weft", through="weft@realized", text=True).decode()
        for op in ("host_alloc", "host_workspace_buffer", "host_stack_buffer",
                   "host_invocation_buffer"):
            assert f'"weft_host.{op}"' not in decode_ir

        prefill_args = [
            {"shape": [128, 1024], "strides": [1024, 1]},
            {"shape": [128, 1024], "strides": [1024, 1]},
            {"shape": [128, 128], "strides": [128, 1]},
        ]
        with base.derive({"exits": {"weft": {"options": {**rvv_base, "arguments": prefill_args}}}}) as cc:
            prefill_ir = cc.compile(root, exit="weft", through="weft@realized", text=True).decode()
        assert "tile = array<i64: 8, 16, 64, 8>" in prefill_ir
        assert '"weft_host.host_workspace_buffer"' in prefill_ir


def test_weft_attention_specialized_equal_dims_and_sliding_window(tmp_path, monkeypatch):
    """The CPU recurrence handles specialized extents and two-sided sliding windows."""
    pytest.importorskip("weft_core")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    library = resolve_compiler_library()
    x86_opts = {
        "arch": "x86_64",
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86",
    }

    # 1. Integer-specialized kir.abi dims where B==HK==2, Q==K==256, D==DV==64.
    specialized_mlir = I.canonical_ir(examples.attention).decode()
    for sym, ext in (
        ("HQ", "8"),
        ("HK", "2"),
        ("DV", "64"),
        ("B", "2"),
        ("Q", "256"),
        ("K", "256"),
        ("D", "64"),
    ):
        specialized_mlir = specialized_mlir.replace(f'\\22{sym}\\22', ext)
    attn_args = [
        {"shape": [2, 8, 256, 64], "strides": [131072, 16384, 64, 1]},
        {"shape": [2, 2, 256, 64], "strides": [32768, 16384, 64, 1]},
        {"shape": [2, 2, 256, 64], "strides": [32768, 16384, 64, 1]},
        {"shape": [2, 8, 256, 64], "strides": [131072, 16384, 64, 1]},
        None,
    ]
    with Compiler(library) as base:
        with base.derive({"exits": {"weft": {"options": {**x86_opts, "arguments": attn_args}}}}) as cc:
            attn_ir = cc.compile(
                specialized_mlir.encode(), exit="weft", through="cpu@vectorized", text=True
            ).decode()
        assert attn_ir.count("vector.reduction <add>") + attn_ir.count("cpu.score_product") == 1

        # 2. Sliding-window attention IR contract + numerical verification (including zero-mass window=0).
        swa_args = [
            {"shape": [2, 32, 4096, 128], "strides": [16777216, 524288, 128, 1]},
            {"shape": [2, 8, 4096, 128], "strides": [4194304, 524288, 128, 1]},
            {"shape": [2, 8, 4096, 128], "strides": [4194304, 524288, 128, 1]},
            {"shape": [2, 32, 4096, 128], "strides": [16777216, 524288, 128, 1]},
            None,
            None,
        ]
        with base.derive({"exits": {"weft": {"options": {**x86_opts, "arguments": swa_args}}}}) as cc:
            swa_ir = cc.compile(
                I.canonical_ir(examples.sliding_window_attention),
                exit="weft",
                through="cpu@vectorized",
                text=True,
            ).decode()
        assert swa_ir.count("vector.reduction <add>") + swa_ir.count("cpu.score_product") == 1
        assert "arith.cmpi sle" in swa_ir and "arith.cmpi sgt" in swa_ir

    torch.manual_seed(0)
    q = torch.randn((1, 4, 64, 64), dtype=torch.float16)
    k = torch.randn((1, 2, 64, 64), dtype=torch.float16)
    v = torch.randn((1, 2, 64, 64), dtype=torch.float16)
    scale = 0.125
    swa_fn = I.jit(examples.sliding_window_attention, library=library, backend="weft")

    for win in (24, 0):
        actual = swa_fn.run(q, k, v, scale, win)
        rows = torch.arange(64)[:, None]
        cols = torch.arange(64)[None, :]
        valid = (cols <= rows) & (cols > rows - win)
        k_rep = k.repeat_interleave(2, dim=1).float()
        v_rep = v.repeat_interleave(2, dim=1).float()
        scores = torch.matmul(q.float(), k_rep.transpose(-1, -2)) * scale
        masked = torch.where(valid, scores, torch.full_like(scores, float("-inf")))
        peak = masked.amax(dim=-1, keepdim=True)
        weights = torch.where(valid, torch.exp(scores - peak), torch.zeros_like(scores))
        mass = weights.sum(dim=-1, keepdim=True)
        inv = torch.where(mass == 0, torch.zeros_like(mass), 1.0 / mass)
        expected = (torch.matmul(weights.half().float(), v_rep) * inv).half()
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def test_weft_narrow_address_scope_and_overflow_guard():
    """Weft narrows proven-small addresses inside host_fn to i32 while keeping 64-bit on overflow."""
    library = resolve_compiler_library()
    x86_opts = {
        "arch": "x86_64",
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86",
    }
    root = I.canonical_ir(examples.gemm_nt)
    with Compiler(library) as base:
        small_args = [
            {"shape": [64, 64], "strides": [64, 1]},
            {"shape": [64, 64], "strides": [64, 1]},
            {"shape": [64, 64], "strides": [64, 1]},
        ]
        with base.derive({"exits": {"weft": {"options": {**x86_opts, "arguments": small_args}}}}) as cc:
            small_ir = cc.compile(root, exit="weft", through="weft@realized", text=True).decode()
        assert "index_bits = 32 : i32" in small_ir

        huge_args = [
            {"shape": [65537, 65536], "strides": [65536, 1]},
            {"shape": [64, 65536], "strides": [65536, 1]},
            {"shape": [65537, 64], "strides": [64, 1]},
        ]
        with base.derive({"exits": {"weft": {"options": {**x86_opts, "arguments": huge_args}}}}) as cc:
            huge_ir = cc.compile(root, exit="weft", through="weft@realized", text=True).decode()
        huge_lines = [ln for ln in huge_ir.splitlines() if "weft_host.address" in ln]
        assert any("index_bits = 64 : i32" in ln for ln in huge_lines)


def test_weft_flat_1d_elementwise_simd_fastpath(tmp_path, monkeypatch):
    """Weft vectorizes flat 1D multi-output owner_space kernels with 4x unrolling and tail safety."""
    pytest.importorskip("weft_core")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    library = resolve_compiler_library()
    x86_opts = {
        "arch": "x86_64",
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86",
    }
    root = I.canonical_ir(examples.adamw)
    with Compiler(library) as base:
        args_1m = [{"shape": [1048576], "strides": [1]}] * 4 + [None] * 7
        with base.derive({"exits": {"weft": {"options": {**x86_opts, "arguments": args_1m}}}}) as cc:
            pkg = json.loads(cc.compile(root, exit="weft").decode())
        assert "!weft_kernel.value<f32,[16]," in pkg["task"]
        assert "arith.constant 64:index" in pkg["task"]
        assert "65536LL" in pkg["host"]
        assert "schedule(static)" in pkg["host"]

        # Distinct arguments sharing an alias_group must fall back to scalar order.
        aliased_args = [
            {"shape": [1024], "strides": [1], "alias_group": 7},
            {"shape": [1024], "strides": [1], "alias_group": 7},
            {"shape": [1024], "strides": [1]},
            {"shape": [1024], "strides": [1]},
        ] + [None] * 7
        with base.derive({"exits": {"weft": {"options": {**x86_opts, "arguments": aliased_args}}}}) as cc:
            aliased_pkg = json.loads(cc.compile(root, exit="weft").decode())
        assert "!weft_kernel.value<f32,[16]," not in aliased_pkg["task"]

    # End-to-end execution with odd length N=147 (exercises 4x64, 1x16, and scalar tail).
    torch.manual_seed(7)
    n = 147
    g = torch.randn((n,), dtype=torch.float32)
    p = torch.randn((n,), dtype=torch.float32)
    m = torch.randn((n,), dtype=torch.float32)
    v = torch.rand((n,), dtype=torch.float32) + 0.1
    lr, beta1, beta2, c1, c2, eps, wd = 1e-3, 0.9, 0.999, 0.1, 0.001, 1e-8, 0.01

    p_ref, m_ref, v_ref = p.clone(), m.clone(), v.clone()
    m_new = beta1 * m_ref + (1.0 - beta1) * g
    v_new = beta2 * v_ref + (1.0 - beta2) * g * g
    p_new = p_ref - lr * ((m_new / c1) / (torch.sqrt(v_new / c2) + eps) + wd * p_ref)

    adamw_fn = I.jit(examples.adamw, library=library, backend="weft")
    adamw_fn(g, p, m, v, lr, beta1, beta2, c1, c2, eps, wd)
    torch.testing.assert_close(m, m_new, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(v, v_new, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(p, p_new, rtol=1e-6, atol=1e-6)


def test_mojo_vector_fastpaths_fma_and_check_status():
    """Mojo emits contiguous SIMD fastpaths, licensed row-reduction FMA, and BRGeMM check_status."""
    library = resolve_compiler_library()
    x86_opts = {
        "arch": "x86_64",
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86",
    }
    with Compiler(library) as base:
        # 1. Flat 1D elementwise multi-output SIMD fastpath
        adamw_args = [{"shape": [4096], "strides": [1]}] * 7 + [None] * 5
        with base.derive({"exits": {"mojo": {"options": {**x86_opts, "arguments": adamw_args}}}}) as cc:
            adamw_pkg = json.loads(cc.compile(I.canonical_ir(flat_adamw_step), exit="mojo").decode())
        assert "SIMD[DType.float32," in adamw_pkg["source"]
        assert "Int(64)" in adamw_pkg["source"]

        # 2. Inner contiguous half-split SIMD loop (no outer strided gather/scatter)
        rope_args = [
            {"shape": [64, 8, 128], "strides": [1024, 128, 1]},
            {"shape": [64, 64], "strides": [64, 1]},
            {"shape": [64, 64], "strides": [64, 1]},
            {"shape": [64, 8, 128], "strides": [1024, 128, 1]},
        ]
        with base.derive({"exits": {"mojo": {"options": {**x86_opts, "arguments": rope_args}}}}) as cc:
            rope_pkg = json.loads(cc.compile(I.canonical_ir(rotary_half_split), exit="mojo").decode())
        assert "unsafe_load[width=16]()" in rope_pkg["source"]
        assert "for lane in range(" not in rope_pkg["source"]

        rope_eq_args = [
            {"shape": [65536, 128], "strides": [128, 1]},
            {"shape": [2048, 64], "strides": [64, 1]},
            {"shape": [2048, 64], "strides": [64, 1]},
            {"shape": [65536, 2, 64], "strides": [128, 64, 1]},
        ]
        with base.derive({"exits": {"mojo": {"options": {**x86_opts, "arguments": rope_eq_args}}}}) as cc:
            rope_eq_pkg = json.loads(
                cc.compile(I.canonical_ir(examples.rotary_embedding_equivalent_index), exit="mojo").decode()
            )
        assert "unsafe_load[width=32]()" in rope_eq_pkg["source"]

        # 3. Row-reduction FMA contraction in layer_norm (preserving uncontracted variance subf)
        ln_args = [
            {"shape": [64, 1024], "strides": [1024, 1]},
            {"shape": [1024], "strides": [1]},
            {"shape": [1024], "strides": [1]},
            {"shape": [64, 1024], "strides": [1024, 1]},
            None,
            None,
        ]
        options = {**x86_opts, "arguments": ln_args, "fpmath_mode": "relaxed"}
        with base.derive({"exits": {"mojo": {"options": options}}}) as cc:
            ln_pkg = json.loads(cc.compile(I.canonical_ir(examples.layer_norm), exit="mojo").decode())
        assert "fma(" in ln_pkg["source"] or ln_pkg["fp_contract"] == "fast"

        # 4. BRGeMM check_status emission when ONEDNN_ROOT is configured
        if os.environ.get("ONEDNN_ROOT"):
            gemm_args = [
                {"shape": [2048, 2048], "strides": [2048, 1]},
                {"shape": [2048, 2048], "strides": [2048, 1]},
                {"shape": [2048, 2048], "strides": [2048, 1]},
            ]
            brg_opts = {
                **x86_opts,
                "onednn_runtime": True,
                "arguments": gemm_args,
            }
            with base.derive({"exits": {"mojo": {"options": brg_opts}}}) as cc:
                gemm_pkg = json.loads(cc.compile(I.canonical_ir(examples.gemm_nt), exit="mojo").decode())
            assert "!= Int32(0):" in gemm_pkg["source"]


def test_bangc_roundeven_bit_exact_without_rintf():
    """BANG C lowers math.roundeven to pure IEEE-754 integer arithmetic without scalar rintf traps."""
    pkg = compile_package(roundeven_f32, [(64,), (64,)], "bangc")
    mlu_src = pkg["source"]
    assert "rintf(" not in mlu_src
    assert "0x4b000000U" in mlu_src

    # Extract the emitted roundeven block and verify bit-exact parity against host FE_TONEAREST rintf.
    m = re.search(
        r"float\s+(\w+)\s*;\s*\{\s*union\s*\{\s*float\s+f;\s*unsigned\s+u;\s*\}\s*_rx;.*?v\d+\s*=\s*_rx\.f;\s*\}",
        mlu_src,
        re.DOTALL,
    )
    assert m is not None, "expected inline IEEE-754 roundeven block in BANG C output"
    res_var = m.group(1)
    body = m.group(0)
    in_m = re.search(r"_rx\.f\s*=\s*([^;]+);", body)
    assert in_m is not None
    body_c = body.replace(f"_rx.f = {in_m.group(1)};", "_rx.f = x;", 1)

    c_code = f"""
    #include <stdint.h>
    #include <math.h>
    uint32_t test_roundeven(uint32_t x_bits) {{
        union {{ uint32_t u; float f; }} u_in = {{ x_bits }};
        float x = u_in.f;
        {body_c}
        union {{ float f; uint32_t u; }} u_out = {{ {res_var} }};
        return u_out.u;
    }}
    uint32_t ref_rintf(uint32_t x_bits) {{
        union {{ uint32_t u; float f; }} u_in = {{ x_bits }};
        union {{ float f; uint32_t u; }} u_out = {{ rintf(u_in.f) }};
        return u_out.u;
    }}
    """
    with tempfile.TemporaryDirectory() as tmp:
        so_path = os.path.join(tmp, "roundeven_check.so")
        c_path = os.path.join(tmp, "roundeven_check.c")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(c_code)
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", c_path, "-o", so_path, "-lm"], check=True)
        lib = ctypes.CDLL(so_path)
        lib.test_roundeven.argtypes = [ctypes.c_uint32]
        lib.test_roundeven.restype = ctypes.c_uint32
        lib.ref_rintf.argtypes = [ctypes.c_uint32]
        lib.ref_rintf.restype = ctypes.c_uint32

        edge_floats = [
            0.0,
            -0.0,
            1e-42,
            -1e-42,
            0.25,
            -0.25,
            float.fromhex("0x1.fffffep-2"),  # 0.49999997f
            -float.fromhex("0x1.fffffep-2"),
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            3.5,
            -3.5,
            12.5,
            -12.5,
            13.5,
            -13.5,
            8388606.5,
            -8388606.5,
            8388607.0,
            -8388607.0,
            8388607.5,
            -8388607.5,
            8388608.0,
            -8388608.0,
            16777216.0,
            -16777216.0,
            float("inf"),
            float("-inf"),
        ]
        for val in edge_floats:
            bits = ctypes.c_uint32.from_buffer(ctypes.c_float(val)).value
            got = lib.test_roundeven(bits)
            exp = lib.ref_rintf(bits)
            assert got == exp, f"mismatch for {val!r} (0x{bits:08x}): got 0x{got:08x}, expected 0x{exp:08x}"

        # NaN preserves NaN-ness
        nan_out = lib.test_roundeven(0x7FC00001)
        assert (nan_out & 0x7F800000) == 0x7F800000 and (nan_out & 0x007FFFFF) != 0
