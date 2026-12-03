"""The reduced-weight exponential flushes its subnormal outputs."""

import os
import shutil
import intentdsl as I
import pytest
import examples
from compilerinfra import Compiler
from conftest import resolve_compiler_library


@I.kernel
def pointwise_exp(x: I.In[I.f32, ("N",)], out: I.Out[I.f32, ("N",)]):
    out[:] = I.exp(x[:])


@pytest.mark.parametrize(
    "denormal, reduced", [(None, False), ("ieee", False), ("preserve-sign", True)]
)
def test_weight_exp_requires_ftz(denormal, reduced):
    q = dict(shape=[2, 32, 2048, 128], strides=[8388608, 262144, 128, 1])
    kv = dict(shape=[2, 8, 2048, 128], strides=[2097152, 262144, 128, 1])
    options = dict(
        arch="x86_64",
        vector_bits=512,
        vector_registers=32,
        workers=8,
        amx_bf16=True,
        weft_version="0.2.0",
        weft_brgemm_bf16=True,
        weft_brgemm_available=True,
        weft_brgemm_runtime="SEQ",
        calibration="x86",
        arguments=[dict(a, alias_group=i) for i, a in enumerate([q, kv, kv, q])] + [None],
    )
    if denormal:
        options["denormal_fp_math"] = denormal
    with (
        Compiler(resolve_compiler_library()) as base,
        base.derive({"exits": {"weft": {"options": options}}}) as cc,
    ):
        source = I.canonical_ir(examples.attention_unscaled_max_approximate_exp)
        ir = cc.compile(source, exit="weft", through="cpu@tasked", text=True)
        assert (b"fexp_u20" in ir.split(b'"cpu.owner_space"', 1)[-1]) == reduced


@pytest.mark.parametrize("backend", ["weft", "mojo"])
def test_reduced_weight_exp_executes(backend):
    torch = pytest.importorskip("torch")
    if backend == "weft":
        pytest.importorskip("weft_core")
    elif not shutil.which(os.environ.get("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    lib = resolve_compiler_library()
    kernel = I.jit(examples.attention_unscaled_max_approximate_exp,
                   backend=backend, library=lib, denormal_fp_math="preserve-sign")
    q = torch.ones((1, 2, 4, 1), dtype=torch.bfloat16)
    k = torch.tensor([0, -1, -87, -100], dtype=torch.bfloat16).reshape(1, 1, 4, 1)
    v = torch.eye(4, dtype=torch.bfloat16).reshape(1, 1, 4, 4)
    actual = kernel.run(q, k, v, 1.0)
    scores = (q.float() @ k.float().transpose(-1, -2)).masked_fill(
        torch.ones((4, 4), dtype=torch.bool).triu(1), -torch.inf)
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    weights[weights < torch.finfo(torch.float32).tiny] = 0
    expected = (weights.bfloat16().float() / weights.sum(-1, keepdim=True)).bfloat16()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0.008)


def test_native_ieee_exp_subnormal():
    import ctypes
    import json
    import numpy as np
    from test_elementwise_lowering import target_options

    weft = pytest.importorskip("weft_core")
    x = np.array([-87.0, -88.0, -90.0, -100.0, -103.0, -104.0], dtype="f")
    opts = target_options("weft")
    opts["arguments"] = [dict(shape=[len(x)], strides=[1])] * 2
    with (
        Compiler(resolve_compiler_library()) as base,
        base.derive({"exits": {"weft": {"options": opts}}}) as cc,
    ):
        task = json.loads(cc.compile(I.canonical_ir(pointwise_exp), exit="weft"))["task"]
    native = weft.compile_weftir(task)
    fn = ctypes.CDLL(str(native.library)).owner_task_instance
    fn.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_size_t] * 2
    y = np.empty_like(x)
    fn(x.ctypes.data, y.ctypes.data, 0, len(x))
    ref = np.exp(x.astype("d")).astype("f")
    np.testing.assert_array_equal(y == 0, ref == 0)
    np.testing.assert_array_max_ulp(y, ref, 1)
