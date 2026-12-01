"""Real exit packages and numerical checks for batched online and source KIR."""

import ctypes
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from compilerinfra import Compiler
from conftest import resolve_compiler_library
from test_elementwise_lowering import target_options

SHAPES = [(2, 2, 3, 4), (2, 2, 131, 4), (2, 2, 131, 5), (2, 2, 3, 5), (2, 2, 3)]


def attention_ir(dtype, mode):
    src = (
        Path(__file__)
        .with_name("ir")
        .joinpath("batched_lse.mlir")
        .read_text()
        .replace("bf16", dtype)
    )
    if mode in ("strict", "source"):
        attr = "kir.strict_numerics" if mode == "strict" else 'kir.normalization = "source"'
        src = src.replace("kir.structured,", "kir.structured, " + attr + ",")
    if mode == "widen":
        src = src.replace(
            '%v8 = "kir.tensor_contract"(%v5, %v7)',
            (
                '%q32 = "kir.map"(%v5) {opcode = "cast"} : (tensor<?x?x?x?x'
                + dtype
                + ">) -> tensor<?x?x?x?xf32>\n"
                '%v8 = "kir.tensor_contract"(%q32, %v7)'
            ),
        )
        src = src.replace(
            "acc = f32} : (tensor<?x?x?x?x" + dtype + ">,", "acc = f32} : (tensor<?x?x?x?xf32>,", 1
        )
    if mode == "log2":
        src = src.replace('opcode = "log"', 'opcode = "log2"').replace(
            '%v23 = "kir.map"(%v13,',
            '%log2e = "kir.constant"() {value = 1.442695 : f32} : () -> f32\n'
            '%base = "kir.map"(%v13, %log2e) {opcode = "mul"} : (tensor<?x?x?xf32>, f32) -> tensor<?x?x?xf32>\n'
            '%v23 = "kir.map"(%base,',
        )
    return src.encode()


def package(backend, dtype, mode):
    opts = target_options(backend)
    opts["arguments"] = [
        dict(shape=s, strides=[math.prod(s[i + 1 :]) for i in range(len(s))]) for s in SHAPES
    ]
    with (
        Compiler(resolve_compiler_library()) as base,
        base.derive({"exits": {backend: {"options": opts}}}) as cc,
    ):
        return json.loads(cc.compile(attention_ir(dtype, mode), exit=backend))


@pytest.mark.parametrize("backend", ["triton", "cutile", "mojo", "bangc", "weft"])
@pytest.mark.parametrize("mode", ["online", "log2", "source", "strict", "widen"])
def test_panel_callable(backend, mode):
    p = package(backend, "bf16", mode)
    assert p["task"] if backend == "weft" else p["source"]


@pytest.mark.parametrize("mode", ["online", "strict", "source"])
def test_normalization_schedule(mode):
    opts = target_options("weft")
    opts["arguments"] = [
        dict(shape=s, strides=[math.prod(s[i + 1 :]) for i in range(len(s))]) for s in SHAPES
    ]
    with (
        Compiler(resolve_compiler_library()) as base,
        base.derive({"exits": {"weft": {"options": opts}}}) as cc,
    ):
        ir = cc.compile(attention_ir("bf16", mode), exit="weft", through="cpu@panels", text=True)
    if mode == "online":
        assert b"scf.for" in ir and b"iter_args" in ir and b"tensor.extract_slice" in ir
    else:
        assert b"scf.for" not in ir
        assert ir.count(b'"kir.reduce"') == 2 and ir.count(b'"kir.tensor_contract"') == 2


def execute(backend, p, args, owners, tmp_path):
    if backend == "bangc":
        if not (Path(os.environ.get("NEUWARE_HOME", "/usr/local/neuware")) / "bin/cncc").exists():
            pytest.skip("requires CNCC and MLU")
        import torch
        from bangc_device import run

        arrays = [
            (
                x
                if isinstance(x, float)
                else (x.view(torch.int16) if x.dtype == torch.bfloat16 else x).numpy()
            )
            for x in args
        ]
        run(p, arrays)
    elif backend in ("triton", "cutile"):
        import torch

        if backend == "cutile":
            ct = pytest.importorskip("cuda.tile")
        path = tmp_path / "panel.py"
        path.write_text(p["source"])
        spec = importlib.util.spec_from_file_location("panel_kernel", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod.__name__] = mod
        try:
            spec.loader.exec_module(mod)
            row = p["rows"][0]
            params = (*args, row["rows"], row["width"])
            if backend == "triton":
                mod.kernel[tuple(p["grid"])](*params, **row["native"])
            else:
                ct.launch(torch.cuda.current_stream(), tuple(p["grid"]), mod.kernel, params)
        finally:
            sys.modules.pop(mod.__name__, None)
    else:
        if backend == "weft":
            weft = pytest.importorskip("weft_core")
            artifact = weft.compile_weftir(p["task"])
            fn = ctypes.CDLL(str(artifact.library)).owner_task_instance
        else:
            mojo = os.environ.get("MOJO_BIN") or shutil.which("mojo")
            if not mojo:
                pytest.skip("requires Mojo")
            path = tmp_path / "panel.mojo"
            path.write_text(p["source"])
            lib = tmp_path / "panel.so"
            subprocess.run(
                [mojo, "build", "--emit", "shared-lib", str(path), "-o", str(lib)], check=True
            )
            fn = ctypes.CDLL(str(lib)).owner_task
        fn.argtypes = [
            ctypes.c_float if isinstance(v, float) else ctypes.c_void_p for v in args
        ] + [ctypes.c_int64] * 2
        fn(*[v if isinstance(v, float) else v.data_ptr() for v in args], 0, owners)


@pytest.mark.parametrize("backend", ["weft", "mojo", "triton", "cutile", "bangc"])
@pytest.mark.parametrize("element,mode", [("f16", "online"), ("bf16", "log2"), ("bf16", "strict")])
def test_panel_values(backend, element, mode, tmp_path):
    torch = pytest.importorskip("torch")
    device = "cuda" if backend in ("triton", "cutile") else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    g = torch.Generator().manual_seed(123)
    dtype = torch.bfloat16 if element == "bf16" else torch.float16
    q, k, v = [torch.randn(s, generator=g).to(dtype).to(device) for s in SHAPES[:3]]
    # Force running maxima to change across panel boundaries.
    k[..., -2:, :] *= 4
    out, lse = [torch.full(s, float("nan"), device=device) for s in SHAPES[3:]]
    execute(backend, package(backend, element, mode), [q, k, v, out, lse], lse.numel(), tmp_path)
    scores = q.double() @ k.double().transpose(-1, -2)
    ref_lse = torch.logsumexp(scores, -1)
    if mode == "log2":
        ref_lse /= math.log(2)
    torch.testing.assert_close(lse.double(), ref_lse, atol=1e-5, rtol=2e-5)
    torch.testing.assert_close(out.double(), scores.softmax(-1) @ v.double(), atol=1e-5, rtol=2e-5)


@pytest.mark.parametrize("backend", ["weft", "mojo", "triton", "cutile", "bangc"])
@pytest.mark.parametrize("program", ["region_scan", "region_fold", "weighted_contract"])
def test_region_values(backend, program, tmp_path):
    torch = pytest.importorskip("torch")
    device = "cuda" if backend in ("triton", "cutile") else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    src = Path(__file__).with_name("ir").joinpath(program + ".mlir").read_bytes()
    rng = torch.Generator().manual_seed(456)

    def values(shape):
        return torch.randn(shape, generator=rng).to(device)

    if program == "region_scan":
        x = values((37,))
        out = torch.empty_like(x)
        total = torch.empty((1,), device=device)
        args = [x, out, total]
        owners = 1
    else:
        q, k, v = values((8, 4)), values((37, 4)), values((37, 5))
        out = torch.empty((8, 5), device=device)
        args = [q, k, v, out, 0.5]
        scores = (q.double() @ k.double().T) * 0.5
        if program == "weighted_contract":
            bias = values((37,))
            args.insert(3, bias)
            scores += bias.double()
            scores.masked_fill_(
                torch.arange(37, device=device)[None, :] > torch.arange(8, device=device)[:, None],
                -float("inf"),
            )
        owners = out.numel()
    opts = target_options(backend)
    opts["arguments"] = [
        None if isinstance(a, float) else dict(shape=list(a.shape), strides=list(a.stride()))
        for a in args
    ]
    with (
        Compiler(resolve_compiler_library()) as base,
        base.derive({"exits": {backend: {"options": opts}}}) as cc,
    ):
        pkg = json.loads(cc.compile(src, exit=backend))
    execute(backend, pkg, args, owners, tmp_path)
    if program == "region_scan":
        torch.testing.assert_close(out.double(), x.double().cumsum(0), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            total.double(), x.double().sum().reshape(1), atol=1e-5, rtol=1e-5
        )
    else:
        torch.testing.assert_close(
            out.double(), scores.softmax(-1) @ v.double(), atol=1e-5, rtol=2e-5
        )
