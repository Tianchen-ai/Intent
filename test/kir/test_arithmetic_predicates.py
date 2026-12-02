"""Compile exact MLIR integer and IEEE comparisons through real exit pipelines."""

import ctypes
import json

import numpy as np
import pytest
from compilerinfra import Compiler

from conftest import resolve_compiler_library
from test_elementwise_lowering import target_options


import intentdsl as I


@I.kernel
def round_even_bits(x: I.In[I.f32, ("N",)], out: I.Out[I.i32, ("N",)]):
    out[:] = I.bitcast(I.rint(x[:]), I.i32)


def test_weft_binary32_round_even_bits():
    import torch
    from test_structured_ops_e2e import native

    x = torch.tensor([-float("inf"), -2.5, -1.5, -0.5, -0.0, 0.0, 0.5,
                      1.5, 2.5, 8388607.5, 8388608, float("inf"), float("nan")])
    out = torch.empty_like(x, dtype=torch.int32)
    package = native(round_even_bits, "weft", [x, out])
    assert "f64" not in package["task"]
    assert torch.equal(out, x.round().view(torch.int32))


@I.kernel
def float_compare(a: I.In[I.f32, ("N",)], b: I.In[I.f32, ("N",)], out: I.Out[I.i32, ("N",)],
                  code: I.Constexpr[I.index], unordered: I.Constexpr[I.bool]):
    x = a[:]
    y = b[:]
    nan = I.isnan(x) | I.isnan(y)
    if code == 0:
        p = x == y
    elif code == 1:
        p = x != y
    elif code == 2:
        p = x < y
    elif code == 3:
        p = x <= y
    elif code == 4:
        p = x > y
    elif code == 5:
        p = x >= y
    elif code == 6:
        p = ~nan
    elif code == 7:
        p = nan
    elif code == 8:
        p = nan | ~nan
    else:
        p = nan & ~nan
    if code < 6:
        if unordered:
            p = nan | p
        else:
            p = ~nan & p
    out[:] = I.cast(p, I.i32)


@I.kernel
def integer_op(a: I.In[I.i32, ("N",)], b: I.In[I.i32, ("N",)], out: I.Out[I.i32, ("N",)],
               code: I.Constexpr[I.index]):
    x = a[:]
    y = b[:]
    u = I.bitcast(x, I.u32)
    v = I.bitcast(y, I.u32)
    if code == 0:
        z = (x - x % y) // y
    elif code == 1:
        z = x % y
    elif code == 2:
        z = x // y
    elif code == 3:
        z = I.ceildiv(x, y)
    elif code == 4:
        z = I.bitcast(u // v, I.i32)
    elif code == 5:
        z = I.bitcast(u % v, I.i32)
    elif code == 6:
        z = I.bitcast(u >> v, I.i32)
    elif code == 7:
        z = I.cast(I.cast(x, I.u8), I.i32)
    elif code == 8:
        z = I.cast(I.cast(x,I.u8) >= I.cast(y,I.u8), I.i32)
    elif code == 9:
        z = I.cast(I.cast(x,I.u8) >> I.cast(y,I.u8), I.i32)
    elif code == 10:
        z = I.cast(u < v, I.i32)
    elif code == 11:
        z = I.cast(u <= v, I.i32)
    elif code == 12:
        z = I.cast(u > v, I.i32)
    else:
        z = I.cast(u >= v, I.i32)
    out[:] = z


@pytest.mark.parametrize("stage", ["kir@imported", "kir@canonical"])
def test_kir_requires_structured_signature(stage):
    source = I.canonical_ir(integer_op, code=1)
    assert b"kir.structured" in source
    with Compiler(resolve_compiler_library()) as cc:
        assert b"kir.structured" in cc.compile(source, exit="weft", through=stage, text=True)
        with pytest.raises(ValueError, match="expected canonical structured KIR"):
            cc.compile(source.replace(b"kir.structured, ", b"", 1), exit="weft", through=stage)


def arith_ir(op):
    if op.startswith("cmpf."):
        pred = op[5:]
        if pred in ("ord","uno","true","false"):
            code = 6 + ("ord","uno","true","false").index(pred)
        else:
            code = ("eq","ne","lt","le","gt","ge").index(pred[1:])
        return I.canonical_ir(float_compare,code=code,unordered=pred.startswith("u"))
    return I.canonical_ir(integer_op,code=OPERATIONS.index(op))


OPERATIONS = (
    "divsi",
    "remsi",
    "floordivsi",
    "ceildivsi",
    "divui",
    "remui",
    "shrui",
    "extui",
    "u8.uge",
    "u8.shrui",
    *("cmpi." + p for p in ("ult", "ule", "ugt", "uge")),
    *(
        "cmpf." + p
        for p in (
            "oeq",
            "one",
            "olt",
            "ole",
            "ogt",
            "oge",
            "ord",
            "ueq",
            "une",
            "ult",
            "ule",
            "ugt",
            "uge",
            "uno",
            "true",
            "false",
        )
    ),
)


def cases(op):
    if op.startswith("cmpf."):
        values = np.array([np.nan, np.inf, -np.inf, 0, -0.0, 1, -1], dtype="f")
        a, b = np.repeat(values, len(values)), np.tile(values, len(values))
        unordered = np.isnan(a) | np.isnan(b)
        p = op[5:]
        special = {
            "ord": ~unordered,
            "uno": unordered,
            "true": np.ones_like(unordered),
            "false": np.zeros_like(unordered),
        }
        if p in special:
            result = special[p]
        else:
            cmp = dict(
                eq=np.equal,
                ne=np.not_equal,
                lt=np.less,
                le=np.less_equal,
                gt=np.greater,
                ge=np.greater_equal,
            )[p[1:]](a, b)
            result = (unordered | cmp) if p[0] == "u" else (~unordered & cmp)
        return a, b, result.astype("i")
    a = np.array([-7, -7, 7, 7, -8, 8, 128, 255, -2147483648, 2147483647, 0], dtype="i")
    b = np.array([3, -3, 3, -3, 4, -4, 2, 255, 3, -1, 1], dtype="i")
    u, v = a.view("I"), b.view("I")
    if op == "u8.uge":
        result = (u & 255) >= (v & 255)
    elif op == "u8.shrui":
        b = b & 7
        result = (u & 255) >> b.view("I")
    elif op == "shrui":
        b = b & 31
        result = u >> b.view("I")
    elif op in ("extui", "divui", "remui"):
        result = {"extui": u & 255, "divui": u // v, "remui": u % v}[op]
    elif op.startswith("cmpi."):
        result = dict(ult=np.less, ule=np.less_equal, ugt=np.greater, uge=np.greater_equal)[op[5:]](
            u, v
        )
    else:
        q = np.trunc(a.astype("d") / b).astype("i")
        result = {
            "divsi": q,
            "remsi": a - q * b,
            "floordivsi": a // b,
            "ceildivsi": -((-a.astype("q")) // b),
        }[op]
    return a, b, result.astype("i")


def compiled(exit_name, op, size):
    opts = target_options(exit_name)
    opts["arguments"] = [dict(shape=[size], strides=[1])] * 3
    with (
        Compiler(resolve_compiler_library()) as base,
        base.derive({"exits": {exit_name: {"options": opts}}}) as cc,
    ):
        return json.loads(cc.compile(arith_ir(op), exit=exit_name))


@pytest.mark.parametrize("exit_name", ("triton", "cutile", "mojo", "weft", "bangc"))
@pytest.mark.parametrize("op", OPERATIONS)
def test_exact_callable(exit_name, op):
    package = compiled(exit_name, op, len(cases(op)[0]))
    assert package["task"] if exit_name == "weft" else package["source"]


@pytest.mark.parametrize("op", OPERATIONS)
def test_bangc_exact_native(op):
    import os
    from pathlib import Path

    if not (Path(os.environ.get("NEUWARE_HOME", "/usr/local/neuware")) / "bin/cncc").exists():
        pytest.skip("requires CNCC and MLU")
    from bangc_device import run

    a, b, expected = cases(op)
    out = np.full_like(expected, -99)
    run(compiled("bangc", op, len(a)), [a, b, out])
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("op", OPERATIONS)
def test_weft_exact_native(op):
    weft = pytest.importorskip("weft_core")
    a, b, expected = cases(op)
    package = compiled("weft", op, len(a))
    artifact = weft.compile_weftir(package["task"])
    kernel = ctypes.CDLL(str(artifact.library)).owner_task_instance
    kernel.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_size_t] * 2
    out = np.empty_like(expected)
    kernel(a.ctypes.data, b.ctypes.data, out.ctypes.data, 0, len(a))
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("op", OPERATIONS)
@pytest.mark.parametrize("backend", ("triton", "cutile", "mojo"))
def test_exact_native(backend, op, tmp_path):
    import importlib.util
    import os
    import shutil
    import subprocess
    import sys

    a, b, expected = cases(op)
    package = compiled(backend, op, len(a))
    if backend == "mojo":
        mojo = os.environ.get("MOJO_BIN") or shutil.which("mojo")
        if not mojo:
            pytest.skip("requires Mojo SDK")
        src = tmp_path / "exact.mojo"
        src.write_text(package["source"])
        library = tmp_path / "exact.so"
        subprocess.run(
            [mojo, "build", "--emit", "shared-lib", str(src), "-o", str(library)], check=True
        )
        fn = ctypes.CDLL(str(library)).owner_task
        fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 2
        out = np.empty_like(expected)
        fn(a.ctypes.data, b.ctypes.data, out.ctypes.data, 0, len(a))
    else:
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        if backend == "cutile":
            ct = pytest.importorskip("cuda.tile")
        else:
            pytest.importorskip("triton")
        src = tmp_path / "exact_kernel.py"
        src.write_text(package["source"])
        name = "exact_" + backend + "_" + op.replace(".", "_")
        spec = importlib.util.spec_from_file_location(name, src)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
            args = [torch.from_numpy(v).cuda() for v in (a, b, np.empty_like(expected))]
            config = package["rows"][0]
            params = (*args, config["rows"], config["width"])
            grid = tuple(package["grid"])
            if backend == "cutile":
                ct.launch(torch.cuda.current_stream(), grid, mod.kernel, params)
            else:
                mod.kernel[grid](*params, **config["native"])
            out = args[2].cpu().numpy()
        finally:
            sys.modules.pop(name, None)
    np.testing.assert_array_equal(out, expected)
