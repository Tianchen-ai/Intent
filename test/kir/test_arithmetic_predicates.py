"""Compile exact MLIR integer and IEEE comparisons through real exit pipelines."""

import ctypes
import json

import numpy as np
import pytest
from compilerinfra import Compiler

from conftest import resolve_compiler_library
from test_elementwise_lowering import target_options


def arith_ir(op):
    predicate = op.startswith(("cmpi.", "cmpf."))
    src = "f32" if op.startswith("cmpf.") else "i32"
    args = [
        dict(name=name, dtype=t, dims=["N"], direction=direction)
        for name, t, direction in (("a", src, "In"), ("b", src, "In"), ("out", "i32", "Out"))
    ]
    abi = json.dumps(json.dumps(args)).replace(r"\"", r"\22")
    if op.startswith("u8."):
        expr = "%xb = arith.trunci %x : i32 to i8\n%yb = arith.trunci %y : i32 to i8\n"
        if op == "u8.uge":
            expr += "%p = arith.cmpi uge, %xb, %yb : i8\n%r = arith.extui %p : i1 to i32"
        else:
            expr += "%z = arith.shrui %xb, %yb : i8\n%r = arith.extui %z : i8 to i32"
    elif predicate:
        name, pred = op.split(".")
        expr = f"%p = arith.{name} {pred}, %x, %y : {src}\n%r = arith.extui %p : i1 to i32"
    elif op == "extui":
        expr = "%byte = arith.trunci %x : i32 to i8\n%r = arith.extui %byte : i8 to i32"
    else:
        expr = f"%r = arith.{op} %x, %y : i32"
    return f"""module {{ func.func @exact(%a: memref<?x{src}>, %b: memref<?x{src}>, %out: memref<?xi32>) attributes {{kir.abi = {abi}, kir.domain_arg = 2 : i64}} {{
      "kir.owner_space"(%out) ({{
      ^bb0(%i: index):
        %x = memref.load %a[%i] : memref<?x{src}>
        %y = memref.load %b[%i] : memref<?x{src}>
        {expr}
        memref.store %r, %out[%i] : memref<?xi32>
        "kir.end"() : () -> ()
      }}) {{axes = array<i64: 0>}} : (memref<?xi32>) -> ()
      return
    }} }}""".encode()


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
