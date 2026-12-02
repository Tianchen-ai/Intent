"""Capture and execute the FP32 trigonometric and base-2 logarithm operations."""

import os
import shutil

import pytest


@pytest.mark.parametrize("backend", ["triton", "cutile", "mojo"])
@pytest.mark.parametrize("form", ["row", "scalar", "ordered_row"])
def test_unary_math(backend, form):
    from conftest import resolve_compiler_library
    import intentdsl as I

    torch = pytest.importorskip("torch")
    if backend == "mojo":
        if not (os.environ.get("INTENT_MOJO") or shutil.which("mojo")):
            pytest.skip("requires Mojo compiler")
        device = "cpu"
    else:
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA device")
        pytest.importorskip("cuda.tile" if backend == "cutile" else "triton")
        device = "cuda"

    @I.kernel
    def row(
        x: I.In[I.f32, ("M", "N")],
        s: I.Out[I.f32, ("M", "N")],
        c: I.Out[I.f32, ("M", "N")],
        l: I.Out[I.f32, ("M", "N")],
    ):
        for m in I.parallel(x.dim(0)):
            v = x[m, :]
            s[m, :] = I.sin(v)
            c[m, :] = I.cos(v)
            l[m, :] = I.log2(v)

    @I.kernel
    def scalar(
        x: I.In[I.f32, ("M", "N")],
        s: I.Out[I.f32, ("M", "N")],
        c: I.Out[I.f32, ("M", "N")],
        l: I.Out[I.f32, ("M", "N")],
    ):
        for m in I.parallel(x.dim(0)):
            for n in I.parallel(x.dim(1)):
                v = x[m, n]
                s[m, n] = I.sin(v)
                c[m, n] = I.cos(v)
                l[m, n] = I.log2(v)

    @I.kernel
    def ordered_row(
        x: I.In[I.f32, ("B", "M", "N")],
        s: I.Out[I.f32, ("B", "M", "N")],
        c: I.Out[I.f32, ("B", "M", "N")],
        l: I.Out[I.f32, ("B", "M", "N")],
    ):
        for b in I.parallel(x.dim(0)):
            for m in I.parallel(x.dim(1)):
                v = x[b, m, :]
                s[b, m, :] = I.sin(v)
                c[b, m, :] = I.cos(v)
                l[b, m, :] = I.log2(v)

    x = torch.tensor(
        [-1e20, -1.0, -0.0, 0.0, 2.0**-149, 0.5, 1., 2., 8., 1e20,
         float("-inf"), float("inf"), float("nan")],
        dtype=torch.float32,
        device=device,
    ).repeat(3, 5)
    if form == "ordered_row":
        x = x.repeat(2, 1, 1)
    outputs = tuple(torch.full_like(x, 12345.0) for _ in range(3))
    definition = {"row": row, "scalar": scalar, "ordered_row": ordered_row}[form]
    call = I.jit(definition, backend=backend, library=resolve_compiler_library())
    root = call.compiler.root_ir(definition.source).decode()
    dialect = "kir" if form == "row" else "math"
    for op in ("sin", "cos", "log2"):
        assert f"{dialect}.{op}" in root

    call(x, *outputs)
    for actual, reference in zip(outputs, (torch.sin, torch.cos, torch.log2)):
        expected = reference(x.cpu().double()).float()
        torch.testing.assert_close(
            actual.cpu(), expected, rtol=1e-6, atol=1e-7, equal_nan=True
        )
    assert torch.equal(torch.signbit(outputs[0][x == 0]), torch.signbit(x[x == 0]))
