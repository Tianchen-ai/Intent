"""Exercise the C++ pipelines from structured author IR, with real bound layouts."""

import json
import math
from pathlib import Path

import examples
import intentdsl as I
import pytest
from compilerinfra import Compiler
from conftest import resolve_compiler_library
from test_elementwise_lowering import target_options

EXITS = ("triton", "cutile", "weft", "mojo", "bangc")
SHAPES = {
    "gemm": [(16, 32), (32, 16), (16, 16)],
    "gemm_nt": [(16, 32), (16, 32), (16, 16)],
    "batched_gemm": [(2, 16, 32), (2, 32, 16), (2, 16, 16)],
    "fp8_gemm": [(16, 2, 32), (16, 2), (2, 32, 16), (2, 16), (16, 16)],
    "mxfp4_gemm": [(16, 2, 16), (16, 2), (2, 16, 16), (2, 16), (16, 16)],
}


def compile_package(kernel, shapes, backend, *, dimensions=None, through=None, **constants):
    root = I.canonical_ir(kernel, dimensions=dimensions, **constants)
    opts = target_options(backend)
    opts["arguments"] = [
        (
            None
            if s is None
            else dict(
                shape=list(s), strides=[math.prod(s[i + 1 :]) for i in range(len(s))], alias_group=j
            )
        )
        for j, s in enumerate(shapes)
    ]
    with (
        Compiler(resolve_compiler_library()) as base,
        base.derive({"exits": {backend: {"reuse": "vendor", "options": opts}}}) as cc,
    ):
        if through:
            return cc.compile(root, exit=backend, through=through, text=True).decode()
        return json.loads(cc.compile(root, exit=backend))


@pytest.mark.parametrize("backend", EXITS)
@pytest.mark.parametrize("name", SHAPES)
def test_matrix_pipeline(backend, name):
    k = getattr(examples, name)
    kwargs = {}
    node = "cpu" if backend in ("weft", "mojo") else "block"
    ir = compile_package(k, SHAPES[name], backend, through=node + "@formed", **kwargs)
    assert node + ".matrix_domain" in ir
    p = compile_package(k, SHAPES[name], backend, **kwargs)
    assert p.get("source") or p.get("task")


from examples.recurrences.chunk_state import chunk_state

OWNER_CASES = [
    (examples.relu_f32, [(4, 7), (4, 7)], {}),
    (examples.softmax, [(4, 7), (4, 7)], {}),
    (examples.count_partitions, [(17,), (3, 5)], {"span": 8}),
    (examples.merge_counts, [(3, 5), (5,)], {}),
    (chunk_state, [(2, 5, 4), (2, 5, 3), (2, 5), (2, 5), (2, 4, 3)], {}),
]


@pytest.mark.parametrize("backend", EXITS)
@pytest.mark.parametrize(
    "kernel,shapes,constants", OWNER_CASES, ids=[v[0].name for v in OWNER_CASES]
)
def test_structured_owners(backend, kernel, shapes, constants):
    p = compile_package(kernel, shapes, backend, **constants)
    assert p.get("source") or p.get("task")


def native(kernel, backend, values, **constants):
    import torch

    root = I.canonical_ir(kernel, **constants)
    with Compiler(resolve_compiler_library()) as base:
        target = base.runtime(backend, "binding.target").Target()
        device = values[0].device
        key = target.profile(device, values)
        opts = target.options(key)
        facts = [
            (
                dict(shape=list(v.shape), strides=list(v.stride()), alias_group=i)
                if isinstance(v, torch.Tensor)
                else None
            )
            for i, v in enumerate(values)
        ]
        opts["arguments"] = facts
        with base.derive({"exits": {backend: {"reuse": "vendor", "options": opts}}}) as cc:
            data = json.loads(cc.compile(root, exit=backend))
        dom = base.runtime("kir", "binding.domain")
        a = target.materialize(data)
        outputs = [v for v, abi in zip(values, data["abi"]) if abi["direction"] in ("Out", "InOut")]
        c = a.bind(values, outputs, device, dom.evaluate(data["domain"], facts), key)
        c.compile()
        c.execute()
        if device.type == "cuda":
            torch.cuda.synchronize(device)


@pytest.mark.parametrize("backend", ["weft", "mojo", "triton", "cutile"])
@pytest.mark.parametrize(
    "name", ["gemm", "fp8_gemm", "mxfp4_gemm", "count_partitions", "chunk_state"]
)
def test_device_values(name, backend):
    import torch

    device = "cuda" if backend in ("triton", "cutile") else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    if backend == "weft":
        pytest.importorskip("weft_core")
    if backend == "mojo":
        import os, shutil

        if not shutil.which(os.environ.get("INTENT_MOJO", "mojo")):
            pytest.skip("requires Mojo")
    gen = torch.Generator().manual_seed(105)

    def rand(shape, dtype=torch.float32):
        return torch.randn(shape, generator=gen).to(dtype=dtype, device=device)

    k = getattr(examples, name, None)
    constants = {}
    if name == "gemm":
        a, b = [rand(s, torch.float16) for s in SHAPES[name][:2]]
        expected = (a.float() @ b.float()).half()
        args = [a, b]
    elif name in ("fp8_gemm", "mxfp4_gemm"):
        shapes = SHAPES[name]
        # Two groups use reciprocal powers of two in opposite scale slots.
        sa = (
            torch.tensor([128, 126], device=device, dtype=torch.uint8)
            .expand(shapes[1])
            .contiguous()
        )
        sb = (
            torch.tensor([127, 129], device=device, dtype=torch.uint8)[:, None]
            .expand(shapes[3])
            .contiguous()
        )
        if name == "fp8_gemm":
            a, b = [rand(shapes[i]).to(torch.float8_e4m3fn) for i in (0, 2)]
            expected = (a.float() * torch.tensor([2.0, 0.5], device=device)[None, :, None]).flatten(
                1
            ) @ (b.float() * torch.tensor([1.0, 4.0], device=device)[:, None, None]).flatten(0, 1)
        else:
            a = torch.full(shapes[0], 0x32, device=device, dtype=torch.uint8)
            b = torch.full(shapes[2], 0x24, device=device, dtype=torch.uint8)
            expected = torch.full(shapes[4], 16 * (1 * 2 + 1.5 * 1) * 4, device=device)
        args = [a, sa, b, sb]
    elif name == "count_partitions":
        a = torch.tensor(
            [-2, 0, 0, 2, 4, 5, 1, 2, 2, 2, 3, 7, 4, 1, 0, 2, 3], dtype=torch.float32, device=device
        )
        constants = {"span": 8}
        expected = torch.stack(
            [
                torch.tensor(
                    [(chunk == i).sum().item() for i in range(5)], dtype=torch.int32, device=device
                )
                for chunk in a.split(8)
            ]
        )
        args = [a]
    else:
        k = chunk_state
        a, b, d, p = [rand(s) for s in OWNER_CASES[-1][1][:-1]]
        expected = a.transpose(1, 2) @ ((torch.exp(p[:, -1:] - p) * d)[:, :, None] * b)
        args = [a, b, d, p]
    out = torch.empty_like(expected)
    native(k, backend, [*args, out], **constants)
    torch.testing.assert_close(out, expected, rtol=0.002, atol=0.002)
