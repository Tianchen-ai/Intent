"""Exercise the C++ pipelines from structured author IR, with real bound layouts."""

import json
import math
import re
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


def _base_compiler():
    from intentdsl import _compiler_installation

    return _compiler_installation(I.library_path(resolve_compiler_library()))[0]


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
    with _base_compiler().derive({"exits": {backend: {"reuse": "vendor", "options": opts}}}) as cc:
        if through:
            return cc.compile(root, exit=backend, through=through, text=True).decode()
        return json.loads(cc.compile(root, exit=backend))


@pytest.mark.parametrize("reuse, cnnl", [("native", False), ("vendor", False), ("library", True)])
def test_bangc_enumerates_cnnl_only_for_library(reuse, cnnl):
    opts = target_options("bangc")
    opts["arguments"] = [dict(shape=[256, 256], strides=[256, 1], alias_group=i) for i in range(3)]
    with (
        Compiler(resolve_compiler_library()) as base,
        base.derive({"exits": {"bangc": {"reuse": reuse, "options": opts}}}) as cc,
    ):
        _, receipt = cc.compile_measured(I.canonical_ir(examples.gemm), exit="bangc")
    candidates = [
        event["details"].get("candidate")
        for event in receipt["events"]
        if event["action"] == "candidate"
    ]
    assert ("library-cnnl" in candidates) == cnnl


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
from examples.indexing.insertion_top_k import insertion_top_k
from test_canonical import sparse, search, formats


@I.kernel
def philox_words(
    counter: I.In[I.i64, ("N",)],
    seed: I.u64,
    bits: I.Out[I.i32, ("N",)],
    uniform: I.Out[I.f32, ("N",)],
):
    i = I.cast(counter[:], I.u64)
    bits[:] = I.bitcast(I.random_bits(seed, i), I.i32)
    uniform[:] = I.uniform(seed, i)


@I.kernel
def scaled_e5(
    a: I.In[I.f8e5m2, ("M", "G", 8)],
    sa: I.In[I.u8, ("M", "G")],
    b: I.In[I.f8e5m2, ("G", 8, "N")],
    sb: I.In[I.u8, ("N", "G")],
    out: I.Out[I.f32, ("M", "N")],
):
    out[:, :] = I.scaled_contract(
        a[:, :, :],
        sa[:, :],
        b[:, :, :],
        sb[:, :],
        lhs_format=I.e5m2,
        rhs_format=I.e5m2,
        lhs_group_size=8,
        rhs_group_size=8,
    )


OWNER_CASES = [
    (examples.place_routes, [(7, 4), (4,), (3,), (28,)], {}),
    (scaled_e5, [(3, 2, 8), (3, 2), (2, 8, 5), (5, 2), (3, 5)], {}),
    (formats, [(3, 2, 16), (3, 2), (2, 32, 5), (5, 2), (3, 5)], {}),
    (sparse, [(4, 16), (4, 8), (4, 8), (32, 3), (4, 3)], {}),
    (philox_words, [(11,), None, (11,), (11,)], {}),
    (search, [(7,), (1,)], {}),
    (insertion_top_k, [(3, 7), (3, 4), (3, 4)], {}),
    (examples.index_add_accumulate, [(7,), (7, 3), (5, 3)], {}),
    (examples.relu, [(4, 7), (4, 7)], {}),
    (examples.embedding, [(9, 3), (7,), (7, 3)], {}),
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
    torch = pytest.importorskip("torch")
    from test_examples_canonical import formals

    root = I.canonical_ir(kernel, **constants)
    # Keep the dynamic-signature lowering exercised here, including aliases and
    # explicit outputs; the public JIT also uses this emitted-package cache.
    from intentdsl.cache import compile_cached

    base = _base_compiler()
    target = base.runtime(backend, "binding.target").Target()
    device = values[0].device
    key = target.profile(device, values)
    opts = target.options(key)
    dom = base.runtime("kir", "binding.domain")
    abi = [arg for arg in formals(kernel) if not arg.get("constexpr")]
    facts = dom.arguments(abi, values)
    opts["arguments"] = facts
    emitted, receipt, _ = compile_cached(
        base, root, backend, {"reuse": "vendor", "options": opts}, target.toolchain_provenance()
    )
    data = json.loads(emitted)
    artifact = target.materialize(data)
    artifact.emitted, artifact.receipt = emitted, receipt
    outputs = [v for v, arg in zip(values, abi, strict=True) if arg["direction"] in ("Out", "InOut")]
    call = artifact.bind(values, outputs, device, dom.evaluate(data["domain"], facts), key)
    call.execute()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mlu":
        torch.mlu.synchronize(device)
    return data


@pytest.mark.parametrize("backend", EXITS)
@pytest.mark.parametrize(
    "name", ["gemm", "fp8_gemm", "mxfp4_gemm", "count_partitions", "chunk_state"]
)
def test_device_values(name, backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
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


@pytest.mark.parametrize("backend", EXITS)
def test_topk_values(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    a = torch.tensor(
        [[5, -3, 5, 4, -2, 0, 4], [-2, -1, -3, -1, -4, -5, -3], [0, 7, 1, 8, 3, 6, 8]],
        device=device,
        dtype=torch.float32,
    )
    indices = torch.full((3, 4), -2, dtype=torch.int64, device=device)
    vals = torch.full((3, 4), float("nan"), device=device)
    native(insertion_top_k, backend, [a, vals, indices])
    ref = torch.argsort(a, dim=1, descending=True, stable=True)[:, :4]
    torch.testing.assert_close(indices, ref)
    torch.testing.assert_close(vals, torch.gather(a, 1, ref))


@pytest.mark.parametrize("backend", EXITS)
@pytest.mark.parametrize("op", ["sparse", "scatter_add", "embedding"])
def test_indirect_values(backend, op):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    rng = torch.Generator().manual_seed(43)
    if op == "sparse":
        a = torch.randn((4, 16), generator=rng).half().to(device)
        b = torch.randn((32, 3), generator=rng).half().to(device)
        first = (torch.arange(32, device=device).view(4, 8) % 3).contiguous()
        second = first + 1
        dst = torch.zeros((4, 3), device=device)
        native(sparse, backend, [a, first, second, b, dst])
        dense = torch.zeros((4, 32), device=device)
        base = 4 * torch.arange(8, device=device)
        dense.scatter_(1, (base + first), a[:, ::2].float())
        dense.scatter_(1, (base + second), a[:, 1::2].float())
        ref = dense @ b.float()
    elif op == "scatter_add":
        ids = torch.tensor([0, 3, 2, 3, 2, 0, 1], dtype=torch.int32, device=device)
        x = torch.randn((7, 3), generator=rng).to(device)
        dst = torch.randn((5, 3), generator=rng).to(device)
        ref = dst.index_add(0, ids.long(), x)
        native(examples.index_add_accumulate, backend, [ids, x, dst])
    else:
        x = torch.randn((9, 3), generator=rng).bfloat16().to(device)
        idx = torch.tensor([8, 2, 0, 4, 3, 2, -2], device=device)
        ref = x[idx]
        dst = torch.empty_like(ref)
        native(examples.embedding, backend, [x, idx, dst])
    torch.testing.assert_close(dst, ref, atol=0.001, rtol=0.001)


def device_for(backend):
    import os
    import shutil
    torch = pytest.importorskip("torch")

    if backend == "bangc":
        pytest.importorskip("torch_mlu")
        if not torch.mlu.is_available():
            pytest.skip("requires MLU")
        return "mlu"
    if backend in ("triton", "cutile") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    if backend == "weft":
        pytest.importorskip("weft_core")
    if backend == "mojo" and not shutil.which(os.environ.get("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    return "cuda" if backend in ("triton", "cutile") else "cpu"


@pytest.mark.parametrize("backend", EXITS)
def test_short_circuit_search(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    for values, position in [([-5, -1, 0, -3], 2), ([-1] * 4, 4), ([0] * 4, 0)]:
        a = torch.tensor(values, device=device, dtype=torch.float32)
        result = torch.full((1,), -1, device=device, dtype=torch.int64)
        native(search, backend, [a, result])
        assert result.item() == position


@pytest.mark.parametrize("backend", EXITS)
@pytest.mark.parametrize("mixed", [True, False])
def test_mixed_scale_values(backend, mixed):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    rng = torch.Generator().manual_seed(49)
    k = formats if mixed else scaled_e5
    width = 32 if mixed else 8
    dtype = torch.float8_e4m3fn if mixed else torch.float8_e5m2
    a = torch.randn((3, 2, width), generator=rng).to(dtype).to(device)
    b = torch.randn((2, width, 5), generator=rng).to(dtype).to(device)
    if mixed:
        a = torch.randint(256, (3, 2, width // 2), generator=rng, dtype=torch.uint8).to(device)
        fp4 = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=device
        )
        av = fp4[torch.stack([a % 16, a // 16], -1).flatten(-2).long()]
    else:
        av = a.float()
    sa = torch.randint(124, 131, (3, 2), generator=rng, dtype=torch.uint8).to(device)
    sb = torch.randint(124, 131, (5, 2), generator=rng, dtype=torch.uint8).to(device)
    dst = torch.zeros((3, 5), device=device)
    ref = (av * torch.exp2(sa.float() - 127)[:, :, None]).flatten(1) @ (
        b.float() * torch.exp2(sb.float() - 127).T[:, None, :]
    ).flatten(0, 1)
    native(k, backend, [a, sa, b, sb, dst])
    torch.testing.assert_close(dst, ref)


@pytest.mark.parametrize("backend", EXITS)
def test_integer_scatter_add(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    keys = torch.tensor(
        [[0, 4, -1, 2], [1, 0, 4, 1], [2, 2, 0, 3]], device=device, dtype=torch.int32
    )
    counts = torch.tensor([4, 10, -3, 6], device=device, dtype=torch.int32)
    native(examples.count_routes, backend, [keys, counts])
    torch.testing.assert_close(counts, counts.new_tensor([7, 12, 0, 7]))
    node = "cpu" if backend in ("weft", "mojo") else "block"
    ir = compile_package(examples.count_routes, [(3, 4), (4,)], backend, through=node + "@formed")
    assert node + ".owner_atomic" in ir


@pytest.mark.parametrize("backend", EXITS)
def test_row_compaction(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    x = torch.tensor(
        [[1, 0, 0, -2, 1], [0, 0, 0, 0, 0], [2, 1, 0, 0, 3]], dtype=torch.float32, device=device
    )
    idx = torch.empty_like(x, dtype=torch.int32)
    cnt = torch.empty((3,), device=device, dtype=torch.int32)
    native(examples.nonzero, backend, [x, idx, cnt])
    wanted = torch.tensor(
        [[0, 3, 4, -1, -1], [-1, -1, -1, -1, -1], [0, 1, 4, -1, -1]],
        device=device,
        dtype=torch.int32,
    )
    torch.testing.assert_close(idx, wanted)
    torch.testing.assert_close(cnt, (x != 0).sum(1).int())


@pytest.mark.parametrize("backend", EXITS)
def test_route_tickets(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    keys = (torch.arange(28, device=device, dtype=torch.int32).reshape(7, 4) ** 2) % 3
    count = torch.bincount(keys.flatten().long(), minlength=3).int()
    offsets = torch.cat([count.new_zeros(1), count.cumsum(0).int()])
    cursors = torch.zeros(3, device=device, dtype=torch.int32)
    routes = torch.full((28,), -1, device=device, dtype=torch.int32)
    native(examples.place_routes, backend, [keys, offsets, cursors, routes])
    torch.testing.assert_close(cursors, count)
    for i in range(3):
        slots = routes[offsets[i].item() : offsets[i + 1].item()].sort().values
        wanted = (keys.flatten() == i).nonzero().flatten().int()
        torch.testing.assert_close(slots, wanted)


@I.kernel
def atomic_steps(
    cells: I.InOut[I.i32, ("N",)],
    expected: I.In[I.i32, ("N",)],
    before: I.Out[I.i32, ("N",)],
    done: I.Out[I.i32, ("N",)],
):
    for i in I.parallel(expected.dim(0)):
        loaded = I.atomic.load(cells, i, order="acquire")
        pair = I.atomic.compare_exchange(cells, i, expected[i], I.i32(8), order="acq_rel")
        before[i] = pair.old_value
        if pair.success:
            token = I.atomic.rmw(cells, i, I.i32(2), op="add")
            I.atomic.store(cells, i, token + I.i32(4), order="release")
        done[i] = loaded


@I.kernel
def atomic_count(
    counters: I.InOut[I.i32, ("B",)], ids: I.In[I.i32, ("N",)], old: I.Out[I.i32, ("N",)]
):
    for i in I.parallel(ids.dim(0)):
        old[i] = I.atomic.rmw(counters, ids[i], I.i32(1), op="add", order="acq_rel")


@pytest.mark.parametrize("backend", EXITS)
def test_atomic_sequence(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    c = torch.arange(7, device=device, dtype=torch.int32)
    inp = c.clone()
    expected = torch.where(c % 2 == 0, c, -1)
    old = torch.full_like(c, -1)
    done = torch.full_like(c, -2)
    native(atomic_steps, backend, [c, expected, old, done])
    torch.testing.assert_close(old, inp)
    torch.testing.assert_close(done, inp)
    torch.testing.assert_close(c, torch.where(inp % 2 == 0, 12, inp))


@pytest.mark.parametrize("backend", EXITS)
def test_atomic_count(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    ids = (torch.arange(17, dtype=torch.int32, device=device) ** 2) % 5
    counters = torch.zeros(5, dtype=torch.int32, device=device)
    old = torch.full_like(ids, -1)
    native(atomic_count, backend, [counters, ids, old])
    for i in range(5):
        tickets = old[ids == i].sort().values
        torch.testing.assert_close(
            tickets, torch.arange(tickets.numel(), device=device, dtype=torch.int32)
        )
        assert counters[i].item() == tickets.numel()


@I.kernel
def gemm_bias(
    x: I.In[I.f16, ("M", "K")],
    y: I.In[I.f16, ("K", "N")],
    bias: I.In[I.f32, ("N",)],
    out: I.Out[I.f32, ("M", "N")],
):
    out[:, :] = I.contract(x[:, :], y[:, :], axes=((1,), (0,)), acc=I.f32) + bias[:]


@pytest.mark.parametrize("backend", EXITS)
def test_gemm_epilogue(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    gen = torch.Generator().manual_seed(39)
    x = torch.randn((16, 32), generator=gen).half().to(device)
    y = torch.randn((32, 16), generator=gen).half().to(device)
    bias = torch.randn((16,), generator=gen).to(device)
    out = torch.empty((16, 16), device=device)
    native(gemm_bias, backend, [x, y, bias, out])
    torch.testing.assert_close(out, x.float() @ y.float() + bias, rtol=0.002, atol=0.002)


@pytest.mark.parametrize("backend", EXITS)
def test_private_counts_require_full_partitions(backend):
    node = "cpu" if backend in ("weft", "mojo") else "block"

    def form(partitions):
        return compile_package(
            examples.count_partitions,
            [(17,), (partitions, 5)],
            backend,
            span=8,
            through=node + "@formed",
        )

    partial, full = form(3), form(2)
    assert node + ".owner_space" in full
    if backend in ("triton", "cutile"):
        # Full partitions own a single bin and carry one private counter.
        # A partial partition owns the whole row and masks or guards its
        # updates at the input extent, including the last partition.
        assert 'axes = array<i64: 1, 0>' in full
        assert "iter_args" in full and "-> (i32)" in full
        assert 'axes = array<i64: 0>' in partial
        assert "arith.cmpi slt" in partial and '"block.slice_write"' in partial
        if backend == "triton":
            assert "iter_args" in partial and "-> (tensor<5xi32>)" in partial
        else:
            extent = re.search(r"(%\w+) = arith\.constant 17 : index", partial)
            assert extent
            assert re.search(rf"arith\.cmpi slt, %\w+, {re.escape(extent[1])} : index", partial)
            assert "memref.atomic_rmw addi" in partial
    elif backend == "bangc":
        assert '"block.owner_space"' in partial
        assert re.search(r'"block\.partition_counts"[^\n]+extent = 17 : i64, span = 8 : i64', partial)
        supplied = compile_package(
            examples.count_partitions, [(17,), (3, 5)], backend, span=8, through="dsa@supplied"
        )
        # The clipped input length must govern both the DMA and the count.
        extent = re.search(r"(%\w+) = arith\.constant 17 : index", supplied)
        assert extent
        end = re.search(rf"(%\w+) = arith\.minsi %\w+, {extent[1]} : index", supplied)
        assert end
        live = re.search(rf"(%\w+) = arith\.subi {end[1]}, %\w+ : index", supplied)
        assert live
        count = re.search(rf"(%\w+) = arith\.index_cast {live[1]} : index to i64", supplied)
        assert count
        read = re.search(rf'"dsa\.transfer"\((%\w+), %\w+, {count[1]}\)', supplied)
        assert read
        histogram = re.search(
            rf'"dsa\.key_histogram"\((%\w+), {read[1]}, %\w+, %\w+, %\w+, {count[1]},', supplied
        )
        assert histogram
        assert re.search(rf'"dsa\.transfer"\(%\w+, {histogram[1]}, %\w+\)', supplied)
    else:
        # A full partition reduces each bin into a scalar carry. The tail
        # partition uses all five private bins and clamps its scan at the input end.
        assert "iter_args" in full and "-> (i32)" in full
        assert "memref.alloca" not in full and "memref.store" in full
        assert '"cpu.owner_space"' in partial and "cpu.row_projection = 5" in partial
        assert re.search(r"memref\.alloca\(\) : memref<5xi32>", partial)
        assert '"cpu.buffer_store"' in partial and "memref.store" in partial
        assert '"cpu.count_keys"' not in full and '"cpu.count_keys"' not in partial
        limit = re.search(r"(%\w+) = arith\.minsi %\w+, (%\w+) : index", partial)
        assert limit
        assert f"{limit[2]} = memref.dim %arg0," in partial
        assert re.search(rf"scf\.for [^\n]+ to {re.escape(limit[1])} step ", partial)


@pytest.mark.parametrize("backend", EXITS)
def test_histogram_stages(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    x = torch.tensor(
        [-0.75, 1.5, 2, 1, 4, 0, 2, 3, 1, 2, 0, 4, 1, 3, -1.25, 7, 2],
        dtype=torch.float32,
        device=device,
    )
    if backend == "bangc":
        # A DMA running past the logical extent would count these extra zeros.
        x = torch.cat((x, x.new_zeros(7)))[: x.numel()]
    parts = torch.empty((3, 5), dtype=torch.int32, device=device)
    out = parts.new_empty(5)
    native(examples.count_partitions, backend, [x, parts], span=8)
    if backend == "bangc":
        torch.testing.assert_close(
            parts, parts.new_tensor([[2, 2, 2, 1, 1], [1, 2, 1, 1, 1], [0, 0, 1, 0, 0]])
        )
    native(examples.merge_counts, backend, [parts, out])
    keys = x.long()
    torch.testing.assert_close(
        out, torch.bincount(keys[(keys >= 0) & (keys < 5)], minlength=5).int()
    )


@I.kernel
def mx_e5_mma(
    a: I.In[I.f8e5m2, ("M", "G", 32)],
    sa: I.In[I.u8, ("M", "G")],
    b: I.In[I.f8e5m2, ("G", 32, "N")],
    sb: I.In[I.u8, ("N", "G")],
    out: I.Out[I.f32, ("M", "N")],
):
    out[:, :] = I.scaled_contract(
        a[:, :, :],
        sa[:, :],
        b[:, :, :],
        sb[:, :],
        lhs_format=I.e5m2,
        rhs_format=I.e5m2,
        lhs_group_size=32,
        rhs_group_size=32,
    )


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_native_e5m2_mma(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    gen = torch.Generator().manual_seed(19)
    a = torch.randn((32, 4, 32), generator=gen).to(torch.float8_e5m2).to(device)
    b = torch.randn((4, 32, 64), generator=gen).to(torch.float8_e5m2).to(device)
    sa = torch.full((32, 4), 126, dtype=torch.uint8, device=device)
    sb = torch.full((64, 4), 129, dtype=torch.uint8, device=device)
    dst = torch.empty((32, 64), device=device)
    p = native(mx_e5_mma, backend, [a, sa, b, sb, dst])
    assert ("tl.dot_scaled" if backend == "triton" else "ct.mma_scaled") in p["source"]
    torch.testing.assert_close(
        dst, (a.float().flatten(1) @ b.float().flatten(0, 1)) * 2, rtol=0.003, atol=0.003
    )


@I.kernel
def mixed_fp8_mma(
    a: I.In[I.f8e5m2, ("M", "G", 32)],
    sa: I.In[I.u8, ("M", "G")],
    b: I.In[I.f8e4m3fn, ("G", 32, "N")],
    sb: I.In[I.u8, ("N", "G")],
    out: I.Out[I.f32, ("M", "N")],
):
    out[:, :] = I.scaled_contract(
        a[:, :, :],
        sa[:, :],
        b[:, :, :],
        sb[:, :],
        lhs_format=I.e5m2,
        rhs_format=I.e4m3,
        lhs_group_size=32,
        rhs_group_size=32,
    )


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_mixed_fp8_mma(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    gen = torch.Generator().manual_seed(91)
    a = torch.randn((32, 4, 32), generator=gen).to(torch.float8_e5m2).to(device)
    b = torch.randn((4, 32, 64), generator=gen).to(torch.float8_e4m3fn).to(device)
    sa = torch.full((32, 4), 128, dtype=torch.uint8, device=device)
    sb = torch.full((64, 4), 126, dtype=torch.uint8, device=device)
    dst = torch.empty((32, 64), device=device)
    p = native(mixed_fp8_mma, backend, [a, sa, b, sb, dst])
    if backend == "triton":
        assert any(
            "'e5m2'" in line and "'e4m3'" in line
            for line in p["source"].splitlines()
            if "tl.dot_scaled" in line
        )
    else:
        assert "ct.mma(" in p["source"]
        assert "ct.mma_scaled(" not in p["source"]
    torch.testing.assert_close(
        dst, a.float().flatten(1) @ b.float().flatten(0, 1), rtol=0.003, atol=0.003
    )


@I.kernel
def initialized_contract(
    a: I.In[I.i32, ("M", "G", "K")],
    b: I.In[I.i32, ("K", "G", "N")],
    initial: I.In[I.i32, ("M", "N")],
    out: I.Out[I.i32, ("M", "N")],
):
    I.require(a.dim(1) == b.dim(1))
    out[:, :] = I.contract(
        a[:, :, :], b[:, :, :], axes=((1, 2), (1, 0)), acc=I.i32, init=initial[:, :]
    )


@pytest.mark.parametrize("backend", EXITS)
def test_initialized_contract(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    a = (torch.arange(24, device=device, dtype=torch.int32) - 7).reshape(2, 3, 4)
    b = (torch.arange(60, device=device, dtype=torch.int32) - 18).reshape(4, 3, 5)
    initial = (torch.arange(10, device=device, dtype=torch.int32) + 61).reshape(2, 5)
    out = torch.empty_like(initial)
    expected = (a[:, :, :, None] * b.transpose(0, 1)[None, :, :, :]).sum((1, 2)).int() + initial
    native(initialized_contract, backend, [a, b, initial, out])
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("backend", EXITS)
def test_invalid_contract_extent(backend):
    with pytest.raises(ValueError, match="incompatible bound contraction dimensions"):
        compile_package(initialized_contract, [(2, 3, 4), (5, 3, 5), (2, 5), (2, 5)], backend)


@I.kernel
def sliced_buffer(x: I.In[I.f32, ("M", 8)], out: I.Out[I.f32, ("M", 8)]):
    for row in I.parallel(x.dim(0)):
        a = I.buffer((8,), I.f32, init=0)
        a[:] = x[row, :]
        before = a[:]
        a[1:7:2] = before[0:6:2]
        out[row, :] = a[:] + before


@pytest.mark.parametrize("backend", EXITS)
def test_buffer_snapshots(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    x = torch.arange(24, dtype=torch.float32, device=device).reshape(3, 8)
    out = torch.empty_like(x)
    ref = x.clone()
    ref[:, 1:7:2] = x[:, 0:6:2]
    native(sliced_buffer, backend, [x, out])
    torch.testing.assert_close(out, ref + x)


@pytest.mark.parametrize("backend", EXITS)
def test_sparse_unselected_nan(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    a = torch.ones((3, 16), device=device, dtype=torch.float16)
    first = torch.zeros((3, 8), device=device, dtype=torch.int64)
    second = first + 1
    first[1, :] = 2
    second[1, :] = 3
    b = torch.ones((32, 5), device=device, dtype=torch.float16)
    b[2, 0] = float("nan")
    b[3, 1] = float("inf")
    out = torch.empty((3, 5), device=device)
    package = native(sparse, backend, [a, first, second, b, out])
    if backend in ("triton", "cutile"):
        assert ("tl.dot(" if backend == "triton" else "ct.mma(") in package["source"]
    elif backend == "bangc":
        assert "__bang_conv(" in package["source"]
    ref = torch.full_like(out, 16.0)
    ref[1, 0] = float("nan")
    ref[1, 1] = float("inf")
    torch.testing.assert_close(out, ref, equal_nan=True)


@pytest.mark.parametrize("backend", ["mojo", "weft"])
def test_cpu_batched_bf16(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    rng = torch.Generator().manual_seed(104)
    a, b = [
        torch.randint(-3, 4, (2, 64, 64), generator=rng, device=device).to(torch.bfloat16)
        for _ in range(2)
    ]
    out = torch.empty_like(a)
    native(examples.batched_gemm, backend, [a, b, out])
    torch.testing.assert_close(out, (a.double() @ b.double()).bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["mojo", "weft"])
def test_sparse_cpu_row_tail(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    rng = torch.Generator().manual_seed(304)
    a = torch.randn(3, 16, generator=rng).to(device, torch.float16)
    b = torch.randn(32, 37, generator=rng).to(device, torch.float16)
    first = torch.randint(0, 4, (3, 8), generator=rng, device=device)
    second = (first + 1) % 4
    idx = torch.stack([first, second], -1) + 4 * torch.arange(8, device=device)[:, None]
    expected = (a.float()[:, :, None] * b[idx.reshape(3, 16)].float()).sum(1)
    out = torch.empty_like(expected)
    p = native(sparse, backend, [a, first, second, b, out])
    torch.testing.assert_close(out, expected)
    if backend == "weft":
        assert "!weft_kernel.value<f16,[37]" in p["task"]
    else:
        assert "SIMD[DType.float32,64]" in p["source"].replace(" ", "")


@I.kernel
def gcd_rows(a: I.In[I.i32, ("N",)], b: I.In[I.i32, ("N",)], out: I.Out[I.i32, ("N",)]):
    for i in I.parallel(a.dim(0)):
        x = a[i]
        y = b[i]
        while y != 0:
            x, y = y, x % y
        out[i] = x


@pytest.mark.parametrize("backend", EXITS)
def test_divergent_while(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    x = torch.tensor([34, 144, 0, 0, 93, 12, 8], device=device, dtype=torch.int32)
    y = torch.tensor([21, 0, 0, 11, 15, 72, 6], device=device, dtype=torch.int32)
    dst = torch.full_like(x, -1)
    native(gcd_rows, backend, [x, y, dst])
    torch.testing.assert_close(dst, torch.gcd(x, y))


@I.kernel
def while_private(x: I.In[I.i32, ("N",)], out: I.Out[I.i32, ("N",)]):
    for row in I.parallel(x.dim(0)):
        a = I.buffer((1,), I.i32, init=0)
        while a[0] < x[row]:
            a[0] = a[0] + I.i32(2)
        out[row] = a[0]


@pytest.mark.parametrize("backend", EXITS)
def test_while_private_state(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    x = torch.tensor([3, -2, 0, 7, 6], device=device, dtype=torch.int32)
    out = torch.full_like(x, -1)
    native(while_private, backend, [x, out])
    torch.testing.assert_close(out, torch.tensor([4, 0, 0, 8, 6], device=device, dtype=torch.int32))


@pytest.mark.parametrize("backend", EXITS)
def test_attention_example(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    gen = torch.Generator().manual_seed(72)
    q, k, v = [
        torch.randn(shape, generator=gen).to(device=device, dtype=torch.bfloat16)
        for shape in [(1, 2, 3, 4), (1, 1, 4, 4), (1, 1, 4, 5)]
    ]
    scale = 0.75
    scores = (q.float() @ k.float().transpose(-1, -2)) * scale
    mask = torch.arange(3, device=device)[:, None] >= torch.arange(4, device=device)[None, :]
    scores = scores.masked_fill(~mask, -float("inf"))
    weights = torch.exp(scores - scores.amax(-1, keepdim=True))
    ref = ((weights.bfloat16().float() @ v.float()) / weights.sum(-1, keepdim=True)).bfloat16()
    out = torch.zeros_like(ref)
    native(examples.attention, backend, [q, k, v, out, scale])
    torch.testing.assert_close(out, ref, atol=0.016, rtol=0.016)


@I.kernel
def masked_read(data: I.In[I.f32, ("M",)], keys: I.In[I.i32, ("N",)], out: I.Out[I.f32, ("N",)]):
    k = keys[:]
    out[:] = I.gather(data, k, (k >= 0) & (k < I.cast(data.dim(0), I.i32)), I.f32(-7))


@pytest.mark.parametrize("backend", EXITS)
def test_masked_gather(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    values = torch.tensor([3.0, -9.0, 6.0], device=device)
    keys = torch.tensor([-100, 2, 1, 0, 4, 2, 2**30], dtype=torch.int32, device=device)
    out = torch.zeros(7, device=device)
    native(masked_read, backend, [values, keys, out])
    torch.testing.assert_close(
        out, torch.tensor([-7, 6, -9, 3, -7, 6, -7], dtype=torch.float32, device=device)
    )


def philox_reference(seed, index):
    mask = 2**32 - 1
    a, b, c, d = (index // 4) & mask, index >> 34, 0, 0
    k0, k1 = seed & mask, seed >> 32
    for _ in range(10):
        hi_a, lo_a = divmod(a * 0xD2511F53, 2**32)
        hi_c, lo_c = divmod(c * 0xCD9E8D57, 2**32)
        a, b, c, d = hi_c ^ b ^ k0, lo_c, hi_a ^ d ^ k1, lo_a
        k0, k1 = (k0 + 0x9E3779B9) & mask, (k1 + 0xBB67AE85) & mask
    return (a, b, c, d)[index % 4]


@pytest.mark.parametrize("backend", EXITS)
def test_philox_words(backend):
    torch = pytest.importorskip("torch")

    device = device_for(backend)
    seed = 0x12345678ABCDEF
    indices = [0, 1, 2, 3, 4, 5, 2**34 - 1, 2**34, 2**34 + 1, 2**34 + 2, 2**34 + 3]
    ref = [philox_reference(seed, i) for i in indices]
    counters = torch.tensor(indices, dtype=torch.int64, device=device)
    bits = torch.zeros_like(counters, dtype=torch.int32)
    uniform = torch.zeros_like(counters, dtype=torch.float32)
    native(philox_words, backend, [counters, seed, bits, uniform])
    assert bits.tolist() == [v if v < 2**31 else v - 2**32 for v in ref]
    assert uniform.tolist() == [(v >> 8) * 2**-24 for v in ref]
