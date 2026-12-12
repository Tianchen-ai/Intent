"""Run the shared example oracles on the required CPU pipeline."""

from functools import partial
import json
from pathlib import Path
import sys
import shutil
import os

import pytest
import intentdsl as I
from compilerinfra import Compiler
from conftest import resolve_compiler_library

# The corpus oracle and its sibling fixtures live in the KIR test directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kir"))
try:
    from test_full_corpus_e2e import OBJECTS, execute, make_case
    from test_elementwise_lowering import target_options
finally:
    sys.path.pop(0)


@pytest.fixture(scope="module")
def layout():
    with Compiler(resolve_compiler_library()) as compiler:
        return compiler.describe()


def switches(layout, owner):
    return {
        component: False
        for component, info in layout["components"].items()
        if info["kind"] == "contribution" and layout["units"][info["unit"]]["owner"] == owner
    }


@pytest.fixture(scope="module")
def all_off(layout):
    return {
        "nodes": {"cpu": {"optimizations": switches(layout, "levels/execution/cpu")}},
        "exits": {
            exit_name: {"optimizations": switches(layout, f"exits/{exit_name}")}
            for exit_name in ("weft", "mojo")
        },
    }


def test_shared_cpu_boundary(layout):
    assert {layout["exits"][name]["at"] for name in ("weft", "mojo")} == {"cpu@vectorized"}
    cpu = switches(layout, "levels/execution/cpu")
    assert {name.rsplit("::", 1)[1] for name in cpu} >= {
        "carry-storage", "narrow-address", "owner-canonicalize",
        "sparse-rows", "online-contractions", "ordered-projections", "weight-exp",
    }


@pytest.mark.parametrize("backend", ("weft", "mojo"))
def test_independent_cpu_switches(layout, backend):
    opts = target_options(backend)
    opts["arguments"] = [dict(shape=[5, 8], strides=[8, 1], alias_group=i) for i in range(2)]
    source = I.canonical_ir(OBJECTS["relu"], dimensions={"Element": "f32"})
    components = set(switches(layout, "levels/execution/cpu"))

    def executed(handle):
        _, report = handle.compile(source, exit=backend, through="cpu@vectorized", explain=True)
        return {
            event["implementation"]
            for event in report["events"]
            if event["action"] == "contribution" and event["executed"]
        } & components

    with Compiler(resolve_compiler_library(), {"exits": {backend: {"options": opts}}}) as base:
        assert executed(base) == components
        for component in sorted(components):
            with base.derive({"nodes": {"cpu": {"optimizations": {component: False}}}}) as child:
                assert executed(child) == components - {component}


@pytest.mark.parametrize("label", OBJECTS)
@pytest.mark.parametrize("backend", ("weft", "mojo"))
def test_cpu_baseline(backend, label, all_off, monkeypatch):
    monkeypatch.setattr(I, "jit", partial(I.jit, configuration=all_off))
    execute(label, backend, None)


@pytest.mark.parametrize("backend", ("weft", "mojo"))
def test_rectangular_weighted_fold(layout, backend):
    """Two products have distinct contraction axes of the same extent."""
    options = dict(
        arch="x86_64", vector_bits=512, workers=4, calibration="x86",
        l2_cache_bytes=2 << 20, weft_version="0.2.0", weft_brgemm_runtime="SEQ",
        weft_brgemm_available=True, weft_brgemm_f16=True,
        arguments=[dict(shape=[rows, 64], strides=[64, 1], alias_group=i)
                   for i, rows in enumerate((120, 240, 120, 240, 120))],
    )
    family = "levels/execution/cpu::ordered-owners"
    defaults = layout["configuration"]["nodes"]["cpu"]["decisions"][family]
    config = {
        "nodes": {"cpu": {"decisions": {family: dict(defaults, candidate="product-30x48")}}},
        "exits": {backend: {"options": options}},
    }
    with Compiler(resolve_compiler_library(), config) as compiler:
        source = Path(__file__).with_name("weighted_fold.mlir").read_bytes()
        artifact = json.loads(compiler.compile(source, exit=backend, after="cpu@panels"))
    if backend == "weft":
        # The Weft domain verifier diagnoses a mismatched depth axis even if
        # the two operand types have exactly the same element type and shape.
        assert pytest.importorskip("weft_core.compiler").parse_module(artifact["task"]).verify()
    else:
        assert artifact["onednn"] and "intent_fold_brgemm" in artifact["source"]


def test_mojo_bf16_brgemm_packed_rhs_ldb(layout):
    torch = pytest.importorskip("torch")
    if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    family = "levels/execution/cpu::matrix-partition"
    defaults = layout["configuration"]["nodes"]["cpu"]["decisions"][family]
    decision = dict(defaults, candidate="32x64x64-onednn-brgemm-bf16")
    kernel = I.jit(OBJECTS["qkv_projection"], backend="mojo",
                   configuration={"nodes": {"cpu": {"decisions": {family: decision}}}})
    x = (torch.arange(32 * 64).reshape(32, 64) % 3 - 1).bfloat16()
    weights = (torch.arange(64 * 128).reshape(1, 64, 128) % 5 - 2).bfloat16()
    inputs, _, device = kernel.binding.bind((x, weights), None)
    caps = kernel.target.options(kernel.target.profile(device, inputs))
    if not (caps["onednn_runtime"] and caps["amx_bf16"]):
        pytest.skip("requires oneDNN BRGEMM and AMX BF16")

    with kernel.compilation_target(x, weights) as cc:
        root = I.canonical_ir(kernel.definition, dimensions=dict(Element="bf16", P=1, M=32, K=64, N=128))
        ir = cc.compile(root, exit="mojo", through="mojo@realized", text=True)
    # Check the descriptor before executing it. A physical pair stride of
    # 128 here makes oneDNN read beyond the 64-column packed panel.
    lookups = [line for line in ir.splitlines() if b'"mojo_row.host_brgemm_lookup"' in line]
    assert lookups and all(b"ldb = 64 : i64" in line for line in lookups)
    torch.testing.assert_close(kernel.run(x, weights), (x.float() @ weights.float()).bfloat16(),
                               atol=0, rtol=0)


@I.kernel
def largest_pair(x: I.In[I.i32, ("R", "N")], y: I.Out[I.i32, ("R", 2)]):
    for row in I.parallel(x.dim(0)):
        first = I.i32(-2147483647)
        second = first
        for col in I.ordered(x.dim(1)):
            key = x[row, col]
            ahead = key > first
            rest = I.select(ahead, first, key)
            first = I.select(ahead, key, first)
            second = I.select(rest > second, rest, second)
        y[row, 0] = first
        y[row, 1] = second


@pytest.mark.parametrize("backend", ("weft", "mojo"))
def test_integer_ranked_chain(backend):
    torch = pytest.importorskip("torch")
    if backend == "mojo" and not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    if backend == "weft":
        pytest.importorskip("weft_core")
    x = torch.arange(105, dtype=torch.int32).reshape(3, 35)
    x[1] = x[1].flip([0])
    x[2] = -3
    expected = x.topk(2).values
    for enabled in (True, False):
        options = {"levels/execution/cpu::ranked-insertion": enabled}
        k = I.jit(largest_pair, backend=backend,
                  configuration={"nodes": {"cpu": {"optimizations": options}}})
        with k.compilation_target(x) as c:
            ir = c.compile(I.canonical_ir(largest_pair), exit=backend, through="cpu@vectorized", text=True)
        assert (b"scf.if" in ir) == enabled
        torch.testing.assert_close(k.run(x), expected)


def test_mojo_multiowner_q4(monkeypatch):
    torch = pytest.importorskip("torch")
    if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    monkeypatch.setenv("INTENT_CPU_THREADS", "8")
    case = make_case("q4_projection")
    weights, activation = case.args
    # Four groups and a full owner panel exercise nested SIMD and invariant hoisting.
    weights = weights.repeat(43, 2, 1)[:128]
    activation = activation.repeat(2, 1)
    expected = 2 * case.expected[0].repeat(43)[:128]
    result = I.jit(OBJECTS["q4_projection"], backend="mojo").run(weights, activation)
    torch.testing.assert_close(result, expected, rtol=3e-5, atol=2e-5)


def test_weft_welford_ragged_panel():
    torch = pytest.importorskip("torch")
    pytest.importorskip("weft_core")
    x = torch.arange(125, dtype=torch.float32).repeat(3, 1)
    x[1].fill_(2e34)
    x[2, 0::2] = 2e38
    x[2, 1::2] = 0
    y = I.jit(OBJECTS["layer_norm_welford"], backend="weft").run(
        x, torch.ones(125), torch.zeros(125), 1e-5)
    expected = torch.zeros_like(x)
    expected[0] = torch.nn.functional.layer_norm(x[0].double(), (125,)).float()
    torch.testing.assert_close(y, expected)


@pytest.mark.parametrize("backend", ("weft", "mojo"))
@pytest.mark.parametrize("dtype", ("float16", "bfloat16"))
def test_pack_members_threshold_matches_storage(backend, dtype):
    torch = pytest.importorskip("torch")
    if backend == "weft":
        pytest.importorskip("weft_core")
    elif not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    x = torch.tensor([[0., float("nan"), -2., -0., 3.], [0., 0., 0., 0., 0.]],
                     dtype=getattr(torch, dtype))
    kernel = I.jit(OBJECTS["nonzero"], backend=backend)
    with kernel.compilation_target(x) as cc:
        dimensions = {"Element": "f16" if dtype == "float16" else "bf16", "M": 2, "N": 5}
        ir = cc.compile(I.canonical_ir(kernel.definition, dimensions=dimensions),
                        exit=backend, through="cpu@buffers", text=True)
    element = b"f16" if dtype == "float16" else b"bf16"
    assert b'"cpu.owner_space"' in ir
    assert any(b"arith.cmpf une" in line and b" : " + element in line
               for line in ir.splitlines())
    indices, count = kernel.run(x)
    expected = torch.tensor([[1, 2, 4, -1, -1], [-1, -1, -1, -1, -1]], dtype=torch.int32)
    torch.testing.assert_close(indices, expected, atol=0, rtol=0)
    torch.testing.assert_close(count, torch.tensor([3, 0], dtype=torch.int32), atol=0, rtol=0)


@pytest.mark.parametrize("backend", ("mojo", "weft"))
@pytest.mark.parametrize("dtype", ("float16", "bfloat16"))
def test_private_key_fold_with_tail_and_invalid_keys(backend, dtype, monkeypatch):
    torch = pytest.importorskip("torch")
    if backend == "weft":
        pytest.importorskip("weft_core")
    elif not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    monkeypatch.setenv("INTENT_CPU_THREADS", "4")
    x = (torch.arange(8 * 8192 - 3) % 287 - 16).to(getattr(torch, dtype)) + 0.25
    backing = torch.full((10, 256), -1, dtype=torch.int32)
    result = backing[1:-1]
    kernel = I.jit(OBJECTS["count_partitions"], backend=backend)
    kernel.prepare(x, span=8192, outputs=result).execute()
    expected = torch.stack([
        torch.bincount(row[(row >= 0) & (row < 256)], minlength=256)
        for row in x.long().split(8192)
    ])
    torch.testing.assert_close(result, expected.int(), atol=0, rtol=0)
    assert torch.all(backing[[0, -1]] == -1)


@pytest.mark.parametrize("backend", ("mojo", "weft"))
def test_shared_binary64_row_reduction(backend, monkeypatch):
    torch = pytest.importorskip("torch")
    if backend == "weft":
        pytest.importorskip("weft_core")
    elif not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    monkeypatch.setenv("INTENT_CPU_THREADS", "4")
    x = torch.linspace(-2, 4, 33 * 127, dtype=torch.double).reshape(33, 127)
    kernel = I.jit(OBJECTS["softmax"], backend=backend)
    torch.testing.assert_close(kernel.run(x), x.softmax(-1), atol=1e-12, rtol=1e-10)
    with kernel.compilation_target(x) as compiler:
        ir = compiler.compile(kernel.root, exit=backend, through="cpu@formed", text=True)
    assert b'axes = array<i64: 0>' in ir


@pytest.mark.parametrize("backend", ("mojo", "weft"))
def test_interchanged_window_keeps_per_member_rounding(backend):
    torch = pytest.importorskip("torch")
    if backend == "weft":
        pytest.importorskip("weft_core")
    elif not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    rng = torch.Generator().manual_seed(19)
    basis = torch.randn(1, 14, 1, 19, dtype=torch.float16, generator=rng)
    x = torch.randn(1, 14, 2, 3, dtype=torch.float16, generator=rng)
    dt = torch.rand(1, 2, 2, 7, generator=rng)
    decay = torch.rand(dt.shape, generator=rng)
    scale = (decay[..., -1:] - decay).clamp_max(0).exp() * dt
    rhs = basis.reshape(1, 2, 1, 7, 19).float() * scale.transpose(1, 2)[..., None]
    lhs = x.reshape(1, 2, 7, 2, 3).permute(0, 1, 3, 4, 2)
    expected = lhs.float() @ rhs.half().float()
    kernel = I.jit(OBJECTS["mamba_chunk_state"], backend=backend)
    torch.testing.assert_close(kernel.run(basis, x, dt, decay), expected, atol=3e-6, rtol=2e-5)


@pytest.mark.parametrize("backend", ("mojo", "weft"))
def test_divide_probabilities_before_value_projection(backend, monkeypatch):
    torch = pytest.importorskip("torch")
    if backend == "weft":
        pytest.importorskip("weft_core")
    elif not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    monkeypatch.setenv("INTENT_CPU_THREADS", "4")
    q = torch.zeros(1, 4, 128, 128)
    k = torch.zeros_like(q[:, :1])
    v = torch.full_like(k, 2.0e38)
    slopes = torch.zeros(4)
    kernel = I.jit(OBJECTS["alibi_attention"], backend=backend)
    # Moving the division after the dot would overflow after the second key.
    result = kernel.run(q, k, v, slopes, 1.0)
    torch.testing.assert_close(result, v.expand_as(q), rtol=5e-6, atol=0)
    v[:, :, -1, 0] = float("inf")
    result = kernel.run(q, k, v, slopes, 1.0)
    assert result[:, :, :-1, 0].isnan().all()
    assert result[:, :, -1, 0].isposinf().all()
