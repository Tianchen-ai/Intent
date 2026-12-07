"""The block, DSA and CUDA Tile optimizations can be disabled independently."""
from functools import partial
import json
import math

import examples
import intentdsl as I
import pytest
from compilerinfra import Compiler
from conftest import resolve_compiler_library
from test_elementwise_lowering import target_options
from test_full_corpus_e2e import execute


BLOCK = "levels/execution/block"
DSA = "levels/storage/dsa"
UNITS = {BLOCK: ("nodes", "block"), DSA: ("nodes", "dsa"),
         **{f"exits/{b}": ("exits", b) for b in ("triton", "cutile", "bangc")}}
PROBES = {
    f"{BLOCK}::fold-stripes": ("layer_norm_backward", "triton"),
    f"{BLOCK}::online-reduction": ("softmax[f32]", "cutile"),
    f"{BLOCK}::fold-tiles": ("attention", "triton"),
    f"{BLOCK}::encoded-panels": ("awq_int4_gemm", "cutile"),
    f"{BLOCK}::group-reads": ("retention_recurrence", "triton"),
    f"{BLOCK}::forward-owners": ("triangular_solve", "triton"),
    f"{DSA}::reuse-fragments": ("layer_norm_backward", "bangc"),
    "exits/cutile::narrow-address": ("rope", "cutile"),
}
KERNELS = ("adamw", "rope", "swiglu", "softmax[f32]", "rms_norm_backward",
           "layer_norm_welford", "layer_norm_backward", "cumsum", "histogram",
           "nonzero", "topk_rows", "gemm", "q4_projection", "awq_int4_gemm",
           "ragged_gemm", "expert_projection", "attention", "paged_decode",
           "retention_recurrence", "gated_delta", "cholesky", "triangular_solve",
           "fp8_gemm", "mxfp4_gemm")


@pytest.fixture(scope="module")
def compiler():
    with Compiler(resolve_compiler_library()) as cc:
        yield cc


def configuration(compiler, disabled):
    cfg = {}
    for name, component in compiler.describe()["components"].items():
        unit = component["unit"]
        if unit not in UNITS or component["kind"] != "contribution":
            continue
        if disabled != "all" and name != disabled:
            continue
        section, owner = UNITS[unit]
        switches = cfg.setdefault(section, {}).setdefault(owner, {}).setdefault("optimizations", {})
        switches[name] = False
    return cfg


def run(compiler, monkeypatch, label, backend, disabled):
    cfg = configuration(compiler, disabled)
    monkeypatch.setattr(I, "jit", partial(I.jit, configuration=cfg, library=resolve_compiler_library()))
    with compiler.derive(cfg) as cc:
        cc.configuration = cc.describe()["configuration"]
        execute(label, backend, cc)


@pytest.mark.parametrize("backend", ["triton", "cutile", "bangc"])
@pytest.mark.parametrize("mode", ["default", "all"])
@pytest.mark.parametrize("label", KERNELS)
def test_structural_baseline(compiler, monkeypatch, label, backend, mode):
    run(compiler, monkeypatch, label, backend, mode)


@pytest.mark.parametrize("component,label,backend", [(name, *case) for name, case in PROBES.items()],
                         ids=list(PROBES))
def test_individual_contribution(compiler, monkeypatch, component, label, backend):
    run(compiler, monkeypatch, label, backend, component)


@pytest.mark.parametrize("backend", ["triton", "cutile", "bangc"])
@pytest.mark.parametrize("mode", ["default", "all"])
def test_component_observations(compiler, backend, mode):
    components = compiler.describe()["components"]
    assert all(components[name]["kind"] == "contribution" for name in PROBES)
    cfg = configuration(compiler, mode)
    opts = target_options(backend)
    opts["arguments"] = [dict(shape=[32, 32], strides=[32, 1], alias_group=i) for i in range(3)]
    cfg.setdefault("exits", {}).setdefault(backend, {})["options"] = opts
    with compiler.derive(cfg) as cc:
        _, receipt = cc.compile_measured(I.canonical_ir(examples.gemm), exit=backend)
        events = {e["implementation"]: e for e in cc.explain(receipt["compilation_id"])["events"]
                  if e["action"] == "contribution"}
    for name in PROBES:
        # DSA branches at block@realized; CUDA exits continue to block@normalized.
        if (name.startswith(DSA) and backend != "bangc"
                or name.startswith("exits/cutile") and backend != "cutile"
                or components[name]["at"] == "block@normalized" and backend == "bangc"):
            continue
        assert events[name]["executed"] == (mode == "default")
        assert isinstance(events[name]["changed"], bool)


def bound_target(compiler, backend, shapes, mode):
    opts = target_options(backend)
    if backend != "bangc":
        opts.update(index_bits=32, sm=120, sm_count=170, calibration="sm120")
    opts["arguments"] = [
        dict(shape=s, strides=[math.prod(s[i + 1:]) for i in range(len(s))], alias_group=j)
        if s else None for j, s in enumerate(shapes)
    ]
    cfg = configuration(compiler, mode)
    cfg.setdefault("exits", {}).setdefault(backend, {})["options"] = opts
    return compiler.derive(cfg)


@pytest.mark.parametrize("backend", ["triton", "cutile", "bangc"])
@pytest.mark.parametrize("mode", ["default", "all"])
def test_attention_panel_selection(compiler, backend, mode):
    q = (2, 8, 256, 64)
    kv = (2, 2, 256, 64)
    root = I.canonical_ir(examples.attention, dimensions={"*B": (2,), "HQ": 8, "HK": 2, "Q": 256,
                                                         "K": 256, "D": 64, "DV": 64})
    with bound_target(compiler, backend, [q, kv, kv, q, None], mode) as cc:
        formed = cc.compile(root, exit=backend, through="block@formed", text=True)
        assert b'"kir.map"' not in formed
        stage = "dsa@supplied" if backend == "bangc" else "block@realized"
        ir = cc.compile(root, exit=backend, through=stage, text=True)
    if backend == "bangc":
        # Storage supply is a decision family and remains independently selectable.
        assert b'"dsa.owner_schedule"' in ir
        assert b'"dsa.panel_contract"' in ir
    else:
        assert (b"block.pair_axis" in ir) == (mode == "default")


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("mode", ["default", "all"])
def test_mapped_product_selection(compiler, backend, mode):
    dims = dict(M=32, K=256, NP=16, N=128, G=2)
    root = I.canonical_ir(examples.awq_int4_gemm, dimensions=dims)
    with bound_target(compiler, backend, [(32, 256), (256, 16), (2, 128), (2, 16), (32, 128)], mode) as cc:
        ir = cc.compile(root, exit=backend, through="block@formed", text=True)
        assert b'"kir.map"' not in ir
        source = json.loads(cc.compile(root, exit=backend))["source"]
    assert (("tl.dot(" if backend == "triton" else "ct.mma(") in source) == (mode == "default")


@pytest.mark.parametrize("mode", ["default", "exits/cutile::narrow-address"])
def test_proven_array_address_width(compiler, mode):
    root = I.canonical_ir(examples.gemm, dimensions=dict(M=32, K=64, N=32))
    with bound_target(compiler, "cutile", [(32, 64), (64, 32), (32, 32)], mode) as cc:
        ir = cc.compile(root, exit="cutile", through="cutile@callable", text=True)
    addresses = [line for line in ir.splitlines() if b'"ct_src.tile_address"' in line]
    assert addresses
    assert any(b"index_bits = 32 : i32" in line for line in addresses) == (mode == "default")
