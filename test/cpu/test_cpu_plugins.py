"""Run the shared example oracles on the required CPU pipeline."""

from functools import partial
from pathlib import Path
import sys

import pytest
import intentdsl as I
from compilerinfra import Compiler
from conftest import resolve_compiler_library

# The corpus oracle and its sibling fixtures live in the KIR test directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kir"))
try:
    from test_full_corpus_e2e import OBJECTS, execute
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
        "carry-storage", "inner-simd-reduction", "narrow-address", "owner-canonicalize",
        "owner-invariant-hoist", "sparse-rows", "tiled-online-contraction", "weight-exp",
    }


@pytest.mark.parametrize("backend", ("weft", "mojo"))
def test_independent_cpu_switches(layout, backend):
    opts = target_options(backend)
    opts["arguments"] = [dict(shape=[5, 8], strides=[8, 1], alias_group=i) for i in range(2)]
    source = I.canonical_ir(OBJECTS["relu_f32"])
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
