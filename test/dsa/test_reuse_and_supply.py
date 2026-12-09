"""Minimal reproducers for DSA ReuseFragments conservative replay & invalidation."""

import intentdsl as I
import os
import pytest


@I.kernel
def observed_reads(x: I.InOut[I.f32, ("M", "N")], gain: I.In[I.f32, ("N",)],
                   out: I.Out[I.f32, ("M", "N")], barrier: I.Constexpr[I.index]):
    first = x[:, :]
    if barrier == 1:
        x[:, :] = first + gain[:]
    elif barrier == 2:
        out[:, :] = first
    second = x[:, :]
    if barrier == 2:
        x[:, :] = first + second
    else:
        out[:, :] = first * first + second


@pytest.mark.parametrize("barrier,reads", [(0, 1), (1, 2), (2, 2)])
def test_fragment_reuse_respects_writes(barrier, reads):
    from conftest import resolve_compiler_library
    from compilerinfra import Compiler
    import re

    opts = dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                nram_bytes=786432, wram_bytes=1048576,
                arguments=[dict(shape=s, strides=t) for s,t in
                           [([4,64],[64,1]),([64],[1]),([4,64],[64,1])]])
    with Compiler(resolve_compiler_library()) as base, base.derive(
        {"exits":{"bangc":{"options":opts}}}
    ) as cc:
        ir = cc.compile(I.canonical_ir(observed_reads, barrier=barrier), exit="bangc", through="dsa@formed", text=True).decode()
    assert len(re.findall(r"memref.load %arg0\[", ir)) == reads


def test_mlu370_supply_cost_prefers_single_step_batch_over_multi_step_double_buffer():
    """Minimal reproducer for MLU370 supply cost misranking on small resident norms:
    Before calibration/model fix, rank-1 scalar ops were counted as N-lane vector
    ops, persistent prologue loads and tail-synced writeback were added to the
    double-buffer overlap pool, and per-step DMA round-trip latency was omitted,
    causing layer_norm (64x1024) to pick double-buffer-shared-16 over the faster
    single-step direct-shared-16-b4. At large M the repeated transfers should
    overlap within the private-memory budget.
    """
    from conftest import resolve_compiler_library
    library = resolve_compiler_library()
    from compilerinfra import Compiler
    import examples as E

    nram_bytes = 786432
    def _selected_supply(rows: int) -> tuple[dict, dict]:
        opts = dict(
            calibration="mlu370",
            clusters=4,
            cores=4,
            isa=372,
            nram_bytes=nram_bytes,
            sram_bytes=4194304,
            wram_bytes=1048576,
            arguments=[
                dict(alias_group=0, shape=[rows, 1024], strides=[1024, 1]),
                dict(alias_group=1, shape=[1024], strides=[1]),
                dict(alias_group=2, shape=[1024], strides=[1]),
                dict(alias_group=3, shape=[rows, 1024], strides=[1024, 1]),
                None,
                None,
            ],
        )
        with Compiler(library) as base, base.derive({"exits": {"bangc": {"options": opts}}}) as comp:
            _, report = comp.compile_measured(I.canonical_ir(E.layer_norm), exit="bangc")
        chosen = [
            ev["details"]
            for ev in report["events"]
            if ev.get("action") == "candidate"
            and ev.get("family") == "levels/storage/dsa::ordered-supply"
            and ev["details"].get("selected")
            and not ev["details"].get("eliminated")
        ]
        assert len(chosen) == 1
        row0 = next(iter(chosen[0]["rows"].values()))
        assert chosen[0].get("missing", []) == []
        return chosen[0], row0["terms"]

    small, small_terms = _selected_supply(64)
    assert small["candidate"] == "direct-shared-16-b4"
    assert small_terms["shared_prologue"]["value"] > 0.0

    large, large_terms = _selected_supply(4096)
    assert large["topology"] == "double-buffer-shared"
    assert large_terms["steps"]["value"] > 1
    assert large_terms["overlapped"]["value"] > 0
    assert 0 < large_terms["working_set"]["value"] <= nram_bytes


@pytest.mark.parametrize("reciprocal", [False, True])
def test_quotient_narrowing_keeps_negative_zero_and_subnormals(reciprocal):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    intentdsl = pytest.importorskip("intentdsl")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")

    @I.kernel
    def divide(x: I.In[I.f32, ("M","N")], y: I.In[I.f32, ("M","N")], out: I.Out[I.f16, ("M","N")],
               approximate: I.Constexpr[I.bool]):
        if approximate:
            out[:, :] = I.cast(I.fdiv(x[:, :],y[:, :],approximate=True),I.f16)
        else:
            out[:, :] = I.cast(x[:, :] / y[:, :],I.f16)
    x = torch.tensor([-0.0, -(2.0**-26), -(2.0**-24), 2.0**-24] * 17).reshape(1, -1)
    divisor = torch.full_like(x, 1.25)
    kernel = intentdsl.jit(divide, backend="bangc",
                           denormal_fp_math="ieee")
    result = kernel.run(x.to("mlu"), divisor.to("mlu"), reciprocal).cpu()
    assert torch.equal(result.view(torch.int16), (x / divisor).half().view(torch.int16))



@I.kernel
def transpose_with_spare(out: I.Out[I.f16, ("N", "M")], spare: I.i32,
                         x: I.In[I.f16, ("M", "N")],
                         second: I.InOut[I.f16, ("N", "M")], copy: I.Constexpr[I.bool]):
    for row in I.parallel(x.dim(0)):
        values = x[row, :]
        out[:, row] = values
        if copy:
            second[:, row] = values


@pytest.mark.parametrize("alias,duplicate,eligible", [
    (False, False, True), (True, False, False), (False, True, False),
])
def test_cnnl_matches_publication_operands(alias, duplicate, eligible):
    from compilerinfra import Compiler
    from conftest import resolve_compiler_library
    opts = dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                nram_bytes=786432, wram_bytes=1048576,
                arguments=[dict(shape=[31, 17], strides=[17, 1], alias_group=0),
                           None, dict(shape=[17, 31], strides=[31, 1],
                                      alias_group=0 if alias else 2),
                           dict(shape=[31, 17], strides=[17, 1], alias_group=3)])
    with Compiler(resolve_compiler_library()) as base, base.derive(
        {"exits": {"bangc": {"reuse": "library", "options": opts}}}
    ) as cc:
        _, report = cc.compile_measured(
            I.canonical_ir(transpose_with_spare, copy=duplicate), exit="bangc"
        )
    candidates = [e["details"].get("candidate") for e in report["events"]
                  if e.get("action") == "candidate"]
    assert ("library-cnnl" in candidates) == eligible


@pytest.mark.parametrize("predicate_region", [False, True])
def test_panel_fallback_legalizes_scf_carries(predicate_region):
    import json
    import re
    from math import prod
    from compilerinfra import Compiler
    from conftest import resolve_compiler_library
    from examples import alibi_attention

    shapes = [(2, 32, 2048, 128), (2, 8, 2048, 128), (2, 8, 2048, 128),
              (32,), (2, 32, 2048, 128)]
    arguments = [
        dict(shape=shape, strides=[prod(shape[i + 1:]) for i in range(len(shape))],
             alias_group=slot)
        for slot, shape in enumerate(shapes)
    ]
    options = dict(isa=372, cores=4, clusters=4, calibration="mlu370",
                   nram_bytes=786432, wram_bytes=1048576, sram_bytes=4194304,
                   arguments=[*arguments, None])
    optimizations = {"exits/bangc::panel-reduce-pool": False}
    canonical = I.canonical_ir(alibi_attention, dimensions={"*B": (2,), "Element": I.f16})
    with Compiler(resolve_compiler_library()) as base, base.derive({
        "exits": {"bangc": {"options": options, "optimizations": optimizations}}
    }) as compiler:
        after = None
        if predicate_region:
            def region(match):
                indent, result, cond, yes, no = match.groups()
                return (f"{indent}{result} = scf.if {cond} -> (f32) {{\n"
                        f"{indent}  scf.yield {yes} : f32\n"
                        f"{indent}}} else {{\n{indent}  scf.yield {no} : f32\n"
                        f"{indent}}}")

            after = "block@decided"
            block = compiler.compile(canonical, exit="bangc", through=after, text=True)
            block, changed = re.subn(
                r"(?m)^( +)(%\w+) = arith.select (%\w+), (%\w+), (%\w+) : f32(?= loc)",
                region, block.decode(),
            )
            assert changed
            canonical = block.replace("arith.cmpi sle", "arith.cmpi slt").encode()
        source = json.loads(compiler.compile(canonical, exit="bangc", after=after))["source"]
    assert "__bang_conv(" in source
    assert "group_sum(" not in source
