"""Verify strict typed terminal attributes, zero custom print rules, and family coverage across all 5 exits."""

import examples
import intentdsl as I
import pytest
from compilerinfra import Compiler
from conftest import resolve_compiler_library
from examples.attention.region_attention import flash_attention
from examples.indexing.insertion_top_k import insertion_top_k
from examples.recurrences.chunk_state import chunk_state
from test_canonical import sparse
from test_structured_ops_e2e import (
    EXITS,
    SHAPES,
    atomic_steps,
    compile_package,
    device_for,
    gcd_rows,
    gemm_bias,
    masked_read,
    native,
    philox_reference,
    philox_words,
    while_private,
)


@I.kernel
def bool_to_f32(x: I.In[I.f32, ("N",)], y: I.Out[I.f32, ("N",)]):
    y[:] = I.cast(x[:] > 0, I.f32)


@I.kernel
def row_pred_to_f32(
    x: I.In[I.f32, ("M", "N")],
    thresh: I.In[I.f32, ("M",)],
    y: I.Out[I.f32, ("M", "N")],
    counts: I.Out[I.f32, ("M",)],
):
    for row in I.parallel(x.dim(0)):
        mask_f = I.cast(x[row, :] >= thresh[row], I.f32)
        y[row, :] = mask_f
        counts[row] = I.sum(mask_f, axis=0)


def test_all_exits_enforce_strict_typed_terminal_attrs():
    with Compiler(resolve_compiler_library()) as cc:
        desc = cc.describe()
    exits = desc["exits"]
    assert set(EXITS).issubset(exits.keys())
    for name in EXITS:
        assert exits[name]["strict_typed_terminal_attrs"] is True, (
            f"exit {name} must enable forbidCodeStringAttrs"
        )
        assert exits[name]["print_rules"]["custom_count"] == 0, (
            f"exit {name} must have zero custom Operation& print rules"
        )

    parity = {
        (entry["unit"], entry["name"], entry.get("exit", "")): entry
        for entry in desc.get("parity", [])
    }
    for unit, exit_name in (
        ("levels/execution/cpu", "weft"),
        ("levels/execution/cpu", "mojo"),
        ("levels/execution/block", "triton"),
        ("levels/execution/block", "cutile"),
        ("levels/execution/block", "bangc"),
    ):
        key = (unit, "q4k-packed-contraction", exit_name)
        if key in parity:
            assert parity[key]["status"] == "unsupported"
            assert (
                parity[key]["reason"]
                == "Software quantization is expressed via orthogonal Python author primitives"
            )


COMPILE_CASES = [
    ("bool_to_f32", bool_to_f32, [(19,), (19,)], {}),
    ("row_pred_to_f32", row_pred_to_f32, [(5, 17), (5,), (5, 17), (5,)], {}),
    ("relu_f32", examples.relu_f32, [(4, 7), (4, 7)], {}),
    ("softmax", examples.softmax, [(4, 7), (4, 7)], {}),
    ("layer_norm", examples.layer_norm, [(4, 16), (16,), (16,), (4, 16), None, None], {}),
    ("rms_norm", examples.rms_norm, [(4, 16), (16,), (4, 16), None, None], {}),
    ("insertion_top_k", insertion_top_k, [(3, 7), (3, 4), (3, 4)], {}),
    ("nonzero", examples.nonzero, [(3, 5), (3, 5), (3,)], {}),
    ("place_routes", examples.place_routes, [(7, 4), (4,), (3,), (28,)], {}),
    ("gemm", examples.gemm, SHAPES["gemm"], {}),
    ("gemm_nt", examples.gemm_nt, SHAPES["gemm_nt"], {}),
    ("batched_gemm", examples.batched_gemm, SHAPES["batched_gemm"], {}),
    ("gemm_bias", gemm_bias, [(16, 32), (32, 16), (16,), (16, 16)], {}),
    ("fp8_gemm", examples.fp8_gemm, SHAPES["fp8_gemm"], {}),
    ("mxfp4_gemm", examples.mxfp4_gemm, SHAPES["mxfp4_gemm"], {}),
    ("sparse", sparse, [(4, 16), (4, 8), (4, 8), (32, 3), (4, 3)], {}),
    ("flash_attention", flash_attention, [(6, 8), (12, 8), (12, 5), (6, 5), None], {}),
    ("chunk_state", chunk_state, [(2, 5, 4), (2, 5, 3), (2, 5), (2, 5), (2, 4, 3)], {}),
    ("embedding", examples.embedding, [(9, 3), (7,), (7, 3)], {}),
    ("masked_read", masked_read, [(3,), (7,), (7,)], {}),
    ("index_add", examples.index_add_accumulate, [(7,), (7, 3), (5, 3)], {}),
    ("count_partitions", examples.count_partitions, [(17,), (3, 5)], {"span": 8}),
    ("merge_counts", examples.merge_counts, [(3, 5), (5,)], {}),
    ("atomic_steps", atomic_steps, [(7,), (7,), (7,), (7,)], {}),
    ("gcd_rows", gcd_rows, [(7,), (7,), (7,)], {}),
    ("while_private", while_private, [(5,), (5,)], {}),
    ("philox_words", philox_words, [(11,), None, (11,), (11,)], {}),
]


@pytest.mark.parametrize("backend", EXITS)
@pytest.mark.parametrize(
    "case_id,kernel,shapes,constants",
    COMPILE_CASES,
    ids=[c[0] for c in COMPILE_CASES],
)
def test_strict_terminal_compile_families(backend, case_id, kernel, shapes, constants):
    pkg = compile_package(kernel, shapes, backend, **constants)
    if backend == "weft":
        assert pkg.get("task") and pkg.get("host")
    else:
        assert pkg.get("source")


@pytest.mark.parametrize("backend", EXITS)
def test_uitofp_casts_execute(backend):
    torch = pytest.importorskip("torch")
    device = device_for(backend)
    x = torch.tensor([-3.5, -0.0, 0.0, 0.25, 4.0, -1.0, 9.5], dtype=torch.float32, device=device)
    y = torch.empty_like(x)
    native(bool_to_f32, backend, [x, y])
    torch.testing.assert_close(y, (x > 0).to(torch.float32))

    rx = torch.linspace(-2.0, 3.0, 3 * 17, dtype=torch.float32, device=device).reshape(3, 17)
    rthresh = torch.tensor([-0.5, 0.0, 1.25], dtype=torch.float32, device=device)
    ry = torch.empty_like(rx)
    rcounts = torch.empty((3,), dtype=torch.float32, device=device)
    native(row_pred_to_f32, backend, [rx, rthresh, ry, rcounts])
    expected_mask = (rx >= rthresh[:, None]).to(torch.float32)
    torch.testing.assert_close(ry, expected_mask)
    torch.testing.assert_close(rcounts, expected_mask.sum(dim=-1))


@pytest.mark.parametrize("backend", EXITS)
def test_representative_families_execute(backend):
    torch = pytest.importorskip("torch")
    device = device_for(backend)
    gen = torch.Generator().manual_seed(2026)

    # 1. Layer normalization + elementwise affine
    x = torch.randn((5, 32), generator=gen).to(device)
    w = torch.randn((32,), generator=gen).to(device)
    b = torch.randn((32,), generator=gen).to(device)
    out_norm = torch.empty_like(x)
    native(examples.layer_norm, backend, [x, w, b, out_norm, 1.0 / 32.0, 1e-5])
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    ref_norm = (x - mean) * torch.rsqrt(var + 1e-5) * w + b
    torch.testing.assert_close(out_norm, ref_norm, atol=1e-4, rtol=1e-4)

    # 2. Scan + compaction
    nz_in = torch.tensor(
        [[1.0, 0.0, -2.0, 0.0, 3.0], [0.0, 0.0, 0.0, 4.0, 0.0]],
        dtype=torch.float32,
        device=device,
    )
    nz_idx = torch.empty_like(nz_in, dtype=torch.int32)
    nz_cnt = torch.empty((2,), dtype=torch.int32, device=device)
    native(examples.nonzero, backend, [nz_in, nz_idx, nz_cnt])
    torch.testing.assert_close(
        nz_idx,
        torch.tensor([[0, 2, 4, -1, -1], [3, -1, -1, -1, -1]], dtype=torch.int32, device=device),
    )
    torch.testing.assert_close(nz_cnt, torch.tensor([3, 1], dtype=torch.int32, device=device))

    # 3. GEMM + bias, MX8 scaled_contract, and MXFP4 quant_contract
    ga = torch.randn((16, 32), generator=gen).half().to(device)
    gb = torch.randn((32, 16), generator=gen).half().to(device)
    gbias = torch.randn((16,), generator=gen).to(device)
    gout = torch.empty((16, 16), dtype=torch.float32, device=device)
    native(gemm_bias, backend, [ga, gb, gbias, gout])
    torch.testing.assert_close(gout, ga.float() @ gb.float() + gbias, atol=2e-3, rtol=2e-3)

    sa = torch.tensor([128, 126], dtype=torch.uint8, device=device).expand((16, 2)).contiguous()
    sb = torch.tensor([127, 129], dtype=torch.uint8, device=device)[:, None].expand((2, 16)).contiguous()
    fa = torch.randn((16, 2, 32), generator=gen).to(torch.float8_e4m3fn).to(device)
    fb = torch.randn((2, 32, 16), generator=gen).to(torch.float8_e4m3fn).to(device)
    fout = torch.empty((16, 16), dtype=torch.float32, device=device)
    native(examples.fp8_gemm, backend, [fa, sa, fb, sb, fout])
    fref = (fa.float() * torch.tensor([2.0, 0.5], device=device)[None, :, None]).flatten(1) @ (
        fb.float() * torch.tensor([1.0, 4.0], device=device)[:, None, None]
    ).flatten(0, 1)
    torch.testing.assert_close(fout, fref, atol=2e-3, rtol=2e-3)

    qa = torch.full((16, 2, 16), 0x32, dtype=torch.uint8, device=device)
    qb = torch.full((2, 16, 16), 0x24, dtype=torch.uint8, device=device)
    qout = torch.empty((16, 16), dtype=torch.float32, device=device)
    native(examples.mxfp4_gemm, backend, [qa, sa, qb, sb, qout])
    torch.testing.assert_close(qout, torch.full((16, 16), 16 * (1 * 2 + 1.5 * 1) * 4, device=device))

    # 4. Online FlashAttention (region_fold online softmax merge)
    q = torch.randn((6, 8), generator=gen).to(device=device, dtype=torch.float32)
    k = torch.randn((12, 8), generator=gen).to(device=device, dtype=torch.float32)
    v = torch.randn((12, 5), generator=gen).to(device=device, dtype=torch.float32)
    scale = 0.35
    scores = (q @ k.transpose(-1, -2)) * scale
    weights = torch.exp(scores - scores.amax(-1, keepdim=True))
    aref = (weights @ v) / weights.sum(-1, keepdim=True)
    aout = torch.zeros_like(aref)
    native(flash_attention, backend, [q, k, v, aout, scale])
    torch.testing.assert_close(aout, aref, atol=2e-3, rtol=2e-3)

    # 5. Atomics (load + CAS + RMW + store), divergent while, and Philox RNG
    cells = torch.arange(7, dtype=torch.int32, device=device)
    orig = cells.clone()
    exp = torch.where(cells % 2 == 0, cells, -1)
    before = torch.full_like(cells, -1)
    done = torch.full_like(cells, -2)
    native(atomic_steps, backend, [cells, exp, before, done])
    torch.testing.assert_close(before, orig)
    torch.testing.assert_close(done, orig)
    torch.testing.assert_close(cells, torch.where(orig % 2 == 0, 12, orig))

    gx = torch.tensor([34, 144, 0, 93, 12], dtype=torch.int32, device=device)
    gy = torch.tensor([21, 0, 11, 15, 72], dtype=torch.int32, device=device)
    gdst = torch.full_like(gx, -1)
    native(gcd_rows, backend, [gx, gy, gdst])
    torch.testing.assert_close(gdst, torch.gcd(gx, gy))

    seed = 0x12345678ABCDEF
    indices = [0, 1, 2, 3, 4, 2**34, 2**34 + 3]
    counters = torch.tensor(indices, dtype=torch.int64, device=device)
    bits = torch.zeros_like(counters, dtype=torch.int32)
    uniform = torch.zeros_like(counters, dtype=torch.float32)
    native(philox_words, backend, [counters, seed, bits, uniform])
    pref = [philox_reference(seed, i) for i in indices]
    assert bits.tolist() == [val if val < 2**31 else val - 2**32 for val in pref]
    assert uniform.tolist() == [(val >> 8) * 2**-24 for val in pref]
