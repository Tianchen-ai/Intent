"""Row ownership and algebra after projecting a specialized canonical kernel."""
import math

import intentdsl as I
import pytest
from examples.indexing import ops as indexing
from examples.reductions import ops as norms
from examples.reductions.ops import _moments as norms_moments
from test_elementwise_lowering import compiler, target_options
from test_examples_canonical import formals


@I.kernel
def integer_moments(x: I.In[I.i32, ("M", "N")], out: I.Out[I.f32, ("M", "N")]):
    for r in I.parallel(x.dim(0)):
        samples = I.cast(x[r, :], I.f32)
        count, center, spread = norms_moments(samples)
        out[r, :] = samples - center + spread / I.cast(count, I.f32)


@I.kernel(fast_math=False)
def ordered_sum(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M",)]):
    for r in I.parallel(x.dim(0)):
        out[r] = I.sum(x[r, :], axis=0)


@I.kernel(fast_math=True)
def fast_moments(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M", "N")]):
    for r in I.parallel(x.dim(0)):
        samples = x[r, :]
        count, center, spread = norms_moments(samples)
        out[r, :] = samples - center + spread / I.cast(count, I.f32)


@I.kernel
def biased_sum(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M",)]):
    for r in I.parallel(x.dim(0)):
        out[r] = I.reduce(x[r, :], axis=0, init=I.f32(2), combine=I.add)


@I.kernel
def column_scan(x: I.In[I.i32, ("M", "N")], out: I.Out[I.i32, ("M", "N")]):
    out[:, :] = I.cumsum(x[:, :], axis=0)


@I.kernel
def reversed_scan(x: I.In[I.i32, ("M", "N")], out: I.Out[I.i32, ("M", "N")]):
    for r in I.parallel(x.dim(0)):
        out[r, :] = I.cumsum(x[r, :], axis=0, reverse=True)


CASES = [
    (norms.fused_add_rms_norm, ("parallel", "sum", "write")),
    (norms.rms_norm_input_grad, ("parallel", "sum", "write_owner", "write")),
    (norms.rms_norm_weight_grad, ("parallel", "sum", "write_owner")),
    (norms.merge_affine_gradients, ("parallel", "sum", "write_owner")),
    (norms.dropout_norm_forward, ("parallel", "ordinal", "uniform", "sum")),
    (integer_moments, ("parallel", "welford", "field")),
    (fast_moments, ("parallel", "welford", "field")),
    (indexing.cumsum, ("parallel", "scan_sum", "write")),
    (indexing.aligned_offsets, ("parallel", "scan_sum", "write_offsets")),
    (indexing.nonzero, ("parallel", "member_index", "scan_sum", "prefix_scatter")),
    (indexing.merge_counts, ("parallel", "column_sum")),
]


def formed(kernel, backend):
    options = target_options(backend)
    sizes = dict(M=3, R=3, P=3, N=7, C=7, F=7, E=7, E1=8, B=7)
    dims, facts = {}, []
    for arg in formals(kernel):
        if arg.get("constexpr"):
            continue
        shape = [sizes.get(s, s) for s in arg["dims"]]
        dims.update((s, sizes[s]) for s in arg["dims"] if isinstance(s, str))
        facts.append(dict(shape=shape, strides=[math.prod(shape[i+1:]) for i in range(len(shape))])
                     if shape else None)
    options["arguments"] = facts
    stage = "cpu" if backend in ("mojo", "weft") else "block"
    with compiler().derive({"exits": {backend: {"options": options}}}) as cc:
        text = cc.compile(I.canonical_ir(kernel, dimensions=dims), exit=backend,
                          through=stage+"@formed", text=True).decode()
    return stage, text


@pytest.mark.parametrize("backend", ("triton", "cutile", "weft", "mojo", "bangc"))
@pytest.mark.parametrize("kernel,ops", [pytest.param(k, ops, id=k.name) for k, ops in CASES])
def test_row_collective(kernel, ops, backend):
    stage, ir = formed(kernel, backend)
    if stage == "block" and ("scan_sum" in ops or "column_sum" in ops) and '"block.parallel"' not in ir:
        assert '"block.owner_space"' in ir
        pytest.xfail("block panel formation has not supplied the target's resident row capacity")
    for op in ops:
        assert f'"{stage}.{op}"' in ir


@pytest.mark.parametrize("backend", ["triton", "cutile", "bangc"])
def test_wide_scan_has_a_legal_schedule(backend):
    from test_structured_ops_e2e import compile_package
    n = 32769
    package = compile_package(indexing.cumsum, [(2, n), (2, n)], backend,
                              dimensions={"M": 2, "N": n})
    assert package["source"]


@pytest.mark.parametrize("kernel", [ordered_sum, biased_sum, column_scan, reversed_scan, norms.layer_norm_welford], ids=lambda k:k.name)
def test_source_order_identity_and_unbounded_moments(kernel):
    stage, ir = formed(kernel, "triton")
    assert f'"{stage}.parallel"' not in ir


@pytest.mark.parametrize("backend", ["weft", "mojo", "triton", "cutile"])
def test_row_results(backend):
    import os
    import shutil
    torch = pytest.importorskip("torch")
    device = "cpu" if backend in ("weft", "mojo") else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if backend == "mojo" and not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    if backend != "mojo":
        pytest.importorskip({"weft":"weft_core","triton":"triton","cutile":"cuda.tile"}[backend])
    x = torch.tensor([[1e20, 1., -1e20, 4.], [2., 3., 4., 5.]], device=device)
    torch.testing.assert_close(I.jit(ordered_sum, backend=backend)(x),
                               torch.tensor([4., 14.], device=device), rtol=0, atol=0)
    seq = torch.arange(22, device=device, dtype=torch.int32).reshape(2, 11)
    torch.testing.assert_close(I.jit(integer_moments, backend=backend)(seq),
                               seq - seq.float().mean(1, keepdim=True) + seq.float().var(1, correction=0, keepdim=True))
    # Both input classes have finite means; only M2 overflows. Moving the
    # multiply before the division in the merge can also overflow the mean.
    x = torch.tensor([[0., 2e38] * 4], device=device)
    y = I.jit(norms.layer_norm_welford, backend=backend)(x, torch.ones_like(x[0]), torch.zeros_like(x[0]), 1e-5)
    torch.testing.assert_close(y, torch.zeros_like(x), atol=0, rtol=0)
