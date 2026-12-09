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


@I.kernel
def bucket_updates(
    samples: I.In[I.f32, ("R", "N")],
    bias: I.In[I.f32, (1,)],
    data: I.InOut[I.bf16, ("B", "N")],
):
    for bucket in I.parallel(data.dim(0)):
        state = data[bucket, :]
        for row in I.ordered(bucket, samples.dim(0), data.dim(0)):
            state = I.cast(I.cast(state, I.f32) + samples[row, :] + bias[:], I.bf16)
        data[bucket, :] = state


CASES = [
    (norms.fused_add_rms_norm, ("parallel", "sum", "write")),
    (norms.rms_norm_input_grad, ("parallel", "sum", "write_owner", "write")),
    (norms.rms_norm_weight_grad, ("parallel", "sum", "write_owner")),
    (norms.merge_affine_gradients, ("parallel", "sum", "write_owner")),
    (norms.dropout_norm_forward, ("parallel", "ordinal", "uniform", "sum")),
    (integer_moments, ("parallel", "welford", "field")),
    (norms.layer_norm_welford, ("parallel", "welford", "field")),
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
        shape = [sizes[s.lstrip("*")] if isinstance(s, str) else s for s in arg["dims"]]
        dims.update((s, n) for s, n in zip(arg["dims"], shape) if isinstance(s, str))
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
    if backend in ("triton", "cutile"):
        assert '"block.owner_space"' in ir
        assert all(f'"block.{op}"' not in ir for op in ops)
        return
    if stage == "block" and kernel in (norms.rms_norm_weight_grad, norms.merge_affine_gradients):
        assert '"block.owner_space"' in ir
        return
    for op in ops:
        assert f'"{stage}.{op}"' in ir


@pytest.mark.parametrize("backend", ["triton", "cutile", "bangc"])
def test_wide_scan_has_a_legal_schedule(backend):
    from test_structured_ops_e2e import compile_package
    n = 32769
    package = compile_package(indexing.cumsum, [(2, n), (2, n)], backend,
                              dimensions={"*M": (2,), "N": n})
    assert package["source"]


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("kernel", [norms.log_softmax_kl, norms.cross_entropy], ids=lambda k: k.name)
def test_token_folds(kernel, backend):
    from test_structured_ops_e2e import compile_package

    dims = {s: 4096 if s == "V" else 32 for a in formals(kernel) for s in a["dims"]}
    shapes = [tuple(dims[s] for s in a["dims"]) for a in formals(kernel)]
    ir = compile_package(kernel, shapes, backend, dimensions=dims, through="block@decided")
    assert 'memory = "token"' in ir
    assert "math.log" in ir and "kir.reassociate" in ir


@pytest.mark.parametrize("permission", ["ieee", "arcp", "strict", "arcp_ftz"])
def test_cutile_uniform_tile_division(permission):
    # Exercise the same authored reduction with local division permissions.
    dims = {"*M": 3, "V": 32768}
    root = I.canonical_ir(norms.cross_entropy, dimensions=dims)
    if permission != "ieee":
        root = root.replace(b'opcode = "fdiv"', b'opcode = "fdiv", fastmath = #arith.fastmath<arcp>')
    if permission == "arcp_ftz":
        root = root.replace(b'opcode = "fdiv"', b'opcode = "fdiv", "denormal-fp-math" = "preserve-sign"')
    if permission == "strict":
        root = root.replace(b"kir.structured,", b"kir.strict_numerics, kir.structured,")
    options = target_options("cutile")
    shapes = [tuple(dims[s] for s in a["dims"]) for a in formals(norms.cross_entropy)]
    options["arguments"] = [
        dict(shape=list(s), strides=[math.prod(s[i + 1:]) for i in range(len(s))], alias_group=j)
        for j, s in enumerate(shapes)
    ]
    with compiler().derive({"exits": {"cutile": {"options": options}}}) as cc:
        ir = cc.compile(root, exit="cutile", through="cutile@callable", text=True).decode()
    divisions = [line for line in ir.splitlines() if "arith.divf " in line]
    assert len(divisions) == 1
    if permission == "arcp":
        assert 'ct_src.division = "approx"' in divisions[0] and "tensor<1xf32>" in divisions[0]
    elif permission == "arcp_ftz":
        assert 'ct_src.division = "approx"' in divisions[0] and "ct_src.ftz" in divisions[0]
        assert "tensor<1x" in divisions[0] and "tensor<1xf32>" not in divisions[0]
    else:
        assert 'ct_src.division = "rn"' in divisions[0]
        if permission == "ieee":
            assert any("ct_src.tile_read" in line and "ct_src.latency" in line
                       for line in ir.splitlines())


@pytest.mark.parametrize("backend", ["weft", "mojo"])
def test_private_row_carry(backend):
    torch = pytest.importorskip("torch")
    from test_structured_ops_e2e import device_for
    device_for(backend)
    generator = torch.Generator().manual_seed(41)
    bias = torch.tensor([0.125])
    kernel = I.jit(bucket_updates, backend=backend)
    for rows, buckets in [(7, 2), (2, 3)]:
        samples = torch.randn(rows, 33, generator=generator)
        data = torch.randn(buckets, 33, generator=generator).bfloat16()
        expected = data.clone()
        for i, sample in enumerate(samples):
            expected[i % buckets] = (expected[i % buckets].float() + sample + bias).bfloat16()
        kernel(samples, bias, data)
        torch.testing.assert_close(data, expected, rtol=0, atol=0)


@pytest.mark.parametrize("private, pitch, in_place", [(True, 7, True), (False, 7, False), (True, 1, False)])
def test_row_carry_requires_disjoint_storage(private, pitch, in_place):
    options = target_options("weft")
    options["arguments"] = [
        dict(shape=[5, 7], strides=[7, 1], alias_group=0),
        dict(shape=[1], strides=[1], alias_group=1),
        dict(shape=[3, 7], strides=[pitch, 1], alias_group=2 if private else 0),
    ]
    root = I.canonical_ir(bucket_updates, dimensions=dict(R=5, N=7, B=3))
    with compiler().derive({"exits": {"weft": {"options": options}}}) as cc:
        ir = cc.compile(root, exit="weft", through="cpu@formed", text=True).decode()
    assert ("iter_args(" not in ir) == in_place


@pytest.mark.parametrize("kernel", [ordered_sum, biased_sum, column_scan, reversed_scan], ids=lambda k:k.name)
def test_source_order_identity_and_scan_axis(kernel):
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


@pytest.mark.parametrize("rows, alias, parallel", [(8, False, True), (7, False, True), (8, True, False)])
def test_cyclic_bucket_ownership(rows, alias, parallel):
    dims = dict(R=rows, N=17, Buckets=2)
    kernel = norms.layer_gradient_rows
    options = target_options("mojo")
    args = []
    for i, arg in enumerate(formals(kernel)):
        shape = [dims[s] for s in arg["dims"]]
        group = 0 if alias and arg["name"] == "dx" else i
        args.append(dict(shape=shape, strides=[math.prod(shape[j + 1:]) for j in range(len(shape))],
                         alias_group=group) if shape else None)
    options["arguments"] = args
    with compiler().derive({"exits": {"mojo": {"options": options}}}) as cc:
        ir = cc.compile(I.canonical_ir(kernel, dimensions=dims), exit="mojo",
                        through="cpu@formed", text=True).decode()
    # A single writer guards a serial bucket loop. Independent buckets are
    # assigned directly to the CPU owner space, including an incomplete final round.
    assert '"cpu.owner_space"' in ir
    assert ("scf.if" not in ir) == parallel
