"""Author kernels through the public JIT, target package, and physical device."""

import importlib.util
import os
import shutil

import pytest
torch = pytest.importorskip("torch")
import intentdsl as I
import examples
from examples.attention.region_attention import attention_ssa, flash_attention


@pytest.mark.parametrize("backend", ["mojo", "weft"])
def test_native_host_library_cache(backend):
    if backend == "mojo" and not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    if backend == "weft":
        pytest.importorskip("weft_core")
    x = torch.tensor([[-2.0, 1.5, -3.25]])
    k = I.jit(examples.relu_f32, backend=backend)
    call = k.prepare(x)
    call.execute()
    torch.testing.assert_close(call.result(), x.relu())

    # A new low-level Artifact has neither the JIT's prepared call nor its CDLL.
    other = k.target.materialize(call.artifact.data)
    other.function()
    assert other.compilations[0]["cache_hit"]


def test_static_row_executes_without_timing(monkeypatch, cuda_device_lock):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    monkeypatch.setenv("INTENT_AUTOTUNE", "0")
    x = torch.randn(64, 1024, device="cuda")
    weights = torch.ones(1024, device=x.device)
    bias = torch.zeros_like(weights)
    out = torch.empty_like(x)
    op = I.jit(examples.layer_norm, backend="triton")
    call = op.prepare(x, weights, bias, 1 / 1024, 1e-5, outputs=out)
    call.execute()
    torch.testing.assert_close(out, torch.nn.functional.layer_norm(x, (1024,), eps=1e-5))
    report = call.tuning_report()
    assert report["winner_row_id"] == call.artifact.data["rows"][0]["id"]
    assert not any(row["samples"] for row in report["trials_us"])


def test_compiler_rebuild_invalidates_artifact(tmp_path, monkeypatch):
    library = I.library_path()
    copied = tmp_path / "libintentdsl.so"
    shutil.copyfile(library, copied)
    (tmp_path / "intentdsl.assets").symlink_to(library.parent / "intentdsl.assets")
    monkeypatch.setenv("INTENT_CACHE_DIR", str(tmp_path / "cache"))
    x = torch.ones(2, 3)

    def prepare():
        jit = I.jit(examples.relu_f32, backend="weft", library=copied)
        jit.prepare(x)
        return jit.mlir_compiles, jit.disk_cache_hits

    pytest.importorskip("weft_core")
    assert prepare() == (1, 0)
    assert prepare() == (0, 1)
    stat = copied.stat()
    os.utime(copied, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert prepare() == (1, 0)


@pytest.fixture(params=["weft", "mojo", "triton", "cutile"])
def target(request):
    backend = request.param
    if backend == "mojo" and not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    if backend == "weft" and not importlib.util.find_spec("weft_core"):
        pytest.skip("requires weft-core")
    device = "cuda" if backend in ("cutile", "triton") else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        pytest.importorskip("cuda.tile" if backend == "cutile" else "triton")
    return backend, device


@pytest.mark.parametrize("name", ["relu_f32", "softmax", "rms_norm", "layer_norm"])
def test_rows(target, name):
    backend, device = target
    op = I.jit(getattr(examples, name), backend=backend)
    for width in (13, 67):
        x = torch.randn(3, width, device=device)
        w, bias = torch.randn(2, width, device=device)
        epsilon = 1e-5
        if name == "softmax":
            x = x.half()
            args, expected = (x,), torch.softmax(x, dim=-1)
        elif name == "relu_f32":
            x = x.T
            args, expected = (x,), x.relu()
        elif name == "rms_norm":
            args = (x, w, 1 / width, epsilon)
            expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + epsilon) * w
        else:
            args = (x, w, bias, 1 / width, epsilon)
            expected = torch.nn.functional.layer_norm(x, (width,), w, bias, epsilon)
        torch.testing.assert_close(op(*args), expected)


@pytest.mark.parametrize(
    "kernel", [attention_ssa, flash_attention], ids=lambda k: k.name
)
def test_attention_panels(target, kernel):
    backend, device = target
    q, k, v = [
        torch.randn(shape, device=device) for shape in ((5, 4), (69, 4), (69, 7))
    ]
    scale = 0.5
    expected = (q.double() @ k.double().T * scale).softmax(-1) @ v.double()
    result = I.jit(kernel, backend=backend)(q, k, v, scale)
    torch.testing.assert_close(result, expected.float(), atol=2e-5, rtol=2e-5)


def test_training_attention(target):
    backend, device = target
    shapes = ((1, 2, 5, 4), (1, 2, 9, 4), (1, 2, 9, 3))
    q, k, v = [
        torch.randn(s, device=device, dtype=torch.bfloat16, requires_grad=True)
        for s in shapes
    ]
    scores = (q.float() @ k.float().transpose(-1, -2)) * 0.5
    scores = scores.masked_fill(
        ~torch.ones((5, 9), device=device, dtype=torch.bool).tril(), -torch.inf
    )
    ref = scores.softmax(-1) @ v.float()
    output = I.jit(examples.attention, backend=backend)(
        q.detach(), k.detach(), v.detach(), 0.5
    )
    torch.testing.assert_close(output.float(), ref, atol=0.015, rtol=0.015)
    y, lse = examples.training_attention(backend)(q, k, v, 0.5)
    torch.testing.assert_close(y, output)
    assert not lse.requires_grad
    torch.testing.assert_close(lse, scores.logsumexp(-1), atol=2e-5, rtol=2e-5)
    dy = torch.randn_like(y)
    grads = torch.autograd.grad(y, (q, k, v), dy)
    expected = torch.autograd.grad(ref, (q, k, v), dy.float())
    for grad, oracle in zip(grads, expected):
        torch.testing.assert_close(grad.float(), oracle.float(), atol=0.025, rtol=0.025)


@I.kernel
def specialized(
    x: I.In[I.f32, ("M", "N")],
    y: I.Out[I.f32, ("M", "N")],
    negate: I.Constexpr[bool] = False,
):
    if negate:
        y[:, :] = -x[:, :]
    else:
        y[:, :] = x[:, :] + 2.0


def test_constexpr_and_strides(target):
    backend, device = target
    op = I.jit(specialized, backend=backend)
    x = torch.randn(5, 5, device=device)
    torch.testing.assert_close(op(x), x + 2)
    supplied = torch.empty_like(x)
    op(x, supplied, True)
    torch.testing.assert_close(supplied, -x)
    assert op.root == I.canonical_ir(specialized, dimensions={"M": 5, "N": 5}, negate=True)
    for tensor, flag in ((x, False), (x, True), (x.T, True), (x.T, False), (x, False)):
        torch.testing.assert_close(
            op(tensor, negate=flag), -tensor if flag else tensor + 2
        )


@I.kernel
def gather(x: I.In[I.i32, ("N",)], ids: I.In[I.i32, ("K",)], y: I.Out[I.i32, ("K",)]):
    y[:] = I.gather(x, ids[:], ids[:] >= 0, I.i32(-1))


@I.kernel
def by_key(
    ids: I.In[I.i32, ("N",)], values: I.In[I.i32, ("N",)], y: I.Out[I.i32, (4,)]
):
    y[:] = I.reduce_by_key(
        ids[:], values[:], size=4, valid=True, combine=I.add, init=I.i32(0)
    )


@I.kernel
def atomic_add(counts: I.InOut[I.i32, (4,)], index: I.index):
    I.atomic.rmw(counts, index, I.i32(3), op="add")


@I.program
def default_member(x):
    y = I.output(I.f32, (x.dim(0), x.dim(1)))
    specialized(x, y)
    return y


def test_program_default_and_enum(target):
    from test_canonical import chosen, Mode

    backend, device = target
    x = torch.rand(3, 5, device=device) + 1
    torch.testing.assert_close(I.jit(default_member, backend=backend)(x), x + 2)
    op = I.jit(chosen, backend=backend)
    torch.testing.assert_close(op(x[0], mode=Mode.PASS), x[0])
    torch.testing.assert_close(op(x[0]), torch.log2(x[0] * 2))


@pytest.mark.parametrize(
    "operation",
    [
        "gather",
        "scatter_reduce",
        "reduce_by_key",
        "atomic.rmw",
        "tensor_scaled_contract",
        "sparse_contract",
    ],
)
def test_structured_lowering(target, operation):
    from test_canonical import sparse

    backend, device = target

    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    if operation == "gather":
        kernel, args, ref = (
            gather,
            (ints([3, 5, 7]), ints([2, -1, 0])),
            ints([7, -1, 3]),
        )
    elif operation == "scatter_reduce":
        kernel, args = examples.count_routes, (ints([[0, 1, 1, 3]]), ints([0] * 4))
        ref = ints([1, 2, 0, 1])
    elif operation == "reduce_by_key":
        kernel, args = by_key, (ints([1, 1, 3]), ints([2, 5, -1]))
        ref = ints([0, 7, 0, -1])
    elif operation == "atomic.rmw":
        kernel, args, ref = atomic_add, (ints([0] * 4), 2), ints([0, 0, 3, 0])
    elif operation == "tensor_scaled_contract":
        a = torch.ones((2, 1, 32), device=device).to(torch.float8_e4m3fn)
        b = torch.ones((1, 32, 3), device=device).to(torch.float8_e4m3fn)
        sa = torch.full((2, 1), 127, device=device, dtype=torch.uint8)
        kernel, args = examples.fp8_gemm, (a, sa, b, sa.new_full((1, 3), 127))
        ref = a.float().reshape(2, 32) @ b.float().reshape(32, 3)
    else:
        a = torch.ones(2, 16, device=device, dtype=torch.float16)
        b = torch.arange(96, device=device, dtype=torch.float16).reshape(32, 3)
        first = torch.zeros(2, 8, device=device, dtype=torch.int64)
        kernel, args = sparse, (a, first, first + 2, b)
        ref = b.float()[::2].sum(0).expand(2, 3)
    result = I.jit(kernel, backend=backend)(*args)
    torch.testing.assert_close(result, ref)
