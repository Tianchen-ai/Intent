"""Bound dtype and leading shape packs are visible in the physical KIR ABI."""
import ast
import pytest
import intentdsl as I
from compilerinfra import Compiler
from conftest import resolve_compiler_library
from intentdsl.signature import bind_view, resolve_signature, signature


T = I.DType("T", floating=True)


@pytest.mark.parametrize("default", ("f16", "bf16", "f32"))
def test_dtype_default_is_local_to_each_signature(default):
    node = ast.parse(f"""@I.kernel(dtype_defaults={{"T": I.{default}}})
def copy(x: I.In[T, ("N",)], y: I.Out[T, ("N",)]):
    y[:] = x[:]
""").body[0]
    sig = signature(node, {"T": T})
    assert [a["dtype"] for a in resolve_signature(sig, {"N": 3})] == [default, default]
    bound = {}
    bind_view(sig[0], "f64", (3,), bound)
    assert [a["dtype"] for a in resolve_signature(sig, bound)] == ["f64", "f64"]


@I.kernel
def row_bias(x: I.In[T, ("*B", "N")], bias: I.In[T, ("N",)], y: I.Out[T, ("*B", "N")]):
    for row in I.parallel(x.shape[:-1]):
        y[row, :] = x[row, :] + bias[...] + I.cast(1, T)


@I.kernel
def clamp(x: I.In[T, ("*B", "N")], y: I.Out[T, ("*B", "N")]):
    y[..., :] = I.maximum(x[..., :], I.cast(0.0, x.dtype))


@pytest.mark.parametrize("batch", [(), (3,), (2, 3)])
@pytest.mark.parametrize("dtype", ["f16", "bf16", "f32", "f64"])
def test_specialized_owner_domain_and_dtype(batch, dtype):
    with Compiler(resolve_compiler_library()) as cc:
        for kernel in (row_bias, clamp):
            ir = I.canonical_ir(kernel, dimensions={"T": dtype, "*B": batch, "N": 7})
            canonical = cc.compile(ir, exit="weft", through="kir@canonical", text=True)
            if kernel is row_bias:
                assert ir.count(b'"kir.forall"') == max(1, len(batch))
                if not batch:
                    # Without bound layout facts the single iteration executes
                    # in place on the physical vector. No row mask is needed.
                    assert b'"kir.forall"' not in canonical
            assert f"memref<{''.join(str(n)+'x' for n in batch)}7x{dtype},".encode() in ir


def test_unify_each_input_into_the_same_bindings():
    formals = signature(ast.parse(row_bias.source).body[0], dict(row_bias.symbols))
    bound = {}
    bind_view(formals[0], "f16", (3, 5, 7), bound)
    bind_view(formals[1], "f16", (7,), bound)
    assert bound == {"T": "f16", "*B": (3, 5), "N": 7}
    assert resolve_signature(formals, bound)[2] == dict(name="y", dtype="f16", dims=[3, 5, 7], direction="Out")
    with pytest.raises(ValueError, match="inconsistent binding for T"):
        bind_view(formals[1], "bf16", (7,), bound)
    with pytest.raises(ValueError, match="inconsistent binding for \\*B"):
        bind_view(formals[0], "f16", (3, 7), bound)
    with pytest.raises(ValueError, match="floating-point dtype"):
        bind_view(formals[0], "i32", (3, 7), {})
    with pytest.raises(ValueError, match="specialization for dtype T"):
        I.canonical_ir(row_bias)


@I.fn
def leading_extent(x):
    return x.dim(0)


@I.kernel
def observed_axis(x: I.In[T, ("*B", "N")], y: I.Out[T, ("*B", "N")]):
    y[..., :] = x[..., :] + I.cast(leading_extent(x), T)


@I.kernel
def broadcast_into_batch(x: I.In[T, ("*B", "N")], offsets: I.In[T, ("K", "N")],
                         y: I.Out[T, ("*B", "N")]):
    y[..., :] = x[..., :] + offsets[:, :]


@I.kernel
def observed_coordinate(x: I.In[T, ("*B", "N")], y: I.Out[T, ("*B", "N")]):
    for i in I.parallel(x.dim(0)):
        for j in I.parallel(x.dim(1)):
            y[i, j, :] = x[i, j, :] + I.cast(i, T)


def test_only_independent_batch_axes_are_coalesced():
    torch = pytest.importorskip("torch")
    pytest.importorskip("weft_core")
    x = torch.zeros(3, 5, 7)
    bias = torch.arange(35, dtype=x.dtype).reshape(5, 7)
    disable = {"nodes": {"kir": {"optimizations": {"levels/algorithm/kir::collapse-batch": False}}}}
    for kernel, args, expected, collapsed, config in [
        (clamp, (x,), x, True, {}),
        (row_bias, (x, bias[0]), x + bias[0] + 1, True, {}),
        (row_bias, (x, bias[0]), x + bias[0] + 1, False, disable),
        (observed_axis, (x,), x + 3, False, {}),
        (observed_coordinate, (x,), x + torch.arange(3)[:, None, None], False, {}),
        (broadcast_into_batch, (x, bias), x + bias, False, {}),
        (clamp, (x.transpose(0, 1),), x.transpose(0, 1), False, {}),
    ]:
        jit = I.jit(kernel, backend="weft", configuration=config)
        call = jit.prepare(*args)
        assert bool(call.batch_shapes) == collapsed
        if collapsed:
            assert b"memref<15x7xf32," in jit.root
            if kernel is row_bias:
                assert jit.root.count(b'"kir.forall"') == 1
        call.execute()
        torch.testing.assert_close(call.result(), expected)


def test_empty_batch_keeps_explicit_parallel_row():
    import examples

    torch = pytest.importorskip("torch")
    pytest.importorskip("weft_core")
    gate = torch.linspace(-4, 4, 127).to(torch.bfloat16)
    up = torch.linspace(2, 1, 127).to(torch.bfloat16)
    jit = I.jit(examples.swiglu, backend="weft")
    call = jit.prepare(gate, up)
    assert b'"kir.forall"' in jit.root and b'layout = "ia"' in jit.root
    call.execute()
    torch.testing.assert_close(call.result(), torch.nn.functional.silu(gate.float()).to(gate.dtype) * up)


def test_empty_batch_region_fold_retains_row_reduction():
    import examples

    torch = pytest.importorskip("torch")
    pytest.importorskip("weft_core")
    x = torch.linspace(-3, 5, 257)
    jit = I.jit(examples.softmax, backend="weft")
    call = jit.prepare(x)
    assert call.batch_shapes == ((0, (1, 257)), (1, (1, 257)))
    assert b'"kir.region_fold"' in jit.root and b"axis = 1 : i64" in jit.root
    call.execute()
    torch.testing.assert_close(call.result(), x.softmax(0))


@I.kernel
def joined_rows(x: I.In[T, ("*B", "N")], bias: I.In[T, ("N",)], y: I.Out[T, ("*B", "K")]):
    rows = I.reshape(x[..., :], x.shape)
    y[..., :] = I.join(rows, I.broadcast(bias[:], x.shape), axis=-1)


def test_shape_and_join_maps_preserve_batch_coordinates():
    from test_elementwise_lowering import target_options

    options = target_options("weft")
    options["arguments"] = [
        dict(shape=[2, 3, 7], strides=[21, 7, 1], batch_rank=2),
        dict(shape=[7], strides=[1]),
        dict(shape=[2, 3, 14], strides=[42, 14, 1], batch_rank=2),
    ]
    physical = I.canonical_ir(joined_rows, dimensions={"*B": (2, 3), "N": 7, "K": 14, "T": "f32"})
    with Compiler(resolve_compiler_library(), {"exits": {"weft": {"options": options}}}) as cc:
        root = cc.compile(physical, exit="weft", through="kir@canonical", text=True)
    assert b"memref<6x7xf32," in root and b"memref<6x14xf32," in root
    assert b'"kir.join"' in root and b"axis = 1 : i64" in root


def test_batched_contraction_executes_after_collapse():
    import examples

    torch = pytest.importorskip("torch")
    pytest.importorskip("weft_core")
    a = torch.randn(2, 3, 4, 7)
    b = torch.randn(2, 3, 7, 5)
    call = I.jit(examples.batched_gemm, backend="weft").prepare(a, b)
    assert call.batch_shapes == ((0, (6, 4, 7)), (1, (6, 7, 5)), (2, (6, 4, 5)))
    call.execute()
    torch.testing.assert_close(call.result(), a @ b)


@pytest.mark.parametrize("backend", ["weft", "mojo", "triton", "cutile"])
def test_same_jit_accepts_different_dtypes_and_batch_strides(backend):
    import shutil
    torch = pytest.importorskip("torch")
    device = "cuda" if backend in {"triton", "cutile"} else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if backend == "mojo" and not shutil.which("mojo"):
        pytest.skip("requires Mojo")
    if backend != "mojo":
        pytest.importorskip({"weft": "weft_core", "triton": "triton", "cutile": "cuda.tile"}[backend])
    jit = I.jit(clamp, backend=backend)
    for shape, dtype in [((17,), torch.float16), ((17,), torch.float32),
                         ((2, 3, 17), torch.float32), ((2, 3, 17), torch.bfloat16)]:
        x = torch.arange(0, torch.Size(shape).numel(), device=device).reshape(shape).to(dtype) - 31
        if dtype == torch.bfloat16:
            x = x.transpose(0, 1)
        y = jit.run(x)
        torch.testing.assert_close(y, torch.maximum(x, torch.zeros_like(x)), rtol=0, atol=0)
