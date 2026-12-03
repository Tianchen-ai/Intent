"""Runtime facts, optional SDK diagnostics, and the registered operator ABI."""

import ast
import builtins
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import intentdsl as I
from conftest import resolve_compiler_library
from runtime.cpu.binding import profile


@pytest.mark.parametrize(
    "model,arch,bits,flags,workers,family",
    [
        ("AMD EPYC 9654", "x86_64", 512, "avx2 avx512f", 3, "avx512"),
        ("Intel(R) Core(TM) i9-14900K", "x86_64", 256, "avx2", 5, "avx2"),
        (
            "Intel(R) Xeon(R) Platinum 8470Q",
            "x86_64",
            512,
            "avx512f amx_tile",
            2,
            "amx",
        ),
        ("SpacemiT X60", "riscv64", 256, "rv64gcv", 3, "rvv"),
        ("Generic RVV core", "riscv64", 1024, "rv64gcv", 4, "rvv"),
    ],
)
def test_cpu_facts(tmp_path, monkeypatch, model, arch, bits, flags, workers, family):
    scope = tuple(range(6))
    cpuinfo = tmp_path / "cpuinfo"
    field = "flags" if arch == "x86_64" else "isa"
    cpuinfo.write_text(
        "\n\n".join(
            f"processor: {cpu}\nmodel name: {model}\n{field}: {flags}" for cpu in scope
        )
    )
    for cpu in scope:
        for level, capacity in enumerate(("48K", "1M", "32M"), 1):
            entry = tmp_path / f"cpu{cpu}" / "cache" / f"index{level}"
            entry.mkdir(parents=True)
            for name, val in (
                ("type", "Unified"),
                ("level", str(level)),
                ("size", capacity),
            ):
                (entry / name).write_text(val)
    monkeypatch.setattr(profile, "SYS_CPU", tmp_path)
    monkeypatch.setattr(profile, "CPUINFO", cpuinfo)
    monkeypatch.setattr(profile.platform, "machine", lambda: arch)
    for fn in (
        profile.cpu_records,
        profile.private_cache_bytes,
        profile.machine_profile,
    ):
        fn.cache_clear()
    try:
        options = profile.machine_profile(scope, workers, bits)
        assert options["calibration"] == profile.calibration(scope, workers, bits)
        assert options["isa_family"] == family and options["arch"] == arch
        assert set(flags.split()) <= set(options["isa_extensions"])
        assert options["vector_bits"] == bits and options["workers"] == workers
        assert options["vlen_bits"] == (bits if family == "rvv" else 0)
        assert [options[f"l{i}_cache_bytes"] for i in (1, 2, 3)] == [
            48 << 10,
            1 << 20,
            32 << 20,
        ]
        root = Path(__file__).resolve().parents[2]
        assert (
            root
            / "exits/weft/capabilities"
            / (options["calibration"] + ".calibration.json")
        ).is_file()
    finally:
        for fn in (
            profile.cpu_records,
            profile.private_cache_bytes,
            profile.machine_profile,
        ):
            fn.cache_clear()


@pytest.mark.parametrize(
    "name,sm,count,l2",
    [
        ("NVIDIA A100-SXM4-80GB", 80, 108, 40 << 20),
        ("GPU without a model string", 86, 28, 3 << 20),
        ("NVIDIA GeForce RTX 4090", 89, 128, 72 << 20),
        ("Anonymous Hopper", 90, 132, 50 << 20),
        ("Anonymous Blackwell", 100, 148, 126 << 20),
        ("NVIDIA GeForce RTX 5090 D", 120, 170, 96 << 20),
        ("Future device", 121, 120, 88 << 20),
    ],
)
def test_cuda_properties(monkeypatch, name, sm, count, l2):
    torch = pytest.importorskip("torch")
    from runtime.triton.binding.target import Target as TritonTarget
    props = SimpleNamespace(
        name=name,
        major=sm // 10,
        minor=sm % 10,
        multi_processor_count=count,
        regs_per_multiprocessor=65536,
        shared_memory_per_block=49152,
        shared_memory_per_block_optin=98304,
        shared_memory_per_multiprocessor=102400,
        L2_cache_size=l2,
        warp_size=32,
        max_threads_per_block=1024,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    target = TritonTarget()
    options = target.options((torch.device("cuda:0"), True))
    assert (options["sm"], options["sm_count"], options["l2_cache_bytes"]) == (
        sm,
        count,
        l2,
    )
    assert (
        options["shared_per_sm"] == 102400
        and options["dynamic_shared_per_block"] == 98304
    )
    assert options["calibration"] == ("sm90" if sm < 100 else "sm120")
    assert options["allow_tma"] == (sm >= 90)
    assert options["tensor_cores"] and options["fp8_tensor_cores"] == (sm >= 89)
    assert not target.options((torch.device("cuda:0"), False))["allow_tma"]


def test_no_source_generating_sibling_or_histogram_dispatch():
    root = Path(__file__).resolve().parents[2]
    obsolete = (
        "runtime.cpu.launch.sibling_native",
        "runtime.bangc.launch.sibling_native",
        "runtime.cutile.launch.histogram",
    )
    for module in obsolete:
        assert not (root / (module.replace(".", "/") + ".py")).exists()
    for folder in ("runtime", "frontend/python"):
        for path in (root / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    assert node.module not in obsolete, path
                    assert not any(
                        n.name
                        in {"compose_histogram", "SiblingCall", "BangcSiblingCall"}
                        for n in node.names
                    ), path
                elif isinstance(node, ast.Import):
                    assert not any(n.name in obsolete for n in node.names), path
    assert not (root / "runtime/cutile/kernels/histogram.cu").exists()


@I.kernel
def square(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    row = x[:, :]
    y[:, :] = row * row


@I.program
def square_twice(x):
    mid = I.workspace(I.f32, (x.dim(0), x.dim(1)))
    out = I.output(I.f32, (x.dim(0), x.dim(1)))
    square(x, mid)
    square(mid, out)
    return out


def test_program_replays_compiled_members(tmp_path, monkeypatch):
    pytest.importorskip("weft_core")
    import numpy as np

    monkeypatch.setenv("INTENT_CPU_THREADS", "3")
    monkeypatch.setenv("INTENT_CACHE_DIR", str(tmp_path / "cache"))
    program = I.jit(square_twice, backend="weft", library=resolve_compiler_library())
    x = np.arange(21, dtype=np.float32).reshape(3, 7) / 10
    prepared = program.prepare(x)
    assert prepared.labels == ("square", "square")
    assert len(prepared.receipt["steps"]) == 2
    prepared.execute()
    np.testing.assert_allclose(prepared.result(), np.square(np.square(x)))
    for sample in (x, x + 1):
        np.testing.assert_allclose(program(sample), np.square(np.square(sample)))


@pytest.mark.parametrize(
    ("dtype", "code"),
    [
        ("i8", "i1"),
        ("u16", "u2"),
        ("u32", "u4"),
        ("u64", "u8"),
        ("f32", "f4"),
        ("bool", "?"),
    ],
)
def test_numpy_workspace_dtype(dtype, code):
    import numpy as np
    from runtime.kir.binding.numpy_views import allocate

    assert allocate((3,), dtype, "cpu").dtype == np.dtype(code)


def test_registered_custom_opcheck(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("weft_core")
    monkeypatch.setenv("INTENT_CPU_THREADS", "2")
    monkeypatch.setenv("INTENT_CACHE_DIR", str(tmp_path / "cache"))
    op = I.jit(square, backend="weft", library=resolve_compiler_library())

    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])

    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        return dy * (2 * x)

    op.register_autograd(backward, setup_context=setup_context)
    for shape in ((3, 9), (7, 13)):
        x = torch.randn(shape, requires_grad=True)
        results = torch.library.opcheck(op.torch_op, (x,))
        assert results == {
            key: "SUCCESS"
            for key in (
                "test_schema",
                "test_autograd_registration",
                "test_faketensor",
                "test_aot_dispatch_dynamic",
            )
        }
        y = op(x)
        torch.testing.assert_close(y, x.square())
        (grad,) = torch.autograd.grad(y.sum(), (x,))
        torch.testing.assert_close(grad, 2 * x)


@pytest.mark.parametrize(
    ("package", "entry", "hint"),
    [
        ("weft_core", "weft", "weft-core"),
        ("torch_mlu", "bangc", "Cambricon"),
        ("cuda.tile", "cutile", "cuda-tile"),
        ("triton", "triton", "CUDA PyTorch"),
    ],
)
def test_missing_python_sdk(monkeypatch, package, entry, hint):
    if entry != "weft":
        pytest.importorskip("torch")
    original = builtins.__import__

    def missing(name, *args, **kwargs):
        if name == package or name.startswith(package + "."):
            raise ModuleNotFoundError(f"No module named {package}", name=package)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing)
    with pytest.raises(RuntimeError, match=hint) as err:
        if entry == "cutile":
            runpy.run_module("runtime.cutile.launch.call")
        elif entry == "triton":
            from runtime.triton.binding.target import _triton_provenance

            _triton_provenance.cache_clear()
            _triton_provenance("")
        elif entry == "weft":
            from runtime.weft.binding.target import _weft_provenance

            _weft_provenance.cache_clear()
            _weft_provenance()
        else:
            torch = pytest.importorskip("torch")
            from runtime.bangc.binding.target import Target

            monkeypatch.delattr(torch, "mlu", raising=False)
            Target().profile(SimpleNamespace(type="mlu"), ())
    assert "\n" not in str(err.value)


def test_missing_mojo_compiler(monkeypatch):
    from runtime.mojo.binding.target import discover, shutil

    monkeypatch.setattr(shutil, "which", lambda _: None)
    discover.cache_clear()
    with pytest.raises(RuntimeError, match="set INTENT_MOJO"):
        discover((0,))


def test_missing_torch_triton_registration(monkeypatch):
    torch = pytest.importorskip("torch")
    from intentdsl.torch_ops import _triton_registration

    monkeypatch.delattr(torch.library, "triton_op", raising=False)
    with pytest.raises(RuntimeError, match="upgrade PyTorch"):
        _triton_registration()
