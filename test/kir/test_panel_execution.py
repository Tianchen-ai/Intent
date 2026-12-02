"""Real exit packages and numerical checks for batched online and source KIR."""

import ctypes
from dataclasses import asdict
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import pytest
from test_elementwise_lowering import compiler, emitted_package, target_options

SHAPES = [(2, 2, 3, 4), (2, 2, 131, 4), (2, 2, 131, 5), (2, 2, 3, 5), (2, 2, 3)]


def attention_ir(dtype, mode):
    src = (
        Path(__file__)
        .with_name("ir")
        .joinpath("batched_lse.mlir")
        .read_text()
        .replace("bf16", dtype)
    )
    if mode in ("strict", "source"):
        attr = "kir.strict_numerics" if mode == "strict" else 'kir.normalization = "source"'
        src = src.replace("kir.structured,", "kir.structured, " + attr + ",")
    if mode == "widen":
        src = src.replace(
            '%v8 = "kir.tensor_contract"(%v5, %v7)',
            (
                '%q32 = "kir.map"(%v5) {opcode = "cast"} : (tensor<?x?x?x?x'
                + dtype
                + ">) -> tensor<?x?x?x?xf32>\n"
                '%v8 = "kir.tensor_contract"(%q32, %v7)'
            ),
        )
        src = src.replace(
            "acc = f32} : (tensor<?x?x?x?x" + dtype + ">,", "acc = f32} : (tensor<?x?x?x?xf32>,", 1
        )
    if mode == "log2":
        src = src.replace('opcode = "log"', 'opcode = "log2"').replace(
            '%v23 = "kir.map"(%v13,',
            '%log2e = "kir.constant"() {value = 1.442695 : f32} : () -> f32\n'
            '%base = "kir.map"(%v13, %log2e) {opcode = "mul"} : (tensor<?x?x?xf32>, f32) -> tensor<?x?x?xf32>\n'
            '%v23 = "kir.map"(%base,',
        )
    return src.encode()


def package(backend, dtype, mode):
    opts = target_options(backend)
    opts["arguments"] = [
        dict(shape=s, strides=[math.prod(s[i + 1 :]) for i in range(len(s))]) for s in SHAPES
    ]
    return emitted_package(attention_ir(dtype, mode), backend, opts)


@pytest.mark.parametrize("backend", ["triton", "cutile", "mojo", "bangc", "weft"])
@pytest.mark.parametrize("mode", ["online", "log2", "source", "strict", "widen"])
def test_panel_callable(backend, mode):
    p = package(backend, "bf16", mode)
    assert p["task"] if backend == "weft" else p["source"]


@pytest.mark.parametrize("mode", ["online", "strict", "source"])
def test_normalization_schedule(mode):
    opts = target_options("weft")
    opts["arguments"] = [
        dict(shape=s, strides=[math.prod(s[i + 1 :]) for i in range(len(s))]) for s in SHAPES
    ]
    with compiler().derive({"exits": {"weft": {"options": opts}}}) as cc:
        ir = cc.compile(attention_ir("bf16", mode), exit="weft", through="cpu@panels", text=True)
    if mode == "online":
        assert b"scf.for" in ir and b"iter_args" in ir and b"tensor.extract_slice" in ir
    else:
        assert b"scf.for" not in ir
        assert ir.count(b'"kir.reduce"') == 2 and ir.count(b'"kir.tensor_contract"') == 2


@lru_cache(maxsize=4)
def mojo_target(binary, mtime_ns):
    return subprocess.check_output([binary, "build", "--print-effective-target"], text=True)


@lru_cache(maxsize=1)
def weft_target():
    from weft_core.compile_ir import parse_options
    from weft_core.cpu import target

    cpu = target("native")
    return cpu, parse_options(None, cpu).hash()


def owner_function(backend, package):
    """Load the bare owner entry used by these ABI tests (no host wrapper)."""
    base = compiler()
    disk = base.runtime("kir", "cache.disk")
    if backend == "mojo":
        binary = shutil.which(os.environ.get("MOJO_BIN") or os.environ.get("INTENT_MOJO") or "mojo")
        if not binary:
            pytest.skip("requires Mojo SDK")
        stat = Path(binary).stat()
        command = [binary, "build", "--emit", "shared-lib"]
        tool = [command, stat.st_mtime_ns, stat.st_size, mojo_target(binary, stat.st_mtime_ns)]
        source, entry = package["source"], "owner_task"
    else:
        weft = pytest.importorskip("weft_core")
        from weft_core.compiler import identity

        cpu, options = weft_target()
        tool = [identity(), asdict(cpu), options]
        source, entry = package["task"], "owner_task_instance"
    key = disk.cache_key([base.installation_identity, backend, source, tool])
    cache = disk.FileCacheManager(key, namespace="test-owner-libraries")
    path = cache.get_file("owner.so")
    if path is None:
        if backend == "mojo":
            with TemporaryDirectory() as tmp:
                src, lib = Path(tmp, "owner.mojo"), Path(tmp, "owner.so")
                src.write_text(source)
                subprocess.run([*command, src, "-o", lib], check=True)
                path = cache.put(lib.read_bytes(), "owner.so")
        else:
            artifact = weft.compile_weftir(source, target=cpu)
            # Preserve the artifact's $ORIGIN-relative runtime dependencies.
            # The toolchain options include their installed paths and build identities.
            for relative, installed in artifact.metadata.runtime_files.items():
                dependency = Path(cache.cache_dir, relative)
                dependency.parent.mkdir(parents=True, exist_ok=True)
                try:
                    dependency.symlink_to(installed)
                except FileExistsError:
                    if dependency.resolve() != Path(installed).resolve():
                        raise
            path = cache.put(Path(artifact.library).read_bytes(), "owner.so")
    return getattr(ctypes.CDLL(path), entry)


def launch_gpu(backend, package, args):
    torch = pytest.importorskip("torch")

    base = compiler()
    kernel = base.runtime(backend, "cache.source").load(package["source"], "kernel")
    row = package["rows"][0]
    params = (*args, row["rows"], row["width"])
    grid = tuple(package["grid"])
    force = base.runtime("kir", "cache.disk").always_compile()
    with pytest.MonkeyPatch.context() as patch:
        if backend == "triton":
            if force:
                patch.setenv("TRITON_ALWAYS_COMPILE", "1")
            kernel[grid](*params, **row["native"])
        else:
            import cuda.tile as ct
            dispatcher = base.runtime("cutile", "launch.dispatcher")
            if force:
                patch.setattr(dispatcher.default_tile_context.config, "cache_dir", None)
            bound = dispatcher.BoundKernel(
                kernel._pyfunc, hints={}, arch=torch.cuda.get_device_capability(),
                source_hash=hashlib.sha256(package["source"].encode()).hexdigest(),
            )
            bound.prepare_native(params)
            ct.launch(torch.cuda.current_stream(), grid, bound, params)


def execute(backend, p, args, owners):
    if backend == "bangc":
        if not (Path(os.environ.get("NEUWARE_HOME", "/usr/local/neuware")) / "bin/cncc").exists():
            pytest.skip("requires CNCC and MLU")
        torch = pytest.importorskip("torch")
        from bangc_device import run

        arrays = [
            (
                x
                if isinstance(x, float)
                else (x.view(torch.int16) if x.dtype == torch.bfloat16 else x).numpy()
            )
            for x in args
        ]
        run(p, arrays)
    elif backend in ("triton", "cutile"):
        if backend == "cutile":
            pytest.importorskip("cuda.tile")
        launch_gpu(backend, p, args)
    else:
        fn = owner_function(backend, p)
        fn.argtypes = [
            ctypes.c_float if isinstance(v, float) else ctypes.c_void_p for v in args
        ] + [ctypes.c_int64] * 2
        fn(*[v if isinstance(v, float) else v.data_ptr() for v in args], 0, owners)


@pytest.mark.parametrize("backend", ["weft", "mojo", "triton", "cutile", "bangc"])
@pytest.mark.parametrize("element,mode", [("f16", "online"), ("bf16", "log2"), ("bf16", "strict")])
def test_panel_values(backend, element, mode):
    torch = pytest.importorskip("torch")
    device = "cuda" if backend in ("triton", "cutile") else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    g = torch.Generator().manual_seed(123)
    dtype = torch.bfloat16 if element == "bf16" else torch.float16
    q, k, v = [torch.randn(s, generator=g).to(dtype).to(device) for s in SHAPES[:3]]
    # Force running maxima to change across panel boundaries.
    k[..., -2:, :] *= 4
    out, lse = [torch.full(s, float("nan"), device=device) for s in SHAPES[3:]]
    execute(backend, package(backend, element, mode), [q, k, v, out, lse], lse.numel())
    scores = q.double() @ k.double().transpose(-1, -2)
    ref_lse = torch.logsumexp(scores, -1)
    if mode == "log2":
        ref_lse /= math.log(2)
    torch.testing.assert_close(lse.double(), ref_lse, atol=1e-5, rtol=2e-5)
    torch.testing.assert_close(out.double(), scores.softmax(-1) @ v.double(), atol=1e-5, rtol=2e-5)


@pytest.mark.parametrize("backend", ["weft", "mojo", "triton", "cutile", "bangc"])
@pytest.mark.parametrize("program", ["region_scan", "region_fold", "weighted_contract"])
def test_region_values(backend, program):
    torch = pytest.importorskip("torch")
    device = "cuda" if backend in ("triton", "cutile") else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    src = Path(__file__).with_name("ir").joinpath(program + ".mlir").read_bytes()
    rng = torch.Generator().manual_seed(456)

    def values(shape):
        return torch.randn(shape, generator=rng).to(device)

    if program == "region_scan":
        x = values((37,))
        out = torch.empty_like(x)
        total = torch.empty((1,), device=device)
        args = [x, out, total]
        owners = 1
    else:
        q, k, v = values((8, 4)), values((37, 4)), values((37, 5))
        out = torch.empty((8, 5), device=device)
        args = [q, k, v, out, 0.5]
        scores = (q.double() @ k.double().T) * 0.5
        if program == "weighted_contract":
            bias = values((37,))
            args.insert(3, bias)
            scores += bias.double()
            scores.masked_fill_(
                torch.arange(37, device=device)[None, :] > torch.arange(8, device=device)[:, None],
                -float("inf"),
            )
        owners = out.numel()
    opts = target_options(backend)
    opts["arguments"] = [
        None if isinstance(a, float) else dict(shape=list(a.shape), strides=list(a.stride()))
        for a in args
    ]
    pkg = emitted_package(src, backend, opts)
    execute(backend, pkg, args, owners)
    if program == "region_scan":
        torch.testing.assert_close(out.double(), x.double().cumsum(0), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            total.double(), x.double().sum().reshape(1), atol=1e-5, rtol=1e-5
        )
    else:
        torch.testing.assert_close(
            out.double(), scores.softmax(-1) @ v.double(), atol=1e-5, rtol=2e-5
        )
