"""A legal i32 coordinate can have an unrepresentable signed i32 byte pitch."""

import json

import pytest
import intentdsl as I
from compilerinfra import Compiler
from conftest import resolve_compiler_library
from test_elementwise_lowering import pointwise_ir, target_options


@pytest.mark.parametrize(
    "stride,bits", [(1, 32), ((1 << 29) - 1, 32), (1 << 29, 64), (1 << 31, 64)]
)
def test_cutile_byte_pitch(stride, bits):
    opts = target_options("cutile")
    opts.update(
        index_bits=32, arguments=[dict(shape=[2], strides=[stride]), dict(shape=[2], strides=[1])]
    )
    with (
        Compiler(resolve_compiler_library()) as base,
        base.derive({"exits": {"cutile": {"options": opts}}}) as cc,
    ):
        src = json.loads(cc.compile(pointwise_ir("negate", 1, "f32", "f32"), exit="cutile"))[
            "source"
        ]
    assert ("IndexedWithInt64" in src) == (bits == 64)


def test_bangc_wide_strided_dma():
    import examples

    opts = target_options("bangc")
    # f16 row pitch is exactly 2 GiB. The per-row transfer still fits in NRAM.
    pitch = 1 << 30
    opts["arguments"] = [
        dict(shape=[64, 128], strides=[pitch, 1]),
        dict(shape=[128, 64], strides=[64, 1]),
        dict(shape=[64, 64], strides=[64, 1]),
    ]
    with (
        Compiler(resolve_compiler_library()) as base,
        base.derive({"exits": {"bangc": {"options": opts}}}) as cc,
    ):
        data, _ = cc.compile_runtime(I.canonical_ir(examples.gemm), exit="bangc")
        src = json.loads(data)["source"]
    assert str(pitch) + "LL" in src
    assert "(long long)(" + str(pitch) + "LL)" in src
    assert all(str(pitch) + "LL" not in line for line in src.splitlines() if "__memcpy" in line)


def test_bangc_reads_wide_matrix_on_device():
    import os
    from pathlib import Path

    if not (Path(os.environ.get("NEUWARE_HOME", "/usr/local/neuware")) / "bin/cncc").exists():
        pytest.skip("requires CNCC and MLU")
    import examples
    import numpy as np
    from bangc_device import run

    pitch = 1 << 30
    opts = target_options("bangc")
    opts["arguments"] = [
        dict(shape=[2, 128], strides=[pitch, 1]),
        dict(shape=[128, 64], strides=[64, 1]),
        dict(shape=[2, 64], strides=[64, 1]),
    ]
    with (
        Compiler(resolve_compiler_library()) as base,
        base.derive({"exits": {"bangc": {"options": opts}}}) as cc,
    ):
        p, _ = cc.compile_runtime(I.canonical_ir(examples.gemm), exit="bangc")
    a = np.arange(256, dtype=np.float16).reshape(2, 128) % 7
    b = np.ones((128, 64), dtype=np.float16)
    b[:, ::2] *= 2
    out = np.full((2, 64), -99, dtype=np.float16)
    run(json.loads(p), [a, b, out], first_pitch=1 << 31)
    np.testing.assert_array_equal(out, a.astype("d") @ b.astype("d"))


def test_cutile_reads_second_page_at_two_gib(tmp_path, cuda_device_lock):
    """Reserve the virtual gap and back only the two pages actually accessed."""
    import importlib.util
    from contextlib import ExitStack

    torch = pytest.importorskip("torch")
    ct = pytest.importorskip("cuda.tile")
    cuda = pytest.importorskip("cuda.bindings.driver")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    device = torch.device("cuda", torch.cuda.current_device())
    out = torch.empty(2, device=device)

    def checked(result):
        status, *values = result
        assert status == cuda.CUresult.CUDA_SUCCESS
        return values[0] if values else None

    prop = cuda.CUmemAllocationProp()
    prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = device.index
    access = cuda.CUmemAccessDesc()
    access.location = prop.location
    access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    pitch = 1 << 31
    page = checked(
        cuda.cuMemGetAllocationGranularity(
            prop, cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
        )
    )
    with ExitStack() as cleanup:
        base = int(checked(cuda.cuMemAddressReserve(pitch + page, 0, 0, 0)))
        cleanup.callback(cuda.cuMemAddressFree, base, pitch + page)
        for i in range(2):
            addr = base + i * pitch
            mem = checked(cuda.cuMemCreate(page, prop, 0))
            cleanup.callback(cuda.cuMemRelease, mem)
            checked(cuda.cuMemMap(addr, page, 0, mem, 0))
            cleanup.callback(cuda.cuMemUnmap, addr, page)
            checked(cuda.cuMemSetAccess(addr, page, [access], 1))
            checked(cuda.cuMemsetD32(addr, 0x3F800000 if i == 0 else 0x40000000, 1))

        class Pages:
            __cuda_array_interface__ = dict(
                shape=(2,), strides=(pitch,), typestr="<f4", data=(base, False), version=2
            )

        x = torch.as_tensor(Pages(), device=device)
        opts = target_options("cutile")
        opts.update(
            index_bits=32, arguments=[dict(shape=[2], strides=list(v.stride())) for v in (x, out)]
        )
        with (
            Compiler(resolve_compiler_library()) as compiler,
            compiler.derive({"exits": {"cutile": {"options": opts}}}) as cc,
        ):
            pkg = json.loads(cc.compile(pointwise_ir("negate", 1, "f32", "f32"), exit="cutile"))
        src = tmp_path / "wide_tile.py"
        src.write_text(pkg["source"])
        spec = importlib.util.spec_from_file_location("wide_tile", src)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        config = pkg["rows"][0]
        ct.launch(
            torch.cuda.current_stream(),
            tuple(pkg["grid"]),
            mod.kernel,
            (x, out, config["rows"], config["width"]),
        )
        assert out.tolist() == [-1.0, -2.0]
