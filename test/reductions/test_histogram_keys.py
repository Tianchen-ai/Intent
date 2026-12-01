"""Regression for an author cast crossing a fused GPU histogram."""
import os

import pytest


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_histogram_key_conversion(backend):
    torch = pytest.importorskip("torch")
    from conftest import resolve_compiler_library
    resolve_compiler_library()
    if not torch.cuda.is_available():
        pytest.skip("requires an installed IntentDSL product and CUDA")
    import intentdsl
    import examples

    # A negative fraction truncates into bin zero. A wide integer that
    # aliases zero in its low 32 bits remains outside the range.
    for program, keys, extra, dtype in (
        (examples.histogram, [-0.75, 1.5] + [-1.25] * 254, (), torch.float32),
        (examples.histogram_from_indices, [0, 1, 1 << 32], (256,), torch.int64),
    ):
        x = torch.tensor(keys, dtype=dtype, device="cuda")
        try:
            counts = intentdsl.jit(program, backend=backend).run(x, *extra)
        except ValueError as error:
            if ("stage 'block@formed'" in str(error) and
                    "no structured execution lowering for kir.domain\n" in str(error)):
                pytest.xfail("block@formed lacks the histogram partition domain")
            raise
        expected = torch.zeros_like(counts)
        expected[:2] = 1
        torch.testing.assert_close(counts, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["float32", "int64"])
def test_bangc_histogram_all_filter_groups_and_tail(dtype):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    from conftest import resolve_compiler_library
    resolve_compiler_library()
    if not torch.mlu.is_available():
        pytest.skip("requires an installed IntentDSL product and MLU")
    import intentdsl
    import examples

    values = [0, 1, 63, 64, 127, 128, 191, 192, 255, 256, -7]
    if dtype == "int64":
        values += [65536, 1 << 32, (1 << 32) + 1, -(1 << 32), 1 << 62]
        program, extra = examples.histogram_from_indices, (256,)
    else:
        values += [-0.75, 1.75, 65536., -65536.]
        program, extra = examples.histogram, ()
    n = 16 * 8192 + 37
    host = torch.tensor(values, dtype=getattr(torch, dtype)).repeat(n // len(values) + 1)[:n]
    keys = host.long()
    expected = torch.bincount(keys[(keys >= 0) & (keys < 256)], minlength=256)
    # torch_mlu 1.13 narrows LongTensor in its CPU-to-MLU copy. Transfer the
    # input bytes so the native i64 kernel sees the out-of-range high words.
    samples = host.view(torch.uint8).to("mlu").view(host.dtype)
    actual = intentdsl.jit(program, backend="bangc").run(samples, *extra).cpu()
    torch.testing.assert_close(actual, expected.to(actual.dtype), rtol=0, atol=0)
