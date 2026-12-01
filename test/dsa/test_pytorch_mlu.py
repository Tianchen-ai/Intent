"""Minimal MLU370 PyTorch Library eager + Meta integration test."""

import torch
import intentdsl as I

try:
    import pytest
except ImportError:
    pytest = None

try:
    import torch_mlu  # noqa: F401

    _HAS_MLU = hasattr(torch, "mlu") and torch.mlu.is_available()
except ImportError:
    _HAS_MLU = False


@I.kernel
def _relu_add(
    x: I.In[I.f32, ("M", "N")],
    bias: I.In[I.f32, ("M", "N")],
    y: I.Out[I.f32, ("M", "N")],
):
    for r in I.parallel(x.dim(0)):
        v = x[r, :] + bias[r, :]
        y[r, :] = I.maximum(v, I.cast(0, I.f32))


def test_mlu_pytorch_eager_and_device_guard():
    if not _HAS_MLU:
        if pytest is not None:
            pytest.skip("MLU hardware required")
        return
    op = I.jit(_relu_add, backend="bangc")

    # Meta shape inference via torch.library.Library("intentdsl", "IMPL", "Meta")
    xm = torch.empty(32, 256, dtype=torch.float32, device="meta")
    bm = torch.empty(32, 256, dtype=torch.float32, device="meta")
    ym = op(xm, bm)
    assert ym.device.type == "meta" and ym.shape == (32, 256)

    # Re-importing the integration may create new ops in the same process.
    import importlib
    from intentdsl import torch_ops

    importlib.reload(torch_ops)
    second = I.jit(_relu_add, backend="bangc")
    assert second(xm, bm).shape == ym.shape

    # Eager execution via torch.library.Library("intentdsl", "IMPL", "MLU")
    x = torch.randn(32, 256, dtype=torch.float32).to("mlu:0")
    b = torch.randn(32, 256, dtype=torch.float32).to("mlu:0")
    y = op(x, b)
    ref = torch.relu(x.cpu() + b.cpu())
    assert torch.allclose(y.cpu(), ref, atol=1e-6)

    # If multiple MLU cards exist, verify caller's active device is preserved
    if torch.mlu.device_count() > 1:
        torch.mlu.set_device(1)
        try:
            y2 = op(x, b)
            assert torch.mlu.current_device() == 1
            assert torch.allclose(y2.cpu(), ref, atol=1e-6)
        finally:
            torch.mlu.set_device(0)


def test_emitted_program_members_restore_current_mlu():
    if not _HAS_MLU or torch.mlu.device_count() < 2:
        pytest.skip("requires two MLU devices")
    import examples

    x = torch.ones((256, 256), dtype=torch.bfloat16, device="mlu:0")
    w = torch.ones(256, dtype=x.dtype, device=x.device)
    call = I.jit(examples.rms_norm_backward, backend="bangc").prepare(
        x, x.clone(), w, 1 / 256, 0.0
    )
    assert call.labels == ("rms_norm_input_grad", "rms_norm_weight_grad")
    assert len(call.steps) == 2
    with torch.mlu.device(1):
        call.enqueue()
        assert torch.mlu.current_device() == 1
    dx, dw = call.outputs
    assert torch.equal(dx.cpu(), torch.zeros_like(dx.cpu()))
    assert torch.equal(dw.cpu(), torch.full((256,), 256.0))


if __name__ == "__main__":
    if not _HAS_MLU:
        raise SystemExit("MLU not available")
    test_mlu_pytorch_eager_and_device_guard()
    print("bangc mlu eager + meta: ok")
