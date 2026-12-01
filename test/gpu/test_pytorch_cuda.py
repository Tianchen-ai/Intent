"""Minimal CUDA PyTorch integration test (Triton triton_op & cuTile custom_op)."""

from pathlib import Path
import pytest
import torch
import intentdsl as I


@I.kernel
def _sq_fwd(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    for r in I.parallel(x.dim(0)):
        y[r, :] = x[r, :] * x[r, :]


@I.kernel
def _sq_bwd(
    x: I.In[I.f32, ("M", "N")],
    dy: I.In[I.f32, ("M", "N")],
    dx: I.Out[I.f32, ("M", "N")],
):
    for r in I.parallel(x.dim(0)):
        dx[r, :] = (x[r, :] + x[r, :]) * dy[r, :]


@I.kernel
def _double(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    for r in I.parallel(x.dim(0)):
        y[r, :] = x[r, :] + x[r, :]


@I.program
def _two_step_sq_double(x):
    mid = I.workspace(I.f32, (x.dim(0), x.dim(1)))
    out = I.output(I.f32, (x.dim(0), x.dim(1)))
    _sq_fwd(x, mid)
    _double(mid, out)
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backend", ("triton", "cutile"))
def test_cuda_pytorch_integration(backend):
    from torch.library import opcheck

    fwd = I.jit(_sq_fwd, backend=backend)
    bwd = I.jit(_sq_bwd, backend=backend)
    fwd.register_autograd(bwd)

    # 1. Eager forward & backward
    x = torch.randn(32, 128, device="cuda", requires_grad=True)
    y = fwd(x)
    torch.testing.assert_close(y, x * x)
    y.sum().backward()
    torch.testing.assert_close(x.grad, 2.0 * x)

    # Verify cached .py source file is retained on disk for Triton
    if backend == "triton":
        call = fwd.prepare(x.detach())
        assert Path(call.artifact.source_path).is_file()

    # 2. torch.library.opcheck
    res = opcheck(fwd.torch_op, (x.detach().clone().requires_grad_(True),))
    assert all(v == "SUCCESS" for v in res.values()), res

    # 3. torch.compile(fullgraph=True, dynamic=True) with dynamic shapes + backward
    compiled = torch.compile(
        lambda t: (fwd(t) * 3.0).sum(), fullgraph=True, dynamic=True
    )
    for rows in (17, 53):
        xd = torch.randn(rows, 128, device="cuda", requires_grad=True)
        loss = compiled(xd)
        loss.backward()
        torch.testing.assert_close(xd.grad, 6.0 * xd)

    # Multi-kernel @I.program under torch.compile(fullgraph=True)
    prog = I.jit(_two_step_sq_double, backend=backend)
    xp = torch.randn(24, 128, device="cuda")
    yp = torch.compile(prog, fullgraph=True, dynamic=True)(xp)
    torch.testing.assert_close(yp, 2.0 * (xp * xp))

    # 4. CUDA Graph guard (forbid cold compile during capture) + warmed capture & replay
    cold = I.jit(_double, backend=backend)
    x_cold = torch.randn(16, 256, device="cuda")
    g_bad = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError):
        with torch.cuda.graph(g_bad):
            cold(x_cold)

    cold.warmup(x_cold)
    x_static = torch.randn(16, 256, device="cuda")
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_static = cold(x_static)
    x_next = torch.randn(16, 256, device="cuda")
    x_static.copy_(x_next)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y_static, 2.0 * x_next)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_autotune_trials_flush_l2_outside_events(monkeypatch):
    from runtime.kir.binding import trials as trials_mod

    order = []
    real_flush = trials_mod.flush_l2
    side_stream = torch.cuda.Stream()

    def tracked_flush(s):
        assert s == side_stream
        order.append("flush")
        real_flush(s)

    monkeypatch.setattr(trials_mod, "flush_l2", tracked_flush)
    x = torch.ones(1024, device="cuda")

    res_stateless = trials_mod.cuda_event_trials(
        side_stream, lambda: order.append("submit") or x.add_(1.0), warmup=1, samples=2
    )
    assert len(res_stateless) == 2 and all(t >= 0.0 for t in res_stateless)
    assert order == ["submit", "flush", "submit", "flush", "submit"]

    dev = torch.device("cuda", torch.cuda.current_device())
    buf = trials_mod._FLUSH_BUFFERS[dev]
    props = torch.cuda.get_device_properties(dev)
    assert buf.numel() * 4 >= max(256 << 20, 2 * getattr(props, "L2_cache_size", 0))


if __name__ == "__main__":
    for b in ("triton", "cutile"):
        test_cuda_pytorch_integration(b)
        print(f"{b}: ok")
