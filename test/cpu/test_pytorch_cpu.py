"""Minimal CPU PyTorch integration test (Weft and Mojo custom_op)."""

import shutil
import pytest
torch = pytest.importorskip("torch")
import intentdsl as I


@I.kernel
def _sq_fwd(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    y[:, :] = x[:, :] * x[:, :]


@I.kernel
def _sq_bwd(
    x: I.In[I.f32, ("M", "N")],
    dy: I.In[I.f32, ("M", "N")],
    dx: I.Out[I.f32, ("M", "N")],
):
    dx[:, :] = (x[:, :] + x[:, :]) * dy[:, :]


@pytest.mark.parametrize("backend", ("weft", "mojo"))
def test_cpu_pytorch_integration(backend):
    if backend == "weft":
        pytest.importorskip("weft_core")
    if backend == "mojo" and shutil.which("mojo") is None:
        pytest.skip("mojo compiler not on PATH")
    from torch.library import opcheck

    fwd = I.jit(_sq_fwd, backend=backend)
    bwd = I.jit(_sq_bwd, backend=backend)
    fwd.register_autograd(bwd)

    x = torch.randn(16, 64, requires_grad=True)
    y = fwd(x)
    torch.testing.assert_close(y, x * x)
    y.sum().backward()
    torch.testing.assert_close(x.grad, 2.0 * x)

    res = opcheck(fwd.torch_op, (x.detach().clone().requires_grad_(True),))
    assert all(v == "SUCCESS" for v in res.values()), res

    compiled = torch.compile(
        lambda t: (fwd(t) + 1.0).sum(), fullgraph=True, dynamic=True
    )
    for rows in (13, 29):
        xd = torch.randn(rows, 64, requires_grad=True)
        compiled(xd).backward()
        torch.testing.assert_close(xd.grad, 2.0 * xd)


if __name__ == "__main__":
    for b in ("weft", "mojo"):
        if b == "mojo" and shutil.which("mojo") is None:
            continue
        test_cpu_pytorch_integration(b)
        print(f"{b}: ok")
