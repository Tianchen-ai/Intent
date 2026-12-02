import intentdsl as I
import pytest

from test_structured_ops_e2e import device_for, native


@I.fn
def merge_moments(lhs, rhs):
    return I.record(first=lhs.first + rhs.first, second=lhs.second + rhs.second)


@I.kernel
def moment_rows(x: I.In[I.f32, ("B", "K")], out: I.Out[I.f32, ("B",)]):
    value = x[:, :]
    terms = I.record(first=value, second=value * value)
    moments = I.reduce(terms, axis=1, combine=merge_moments,
                       init=I.record(first=I.f32(0), second=I.f32(0)))
    out[:] = moments.first + moments.second


@I.kernel
def row_tickets(keys: I.In[I.i32, ("R", "C")], counters: I.InOut[I.i32, ("B",)],
                saved: I.Out[I.i32, ("R", "C")]):
    for row in I.parallel(keys.dim(0)):
        old = I.atomic.rmw(counters, keys[row, :], I.i32(2), op="add", order="acq_rel")
        saved[row, :] = old


@I.kernel
def add_rows(keys: I.In[I.i32, ("R", "C")], counts: I.InOut[I.i32, ("B",)]):
    for row in I.parallel(keys.dim(0)):
        I.scatter_reduce(counts, keys[row, :], I.i32(1), valid=True, combine=I.add, init=I.i32(0))


@pytest.mark.parametrize("backend", ["weft", "mojo", "triton", "cutile", "bangc"])
def test_ranked_record_and_effectful_rows(backend):
    import torch

    device = device_for(backend)
    x = torch.arange(8, device=device, dtype=torch.float32).reshape(2, 4)
    out = torch.empty(2, device=device)
    native(moment_rows, backend, [x, out])
    torch.testing.assert_close(out, (x + x.square()).sum(1))

    keys = torch.tensor([[0, 1, 1, 2], [1, 3, 2, 1]], device=device, dtype=torch.int32)
    counters = torch.full((4,), 7, device=device, dtype=torch.int32)
    tickets = torch.empty_like(keys)
    native(row_tickets, backend, [keys, counters, tickets])
    multiplicities = [1, 4, 2, 1]
    for key, count in enumerate(multiplicities):
        assert sorted(tickets[keys == key].cpu().tolist()) == list(range(7, 7 + 2*count, 2))
    native(add_rows, backend, [keys, counters])
    assert counters.cpu().tolist() == [7 + 3*n for n in multiplicities]
