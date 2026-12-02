import intentdsl as I
import pytest


@I.kernel(fast_math=False)
def _shared_extremum(x: I.In[I.f32, ("G", "D")], tag: I.In[I.i32, ("N",)],
                     positions: I.Out[I.i32, ("N", "G")], chosen: I.Out[I.f32, ("N", "G")]):
    for row in I.parallel(tag.dim(0)):
        for g in I.ordered(x.dim(0)):
            _, pos = I.arg_reduce.max(I.abs(x[g, :]), axis=0)
            positions[row, g] = I.cast(pos, I.i32) + tag[row]
            chosen[row, g] = x[g, pos]


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_shared_extremum_keeps_first_nan_tie_and_signed_zero(backend):
    from conftest import resolve_compiler_library

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.zeros((4, 32), device="cuda")
    x[0, 0] = -0.0
    x[1, 1], x[1, 17] = -7.0, 7.0
    x[2, 12], x[2, 13], x[2, 26] = float("nan"), float("inf"), float("nan")
    x[3, 4], x[3, 12] = -float("inf"), float("inf")
    tag = torch.arange(19, device="cuda", dtype=torch.int32)
    positions = torch.empty((19, 4), device="cuda", dtype=torch.int32)
    chosen = torch.empty_like(positions, dtype=torch.float32)
    fn = I.jit(_shared_extremum, backend=backend, library=resolve_compiler_library())
    fn(x, tag, positions, chosen)
    expected = torch.tensor([0, 1, 12, 4], device="cuda")
    torch.testing.assert_close(positions, (tag[:, None] + expected).int())
    values = x[torch.arange(4, device="cuda"), expected].expand_as(chosen)
    torch.testing.assert_close(chosen, values, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(torch.signbit(chosen), torch.signbit(values))


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_stable_insertion_preserves_occupied_nan_slots(backend):
    from conftest import resolve_compiler_library
    from examples.indexing.ops import _topk_rows

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    n, k = 257, 8
    x = torch.arange(19 * n, dtype=torch.float32).reshape(19, n).remainder_(7)
    x[0].fill_(-float("inf"))
    x[1, [0, 3, 5, 9, 100]] = float("nan")
    x[2, 1::2] = -0.0
    x[3, [4, 5]] = float("inf")
    x[4].fill_(float("nan"))
    expected = []
    for row in x.tolist():
        slots = [(-float("inf"), -1)] * k
        for i, v in enumerate(row):
            for j, (prev, idx) in enumerate(slots):
                if i >= 0 and (idx < 0 or v > prev or (v == prev and i < idx)):
                    slots[j], (v, i) = (v, i), (prev, idx)
        expected.append([idx for _, idx in slots])
    x = x.cuda()
    values = torch.empty((len(x), k), device=x.device)
    positions = torch.empty_like(values, dtype=torch.int32)
    I.jit(_topk_rows, backend=backend, library=resolve_compiler_library())(x, values, positions)
    indices = torch.tensor(expected, device=x.device)
    torch.testing.assert_close(positions, indices.int())
    torch.testing.assert_close(values, x.gather(1, indices), rtol=0, atol=0, equal_nan=True)
