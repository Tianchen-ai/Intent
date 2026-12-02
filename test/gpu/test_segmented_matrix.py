import pytest

import intentdsl as I
from examples.linalg.ops import _expert_projection, ragged_gemm


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_segmented_matrix_clips_each_slice(backend):
    from conftest import resolve_compiler_library

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    # Negative, empty and oversized endpoints, a partial output, and a
    # transposed RHS ensure row offsets and matrix strides are independent.
    n, k, columns = 37, 32, 47
    edges = [-31, -31, -5, 500]
    gen = torch.Generator(device="cuda").manual_seed(19)
    x = torch.randn((n, k), generator=gen, device="cuda", dtype=torch.float16)
    w = torch.randn((3, columns, k), generator=gen, device="cuda", dtype=x.dtype).transpose(1, 2)
    offsets = torch.tensor(edges, dtype=torch.int32, device="cuda")
    y = torch.full((n, columns), 91, device="cuda", dtype=x.dtype)
    ref = y.clone()
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        ref[lo:hi] = (x[lo:hi].float() @ w[i].float()).half()
    fn = I.jit(ragged_gemm, backend=backend, library=resolve_compiler_library())
    with fn.compilation_target(x, offsets, w, outputs=(y,)) as target:
        ir = target.compile(I.canonical_ir(ragged_gemm), exit=backend, through="block@formed", text=True)
    assert b'"block.contract"' in ir
    fn(x, offsets, w, y)
    torch.testing.assert_close(y, ref, rtol=2e-3, atol=5e-3)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_segmented_matrix_masks_routes(backend):
    from conftest import resolve_compiler_library

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    gen = torch.Generator(device="cuda").manual_seed(23)
    x = torch.randn((9, 16), device="cuda", dtype=torch.bfloat16, generator=gen)
    w = torch.randn((2, 24, 16), device="cuda", dtype=x.dtype, generator=gen)
    routes = [1, -1, 18, 4, 9, 5, 7]
    bounds = [-3, 0, 4]
    ids, ends = (torch.tensor(a, device="cuda", dtype=torch.int32) for a in (routes, bounds))
    y = torch.full((9, 2, 24), 19, device="cuda", dtype=x.dtype)
    ref = y.clone()
    for group, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        for row in range(lo, hi):
            route = routes[row]
            if 0 <= route < 18:
                token, slot = divmod(route, 2)
                ref[token, slot] = x[token].float() @ w[group].float().T
    fn = I.jit(_expert_projection, backend=backend, library=resolve_compiler_library())
    ir = I.canonical_ir(_expert_projection, dimensions=dict(T=9, K=16, E=2, E1=3, R=7, Choices=2, N=24))
    with fn.compilation_target(x, ends, ids, w, outputs=(y,)) as target:
        formed = target.compile(ir, exit=backend, through="block@formed", text=True)
    assert b'"block.contract"(%arg0, %arg3, %arg1, %arg2)' in formed
    fn(x, ends, ids, w, y)
    torch.testing.assert_close(y, ref, rtol=1e-2, atol=2e-2)
