import pytest

import intentdsl as I
from examples.linalg.ops import ragged_gemm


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
