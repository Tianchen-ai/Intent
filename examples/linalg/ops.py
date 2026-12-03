"""Dense matrix contractions, batched/ragged GEMMs, triangular solves, and convolutions."""

import intentdsl as I
from .._types import Element, opmath


@I.kernel(dtype_defaults={"Element": I.bf16})
def mamba_chunk_state(
    basis: I.In[Element, ("B", "L", "G", "N")],
    x: I.In[Element, ("B", "L", "H", "P")],
    dt: I.In[I.f32, ("B", "H", "C", "S")],
    decay: I.In[I.f32, ("B", "H", "C", "S")],
    state: I.Out[I.f32, ("B", "C", "H", "P", "N")],
):
    chunks, width = dt.dim(2), dt.dim(3)
    I.require(x.dim(1) == chunks * width)
    I.require((basis.dim(2) > 0) and (x.dim(2) % basis.dim(2) == 0))
    group_size = x.dim(2) // basis.dim(2)
    for b in I.parallel(x.dim(0)):
        for c in I.parallel(chunks):
            for h in I.parallel(x.dim(2)):
                lo = c * width
                last = decay[b, h, c, width - 1]
                coeff = I.exp(I.minimum(last - decay[b, h, c, :], I.f32(0))) * dt[b, h, c, :]
                rhs = I.cast(
                    I.cast(basis[b, lo : lo + width, h // group_size, :], I.f32) * coeff[:, None],
                    Element,
                )
                state[b, c, h, :, :] = I.matmul(
                    x[b, lo : lo + width, h, :], rhs, transpose_lhs=True, acc=I.f32
                )


@I.kernel(dtype_defaults={"Element": I.f16})
def gemm(lhs: I.In[Element, (..., "M", "K")], rhs: I.In[Element, (..., "K", "N")], out: I.Out[Element, (..., "M", "N")]):
    result = I.matmul(lhs[..., :, :], rhs[..., :, :], acc=I.f32)
    out[..., :, :] = I.cast(result, Element)


@I.kernel(dtype_defaults={"Element": I.bf16})
def batched_gemm(
    lhs: I.In[Element, ("*B", "M", "K")],
    rhs: I.In[Element, ("*B", "K", "N")],
    out: I.Out[Element, ("*B", "M", "N")],
):
    total = I.matmul(lhs[..., :, :], rhs[..., :, :], acc=I.f32)
    out[..., :, :] = I.cast(total, Element)


@I.kernel(dtype_defaults={"Element": I.bf16})
def batched_gemm_subnormal_ftz(
    lhs: I.In[Element, ("*B", "M", "K")],
    rhs: I.In[Element, ("*B", "K", "N")],
    out: I.Out[Element, ("*B", "M", "N")],
):
    total = I.matmul(lhs[..., :, :], rhs[..., :, :], acc=I.f32, allow_subnormal_ftz=True)
    out[..., :, :] = I.cast(total, Element)


@I.kernel(dtype_defaults={"Element": I.f16})
def ragged_gemm(
    tokens: I.In[Element, ("T", "K")],
    ends: I.In[I.i32, ("E1",)],
    banks: I.In[Element, ("E", "K", "N")],
    out: I.Out[Element, ("T", "N")],
):
    for e in I.parallel(banks.dim(0)):
        lo = I.cast(ends[e], I.index)
        hi = I.cast(ends[e + 1], I.index)
        out[lo:hi, :] = I.cast(I.matmul(tokens[lo:hi, :], banks[e, :, :], acc=I.f32), Element)


@I.kernel(dtype_defaults={"Element": I.f16})
def qkv_projection(
    x: I.In[Element, ("M", "K")],
    weights: I.In[Element, ("P", "K", "N")],
    out: I.Out[Element, ("P", "M", "N")],
):
    for p in I.parallel(weights.dim(0)):
        out[p, :, :] = I.cast(I.matmul(x[:, :], weights[p, :, :], acc=I.f32), Element)


@I.kernel(dtype_defaults={"Element": I.bf16})
def _expert_projection(
    x: I.In[Element, ("T", "K")],
    offsets: I.In[I.i32, ("E1",)],
    routes: I.In[I.i32, ("R",)],
    weights: I.In[Element, ("E", "N", "K")],
    out: I.Out[Element, ("T", "Choices", "N")],
):
    choices = out.dim(1)
    for e in I.parallel(weights.dim(0)):
        for r in I.parallel(I.cast(offsets[e], I.index), I.cast(offsets[e + 1], I.index)):
            route = I.cast(routes[r], I.index)
            if (route >= 0) & (route < x.dim(0) * choices):
                t = route // choices
                result = I.contract(x[t, :], weights[e, :, :], axes=((0,), (1,)), acc=I.f32)
                out[t, route % choices, :] = I.cast(result, Element)


@I.kernel(dtype_defaults={"Element": I.f16})
def gemm_nt(
    lhs: I.In[Element, ("M", "K")],
    rhs: I.In[Element, ("N", "K")],
    out: I.Out[Element, ("M", "N")],
):
    total = I.contract(lhs[:, :], rhs[:, :], axes=((1,), (1,)), acc=I.f32)
    out[:, :] = I.cast(total, Element)


@I.kernel(dtype_defaults={"Element": I.f32})
def triangular_solve_copy(
    rhs: I.In[Element, ("B", "N", "K")],
    x: I.Out[Element, ("B", "N", "K")],
):
    x[:, :, :] = rhs[:, :, :]


@I.kernel(dtype_defaults={"Element": I.f32})
def triangular_solve_inplace(
    l: I.In[Element, ("B", "N", "N")],
    x: I.InOut[Element, ("B", "N", "K")],
):
    for b in I.parallel(x.dim(0)):
        for col in I.parallel(x.dim(2)):
            # Row axis r has a true forward-substitution RAW recurrence;
            # inner column dot product over 0..r-1 is reassociable (LAPACK/cuSOLVER trsm).
            for r in I.ordered(x.dim(1)):
                dot = I.sum(l[b, r, :r] * x[b, :r, col], axis=0)
                x[b, r, col] = I.cast((I.cast(x[b, r, col], dot.dtype) - dot) / I.cast(l[b, r, r], dot.dtype), Element)


@I.program
def triangular_solve(l, rhs):
    x = I.output(rhs.dtype, (rhs.dim(0), rhs.dim(1), rhs.dim(2)))
    triangular_solve_copy(rhs, x)
    triangular_solve_inplace(l, x)
    return x


@I.kernel(dtype_defaults={"Element": I.f32})
def depthwise_conv2d(
    x: I.In[Element, ("B", "C", "H", "W")],
    weight: I.In[Element, ("C", "KH", "KW")],
    bias: I.In[Element, ("C",)],
    out: I.Out[Element, ("B", "C", "H", "W")],
):
    kh, kw = weight.dim(1), weight.dim(2)
    for b in I.parallel(out.dim(0)):
        for c in I.parallel(out.dim(1)):
            for r in I.parallel(out.dim(2)):
                for col in I.parallel(out.dim(3)):
                    h = r + I.indices(I.domain(0, kh)) - kh // 2
                    w = col + I.indices(I.domain(0, kw)) - kw // 2
                    valid = ((h >= 0) & (h < x.dim(2)))[:, None] & ((w >= 0) & (w < x.dim(3)))[
                        None, :
                    ]
                    samples = I.gather(x, (b, c, h[:, None], w[None, :]), valid, I.cast(0, Element))
                    out[b, c, r, col] = I.cast(
                        I.sum(I.sum(opmath(samples) * opmath(weight[c, :, :]), axis=1), axis=0) + opmath(bias[c]), Element
                    )


@I.program
def expert_projection(x, offsets, routes, weights):
    out = I.output(x.dtype, (x.dim(0), routes.dim(0) // x.dim(0), weights.dim(1)))
    _expert_projection(x, offsets, routes, weights, out)
    return out
