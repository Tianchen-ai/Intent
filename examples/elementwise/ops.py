"""Elementwise, activation, optimizer, and rotary position operators."""

import intentdsl as I
from .._types import Element


@I.kernel(dtype_defaults={"Element": I.f16})
def relu(x: I.In[Element, ("*M", "N")], out: I.Out[Element, ("*M", "N")]):
    out[..., :] = I.maximum(x[..., :], I.cast(0.0, Element))


@I.kernel(dtype_defaults={"Element": I.f16})
def transpose(x: I.In[Element, ("M", "N")], out: I.Out[Element, ("N", "M")]):
    for row in I.parallel(x.dim(0)):
        out[:, row] = x[row, :]


@I.kernel(dtype_defaults={"Element": I.bf16})
def swiglu(
    gate: I.In[Element, ("*M", "N")],
    up: I.In[Element, ("*M", "N")],
    out: I.Out[Element, ("*M", "N")],
):
    for row in I.parallel(gate.shape[:-1]):
        x = I.cast(gate[row, :], I.f32)
        one = I.cast(1.0, I.f32)
        sigmoid = I.fdiv(
            one, one + I.exp(I.cast(0.0, I.f32) - x), approximate=True, flush_to_zero=True
        )
        rounded = I.cast(x * sigmoid, Element)
        out[row, :] = rounded * up[row, :]


@I.kernel(dtype_defaults={"Element": I.f16})
def dropout(
    x: I.In[Element, ("M", "N")],
    out: I.Out[Element, ("M", "N")],
    seed: I.i32,
    probability: I.f32,
    scale: I.f32,
):
    for row in I.parallel(x.dim(0)):
        h = (
            I.cast(row * x.dim(1) + I.indices(I.domain(0, x.dim(1))), I.i32)
            * I.cast(1103515245, I.i32)
            + seed
        )
        a = h ^ (h >> I.cast(16, I.i32))
        b = a ^ (a << I.cast(8, I.i32))
        c = b ^ (b >> I.cast(4, I.i32))
        u = I.cast(c & I.cast(2147483647, I.i32), I.f32) / I.cast(2147483647.0, I.f32)
        out[row, :] = I.select(
            u > probability, x[row, :] * I.cast(scale, Element), I.cast(0.0, Element)
        )


@I.kernel(dtype_defaults={"Element": I.f32})
def adamw(
    g: I.In[Element, ("N",)],
    p: I.InOut[Element, ("N",)],
    m: I.InOut[Element, ("N",)],
    v: I.InOut[Element, ("N",)],
    lr: I.f32,
    beta1: I.f32,
    beta2: I.f32,
    correction1: I.f32,
    correction2: I.f32,
    eps: I.f32,
    decay: I.f32,
):
    for i in I.parallel(g.dim(0)):
        one = I.cast(1.0, I.f32)
        grad = I.cast(g[i], I.f32)
        mean = beta1 * I.cast(m[i], I.f32) + (one - beta1) * grad
        square = beta2 * I.cast(v[i], I.f32) + ((one - beta2) * grad) * grad
        step = (mean / correction1) / (I.sqrt(square / correction2) + eps) + decay * I.cast(p[i], I.f32)
        updated = I.cast(p[i], I.f32) - lr * step
        m[i] = I.cast(mean, Element)
        v[i] = I.cast(square, Element)
        p[i] = I.cast(updated, Element)


@I.kernel(dtype_defaults={"Element": I.f16})
def rope(
    q: I.InOut[Element, ("B", "HQ", "S", "D")],
    k: I.InOut[Element, ("B", "HK", "S", "D")],
    cosine: I.In[Element, (1, "S", "D")],
    sine: I.In[Element, (1, "S", "D")],
):
    for b in I.parallel(q.dim(0)):
        for t in I.parallel(q.dim(2)):
            half = q.dim(3) // 2
            c = cosine[0, t, :half]
            s = sine[0, t, :half]
            for h in I.parallel(q.dim(1)):
                lo = q[b, h, t, :half]
                hi = q[b, h, t, half:]
                q[b, h, t, :half] = lo * c - hi * s
                q[b, h, t, half:] = hi * c + lo * s
            for h in I.parallel(k.dim(1)):
                lo = k[b, h, t, :half]
                hi = k[b, h, t, half:]
                k[b, h, t, :half] = lo * c - hi * s
                k[b, h, t, half:] = hi * c + lo * s


@I.kernel(dtype_defaults={"Element": I.f16})
def rotary_embedding_equivalent_index(
    x: I.In[Element, ("R", "D")],
    c: I.In[Element, ("U", "F")],
    s: I.In[Element, ("U", "F")],
    y: I.Out[Element, ("R", 2, "F")],
):
    for row in I.parallel(x.dim(0)):
        u = row // (x.dim(0) // c.dim(0))
        half = c.dim(1)
        lo = x[row, :half]
        hi = x[row, half:]
        y[row, 0, :] = lo * c[u, :] - hi * s[u, :]
        y[row, 1, :] = hi * c[u, :] + lo * s[u, :]
