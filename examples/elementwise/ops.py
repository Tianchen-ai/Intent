"""Elementwise, activation, optimizer, and rotary position operators."""

import intentdsl as I


@I.kernel
def relu(x: I.In[I.f16, ("M", "N")], out: I.Out[I.f16, ("M", "N")]):
    for row in I.parallel(x.dim(0)):
        out[row, :] = I.maximum(x[row, :], I.cast(0.0, I.f16))


@I.kernel
def relu_f32(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M", "N")]):
    for row in I.parallel(x.dim(0)):
        out[row, :] = I.maximum(x[row, :], I.cast(0.0, I.f32))


@I.kernel
def transpose(x: I.In[I.f16, ("M", "N")], out: I.Out[I.f16, ("N", "M")]):
    for row in I.parallel(x.dim(0)):
        out[:, row] = x[row, :]


@I.kernel
def swiglu(
    gate: I.In[I.bf16, ("M", "N")],
    up: I.In[I.bf16, ("M", "N")],
    out: I.Out[I.bf16, ("M", "N")],
):
    for row in I.parallel(gate.dim(0)):
        x = I.cast(gate[row, :], I.f32)
        one = I.cast(1.0, I.f32)
        sigmoid = I.fdiv(
            one, one + I.exp(I.cast(0.0, I.f32) - x), approximate=True, flush_to_zero=True
        )
        rounded = I.cast(x * sigmoid, I.bf16)
        out[row, :] = rounded * up[row, :]


@I.kernel
def dropout(
    x: I.In[I.f16, ("M", "N")],
    out: I.Out[I.f16, ("M", "N")],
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
            u > probability, x[row, :] * I.cast(scale, I.f16), I.cast(0.0, I.f16)
        )


@I.kernel
def adamw(
    g: I.In[I.f32, ("N",)],
    p: I.InOut[I.f32, ("N",)],
    m: I.InOut[I.f32, ("N",)],
    v: I.InOut[I.f32, ("N",)],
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
        grad = g[i]
        mean = beta1 * m[i] + (one - beta1) * grad
        square = beta2 * v[i] + ((one - beta2) * grad) * grad
        step = (mean / correction1) / (I.sqrt(square / correction2) + eps) + decay * p[i]
        updated = p[i] - lr * step
        m[i] = mean
        v[i] = square
        p[i] = updated


@I.kernel
def rope(
    q: I.InOut[I.f16, ("B", "HQ", "S", "D")],
    k: I.InOut[I.f16, ("B", "HK", "S", "D")],
    cosine: I.In[I.f16, (1, "S", "D")],
    sine: I.In[I.f16, (1, "S", "D")],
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


@I.kernel
def rotary_embedding_equivalent_index(
    x: I.In[I.f16, ("R", "D")],
    c: I.In[I.f16, ("U", "F")],
    s: I.In[I.f16, ("U", "F")],
    y: I.Out[I.f16, ("R", 2, "F")],
):
    for row in I.parallel(x.dim(0)):
        u = row // (x.dim(0) // c.dim(0))
        half = c.dim(1)
        lo = x[row, :half]
        hi = x[row, half:]
        y[row, 0, :] = lo * c[u, :] - hi * s[u, :]
        y[row, 1, :] = hi * c[u, :] + lo * s[u, :]
