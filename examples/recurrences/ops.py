"""Algorithms with explicit order inside independent output owners."""

import intentdsl as I
from .._types import Element


@I.kernel(dtype_defaults={"Element": I.bf16})
def gated_delta(
    q: I.In[Element, ("B", "T", "H", "K")],
    k: I.In[Element, ("B", "T", "H", "K")],
    v: I.In[Element, ("B", "T", "HV", "V")],
    gate: I.In[Element, ("B", "T", "HV")],
    beta: I.In[Element, ("B", "T", "HV")],
    out: I.Out[Element, ("B", "T", "HV", "V")],
    final: I.Out[I.f32, ("B", "HV", "K", "V")],
    scale: I.f32,
):
    for batch in I.parallel(v.dim(0)):
        for head in I.parallel(v.dim(2)):
            for feature in I.parallel(v.dim(3)):
                hidden = I.zeros((k.dim(3),), dtype=I.f32)
                qhead = head // (v.dim(2) // q.dim(2))
                for time in I.ordered(v.dim(1)):
                    key = I.cast(k[batch, time, qhead, :], I.f32)
                    query = I.cast(q[batch, time, qhead, :], I.f32) * scale
                    decayed = hidden * I.exp(I.cast(gate[batch, time, head], I.f32))
                    residual = I.cast(v[batch, time, head, feature], I.f32) - I.sum(
                        key * decayed, axis=0
                    )
                    hidden = decayed + key * (residual * I.cast(beta[batch, time, head], I.f32))
                    out[batch, time, head, feature] = I.cast(I.sum(hidden * query, axis=0), Element)
                final[batch, head, :, feature] = hidden


@I.kernel(dtype_defaults={"Element": I.f32})
def causal_linear_attention(
    q: I.In[Element, ("B", "S", "K")],
    k: I.In[Element, ("B", "S", "K")],
    v: I.In[Element, ("B", "S", "V")],
    out: I.Out[Element, ("B", "S", "V")],
    final: I.Out[I.f32, ("B", "K", "V")],
):
    for batch in I.parallel(q.dim(0)):
        for feature in I.parallel(v.dim(2)):
            state = I.zeros((q.dim(2),), dtype=I.f32)
            for time in I.ordered(q.dim(1)):
                state = state + I.cast(k[batch, time, :], I.f32) * I.cast(v[batch, time, feature], I.f32)
                out[batch, time, feature] = I.cast(I.sum(I.cast(q[batch, time, :], I.f32) * state, axis=0), Element)
            final[batch, :, feature] = state


@I.kernel(dtype_defaults={"Element": I.f32})
def selective_state_scan(
    x: I.In[Element, ("B", "S")],
    decay: I.In[Element, ("B", "S")],
    drive: I.In[Element, ("B", "S")],
    y: I.Out[Element, ("B", "S")],
):
    for b in I.parallel(x.dim(0)):
        state = I.cast(0, Element)
        for s in I.ordered(x.dim(1)):
            state = decay[b, s] * state + drive[b, s] * x[b, s]
            y[b, s] = state


@I.kernel(dtype_defaults={"Element": I.f32})
def cholesky(matrix: I.InOut[Element, ("B", "N", "N")]):
    for b in I.parallel(matrix.dim(0)):
        for c in I.ordered(matrix.dim(1)):
            square = I.cast(0, Element)
            for k in I.ordered(c):
                element = matrix[b, c, k]
                square = square + element * element
            diagonal = I.sqrt(matrix[b, c, c] - square)
            matrix[b, c, c] = diagonal
            for r in I.ordered(c + 1, matrix.dim(1)):
                dot = I.cast(0, Element)
                for k in I.ordered(c):
                    dot = dot + matrix[b, r, k] * matrix[b, c, k]
                matrix[b, r, c] = (matrix[b, r, c] - dot) / diagonal
                matrix[b, c, r] = I.cast(0, Element)


@I.kernel(dtype_defaults={"Element": I.f16})
def causal_convolution(
    x: I.In[Element, ("B", "C", "S")],
    w: I.In[Element, ("C", "W")],
    bias: I.In[Element, ("C",)],
    y: I.Out[Element, ("B", "C", "S")],
):
    for b in I.parallel(x.dim(0)):
        for c in I.parallel(x.dim(1)):
            for t in I.parallel(x.dim(2)):
                pos = t + 1 - w.dim(1) + I.indices(I.domain(0, w.dim(1)))
                samples = I.gather(x, (b, c, pos), pos >= 0, I.cast(0, Element))
                z = I.sum(I.cast(samples, I.f32) * I.cast(w[c, :], I.f32), axis=0) + I.cast(
                    bias[c], I.f32
                )
                y[b, c, t] = I.cast(z * I.sigmoid(z), Element)
