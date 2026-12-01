"""Per-query FlashAttention with the author's online softmax merge."""

import intentdsl as I


@I.fn
def summarize(keys, values, query, scale):
    logits = I.matmul(query, keys, transpose_rhs=True, acc=I.f32) * scale
    peak = I.max(logits, axis=1)
    prob = I.exp(logits - peak[:, None])
    return I.record(
        peak=peak, mass=I.sum(prob, axis=1), numerator=I.matmul(prob, values, acc=I.f32)
    )


@I.fn
def merge(left, right):
    peak = I.maximum(left.peak, right.peak)
    la = I.select(left.mass > 0, I.exp(left.peak - peak), 0.0)
    rb = I.select(right.mass > 0, I.exp(right.peak - peak), 0.0)
    return I.record(
        peak=peak,
        mass=la * left.mass + rb * right.mass,
        numerator=la[:, None] * left.numerator + rb[:, None] * right.numerator,
    )


@I.kernel
def flash_attention(
    q: I.In[I.f32, ("Q", "D")],
    k: I.In[I.f32, ("K", "D")],
    v: I.In[I.f32, ("K", "V")],
    y: I.Out[I.f32, ("Q", "V")],
    scale: I.f32,
):
    rows, width = y.shape
    empty = I.record(
        peak=I.full((rows,), -I.inf, dtype=I.f32),
        mass=I.zeros((rows,), dtype=I.f32),
        numerator=I.zeros((rows, width), dtype=I.f32),
    )
    state = I.region_fold(
        (k[:, :], v[:, :]),
        axis=0,
        identity=empty,
        summarize=summarize,
        combine=merge,
        operands=(q[:, :], scale),
    )
    y[:, :] = state.numerator / state.mass[:, None]


@I.kernel
def attention_ssa(
    q: I.In[I.f32, ("Q", "D")],
    k: I.In[I.f32, ("K", "D")],
    v: I.In[I.f32, ("K", "V")],
    y: I.Out[I.f32, ("Q", "V")],
    scale: I.f32,
):
    scores = I.matmul(q[:, :], k[:, :], transpose_rhs=True, acc=I.f32) * scale
    peak = I.max(scores, axis=1)
    weights = I.exp(scores - peak[:, None])
    probs = weights / I.sum(weights, axis=1)[:, None]
    y[:, :] = I.matmul(probs, v[:, :], acc=I.f32)
