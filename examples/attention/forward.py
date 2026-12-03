"""Contractions and normalization inside independent query or split owners."""

import intentdsl as I
from .._types import Element


@I.fn
def _scores(q, k, scale):
    return I.matmul(q, k, transpose_rhs=True, acc=I.f32) * scale


@I.fn
def _base2_attention(scores, valid, values):
    masked = I.select(valid, scores, -I.inf)
    peak = I.reduce(masked, axis=1, combine=I.max_num, init=-I.inf)
    weights = I.select(
        valid, I.exp2(scores - peak[:, None], approximate=True, flush_to_zero=True), 0.0
    )
    mass = I.sum(weights, axis=1)
    numerator = I.matmul(I.cast(weights, values.dtype), values, acc=I.f32)
    inv = I.select(
        mass == 0, I.f32(0), I.fdiv(I.f32(1), mass, approximate=True, flush_to_zero=True)
    )
    return numerator * inv[:, None], peak + I.log2(mass)


@I.fn
def _normalized_value(scores, valid, v):
    peak = I.reduce(I.select(valid, scores, -I.inf), axis=1, combine=I.max_num, init=-I.inf)
    weights = I.select(valid, I.exp(scores - peak[:, None]), 0.0)
    probabilities = weights / I.sum(weights, axis=1)[:, None]
    return I.matmul(probabilities, v, acc=I.f32)


@I.fn
def _causal_head(q, k, v, scale):
    rows = I.indices(I.domain(0, q.dim(0)))
    cols = I.indices(I.domain(0, k.dim(0)))
    if q.dtype == I.f32:
        scores = _scores(q, k, scale)
        valid = rows[:, None] >= cols[None, :]
        peak = I.reduce(I.select(valid, scores, -I.inf), axis=1, combine=I.max_num, init=-I.inf)
        weights = I.select(valid, I.exp(scores - peak[:, None]), 0.0)
        mass = I.sum(weights, axis=1)
        result = I.matmul(weights / mass[:, None], v, acc=I.f32)
        logs = (peak + I.log(mass)) * I.LOG2E
    else:
        scores = _scores(q, k, scale * I.LOG2E)
        result, logs = _base2_attention(scores, rows[:, None] >= cols[None, :], v)
    return result, logs


@I.fn
def _key_peak(scores):
    return I.reduce(scores, axis=-1, combine=I.max_num, init=I.neg_inf(I.f32))


@I.fn
def _batched_causal(q, k, v, y, scale):
    scores = I.matmul(q, k, transpose_rhs=True, acc=I.f32) * (scale * I.LOG2E)
    keep = I.indices(scores, axis=-2) >= I.indices(scores, axis=-1)
    masked = I.select(keep, scores, I.neg_inf(I.f32))
    initial = I.full(q.shape[:-1], I.neg_inf(I.f32), dtype=I.f32)
    peak = I.region_fold(masked, axis=-1, summarize=_key_peak, combine=I.max_num, identity=initial)
    weights = I.select(keep, I.exp2(scores - peak[..., None], approximate=True,
                                    flush_to_zero=True), 0.0)
    mass = I.sum(weights, axis=-1)
    numerator = I.matmul(I.cast(weights, v.dtype), v, acc=I.f32)
    inv = I.select(mass == 0, I.f32(0), I.fdiv(I.f32(1), mass, approximate=True, flush_to_zero=True))
    y[..., :] = I.cast(numerator * inv[..., None], y.dtype)
    return (peak + I.log2(mass)) / I.LOG2E


@I.kernel(dtype_defaults={"Element": I.bf16})
def attention(
    q: I.In[Element, ("*B", "HQ", "Q", "D")],
    k: I.In[Element, ("*B", "HK", "K", "D")],
    v: I.In[Element, ("*B", "HK", "K", "DV")],
    y: I.Out[Element, ("*B", "HQ", "Q", "DV")],
    scale: I.f32,
):
    if q.dim(-3) == k.dim(-3):
        _batched_causal(q[..., :], k[..., :], v[..., :], y, scale)
    else:
        I.require((k.dim(-3) > 0) and (q.dim(-3) % k.dim(-3) == 0))
        for b in I.parallel(q.shape[:-3]):
            for h in I.parallel(q.dim(-3)):
                kv = h // (q.dim(-3) // k.dim(-3))
                result, log2_mass = _causal_head(q[b, h, :, :], k[b, kv, :, :], v[b, kv, :, :], scale)
                y[b, h, :, :] = I.cast(result, y.dtype)


@I.kernel(dtype_defaults={"Element": I.bf16})
def _training_head(
    q: I.In[Element, ("*B", "HQ", "Q", "D")],
    k: I.In[Element, ("*B", "HK", "K", "D")],
    v: I.In[Element, ("*B", "HK", "K", "V")],
    y: I.Out[Element, ("*B", "HQ", "Q", "V")],
    lse: I.Out[I.f32, ("*B", "HQ", "Q")],
    scale: I.f32,
):
    if q.dim(-3) == k.dim(-3):
        lse_value = _batched_causal(q[..., :], k[..., :], v[..., :], y, scale)
        lse[..., :] = lse_value
    else:
        for b in I.parallel(q.shape[:-3]):
            for h in I.parallel(q.dim(-3)):
                kv = h // (q.dim(-3) // k.dim(-3))
                result, log2_mass = _causal_head(q[b, h, :, :], k[b, kv, :, :], v[b, kv, :, :], scale)
                y[b, h, :, :] = I.cast(result, y.dtype)
                lse[b, h, :] = log2_mass / I.LOG2E


@I.program
def attention_training(q, k, v, scale):
    y = I.output(q.dtype, q.shape[:-1] + (v.dim(-1),))
    lse = I.workspace(I.f32, q.shape[:-1])
    _training_head(q, k, v, y, lse, scale)
    return y, I.saved(lse)


@I.kernel(dtype_defaults={"Element": I.f16})
def merge_splits(
    partial: I.In[I.f32, ("B", "H", "S", "D")],
    lse: I.In[I.f32, ("B", "H", "S")],
    y: I.Out[Element, ("B", "H", "D")],
):
    for b in I.parallel(lse.dim(0)):
        for h in I.parallel(lse.dim(1)):
            logs = lse[b, h, :]
            peak = I.reduce(logs, axis=0, combine=I.max_num, init=-I.inf)
            weights = I.exp(logs - peak)
            terms = partial[b, h, :, :] * weights[:, None]
            inv = I.fdiv(I.f32(1), I.sum(weights, axis=0), approximate=True, flush_to_zero=True)
            y[b, h, :] = I.cast(I.sum(terms, axis=0) * inv, y.dtype)


@I.kernel(dtype_defaults={"Element": I.f16})
def merge_log2_splits(
    partial: I.In[I.f32, ("B", "H", "S", "D")],
    lse: I.In[I.f32, ("B", "H", "S")],
    y: I.Out[Element, ("B", "H", "D")],
):
    for b in I.parallel(lse.dim(0)):
        for h in I.parallel(lse.dim(1)):
            logs = lse[b, h, :]
            peak = I.reduce(logs, axis=0, combine=I.max_num, init=-I.inf)
            weights = I.exp2(logs - peak, approximate=True, flush_to_zero=True)
            terms = partial[b, h, :, :] * weights[:, None]
            inv = I.fdiv(I.f32(1), I.sum(weights, axis=0), approximate=True, flush_to_zero=True)
            y[b, h, :] = I.cast(I.sum(terms, axis=0) * inv, y.dtype)


@I.fn
def _page_panel(cache, table, origin, positions, kv):
    width = cache.dim(1)
    pages = I.gather(table, origin + positions // width, True, I.i32(0))
    feature = I.indices(I.domain(0, cache.dim(3)))
    return I.gather(
        cache,
        (pages[:, None], (positions % width)[:, None], kv, feature[None, :]),
        True,
        I.cast(0, cache.dtype),
    )


@I.kernel(dtype_defaults={"Element": I.f16})
def paged_partials(
    q: I.In[Element, ("B", "H", "D")],
    keys: I.In[Element, ("P", "PS", "KV", "D")],
    values: I.In[Element, ("P", "PS", "KV", "V")],
    pages: I.In[I.i32, ("BP",)],
    table: I.In[I.i32, ("Entries",)],
    lengths: I.In[I.i32, ("B",)],
    cuts: I.In[I.i32, ("Cuts",)],
    lse: I.Out[I.f32, ("B", "H", "Splits")],
    partial: I.Out[I.f32, ("B", "H", "Splits", "V")],
    scale: I.f32,
):
    for b in I.parallel(q.dim(0)):
        origin = I.cast(pages[b], I.index)
        for h in I.parallel(q.dim(1)):
            kv = h // (q.dim(1) // keys.dim(2))
            for s in I.parallel(lse.dim(2)):
                job = b * lse.dim(2) + s
                lo = (I.cast(cuts[job], I.index) - origin) * keys.dim(1)
                hi = I.minimum(
                    (I.cast(cuts[job + 1], I.index) - origin) * keys.dim(1),
                    I.cast(lengths[b], I.index),
                )
                pos = I.indices(I.domain(lo, hi))
                kp = _page_panel(keys, table, origin, pos, kv)
                vp = _page_panel(values, table, origin, pos, kv)
                scores = _scores(q[b, h, None, :], kp, scale * I.LOG2E)
                result, logs = _base2_attention(scores, True, vp)
                partial[b, h, s, :] = result[0, :]
                lse[b, h, s] = logs[0]


@I.program
def paged_decode(q, keys, values, pages, table, lengths, cuts, scale):
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), (cuts.dim(0) - 1) // q.dim(0)))
    partial = I.workspace(I.f32, (q.dim(0), q.dim(1), (cuts.dim(0) - 1) // q.dim(0), values.dim(3)))
    y = I.output(q.dtype, (q.dim(0), q.dim(1), values.dim(3)))
    paged_partials(q, keys, values, pages, table, lengths, cuts, logs, partial, scale)
    merge_log2_splits(partial, logs, y)
    return y


@I.kernel(dtype_defaults={"Element": I.f16})
def sliding_window_attention(
    q: I.In[Element, ("*B", "HQ", "Q", "D")],
    k: I.In[Element, ("*B", "HK", "K", "D")],
    v: I.In[Element, ("*B", "HK", "K", "DV")],
    y: I.Out[Element, ("*B", "HQ", "Q", "DV")],
    scale: I.f32,
    window: I.i32,
):
    rows = I.indices(I.domain(0, q.dim(-2)))[:, None]
    cols = I.indices(I.domain(0, k.dim(-2)))[None, :]
    valid = (cols <= rows) & (cols > rows - I.cast(window, I.index))
    for b in I.parallel(q.shape[:-3]):
        for h in I.parallel(q.dim(-3)):
            kv = h // (q.dim(-3) // k.dim(-3))
            if Element == I.f32:
                scores = _scores(q[b, h, :, :], k[b, kv, :, :], scale)
                result = _normalized_value(scores, valid, v[b, kv, :, :])
            else:
                scores = _scores(q[b, h, :, :], k[b, kv, :, :], scale * I.LOG2E)
                result, logs = _base2_attention(scores, valid, v[b, kv, :, :])
            y[b, h, :, :] = I.cast(result, y.dtype)


@I.kernel(dtype_defaults={"Element": I.bf16})
def alibi_attention(
    q: I.In[Element, ("*B", "HQ", "Q", "D")],
    k: I.In[Element, ("*B", "HK", "K", "D")],
    v: I.In[Element, ("*B", "HK", "K", "DV")],
    slopes: I.In[I.f32, ("HQ",)],
    y: I.Out[Element, ("*B", "HQ", "Q", "DV")],
    scale: I.f32,
):
    rows = I.indices(I.domain(0, q.dim(-2)))[:, None]
    cols = I.indices(I.domain(0, k.dim(-2)))[None, :]
    for b in I.parallel(q.shape[:-3]):
        for h in I.parallel(q.dim(-3)):
            kv = h // (q.dim(-3) // k.dim(-3))
            scores = _scores(q[b, h, :, :], k[b, kv, :, :], scale) + slopes[h] * I.cast(
                cols - rows, I.f32
            )
            if Element == I.f32:
                result = _normalized_value(scores, cols <= rows, v[b, kv, :, :])
            else:
                result, logs = _base2_attention(scores * I.LOG2E, cols <= rows, v[b, kv, :, :])
            y[b, h, :, :] = I.cast(result, y.dtype)


@I.fn
def _unscaled_head(q, k, v, scale, approximate):
    rows = I.indices(I.domain(0, q.dim(0)))[:, None]
    cols = I.indices(I.domain(0, k.dim(0)))[None, :]
    raw = I.matmul(q, k, transpose_rhs=True, acc=I.f32)
    peak = I.reduce(I.select(cols <= rows, raw, -I.inf), axis=1, combine=I.max_num, init=-I.inf)
    centered = (raw - peak[:, None]) * scale
    if approximate:
        weights = I.exp(centered, approximate=True)
    else:
        weights = I.exp(centered)
    p = I.select(cols <= rows, weights, 0.0)
    mass = I.sum(p, axis=1)
    inv = I.select(mass == 0, I.f32(0), 1.0 / mass)
    return I.matmul(I.cast(p, v.dtype), v, acc=I.f32) * inv[:, None]


@I.kernel(dtype_defaults={"Element": I.bf16})
def attention_unscaled_max(
    q: I.In[Element, ("*B", "HQ", "Q", "D")],
    k: I.In[Element, ("*B", "HK", "K", "D")],
    v: I.In[Element, ("*B", "HK", "K", "DV")],
    y: I.Out[Element, ("*B", "HQ", "Q", "DV")],
    scale: I.f32,
):
    for b in I.parallel(q.shape[:-3]):
        for h in I.parallel(q.dim(-3)):
            kv = h // (q.dim(-3) // k.dim(-3))
            result = _unscaled_head(q[b, h, :, :], k[b, kv, :, :], v[b, kv, :, :], scale, False)
            y[b, h, :, :] = I.cast(result, y.dtype)


@I.kernel(dtype_defaults={"Element": I.bf16})
def attention_unscaled_max_approximate_exp(
    q: I.In[Element, ("*B", "HQ", "Q", "D")],
    k: I.In[Element, ("*B", "HK", "K", "D")],
    v: I.In[Element, ("*B", "HK", "K", "DV")],
    y: I.Out[Element, ("*B", "HQ", "Q", "DV")],
    scale: I.f32,
):
    for b in I.parallel(q.shape[:-3]):
        for h in I.parallel(q.dim(-3)):
            kv = h // (q.dim(-3) // k.dim(-3))
            result = _unscaled_head(q[b, h, :, :], k[b, kv, :, :], v[b, kv, :, :], scale, True)
            y[b, h, :, :] = I.cast(result, y.dtype)


@I.kernel(dtype_defaults={"Element": I.bf16})
def retention_recurrence(
    q: I.In[Element, ("B", "T", "H", "K")],
    k: I.In[Element, ("B", "T", "H", "K")],
    v: I.In[Element, ("B", "T", "H", "V")],
    gamma: I.In[I.f32, ("H",)],
    out: I.Out[Element, ("B", "T", "H", "V")],
    final: I.Out[I.f32, ("B", "H", "K", "V")],
    scale: I.f32,
):
    for batch in I.parallel(v.dim(0)):
        for head in I.parallel(v.dim(2)):
            for feature in I.parallel(v.dim(3)):
                decay = gamma[head]
                state = I.zeros((k.dim(3),), dtype=I.f32)
                for time in I.ordered(v.dim(1)):
                    key = I.cast(k[batch, time, head, :], I.f32)
                    query = I.cast(q[batch, time, head, :], I.f32) * scale
                    val = I.cast(v[batch, time, head, feature], I.f32)
                    state = state * decay + key * val
                    out[batch, time, head, feature] = I.cast(I.sum(query * state, axis=0), Element)
                final[batch, head, :, feature] = state
