"""Head-group and page-table projections with author-owned split workspaces."""

import intentdsl as I
from examples._types import Half, BFloat
from .forward import merge_splits, _base2_attention, _scores, _page_panel


@I.kernel
def grouped_partials(
    q: I.In[BFloat, ("B", "H", 1, "D")],
    keys: I.In[BFloat, ("B", "KV", "T", "D")],
    values: I.In[BFloat, ("B", "KV", "T", "V")],
    logs: I.Out[I.f32, ("B", "H", "S")],
    partial: I.Out[BFloat, ("B", "H", "S", "V")],
    scale: I.f32,
    span: I.Constexpr[I.index] = 256,
):
    for b in I.parallel(q.dim(0)):
        for h in I.parallel(q.dim(1)):
            kv = h // (q.dim(1) // keys.dim(1))
            for s in I.parallel(logs.dim(2)):
                lo = s * span
                scores = _scores(q[b, h, :, :], keys[b, kv, lo : lo + span, :], scale * I.LOG2E)
                result, mass = _base2_attention(scores, True, values[b, kv, lo : lo + span, :])
                partial[b, h, s, :] = I.cast(result[0, :], BFloat)
                logs[b, h, s] = mass[0]


@I.kernel
def merge_grouped(
    partial: I.In[BFloat, ("B", "H", "S", "D")],
    logs: I.In[I.f32, ("B", "H", "S")],
    out: I.Out[BFloat, ("B", "H", 1, "D")],
):
    for b in I.parallel(logs.dim(0)):
        for h in I.parallel(logs.dim(1)):
            v = logs[b, h, :]
            peak = I.reduce(v, axis=0, combine=I.max_num, init=-I.inf)
            weights = I.exp2(v - peak, approximate=True, flush_to_zero=True)
            numerator = I.sum(weights[:, None] * I.cast(partial[b, h, :, :], I.f32), axis=0)
            out[b, h, 0, :] = I.cast(
                numerator
                * I.fdiv(I.f32(1), I.sum(weights, axis=0), approximate=True, flush_to_zero=True),
                BFloat,
            )


@I.program
def grouped_flash_decode(q, k, v, scale, span: I.Constexpr[I.index] = 256):
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), I.ceildiv(k.dim(2), span)))
    partial = I.workspace(q.dtype, (q.dim(0), q.dim(1), I.ceildiv(k.dim(2), span), v.dim(3)))
    out = I.output(q.dtype, (q.dim(0), q.dim(1), 1, v.dim(3)))
    grouped_partials(q, k, v, logs, partial, scale, span)
    merge_grouped(partial, logs, out)
    return out


@I.kernel
def latent_partials(
    q: I.In[Half, ("B", "H", "C")],
    qr: I.In[Half, ("B", "H", "R")],
    latent: I.In[Half, ("P", "PS", "KV", "C")],
    rope: I.In[Half, ("P", "PS", "KV", "R")],
    pages: I.In[I.i32, ("BP",)],
    table: I.In[I.i32, ("Slots",)],
    lengths: I.In[I.i32, ("B",)],
    logs: I.Out[I.f32, ("B", "H", "S")],
    partial: I.Out[I.f32, ("B", "H", "S", "C")],
    scale: I.f32,
):
    for b in I.parallel(q.dim(0)):
        length = I.cast(lengths[b], I.index)
        pitch = I.ceildiv(length, logs.dim(2))
        origin = I.cast(pages[b], I.index)
        for h in I.parallel(q.dim(1)):
            kv = h // (q.dim(1) // latent.dim(2))
            for s in I.parallel(logs.dim(2)):
                lo = s * pitch
                hi = I.minimum(lo + pitch, length)
                pos = I.indices(I.domain(lo, hi))
                content = _page_panel(latent, table, origin, pos, kv)
                rotary = _page_panel(rope, table, origin, pos, kv)
                scores = (
                    I.sum(I.cast(q[b, h, :], I.f32) * I.cast(content, I.f32), axis=1)
                    + I.sum(I.cast(qr[b, h, :], I.f32) * I.cast(rotary, I.f32), axis=1)
                ) * scale
                peak = I.reduce(scores, axis=0, combine=I.max_num, init=-I.inf)
                weights = I.exp(scores - peak)
                mass = I.sum(weights, axis=0)
                inv = I.f32(1) / mass if lo < hi else I.f32(0)
                partial[b, h, s, :] = (
                    I.sum(
                        I.cast(content, I.f32) * I.cast(I.cast(weights[:, None], Half), I.f32),
                        axis=0,
                    )
                    * inv
                )
                logs[b, h, s] = peak + I.log(mass) if lo < hi else -I.inf


@I.program
def paged_mla_decode_partials(
    q, qr, latent, rope, pages, table, lengths, scale, splits: I.Constexpr[I.index] = 8
):
    logs = I.workspace(I.f32, (q.dim(0), q.dim(1), splits))
    partial = I.workspace(I.f32, (q.dim(0), q.dim(1), splits, q.dim(2)))
    out = I.output(I.f16, (q.dim(0), q.dim(1), q.dim(2)))
    latent_partials(q, qr, latent, rope, pages, table, lengths, logs, partial, scale)
    merge_splits(partial, logs, out)
    return out
