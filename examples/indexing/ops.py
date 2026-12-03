"""Indexing, gather/scatter, histogram, compaction, routing, and sparse operators."""

import intentdsl as I
from .._types import Element, opmath

CountOutput = I.DType("CountOutput")


@I.kernel
def count_routes(ids: I.In[I.i32, ("T", "K")], counts: I.InOut[I.i32, ("E",)]):
    keys = ids[:, :]
    I.scatter_reduce(counts, keys, I.i32(1), valid=True, combine=I.add, init=I.i32(0))


@I.kernel
def mark_route_blocks(
    offsets: I.In[I.i32, ("E1",)],
    blocks: I.InOut[I.i32, ("Blocks",)],
    block: I.Constexpr[I.index] = 128,
):
    for e in I.parallel(offsets.dim(0) - 1):
        lo = I.cast(offsets[e], I.index) // block
        hi = I.minimum(I.cast(offsets[e + 1], I.index) // block, blocks.dim(0))
        blocks[lo:hi] = I.cast(e, I.i32)


@I.kernel
def aligned_offsets(
    counts: I.In[I.i32, ("E",)],
    offsets: I.Out[I.i32, ("E1",)],
    total: I.Out[I.i32, (1,)],
    block: I.Constexpr[I.index] = 128,
):
    unit = I.cast(block, I.i32)
    ends = I.cumsum(I.ceildiv(counts[:], unit) * unit, axis=0)
    offsets[0] = I.i32(0)
    offsets[1:] = ends
    total[0] = ends[counts.dim(0) - 1] if counts.dim(0) > 0 else I.i32(0)


@I.kernel
def place_routes(
    ids: I.In[I.i32, ("T", "K")],
    offsets: I.In[I.i32, ("E1",)],
    cursors: I.InOut[I.i32, ("E",)],
    routes: I.InOut[I.i32, ("Capacity",)],
):
    for row in I.parallel(ids.dim(0)):
        key = ids[row, :]
        ticket = I.atomic.rmw(cursors, key, I.i32(1), op="add")
        dst = I.gather(offsets, key, True, I.i32(0)) + ticket
        ids_flat = row * ids.dim(1) + I.indices(I.domain(0, ids.dim(1)))
        I.scatter_unique(routes, dst, I.cast(ids_flat, I.i32), valid=True)


@I.program
def moe_alignment_into(
    ids,
    expert_blocks: I.InOut[I.i32, ("Blocks",)],
    experts: I.Constexpr[I.index] = 64,
    block: I.Constexpr[I.index] = 128,
):
    I.require((experts > 0) & (block > 0))
    counts = I.workspace(I.i32, (experts,))
    cursors = I.workspace(I.i32, (experts,))
    offsets = I.workspace(I.i32, (experts + 1,))
    routes = I.output(I.i32, (ids.dim(0) * ids.dim(1) + experts * (block - 1),))
    total = I.output(I.i32, (1,))
    I.fill(counts, 0)
    I.fill(cursors, 0)
    I.fill(routes, ids.dim(0) * ids.dim(1))
    count_routes(ids, counts)
    aligned_offsets(counts, offsets, total, block)
    place_routes(ids, offsets, cursors, routes)
    mark_route_blocks(offsets, expert_blocks, block)
    return routes, expert_blocks, total


@I.kernel(dtype_defaults={"Element": I.f32})
def nonzero(
    values: I.In[Element, ("M", "N")], indices: I.Out[I.i32, ("M", "N")], counts: I.Out[I.i32, ("M",)]
):
    for r in I.parallel(values.dim(0)):
        keep = values[r, :] != I.cast(0, Element)
        ones = I.cast(keep, I.i32)
        ranks = I.cumsum(ones, axis=0, inclusive=False)
        cols = I.indices(I.domain(0, values.dim(1)))
        indices[r, :] = I.i32(-1)
        I.scatter_unique(indices, (r, ranks), I.cast(cols, I.i32), valid=keep)
        counts[r] = I.sum(ones, axis=0)


@I.kernel(dtype_defaults={"Element": I.f32})
def count_partitions(
    samples: I.In[Element, ("N",)],
    counts: I.Out[I.i32, ("P", "B")],
    span: I.Constexpr[I.index] = 8192,
):
    for p in I.parallel(counts.dim(0)):
        keys = I.cast(I.cast(samples[p * span : (p + 1) * span], I.i32), I.index)
        counts[p, :] = I.reduce_by_key(
            keys,
            I.i32(1),
            size=counts.dim(1),
            valid=(keys >= 0) & (keys < counts.dim(1)),
            combine=I.add,
            init=I.i32(0),
        )


@I.kernel(dtype_defaults={"CountOutput": I.i32})
def merge_counts(partials: I.In[I.i32, ("P", "B")], bins: I.Out[CountOutput, ("B",)]):
    bins[:] = I.cast(I.sum(partials[:, :], axis=0), CountOutput)


@I.program
def histogram(samples, bin_count: I.Constexpr[I.index] = 256, span: I.Constexpr[I.index] = 8192):
    parts = I.workspace(I.i32, (I.ceildiv(samples.dim(0), span), bin_count))
    bins = I.output(I.i32, (bin_count,))
    count_partitions(samples, parts, span)
    merge_counts(parts, bins)
    return bins


@I.kernel
def count_index_parts(
    samples: I.In[I.i64, ("N",)],
    counts: I.Out[I.i32, ("P", "B")],
    span: I.Constexpr[I.index] = 8192,
):
    for p in I.parallel(counts.dim(0)):
        keys = I.cast(samples[p * span : (p + 1) * span], I.index)
        counts[p, :] = I.reduce_by_key(
            keys,
            I.i32(1),
            size=counts.dim(1),
            valid=(keys >= 0) & (keys < counts.dim(1)),
            combine=I.add,
            init=I.i32(0),
        )


@I.program
def histogram_from_indices(samples, bin_count, span: I.Constexpr[I.index] = 8192):
    parts = I.workspace(I.i32, (I.ceildiv(samples.dim(0), span), bin_count))
    result = I.output(I.f32, (bin_count,))
    count_index_parts(samples, parts, span)
    merge_counts(parts, result)
    return result


@I.kernel(dtype_defaults={"Element": I.f32})
def cumsum(values: I.In[Element, ("*M", "N")], prefix: I.Out[Element, ("*M", "N")]):
    for row in I.parallel(values.shape[:-1]):
        prefix[row, :] = I.cast(I.cumsum(values[row, :], axis=0), Element)


@I.kernel(dtype_defaults={"Element": I.bf16})
def embedding(
    table: I.In[Element, ("V", "D")], ids: I.In[I.i64, ("T",)], output: I.Out[Element, ("T", "D")]
):
    for t in I.parallel(ids.dim(0)):
        output[t, :] = table[I.cast(ids[t], I.index), :]


@I.kernel(dtype_defaults={"Element": I.f32})
def _csr_spmv(
    offsets: I.In[I.i32, ("R1",)],
    indices: I.In[I.i32, ("Z",)],
    data: I.In[Element, ("Z",)],
    x: I.In[Element, ("C",)],
    y: I.Out[Element, ("R",)],
):
    for r in I.parallel(y.dim(0)):
        lo = I.cast(offsets[r], I.index)
        hi = I.cast(offsets[r + 1], I.index)
        members = I.indices(I.domain(lo, hi))
        columns = I.gather(indices, members, True, I.i32(0))
        values = I.gather(data, members, True, I.cast(0.0, Element))
        peers = I.gather(x, columns, True, I.cast(0.0, Element))
        if Element == I.f32:
            y[r] = I.sum(values * peers, axis=0)
        else:
            y[r] = I.cast(I.sum(opmath(values) * opmath(peers), axis=0), Element)


@I.kernel(dtype_defaults={"Element": I.f32})
def _jagged_mean(
    values: I.In[Element, ("T", "D")], offsets: I.In[I.i32, ("B1",)], output: I.Out[Element, ("B", "D")]
):
    for b in I.parallel(output.dim(0)):
        lo = I.cast(offsets[b], I.index)
        hi = I.cast(offsets[b + 1], I.index)
        total = I.sum(values[lo:hi, :], axis=0)
        output[b, :] = I.cast(total / I.cast(hi - lo, total.dtype), Element)


@I.kernel(dtype_defaults={"Element": I.f32})
def embedding_bag_rows(
    table: I.In[Element, ("V", "D")],
    indices: I.In[I.i32, ("T",)],
    offsets: I.In[I.i32, ("O",)],
    out: I.Out[Element, ("B", "D")],
):
    for b in I.parallel(out.dim(0)):
        lo = I.cast(offsets[b], I.index)
        hi = I.cast(offsets[b + 1], I.index)
        ids = indices[lo:hi]
        features = I.indices(I.domain(0, table.dim(1)))
        rows = I.gather(table, (ids[:, None], features[None, :]), True, I.cast(0, Element))
        total = I.sum(rows, axis=0)
        out[b, :] = I.cast(total / I.cast(I.maximum(hi - lo, 1), total.dtype), Element)


@I.program
def embedding_bag(table, indices, offsets):
    out = I.output(table.dtype, (offsets.dim(0) - 1, table.dim(1)))
    embedding_bag_rows(table, indices, offsets, out)
    return out


@I.kernel(dtype_defaults={"Element": I.f32})
def index_add_copy(
    base: I.In[Element, ("M", "D")],
    out: I.Out[Element, ("M", "D")],
):
    for row in I.parallel(base.dim(0)):
        out[row, :] = base[row, :]


@I.kernel(dtype_defaults={"Element": I.f32})
def index_add_accumulate(
    indices: I.In[I.i32, ("N",)],
    src: I.In[Element, ("N", "D")],
    out: I.InOut[Element, ("M", "D")],
):
    rows = indices[:]
    if Element == I.f32:
        cols = I.indices(I.domain(0, out.dim(1)))
        I.scatter_reduce(
            out, (rows[:, None], cols[None, :]), src[:, :], valid=True, combine=I.add, init=I.f32(0)
        )
    else:
        for col in I.parallel(src.dim(1)):
            values = opmath(src[:, col])
            summed = I.reduce_by_key(rows, values, size=out.dim(0), combine=I.add,
                                     init=I.cast(0.0, values.dtype))
            out[:, col] = I.cast(opmath(out[:, col]) + summed, Element)


@I.program
def index_add(base, indices, src):
    out = I.output(base.dtype, (base.dim(0), base.dim(1)))
    index_add_copy(base, out)
    index_add_accumulate(indices, src, out)
    return out


@I.kernel(dtype_defaults={"Element": I.f32})
def _topk_rows(
    logits: I.In[Element, ("M", "V")],
    values: I.Out[Element, ("M", "K")],
    indices: I.Out[I.i32, ("M", "K")],
):
    for row in I.parallel(logits.dim(0)):
        k = values.dim(1)
        best = I.buffer((k,), Element, init=-I.inf)
        order = I.buffer((k,), I.i32, init=-1)
        for col in I.ordered(logits.dim(1)):
            val = logits[row, col]
            idx = I.cast(col, I.i32)
            for j in I.ordered(k):
                old_val = best[j]
                old_idx = order[j]
                if (idx >= 0) & ((old_idx < 0) | (val > old_val) | ((val == old_val) & (idx < old_idx))):
                    best[j] = val
                    order[j] = idx
                    val = old_val
                    idx = old_idx
        values[row, :] = best[:]
        indices[row, :] = order[:]


@I.kernel
def radix_pass_rows(
    keys: I.In[I.i32, ("B", "N")],
    values: I.In[I.i32, ("B", "N")],
    hist: I.InOut[I.i32, ("B", "Bins")],
    cursors: I.InOut[I.i32, ("B", "Bins")],
    offsets: I.Out[I.i32, ("B", "Bins1")],
    out_keys: I.Out[I.i32, ("B", "N")],
    out_values: I.Out[I.i32, ("B", "N")],
    divisor: I.i32,
):
    bins = hist.dim(1)
    for row in I.parallel(keys.dim(0)):
        digits = (keys[row, :] // divisor) % I.cast(bins, I.i32)
        counts = I.histogram(digits, I.i32(1), size=bins)
        starts = I.cumsum(counts, axis=0, inclusive=False)
        hist[row, :] = counts
        cursors[row, :] = starts
        offsets[row, :bins] = starts
        offsets[row, bins] = I.cast(keys.dim(1), I.i32)
        # Ordered tickets preserve the original order within each radix bin.
        for i in I.ordered(keys.dim(1)):
            b = I.cast(digits[i], I.index)
            ticket = cursors[row, b]
            cursors[row, b] = ticket + 1
            pos = I.cast(ticket, I.index)
            out_keys[row, pos] = keys[row, i]
            out_values[row, pos] = values[row, i]


@I.program
def radix_pass(keys, values, divisor, bins: I.Constexpr[I.index] = 256):
    hist = I.workspace(I.i32, (keys.dim(0), bins))
    cursors = I.workspace(I.i32, (keys.dim(0), bins))
    offsets = I.output(I.i32, (keys.dim(0), bins + 1))
    out_keys = I.output(I.i32, (keys.dim(0), keys.dim(1)))
    out_values = I.output(I.i32, (keys.dim(0), keys.dim(1)))
    I.fill(hist, 0)
    I.fill(cursors, 0)
    radix_pass_rows(keys, values, hist, cursors, offsets, out_keys, out_values, divisor)
    return out_keys, out_values, offsets


@I.program
def topk_rows(logits, k: I.Constexpr[I.index] = 8):
    I.require((k >= 0) & (k <= logits.dim(1)))
    values = I.output(logits.dtype, (logits.dim(0), k))
    indices = I.output(I.i32, (logits.dim(0), k))
    _topk_rows(logits, values, indices)
    return values, indices


@I.program
def csr_spmv(offsets, indices, data, x):
    y = I.output(x.dtype, (offsets.dim(0) - 1,))
    _csr_spmv(offsets, indices, data, x, y)
    return y


@I.program
def jagged_mean(values, offsets):
    output = I.output(values.dtype, (offsets.dim(0) - 1, values.dim(1)))
    _jagged_mean(values, offsets, output)
    return output
