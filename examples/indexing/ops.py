"""Indexing, gather/scatter, histogram, compaction, routing, and sparse operators."""

import intentdsl as I


@I.kernel
def count_routes(ids:I.In[I.i32,(4096,2)], counts:I.InOut[I.i32,(64,)]):
    for r in I.parallel(ids.dim(0)):
        I.atomic_add(counts,ids[r,:],I.cast(1,I.i32),order="relaxed",in_bounds=True)


@I.kernel
def mark_route_blocks(offsets:I.In[I.i32,(65,)], blocks:I.InOut[I.i32,(128,)]):
    for expert in I.parallel(offsets.dim(0)):
        I.fill_ranges(blocks,offsets,expert,unit=128,disjoint_in_bounds=True)


@I.kernel
def aligned_offsets(counts:I.In[I.i32,(64,)], offsets:I.Out[I.i32,(65,)], total:I.Out[I.i32,(1,)]):
    for e in I.parallel(counts.dim(0)):
        n = counts[e]+I.cast(127,I.i32)
        padded = (n >> I.cast(7,I.i32)) << I.cast(7,I.i32)
        prefix = I.cumsum(padded,axis=0)
        I.write_offsets(offsets,total,prefix)


@I.kernel
def place_routes(ids:I.In[I.i32,(4096,2)], offsets:I.In[I.i32,(65,)], cursors:I.InOut[I.i32,(64,)], routes:I.InOut[I.i32,(16320,)]):
    for r in I.parallel(ids.dim(0)):
        key=ids[r,:]
        ticket=I.atomic_add(cursors,key,I.cast(1,I.i32),order="relaxed",in_bounds=True)
        dst=I.gather(offsets,key,in_bounds=True)+ticket
        I.scatter_unique(routes,dst,I.linear_index(ids,r),in_bounds=True)


@I.program
def moe_alignment_into(ids, expert_blocks:I.InOut[I.i32,(128,)]):
    counts=I.workspace(I.i32,(64,))
    cursors=I.workspace(I.i32,(64,))
    offsets=I.workspace(I.i32,(65,))
    routes=I.output(I.i32,(16320,))
    total=I.output(I.i32,(1,))
    I.fill(counts,0)
    I.fill(cursors,0)
    I.fill(routes,8192)
    count_routes(ids,counts)
    aligned_offsets(counts,offsets,total)
    place_routes(ids,offsets,cursors,routes)
    mark_route_blocks(offsets,expert_blocks)
    return routes,expert_blocks,total


@I.kernel
def nonzero(values:I.In[I.f32,("M","N")], indices:I.Out[I.i32,("M","N")], counts:I.Out[I.i32,("M",)]):
    for r in I.parallel(values.dim(0)):
        keep = values[r,:] != I.cast(0.0,I.f32)
        rank = I.cumsum(I.cast(keep,I.i32),axis=0)
        I.scatter_unique(indices[r,:], rank, I.column_index(values,r), valid=keep,fill=-1,count=counts[r])


@I.kernel
def count_partitions(samples:I.In[I.f32,("N",)], counts:I.Out[I.i32,("P",256)]):
    for partition in I.parallel(counts.dim(0)):
        counts[partition,:] = I.reduce_by_key(I.cast(I.chunk(samples,partition,8192),I.i32),1,
                                               size=counts.dim(1),invalid="skip",combine=I.add,init=0)


@I.kernel
def merge_counts(partials:I.In[I.i32,("P",256)], bins:I.Out[I.i32,(256,)]):
    for column in I.parallel(bins.dim(0)):
        bins[column] = I.sum_columns(partials)


@I.program
def histogram(samples):
    parts=I.workspace(I.i32,(I.ceildiv(samples.dim(0),8192),256))
    bins=I.output(I.i32,(256,))
    count_partitions(samples,parts)
    merge_counts(parts,bins)
    return bins


@I.kernel
def count_index_parts(samples:I.In[I.i64,("N",)], counts:I.Out[I.i32,("P","B")]):
    for part in I.parallel(counts.dim(0)):
        counts[part,:] = I.reduce_by_key(I.chunk(samples,part,8192),1,
                                         size=counts.dim(1),invalid="skip",combine=I.add,init=0)


@I.kernel
def merge_counts_f32(parts:I.In[I.i32,("P","B")], output:I.Out[I.f32,("B",)]):
    for k in I.parallel(output.dim(0)):
        output[k] = I.cast(I.sum_columns(parts),I.f32)


@I.program
def histogram_from_indices(samples, bin_count):
    parts=I.workspace(I.i32,(I.ceildiv(samples.dim(0),8192),bin_count))
    result=I.output(I.f32,(bin_count,))
    count_index_parts(samples,parts)
    merge_counts_f32(parts,result)
    return result


@I.kernel
def cumsum(values: I.In[I.f32, ("M","N")], prefix: I.Out[I.f32, ("M","N")]):
    for row in I.parallel(values.dim(0)):
        prefix[row,:] = I.cumsum(values[row,:], axis=0)


@I.kernel
def embedding(table:I.In[I.bf16,("V","D")], ids:I.In[I.i64,("T",)], output:I.Out[I.bf16,("T","D")]):
    for token in I.parallel(output.dim(0)):
        output[token,:] = I.gather_row(table,ids,token,in_bounds=True)


@I.kernel
def csr_spmv(offsets:I.In[I.i32,(32769,)], indices:I.In[I.i32,("Z",)], data:I.In[I.f32,("Z",)],
             x:I.In[I.f32,(32768,)], y:I.Out[I.f32,(32768,)]):
    for row in I.parallel(y.dim(0)):
        y[row] = I.segment_sum(I.segment(offsets,row),lambda p:data[p]*x[indices[p]])


@I.kernel
def jagged_mean(values:I.In[I.f32,("T","D")], offsets:I.In[I.i32,(513,)], output:I.Out[I.f32,(512,"D")]):
    for row in I.parallel(output.dim(0)):
        total = I.segment_sum(I.segment(offsets,row),lambda p:values[p,:])
        output[row,:] = total / I.segment_length(offsets,row)


@I.kernel
def embedding_bag_rows(
    table: I.In[I.f32, ("V", "D")],
    indices: I.In[I.i32, ("T",)],
    offsets: I.In[I.i32, ("O",)],
    out: I.Out[I.f32, ("B", "D")],
):
    for bag in I.parallel(out.dim(0)):
        lo_i32 = offsets[bag]
        hi_i32 = offsets[bag + 1]
        lo = I.cast(lo_i32, I.index)
        hi = I.cast(hi_i32, I.index)
        acc = I.zeros(out.dim(1), I.f32)
        for p in I.fold(lo, hi):
            idx = I.cast(indices[p], I.index)
            acc = acc + table[idx, :]
        count = I.cast(hi_i32 - lo_i32, I.f32)
        inv = I.f32(1) / count if hi > lo else I.f32(0)
        out[bag, :] = acc * inv


@I.program
def embedding_bag(table, indices, offsets):
    out = I.output(I.f32, (offsets.dim(0) - 1, table.dim(1)))
    embedding_bag_rows(table, indices, offsets, out)
    return out


@I.kernel
def index_add_copy(
    base: I.In[I.f32, ("M", "D")],
    out: I.Out[I.f32, ("M", "D")],
):
    for row in I.parallel(base.dim(0)):
        out[row, :] = base[row, :]


@I.kernel
def index_add_accumulate(
    indices: I.In[I.i32, ("N",)],
    src: I.In[I.f32, ("N", "D")],
    out: I.InOut[I.f32, ("M", "D")],
):
    for d in I.parallel(out.dim(1)):
        for n in I.fold(src.dim(0)):
            idx = I.cast(indices[n], I.index)
            out[idx, d] = out[idx, d] + src[n, d]


@I.program
def index_add(base, indices, src):
    out = I.output(I.f32, (base.dim(0), base.dim(1)))
    index_add_copy(base, out)
    index_add_accumulate(indices, src, out)
    return out


@I.kernel
def topk_rows(
    logits: I.In[I.f32, ("M", "V")],
    values: I.Out[I.f32, ("M", 8)],
    indices: I.Out[I.i32, ("M", 8)],
):
    for row in I.parallel(logits.dim(0)):
        v0 = -I.inf
        v1 = -I.inf
        v2 = -I.inf
        v3 = -I.inf
        v4 = -I.inf
        v5 = -I.inf
        v6 = -I.inf
        v7 = -I.inf
        i0 = I.i32(-1)
        i1 = I.i32(-1)
        i2 = I.i32(-1)
        i3 = I.i32(-1)
        i4 = I.i32(-1)
        i5 = I.i32(-1)
        i6 = I.i32(-1)
        i7 = I.i32(-1)
        for col in I.ordered(logits.dim(1)):
            x = logits[row, col]
            idx = I.cast(col, I.i32)
            c0 = x > v0
            nv0 = x if c0 else v0
            ni0 = idx if c0 else i0
            x = v0 if c0 else x
            idx = i0 if c0 else idx
            v0 = nv0
            i0 = ni0
            c1 = x > v1
            nv1 = x if c1 else v1
            ni1 = idx if c1 else i1
            x = v1 if c1 else x
            idx = i1 if c1 else idx
            v1 = nv1
            i1 = ni1
            c2 = x > v2
            nv2 = x if c2 else v2
            ni2 = idx if c2 else i2
            x = v2 if c2 else x
            idx = i2 if c2 else idx
            v2 = nv2
            i2 = ni2
            c3 = x > v3
            nv3 = x if c3 else v3
            ni3 = idx if c3 else i3
            x = v3 if c3 else x
            idx = i3 if c3 else idx
            v3 = nv3
            i3 = ni3
            c4 = x > v4
            nv4 = x if c4 else v4
            ni4 = idx if c4 else i4
            x = v4 if c4 else x
            idx = i4 if c4 else idx
            v4 = nv4
            i4 = ni4
            c5 = x > v5
            nv5 = x if c5 else v5
            ni5 = idx if c5 else i5
            x = v5 if c5 else x
            idx = i5 if c5 else idx
            v5 = nv5
            i5 = ni5
            c6 = x > v6
            nv6 = x if c6 else v6
            ni6 = idx if c6 else i6
            x = v6 if c6 else x
            idx = i6 if c6 else idx
            v6 = nv6
            i6 = ni6
            c7 = x > v7
            v7 = x if c7 else v7
            i7 = idx if c7 else i7
        values[row, 0] = v0
        values[row, 1] = v1
        values[row, 2] = v2
        values[row, 3] = v3
        values[row, 4] = v4
        values[row, 5] = v5
        values[row, 6] = v6
        values[row, 7] = v7
        indices[row, 0] = i0
        indices[row, 1] = i1
        indices[row, 2] = i2
        indices[row, 3] = i3
        indices[row, 4] = i4
        indices[row, 5] = i5
        indices[row, 6] = i6
        indices[row, 7] = i7


@I.kernel
def radix_pass_rows(
    keys: I.In[I.i32, ("B", "N")],
    values: I.In[I.i32, ("B", "N")],
    hist: I.InOut[I.i32, ("B", 256)],
    cursors: I.InOut[I.i32, ("B", 256)],
    offsets: I.Out[I.i32, ("B", 257)],
    out_keys: I.Out[I.i32, ("B", "N")],
    out_values: I.Out[I.i32, ("B", "N")],
    divisor: I.i32,
):
    for row in I.parallel(keys.dim(0)):
        for b in I.ordered(hist.dim(1)):
            hist[row, b] = I.i32(0)
        for i in I.ordered(keys.dim(1)):
            digit = (keys[row, i] // divisor) % I.i32(256)
            b = I.cast(digit, I.index)
            hist[row, b] = hist[row, b] + I.i32(1)
        prefix = I.i32(0)
        for b in I.ordered(hist.dim(1)):
            cnt = hist[row, b]
            offsets[row, b] = prefix
            cursors[row, b] = prefix
            prefix = prefix + cnt
        offsets[row, 256] = prefix
        for i in I.ordered(keys.dim(1)):
            k = keys[row, i]
            v = values[row, i]
            digit = (k // divisor) % I.i32(256)
            b = I.cast(digit, I.index)
            dst = cursors[row, b]
            cursors[row, b] = dst + I.i32(1)
            pos = I.cast(dst, I.index)
            out_keys[row, pos] = k
            out_values[row, pos] = v


@I.program
def radix_pass(keys, values, divisor):
    hist = I.workspace(I.i32, (keys.dim(0), 256))
    cursors = I.workspace(I.i32, (keys.dim(0), 256))
    offsets = I.output(I.i32, (keys.dim(0), 257))
    out_keys = I.output(I.i32, (keys.dim(0), keys.dim(1)))
    out_values = I.output(I.i32, (keys.dim(0), keys.dim(1)))
    I.fill(hist, 0)
    I.fill(cursors, 0)
    radix_pass_rows(
        keys, values, hist, cursors, offsets, out_keys, out_values, divisor
    )
    return out_keys, out_values, offsets
