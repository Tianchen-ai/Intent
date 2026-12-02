"""Stable routes grouped by expert, padded to multiples of a caller-supplied block size."""

import intentdsl as I


@I.kernel
def align_routes(
    ids: I.In[I.index, ("T",)],
    offsets: I.Out[I.index, ("E1",)],
    routes: I.Out[I.index, ("Capacity",)],
    block_size: I.index,
):
    n = ids.dim(0)
    experts = offsets.dim(0) - 1
    I.require((experts >= 0) & (block_size > 0))
    I.require(routes.dim(0) >= n + experts * (block_size - 1))
    keys = ids[:]
    counts = I.histogram(
        keys, I.index(1), size=experts, valid=(keys >= 0) & (keys < experts)
    )
    padded = I.ceildiv(counts, block_size) * block_size
    ends = I.cumsum(padded, axis=0)
    begin = ends - padded
    offsets[0] = I.index(0)
    offsets[1:] = ends
    for e in I.parallel(experts):
        cursor = begin[e]
        for i in range(n):
            if ids[i] == e:
                routes[cursor] = i
                cursor = cursor + 1
        for p in range(cursor, ends[e]):
            routes[p] = n
