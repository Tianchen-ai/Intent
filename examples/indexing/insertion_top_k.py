"""Stable descending top-k by ordered insertion into private state."""
import intentdsl as I


@I.kernel
def insertion_top_k(scores: I.In[I.f32, ("B","N")],
                    values: I.Out[I.f32, ("B","K")],
                    indices: I.Out[I.index, ("B","K")]):
    rows, n = scores.shape
    k = values.dim(1)
    for row in I.parallel(rows):
        best = I.buffer((k,), I.f32, init=-I.inf)
        order = I.buffer((k,), I.index, init=-1)
        for i in range(n):
            candidate = scores[row,i]
            index = i
            for pos in range(k):
                previous = best[pos]
                previous_index = order[pos]
                if (index >= 0) & ((previous_index < 0) | (candidate > previous)
                                   | ((candidate == previous) & (index < previous_index))):
                    best[pos] = candidate
                    order[pos] = index
                    candidate = previous
                    index = previous_index
        for pos in range(k):
            values[row,pos] = best[pos]
            indices[row,pos] = order[pos]
