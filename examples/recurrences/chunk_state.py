"""Chunked Mamba state contributions for already chunked input views."""

import intentdsl as I


@I.kernel
def chunk_state(
    x: I.In[I.f32, ("C", "T", "P")],
    basis: I.In[I.f32, ("C", "T", "N")],
    delta: I.In[I.f32, ("C", "T")],
    prefix: I.In[I.f32, ("C", "T")],
    out: I.Out[I.f32, ("C", "P", "N")],
):
    chunks, steps = prefix.shape
    I.require(steps > 0)
    for c in I.parallel(chunks):
        decay = I.exp(prefix[c, steps - 1] - prefix[c, :]) * delta[c, :]
        panel = decay[:, None] * basis[c, :, :]
        out[c, :, :] = I.matmul(x[c, :, :], panel, transpose_lhs=True, acc=I.f32)
