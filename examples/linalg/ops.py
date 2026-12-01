"""Dense matrix contractions, batched/ragged GEMMs, triangular solves, and convolutions."""

import intentdsl as I


@I.kernel
def mamba_chunk_state(basis:I.In[I.bf16,("B","L","G","N")],
                      x:I.In[I.bf16,("B","L","H","P")],
                      dt:I.In[I.f32,("B","H","C","S")],
                      decay:I.In[I.f32,("B","H","C","S")],
                      state:I.Out[I.f32,("B","C","H","P","N")]):
    state[:,:,:,:,:] = I.window_contract(
        x[:,:,:,:],basis[:,:,:,:],dt[:,:,:,:],decay[:,:,:,:],
        head_group=4,acc=I.f32,
        rhs=lambda basis, step, current, last: I.cast(
            I.cast(basis,I.f32)*(I.exp(I.minimum(last-current,I.f32(0)))*step), I.bf16))


@I.kernel
def gemm(lhs: I.In[I.f16, ("M","K")], rhs: I.In[I.f16, ("K","N")],
         out: I.Out[I.f16, ("M","N")]):
    result = I.contract(lhs[:,:], rhs[:,:], axes=((1,), (0,)), acc=I.f32)
    out[:,:] = I.cast(result, I.f16)


@I.kernel
def batched_gemm(lhs: I.In[I.bf16, ("B","M","K")], rhs: I.In[I.bf16, ("B","K","N")],
                 out: I.Out[I.bf16, ("B","M","N")]):
    total = I.contract(lhs[:,:,:], rhs[:,:,:], axes=((2,), (1,)), batch=((0,), (0,)), acc=I.f32)
    out[:,:,:] = I.cast(total, I.bf16)


@I.kernel
def batched_gemm_subnormal_ftz(lhs: I.In[I.bf16, ("B","M","K")], rhs: I.In[I.bf16, ("B","K","N")],
                               out: I.Out[I.bf16, ("B","M","N")]):
    total = I.contract(lhs[:,:,:], rhs[:,:,:], axes=((2,), (1,)), batch=((0,), (0,)), acc=I.f32,
                       allow_subnormal_ftz=True)
    out[:,:,:] = I.cast(total, I.bf16)


@I.kernel
def ragged_gemm(tokens: I.In[I.f16, ("T","K")], ends: I.In[I.i32, ("E1",)],
                banks: I.In[I.f16, ("E","K","N")], out: I.Out[I.f16, ("T","N")]):
    total = I.contract(tokens[:,:], banks[:,:,:], axes=((1,), (1,)), batch=((), (0,)),
                       offsets=ends[:], acc=I.f32)
    out[:,:] = I.cast(total, I.f16)


@I.kernel
def qkv_projection(x: I.In[I.f16, ("M","K")], weights: I.In[I.f16, ("P","K","N")],
                   out: I.Out[I.f16, ("P","M","N")]):
    total = I.contract(x[:,:], weights[:,:,:], axes=((1,), (1,)), batch=((), (0,)), acc=I.f32)
    out[:,:,:] = I.cast(total, I.f16)


@I.kernel
def expert_projection(x: I.In[I.bf16, ("T","K")], offsets: I.In[I.i32, ("E1",)],
                      routes: I.In[I.i32, ("R",)], weights: I.In[I.bf16, ("E","N","K")],
                      out: I.Out[I.bf16, ("T",2,"N")]):
    total = I.contract(x[:,:], weights[:,:,:], axes=((1,), (2,)), batch=((), (0,)),
                       offsets=offsets[:], routes=routes[:], acc=I.f32)
    out[:,:,:] = I.cast(total, I.bf16)


@I.kernel
def gemm_nt(
    lhs: I.In[I.f16, ("M", "K")],
    rhs: I.In[I.f16, ("N", "K")],
    out: I.Out[I.f16, ("M", "N")],
):
    total = I.contract(lhs[:, :], rhs[:, :], axes=((1,), (1,)), acc=I.f32)
    out[:, :] = I.cast(total, I.f16)


@I.kernel
def triangular_solve_copy(
    rhs: I.In[I.f32, ("B", "N", "K")],
    x: I.Out[I.f32, ("B", "N", "K")],
):
    for b, r in I.parallel((rhs.dim(0), rhs.dim(1))):
        k = I.domain(0, rhs.dim(2))
        x[b, r, k] = rhs[b, r, k]


@I.kernel
def triangular_solve_inplace(
    l: I.In[I.f32, ("B", "N", "N")],
    x: I.InOut[I.f32, ("B", "N", "K")],
):
    for b in I.parallel(x.dim(0)):
        for col in I.parallel(x.dim(2)):
            # Row axis r has a true forward-substitution RAW recurrence;
            # inner column dot product over 0..r-1 is reassociable (LAPACK/cuSOLVER trsm).
            for r in I.ordered(x.dim(1)):
                dot = I.f32(0)
                for c in I.fold(r):
                    dot = dot + l[b, r, c] * x[b, c, col]
                x[b, r, col] = (x[b, r, col] - dot) / l[b, r, r]


@I.program
def triangular_solve(l, rhs):
    x = I.output(I.f32, (rhs.dim(0), rhs.dim(1), rhs.dim(2)))
    triangular_solve_copy(rhs, x)
    triangular_solve_inplace(l, x)
    return x


@I.kernel
def depthwise_conv2d(
    x: I.In[I.f32, ("B", "C", "H", "W")],
    weight: I.In[I.f32, ("C", 3, 3)],
    bias: I.In[I.f32, ("C",)],
    out: I.Out[I.f32, ("B", "C", "H", "W")],
):
    for b in I.parallel(out.dim(0)):
        for c in I.parallel(out.dim(1)):
            for oh in I.parallel(out.dim(2)):
                for ow in I.parallel(out.dim(3)):
                    h_lim = x.dim(2)
                    w_lim = x.dim(3)
                    acc = I.f32(0)
                    for k in I.fold(9):
                        kh = k // 3
                        kw = k % 3
                        ih1 = oh + kh
                        iw1 = ow + kw
                        in_h = 1 if ih1 >= 1 else 0
                        in_h2 = in_h if ih1 <= h_lim else 0
                        in_w = in_h2 if iw1 >= 1 else 0
                        valid = in_w if iw1 <= w_lim else 0
                        sample = (
                            x[b, c, ih1 - 1, iw1 - 1]
                            if valid == 1
                            else I.f32(0)
                        )
                        acc = acc + sample * weight[c, kh, kw]
                    out[b, c, oh, ow] = acc + bias[c]
