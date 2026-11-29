"""Quantized projection and block-scaled matrix multiplication author programs."""

import intentdsl as I


@I.kernel
def q6k_gemv(
    records: I.In[I.u8, ("N", "G", 210)],
    x: I.In[I.f32, ("G", 256)],
    out: I.Out[I.f32, ("N",)],
):
    packed = I.quantize_q8k(x[:, :])
    out[:] = I.quant_contract(records[:, :, :], packed, format="q6_k", acc=I.f32)


@I.kernel
def mxfp4_gemm(
    a: I.In[I.u8, ("M", "G", 16)],
    sa: I.In[I.u8, ("M", "G")],
    b: I.In[I.u8, ("G", 16, "N")],
    sb: I.In[I.u8, ("G", "N")],
    out: I.Out[I.f32, ("M", "N")],
):
    out[:, :] = I.quant_contract(
        a[:, :, :],
        sa[:, :],
        b[:, :, :],
        I.transpose(sb[:, :], (1, 0)),
        format="mxfp4",
        acc=I.f32,
    )


@I.kernel
def awq_int4_gemm(
    x: I.In[I.f16, ("M", "K")],
    qweight: I.In[I.i32, ("K", "NP")],
    scales: I.In[I.f16, ("G", "N")],
    qzeros: I.In[I.i32, ("G", "NP")],
    out: I.Out[I.f16, ("M", "N")],
):
    acc = I.quant_contract(
        x[:, :], qweight[:, :], scales[:, :], qzeros[:, :], format="awq_int4", acc=I.f32
    )
    out[:, :] = I.cast(acc, I.f16)
