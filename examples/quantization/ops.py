"""Quantized GEMM and GEMV operators (INT8, FP8, Q4, Q6_K, MXFP4, AWQ INT4)."""

import intentdsl as I


@I.kernel
def int8_gemm(lhs: I.In[I.i8, ("M","K")], rhs: I.In[I.i8, ("K","N")],
              bias: I.In[I.i32, ("N",)], out: I.Out[I.i32, ("M","N")]):
    partial = I.contract(lhs[:,:], rhs[:,:], axes=((1,), (0,)), acc=I.i32)
    out[:,:] = partial + bias[:]


@I.kernel
def q4_projection(records: I.In[I.u8, ("N","G",144)], x: I.In[I.f32, ("G",256)],
                  out: I.Out[I.f32, ("N",)]):
    packed = I.quantize_q8k(x[:,:])
    out[:] = I.q4k_dot(records[:,:,:], packed)


@I.kernel
def fp8_gemm(a: I.In[I.f8e4m3fn, ("M","G",32)], sa: I.In[I.u8, ("M","G")],
             b: I.In[I.f8e4m3fn, ("G",32,"N")], sb: I.In[I.u8, ("G","N")],
             out: I.Out[I.f32, ("M","N")]):
    out[:,:] = I.scaled_contract(a[:,:,:], sa[:,:], b[:,:,:], I.transpose(sb[:,:], (1,0)), acc=I.f32)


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
