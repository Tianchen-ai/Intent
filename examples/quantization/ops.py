"""Quantized GEMM and GEMV operators (INT8, FP8, Q4, Q6_K, MXFP4, AWQ INT4)."""

import intentdsl as I


@I.kernel
def int8_gemm(
    lhs: I.In[I.i8, ("M", "K")],
    rhs: I.In[I.i8, ("K", "N")],
    bias: I.In[I.i32, ("N",)],
    out: I.Out[I.i32, ("M", "N")],
):
    partial = I.contract(lhs[:, :], rhs[:, :], axes=((1,), (0,)), acc=I.i32)
    out[:, :] = partial + bias[:]


@I.fn
def _half_at(records, n, g, offset):
    lo = I.cast(records[n, g, offset], I.u16)
    hi = I.cast(records[n, g, offset + 1], I.u16)
    return I.cast(I.bitcast(lo | (hi << 8), I.f16), I.f32)


@I.fn
def _q8_fields(row):
    # GGML chooses the signed element with greatest magnitude; ties keep the first position.
    magnitude, pos = I.arg_reduce.max(I.abs(row), axis=0)
    inv = I.f32(-127) / row[pos] if magnitude > 0 else I.f32(0)
    scale = I.f32(1) / inv if magnitude > 0 else I.f32(0)
    codes = I.cast(I.minimum(I.maximum(I.rint(row * inv), -128), 127), I.i32)
    return codes, scale


@I.fn
def _q4_dot(records, n, g, x):
    codes, scale = _q8_fields(x)
    j = I.indices(I.domain(0, x.dim(0)))
    group = j // 32
    low = I.cast(I.gather(records, (n, g, 4 + group % 4), True, I.u8(0)), I.i32)
    high = I.cast(I.gather(records, (n, g, 8 + group % 4), True, I.u8(0)), I.i32)
    extra = I.cast(I.gather(records, (n, g, 12 + group % 4), True, I.u8(0)), I.i32)
    sc = I.select(group < 4, low & 63, ((low >> 6) << 4) | (extra & 15))
    mn = I.select(group < 4, high & 63, ((high >> 6) << 4) | (extra >> 4))
    packed = I.cast(I.gather(records, (n, g, 16 + 32 * (j // 64) + j % 32), True, I.u8(0)), I.i32)
    weight = (packed >> I.cast(((j // 32) % 2) * 4, I.i32)) & 15
    positive = _half_at(records, n, g, 0) * I.cast(I.sum(sc * weight * codes, axis=0), I.f32)
    negative = _half_at(records, n, g, 2) * I.cast(I.sum(mn * codes, axis=0), I.f32)
    return scale * (positive - negative)


@I.fn
def _q6_dot(records, n, g, x):
    codes, scale = _q8_fields(x)
    j = I.indices(I.domain(0, x.dim(0)))
    half = j // 128
    quad = (j % 128) // 32
    lane = j % 32
    lo = I.cast(I.gather(records, (n, g, half * 64 + (quad % 2) * 32 + lane), True, I.u8(0)), I.i32)
    hi = I.cast(I.gather(records, (n, g, 128 + half * 32 + lane), True, I.u8(0)), I.i32)
    l = (lo >> I.cast(4 * (quad // 2), I.i32)) & 15
    h = (hi >> I.cast(2 * quad, I.i32)) & 3
    subscale = I.bitcast(I.gather(records, (n, g, 192 + j // 16), True, I.u8(0)), I.i8)
    total = I.sum(((l | (h << 4)) - 32) * codes * I.cast(subscale, I.i32), axis=0)
    return (_half_at(records, n, g, 208) * scale) * I.cast(total, I.f32)


@I.kernel(fast_math=False)
def q4_projection(
    records: I.In[I.u8, ("N", "G", 144)], x: I.In[I.f32, ("G", 256)], out: I.Out[I.f32, ("N",)]
):
    for n in I.parallel(records.dim(0)):
        partial = I.buffer((x.dim(0),), I.f32)
        for g in I.parallel(x.dim(0)):
            partial[g] = _q4_dot(records, n, g, x[g, :])
        out[n] = I.sum(partial[:], axis=0)


@I.kernel
def fp8_gemm(
    a: I.In[I.f8e4m3fn, ("M", "G", "Width")],
    sa: I.In[I.u8, ("M", "G")],
    b: I.In[I.f8e4m3fn, ("G", "Width", "N")],
    sb: I.In[I.u8, ("G", "N")],
    out: I.Out[I.f32, ("M", "N")],
    group_size: I.Constexpr[I.index] = 32,
):
    out[:, :] = I.scaled_contract(
        a[:, :, :],
        sa[:, :],
        b[:, :, :],
        I.transpose(sb[:, :], (1, 0)),
        lhs_format=I.e4m3,
        rhs_format=I.e4m3,
        lhs_group_size=group_size,
        rhs_group_size=group_size,
        acc_dtype=I.f32,
    )


@I.kernel(fast_math=False)
def q6k_gemv(
    records: I.In[I.u8, ("N", "G", 210)],
    x: I.In[I.f32, ("G", 256)],
    out: I.Out[I.f32, ("N",)],
):
    for n in I.parallel(records.dim(0)):
        partial = I.buffer((x.dim(0),), I.f32)
        for g in I.parallel(x.dim(0)):
            partial[g] = _q6_dot(records, n, g, x[g, :])
        out[n] = I.sum(partial[:], axis=0)


@I.kernel
def mxfp4_gemm(
    a: I.In[I.u8, ("M", "G", "Carrier")],
    sa: I.In[I.u8, ("M", "G")],
    b: I.In[I.u8, ("G", "Carrier", "N")],
    sb: I.In[I.u8, ("G", "N")],
    out: I.Out[I.f32, ("M", "N")],
    group_size: I.Constexpr[I.index] = 32,
):
    out[:, :] = I.scaled_contract(
        a[:, :, :],
        sa[:, :],
        b[:, :, :],
        I.transpose(sb[:, :], (1, 0)),
        lhs_format=I.e2m1,
        rhs_format=I.e2m1,
        lhs_group_size=group_size,
        rhs_group_size=group_size,
        acc_dtype=I.f32,
    )


@I.fn
def _nibble(words, shift):
    return (words >> I.cast(shift, I.i32)) & 15


@I.kernel
def awq_int4_gemm(
    x: I.In[I.f16, ("M", "K")],
    qweight: I.In[I.i32, ("K", "NP")],
    scales: I.In[I.f16, ("G", "N")],
    qzeros: I.In[I.i32, ("G", "NP")],
    out: I.Out[I.f16, ("M", "N")],
):
    I.require((scales.dim(0) > 0) and (x.dim(1) % scales.dim(0) == 0))
    I.require(scales.dim(1) == 8 * qweight.dim(1))
    group_size = x.dim(1) // scales.dim(0)
    k = I.indices(I.domain(0, x.dim(1)))[:, None]
    n = I.indices(I.domain(0, out.dim(1)))[None, :]
    lane = n % 8
    shift = (lane % 2) * 16 + (lane // 2) * 4
    weights = _nibble(I.gather(qweight, (k, n // 8), True, I.i32(0)), shift)
    zeros = _nibble(I.gather(qzeros, (k // group_size, n // 8), True, I.i32(0)), shift)
    sc = I.gather(scales, (k // group_size, n), True, I.f16(0))
    rhs = I.cast(I.cast(weights - zeros, I.f32) * I.cast(sc, I.f32), I.f16)
    out[:, :] = I.cast(I.matmul(x[:, :], rhs, acc=I.f32), I.f16)


@I.kernel
def gptq_int4_gemm(
    x: I.In[I.f16, ("M", "K")],
    qweight: I.In[I.i32, ("KP", "N")],
    scales: I.In[I.f16, ("G", "N")],
    qzeros: I.In[I.i32, ("G", "NP")],
    groups: I.In[I.i32, ("K",)],
    out: I.Out[I.f16, ("M", "N")],
):
    I.require((x.dim(1) == 8 * qweight.dim(0)) & (scales.dim(1) == 8 * qzeros.dim(1)))
    # GPTQ v1 packs weights along K and stores (zero point - 1) along N.
    k = I.indices(I.domain(0, x.dim(1)))[:, None]
    n = I.indices(I.domain(0, out.dim(1)))[None, :]
    g = groups[:, None]
    w = _nibble(I.gather(qweight, (k // 8, n), True, I.i32(0)), (k % 8) * 4)
    z = _nibble(I.gather(qzeros, (g, n // 8), True, I.i32(0)), (n % 8) * 4) + 1
    sc = I.gather(scales, (g, n), True, I.f16(0))
    rhs = I.cast(I.cast(w - z, I.f32) * I.cast(sc, I.f32), I.f16)
    out[:, :] = I.cast(I.matmul(x[:, :], rhs, acc=I.f32), I.f16)
