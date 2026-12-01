"""Reductions, normalizations, fused losses, and normalization backward passes."""

import intentdsl as I


@I.fn
def _panel_sum(panel):
    return I.sum(panel, axis=1, acc=I.f32)


@I.fn
def _panel_peak(panel):
    return I.reduce(panel, axis=1, combine=I.max_num, init=I.neg_inf(I.f32))


@I.fn
def _row_sum(v):
    return I.region_fold(v, axis=1, summarize=_panel_sum, combine=I.add,
                         identity=I.zeros((v.dim(0),), dtype=I.f32))


@I.fn
def _row_peak(v):
    return I.region_fold(v, axis=1, summarize=_panel_peak, combine=I.max_num,
                         identity=I.full((v.dim(0),), I.neg_inf(I.f32), dtype=I.f32))


@I.kernel
def softmax(x: I.In[I.f16, ("M", "N")], out: I.Out[I.f16, ("M", "N")]):
    v = I.cast(x[:, :], I.f32)
    m = _row_peak(v)
    w = I.exp(v - m[:, None])
    out[:, :] = I.cast(w / I.sum(w, axis=1, acc=I.f32)[:, None], I.f16)


@I.kernel
def softmax_f32(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M", "N")]):
    v = x[:, :]
    m = _row_peak(v)
    w = I.exp(v - m[:, None])
    out[:, :] = w / I.sum(w, axis=1, acc=I.f32)[:, None]


@I.kernel
def softmax_approximate_div(x: I.In[I.f16, ("M", "N")], out: I.Out[I.f16, ("M", "N")]):
    v = I.cast(x[:, :], I.f32)
    m = _row_peak(v)
    w = I.exp(v - m[:, None])
    out[:, :] = I.cast(I.fdiv(w, I.sum(w, axis=1, acc=I.f32)[:, None], approximate=True), I.f16)


@I.kernel
def softmax_f32_approximate_div(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M", "N")]):
    v = x[:, :]
    m = _row_peak(v)
    w = I.exp(v - m[:, None])
    out[:, :] = I.fdiv(w, I.sum(w, axis=1, acc=I.f32)[:, None], approximate=True)


@I.kernel
def rms_norm(
    x: I.In[I.f32, ("M", "N")],
    gain: I.In[I.f32, ("N",)],
    out: I.Out[I.f32, ("M", "N")],
    inv_c: I.f32,
    eps: I.f32,
):
    u = x[:, :]
    s = _row_sum(u * u)
    out[:, :] = (u * I.rsqrt(s * inv_c + eps)[:, None]) * gain[:]


@I.kernel
def layer_norm(
    x: I.In[I.f32, ("R", "C")],
    gain: I.In[I.f32, ("C",)],
    offset: I.In[I.f32, ("C",)],
    out: I.Out[I.f32, ("R", "C")],
    inv_width: I.f32,
    epsilon: I.f32,
):
    v = x[:, :]
    mean = _row_sum(v) * inv_width
    second = I.sum(v * v, axis=1, acc=I.f32) * inv_width
    variance = second - mean * mean
    out[:, :] = (v - mean[:, None]) * I.rsqrt(variance + epsilon)[:, None] * gain[:] + offset[:]


@I.kernel
def fused_add_rms_norm(
    x: I.In[I.bf16, ("R", "C")],
    residual: I.In[I.bf16, ("R", "C")],
    weight: I.In[I.bf16, ("C",)],
    out: I.Out[I.bf16, ("R", "C")],
    residual_out: I.Out[I.bf16, ("R", "C")],
    inv_width: I.f32,
    epsilon: I.f32,
    offset: I.f32,
):
    for row in I.parallel(x.dim(0)):
        rounded = I.cast(I.cast(x[row, :], I.f32) + I.cast(residual[row, :], I.f32), I.bf16)
        v = I.cast(rounded, I.f32)
        scale = I.rsqrt(I.sum(v * v, axis=0, acc=I.f32) * inv_width + epsilon)
        gain = I.cast(weight[:], I.f32) + offset
        out[row, :] = I.cast(v * scale * gain, I.bf16)
        residual_out[row, :] = rounded


@I.fn
def _merge_moments(a, b):
    n = a.count + b.count
    delta = b.mean - a.mean
    fraction = I.cast(b.count, I.f32) / I.cast(I.maximum(n, 1), I.f32)
    shift = delta * fraction
    mean = I.select(a.count == 0, b.mean, I.select(b.count == 0, a.mean, a.mean + shift))
    spread = I.select(
        a.count == 0,
        b.m2,
        I.select(b.count == 0, a.m2, a.m2 + b.m2 + delta * I.cast(a.count, I.f32) * shift),
    )
    return I.record(count=n, mean=mean, m2=spread)


@I.fn
def _moments(samples):
    rows = I.record(
        count=I.full(samples.shape, 1, dtype=I.i32),
        mean=samples,
        m2=I.zeros(samples.shape, dtype=I.f32),
    )
    identity = I.record(count=I.i32(0), mean=I.f32(0), m2=I.f32(0))
    state = I.reduce(rows, axis=0, combine=_merge_moments, init=identity)
    return state.count, state.mean, state.m2


@I.kernel
def batch_norm_training(
    x: I.In[I.f16, ("B", "C", "S")],
    weight: I.In[I.f32, ("C",)],
    bias: I.In[I.f32, ("C",)],
    moving_mean: I.InOut[I.f32, ("C",)],
    moving_var: I.InOut[I.f32, ("C",)],
    y: I.Out[I.f16, ("B", "C", "S")],
    mean: I.Out[I.f32, ("C",)],
    inv_std: I.Out[I.f32, ("C",)],
    epsilon: I.f32,
    momentum: I.f32,
):
    for ch in I.parallel(x.dim(1)):
        samples = I.cast(x[:, ch, :], I.f32)
        count, center, spread = _moments(I.reshape(samples, (x.dim(0) * x.dim(2),)))
        n = I.cast(count, I.f32)
        variance = spread / n
        inv = I.rsqrt(variance + epsilon)
        previous_mean = moving_mean[ch]
        previous_var = moving_var[ch]
        gain = weight[ch]
        offset = bias[ch]
        one = I.cast(1.0, I.f32)
        moving_mean[ch] = (one - momentum) * previous_mean + momentum * center
        moving_var[ch] = (one - momentum) * previous_var + momentum * variance * n / (n - one)
        y[:, ch, :] = I.cast((samples - center) * inv * gain + offset, I.f16)
        mean[ch] = center
        inv_std[ch] = inv


@I.program
def batch_norm(x, weight, bias, moving_mean, moving_var, epsilon, momentum):
    y = I.output(I.f16, (x.dim(0), x.dim(1), x.dim(2)))
    mean = I.output(I.f32, (x.dim(1),))
    inv = I.output(I.f32, (x.dim(1),))
    batch_norm_training(x, weight, bias, moving_mean, moving_var, y, mean, inv, epsilon, momentum)
    return y, mean, inv, moving_mean, moving_var


@I.kernel
def merge_affine_gradients(
    weight_partials: I.In[I.bf16, ("P", "F")],
    bias_partials: I.In[I.bf16, ("P", "F")],
    dw: I.Out[I.f32, ("F",)],
    db: I.Out[I.f32, ("F",)],
):
    for feature in I.parallel(weight_partials.dim(1)):
        weight_terms = I.cast(weight_partials[:, feature], I.f32)
        bias_terms = I.cast(bias_partials[:, feature], I.f32)
        dw[feature] = I.sum(weight_terms, axis=0, acc=I.f32)
        db[feature] = I.sum(bias_terms, axis=0, acc=I.f32)


@I.kernel
def layer_gradient_rows(
    x: I.In[I.bf16, ("R", "N")],
    dy: I.In[I.bf16, ("R", "N")],
    gain: I.In[I.bf16, ("N",)],
    mean: I.In[I.f32, ("R",)],
    inv: I.In[I.f32, ("R",)],
    dx: I.Out[I.bf16, ("R", "N")],
    wp: I.InOut[I.bf16, ("Buckets", "N")],
    bp: I.InOut[I.bf16, ("Buckets", "N")],
    inverse_width: I.f32,
):
    for bucket in I.parallel(wp.dim(0)):
        col = I.domain(0, x.dim(1))
        weight_sum = wp[bucket, col]
        bias_sum = bp[bucket, col]
        weight = I.cast(gain[col], I.f32)
        for r in I.ordered(bucket, x.dim(0), wp.dim(0)):
            value = I.cast(x[r, col], I.f32)
            grad = I.cast(dy[r, col], I.f32)
            rs = inv[r]
            normalized = (value - mean[r]) * rs
            weighted = weight * grad
            center = I.sum(weighted, axis=0, acc=I.f32) * inverse_width
            projection = I.sum(normalized * weighted, axis=0, acc=I.f32) * inverse_width
            dx[r, col] = I.cast((weighted - center - normalized * projection) * rs, I.bf16)
            weight_term = I.cast(grad * normalized, I.bf16)
            weight_sum = I.cast(I.cast(weight_sum, I.f32) + I.cast(weight_term, I.f32), I.bf16)
            bias_sum = I.cast(I.cast(bias_sum, I.f32) + grad, I.bf16)
        wp[bucket, col] = weight_sum
        bp[bucket, col] = bias_sum


@I.program
def layer_norm_backward(x, dy, gain, mean, inv, inverse_width, buckets: I.Constexpr[I.index] = 128):
    dx = I.output(I.bf16, (x.dim(0), x.dim(1)))
    wp = I.workspace(I.bf16, (buckets, x.dim(1)))
    bp = I.workspace(I.bf16, (buckets, x.dim(1)))
    dw = I.output(I.f32, (x.dim(1),))
    db = I.output(I.f32, (x.dim(1),))
    I.fill(wp, 0)
    I.fill(bp, 0)
    layer_gradient_rows(x, dy, gain, mean, inv, dx, wp, bp, inverse_width)
    merge_affine_gradients(wp, bp, dw, db)
    return dx, dw, db


@I.kernel
def group_input_gradient(
    x: I.In[I.f16, ("B", "C", "S")],
    dy: I.In[I.f16, ("B", "C", "S")],
    gain: I.In[I.f16, ("C",)],
    mean: I.In[I.f16, ("B", "G")],
    inv: I.In[I.f16, ("B", "G")],
    dx: I.Out[I.f16, ("B", "C", "S")],
    inv_count: I.f32,
):
    width = x.dim(1) // mean.dim(1)
    for b in I.parallel(x.dim(0)):
        for g in I.parallel(mean.dim(1)):
            lo = g * width
            hi = lo + width
            z = (I.cast(x[b, lo:hi, :], I.f32) - I.cast(mean[b, g], I.f32)) * I.cast(
                inv[b, g], I.f32
            )
            grad = I.cast(dy[b, lo:hi, :], I.f32) * I.cast(gain[lo:hi, None], I.f32)
            a = I.sum(I.sum(grad, axis=1), axis=0) * inv_count
            bproj = I.sum(I.sum(z * grad, axis=1), axis=0) * inv_count
            dx[b, lo:hi, :] = I.cast((grad - a - z * bproj) * I.cast(inv[b, g], I.f32), I.f16)


@I.kernel
def group_affine_gradient(
    x: I.In[I.f16, ("B", "C", "S")],
    dy: I.In[I.f16, ("B", "C", "S")],
    mean: I.In[I.f16, ("B", "G")],
    inv: I.In[I.f16, ("B", "G")],
    dw: I.Out[I.f16, ("C",)],
    db: I.Out[I.f16, ("C",)],
):
    width = x.dim(1) // mean.dim(1)
    for c in I.parallel(x.dim(1)):
        g = c // width
        z = (I.cast(x[:, c, :], I.f32) - I.cast(mean[:, g, None], I.f32)) * I.cast(
            inv[:, g, None], I.f32
        )
        grad = I.cast(dy[:, c, :], I.f32)
        dw[c] = I.cast(I.sum(I.sum(z * grad, axis=1), axis=0), I.f16)
        db[c] = I.cast(I.sum(I.sum(grad, axis=1), axis=0), I.f16)


@I.program
def group_norm_backward(x, dy, gain, mean, inv, inv_count):
    dx = I.output(I.f16, (x.dim(0), x.dim(1), x.dim(2)))
    dw = I.output(I.f16, (x.dim(1),))
    db = I.output(I.f16, (x.dim(1),))
    group_input_gradient(x, dy, gain, mean, inv, dx, inv_count)
    group_affine_gradient(x, dy, mean, inv, dw, db)
    return dx, dw, db


@I.kernel
def dropout_norm_forward(
    x: I.In[I.bf16, ("M", "N")],
    residual: I.In[I.bf16, ("M", "N")],
    gain: I.In[I.bf16, ("N",)],
    normalized: I.Out[I.bf16, ("M", "N")],
    summed: I.Out[I.bf16, ("M", "N")],
    seed: I.u64,
    keep: I.f32,
    scale: I.f32,
    inv_n: I.f32,
    eps: I.f32,
    bias: I.f32,
):
    for row in I.parallel(x.dim(0)):
        uniform = I.uniform(seed, I.cast(row * x.dim(1) + I.indices(I.domain(0, x.dim(1))), I.u64))
        active = I.cast(keep > uniform, I.f32)
        value = I.cast(
            I.cast(x[row, :], I.f32) * active * scale + I.cast(residual[row, :], I.f32),
            I.bf16,
        )
        z = I.cast(value, I.f32)
        inv = I.rsqrt(I.sum(z * z, axis=0, acc=I.f32) * inv_n + eps)
        y = I.cast(z * inv * (I.cast(gain[:], I.f32) + bias), I.bf16)
        normalized[row, :] = y
        summed[row, :] = value


@I.kernel
def dropout_norm_backward(
    x: I.In[I.bf16, ("M", "N")],
    residual: I.In[I.bf16, ("M", "N")],
    gain: I.In[I.bf16, ("N",)],
    dy: I.In[I.bf16, ("M", "N")],
    carry: I.In[I.bf16, ("M", "N")],
    dx: I.Out[I.bf16, ("M", "N")],
    dr: I.Out[I.bf16, ("M", "N")],
    seed: I.u64,
    keep: I.f32,
    scale: I.f32,
    inv_n: I.f32,
    eps: I.f32,
    bias: I.f32,
):
    for row in I.parallel(x.dim(0)):
        uniform = I.uniform(seed, I.cast(row * x.dim(1) + I.indices(I.domain(0, x.dim(1))), I.u64))
        active = I.cast(keep > uniform, I.f32)
        rounded = I.cast(
            I.cast(x[row, :], I.f32) * active * scale + I.cast(residual[row, :], I.f32),
            I.bf16,
        )
        z = I.cast(rounded, I.f32)
        wdy = I.cast(dy[row, :], I.f32) * (I.cast(gain[:], I.f32) + bias)
        inv = I.rsqrt(I.sum(z * z, axis=0, acc=I.f32) * inv_n + eps)
        dot = I.sum(wdy * z, axis=0, acc=I.f32) * inv_n
        dz = wdy * inv - z * (inv * inv * inv) * dot + I.cast(carry[row, :], I.f32)
        dx[row, :] = I.cast(dz * active * scale, I.bf16)
        dr[row, :] = I.cast(dz, I.bf16)


@I.program
def dropout_residual_rms_norm(x, residual, gain, dy, carry, seed, keep, scale, inv_n, eps, bias):
    y = I.output(I.bf16, (x.dim(0), x.dim(1)))
    summed = I.output(I.bf16, (x.dim(0), x.dim(1)))
    dx = I.output(I.bf16, (x.dim(0), x.dim(1)))
    dr = I.output(I.bf16, (x.dim(0), x.dim(1)))
    dropout_norm_forward(x, residual, gain, y, summed, seed, keep, scale, inv_n, eps, bias)
    dropout_norm_backward(x, residual, gain, dy, carry, dx, dr, seed, keep, scale, inv_n, eps, bias)
    return y, summed, dx, dr


@I.kernel
def cross_entropy(
    logits: I.In[I.bf16, ("M", "V")],
    targets: I.In[I.i32, ("M",)],
    grad_loss: I.In[I.f32, ("M",)],
    loss: I.Out[I.f32, ("M",)],
    grad_logits: I.Out[I.bf16, ("M", "V")],
):
    for r in I.parallel(logits.dim(0)):
        v = I.cast(logits[r, :], I.f32)
        peak = I.reduce(v, axis=0, combine=I.max_num, init=-I.inf)
        mass = I.exp(v - peak)
        denom = I.sum(mass, axis=0)
        t = I.cast(targets[r], I.index)
        loss[r] = peak + I.log(denom) - v[t]
        cols = I.indices(I.domain(0, logits.dim(1)))
        grad_logits[r, :] = I.cast((mass / denom - I.cast(cols == t, I.f32)) * grad_loss[r], I.bf16)


@I.kernel
def log_softmax_kl(
    logits: I.In[I.f32, ("M", "V")],
    target: I.In[I.f32, ("M", "V")],
    log_probs: I.Out[I.f32, ("M", "V")],
    kl: I.Out[I.f32, ("M",)],
):
    for r in I.parallel(logits.dim(0)):
        v = logits[r, :]
        m = I.reduce(v, axis=0, combine=I.max_num, init=-I.inf)
        lp = v - (m + I.log(I.sum(I.exp(v - m), axis=0)))
        log_probs[r, :] = lp
        p = target[r, :]
        kl[r] = I.sum(I.select(p > 0, p * (I.log(p) - lp), I.f32(0)), axis=0)


@I.kernel
def layer_norm_welford(
    x: I.In[I.f32, ("R", "C")],
    gain: I.In[I.f32, ("C",)],
    offset: I.In[I.f32, ("C",)],
    out: I.Out[I.f32, ("R", "C")],
    epsilon: I.f32,
):
    for row in I.parallel(x.dim(0)):
        v = x[row, :]
        count, center, spread = _moments(v)
        variance = spread / I.cast(count, I.f32)
        out[row, :] = (v - center) * I.rsqrt(variance + epsilon) * gain[:] + offset[:]


@I.fn
def _norm_rotate(src, weight, cosine, sine, dst, inv_d, eps):
    half = cosine.dim(1)
    for b in I.parallel(src.dim(0)):
        for h in I.parallel(src.dim(1)):
            for t in I.parallel(src.dim(2)):
                u = I.cast(src[b, h, t, :], I.f32)
                n = u * I.rsqrt(I.sum(u * u, axis=0) * inv_d + eps) * I.cast(weight[:], I.f32)
                c = I.cast(cosine[t, :], I.f32)
                s = I.cast(sine[t, :], I.f32)
                dst[b, h, t, :half] = I.cast(n[:half] * c - n[half:] * s, I.bf16)
                dst[b, h, t, half:] = I.cast(n[half:] * c + n[:half] * s, I.bf16)


@I.kernel
def qk_norm_rope(
    q: I.In[I.bf16, ("B", "HQ", "S", "D")],
    k: I.In[I.bf16, ("B", "HK", "S", "D")],
    q_weight: I.In[I.bf16, ("D",)],
    k_weight: I.In[I.bf16, ("D",)],
    cos: I.In[I.bf16, ("S", "Half")],
    sin: I.In[I.bf16, ("S", "Half")],
    q_out: I.Out[I.bf16, ("B", "HQ", "S", "D")],
    k_out: I.Out[I.bf16, ("B", "HK", "S", "D")],
    inv_d: I.f32,
    eps: I.f32,
):
    _norm_rotate(q, q_weight, cos, sin, q_out, inv_d, eps)
    _norm_rotate(k, k_weight, cos, sin, k_out, inv_d, eps)


@I.kernel
def rms_norm_input_grad(
    x: I.In[I.bf16, ("M", "N")],
    dy: I.In[I.bf16, ("M", "N")],
    weight: I.In[I.bf16, ("N",)],
    dx: I.Out[I.bf16, ("M", "N")],
    rstd: I.Out[I.f32, ("M",)],
    inv_n: I.f32,
    eps: I.f32,
):
    for r in I.parallel(x.dim(0)):
        u = I.cast(x[r, :], I.f32)
        inv = I.rsqrt(I.sum(u * u, axis=0) * inv_n + eps)
        z = u * inv
        wdy = I.cast(dy[r, :], I.f32) * I.cast(weight[:], I.f32)
        dx[r, :] = I.cast((wdy - z * (I.sum(wdy * z, axis=0) * inv_n)) * inv, I.bf16)
        rstd[r] = inv


@I.kernel
def rms_norm_weight_grad(
    x: I.In[I.bf16, ("M", "N")],
    dy: I.In[I.bf16, ("M", "N")],
    rstd: I.In[I.f32, ("M",)],
    dw: I.Out[I.f32, ("N",)],
):
    dw[:] = I.sum(I.cast(dy[:, :], I.f32) * I.cast(x[:, :], I.f32) * rstd[:, None], axis=0)


@I.program
def rms_norm_backward(x, dy, weight, inv_n, eps):
    dx = I.output(I.bf16, (x.dim(0), x.dim(1)))
    rstd = I.workspace(I.f32, (x.dim(0),))
    dw = I.output(I.f32, (x.dim(1),))
    rms_norm_input_grad(x, dy, weight, dx, rstd, inv_n, eps)
    rms_norm_weight_grad(x, dy, rstd, dw)
    return dx, dw
