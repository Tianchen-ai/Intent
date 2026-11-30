"""Normalization and loss reduction author programs."""

import intentdsl as I


@I.kernel(numerics="relaxed_normalization")
def cross_entropy(
    logits: I.In[I.bf16, ("M", "V")],
    targets: I.In[I.i32, ("M",)],
    grad_loss: I.In[I.f32, ("M",)],
    loss: I.Out[I.f32, ("M",)],
    grad_logits: I.Out[I.bf16, ("M", "V")],
):
    for row in I.parallel(logits.dim(0)):
        target = I.cast(targets[row], I.index)
        target_logit = I.cast(logits[row, target], I.f32)
        peak = -I.inf
        for col in I.fold(logits.dim(1)):
            peak = I.maximum_num(peak, I.cast(logits[row, col], I.f32))
        denom = I.f32(0)
        for col in I.fold(logits.dim(1)):
            denom = denom + I.exp(I.cast(logits[row, col], I.f32) - peak)
        loss[row] = peak + I.log(denom) - target_logit
        upstream = grad_loss[row]
        inv_denom = I.f32(1) / denom
        for col in I.ordered(logits.dim(1)):
            prob = I.exp(I.cast(logits[row, col], I.f32) - peak) * inv_denom
            diff = prob - I.f32(1) if col == target else prob
            grad_logits[row, col] = I.cast(diff * upstream, I.bf16)


@I.kernel
def log_softmax_kl(
    logits: I.In[I.f32, ("M", "V")],
    target: I.In[I.f32, ("M", "V")],
    log_probs: I.Out[I.f32, ("M", "V")],
    kl: I.Out[I.f32, ("M",)],
):
    for row in I.parallel(logits.dim(0)):
        peak = -I.inf
        for col in I.fold(logits.dim(1)):
            peak = I.maximum_num(peak, logits[row, col])
        denom = I.f32(0)
        for col in I.fold(logits.dim(1)):
            denom = denom + I.exp(logits[row, col] - peak)
        lse = peak + I.log(denom)
        log_probs[row, :] = logits[row, :] - lse
        total_kl = I.f32(0)
        for col in I.fold(logits.dim(1)):
            lp = logits[row, col] - lse
            p = target[row, col]
            term = p * (I.log(p) - lp) if p > I.f32(0) else I.f32(0)
            total_kl = total_kl + term
        kl[row] = total_kl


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
        count, center, spread = I.welford(v)
        variance = spread / I.cast(count, I.f32)
        out[row, :] = (v - center) * I.rsqrt(variance + epsilon) * gain[:] + offset[:]


@I.kernel
def qk_norm_rope(
    q: I.In[I.bf16, ("B", 32, "S", 128)],
    k: I.In[I.bf16, ("B", 8, "S", 128)],
    q_weight: I.In[I.bf16, (128,)],
    k_weight: I.In[I.bf16, (128,)],
    cos: I.In[I.bf16, ("S", 64)],
    sin: I.In[I.bf16, ("S", 64)],
    q_out: I.Out[I.bf16, ("B", 32, "S", 128)],
    k_out: I.Out[I.bf16, ("B", 8, "S", 128)],
    inv_d: I.f32,
    eps: I.f32,
):
    for b, s, g in I.parallel((q.dim(0), q.dim(2), 8)):
        j = I.domain(0, 64)
        c = I.cast(cos[s, j], I.f32)
        sn = I.cast(sin[s, j], I.f32)
        qw0 = I.cast(q_weight[j], I.f32)
        qw1 = I.cast(q_weight[j + 64], I.f32)
        kw0 = I.cast(k_weight[j], I.f32)
        kw1 = I.cast(k_weight[j + 64], I.f32)
        for h in I.static_range(4):
            q0 = I.cast(q[b, g * 4 + h, s, j], I.f32)
            q1 = I.cast(q[b, g * 4 + h, s, j + 64], I.f32)
            q_sq = I.sum(q0 * q0, axis=0, acc=I.f32) + I.sum(
                q1 * q1, axis=0, acc=I.f32
            )
            q_inv = I.rsqrt(q_sq * inv_d + eps)
            qn0 = q0 * q_inv * qw0
            qn1 = q1 * q_inv * qw1
            q_out[b, g * 4 + h, s, j] = I.cast(qn0 * c - qn1 * sn, I.bf16)
            q_out[b, g * 4 + h, s, j + 64] = I.cast(qn1 * c + qn0 * sn, I.bf16)
        k0 = I.cast(k[b, g, s, j], I.f32)
        k1 = I.cast(k[b, g, s, j + 64], I.f32)
        k_sq = I.sum(k0 * k0, axis=0, acc=I.f32) + I.sum(
            k1 * k1, axis=0, acc=I.f32
        )
        k_inv = I.rsqrt(k_sq * inv_d + eps)
        kn0 = k0 * k_inv * kw0
        kn1 = k1 * k_inv * kw1
        k_out[b, g, s, j] = I.cast(kn0 * c - kn1 * sn, I.bf16)
        k_out[b, g, s, j + 64] = I.cast(kn1 * c + kn0 * sn, I.bf16)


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
    for row in I.parallel(x.dim(0)):
        sq = I.f32(0)
        for col in I.fold(x.dim(1)):
            v = I.cast(x[row, col], I.f32)
            sq = sq + v * v
        inv = I.f32(1) / I.sqrt(sq * inv_n + eps)
        rstd[row] = inv
        dot = I.f32(0)
        for col in I.fold(x.dim(1)):
            v = I.cast(x[row, col], I.f32)
            wdy = I.cast(dy[row, col], I.f32) * I.cast(weight[col], I.f32)
            dot = dot + wdy * v * inv
        proj = dot * inv_n
        zv = I.cast(x[row, :], I.f32) * inv
        zw = I.cast(dy[row, :], I.f32) * I.cast(weight[:], I.f32)
        dx[row, :] = I.cast((zw - zv * proj) * inv, I.bf16)


@I.kernel
def rms_norm_weight_grad(
    x: I.In[I.bf16, ("M", "N")],
    dy: I.In[I.bf16, ("M", "N")],
    rstd: I.In[I.f32, ("M",)],
    dw: I.Out[I.f32, ("N",)],
):
    for col in I.parallel(x.dim(1)):
        acc = I.f32(0)
        for row in I.fold(x.dim(0)):
            acc = (
                acc
                + I.cast(dy[row, col], I.f32)
                * I.cast(x[row, col], I.f32)
                * rstd[row]
            )
        dw[col] = acc


@I.program
def rms_norm_backward(x, dy, weight, inv_n, eps):
    dx = I.output(I.bf16, (x.dim(0), x.dim(1)))
    rstd = I.workspace(I.f32, (x.dim(0),))
    dw = I.output(I.f32, (x.dim(1),))
    rms_norm_input_grad(x, dy, weight, dx, rstd, inv_n, eps)
    rms_norm_weight_grad(x, dy, rstd, dw)
    return dx, dw
