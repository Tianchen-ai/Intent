"""Reductions, normalizations, fused losses, and normalization backward passes."""

import intentdsl as I


@I.kernel
def softmax(x: I.In[I.f16, ("M", "N")], out: I.Out[I.f16, ("M", "N")]):
    for r in I.parallel(x.dim(0)):
        v = I.cast(x[r, :], I.f32)
        m = I.reduce(v, axis=0, combine=I.max_num, init=I.neg_inf(I.f32))
        w = I.exp(v - m)
        out[r, :] = I.cast(w / I.sum(w, axis=0, acc=I.f32), I.f16)


@I.kernel
def softmax_f32(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M", "N")]):
    for r in I.parallel(x.dim(0)):
        v = x[r, :]
        m = I.reduce(v, axis=0, combine=I.max_num, init=I.neg_inf(I.f32))
        w = I.exp(v - m)
        out[r, :] = w / I.sum(w, axis=0, acc=I.f32)


@I.kernel
def softmax_approximate_div(x: I.In[I.f16, ("M", "N")], out: I.Out[I.f16, ("M", "N")]):
    for r in I.parallel(x.dim(0)):
        v = I.cast(x[r, :], I.f32)
        m = I.reduce(v, axis=0, combine=I.max_num, init=I.neg_inf(I.f32))
        w = I.exp(v - m)
        out[r, :] = I.cast(
            I.fdiv(w, I.sum(w, axis=0, acc=I.f32), approximate=True), I.f16
        )


@I.kernel
def softmax_f32_approximate_div(
    x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M", "N")]
):
    for r in I.parallel(x.dim(0)):
        v = x[r, :]
        m = I.reduce(v, axis=0, combine=I.max_num, init=I.neg_inf(I.f32))
        w = I.exp(v - m)
        out[r, :] = I.fdiv(w, I.sum(w, axis=0, acc=I.f32), approximate=True)


@I.kernel
def rms_norm(
    x: I.In[I.f32, ("M", "N")],
    gain: I.In[I.f32, ("N",)],
    out: I.Out[I.f32, ("M", "N")],
    inv_c: I.f32,
    eps: I.f32,
):
    for r in I.parallel(x.dim(0)):
        u = x[r, :]
        s = I.sum(u * u, axis=0, acc=I.f32)
        out[r, :] = (u * I.rsqrt(s * inv_c + eps)) * gain[:]


@I.kernel
def layer_norm(x: I.In[I.f32, ("R", "C")], gain: I.In[I.f32, ("C",)],
               offset: I.In[I.f32, ("C",)], out: I.Out[I.f32, ("R", "C")],
               inv_width: I.f32, epsilon: I.f32):
    for row in I.parallel(x.dim(0)):
        v = x[row, :]
        mean = I.sum(v, axis=0, acc=I.f32) * inv_width
        second = I.sum(v * v, axis=0, acc=I.f32) * inv_width
        variance = second - mean * mean
        out[row, :] = (v - mean) * I.rsqrt(variance + epsilon) * gain[:] + offset[:]


@I.kernel
def fused_add_rms_norm(x: I.In[I.bf16, ("R", "C")],
                       residual: I.In[I.bf16, ("R", "C")],
                       weight: I.In[I.bf16, ("C",)],
                       out: I.Out[I.bf16, ("R", "C")],
                       residual_out: I.Out[I.bf16, ("R", "C")],
                       inv_width: I.f32, epsilon: I.f32, offset: I.f32):
    for row in I.parallel(x.dim(0)):
        rounded = I.cast(I.cast(x[row, :], I.f32) + I.cast(residual[row, :], I.f32), I.bf16)
        v = I.cast(rounded, I.f32)
        scale = I.rsqrt(I.sum(v * v, axis=0, acc=I.f32) * inv_width + epsilon)
        gain = I.cast(weight[:], I.f32) + offset
        out[row, :] = I.cast(v * scale * gain, I.bf16)
        residual_out[row, :] = rounded


@I.kernel
def batch_norm_training(x: I.In[I.f16, ("B","C","S")], weight: I.In[I.f32, ("C",)],
               bias: I.In[I.f32, ("C",)], moving_mean: I.InOut[I.f32, ("C",)],
               moving_var: I.InOut[I.f32, ("C",)], y: I.Out[I.f16, ("B","C","S")],
               mean: I.Out[I.f32, ("C",)], inv_std: I.Out[I.f32, ("C",)],
               epsilon: I.f32, momentum: I.f32):
    for ch in I.parallel(x.dim(1)):
        samples = I.cast(x[:,ch,:], I.f32)
        count, center, spread = I.welford(samples)
        n = I.cast(count,I.f32)
        variance = spread / n
        inv = I.rsqrt(variance + epsilon)
        previous_mean = moving_mean[ch]
        previous_var = moving_var[ch]
        gain = weight[ch]
        offset = bias[ch]
        one = I.cast(1.,I.f32)
        moving_mean[ch] = (one-momentum)*previous_mean + momentum*center
        moving_var[ch] = (one-momentum)*previous_var + momentum*variance*n/(n-one)
        y[:,ch,:] = I.cast((samples-center)*inv*gain+offset,I.f16)
        mean[ch] = center
        inv_std[ch] = inv


@I.program
def batch_norm(x, weight, bias, moving_mean, moving_var, epsilon, momentum):
    y = I.output(I.f16,(x.dim(0),x.dim(1),x.dim(2)))
    mean = I.output(I.f32,(x.dim(1),))
    inv = I.output(I.f32,(x.dim(1),))
    batch_norm_training(x,weight,bias,moving_mean,moving_var,y,mean,inv,epsilon,momentum)
    return y,mean,inv,moving_mean,moving_var


@I.kernel
def merge_affine_gradients(weight_partials: I.In[I.bf16, ("P", "F")],
                           bias_partials: I.In[I.bf16, ("P", "F")],
                           dw: I.Out[I.f32, ("F",)], db: I.Out[I.f32, ("F",)]):
    for feature in I.parallel(weight_partials.dim(1)):
        weight_terms = I.cast(weight_partials[:, feature], I.f32)
        bias_terms = I.cast(bias_partials[:, feature], I.f32)
        dw[feature] = I.sum(weight_terms, axis=0, acc=I.f32)
        db[feature] = I.sum(bias_terms, axis=0, acc=I.f32)


@I.kernel
def layer_gradient_rows(x: I.In[I.bf16,(4096,"N")], dy: I.In[I.bf16,(4096,"N")],
                        gain: I.In[I.bf16,("N",)], mean: I.In[I.f32,(4096,)],
                        inv: I.In[I.f32,(4096,)], dx: I.Out[I.bf16,(4096,"N")],
                        wp: I.InOut[I.bf16,(128,"N")], bp: I.InOut[I.bf16,(128,"N")],
                        inverse_width: I.f32):
    for bucket in I.parallel(wp.dim(0)):
        col = I.domain(0,x.dim(1))
        weight_sum = wp[bucket,col]
        bias_sum = bp[bucket,col]
        weight = I.cast(gain[col],I.f32)
        for round_id in I.static_range(32):
            value = I.cast(x[128*round_id+bucket,col],I.f32)
            grad = I.cast(dy[128*round_id+bucket,col],I.f32)
            rs = inv[128*round_id+bucket]
            normalized = (value-mean[128*round_id+bucket])*rs
            weighted = weight*grad
            center = I.sum(weighted,axis=0,acc=I.f32)*inverse_width
            projection = I.sum(normalized*weighted,axis=0,acc=I.f32)*inverse_width
            dx[128*round_id+bucket,col] = I.cast((weighted-center-normalized*projection)*rs,I.bf16)
            weight_term = I.cast(grad*normalized,I.bf16)
            weight_sum = I.cast(I.cast(weight_sum,I.f32)+I.cast(weight_term,I.f32),I.bf16)
            bias_sum = I.cast(I.cast(bias_sum,I.f32)+grad,I.bf16)
        wp[bucket,col] = weight_sum
        bp[bucket,col] = bias_sum


@I.program
def layer_norm_backward(x, dy, gain, mean, inv, inverse_width):
    dx = I.output(I.bf16,(x.dim(0),x.dim(1)))
    wp = I.workspace(I.bf16,(128,x.dim(1)))
    bp = I.workspace(I.bf16,(128,x.dim(1)))
    dw = I.output(I.f32,(x.dim(1),))
    db = I.output(I.f32,(x.dim(1),))
    I.fill(wp,0)
    I.fill(bp,0)
    layer_gradient_rows(x,dy,gain,mean,inv,dx,wp,bp,inverse_width)
    merge_affine_gradients(wp,bp,dw,db)
    return dx,dw,db


@I.kernel
def group_input_gradient(x: I.In[I.f16, ("B","C","S")],
                         dy: I.In[I.f16, ("B","C","S")], gain: I.In[I.f16, ("C",)],
                         mean: I.In[I.f16, ("B","G")], inv: I.In[I.f16, ("B","G")],
                         dx: I.Out[I.f16, ("B","C","S")], inv_count: I.f32):
    for batch, group in I.parallel((x.dim(0), mean.dim(1))):
        position = I.domain(0,x.dim(2))
        total = I.cast(0,I.f32)
        projection = I.cast(0,I.f32)
        center = I.cast(mean[batch,group],I.f32)
        inverse = I.cast(inv[batch,group],I.f32)
        for h in I.static_range(8):
            normalized = (I.cast(x[batch,8*group+h,position],I.f32)-center)*inverse
            upstream = I.cast(dy[batch,8*group+h,position],I.f32)*I.cast(gain[8*group+h],I.f32)
            total = total+I.sum(upstream,axis=0,acc=I.f32)
            projection = projection+I.sum(normalized*upstream,axis=0,acc=I.f32)
        for h in I.static_range(8):
            normalized = (I.cast(x[batch,8*group+h,position],I.f32)-center)*inverse
            upstream = I.cast(dy[batch,8*group+h,position],I.f32)*I.cast(gain[8*group+h],I.f32)
            dx[batch,8*group+h,position] = I.cast(inverse*(upstream-total*inv_count-normalized*projection*inv_count),I.f16)


@I.kernel
def group_affine_gradient(x: I.In[I.f16, ("B","C","S")], dy: I.In[I.f16, ("B","C","S")],
                          mean: I.In[I.f16, ("B","G")], inv: I.In[I.f16, ("B","G")],
                          dw: I.Out[I.f16, ("C",)], db: I.Out[I.f16, ("C",)]):
    for group in I.parallel(mean.dim(1)):
        batch = I.domain(0,x.dim(0))
        position = I.domain(0,x.dim(2))
        center = I.cast(mean[batch,group],I.f32)
        inverse = I.cast(inv[batch,group],I.f32)
        for h in I.static_range(8):
            normalized = (I.cast(x[batch,8*group+h,position],I.f32)-center)*inverse
            upstream = I.cast(dy[batch,8*group+h,position],I.f32)
            weight_sum = I.sum(normalized*upstream,axis=0,acc=I.f32)
            bias_sum = I.sum(upstream,axis=0,acc=I.f32)
            dw[8*group+h] = I.cast(weight_sum,I.f16)
            db[8*group+h] = I.cast(bias_sum,I.f16)


@I.program
def group_norm_backward(x, dy, gain, mean, inv, inv_count):
    dx = I.output(I.f16,(x.dim(0),x.dim(1),x.dim(2)))
    dw = I.output(I.f16,(x.dim(1),))
    db = I.output(I.f16,(x.dim(1),))
    group_input_gradient(x,dy,gain,mean,inv,dx,inv_count)
    group_affine_gradient(x,dy,mean,inv,dw,db)
    return dx,dw,db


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
        uniform = I.uniform(seed, I.member_counter(x, row))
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
        uniform = I.uniform(seed, I.member_counter(x, row))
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
