"""Causal attention gradients from saved natural logarithms and forward output."""

import intentdsl as I


@I.fn
def _derivatives(q, k, v, dy, lse, delta, scale):
    rows = I.indices(I.domain(0, q.dim(0)))[:, None]
    cols = I.indices(I.domain(0, k.dim(0)))[None, :]
    scores = I.matmul(q, k, transpose_rhs=True, acc=I.f32)
    p = I.select(
        cols <= rows,
        I.exp2(
            scores * (scale * I.LOG2E) - lse[:, None] * I.LOG2E,
            approximate=True,
            flush_to_zero=True,
        ),
        0.0,
    )
    dp = I.matmul(dy, v, transpose_rhs=True, acc=I.f32)
    return I.cast(p, q.dtype), I.cast(p * (dp - delta[:, None]), q.dtype)


@I.fn
def _sum_features(products):
    return I.sum(products, axis=3)


@I.fn
def _batched_derivatives(q, k, v, dy, lse, delta, scale):
    scores = I.matmul(q, k, transpose_rhs=True, acc=I.f32) * (scale * I.LOG2E)
    keep = I.indices(scores, axis=2) >= I.indices(scores, axis=3)
    p = I.select(keep, I.exp2(scores - lse[:, :, :, None] * I.LOG2E, approximate=True, flush_to_zero=True), 0.0)
    dp = I.matmul(dy, v, transpose_rhs=True, acc=I.f32)
    return I.cast(p, q.dtype), I.cast(p * (dp - delta[:, :, :, None]), q.dtype)


@I.fn
def _gradient_panel(left, right):
    return I.matmul(left, right, transpose_lhs=True, acc=I.f32)


@I.fn
def _gradient_product(left, right):
    zero = I.zeros((left.dim(0), left.dim(1), left.dim(3), right.dim(3)), dtype=I.f32)
    return I.region_fold((left, right), axis=2, summarize=_gradient_panel,
                         combine=I.add, identity=zero)


def _backward_kernels(dtype):
    """Build the same causal GQA derivative for either forward storage dtype."""

    @I.kernel
    def output_inner_product(
        y: I.In[dtype, ("B", "H", "T", "D")],
        dy: I.In[dtype, ("B", "H", "T", "D")],
        delta: I.Out[I.f32, ("B", "H", "T")],
    ):
        values = I.cast(y[:, :, :, :], I.f32) * I.cast(dy[:, :, :, :], I.f32)
        zero = I.zeros((y.dim(0), y.dim(1), y.dim(2)), dtype=I.f32)
        delta[:, :, :] = I.region_fold(values, axis=3, summarize=_sum_features,
                                      combine=I.add, identity=zero)

    @I.kernel
    def key_value_grad(
        q: I.In[dtype, ("B", "HQ", "Q", "D")],
        k: I.In[dtype, ("B", "HK", "K", "D")],
        v: I.In[dtype, ("B", "HK", "K", "V")],
        dy: I.In[dtype, ("B", "HQ", "Q", "V")],
        lse: I.In[I.f32, ("B", "HQ", "Q")],
        delta: I.In[I.f32, ("B", "HQ", "Q")],
        dk: I.Out[dtype, ("B", "HK", "K", "D")],
        dv: I.Out[dtype, ("B", "HK", "K", "V")],
        scale: I.f32,
    ):
        if q.dim(1) == k.dim(1):
            p, ds = _batched_derivatives(q[:, :, :, :], k[:, :, :, :], v[:, :, :, :],
                                         dy[:, :, :, :], lse[:, :, :], delta[:, :, :], scale)
            dk[:, :, :, :] = I.cast(_gradient_product(ds, q[:, :, :, :]) * scale, dk.dtype)
            dv[:, :, :, :] = I.cast(_gradient_product(p, dy[:, :, :, :]), dv.dtype)
        else:
            group = q.dim(1) // k.dim(1)
            for b in I.parallel(k.dim(0)):
                for kv in I.parallel(k.dim(1)):
                    grad_k = I.zeros((k.dim(2), k.dim(3)), dtype=I.f32)
                    grad_v = I.zeros((v.dim(2), v.dim(3)), dtype=I.f32)
                    for h in I.ordered(kv * group, (kv + 1) * group):
                        p, ds = _derivatives(
                            q[b, h, :, :],
                            k[b, kv, :, :],
                            v[b, kv, :, :],
                            dy[b, h, :, :],
                            lse[b, h, :],
                            delta[b, h, :],
                            scale,
                        )
                        grad_k = grad_k + I.matmul(ds, q[b, h, :, :], transpose_lhs=True, acc=I.f32)
                        grad_v = grad_v + I.matmul(p, dy[b, h, :, :], transpose_lhs=True, acc=I.f32)
                    dk[b, kv, :, :] = I.cast(grad_k * scale, dk.dtype)
                    dv[b, kv, :, :] = I.cast(grad_v, dv.dtype)

    @I.kernel
    def query_grad(
        q: I.In[dtype, ("B", "HQ", "Q", "D")],
        k: I.In[dtype, ("B", "HK", "K", "D")],
        v: I.In[dtype, ("B", "HK", "K", "V")],
        dy: I.In[dtype, ("B", "HQ", "Q", "V")],
        lse: I.In[I.f32, ("B", "HQ", "Q")],
        delta: I.In[I.f32, ("B", "HQ", "Q")],
        dq: I.Out[dtype, ("B", "HQ", "Q", "D")],
        scale: I.f32,
    ):
        if q.dim(1) == k.dim(1):
            p, ds = _batched_derivatives(q[:, :, :, :], k[:, :, :, :], v[:, :, :, :],
                                         dy[:, :, :, :], lse[:, :, :], delta[:, :, :], scale)
            dst = _gradient_product(I.transpose(ds, (0, 1, 3, 2)), k[:, :, :, :])
            dq[:, :, :, :] = I.cast(dst * scale, dq.dtype)
        else:
            for b in I.parallel(q.dim(0)):
                for h in I.parallel(q.dim(1)):
                    kv = h // (q.dim(1) // k.dim(1))
                    p, ds = _derivatives(
                        q[b, h, :, :],
                        k[b, kv, :, :],
                        v[b, kv, :, :],
                        dy[b, h, :, :],
                        lse[b, h, :],
                        delta[b, h, :],
                        scale,
                    )
                    dq[b, h, :, :] = I.cast(I.matmul(ds, k[b, kv, :, :], acc=I.f32) * scale, dq.dtype)


    @I.program
    def flash_attention_backward(q, k, v, y, dy, lse, scale):
        delta = I.workspace(I.f32, (q.dim(0), q.dim(1), q.dim(2)))
        dq = I.output(dtype, (q.dim(0), q.dim(1), q.dim(2), q.dim(3)))
        dk = I.output(dtype, (k.dim(0), k.dim(1), k.dim(2), k.dim(3)))
        dv = I.output(dtype, (v.dim(0), v.dim(1), v.dim(2), v.dim(3)))
        output_inner_product(y, dy, delta)
        key_value_grad(q, k, v, dy, lse, delta, dk, dv, scale)
        query_grad(q, k, v, dy, lse, delta, dq, scale)
        return dq, dk, dv

    return output_inner_product, key_value_grad, query_grad, flash_attention_backward


output_inner_product, key_value_grad, query_grad, flash_attention_backward = _backward_kernels(
    I.f16
)
_bf16_delta, _bf16_kv, _bf16_q, flash_attention_backward_bf16 = _backward_kernels(I.bf16)


def training_attention(backend):
    """Return the differentiable BF16 attention callable and its saved LSE output."""
    from .forward import attention_training

    forward = I.jit(attention_training, backend=backend)
    backward = I.jit(flash_attention_backward_bf16, backend=backend)

    def setup_context(ctx, inputs, output):
        q, k, v, scale = inputs
        y, lse = output
        ctx.scale = scale
        ctx.save_for_backward(q, k, v, y, lse)
        ctx.mark_non_differentiable(lse)

    def gradients(ctx, dy, _):
        q, k, v, y, lse = ctx.saved_tensors
        dq, dk, dv = backward(q, k, v, y, dy, lse, ctx.scale)
        return dq, dk, dv, None

    return I.register_autograd(forward, gradients, setup_context=setup_context)
