"""One deterministic mathematical oracle per author object, exercised on every exit."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from functools import lru_cache
import tempfile


import pytest
torch = pytest.importorskip("torch")
import torch.nn.functional as F
import intentdsl as I
from compilerinfra import Compiler
from conftest import resolve_compiler_library
from intentdsl.composition import Program
from intentdsl.signature import bind_view
from test_examples_canonical import definitions, formals
from test_elementwise_lowering import target_options
from test_structured_ops_e2e import compile_package, philox_reference
from runtime.kir.binding.torch_views import describe_dtype, torch_dtype


F16, BF, F32, INT = torch.float16, torch.bfloat16, torch.float32, torch.int32
EXITS = ("weft", "mojo", "triton", "cutile", "bangc")
OBJECTS = {p.id.removeprefix("examples."): p.values[0] for p in definitions()}

# Keep each original numerical case after its dtype-specific definition is merged.
VARIANT_DTYPES = {
    "merge_counts[f32]": ("merge_counts", F32),
    **{f"{name}[f32]": (name, F32) for name in ("relu", "softmax", "softmax_approximate_div")},
    **{f"{name}[bf16]": (name, BF) for name in
       ("flash_attention_backward", "output_inner_product", "key_value_grad", "query_grad")},
}
OBJECTS.update({label: OBJECTS[name] for label, (name, _) in VARIANT_DTYPES.items()})


@dataclass
class Case:
    args: tuple
    expected: tuple


def case(args, *outputs):
    return Case(tuple(args), tuple(x.clone() for x in outputs))


def ints(x):
    return torch.tensor(x, dtype=INT)


def normal(*shape, dtype=F32):
    return (torch.randn(shape) * 0.5).to(dtype)


def row_case(name, dtype):
    x = normal(5, 8, dtype=dtype)
    u = x.float()
    w, bias = normal(8, dtype=dtype), normal(8, dtype=dtype)
    eps = 1e-5
    if name.startswith("relu"):
        return case((x,), x.relu())
    if name.startswith("softmax"):
        return case((x,), u.softmax(-1).to(dtype))
    if name == "transpose":
        return case((x,), x.T)
    if name == "cumsum":
        return case((x,), x.cumsum(-1))
    if name == "swiglu":
        up = normal(*x.shape, dtype=dtype)
        return case((x, up), F.silu(u).to(dtype) * up)
    if name == "rms_norm":
        return case((x, w, 1 / 8, eps), F.rms_norm(u, (8,), w, eps))
    if name in ("layer_norm", "layer_norm_welford"):
        params = (1 / 8, eps) if name == "layer_norm" else (eps,)
        return case((x, w, bias, *params), F.layer_norm(u, (8,), w, bias, eps))
    if name == "fused_add_rms_norm":
        residual = normal(*x.shape, dtype=BF)
        rounded = x + residual
        return case(
            (x, residual, w, 1 / 8, eps, 0.25),
            F.rms_norm(rounded.float(), (8,), w.float() + 0.25, eps).to(BF),
            rounded,
        )
    if name == "dropout":
        h = torch.arange(x.numel(), dtype=INT).reshape(x.shape) * 1103515245 + 17
        a = h ^ (h >> 16)
        b = a ^ (a << 8)
        coins = ((b ^ (b >> 4)) & 2147483647).float() / 2147483647.0
        return case((x, 17, 0.25, 1.25), torch.where(coins > 0.25, x * 1.25, 0))
    if name == "cross_entropy":
        targets, grad = ints([2, 0, 1, 7, 3]), normal(5)
        loss = F.cross_entropy(u, targets.long(), reduction="none")
        dx = (u.softmax(-1) - F.one_hot(targets.long(), 8)) * grad[:, None]
        return case((x, targets, grad), loss, dx.to(dtype))
    if name == "log_softmax_kl":
        target = normal(5, 8).softmax(-1)
        logp = u.log_softmax(-1)
        return case((x, target), logp, F.kl_div(logp, target, reduction="none").sum(-1))
    if name == "adamw":
        g, p, m, v = normal(7), normal(7), normal(7), normal(7).square()
        mean, var = 0.75 * m + 0.25 * g, 0.875 * v + 0.125 * g.square()
        update = (mean / 0.25) / ((var / 0.125).sqrt() + eps) + 0.125 * p
        return case(
            (g, p, m, v, 0.125, 0.75, 0.875, 0.25, 0.125, eps, 0.125),
            p - 0.125 * update,
            mean,
            var,
        )


def norm_case(name, dtype):
    eps = 1e-5
    if name in ("batch_norm", "batch_norm_training"):
        x = normal(2, 3, 5, dtype=F16)
        gain, bias, mm, mv = normal(3), normal(3), normal(3), normal(3).square()
        var, mean = torch.var_mean(x.float(), dim=(0, 2), unbiased=False)
        inv = (var + eps).rsqrt()
        y = (
            (x.float() - mean[None, :, None]) * (gain * inv)[None, :, None]
            + bias[None, :, None]
        ).half()
        moving = (0.75 * mm + 0.25 * mean, 0.75 * mv + 0.25 * var * 10 / 9)
        result = (
            (y, mean, inv, *moving) if name == "batch_norm" else (*moving, y, mean, inv)
        )
        return case((x, gain, bias, mm, mv, eps, 0.25), *result)
    if name == "merge_affine_gradients":
        a, b = normal(3, 5, dtype=BF), normal(3, 5, dtype=BF)
        return case((a, b), a.float().sum(0), b.float().sum(0))
    if name.startswith("group_"):
        x, dy, gain = (
            normal(2, 4, 5, dtype=F16),
            normal(2, 4, 5, dtype=F16),
            normal(4, dtype=F16),
        )
        xv = x.float().reshape(2, 2, 2, 5)
        var, mean = torch.var_mean(xv, dim=(2, 3), unbiased=False)
        mean, inv = mean.half(), (var + eps).rsqrt().half()
        z = (xv - mean.float()[:, :, None, None]) * inv.float()[:, :, None, None]
        g = (dy.float() * gain.float()[None, :, None]).reshape_as(z)
        dx = (
            (
                (g - g.mean((2, 3), True) - z * (z * g).mean((2, 3), True))
                * inv.float()[:, :, None, None]
            )
            .reshape_as(x)
            .half()
        )
        dw = (z.reshape_as(x) * dy.float()).sum((0, 2)).half()
        db = dy.float().sum((0, 2)).half()
        if name == "group_affine_gradient":
            return case((x, dy, mean, inv), dw, db)
        return case(
            (x, dy, gain, mean, inv, 0.1),
            *((dx, dw, db) if name == "group_norm_backward" else (dx,)),
        )
    x, dy, w = normal(5, 8, dtype=BF), normal(5, 8, dtype=BF), normal(8, dtype=BF)
    if name in ("layer_gradient_rows", "layer_norm_backward"):
        var, mean = torch.var_mean(x.float(), dim=1, unbiased=False)
        inv = (var + eps).rsqrt()
        z = (x.float() - mean[:, None]) * inv[:, None]
        g = dy.float() * w.float()
        dx = ((g - g.mean(-1, True) - z * (g * z).mean(-1, True)) * inv[:, None]).to(BF)
        wp, bp = torch.zeros(2, 8, dtype=BF), torch.zeros(2, 8, dtype=BF)
        ins = (x, dy, w, mean, inv)
        for i in range(5):
            wp[i % 2] = wp[i % 2].float() + (z[i] * dy[i].float()).to(BF).float()
            bp[i % 2] = bp[i % 2].float() + dy[i].float()
        if name == "layer_gradient_rows":
            return case(
                (*ins, torch.zeros_like(wp), torch.zeros_like(bp), 1 / 8), dx, wp, bp
            )
        return case((*ins, 1 / 8, 2), dx, wp.float().sum(0), bp.float().sum(0))
    if name in ("rms_norm_backward", "rms_norm_input_grad", "rms_norm_weight_grad"):
        inv = (x.float().square().mean(-1) + eps).rsqrt()
        z = x.float() * inv[:, None]
        g = dy.float() * w.float()
        dx = ((g - z * (z * g).mean(-1, True)) * inv[:, None]).to(BF)
        dw = (z * dy.float()).sum(0)
        if name == "rms_norm_weight_grad":
            return case((x, dy, inv), dw)
        return case(
            (x, dy, w, 1 / 8, eps), dx, dw if name == "rms_norm_backward" else inv
        )
    if name in (
        "dropout_norm_forward",
        "dropout_norm_backward",
        "dropout_residual_rms_norm",
    ):
        residual, carry = normal(5, 8, dtype=BF), normal(5, 8, dtype=BF)
        uniform = torch.tensor(
            [(philox_reference(17, i) >> 8) * 2**-24 for i in range(40)]
        ).reshape_as(x)
        mask = (uniform < 0.75).float() * 1.25
        summed = (x.float() * mask + residual.float()).to(BF)
        z = summed.float()
        inv = (z.square().mean(-1, True) + eps).rsqrt()
        gain = w.float() + 0.125
        y = (z * inv * gain).to(BF)
        grad = dy.float() * gain
        dr = grad * inv - z * inv.pow(3) * (grad * z).mean(-1, True) + carry.float()
        tail = (17, 0.75, 1.25, 1 / 8, eps, 0.125)
        if name == "dropout_norm_forward":
            return case((x, residual, w, *tail), y, summed)
        grads = ((dr * mask).to(BF), dr.to(BF))
        return case(
            (x, residual, w, dy, carry, *tail),
            *((y, summed, *grads) if name == "dropout_residual_rms_norm" else grads),
        )


def weighted_values(scores, values):
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    return (weights.to(values.dtype).float() @ values.float()) / weights.sum(
        -1, keepdim=True
    )


def attention_case(name, dtype):
    if name in ("flash_attention", "attention_ssa"):
        q, k, v = normal(3, 4), normal(5, 4), normal(5, 3)
        return case((q, k, v, 0.5), (0.5 * q @ k.T).softmax(-1) @ v)
    if name not in (
        "attention",
        "attention_training",
        "_training_head",
        "alibi_attention",
        "sliding_window_attention",
        "attention_unscaled_max",
        "attention_unscaled_max_approximate_exp",
        "output_inner_product",
        "key_value_grad",
        "query_grad",
        "flash_attention_backward",
    ):
        return
    scale = 0.5
    q, k, v = (
        normal(2, 2, 3, 4, dtype=dtype),
        normal(2, 1, 5, 4, dtype=dtype),
        normal(2, 1, 5, 3, dtype=dtype),
    )
    dy = normal(2, 2, 3, 3, dtype=dtype)
    scores = q.float() @ k.float().mT * scale
    distance = torch.arange(5) - torch.arange(3)[:, None]
    mask = distance <= 0
    inputs = (q, k, v)
    slopes = torch.tensor([0.125, 0.375])
    if name == "alibi_attention":
        scores += slopes[None, :, None, None] * distance
        inputs += (slopes,)
    if name == "sliding_window_attention":
        mask &= distance > -2
    scores = scores.masked_fill(~mask, -torch.inf)
    y = weighted_values(scores, v).to(dtype)
    logs = scores.logsumexp(-1)
    delta = (dy.float() * y.float()).sum(-1)
    if name == "output_inner_product":
        return case((y, dy), delta)
    if name in ("query_grad", "key_value_grad", "flash_attention_backward"):
        prob = scores.softmax(-1)
        dp = dy.float() @ v.float().mT
        ds = (prob * (dp - delta[..., None])).to(dtype).float()
        dq = (ds @ k.float() * scale).to(dtype)
        dk = (ds.mT @ q.float() * scale).sum(1, True).to(dtype)
        dv = (prob.to(dtype).float().mT @ dy.float()).sum(1, True).to(dtype)
        if name == "flash_attention_backward":
            return case((*inputs, y, dy, logs, scale), dq, dk, dv)
        return case(
            (*inputs, dy, logs, delta, scale),
            *((dk, dv) if name == "key_value_grad" else (dq,)),
        )
    args = (
        (*inputs, scale, 2) if name == "sliding_window_attention" else (*inputs, scale)
    )
    return case(
        args, *((y, logs) if name in ("attention_training", "_training_head") else (y,))
    )


def split_case(name, dtype):
    if name in ("merge_splits", "merge_log2_splits", "merge_grouped"):
        p, logs = normal(2, 3, 2, 4, dtype=dtype), normal(2, 3, 2)
        weights = (logs * (1 if name == "merge_splits" else math.log(2))).softmax(-1)
        y = (weights[..., None] * p.float()).sum(-2)
        return case(
            (p, logs), y.unsqueeze(-2).to(BF) if name == "merge_grouped" else y.half()
        )
    if name in ("grouped_partials", "grouped_flash_decode"):
        q, k, v = (
            normal(2, 2, 1, 4, dtype=BF),
            normal(2, 1, 5, 4, dtype=BF),
            normal(2, 1, 5, 3, dtype=BF),
        )
        scores = q.float() @ k.float().mT * 0.5
        logs = torch.cat([s.logsumexp(-1) for s in scores.split(3, -1)], -1)
        partial = torch.cat(
            [
                weighted_values(s, vp)
                for s, vp in zip(scores.split(3, -1), v.split(3, -2))
            ],
            -2,
        ).to(BF)
        merged = (logs.softmax(-1)[..., None] * partial.float()).sum(-2, True).to(BF)
        return case(
            (q, k, v, 0.5, 3),
            *(
                (logs / math.log(2), partial)
                if name == "grouped_partials"
                else (merged,)
            ),
        )
    if name not in (
        "paged_decode",
        "paged_partials",
        "latent_partials",
        "paged_mla_decode_partials",
    ):
        return
    latent = name in ("latent_partials", "paged_mla_decode_partials")
    q, qr = normal(2, 2, 4, dtype=F16), normal(2, 2, 3, dtype=F16)
    k, v = normal(6, 2, 1, 4, dtype=F16), normal(6, 2, 1, 3, dtype=F16)
    pages, table, lengths, cuts = (
        ints([0, 3, 6]),
        ints([4, 2, 0, 1, 5, 3]),
        ints([5, 6]),
        ints([0, 1, 3, 4, 6]),
    )
    partial = torch.empty(2, 2, 2, 4 if latent else 3)
    logs = torch.empty(2, 2, 2)
    for b, length in enumerate(lengths.tolist()):
        ids = table[pages[b] : pages[b + 1]].long()
        keys = k[ids, :, 0, :].flatten(0, 1)[:length]
        vals = v[ids, :, 0, :].flatten(0, 1)[:length]
        score = q[b].float() @ keys.float().T
        if latent:
            score += qr[b].float() @ vals.float().T
            vals = keys
        boundary = (length + 1) // 2 if latent else 2
        for s, sl in enumerate((slice(0, boundary), slice(boundary, None))):
            logits = score[:, sl] * 0.5
            logs[b, :, s] = logits.logsumexp(-1)
            partial[b, :, s] = weighted_values(logits, vals[sl])
    out = (logs.softmax(-1)[..., None] * partial).sum(-2).half()
    args = (
        (q, qr, k, v, pages, table, lengths, 0.5)
        if latent
        else (q, k, v, pages, table, lengths, cuts, 0.5)
    )
    if name.endswith("mla_decode_partials"):
        return case((*args, 2), out)
    if name == "paged_decode":
        return case(args, out)
    return case(args, logs if latent else logs / math.log(2), partial)


def indexing_case(name, dtype):
    ids = ints([[2, 0], [1, 2], [0, 2], [1, 0]])
    flat = ids.flatten()
    counts = flat.bincount(minlength=4).int()
    widths = (counts + 2) // 3 * 3
    offsets = F.pad(widths.cumsum(0, dtype=INT), (1, 0))
    blocks = torch.repeat_interleave(torch.arange(4, dtype=INT), widths // 3)
    routes = torch.full((flat.numel() + 8,), flat.numel(), dtype=INT)
    for expert, lo in enumerate(offsets[:-1]):
        where = (flat == expert).nonzero().flatten().int()
        routes[lo : lo + len(where)] = where
    if name == "count_routes":
        initial = ints([1, 3, 2, 4])
        return case((ids, initial), counts + initial)
    if name == "aligned_offsets":
        return case((counts, 3), offsets, offsets[-1:])
    if name == "mark_route_blocks":
        return case((offsets, torch.full_like(blocks, -1), 3), blocks)
    if name == "place_routes":
        return case(
            (ids, offsets, counts * 0, torch.full_like(routes, flat.numel())),
            counts,
            routes,
        )
    if name == "moe_alignment_into":
        return case(
            (ids, torch.full_like(blocks, -1), 4, 3), routes, blocks, offsets[-1:]
        )
    if name == "align_routes":
        expected_routes = torch.full((routes.numel(),), -17, dtype=torch.long)
        expected_routes[: offsets[-1]] = routes[: offsets[-1]].long()
        return case((flat.long(), 3), offsets.long(), expected_routes)
    if name == "nonzero":
        x = ints([[0, -2, 0, 3, 4], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0]]).float()
        indices = torch.full_like(x, -1, dtype=INT)
        for i, row in enumerate(x):
            selected = row.nonzero().flatten()
            indices[i, : len(selected)] = selected
        return case((x,), indices, x.count_nonzero(-1).int())
    if name in (
        "histogram",
        "histogram_from_indices",
        "count_partitions",
        "count_index_parts",
        "merge_counts",
    ):
        samples = torch.tensor([1.25, -2.0, 1.75, 4.0, 7.0, -0.25, 2.0])
        if name in ("histogram_from_indices", "count_index_parts"):
            samples = samples.long()
        program = name.startswith("histogram")
        span = 8 if program else 4
        counts = torch.stack(
            [
                t[(t >= 0) & (t < 5)].bincount(minlength=5)
                for t in samples.long().split(span)
            ]
        ).int()
        bins = counts.sum(0, dtype=INT)
        if program:
            return case(
                (samples, 5, span), bins.float() if name.endswith("indices") else bins
            )
        if name.startswith("merge"):
            return case((counts,), bins.float() if dtype == F32 else bins)
        return case((samples, span), counts)
    offsets, indices = ints([0, 2, 3, 7]), ints([4, 1, 4, 3, 0, 0, 2])
    x = normal(5, 4)
    if name == "embedding":
        return case((x.to(BF), indices.long()), x.to(BF)[indices.long()])
    if name in ("embedding_bag", "embedding_bag_rows"):
        return case(
            (x, indices, offsets),
            F.embedding_bag(
                indices.long(), x, offsets.long(), mode="mean", include_last_offset=True
            ),
        )
    if name.lstrip("_") == "jagged_mean":
        data = normal(7, 4)
        return case(
            (data, offsets),
            torch.stack([chunk.mean(0) for chunk in data.split([2, 1, 4])]),
        )
    if name.lstrip("_") == "csr_spmv":
        data, v = normal(7), normal(5)
        terms = data * v[indices.long()]
        return case(
            (offsets, indices, data, v),
            torch.stack([chunk.sum() for chunk in terms.split([2, 1, 4])]),
        )
    if name.startswith("index_add"):
        src = normal(7, 4)
        if name == "index_add_copy":
            return case((x,), x)
        args = (indices, src, x) if name.endswith("accumulate") else (x, indices, src)
        return case(args, x.index_add(0, indices, src))
    if name in ("_topk_rows", "topk_rows", "insertion_top_k"):
        logits = normal(3, 7)
        logits[0] = torch.tensor([1.0, 1.0, 2.0, -2.0, -3.0, -4.0, -5.0])
        logits[1] = torch.tensor(
            [2.0, -torch.inf, 1.0, -torch.inf, -torch.inf, -torch.inf, -torch.inf]
        )
        idx = torch.argsort(logits, descending=True, stable=True)[:, :3]
        return case(
            (logits, 3) if name == "topk_rows" else (logits,),
            logits.gather(1, idx),
            idx if name == "insertion_top_k" else idx.int(),
        )
    if name.startswith("radix_pass"):
        keys = ints([[9, 3, 8, 7, 6, 13, 2], [1, 6, 5, 9, 2, 10, 1]])
        values = torch.arange(keys.numel(), dtype=INT).reshape_as(keys)
        digits = (keys // 2) % 4
        counts = F.one_hot(digits.long(), 4).sum(1).int()
        ends = counts.cumsum(-1, dtype=INT)
        offsets = F.pad(ends, (1, 0))
        idx = digits.argsort(stable=True)
        k, v = keys.gather(1, idx), values.gather(1, idx)
        if name == "radix_pass":
            return case((keys, values, 2, 4), k, v, offsets)
        return case(
            (keys, values, counts * 0, counts * 0, 2), counts, ends, offsets, k, v
        )


def matrix_case(name, dtype):
    if name in (
        "gemm",
        "gemm_nt",
        "batched_gemm",
        "batched_gemm_subnormal_ftz",
        "qkv_projection",
    ):
        a = normal(*((2, 3, 5) if name.startswith("batched") else (3, 5)), dtype=dtype)
        b = normal(
            *(
                (2, 5, 4)
                if name.startswith("batched") or name == "qkv_projection"
                else ((4, 5) if name == "gemm_nt" else (5, 4))
            ),
            dtype=dtype,
        )
        return case(
            (a, b), (a.float() @ (b.T if name == "gemm_nt" else b).float()).to(dtype)
        )
    if name == "int8_gemm":
        a, b = torch.randint(-8, 8, (3, 7), dtype=torch.int8), torch.randint(
            -8, 8, (7, 4), dtype=torch.int8
        )
        bias = ints([2, 3, -1, 1])
        return case((a, b, bias), a.int() @ b.int() + bias)
    if name == "ragged_gemm":
        x, bank = normal(5, 4, dtype=F16), normal(3, 4, 3, dtype=F16)
        return case(
            (x, ints([0, 2, 3, 5]), bank),
            torch.cat(
                [a.float() @ b.float() for a, b in zip(x.split([2, 1, 2]), bank)]
            ).half(),
        )
    if name.lstrip("_") == "expert_projection":
        x, w = normal(3, 5, dtype=BF), normal(2, 4, 5, dtype=BF)
        routes = ints([3, 0, 4, 2, 5, 1])
        expert = torch.empty(6, dtype=torch.long)
        expert[routes.long()] = torch.tensor([0, 0, 0, 1, 1, 1])
        out = torch.einsum("tk,thnk->thn", x.float(), w[expert.view(3, 2)].float()).to(
            BF
        )
        return case((x, ints([0, 3, 6]), routes, w), out)
    if name.startswith("triangular_solve"):
        rhs = normal(2, 4, 3)
        if name.endswith("copy"):
            return case((rhs,), rhs)
        l = normal(2, 4, 4).tril(-1) + 2 * torch.eye(4)
        return case((l, rhs), torch.linalg.solve_triangular(l, rhs, upper=False))
    if name == "depthwise_conv2d":
        x, w, b = normal(2, 3, 4, 7), normal(3, 3, 3), normal(3)
        return case((x, w, b), F.conv2d(x, w[:, None], b, padding=1, groups=3))
    if name in ("rope", "rotary_embedding_equivalent_index", "qk_norm_rope"):

        def rotate(x, c, s):
            l, r = x.chunk(2, -1)
            return torch.cat([l * c - r * s, r * c + l * s], -1)

        if name == "rotary_embedding_equivalent_index":
            x, c, s = (
                normal(6, 8, dtype=F16),
                normal(2, 4, dtype=F16),
                normal(2, 4, dtype=F16),
            )
            return case(
                (x, c, s),
                rotate(x, c.repeat_interleave(3, 0), s.repeat_interleave(3, 0)).reshape(
                    6, 2, 4
                ),
            )
        q, k = normal(2, 2, 3, 8, dtype=dtype), normal(2, 1, 3, 8, dtype=dtype)
        if name == "rope":
            c, s = normal(1, 3, 8, dtype=dtype), normal(1, 3, 8, dtype=dtype)
            return case(
                (q, k, c, s), *(rotate(x, c[..., :4], s[..., :4]) for x in (q, k))
            )
        qw, kw, c, s = (
            normal(8, dtype=BF),
            normal(8, dtype=BF),
            normal(3, 4, dtype=BF),
            normal(3, 4, dtype=BF),
        )
        return case(
            (q, k, qw, kw, c, s, 1 / 8, 1e-5),
            *(
                rotate(
                    F.rms_norm(x.float(), (8,), w.float(), 1e-5), c.float(), s.float()
                ).to(BF)
                for x, w in ((q, qw), (k, kw))
            ),
        )


def recurrence_case(name, dtype):
    if name == "chunk_state":
        x, b, dt, a = normal(2, 5, 3), normal(2, 5, 4), normal(2, 5), normal(2, 5)
        return case(
            (x, b, dt, a),
            torch.einsum("ctp,ctn,ct->cpn", x, b, dt * (a[:, -1:] - a).exp()),
        )
    if name == "mamba_chunk_state":
        basis, x = normal(2, 6, 2, 5, dtype=BF), normal(2, 6, 4, 3, dtype=BF)
        dt, a = normal(2, 4, 2, 3), normal(2, 4, 2, 3)
        coeff = ((a[..., -1:] - a).clamp(max=0).exp() * dt).permute(0, 2, 3, 1)
        scaled = (
            basis.float().repeat_interleave(2, 2).reshape(2, 2, 3, 4, 5)
            * coeff[..., None]
        ).to(BF)
        return case(
            (basis, x, dt, a),
            torch.einsum(
                "bcshp,bcshn->bchpn", x.float().reshape(2, 2, 3, 4, 3), scaled.float()
            ),
        )
    if name == "causal_linear_attention":
        q, k, v = normal(2, 5, 3), normal(2, 5, 3), normal(2, 5, 4)
        states = (k[..., None] * v.unsqueeze(-2)).cumsum(1)
        return case((q, k, v), torch.einsum("btk,btkv->btv", q, states), states[:, -1])
    if name in ("gated_delta", "retention_recurrence"):
        q, k = normal(2, 5, 2, 3, dtype=BF), normal(2, 5, 2, 3, dtype=BF)
        heads = 4 if name == "gated_delta" else 2
        v = normal(2, 5, heads, 4, dtype=BF)
        state = torch.zeros(2, heads, 3, 4)
        outs = []
        gamma = torch.tensor([0.75, 0.5])
        gate, beta = normal(2, 5, heads, dtype=BF), normal(2, 5, heads, dtype=BF)
        for t in range(5):
            key = k[:, t].float().repeat_interleave(heads // 2, 1)
            query = q[:, t].float().repeat_interleave(heads // 2, 1)
            value = v[:, t].float()
            if name == "gated_delta":
                state *= gate[:, t, :, None, None].float().exp()
                value = (value - torch.einsum("bhk,bhkv->bhv", key, state)) * beta[
                    :, t, :, None
                ].float()
            else:
                state *= gamma[None, :, None, None]
            state += key[..., None] * value.unsqueeze(-2)
            outs.append(torch.einsum("bhk,bhkv->bhv", query, state) * 0.5)
        args = (
            (q, k, v, gate, beta, 0.5)
            if name == "gated_delta"
            else (q, k, v, gamma, 0.5)
        )
        return case(args, torch.stack(outs, 1).to(BF), state)
    if name == "selective_state_scan":
        x, d, g = normal(2, 7), normal(2, 7), normal(2, 7)
        states = []
        prev = torch.zeros(2)
        for xt, dt, gt in zip(x.T, d.T, g.T):
            prev = dt * prev + gt * xt
            states.append(prev)
        return case((x, d, g), torch.stack(states, 1))
    if name == "cholesky":
        a = normal(2, 5, 5)
        pd = a @ a.mT + torch.eye(5)
        return case((pd,), torch.linalg.cholesky(pd))
    if name == "causal_convolution":
        x, w, b = (
            normal(2, 3, 7, dtype=F16),
            normal(3, 4, dtype=F16),
            normal(3, dtype=F16),
        )
        return case(
            (x, w, b),
            F.silu(
                F.conv1d(
                    F.pad(x.float(), (3, 0)), w[:, None].float(), b.float(), groups=3
                )
            ).half(),
        )


def ggml_case(q4):
    # Pack independently generated dense integer weights into GGML blocks.
    n, g = 3, 2
    x = normal(g, 256)
    signed_peak = x.gather(1, x.abs().argmax(1, True))
    scale = signed_peak / -127
    activations = (x / scale).round().clamp(-128, 127) * scale
    d = torch.tensor([[0.03125, 0.0625], [0.125, 0.25], [0.25, 0.0625]], dtype=F16)
    records = torch.zeros(n, g, 144 if q4 else 210, dtype=torch.uint8)
    codes = torch.randint(16 if q4 else 64, (n, g, 256), dtype=torch.uint8)
    if q4:
        dm = d * 0.5
        records[:, :, :2] = d.unsqueeze(-1).view(torch.uint8)
        records[:, :, 2:4] = dm.unsqueeze(-1).view(torch.uint8)
        # Encode distinct 6-bit subscales and minima, including their high bits.
        sc = torch.tensor([2, 8, 29, 49, 59, 18, 43, 37], dtype=torch.uint8)
        mn = torch.tensor([7, 12, 25, 32, 45, 59, 17, 35], dtype=torch.uint8)
        records[:, :, 4:8] = sc[:4] | ((sc[4:] >> 4) << 6)
        records[:, :, 8:12] = mn[:4] | ((mn[4:] >> 4) << 6)
        records[:, :, 12:16] = (sc[4:] & 15) | ((mn[4:] & 15) << 4)
        lanes = codes.reshape(n, g, 4, 2, 32)
        records[:, :, 16:] = (lanes[:, :, :, 0] | (lanes[:, :, :, 1] << 4)).flatten(2)
        weight = (
            d.float()[..., None] * sc.repeat_interleave(32).float() * codes.float()
            - dm.float()[..., None] * mn.repeat_interleave(32).float()
        )
    else:
        lanes = codes.reshape(n, g, 2, 4, 32)
        low = (lanes[:, :, :, :2] & 15) | ((lanes[:, :, :, 2:] & 15) << 4)
        records[:, :, :128] = low.flatten(2)
        high = lanes >> 4
        records[:, :, 128:192] = (
            high[:, :, :, 0]
            | (high[:, :, :, 1] << 2)
            | (high[:, :, :, 2] << 4)
            | (high[:, :, :, 3] << 6)
        ).flatten(2)
        ss = torch.randint(-7, 8, (n, g, 16), dtype=torch.int8)
        records[:, :, 192:208] = ss.view(torch.uint8)
        records[:, :, 208:] = d.unsqueeze(-1).view(torch.uint8)
        weight = (
            d.float()[..., None] * ss.repeat_interleave(16, -1) * (codes.float() - 32)
        )
    return case(
        (records, x), (weight.double() * activations.double()).sum((1, 2)).float()
    )


def pack_nibbles(codes, order):
    lanes = codes.reshape(*codes.shape[:-1], -1, 8)
    return (lanes.long() << (order * 4)).sum(-1).int().contiguous()


def quant_case(name, dtype):
    if name in ("q4_projection", "q6k_gemv"):
        return ggml_case(name == "q4_projection")
    if name in ("awq_int4_gemm", "gptq_int4_gemm"):
        x = normal(3, 16, dtype=F16)
        scales = normal(2, 16, dtype=F16)
        weights = torch.randint(0, 16, (16, 16))
        zero = torch.randint(1, 15, (2, 16))
        lanes = torch.arange(8)
        awq = name.startswith("awq")
        groups = torch.arange(16) // 8 if awq else torch.arange(16) % 2
        order = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7]) if awq else lanes
        w = (
            pack_nibbles(weights, order)
            if awq
            else pack_nibbles(weights.T, lanes).T.contiguous()
        )
        z = pack_nibbles(zero if awq else zero - 1, order)
        rhs = ((weights - zero[groups]).float() * scales[groups].float()).half()
        inputs = (x, w, scales, z) if awq else (x, w, scales, z, groups.int())
        return case(inputs, (x.float() @ rhs.float()).half())
    if name in ("fp8_gemm", "mxfp4_gemm"):
        sa = torch.randint(125, 130, (3, 2), dtype=torch.uint8)
        sb = torch.randint(125, 130, (2, 4), dtype=torch.uint8)
        if name == "fp8_gemm":
            a = normal(3, 2, 32).to(torch.float8_e4m3fn)
            b = normal(2, 32, 4).to(torch.float8_e4m3fn)
            da, db = a.float(), b.float()
        else:
            lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
            lut = torch.cat((lut, -lut))
            left = torch.randint(16, (3, 2, 32), dtype=torch.uint8)
            right = torch.randint(16, (2, 32, 4), dtype=torch.uint8)
            a = left[..., ::2] | (left[..., 1::2] << 4)
            b = right[:, ::2] | (right[:, 1::2] << 4)
            da, db = lut[left.long()], lut[right.long()]
        da = da * torch.exp2(sa.float() - 127)[..., None]
        db = db * torch.exp2(sb.float() - 127)[:, None, :]
        return case((a, sa, b, sb, 32), torch.einsum("mgk,gkn->mn", da, db))


@lru_cache(maxsize=None)
def make_case(label):
    obj = OBJECTS[label]
    kernel = (
        next((s[1] for s in obj.steps if s[0] == "call"), None)
        if isinstance(obj, Program)
        else obj
    )
    first = formals(kernel)[0]
    dtype = {"i32": INT, "bf16": BF, "f16": F16}.get(first.get("dtype_default", first["dtype"]), F32)
    if label in VARIANT_DTYPES:
        dtype = VARIANT_DTYPES[label][1]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(370)
        for factory in (
            row_case,
            norm_case,
            attention_case,
            split_case,
            indexing_case,
            matrix_case,
            recurrence_case,
            quant_case,
        ):
            result = factory(obj.name, dtype)
            if result is not None:
                return result
    raise AssertionError(f"missing corpus oracle for {label}")


@pytest.fixture(scope="module")
def corpus_compiler():
    with Compiler(resolve_compiler_library()) as compiler:
        compiler.configuration = compiler.describe()["configuration"]
        yield compiler


def test_inventory():
    assert sum(isinstance(x, I.Definition) for x in OBJECTS.values()) == 95
    assert sum(isinstance(x, Program) for x in OBJECTS.values()) == 22
    for label in OBJECTS:
        assert make_case(label).expected


def compile_bangc(compiler, kernel, values):
    signature = formals(kernel)
    dims, constants, facts = {}, {}, []
    for arg, value in zip(signature, values, strict=True):
        if arg.get("constexpr"):
            constants[arg["name"]] = value
        elif isinstance(value, torch.Tensor):
            facts.append(dict(shape=list(value.shape), strides=list(value.stride())))
            bind_view(arg, describe_dtype(value.dtype), value.shape, dims)
        elif isinstance(value, int) and not isinstance(value, bool):
            facts.append({"scalar": value})
        else:
            facts.append(None)
    options = dict(target_options("bangc"), arguments=facts)
    root = I.canonical_ir(kernel, dimensions=dims, **constants)
    from intentdsl.cache import compile_cached

    package, _, _ = compile_cached(compiler, root, "bangc", {"options": options}, {})
    artifact = json.loads(package)
    assert artifact["rows"] and "__mlu_global__" in artifact["source"]
    sdk = Path(os.environ.get("NEUWARE_HOME", "/usr/local/neuware"))
    cncc = (
        os.environ.get("INTENT_BANGC_CNCC") or shutil.which("cncc") or sdk / "bin/cncc"
    )
    binary = shutil.which(str(cncc))
    if binary:
        disk = compiler.runtime("kir", "cache.disk")
        stat = Path(binary).stat()
        # Object generation needs the SDK but does not need an MLU or torch_mlu.
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp, "kernel.mlu")
            src.write_text(artifact["source"])
            for row in artifact["rows"]:
                flags = [
                    f"-DINTENT_TILE_{key}={row[field]}"
                    for key, field in (
                        ("R", "rows"),
                        ("W", "width"),
                        ("P", "pitch"),
                        ("BYTES", "bytes"),
                    )
                ]
                command = [
                    binary, f"--neuware-path={sdk}", "--bang-mlu-arch=mtp_372",
                    "-std=c++14", "-O2", "-ffp-contract=" + artifact.get("fp_contract", "off"),
                    *flags, "-c",
                ]
                key = disk.cache_key([artifact["source"], command, stat.st_mtime_ns, stat.st_size])
                cache = disk.FileCacheManager(key, namespace="bangc-objects")
                if cache.get_file("kernel.o") is None:
                    obj = Path(tmp, "kernel.o")
                    subprocess.run([*command, src, "-o", obj], check=True)
                    cache.put(obj.read_bytes(), "kernel.o")


def execute(label, backend, compiler):
    obj = OBJECTS[label]
    spec = make_case(label)
    device = "cuda" if backend in ("triton", "cutile") else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if backend == "mojo" and not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    if backend in ("weft", "triton", "cutile"):
        pytest.importorskip({"weft": "weft_core", "triton": "triton", "cutile": "cuda.tile"}[backend])
    args = tuple(
        x.to(device).clone() if isinstance(x, torch.Tensor) else x for x in spec.args
    )
    if isinstance(obj, Program):
        if backend == "bangc":
            values = obj.signature.bind(*args)
            values.apply_defaults()
            for kind, kernel, actual in obj.walk(
                values.arguments,
                lambda shape, dtype: torch.empty(shape, dtype=torch_dtype(dtype)),
            ):
                if kind == "call":
                    compile_bangc(compiler, kernel, actual)
            return
        actual = I.jit(obj, backend=backend)(*args)
        actual = actual if isinstance(actual, tuple) else (actual,)
    else:
        inputs, refs = iter(args), iter(spec.expected)
        values, supplied, actual = [], [], []
        for desc in formals(obj):
            direction = desc["direction"]
            if direction in ("InOut", "Out"):
                ref = next(refs)
            if direction == "Out":
                value = torch.full(
                    ref.shape,
                    float("nan") if ref.is_floating_point() else -17,
                    device=device,
                    dtype=ref.dtype,
                )
                supplied.append(value)
            else:
                value = next(inputs)
            values.append(value)
            if direction in ("InOut", "Out"):
                actual.append(value)
        assert list(inputs) == [] and list(refs) == []
        if backend == "bangc":
            compile_bangc(compiler, obj, values)
            return
        launch = I.jit(obj, backend=backend).prepare(*args, outputs=tuple(supplied))
        launch.execute()
    for i, (observed, expected) in enumerate(zip(actual, spec.expected, strict=True)):
        got = observed.cpu()
        if (obj.name, i) in (("place_routes", 1), ("moe_alignment_into", 0)):
            # Atomic tickets may permute tokens within a single expert.
            got = got.clone()
            flat = spec.args[0].flatten()
            offset = 0
            for n in flat.bincount(minlength=4).tolist():
                got[offset : offset + n] = got[offset : offset + n].sort().values
                offset += (n + 2) // 3 * 3
        tol = {F16: (0.002, 0.001), BF: (0.012, 0.004), F32: (3e-5, 2e-5)}.get(
            expected.dtype, (0, 0)
        )
        torch.testing.assert_close(got, expected, rtol=tol[0], atol=tol[1])


@pytest.mark.parametrize("label", ["attention", "attention_training._training_head"])
@pytest.mark.parametrize("kv_heads", [1, 2], ids=["grouped", "equal-heads"])
@pytest.mark.parametrize("backend", EXITS)
def test_dynamic_attention_condition(label, kv_heads, backend):
    # Public JIT specializes both head counts. Also exercise the boundary where
    # the shapes are known to the target but the KIR function type is dynamic.
    shapes = [(2, 2, 3, 4), (2, kv_heads, 5, 4), (2, kv_heads, 5, 3), (2, 2, 3, 3)]
    if label != "attention":
        shapes.append((2, 2, 3))
    stage = "cpu@formed" if backend in ("weft", "mojo") else "block@formed"
    compile_package(OBJECTS[label], [*shapes, None], backend, through=stage)


@pytest.mark.parametrize("label", ["sliding_window_attention", "alibi_attention"])
def test_mojo_attention_replay(label):
    if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    sliding = label == "sliding_window_attention"
    dtype = F16 if sliding else BF
    seq, depth = 32, 64
    q = torch.zeros((1, 4, seq, depth), dtype=dtype)
    k = torch.zeros((1, 1, seq, depth), dtype=dtype)
    positions = torch.arange(seq)
    if sliding:
        window = 4
        v = positions.to(dtype).view(1, 1, seq, 1).expand_as(k).contiguous()
        expected = (positions + (positions - window + 1).clamp_min(0)) / 2
        expected = expected.to(dtype).view(1, 1, seq, 1).expand_as(q)
        args = (q, k, v, 0.125, window)
    else:
        # A valid NaN score reaches every output column. The weight
        # exp(-91.5) is BF16 subnormal, whereas exp(-122) rounds to zero.
        q[0, 0, 1, 0] = torch.nan
        v = torch.ones_like(k)
        v[0, 0, 0, 0] = -torch.inf
        expected = torch.ones_like(q)
        expected[..., :4, 0] = -torch.inf
        expected[..., 4:, 0] = torch.nan
        expected[0, 0, 1] = torch.nan
        args = (q, k, v, torch.full((4,), 30.5), 0.125)
    actual = I.jit(OBJECTS[label], backend="mojo")(*args)
    if not sliding:
        # The BF16 dot may flush exp(-91.5) to zero, producing NaN at row 3.
        expected[..., 3, 0] = expected[..., 3, 0].masked_fill(
            actual[..., 3, 0].isnan(), torch.nan
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("backend", ["weft", "triton", "cutile"])
@pytest.mark.parametrize("label", ["sliding_window_attention", "alibi_attention"])
def test_attention_masked_nonfinite_values(backend, label):
    device = "cpu" if backend == "weft" else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip({"weft": "weft_core", "triton": "triton", "cutile": "cuda.tile"}[backend])
    sliding = label == "sliding_window_attention"
    dtype = F16 if sliding else BF
    seq = 256 if sliding and backend == "weft" else 259
    depth, window = 64, 17
    q = torch.zeros((1, 4, seq, depth), dtype=dtype, device=device)
    k = torch.zeros((1, 1, seq, depth), dtype=dtype, device=device)
    v = torch.ones_like(k)
    v[..., 0, 0] = -torch.inf
    v[..., -1, 1] = torch.nan
    v[..., -1, 2] = torch.inf
    extra = (0.125, window) if sliding else (torch.full((4,), 2., device=device), 0.125)
    actual = I.jit(OBJECTS[label], backend=backend)(q, k, v, *extra)
    # The final key lies in a skipped block for early query rows: 0 * Inf is NaN.
    assert actual[..., :-1, 2].isnan().all()
    assert actual[..., -1, 2].isposinf().all()
    assert actual[..., 1].isnan().all()
    assert actual[..., :window, 0].isneginf().all()
    assert actual[..., seq // 2:, 0].isnan().all()


@pytest.mark.parametrize("backend", EXITS)
@pytest.mark.parametrize("label", OBJECTS)
def test_full_corpus(label, backend, corpus_compiler):
    execute(label, backend, corpus_compiler)
