"""Cost a shared tile versus recomputation, including partial output traffic."""

import math


def select_schedule(heads, q, k, d, workers, dots, shared, outputs, causal, l2, rates):
    # MKL's LP64 interface takes int dimensions.
    if max(q, k, d, heads * workers, q * d, k * d) >= 2**31 or not l2:
        return None
    nq = sum(o[0] == 0 for o in outputs)
    weights = len({o[3] for o in outputs})
    shorter = min(q, k)
    area = shorter * (shorter + 1) / 2 + (q - shorter) * k if causal else q * k
    throughput, bandwidth, dispatch_ns = rates
    pack_ratio = throughput / bandwidth
    per_call = throughput * dispatch_ns / workers
    base = (
        area * 2 * d * (dots + len(outputs) + shared) / min(heads * max(q, k), workers)
    )
    candidates = []
    for m in (32, 64, 128, 256):
        for n in (32, 64, 128, 256, 512):
            if m > q or n > k:
                continue
            work = m * n * (4 * dots + 2 * weights) + 2 * d * (m + n)
            if work > l2:
                continue
            # A tile intersecting the diagonal still executes dense GEMMs.
            cells = min(q * k, area + shorter * (max(m, n) - 1) / 2) if causal else area
            tiles = math.ceil(q / m) * math.ceil(k / n) * cells / (q * k)
            for order in ("q_outer", "kv_private", "kv_atomic"):
                parts = (
                    1
                    if order == "q_outer"
                    else min(math.ceil(workers / heads), math.ceil(k / n))
                )
                team = min(workers, heads * parts)
                # The outer tile's accumulators stay hot. The other plane's
                # accumulators are visited again only after the inner sweep.
                outer_q = order == "q_outer"
                inner_plane = d * (k * (len(outputs) - nq) if outer_q else q * nq) * 4
                rounds = math.ceil(q / m) if outer_q else math.ceil(k / (n * parts))
                reloads = 2 * max(0, inner_plane + work - l2) * max(0, rounds - 1)
                # Roofline proxy in FP32 operations. Each private partial has
                # one store and one merge read. Atomic updates share cache lines.
                extra = (
                    8 * (parts - 1) * q * d * nq
                    if order == "kv_private"
                    else 64 * tiles * m * d * nq if order == "kv_atomic" else 0
                )
                updates = nq * m + (len(outputs) - nq) * n
                read_rows = nq * n + (len(outputs) - nq) * m
                # FP16 score operands, FP16 update sources, FP32 read/modify/write.
                packed = tiles * d * (2 * dots * (m + n) + 2 * read_rows + 8 * updates)
                cost = (
                    2 * d * cells * (dots + len(outputs))
                    + (packed + extra + reloads) * pack_ratio
                    + tiles * (dots + len(outputs)) * per_call
                ) / team
                candidates.append((cost, order, m, n, parts))
    if not candidates:
        return None
    # Prefer row ownership on equal cost when a worker owns a whole plane.
    cost, order, m, n, parts = min(candidates, key=lambda x: (x[0], x[1] != "q_outer"))
    if cost >= base:
        return None
    return dict(
        order=order,
        m=m,
        n=n,
        parts=parts,
        planes=heads,
        q=q,
        k=k,
        d=d,
        workers=workers,
        causal=causal,
        gemms=dots + len(outputs),
        recompute_cost=base,
        shared_cost=cost,
    )
