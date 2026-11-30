"""Native BANG C kernel emitter and cached launcher for composed 2D sibling folds."""

from __future__ import annotations

import hashlib
from pathlib import Path
from threading import RLock
import torch
from runtime.kir.binding.completion import PreparedLaunch
from runtime.bangc.cache.native import Native


_COMPILED_CACHE = {}
_CACHE_LOCK = RLock()

_CTYPE = {"bf16": "unsigned short", "f16": "half", "f32": "float"}
_ELEM_BYTES = {"bf16": 2, "f16": 2, "f32": 4}


def _kernel_source(filename: str) -> str:
    p = Path(__file__).resolve().parents[1] / "kernels" / filename
    return p.read_text(encoding="utf-8")


def _render_source(views, plan) -> tuple[str, list[dict]]:
    R = plan["rows"]
    C = plan["cols"]
    P = plan["pitch"]
    B = plan["batch"]
    db = plan["double_buffer"]
    active_tasks = plan["active_tasks"]
    merge_chunk = plan["merge_chunk"]
    nodes = plan["nodes"]
    kinds = plan["kinds"]
    vec_color = plan["vec_color"]
    num_colors = plan["num_colors"]
    extra_math_vecs = plan["extra_math_vecs"]
    needs_bf16_narrow = plan["needs_bf16_narrow"]
    elem2d_slots = plan["elem2d_slots"]
    col1d_slots = plan["col1d_slots"]
    kept_row_stores = plan["kept_row_stores"]
    slice_stores = plan["slice_stores"]
    col_red_vecs = plan["col_red_vecs"]
    col_stores = plan["col_stores"]

    direct_slice_trunc = {}
    node_use_count = {i: 0 for i in range(len(nodes))}
    for node in nodes:
        for arg in node[1:]:
            if isinstance(arg, int) and arg in node_use_count:
                node_use_count[arg] += 1
    for vid in col_red_vecs:
        node_use_count[vid] = node_use_count.get(vid, 0) + 1
    for s_idx, (_, _, vid) in enumerate(slice_stores):
        node_use_count[vid] = node_use_count.get(vid, 0) + 1

    for s_idx, (_, dt, vid) in enumerate(slice_stores):
        if nodes[vid][0] in ("trunc_bf16", "trunc_f16") and node_use_count[vid] == 1:
            direct_slice_trunc[vid] = s_idx

    uses_bf16 = (
        any(v is not None and v.dtype == "bf16" for v in views)
        or needs_bf16_narrow
    )
    uses_f16_narrow = any(n[0] == "trunc_f16" for n in nodes)
    uses_div_rn_vec = any(kinds[i] == "row_vec" and nodes[i][0] == "divf_rn" for i in range(len(nodes)))
    uses_div_arcp_vec = any(kinds[i] == "row_vec" and nodes[i][0] == "divf_arcp" and kinds[nodes[i][2]] == "row_vec" for i in range(len(nodes)))
    uses_exp_vec = any(kinds[i] == "row_vec" and nodes[i][0] in ("exp_u10", "exp_afn") for i in range(len(nodes)))

    includes = [
        "#include <bang.h>",
        "#include <cnrt.h>",
        "#include <math.h>",
        _kernel_source("reduce.mlu"),
    ]
    if uses_bf16:
        includes.append(_kernel_source("bf16.mlu"))
    if uses_f16_narrow:
        includes.append(_kernel_source("half.mlu"))
    if uses_exp_vec:
        includes.append(_kernel_source("exp.mlu"))
    if uses_div_rn_vec:
        includes.append(_kernel_source("certified_div.mlu"))
    if uses_div_arcp_vec:
        includes.append(_kernel_source("guarded_reciprocal.mlu"))

    includes.append(
        "__mlu_func__ float sib_from_bits(unsigned u) {\n"
        "  union { unsigned u; float f; } x = {u};\n"
        "  return x.f;\n"
        "}"
    )

    abi = []
    params = []
    call_args = []
    written_slots = (
        {u for u, _, _ in kept_row_stores}
        | {u for u, _, _ in slice_stores}
        | {u for u, _, _ in col_stores}
    )
    for i, v in enumerate(views):
        if v is None:
            abi.append({"name": f"a{i}", "dtype": "f32", "dims": [], "direction": "Scalar"})
            params.append(f"float a{i}")
            call_args.append(f"a{i}")
        else:
            dims = [f"d{k}" for k in range(len(v.shape))]
            abi.append({
                "name": f"a{i}",
                "dtype": v.dtype,
                "dims": dims,
                "direction": "Out" if i in written_slots else "In",
            })
            ct = _CTYPE[v.dtype]
            params.append(f"{ct} *a{i}")
            call_args.append(f"a{i}")
            for k in range(len(v.shape)):
                params.append(f"long long a{i}_d{k}")
                call_args.append(f"a{i}_d{k}")
            for k in range(len(v.shape)):
                params.append(f"long long a{i}_s{k}")
                call_args.append(f"a{i}_s{k}")

    for k in range(len(col_red_vecs)):
        abi.append({"name": f"part{k}", "dtype": "f32", "dims": ["T", "C"], "direction": "Out"})
        params.append(f"float *part_g{k}")
        call_args.append(f"part_g{k}")
        for tag in ("d0", "d1", "s0", "s1"):
            params.append(f"long long part_g{k}_{tag}")
            call_args.append(f"part_g{k}_{tag}")

    params_tail = ["long long M", "long long N", "long long grid"]
    param_sig = ", ".join(params + params_tail)
    fwd_sig = ", ".join(call_args + ["M", "N", "grid"])

    lines = list(includes)
    lines.append(f"__mlu_global__ void tile_rows({param_sig}) {{")
    stages = 2 if db else 1

    # NRAM declarations (128-byte aligned).
    for u in col1d_slots:
        dt = views[u].dtype
        if dt != "f32":
            lines.append(f"  __nram__ {_CTYPE[dt]} craw_{u}[{P}] __attribute__((aligned(128)));")
    for nid, node in enumerate(nodes):
        if kinds[nid] == "col_vec" and not (node[0] == "col1d" and node[2] != "f32"):
            lines.append(f"  __nram__ float cvec_{nid}[{P}] __attribute__((aligned(128)));")
    for k in range(len(col_red_vecs)):
        lines.append(f"  __nram__ float part_l{k}[{P}] __attribute__((aligned(128)));")
    for u in elem2d_slots:
        ct = _CTYPE[views[u].dtype]
        lines.append(f"  __nram__ {ct} in_{u}[{stages}][{B * P}] __attribute__((aligned(128)));")
    for s_idx, (_, dt, _) in enumerate(slice_stores):
        ct = _CTYPE[dt]
        lines.append(f"  __nram__ {ct} out_{s_idx}[{stages}][{B * P}] __attribute__((aligned(128)));")
    for cid in range(num_colors):
        lines.append(f"  __nram__ float vbuf_{cid}[{B * P}] __attribute__((aligned(128)));")
    if extra_math_vecs > 0:
        lines.append(f"  __nram__ float math_sc[{extra_math_vecs * B * P}] __attribute__((aligned(128)));")
    if needs_bf16_narrow:
        lines.append(f"  __nram__ unsigned short u16_sc[{B * P}] __attribute__((aligned(128)));")
    lines.append(f"  __nram__ float red_sc[{max(64, B * 64)}] __attribute__((aligned(128)));")

    for nid in range(len(nodes)):
        if kinds[nid] == "const_scalar":
            op = nodes[nid][0]
            if op == "bits":
                lines.append(f"  const float cs_{nid} = sib_from_bits({nodes[nid][1]}u);")
            elif op == "scalar":
                lines.append(f"  const float cs_{nid} = a{nodes[nid][1]};")
        elif kinds[nid] == "row_scalar":
            lines.append(f"  float rs_{nid}[{B}];")

    lines.append(f"  if ((int)taskId >= {active_tasks}) return;")
    for k in range(len(col_red_vecs)):
        lines.append(f"  __bang_write_value(part_l{k}, {P}, 0.0f);")

    # Core-invariant col_vec evaluation once before row loop.
    for u in col1d_slots:
        dt = views[u].dtype
        eb = _ELEM_BYTES[dt]
        dst = f"craw_{u}" if dt != "f32" else None
        if dst is not None:
            if C < P:
                lines.append(f"  __bang_write_value((short *){dst}, {P}, (short)0);")
            lines.append(f"  __memcpy({dst}, a{u}, {C * eb}, GDRAM2NRAM);")
    lines.append("  __sync_io();")

    for nid, node in enumerate(nodes):
        if kinds[nid] != "col_vec":
            continue
        op = node[0]
        if op == "col1d":
            u, dt = node[1], node[2]
            if dt == "f32":
                if C < P:
                    lines.append(f"  __bang_write_value(cvec_{nid}, {P}, 0.0f);")
                lines.append(f"  __memcpy(cvec_{nid}, a{u}, {C * 4}, GDRAM2NRAM);")
                lines.append("  __sync_io();")
        elif op == "extf":
            sub = node[1]
            assert nodes[sub][0] == "col1d"
            u, dt = nodes[sub][1], nodes[sub][2]
            if dt == "bf16":
                lines.append(f"  widen_bf16_tile(cvec_{nid}, craw_{u}, {P});")
            else:
                lines.append(f"  __bang_half2float(cvec_{nid}, craw_{u}, {P});")
        elif op in ("addf", "subf", "mulf"):
            a_id, b_id = node[1], node[2]
            ka, kb = kinds[a_id], kinds[b_id]
            bop = {"addf": "add", "subf": "sub", "mulf": "mul"}[op]
            if ka == "col_vec" and kb == "col_vec":
                lines.append(f"  __bang_{bop}(cvec_{nid}, cvec_{a_id}, cvec_{b_id}, {P});")
            elif ka == "col_vec":
                sc = f"cs_{b_id}"
                if op == "subf":
                    lines.append(f"  __bang_add_scalar(cvec_{nid}, cvec_{a_id}, -({sc}), {P});")
                else:
                    lines.append(f"  __bang_{bop}_scalar(cvec_{nid}, cvec_{a_id}, {sc}, {P});")
            else:
                sc = f"cs_{a_id}"
                if op == "subf":
                    lines.append(f"  __bang_mul_scalar(cvec_{nid}, cvec_{b_id}, -1.0f, {P});")
                    lines.append(f"  __bang_add_scalar(cvec_{nid}, cvec_{nid}, {sc}, {P});")
                else:
                    lines.append(f"  __bang_{bop}_scalar(cvec_{nid}, cvec_{b_id}, {sc}, {P});")
    lines.append("  __sync_compute();")

    # Row block range owned by this task.
    total_batches = (R + B - 1) // B
    batches_per_task = (total_batches + active_tasks - 1) // active_tasks
    lines.append(f"  int r_begin = (int)taskId * {batches_per_task * B};")
    lines.append(f"  int r_end = r_begin + {batches_per_task * B};")
    lines.append(f"  if (r_end > {R}) r_end = {R};")
    lines.append("  if (r_begin < r_end) {")
    lines.append(f"    int total_steps = (r_end - r_begin + {B - 1}) / {B};")

    def emit_load_inputs(slot_expr: str, r0_expr: str, rows_expr: str, async_dma: bool) -> list[str]:
        out = []
        fn = "__memcpy_async" if async_dma else "__memcpy"
        for u in elem2d_slots:
            eb = _ELEM_BYTES[views[u].dtype]
            if C == P:
                out.append(
                    f"      {fn}(in_{u}[{slot_expr}], a{u} + (long long)({r0_expr}) * {C}, ({rows_expr}) * {C * eb}, GDRAM2NRAM);"
                )
            else:
                out.append(
                    f"      if (({rows_expr}) == 1) {fn}(in_{u}[{slot_expr}], a{u} + (long long)({r0_expr}) * {C}, {C * eb}, GDRAM2NRAM);"
                    f" else {fn}(in_{u}[{slot_expr}], a{u} + (long long)({r0_expr}) * {C}, {C * eb}, GDRAM2NRAM, {P * eb}, {C * eb}, ({rows_expr}) - 1);"
                )
        return out

    def emit_store_outputs(slot_expr: str, r0_expr: str, rows_expr: str, async_dma: bool) -> list[str]:
        out = []
        fn = "__memcpy_async" if async_dma else "__memcpy"
        for s_idx, (dst_u, dt, _) in enumerate(slice_stores):
            eb = _ELEM_BYTES[dt]
            if C == P:
                out.append(
                    f"      {fn}(a{dst_u} + (long long)({r0_expr}) * {C}, out_{s_idx}[{slot_expr}], ({rows_expr}) * {C * eb}, NRAM2GDRAM);"
                )
            else:
                out.append(
                    f"      if (({rows_expr}) == 1) {fn}(a{dst_u} + (long long)({r0_expr}) * {C}, out_{s_idx}[{slot_expr}], {C * eb}, NRAM2GDRAM);"
                    f" else {fn}(a{dst_u} + (long long)({r0_expr}) * {C}, out_{s_idx}[{slot_expr}], {C * eb}, NRAM2GDRAM, {C * eb}, {P * eb}, ({rows_expr}) - 1);"
                )
        return out

    def sc_ref(nid: int, h_var: str = "h") -> str:
        return f"cs_{nid}" if kinds[nid] == "const_scalar" else f"rs_{nid}[{h_var}]"

    def vec_ptr(nid: int, slot_expr: str = "slot") -> str:
        if nodes[nid][0] == "elem2d":
            return f"in_{nodes[nid][1]}[{slot_expr}]"
        if nid in direct_slice_trunc:
            return f"out_{direct_slice_trunc[nid]}[{slot_expr}]"
        return f"vbuf_{vec_color[nid]}"

    def emit_compute_batch() -> list[str]:
        body = [f"      int lanes = cur_rows * {P};"]
        for nid, node in enumerate(nodes):
            k = kinds[nid]
            op = node[0]
            if k in ("const_scalar", "col_vec", "col_out_scalar"):
                continue
            if k == "row_scalar":
                if op == "row_red":
                    alg, vid = node[1], node[2]
                    vp = vec_ptr(vid)
                    if C < P:
                        pad_val = "0.0f" if alg == "sum" else "-INFINITY"
                        body.append(
                            f"      for (int h = 0; h < cur_rows; ++h) for (int c = {C}; c < {P}; ++c) ({vp})[h * {P} + c] = {pad_val};"
                        )
                    fn_red = "group_sum" if alg == "sum" else "group_max_num"
                    body.append(f"      {fn_red}(rs_{nid}, red_sc, {vp}, cur_rows, {P}, {C});")
                elif op == "row1d":
                    u, dt = node[1], node[2]
                    if dt == "f32":
                        body.append(f"      for (int h = 0; h < cur_rows; ++h) rs_{nid}[h] = a{u}[r0 + h];")
                    elif dt == "bf16":
                        body.append(f"      for (int h = 0; h < cur_rows; ++h) rs_{nid}[h] = widen_bf16(a{u}[r0 + h]);")
                    else:
                        body.append(f"      for (int h = 0; h < cur_rows; ++h) rs_{nid}[h] = (float)(a{u}[r0 + h]);")
                elif op in ("addf", "subf", "mulf"):
                    sym = {"addf": "+", "subf": "-", "mulf": "*"}[op]
                    body.append(
                        f"      for (int h = 0; h < cur_rows; ++h) rs_{nid}[h] = ({sc_ref(node[1])}) {sym} ({sc_ref(node[2])});"
                    )
                elif op == "divf_rn":
                    body.append(
                        f"      for (int h = 0; h < cur_rows; ++h) rs_{nid}[h] = __cn_scalar_div_f32_rn({sc_ref(node[1])}, {sc_ref(node[2])});"
                    )
                elif op == "divf_arcp":
                    body.append(
                        f"      for (int h = 0; h < cur_rows; ++h) rs_{nid}[h] = ({sc_ref(node[1])}) * __cn_scalar_div_f32_rn(1.0f, {sc_ref(node[2])});"
                    )
                elif op == "sqrt_rn":
                    body.append(
                        f"      for (int h = 0; h < cur_rows; ++h) rs_{nid}[h] = sqrtf({sc_ref(node[1])});"
                    )
                elif op in ("exp_u10", "exp_afn"):
                    body.append(
                        f"      for (int h = 0; h < cur_rows; ++h) rs_{nid}[h] = expf({sc_ref(node[1])});"
                    )
                continue

            # k == "row_vec"
            if op == "elem2d":
                continue
            dst = vec_ptr(nid)
            if op == "extf":
                sub = node[1]
                src = vec_ptr(sub)
                dt = nodes[sub][2]
                if dt == "bf16":
                    body.append(f"      widen_bf16_tile({dst}, {src}, lanes);")
                else:
                    body.append(f"      __bang_half2float({dst}, {src}, lanes);")
            elif op == "splat_vec":
                sub = node[1]
                sk = kinds[sub]
                if sk == "const_scalar":
                    body.append(f"      __bang_write_value({dst}, lanes, cs_{sub});")
                elif sk == "row_scalar":
                    body.append(f"      for (int h = 0; h < cur_rows; ++h) __bang_write_value({dst} + h * {P}, {P}, rs_{sub}[h]);")
                else:
                    body.append(f"      for (int h = 0; h < cur_rows; ++h) __memcpy({dst} + h * {P}, cvec_{sub}, {P * 4}, NRAM2NRAM);")
            elif op == "trunc_bf16":
                src = vec_ptr(node[1])
                if C == P:
                    body.append(f"      narrow_bf16_tile_fast({dst}, {src}, u16_sc, cur_rows * {C}, lanes);")
                else:
                    body.append(
                        f"      for (int h = 0; h < cur_rows; ++h) narrow_bf16_tile_fast({dst} + h * {P}, {src} + h * {P}, u16_sc, {C}, {P});"
                    )
            elif op == "trunc_f16":
                src = vec_ptr(node[1])
                body.append(f"      narrow_half_rn({dst}, {src}, lanes);")
            elif op in ("exp_u10", "exp_afn"):
                src = vec_ptr(node[1])
                fn_exp = "row_exp_afn" if op == "exp_afn" else "row_exp"
                body.append(f"      {fn_exp}({dst}, math_sc, {src}, lanes, lanes);")
            elif op in ("addf", "subf", "mulf"):
                a_id, b_id = node[1], node[2]
                ka, kb = kinds[a_id], kinds[b_id]
                bop = {"addf": "add", "subf": "sub", "mulf": "mul"}[op]
                if ka == "row_vec" and kb == "row_vec":
                    body.append(f"      __bang_{bop}({dst}, {vec_ptr(a_id)}, {vec_ptr(b_id)}, lanes);")
                elif ka == "row_vec" and kb == "const_scalar":
                    if op == "subf":
                        body.append(f"      __bang_add_scalar({dst}, {vec_ptr(a_id)}, -(cs_{b_id}), lanes);")
                    else:
                        body.append(f"      __bang_{bop}_scalar({dst}, {vec_ptr(a_id)}, cs_{b_id}, lanes);")
                elif ka == "const_scalar" and kb == "row_vec":
                    if op == "subf":
                        body.append(f"      __bang_mul_scalar({dst}, {vec_ptr(b_id)}, -1.0f, lanes);")
                        body.append(f"      __bang_add_scalar({dst}, {dst}, cs_{a_id}, lanes);")
                    else:
                        body.append(f"      __bang_{bop}_scalar({dst}, {vec_ptr(b_id)}, cs_{a_id}, lanes);")
                elif ka == "row_vec" and kb == "row_scalar":
                    if op == "subf":
                        body.append(
                            f"      for (int h = 0; h < cur_rows; ++h) __bang_add_scalar({dst} + h * {P}, {vec_ptr(a_id)} + h * {P}, -rs_{b_id}[h], {P});"
                        )
                    else:
                        body.append(
                            f"      for (int h = 0; h < cur_rows; ++h) __bang_{bop}_scalar({dst} + h * {P}, {vec_ptr(a_id)} + h * {P}, rs_{b_id}[h], {P});"
                        )
                elif ka == "row_scalar" and kb == "row_vec":
                    if op == "subf":
                        body.append(
                            f"      for (int h = 0; h < cur_rows; ++h) {{ __bang_mul_scalar({dst} + h * {P}, {vec_ptr(b_id)} + h * {P}, -1.0f, {P}); __bang_add_scalar({dst} + h * {P}, {dst} + h * {P}, rs_{a_id}[h], {P}); }}"
                        )
                    else:
                        body.append(
                            f"      for (int h = 0; h < cur_rows; ++h) __bang_{bop}_scalar({dst} + h * {P}, {vec_ptr(b_id)} + h * {P}, rs_{a_id}[h], {P});"
                        )
                elif ka == "row_vec" and kb == "col_vec":
                    body.append(
                        f"      for (int h = 0; h < cur_rows; ++h) __bang_{bop}({dst} + h * {P}, {vec_ptr(a_id)} + h * {P}, cvec_{b_id}, {P});"
                    )
                elif ka == "col_vec" and kb == "row_vec":
                    body.append(
                        f"      for (int h = 0; h < cur_rows; ++h) __bang_{bop}({dst} + h * {P}, cvec_{a_id}, {vec_ptr(b_id)} + h * {P}, {P});"
                    )
            elif op == "divf_rn":
                a_id, b_id = node[1], node[2]
                ka, kb = kinds[a_id], kinds[b_id]
                if ka == "row_vec" and kb == "row_vec":
                    body.append(f"      certified_div_rn({dst}, {vec_ptr(a_id)}, {vec_ptr(b_id)}, math_sc, cur_rows * {C}, lanes);")
                elif ka == "row_vec" and kb in ("const_scalar", "row_scalar"):
                    body.append(
                        f"      for (int h = 0; h < cur_rows; ++h) certified_div_rn({dst} + h * {P}, {vec_ptr(a_id)} + h * {P}, {sc_ref(b_id)}, math_sc, {C}, {P});"
                    )
                else:
                    body.append(
                        f"      for (int h = 0; h < cur_rows; ++h) certified_div_rn({dst} + h * {P}, {sc_ref(a_id)}, {vec_ptr(b_id)} + h * {P}, math_sc, {C}, {P});"
                    )
            elif op == "divf_arcp":
                a_id, b_id = node[1], node[2]
                ka, kb = kinds[a_id], kinds[b_id]
                if ka == "row_vec" and kb in ("const_scalar", "row_scalar"):
                    body.append(
                        f"      for (int h = 0; h < cur_rows; ++h) __bang_mul_scalar({dst} + h * {P}, {vec_ptr(a_id)} + h * {P}, __cn_scalar_div_f32_rn(1.0f, {sc_ref(b_id)}), {P});"
                    )
                elif ka == "row_vec" and kb == "row_vec":
                    body.append(f"      guarded_reciprocal_product({dst}, {vec_ptr(a_id)}, {vec_ptr(b_id)}, math_sc, cur_rows * {C}, lanes);")
                else:
                    body.append(
                        f"      for (int h = 0; h < cur_rows; ++h) guarded_reciprocal_product({dst} + h * {P}, {sc_ref(a_id)}, {vec_ptr(b_id)} + h * {P}, math_sc, {C}, {P});"
                    )

        for dst_u, _, val_nid in kept_row_stores:
            body.append(f"      for (int h = 0; h < cur_rows; ++h) a{dst_u}[r0 + h] = {sc_ref(val_nid)};")
        for s_idx, (_, dt, vid) in enumerate(slice_stores):
            if vid not in direct_slice_trunc:
                eb = _ELEM_BYTES[dt]
                body.append(f"      __memcpy(out_{s_idx}[slot], {vec_ptr(vid)}, lanes * {eb}, NRAM2NRAM);")
        for k, vid in enumerate(col_red_vecs):
            body.append(f"      for (int h = 0; h < cur_rows; ++h) __bang_add(part_l{k}, part_l{k}, {vec_ptr(vid)} + h * {P}, {P});")
        return body

    if db:
        lines.append(f"    int rows0 = (r_end - r_begin) < {B} ? (r_end - r_begin) : {B};")
        lines.extend(emit_load_inputs("0", "r_begin", "rows0", True))
        lines.append("    int prev_r0 = 0, prev_rows = 0;")
        lines.append("    for (int step = 0; step < total_steps; ++step) {")
        lines.append("      int slot = step & 1;")
        lines.append("      int other = slot ^ 1;")
        lines.append(f"      int r0 = r_begin + step * {B};")
        lines.append(f"      int cur_rows = (r_end - r0) < {B} ? (r_end - r0) : {B};")
        lines.append("      __sync_io();")
        if slice_stores:
            lines.append("      if (step > 0) {")
            lines.extend("  " + ln for ln in emit_store_outputs("other", "prev_r0", "prev_rows", True))
            lines.append("      }")
        lines.append("      if (step + 1 < total_steps) {")
        lines.append(f"        int nr0 = r0 + {B};")
        lines.append(f"        int nrows = (r_end - nr0) < {B} ? (r_end - nr0) : {B};")
        lines.extend("  " + ln for ln in emit_load_inputs("other", "nr0", "nrows", True))
        lines.append("      }")
        lines.extend(emit_compute_batch())
        lines.append("      __sync_compute();")
        lines.append("      prev_r0 = r0; prev_rows = cur_rows;")
        lines.append("    }")
        if slice_stores:
            lines.append("    __sync_io();")
            lines.extend(emit_store_outputs("(total_steps - 1) & 1", "prev_r0", "prev_rows", False))
            lines.append("    __sync_io();")
    else:
        lines.append("    for (int step = 0; step < total_steps; ++step) {")
        lines.append("      int slot = 0;")
        lines.append(f"      int r0 = r_begin + step * {B};")
        lines.append(f"      int cur_rows = (r_end - r0) < {B} ? (r_end - r0) : {B};")
        lines.extend(emit_load_inputs("0", "r0", "cur_rows", False))
        lines.append("      __sync_io();")
        lines.extend(emit_compute_batch())
        lines.append("      __sync_compute();")
        if slice_stores:
            lines.extend(emit_store_outputs("0", "r0", "cur_rows", False))
            lines.append("      __sync_io();")
        lines.append("    }")

    lines.append("  }")
    lines.append("  __sync_compute();")
    for k in range(len(col_red_vecs)):
        lines.append(f"  __memcpy(part_g{k} + (long long)taskId * {C}, part_l{k}, {C * 4}, NRAM2GDRAM);")
    lines.append("}")

    # Merge kernel across active_tasks partials.
    merge_tasks = min(plan["tasks"], max(1, (C + 63) // 64))
    cols_per_task = ((C + merge_tasks - 1) // merge_tasks + 63) // 64 * 64
    lines.append(f"__mlu_global__ void merge_cols({param_sig}) {{")
    lines.append(f"  if ((int)taskId >= {merge_tasks}) return;")
    lines.append(f"  __nram__ float tile_p[{active_tasks * merge_chunk}] __attribute__((aligned(128)));")
    for k in range(len(col_red_vecs)):
        lines.append(f"  __nram__ float acc_{k}[{merge_chunk}] __attribute__((aligned(128)));")
    for nid, node in enumerate(nodes):
        if kinds[nid] == "col_vec":
            lines.append(f"  __nram__ float mcvec_{nid}[{merge_chunk}] __attribute__((aligned(128)));")
            if node[0] == "col1d" and node[2] != "f32":
                lines.append(f"  __nram__ {_CTYPE[node[2]]} mcraw_{nid}[{merge_chunk}] __attribute__((aligned(128)));")
    for s_idx, (_, dt, _) in enumerate(col_stores):
        if dt != "f32":
            lines.append(f"  __nram__ {_CTYPE[dt]} mcout_{s_idx}[{merge_chunk}] __attribute__((aligned(128)));")
            if dt == "bf16":
                lines.append(f"  __nram__ unsigned short mu16_sc[{merge_chunk}] __attribute__((aligned(128)));")

    for nid in range(len(nodes)):
        if kinds[nid] == "const_scalar":
            if nodes[nid][0] == "bits":
                lines.append(f"  const float cs_{nid} = sib_from_bits({nodes[nid][1]}u);")
            else:
                lines.append(f"  const float cs_{nid} = a{nodes[nid][1]};")

    lines.append(f"  int c_begin = (int)taskId * {cols_per_task};")
    lines.append(f"  int c_end = c_begin + {cols_per_task};")
    lines.append(f"  if (c_end > {C}) c_end = {C};")
    lines.append(f"  for (int c0 = c_begin; c0 < c_end; c0 += {merge_chunk}) {{")
    lines.append(f"    int cw = (c_end - c0) < {merge_chunk} ? (c_end - c0) : {merge_chunk};")
    lines.append("    int pad_w = ((cw + 63) / 64) * 64;")
    for k in range(len(col_red_vecs)):
        if active_tasks == 1:
            lines.append(f"    __memcpy(acc_{k}, part_g{k} + c0, cw * 4, GDRAM2NRAM);")
            lines.append("    __sync_io();")
        else:
            lines.append(
                f"    __memcpy(tile_p, part_g{k} + c0, cw * 4, GDRAM2NRAM, pad_w * 4, {C * 4}, {active_tasks - 1});"
            )
            lines.append("    __sync_io();")
            lines.append(
                f"    __bang_sumpool(acc_{k}, tile_p, pad_w, {active_tasks}, 1, {active_tasks}, 1, 1, 1);"
            )
            lines.append("    __sync_compute();")

    # Evaluate any col_stores epilogue expressions.
    needed_epilogue = set()
    def mark_epi(nid: int):
        if nid in needed_epilogue:
            return
        needed_epilogue.add(nid)
        for arg in nodes[nid][1:]:
            if isinstance(arg, int) and arg < len(nodes):
                mark_epi(arg)

    for _, _, vid in col_stores:
        mark_epi(vid)

    epi_bufs = {}
    for nid in sorted(needed_epilogue):
        node = nodes[nid]
        op = node[0]
        if op == "col_red":
            epi_bufs[nid] = f"acc_{node[1]}"
        elif kinds[nid] == "col_vec":
            if op == "col1d":
                u, dt = node[1], node[2]
                if dt == "f32":
                    lines.append(f"    __memcpy(mcvec_{nid}, a{u} + c0, cw * 4, GDRAM2NRAM); __sync_io();")
                else:
                    eb = _ELEM_BYTES[dt]
                    lines.append(f"    __memcpy(mcraw_{nid}, a{u} + c0, cw * {eb}, GDRAM2NRAM); __sync_io();")
                epi_bufs[nid] = f"mcvec_{nid}" if dt == "f32" else f"mcraw_{nid}"
            elif op == "extf":
                sub = node[1]
                dt = nodes[sub][2]
                if dt == "bf16":
                    lines.append(f"    widen_bf16_tile(mcvec_{nid}, {epi_bufs[sub]}, pad_w);")
                else:
                    lines.append(f"    __bang_half2float(mcvec_{nid}, {epi_bufs[sub]}, pad_w);")
                epi_bufs[nid] = f"mcvec_{nid}"
        elif kinds[nid] == "col_out_scalar" and op != "col_red":
            lines.append(f"    __nram__ float mepi_{nid}[{merge_chunk}] __attribute__((aligned(128)));")
            epi_bufs[nid] = f"mepi_{nid}"
            if op in ("addf", "subf", "mulf"):
                a_id, b_id = node[1], node[2]
                ka, kb = kinds[a_id], kinds[b_id]
                bop = {"addf": "add", "subf": "sub", "mulf": "mul"}[op]
                if ka != "const_scalar" and kb != "const_scalar":
                    lines.append(f"    __bang_{bop}(mepi_{nid}, {epi_bufs[a_id]}, {epi_bufs[b_id]}, pad_w);")
                elif ka != "const_scalar":
                    if op == "subf":
                        lines.append(f"    __bang_add_scalar(mepi_{nid}, {epi_bufs[a_id]}, -(cs_{b_id}), pad_w);")
                    else:
                        lines.append(f"    __bang_{bop}_scalar(mepi_{nid}, {epi_bufs[a_id]}, cs_{b_id}, pad_w);")
                else:
                    if op == "subf":
                        lines.append(f"    __bang_mul_scalar(mepi_{nid}, {epi_bufs[b_id]}, -1.0f, pad_w); __bang_add_scalar(mepi_{nid}, mepi_{nid}, cs_{a_id}, pad_w);")
                    else:
                        lines.append(f"    __bang_{bop}_scalar(mepi_{nid}, {epi_bufs[b_id]}, cs_{a_id}, pad_w);")
            elif op == "trunc_bf16":
                pass
            elif op == "trunc_f16":
                pass

    lines.append("    __sync_compute();")
    for s_idx, (dst_u, dt, vid) in enumerate(col_stores):
        if dt == "f32":
            lines.append(f"    __memcpy(a{dst_u} + c0, {epi_bufs[vid]}, cw * 4, NRAM2GDRAM);")
        elif dt == "bf16":
            src_v = epi_bufs[nodes[vid][1]] if nodes[vid][0] == "trunc_bf16" else epi_bufs[vid]
            lines.append(f"    narrow_bf16_tile_fast(mcout_{s_idx}, {src_v}, mu16_sc, cw, pad_w); __sync_compute();")
            lines.append(f"    __memcpy(a{dst_u} + c0, mcout_{s_idx}, cw * 2, NRAM2GDRAM);")
        else:
            src_v = epi_bufs[nodes[vid][1]] if nodes[vid][0] == "trunc_f16" else epi_bufs[vid]
            lines.append(f"    narrow_half_rn(mcout_{s_idx}, {src_v}, pad_w); __sync_compute();")
            lines.append(f"    __memcpy(a{dst_u} + c0, mcout_{s_idx}, cw * 2, NRAM2GDRAM);")
    lines.append("    __sync_io();")
    lines.append("  }")
    lines.append("}")

    # Host launcher executing both kernels back-to-back on the caller's CNRT queue.
    host_sig = ", ".join(params + ["long long M", "long long N", "long long grid", "int cores", "void *queue"])
    lines.append(f'extern "C" int intent_enqueue({host_sig}) {{')
    lines.append("  if (M <= 0 || N <= 0) return 0;")
    lines.append(f"  cnrtDim3_t dim_rows = {{{active_tasks}u, 1u, 1u}};")
    lines.append(f"  tile_rows<<<dim_rows, cnrtFuncTypeBlock, (cnrtQueue_t)queue>>>({fwd_sig});")
    lines.append(f"  cnrtDim3_t dim_merge = {{{merge_tasks}u, 1u, 1u}};")
    lines.append(f"  merge_cols<<<dim_merge, cnrtFuncTypeBlock, (cnrtQueue_t)queue>>>({fwd_sig});")
    lines.append("  return (int)cnrtGetLastError();")
    lines.append("}")
    return "\n".join(lines) + "\n", abi


def _compile_cached(source: str, abi: list[dict], plan: dict) -> tuple[Native, bool]:
    key = (
        hashlib.sha256(source.encode("utf-8")).hexdigest(),
        plan["fp_contract"],
    )
    with _CACHE_LOCK:
        if key in _COMPILED_CACHE:
            return _COMPILED_CACHE[key], True
        row = {
            "id": 0,
            "rows": plan["batch"],
            "width": plan["cols"],
            "pitch": plan["pitch"],
            "bytes": plan["nram_bytes"],
            "tasks": plan["tasks"],
        }
        nat = Native(source, row, abi, cnnl=False, fp_contract=plan["fp_contract"])
        _COMPILED_CACHE[key] = nat
        return nat, False


class BangcSiblingCall(PreparedLaunch):
    """Fused BANG C launch sharing 2D inputs and forwarded row summaries across siblings."""

    def __init__(self, calls, slots, views, plan, device):
        self.calls = calls
        self.slots = tuple(slots)
        self.views = tuple(views)
        self.plan = plan
        self.device = device
        self.source, self.abi = _render_source(self.views, self.plan)
        self.partials = tuple(
            torch.empty((plan["active_tasks"], plan["cols"]), dtype=torch.float32, device=device)
            for _ in plan["col_red_vecs"]
        )
        self._all_values = (*self.slots, *self.partials)
        self._tensors = tuple(v for v in self._all_values if isinstance(v, torch.Tensor))
        self._dev_idx = (
            torch.device(device).index if isinstance(device, (str, torch.device)) else None
        )
        args = []
        for v in self._all_values:
            if isinstance(v, torch.Tensor):
                args.extend((v.data_ptr(), *v.shape, *v.stride()))
            else:
                args.append(float(v))
        self._prefix = (*args, plan["rows"], plan["cols"], plan["active_tasks"], plan["tasks"])
        self._native = None
        self._cache_hit = False

    def compile(self):
        if self._native is not None:
            return
        self._native, self._cache_hit = _compile_cached(self.source, self.abi, self.plan)

    def enqueue(self):
        if self._native is None:
            self.compile()
        if self._dev_idx is not None and torch.mlu.current_device() != self._dev_idx:
            torch.mlu.set_device(self._dev_idx)
        stream = torch.mlu.current_stream(self.device)
        status = self._native.launch(*self._prefix, stream.mlu_stream)
        if status:
            raise RuntimeError(
                f"BANG C composed sibling enqueue on {self.device} failed with CNRT status {status}"
            )
        for t in self._tensors:
            t.record_stream(stream)

    def compilation_report(self):
        return {
            "candidate_count": 1,
            "composed_siblings": True,
            "rows": [
                {
                    "row": 0,
                    "seconds": 0 if self._cache_hit or self._native is None else self._native.seconds,
                    "cache_hit": self._cache_hit,
                }
            ],
            "plan": {
                "batch": self.plan["batch"],
                "double_buffer": self.plan["double_buffer"],
                "active_tasks": self.plan["active_tasks"],
                "nram_bytes": self.plan["nram_bytes"],
                "fused_bytes": self.plan["fused_bytes"],
                "independent_bytes": self.plan["indep_bytes"],
            },
        }

    def tuning_report(self):
        return self.compilation_report()
