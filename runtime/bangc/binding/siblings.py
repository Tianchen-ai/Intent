"""Compose adjacent BANG C row and column-reduction siblings over shared 2D views."""

from __future__ import annotations

import torch
from runtime.kir.binding.siblings import ExprDAG, unify_sibling_pair


_ELEM_BYTES = {"bf16": 2, "f16": 2, "f32": 4}


def _summary(call):
    data = getattr(getattr(call, "artifact", None), "data", None)
    return data.get("sibling_fold") if isinstance(data, dict) else None


def compose_siblings(calls, labels, *, sites=(), workspace=frozenset()):
    result, names = [], []
    i = 0
    site_list = list(sites) if sites else [None] * len(calls)
    while i < len(calls):
        s0 = _summary(calls[i])
        s1 = _summary(calls[i + 1]) if s0 and i + 1 < len(calls) else None
        fused = (
            _try_fuse_pair(
                calls[i],
                calls[i + 1],
                s0,
                s1,
                site_a=site_list[i] if i < len(site_list) else None,
                site_b=site_list[i + 1] if i + 1 < len(site_list) else None,
                workspace=workspace,
                all_sites=site_list,
            )
            if s1 is not None
            else None
        )
        if fused is None:
            result.append(calls[i])
            names.append(labels[i])
            i += 1
        else:
            result.append(fused)
            names.append(" + ".join(labels[i : i + 2]))
            i += 2
    return result, names


def _align(val: int, gran: int = 128) -> int:
    return ((val + gran - 1) // gran) * gran


def _try_fuse_pair(
    call_a,
    call_b,
    sum_a,
    sum_b,
    *,
    site_a=None,
    site_b=None,
    workspace=frozenset(),
    all_sites=(),
):
    from runtime.bangc.binding.target import facts as device_facts
    from runtime.bangc.launch.sibling_native import BangcSiblingCall

    if str(call_a.device) != str(call_b.device):
        return None
    roles = (sum_a.get("role"), sum_b.get("role"))
    if roles == ("row", "col_reduce"):
        swapped = False
    elif roles == ("col_reduce", "row"):
        swapped = True
    else:
        return None

    R, C = int(sum_a["rows"]), int(sum_a["cols"])
    if R <= 0 or C <= 0 or (R, C) != (int(sum_b["rows"]), int(sum_b["cols"])):
        return None

    unified = unify_sibling_pair(
        call_a.values,
        call_a.artifact.data["abi"],
        call_b.values,
        call_b.artifact.data["abi"],
        site_a=site_a,
        site_b=site_b,
        workspace=workspace,
        all_sites=all_sites,
    )
    if unified is None:
        return None
    if swapped and unified["forwarded"]:
        return None

    row_sum = sum_b if swapped else sum_a
    col_sum = sum_a if swapped else sum_b
    map_row = unified["mappings"][1 if swapped else 0]
    map_col = unified["mappings"][0 if swapped else 1]
    views = unified["views"]
    slots = unified["slots"]
    forwarded = unified["forwarded"]
    elidable = unified["elidable"]

    dag = ExprDAG()
    kinds = {}
    elem2d_slots = []
    col1d_slots = []

    def add_node(node: tuple, kind: str) -> int:
        nid = dag.add(node)
        kinds[nid] = kind
        return nid

    def join_kind(k0: str, k1: str, *, col_stage: bool) -> str:
        order = (
            ("const_scalar", "col_vec", "col_out_scalar")
            if col_stage
            else ("const_scalar", "col_vec", "row_scalar", "row_vec")
        )
        if k0 == "row_vec" or k1 == "row_vec":
            return "row_vec"
        if {k0, k1} == {"col_vec", "row_scalar"}:
            return "row_vec"
        return order[max(order.index(k0), order.index(k1))]

    row_red_nodes = []
    forwarded_exprs = {}
    row_2d_reads = set()
    col_2d_reads = set()

    def intern_expr(expr, mapping, *, is_col_member: bool, col_epilogue: bool = False) -> int:
        op = expr[0]
        if op == "bits":
            return add_node(("bits", int(expr[1])), "const_scalar")
        if op == "scalar":
            u = mapping[int(expr[1])]
            return add_node(("scalar", u), "const_scalar")
        if op == "elem2d":
            u = mapping[int(expr[1])]
            dt = str(expr[2])
            if views[u].shape != (R, C) or views[u].dtype != dt:
                raise ValueError("2D view mismatch")
            (col_2d_reads if is_col_member else row_2d_reads).add(u)
            if u not in elem2d_slots:
                elem2d_slots.append(u)
            return add_node(("elem2d", u, dt), "row_vec")
        if op == "col1d":
            u = mapping[int(expr[1])]
            dt = str(expr[2])
            if views[u].shape != (C,) or views[u].dtype != dt:
                raise ValueError("col1d view mismatch")
            if u not in col1d_slots:
                col1d_slots.append(u)
            return add_node(("col1d", u, dt), "col_vec")
        if op == "row1d":
            u = mapping[int(expr[1])]
            dt = str(expr[2])
            if views[u].shape != (R,) or views[u].dtype != dt:
                raise ValueError("row1d view mismatch")
            if is_col_member and u in forwarded_exprs:
                return forwarded_exprs[u]
            if u in forwarded:
                raise ValueError("unrepresented forwarded store")
            return add_node(("row1d", u, dt), "row_scalar")
        if op == "red":
            return row_red_nodes[int(expr[1])]
        if op == "col_red":
            cid = int(expr[1])
            return col_red_nodes[cid]
        if op in ("extf", "trunc_bf16", "trunc_f16", "sqrt_rn", "exp_u10", "exp_afn"):
            sub = intern_expr(expr[1], mapping, is_col_member=is_col_member, col_epilogue=col_epilogue)
            sk = kinds[sub]
            if op.startswith("trunc_") and not col_epilogue and sk != "row_vec":
                sk = "row_vec"
            return add_node((op, sub), sk)
        if op in ("addf", "subf", "mulf", "divf_rn", "divf_arcp"):
            a = intern_expr(expr[1], mapping, is_col_member=is_col_member, col_epilogue=col_epilogue)
            b = intern_expr(expr[2], mapping, is_col_member=is_col_member, col_epilogue=col_epilogue)
            rk = join_kind(kinds[a], kinds[b], col_stage=col_epilogue)
            return add_node((op, a, b), rk)
        raise ValueError(f"unsupported sibling expr op: {op}")

    try:
        for r_idx, red in enumerate(row_sum["reductions"]):
            vec_nid = intern_expr(red["expr"], map_row, is_col_member=False)
            if kinds[vec_nid] != "row_vec":
                vec_nid = add_node(("splat_vec", vec_nid), "row_vec")
            rnid = add_node(("row_red", str(red["op"]), vec_nid), "row_scalar")
            row_red_nodes.append(rnid)

        kept_row_stores = []
        for rs in row_sum["row_stores"]:
            dst_u = map_row[int(rs["dst"])]
            val_nid = intern_expr(rs["expr"], map_row, is_col_member=False)
            if kinds[val_nid] not in ("const_scalar", "row_scalar"):
                return None
            if dst_u in forwarded:
                forwarded_exprs[dst_u] = val_nid
            if dst_u not in elidable:
                kept_row_stores.append((dst_u, str(rs["dtype"]), val_nid))

        slice_stores = []
        for ss in row_sum["slice_stores"]:
            dst_u = map_row[int(ss["dst"])]
            val_nid = intern_expr(ss["expr"], map_row, is_col_member=False)
            if kinds[val_nid] != "row_vec":
                val_nid = add_node(("splat_vec", val_nid), "row_vec")
            slice_stores.append((dst_u, str(ss["dtype"]), val_nid))

        col_red_vecs = []
        col_red_nodes = []
        for c_idx, cexpr in enumerate(col_sum["col_reductions"]):
            vec_nid = intern_expr(cexpr, map_col, is_col_member=True)
            if kinds[vec_nid] != "row_vec":
                vec_nid = add_node(("splat_vec", vec_nid), "row_vec")
            col_red_vecs.append(vec_nid)
            col_red_nodes.append(add_node(("col_red", c_idx), "col_out_scalar"))

        col_stores = []
        for cs in col_sum["col_stores"]:
            dst_u = map_col[int(cs["dst"])]
            val_nid = intern_expr(
                cs["expr"], map_col, is_col_member=True, col_epilogue=True
            )
            col_stores.append((dst_u, str(cs["dtype"]), val_nid))
    except ValueError:
        return None

    shared_2d = row_2d_reads & col_2d_reads
    if not shared_2d and not forwarded_exprs:
        return None

    dev_idx = torch.device(call_a.device).index or 0
    dfacts = device_facts(dev_idx)
    tasks = int(dfacts["clusters"]) * int(dfacts["cores"])
    nram_cap = int(dfacts["nram_bytes"]) - 16384
    pitch = ((C + 63) // 64) * 64

    # Compute peak live row_vec float buffers via interval coloring.
    row_vec_ids = [nid for nid, _ in enumerate(dag.nodes) if kinds[nid] == "row_vec" and dag.nodes[nid][0] != "elem2d"]
    last_use = {nid: nid for nid in row_vec_ids}
    for nid, node in enumerate(dag.nodes):
        for arg in node[1:]:
            if isinstance(arg, int) and arg in last_use:
                last_use[arg] = max(last_use[arg], nid)
    final_step = len(dag.nodes) + 1
    for _, _, vid in slice_stores:
        if vid in last_use:
            last_use[vid] = final_step
    for vid in col_red_vecs:
        if vid in last_use:
            last_use[vid] = final_step

    active = []
    free_colors = []
    vec_color = {}
    num_colors = 0
    for nid in row_vec_ids:
        still = []
        for end_u, col_id in active:
            if end_u < nid:
                free_colors.append(col_id)
            else:
                still.append((end_u, col_id))
        active = still
        if free_colors:
            cid = free_colors.pop(0)
        else:
            cid = num_colors
            num_colors += 1
        vec_color[nid] = cid
        active.append((last_use[nid], cid))

    needs_div_rn_vec = any(
        kinds[nid] == "row_vec" and dag.nodes[nid][0] == "divf_rn"
        for nid in range(len(dag.nodes))
    )
    needs_div_arcp_vec = any(
        kinds[nid] == "row_vec" and dag.nodes[nid][0] == "divf_arcp" and kinds[dag.nodes[nid][2]] == "row_vec"
        for nid in range(len(dag.nodes))
    )
    needs_exp_vec = any(
        kinds[nid] == "row_vec" and dag.nodes[nid][0] in ("exp_u10", "exp_afn")
        for nid in range(len(dag.nodes))
    )
    extra_math_vecs = 6 if needs_div_rn_vec else (5 if needs_div_arcp_vec else (2 if needs_exp_vec else 0))
    needs_bf16_narrow = any(dt == "bf16" for _, dt, _ in slice_stores)

    col_vec_ids = [nid for nid in range(len(dag.nodes)) if kinds[nid] == "col_vec"]
    persistent_bytes = (
        sum(_align(pitch * _ELEM_BYTES[views[u].dtype]) for u in col1d_slots if views[u].dtype != "f32")
        + sum(_align(pitch * 4) for nid in col_vec_ids if not (dag.nodes[nid][0] == "col1d" and dag.nodes[nid][2] != "f32"))
        + len(col_red_vecs) * _align(pitch * 4)
    )

    best_cfg = None
    for db in ((True, False) if C == pitch else (False,)):
        stages = 2 if db else 1
        for B in (8, 4, 2, 1):
            if R < tasks * B and B > 1 and R < B * 2:
                continue
            in_bytes = stages * sum(
                _align(B * pitch * _ELEM_BYTES[views[u].dtype]) for u in elem2d_slots
            )
            out_bytes = stages * sum(
                _align(B * pitch * _ELEM_BYTES[dt]) for _, dt, _ in slice_stores
            )
            work_bytes = (num_colors + extra_math_vecs) * _align(B * pitch * 4)
            red_bytes = _align(max(64, B * 64) * 4)
            u16_sc_bytes = _align(B * pitch * 2) if needs_bf16_narrow else 0
            total_nram = persistent_bytes + in_bytes + out_bytes + work_bytes + red_bytes + u16_sc_bytes
            if total_nram <= nram_cap:
                best_cfg = (B, db, total_nram)
                break
        if best_cfg is not None:
            break

    if best_cfg is None:
        return None

    # Merge kernel NRAM check (512-col chunks across active tasks).
    merge_chunk = min(512, pitch)
    merge_nram = tasks * _align(merge_chunk * 4) + 2 * _align(merge_chunk * 4)
    if merge_nram > nram_cap:
        return None

    B, double_buffer, total_nram = best_cfg
    active_tasks = min(tasks, (R + B - 1) // B)

    # Cost model: compare effective GDRAM byte traffic (counting 64B cacheline bursts on strided col loads).
    indep_bytes = (
        sum(R * C * _ELEM_BYTES[views[u].dtype] for u in row_2d_reads)
        + sum(R * C * _ELEM_BYTES[dt] for _, dt, _ in slice_stores)
        + len(row_sum["row_stores"]) * R * 4
        + sum(R * C * max(64, _ELEM_BYTES[views[u].dtype]) for u in col_2d_reads)
        + len(col_stores) * C * 4
    )
    fused_bytes = (
        sum(R * C * _ELEM_BYTES[views[u].dtype] for u in elem2d_slots)
        + sum(R * C * _ELEM_BYTES[dt] for _, dt, _ in slice_stores)
        + len(kept_row_stores) * R * 4
        + len(col_red_vecs) * 2 * active_tasks * C * 4
        + sum(C * _ELEM_BYTES[dt] for _, dt, _ in col_stores)
    )
    if fused_bytes >= indep_bytes:
        return None

    fp_contracts = (
        call_a.artifact.data.get("fp_contract", "off"),
        call_b.artifact.data.get("fp_contract", "off"),
    )
    fp_contract = "on" if fp_contracts == ("on", "on") else "off"

    plan = {
        "rows": R,
        "cols": C,
        "pitch": pitch,
        "batch": B,
        "double_buffer": double_buffer,
        "tasks": tasks,
        "active_tasks": active_tasks,
        "merge_chunk": merge_chunk,
        "nram_bytes": total_nram,
        "indep_bytes": indep_bytes,
        "fused_bytes": fused_bytes,
        "fp_contract": fp_contract,
        "nodes": list(dag.nodes),
        "kinds": kinds,
        "vec_color": vec_color,
        "num_colors": num_colors,
        "extra_math_vecs": extra_math_vecs,
        "needs_bf16_narrow": needs_bf16_narrow,
        "elem2d_slots": elem2d_slots,
        "col1d_slots": col1d_slots,
        "kept_row_stores": kept_row_stores,
        "slice_stores": slice_stores,
        "col_red_vecs": col_red_vecs,
        "col_stores": col_stores,
    }
    return BangcSiblingCall((call_a, call_b), slots, views, plan, call_a.device)
