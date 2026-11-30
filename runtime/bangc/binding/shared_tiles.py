"""Cost an NRAM row tile, its double buffers and the cross-core partial merge."""

import torch
from runtime.kir.binding.fold_domains import RowColumn
from runtime.kir.binding.siblings import Offer


_ELEM_BYTES = {"bf16": 2, "f16": 2, "f32": 4}


def _align(val: int, gran: int = 128) -> int:
    return ((val + gran - 1) // gran) * gran


def realize(calls, graph, slots):
    from runtime.bangc.binding.target import facts as device_facts
    from runtime.bangc.launch.sibling_native import BangcSiblingCall

    call_a, call_b = calls
    if not isinstance(graph, RowColumn) or str(call_a.device) != str(call_b.device):
        return None
    R, C = graph.rows, graph.columns
    views, kinds = slots["views"], graph.kinds
    elem2d_slots, col1d_slots = graph.elem2d_slots, graph.col1d_slots
    kept_row_stores, slice_stores = graph.kept_row_stores, graph.slice_stores
    col_red_vecs, col_stores = graph.col_red_vecs, graph.col_stores
    dev_idx = torch.device(call_a.device).index or 0
    dfacts = device_facts(dev_idx)
    tasks = int(dfacts["clusters"]) * int(dfacts["cores"])
    nram_cap = int(dfacts["nram_bytes"]) - 16384
    pitch = ((C + 63) // 64) * 64

    # Compute peak live row_vec float buffers via interval coloring.
    row_vec_ids = [nid for nid, _ in enumerate(graph.nodes) if kinds[nid] == "row_vec" and graph.nodes[nid][0] != "elem2d"]
    last_use = {nid: nid for nid in row_vec_ids}
    for nid, node in enumerate(graph.nodes):
        for arg in node[1:]:
            if isinstance(arg, int) and arg in last_use:
                last_use[arg] = max(last_use[arg], nid)
    final_step = len(graph.nodes) + 1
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
        kinds[nid] == "row_vec" and graph.nodes[nid][0] == "divf_rn"
        for nid in range(len(graph.nodes))
    )
    needs_div_arcp_vec = any(
        kinds[nid] == "row_vec" and graph.nodes[nid][0] == "divf_arcp" and kinds[graph.nodes[nid][2]] == "row_vec"
        for nid in range(len(graph.nodes))
    )
    needs_exp_vec = any(
        kinds[nid] == "row_vec" and graph.nodes[nid][0] in ("exp_u10", "exp_afn")
        for nid in range(len(graph.nodes))
    )
    extra_math_vecs = 6 if needs_div_rn_vec else (5 if needs_div_arcp_vec else (2 if needs_exp_vec else 0))
    needs_bf16_narrow = any(dt == "bf16" for _, dt, _ in slice_stores)

    col_vec_ids = [nid for nid in range(len(graph.nodes)) if kinds[nid] == "col_vec"]
    persistent_bytes = (
        sum(_align(pitch * _ELEM_BYTES[views[u].dtype]) for u in col1d_slots if views[u].dtype != "f32")
        + sum(_align(pitch * 4) for nid in col_vec_ids if not (graph.nodes[nid][0] == "col1d" and graph.nodes[nid][2] != "f32"))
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
        sum(R * C * _ELEM_BYTES[views[u].dtype] for u in graph.row_reads)
        + sum(R * C * _ELEM_BYTES[dt] for _, dt, _ in slice_stores)
        + graph.row_store_count * R * 4
        + sum(R * C * max(64, _ELEM_BYTES[views[u].dtype]) for u in graph.col_reads)
        + len(col_stores) * C * 4
    )
    fused_bytes = (
        sum(R * C * _ELEM_BYTES[views[u].dtype] for u in elem2d_slots)
        + sum(R * C * _ELEM_BYTES[dt] for _, dt, _ in slice_stores)
        + len(kept_row_stores) * R * 4
        + len(col_red_vecs) * 2 * active_tasks * C * 4
        + sum(C * _ELEM_BYTES[dt] for _, dt, _ in col_stores)
    )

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
        "nodes": list(graph.nodes),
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
    return Offer("nram-row-partials", indep_bytes, fused_bytes,
                 lambda: BangcSiblingCall(calls, slots["slots"], views, plan, call_a.device),
                 tuple(i for i, idx in enumerate(slots["mappings"][0]) if idx in slots["elidable"]))
