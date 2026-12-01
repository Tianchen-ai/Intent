"""Bind complete fold summaries onto common axes before asking for a target realization."""

from dataclasses import dataclass
from runtime.kir.binding.siblings import ExprDAG


@dataclass
class Weighted:
    planes: tuple
    shape: tuple
    depth: int
    causal: bool
    nodes: list
    outputs: list
    dots: set
    shared_dots: set


@dataclass
class RowColumn:
    rows: int
    columns: int
    nodes: list
    kinds: dict
    elem2d_slots: list
    col1d_slots: list
    row_reads: set
    col_reads: set
    row_store_count: int
    kept_row_stores: list
    slice_stores: list
    col_red_vecs: list
    col_stores: list


def shared_graphs(summaries, slots):
    a, b = summaries
    if "domain" in a and "domain" in b:
        axes = ((0, 0), (0, 1)) if a["domain"] == b["domain"] == "rectangle" else (
            tuple(int(m["domain"] == "suffix") for m in summaries),)
        for mapping in axes:
            graph = _weighted(a, b, mapping, slots)
            if graph is not None:
                yield graph
    elif "role" in a and "role" in b:
        graph = _row_column(a, b, slots)
        if graph is not None:
            yield graph


def _weighted(a, b, axes, slots):
    if a["depth"] != b["depth"]:
        return None
    domains = (a["domain"], b["domain"])
    if set(domains) not in (
        {"prefix", "suffix"},
        {"rectangle"},
        {"prefix"},
        {"suffix"},
    ):
        return None
    depth = a["depth"]
    views = slots["views"]
    writes = set.union(*slots["writes"])
    if slots["forwarded"]:
        return None
    dag = ExprDAG()
    expressions = dag.nodes
    outputs, member_dots = [], []
    shape = [None, None]
    planes = None
    for axis, summary, mapping in zip(axes, (a, b), slots["mappings"], strict=True):
        seen = set()

        def intern(expr):
            if expr is None:
                raise ValueError("unrepresented expression")
            op, *args = expr
            if op in ("row", "load"):
                idx, role = args
                node = (op, mapping[idx], axis if role == "owner" else 1 - axis)
            elif op == "scalar":
                node = (op, mapping[args[0]])
            elif op == "bits":
                node = tuple(expr)
            elif op == "exp2":
                node = (op, args[0], intern(args[1]))
            else:
                children = tuple(map(intern, args))
                if op == "dot":
                    children = tuple(sorted(children, key=lambda i: expressions[i][2]))
                node = (op, *children)
            index = dag.add(node)
            if op == "dot":
                seen.add(index)
            return index

        for out in summary["outputs"]:
            dst = mapping[out["dst"]]
            dims = views[dst].shape
            if len(dims) < 2 or dims != (*summary["owners"], depth):
                return None
            if planes is None:
                planes = dims[:-2]
            if planes != dims[:-2]:
                return None
            extents = (dims[-2], summary["steps"])
            if axis:
                extents = extents[::-1]
            if tuple(shape) not in ((None, None), extents):
                return None
            shape[:] = extents
            try:
                row, weight = intern(out["row"]), intern(out["weight"])
                scale = intern(out["scale"]) if out["scale"] is not None else None
            except ValueError:
                return None
            if scale is not None and expressions[scale][0] not in ("bits", "scalar"):
                return None
            outputs.append((axis, dst, row, weight, scale))
        member_dots.append(seen)
    shared = member_dots[0] & member_dots[1]
    if not shared:
        return None
    if set(writes) != {o[1] for o in outputs}:
        return None
    for op, *args in expressions:
        if op in ("row", "load"):
            slot, axis = args
            expected = (*planes, shape[axis]) + ((depth,) if op == "row" else ())
            if views[slot].shape != expected:
                return None
    return Weighted(planes, tuple(shape), depth, domains[0] != "rectangle",
                    expressions, outputs, set.union(*member_dots), shared)


def _row_column(sum_a, sum_b, unified):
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

    if swapped and unified["forwarded"]:
        return None

    row_sum = sum_b if swapped else sum_a
    col_sum = sum_a if swapped else sum_b
    map_row = unified["mappings"][1 if swapped else 0]
    map_col = unified["mappings"][0 if swapped else 1]
    views = unified["views"]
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
            if u in forwarded:
                raise ValueError("forwarded row scalar indexed by a different axis")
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
        for red in row_sum["reductions"]:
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

    represented = {map_row[s["dst"]] for s in row_sum["row_stores"] + row_sum["slice_stores"]}
    represented.update(dst for dst, _, _ in col_stores)
    if represented != set.union(*unified["writes"]) or forwarded != forwarded_exprs.keys():
        return None
    return RowColumn(R, C, dag.nodes, kinds, elem2d_slots, col1d_slots, row_2d_reads,
                     col_2d_reads, len(row_sum["row_stores"]), kept_row_stores,
                     slice_stores, col_red_vecs, col_stores)
