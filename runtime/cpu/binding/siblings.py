"""Bind local fold expressions to a common iteration domain and physical ABI."""

import json
import math
import struct
from runtime.kir.binding.views import inspect, touches
from runtime.cpu.binding.profile import private_cache_bytes
from runtime.cpu.launch.fold_cost import select_schedule


def _member(call):
    data = getattr(getattr(call, "artifact", None), "data", {})
    summary = data.get("sibling_fold")
    return json.loads(summary) if summary else None


def compose_siblings(calls, labels, **_):
    result, names = [], []
    host_compiler = None
    i = 0
    while i < len(calls):
        first = _member(calls[i])
        second = _member(calls[i + 1]) if first and i + 1 < len(calls) else None
        fused = _join(calls[i : i + 2], first, second) if second else None
        if fused is None:
            result.append(calls[i])
            names.append(labels[i])
            i += 1
        else:
            result.append(fused)
            host_compiler = fused.provider[1]
            names.append(" + ".join(labels[i : i + 2]))
            i += 2
    if host_compiler:
        result = [
            c.with_host_team(host_compiler) if hasattr(c, "with_host_team") else c
            for c in result
        ]
    return result, names


def _join(calls, a, b):
    if a["domain"] == b["domain"] == "rectangle":
        options = [_bind_domains(calls, a, b, axes) for axes in ((0, 0), (0, 1))]
        return min(
            (g for g in options if g is not None),
            key=lambda g: g.plan["shared_cost"],
            default=None,
        )
    return _bind_domains(
        calls, a, b, tuple(int(m["domain"] == "suffix") for m in (a, b))
    )


def _bind_domains(calls, a, b, axes):
    from runtime.cpu.launch.sibling_native import provider, SiblingCall

    if a["depth"] != b["depth"] or calls[0].scope != calls[1].scope:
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
    slots, views, keys, writes = [], [], [], []
    node_ids = {}
    outputs, expressions, member_dots = [], {}, []
    shape = [None, None]
    planes = None
    for member, (call, summary) in enumerate(zip(calls, (a, b))):
        axis = axes[member]
        mapping = []
        seen = set()
        for value, arg in zip(
            call.bound.owners, call.artifact.data["abi"], strict=True
        ):
            scalar = arg["direction"] == "Scalar"
            if scalar and arg["dtype"] != "f32":
                return None
            view = None if scalar else inspect(value)
            key = (
                ("scalar", struct.pack("=f", value))
                if scalar
                else (view.address, view.dtype, view.shape, view.strides)
            )
            if key not in keys:
                keys.append(key)
                slots.append(value)
                views.append(view)
            mapping.append(keys.index(key))
            if not scalar:
                if arg["direction"] == "InOut":
                    return None
                if arg["direction"] == "Out":
                    writes.append(mapping[-1])
                stride = 1
                for n, s in zip(reversed(view.shape), reversed(view.strides)):
                    if n <= 0 or (n > 1 and s != stride):
                        return None
                    stride *= n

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
            if node not in node_ids:
                node_ids[node] = len(expressions)
                expressions[node_ids[node]] = node
            if op == "dot":
                seen.add(node_ids[node])
            return node_ids[node]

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
    if not shared or len(set(writes)) != len(writes):
        return None
    if set(writes) != {o[1] for o in outputs}:
        return None
    for w in writes:
        # An identical view used as an input has the same slot, too.
        if any(n[0] in ("row", "load") and n[1] == w for n in expressions.values()):
            return None
        if any(
            i != w and v and touches(slots[w], views[w], slots[i], v)
            for i, v in enumerate(views)
        ):
            return None
    for op, *args in expressions.values():
        if op in ("row", "load"):
            slot, axis = args
            expected = (*planes, shape[axis]) + ((depth,) if op == "row" else ())
            if views[slot].shape != expected:
                return None
    workers = calls[0].artifact.workers
    plan = select_schedule(
        math.prod(planes),
        *shape,
        depth,
        workers,
        len(set.union(*member_dots)),
        len(shared),
        outputs,
        domains[0] != "rectangle",
        private_cache_bytes(calls[0].scope),
        a["rates"],
    )
    if plan is None:
        return None
    lib = provider()
    if lib is None:
        return None
    weights = list(dict.fromkeys(o[3] for o in outputs))
    dependencies = {}
    exponent_rows = {}
    for i, (op, *args) in expressions.items():
        if op == "exp2":
            arg = args[1]
            exponent_rows[i] = sorted(dependencies[arg] | {arg})
        deps = set(args) if op in ("mulf", "addf", "subf", "truncf", "extf") else set()
        dependencies[i] = deps.union(*(dependencies[k] for k in deps))
    plan.update(
        score_dots=sorted(set.union(*member_dots)),
        weights=weights,
        exponent_rows=exponent_rows,
        weight_code=sorted(set(weights).union(*(dependencies[k] for k in weights))),
    )
    return SiblingCall(
        calls, slots, views, list(expressions.values()), outputs, plan, lib
    )
