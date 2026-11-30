"""Shared slot unification, alias verification, and DAG interning for sibling members."""

from __future__ import annotations

import struct
from runtime.kir.binding.views import inspect, touches


def unify_sibling_pair(
    values_a,
    abi_a,
    values_b,
    abi_b,
    *,
    site_a=None,
    site_b=None,
    workspace=frozenset(),
    all_sites=(),
):
    """Unify two adjacent member calls onto one slot table with forwarding & alias proofs."""
    slots, views, keys = [], [], []
    mappings = [[], []]
    reads = [set(), set()]
    writes = [set(), set()]

    for m, (vals, abi) in enumerate(((values_a, abi_a), (values_b, abi_b))):
        if len(vals) != len(abi):
            return None
        for val, arg in zip(vals, abi, strict=True):
            direction = arg["direction"]
            if direction == "InOut":
                return None
            if direction == "Scalar":
                if arg["dtype"] != "f32":
                    return None
                key = ("scalar", struct.pack("=f", float(val)))
                view = None
            else:
                view = inspect(val)
                stride = 1
                for n, s in zip(reversed(view.shape), reversed(view.strides)):
                    if n <= 0 or (n > 1 and s != stride):
                        return None
                    stride *= n
                key = (view.address, view.dtype, tuple(view.shape), tuple(view.strides))
            if key not in keys:
                keys.append(key)
                slots.append(val)
                views.append(view)
            idx = keys.index(key)
            mappings[m].append(idx)
            if direction == "Out":
                if idx in writes[m]:
                    return None
                writes[m].add(idx)
            elif direction == "In":
                reads[m].add(idx)

    if writes[0] & writes[1]:
        return None
    if (reads[0] & writes[0]) or (reads[1] & writes[1]):
        return None
    if writes[1] & reads[0]:
        return None

    forwarded = writes[0] & reads[1]
    all_writes = writes[0] | writes[1]
    for w in all_writes:
        for i, v in enumerate(views):
            if i != w and v is not None and touches(slots[w], views[w], slots[i], v):
                return None

    elidable = set()
    if site_a is not None and workspace:
        operands_a = site_a[2]
        for local_idx, unified_idx in enumerate(mappings[0]):
            if unified_idx not in forwarded or abi_a[local_idx]["direction"] != "Out":
                continue
            op_name = operands_a[local_idx]
            if not isinstance(op_name, str) or op_name not in workspace:
                continue
            used_elsewhere = any(
                s is not None
                and s is not site_a
                and s is not site_b
                and op_name in s[2]
                for s in all_sites
            )
            if not used_elsewhere:
                elidable.add(unified_idx)

    return {
        "slots": slots,
        "views": views,
        "keys": keys,
        "mappings": mappings,
        "reads": reads,
        "writes": writes,
        "forwarded": forwarded,
        "elidable": elidable,
    }


class ExprDAG:
    """Topological expression interner deduplicating shared subexpressions across siblings."""

    def __init__(self):
        self.nodes = []
        self._ids = {}

    def add(self, node: tuple) -> int:
        nid = self._ids.get(node)
        if nid is None:
            nid = len(self.nodes)
            self.nodes.append(node)
            self._ids[node] = nid
        return nid
