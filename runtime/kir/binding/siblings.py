"""Shared slot unification, alias verification, and DAG interning for sibling members."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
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
    if site_a is not None and site_b is not None and workspace:
        operands_a = site_a[2]
        for local_idx, unified_idx in enumerate(mappings[0]):
            if unified_idx not in forwarded or abi_a[local_idx]["direction"] != "Out":
                continue
            op_name = operands_a[local_idx]
            if not isinstance(op_name, str) or op_name not in workspace:
                continue
            if not all(site_b[2][i] == op_name for i, idx in enumerate(mappings[1])
                       if idx == unified_idx):
                continue
            used_elsewhere = any(
                s is not None
                and s is not site_a
                and s is not site_b
                and (op_name in s[2] if s[0] == "call" else op_name == s[1])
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


@dataclass
class Offer:
    """Costs within a pair use the same target unit. Lower only the winner."""
    implementation: str
    independent: float
    shared: float
    lower: object
    elided: tuple = ()


class MemberSharing:
    """Resolve the author dataflow, then replace legal adjacent calls as a unit."""

    def __init__(self, steps, returns, kernels):
        self.private = {s[1] for s in steps if s[0] == "allocate" and s[1] not in returns}
        self.sites = [s for s in steps if s[0] in ("fill", "call")]
        # A later sliced use still needs its producer's backing allocation.
        self.private.difference_update(getattr(arg,"base",None) for s in self.sites
                                       if s[0]=="call" for arg in s[2])
        self.arguments = {}
        self.edges = []
        writers = {}
        for i, site in enumerate(self.sites):
            if site[0] == "fill":
                writers[site[1]] = i
                continue
            args = kernels[site[1]].args
            self.arguments[i] = args
            for slot, arg in zip(site[2], args, strict=True):
                direction = arg["direction"]
                if slot in self.private:
                    if direction in ("In", "InOut") and slot in writers:
                        self.edges.append((writers[slot], i, slot))
                    if direction in ("Out", "InOut"):
                        writers[slot] = i

    def bind_member(self, index, values):
        """Forward workspace reads to exactly the producer's allocated view."""
        inputs, outputs = [], []
        for slot, arg in zip(self.sites[index][2], self.arguments[index], strict=True):
            value = values[slot] if isinstance(slot, str) else slot(values)
            (outputs if arg["direction"] == "Out" else inputs).append(value)
        return tuple(inputs), tuple(outputs)

    def _best_offer(self, i, calls, members, realize):
        from runtime.kir.binding.fold_domains import shared_graphs

        if realize is None or i not in self.arguments or i + 1 not in self.arguments:
            return None
        pair = calls[i:i + 2]
        descriptions, bindings = [], []
        for j, call in enumerate(pair, i):
            data = call.artifact.data
            summary = data["domain"].get("sibling_fold")
            abi = self.arguments[j]
            # Fold descriptors use the producer's ABI. A projection would
            # need to translate its operand slots before they could be joined.
            if not summary or data["abi"] != abi:
                return None
            descriptions.append(json.loads(summary))
            inputs, outputs = iter(members[j].inputs), iter(members[j].outputs)
            values = [next(outputs if arg["direction"] == "Out" else inputs) for arg in abi]
            bindings.extend((values, abi))
        slots = unify_sibling_pair(*bindings, site_a=self.sites[i], site_b=self.sites[i+1],
                                   workspace=self.private, all_sites=self.sites)
        if slots is None:
            return None
        offers = (realize(pair, graph, slots) for graph in shared_graphs(descriptions, slots))
        return min((o for o in offers if o is not None and o.shared < o.independent),
                   key=lambda o: o.shared / o.independent, default=None)

    def compose(self, calls, labels, members, realize):
        selected, names, decisions = [], [], []
        internal = set()
        i = 0
        while i < len(calls):
            best = self._best_offer(i, calls, members, realize)
            if best is None:
                selected.append(calls[i])
                names.append(labels[i])
                i += 1
                continue
            selected.append(best.lower())
            names.append(" + ".join(labels[i:i + 2]))
            internal.update((i, i+1, self.sites[i][2][arg]) for arg in best.elided)
            decisions.append(dict(members=[i, i+1], implementation=best.implementation,
                                  independent_cost=best.independent, shared_cost=best.shared))
            i += 2
        for writer, reader, slot in self.edges:
            decisions.append(dict(members=[writer, reader], slot=slot,
                                  implementation="local" if (writer, reader, slot) in internal
                                  else "workspace"))
        return selected, names, decisions
