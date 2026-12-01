"""Cost and lower shared contraction tiles on a CPU worker team."""

import math
from runtime.kir.binding.fold_domains import Weighted
from runtime.kir.binding.siblings import Offer
from runtime.cpu.binding.profile import private_cache_bytes
from runtime.cpu.launch.fold_cost import select_schedule
from runtime.cpu.launch.sibling_native import provider, SiblingCall


def finish_team(calls):
    compiler = next((c.provider[1] for c in calls if isinstance(c, SiblingCall)), None)
    return [c.with_host_team(compiler) if compiler and hasattr(c, "with_host_team") else c
            for c in calls]


def realize(calls, graph, slots):
    if not isinstance(graph, Weighted) or calls[0].scope != calls[1].scope:
        return None
    outputs = graph.outputs
    rates = calls[0].artifact.data.get("fold_rates")
    if not rates or not calls[1].artifact.data.get("fold_rates"):
        return None
    workers = calls[0].artifact.workers
    plan = select_schedule(
        math.prod(graph.planes),
        *graph.shape,
        graph.depth,
        workers,
        len(graph.dots),
        len(graph.shared_dots),
        outputs,
        graph.causal,
        private_cache_bytes(calls[0].scope),
        rates,
    )
    if plan is None:
        return None
    lib = provider()
    if lib is None:
        return None
    weights = list(dict.fromkeys(o[3] for o in outputs))
    dependencies = {}
    exponent_rows = {}
    for i, (op, *args) in enumerate(graph.nodes):
        if op == "exp2":
            arg = args[1]
            exponent_rows[i] = sorted(dependencies[arg] | {arg})
        deps = set(args) if op in ("mulf", "addf", "subf", "truncf", "extf") else set()
        dependencies[i] = deps.union(*(dependencies[k] for k in deps))
    plan.update(
        score_dots=sorted(graph.dots),
        weights=weights,
        exponent_rows=exponent_rows,
        weight_code=sorted(set(weights).union(*(dependencies[k] for k in weights))),
    )
    return Offer("private-contractions", plan["recompute_cost"], plan["shared_cost"],
                 lambda: SiblingCall(calls, slots["slots"], slots["views"],
                                     graph.nodes, outputs, plan, lib))
