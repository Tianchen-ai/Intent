"""Native PyTorch operator integration per target ecosystem."""

import inspect
import itertools
import json
from pathlib import Path
import re

_OP_COUNTER = itertools.count(1)


def _next_op_name(base_name: str, compiler) -> str:
    import torch

    clean = re.sub(r"[^A-Za-z0-9_]", "_", base_name or "op")
    if not clean or clean[0].isdigit():
        clean = "op_" + clean
    while True:
        # AOTAutograd keys a custom operation by its qualified name before
        # tracing the generated code. Bind the name to its owning JIT product.
        name = f"{clean}_{compiler.library.modules.namespace}_{next(_OP_COUNTER)}"
        if not hasattr(torch.ops.intentdsl, name):
            return name


def _hint_int(v) -> int:
    if type(v) is int:
        return v
    node = getattr(v, "node", None)
    if node is not None and hasattr(node, "hint"):
        return int(node.hint)
    return int(v)


def _sym_check(cond, msg="symbolic shape constraint violated"):
    import torch

    if type(cond) is bool:
        if not cond:
            raise ValueError(msg)
        return
    if hasattr(torch, "_check"):
        torch._check(cond)
    elif not bool(cond):
        raise ValueError(msg)


def _attach_signature(fn, param_specs, return_annotation):
    params = [
        inspect.Parameter(
            name,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=ann,
        )
        for name, ann in param_specs
    ]
    fn.__signature__ = inspect.Signature(
        parameters=params, return_annotation=return_annotation
    )
    annotations = {name: ann for name, ann in param_specs}
    annotations["return"] = return_annotation
    fn.__annotations__ = annotations
    return fn


def _return_annotation_for_count(count: int):
    import torch

    if count == 0:
        return None
    if count == 1:
        return torch.Tensor
    return tuple[(torch.Tensor,) * count]


def _schema_string(op_name: str, param_specs, mutates_args, num_outputs: int) -> str:
    import torch

    mutated = set(mutates_args)
    parts = []
    for idx, (name, ann) in enumerate(param_specs):
        if ann is torch.Tensor:
            ty = f"Tensor(a{idx}!)" if name in mutated else "Tensor"
        elif ann is int:
            ty = "int"
        elif ann is float:
            ty = "float"
        elif ann is str:
            ty = "str"
        elif ann is bool:
            ty = "bool"
        else:
            ty = "Scalar"
        parts.append(f"{ty} {name}")
    if num_outputs == 0:
        ret = "()"
    elif num_outputs == 1:
        ret = "Tensor"
    else:
        ret = "(" + ", ".join(["Tensor"] * num_outputs) + ")"
    return f"{op_name}({', '.join(parts)}) -> {ret}"


def _build_kernel_fake(kernel):
    import torch

    non_outs = [a for a in kernel.args if a["direction"] != "Out"]
    outs = [a for a in kernel.args if a["direction"] == "Out"]
    torch_views = kernel.torch_views

    def fake_impl(*inputs):
        device = None
        dim_env = {}
        for spec, val in zip(non_outs, inputs):
            if spec["direction"] == "Scalar":
                continue
            if val.ndim != len(spec["dims"]):
                raise ValueError(
                    f"{spec['name']}: expected rank {len(spec['dims'])}, got {val.ndim}"
                )
            expected_dt = torch_views.torch_dtype(spec["dtype"])
            if val.dtype != expected_dt:
                raise ValueError(
                    f"{spec['name']}: expected dtype {expected_dt}, got {val.dtype}"
                )
            if device is None:
                device = val.device
            elif val.device != device:
                raise ValueError("arguments span devices")
            for sym, ext in zip(spec["dims"], val.shape):
                if isinstance(sym, int):
                    _sym_check(ext == sym, f"expected extent {sym}")
                elif sym in dim_env:
                    _sym_check(ext == dim_env[sym], f"inconsistent dimension {sym}")
                else:
                    dim_env[sym] = ext

        res = [
            torch.empty(
                tuple(d if isinstance(d, int) else dim_env[d] for d in o["dims"]),
                dtype=torch_views.torch_dtype(o["dtype"]),
                device=device,
            )
            for o in outs
        ]
        if not res:
            return None
        return res[0] if len(res) == 1 else tuple(res)

    return fake_impl


def _analyze_program(program_kernel):
    import torch

    defn = program_kernel.definition
    param_names = list(defn.signature.parameters)
    param_set = set(param_names)
    torch_views = program_kernel.views.torch_views

    param_types = {}
    from . import In, InOut, Out
    for name,param in defn.signature.parameters.items():
        annotation = param.annotation
        if isinstance(annotation,tuple) and annotation[0] in (In,InOut,Out):
            param_types[name] = torch.Tensor
    mutates = []
    for step in defn.steps:
        if step[0] == "fill":
            dst = step[1]
            if dst in param_set:
                param_types[dst] = torch.Tensor
                if dst not in mutates:
                    mutates.append(dst)
        elif step[0] == "call":
            _, callee, operands = step
            formals = program_kernel.kernels[callee].args
            for op, spec in zip(operands, formals):
                if spec["direction"] != "Scalar":
                    op = getattr(op,"base",op)
                    if isinstance(op, str) and op in param_set:
                        param_types[op] = torch.Tensor
                        if spec["direction"] in ("Out", "InOut") and op not in mutates:
                            mutates.append(op)
                else:
                    # Probe scalar parameter reference if simple variable
                    pass

    def _closure_mentions_param(fn_obj, target_name: str) -> bool:
        if not callable(fn_obj) or not getattr(fn_obj, "__closure__", None):
            return False
        for cell in fn_obj.__closure__:
            val = cell.cell_contents
            if isinstance(val, str) and val == target_name:
                return True
            if hasattr(val, "__class__") and val.__class__.__module__ == "ast":
                import ast

                if any(
                    isinstance(n, ast.Name) and n.id == target_name
                    for n in ast.walk(val)
                ):
                    return True
            if callable(val) and _closure_mentions_param(val, target_name):
                return True
        return False

    for name in param_names:
        if name not in param_types:
            inferred = None
            for step in defn.steps:
                if step[0] == "call":
                    _, callee, operands = step
                    formals = program_kernel.kernels[callee].args
                    for op, spec in zip(operands, formals):
                        if spec["direction"] == "Scalar" and _closure_mentions_param(
                            op, name
                        ):
                            inferred = (
                                bool if spec["dtype"] == "bool" else int
                                if spec["dtype"].startswith(("i","u"))
                                else float
                            )
                            break
                if inferred is not None:
                    break
            param_types[name] = inferred or int

    param_specs = [(name, param_types[name]) for name in param_names]
    alloc_returns = [r for r in defn.returns if r not in param_set]

    def fake_impl(*inputs):
        env = dict(zip(param_names, inputs))
        device = None
        for name, ty in param_specs:
            if ty is torch.Tensor:
                v = env[name]
                if device is None:
                    device = v.device
                elif v.device != device:
                    raise ValueError("program inputs span devices")
        for step in defn.steps:
            if step[0] == "require":
                _sym_check(step[1](env))
            elif step[0] == "allocate":
                _, name, dtype, extents = step
                shape = tuple(get(env) for get in extents)
                env[name] = torch.empty(
                    shape, dtype=torch_views.torch_dtype(dtype), device=device
                )
            elif step[0] == "call":
                _, callee, operands = step
                ker = program_kernel.kernels[callee]
                dim_env = {}
                for op, spec in zip(operands, ker.args):
                    if spec["direction"] == "Scalar":
                        continue
                    val = env[op] if isinstance(op,str) else op(env)
                    if val.ndim != len(spec["dims"]):
                        raise ValueError(
                            f"{callee.name}.{spec['name']}: rank mismatch"
                        )
                    expected_dt = torch_views.torch_dtype(spec["dtype"])
                    if val.dtype != expected_dt:
                        raise ValueError(
                            f"{callee.name}.{spec['name']}: dtype mismatch"
                        )
                    for sym, ext in zip(spec["dims"], val.shape):
                        if isinstance(sym, int):
                            _sym_check(ext == sym)
                        elif sym in dim_env:
                            _sym_check(ext == dim_env[sym])
                        else:
                            dim_env[sym] = ext

        if not alloc_returns:
            return None
        if len(alloc_returns) == 1:
            return env[alloc_returns[0]]
        return tuple(env[r] for r in alloc_returns)

    return param_specs, tuple(mutates), tuple(alloc_returns), fake_impl


def _resolve_triton_trace_artifact(kernel, values, device):
    """Compile or load a TMA-free Triton artifact outside dispatch mode without touching data_ptr."""
    import torch
    from torch.utils._mode_utils import no_dispatch

    with no_dispatch(), kernel.lock:
        cache = getattr(kernel, "_triton_trace_cache", None)
        if cache is None:
            cache = {}
            kernel._triton_trace_cache = cache

        hint_facts = []
        idx_group = 0
        for spec, val in zip(kernel.runtime_args, kernel.runtime_values(values)):
            if spec["direction"] == "Scalar":
                hint_facts.append(None)
            else:
                h_shape = [int(d) for d in val.shape]
                h_strides = [int(s) for s in val.stride()]
                hint_facts.append(
                    {
                        "shape": h_shape,
                        "strides": h_strides,
                        "alias_group": idx_group,
                    }
                )
                idx_group += 1
        dimensions, constants, abi = kernel.specialization(values, hint_facts)
        geometry = tuple((tuple(f["shape"]), tuple(f["strides"])) if f else None for f in hint_facts)
        group = cache.setdefault((device, geometry, tuple(constants.items())), [])
        if kernel.disk_cache.always_compile():
            group.clear()
        artifact = None
        for cand in group:
            h_eval = kernel.domain.evaluate(cand.data["domain"], hint_facts)
            if cand.accepts(h_eval):
                artifact = cand
                break

        if artifact is None:
            from . import canonical_ir
            kernel.root = canonical_ir(kernel.definition, dimensions=dimensions, **constants)
            key = (device, False)  # allow_tma=False for wrap_triton compatibility
            target_opts = kernel.target.options(key)
            tc_fn = getattr(kernel.target, "toolchain_provenance", None)
            toolchain = tc_fn() if callable(tc_fn) else {}
            dkey = kernel.disk_cache.cache_key(
                {
                    "schema": 1,
                    "exit": "triton",
                    "build_id": kernel.build_id,
                    "configuration": getattr(kernel.compiler, "configuration", None) or {},
                    "ir": kernel.root,
                    "numerical_permissions": kernel.math_options,
                    "toolchain": toolchain,
                    "target_arch": target_opts,
                    "layout_guard": {"abi": abi, "arguments": hint_facts},
                }
            )
            mgr = kernel.disk_cache.FileCacheManager(dkey, namespace="artifacts")
            emitted_path = mgr.get_file("emitted.json")
            if emitted_path is not None:
                emitted = Path(emitted_path).read_bytes()
                receipt = mgr.get_json("receipt.json")
                kernel.disk_cache_hits += 1
            else:
                with kernel._target_compiler(key, hint_facts) as target:
                    emitted, receipt = kernel.compile_root(target)
                    kernel.mlir_compiles += 1
                if isinstance(receipt, dict):
                    receipt = dict(receipt)
                    receipt["build_id"] = kernel.build_id
                    if toolchain:
                        receipt["downstream_toolchains"] = toolchain
                mgr.put(emitted, "emitted.json")
                if isinstance(receipt, dict):
                    mgr.put_json(receipt, "receipt.json")
            data = json.loads(emitted)
            artifact = kernel.target.materialize(data)
            artifact.emitted = emitted
            artifact.receipt = receipt
            group.append(artifact)

        rows = artifact.data["rows"]
        if len(rows) == 1:
            row = rows[0]
        else:
            h_m, h_n = kernel.domain.evaluate(artifact.data["domain"], hint_facts)
            payload = {
                "schema": 1,
                "exit": "triton",
                "artifact_sha256": artifact.sha256(),
                "device_arch": artifact.device_arch(device),
                "layout_guard": [
                    h_m,
                    h_n,
                    [
                        [str(v.dtype), [_hint_int(s) for s in v.stride()], True]
                        for spec, v in zip(kernel.runtime_args, kernel.runtime_values(values))
                        if spec["direction"] != "Scalar"
                    ],
                ],
            }
            disk_hit = kernel.disk_cache.get_autotune(payload)
            row = None
            if disk_hit is not None:
                winner_id, _ = disk_hit
                row = next((r for r in rows if r["id"] == winner_id), None)
            if row is None:
                row = rows[0]
        return artifact, row


def _launch_triton_step_wrapped(kernel, values, device):
    """Traceable launch of a single Triton kernel step via torch.library.wrap_triton."""
    import torch
    from torch.library import wrap_triton

    artifact, row = _resolve_triton_trace_artifact(kernel, values, device)
    values = kernel.runtime_values(values)
    sym_facts = [
        None
        if spec["direction"] == "Scalar"
        else {
            "shape": list(v.shape),
            "strides": list(v.stride()),
            "alias_group": i,
        }
        for i, (spec, v) in enumerate(zip(kernel.runtime_args, values))
    ]
    m, n = kernel.domain.evaluate(artifact.data["domain"], sym_facts)
    guard = artifact.data["guard"]
    if guard["min_width"] > 1:
        _sym_check(n >= guard["min_width"], "width below compiled Triton guard")
    if guard["max_width"] is not None:
        _sym_check(n <= guard["max_width"], "width above compiled Triton guard")

    views = (
        kernel.domain.bind_views(artifact.data["domain"], sym_facts, values)
        if "views" in artifact.data["domain"]
        else values
    )

    pre_stage = artifact.data.get("pre_stage")
    ws = None
    if pre_stage is not None:
        ws_spec = pre_stage["workspace"]
        ws = torch.empty(
            tuple(ws_spec["shape"]),
            dtype=kernel.torch_views.torch_dtype(ws_spec["dtype"]),
            device=device,
        )
        pre_args = (*(views[i] for i in pre_stage["arg_slots"]), ws)
        pg = tuple(pre_stage["grid"])
        wrap_triton(artifact.pre_kernel)[pg](
            *pre_args,
            ROWS=pre_stage["rows"],
            WIDTH=pre_stage["width"],
            enable_fp_fusion=pre_stage.get("enable_fp_fusion", False),
            **pre_stage["native"],
        )

    if artifact.data.get("library_gemm"):
        torch.matmul(
            views[pre_stage["lhs_slot"]],
            ws,
            out=views[pre_stage["out_slot"]],
        )
        return

    if artifact.data.get("matrix_views") or artifact.data.get("direct_views"):
        flat_args = (*views, ws) if ws is not None else tuple(views)
    else:
        flat_list = []
        inner_is_list = isinstance(artifact.data["domain"]["inner"], list)
        for v in views:
            flat_list.append(v)
            if isinstance(v, torch.Tensor):
                if inner_is_list:
                    if v.ndim > 1:
                        flat_list.extend(v.shape)
                elif v.ndim > 2:
                    flat_list.extend(v.shape[:-1])
                flat_list.extend(v.stride())
        flat_list.extend((m, n))
        flat_args = tuple(flat_list)

    grid_mod = kernel.compiler.runtime("block", "binding.grid")
    g = grid_mod.grid(artifact.data["grid"], (m, n), row)
    wrap_triton(artifact.kernel)[g](
        *flat_args,
        ROWS=row["rows"],
        WIDTH=row["width"],
        enable_fp_fusion=artifact.data.get("enable_fp_fusion", False),
        **row["native"],
    )


def _triton_registration():
    try:
        from torch.library import triton_op, wrap_triton
        from torch._library.triton import is_wrap_triton_enabled
    except ImportError as exc:
        raise RuntimeError("Registering Triton kernels requires torch.library.triton_op and wrap_triton; upgrade PyTorch with matching CUDA/Triton packages.") from exc
    return triton_op, is_wrap_triton_enabled


def build_kernel_torch_op(kernel):
    """Register a compiled Kernel with PyTorch according to its exit's native ecosystem."""
    import torch

    non_outs = [a for a in kernel.args if a["direction"] != "Out"]
    outs = [a for a in kernel.args if a["direction"] == "Out"]
    param_specs = []
    mutates = []
    for a in non_outs:
        if a["direction"] == "Scalar":
            ann = str if a["name"] in kernel.enum_types else (
                bool if a["dtype"]=="bool" else int if a["dtype"].startswith(("i","u")) else float)
        else:
            ann = torch.Tensor
            if a["direction"] == "InOut":
                mutates.append(a["name"])
        param_specs.append((a["name"], ann))
    ret_ann = _return_annotation_for_count(len(outs))
    fake_fn = _build_kernel_fake(kernel)
    op_name = _next_op_name(f"{kernel.name}_{kernel.backend}", kernel.compiler)

    def decode(inputs):
        if not kernel.enum_types:
            return inputs
        return tuple(kernel.enum_types[a["name"]][v] if a["name"] in kernel.enum_types else v
                     for a, v in zip(non_outs, inputs, strict=True))

    def _extract_out_only(dispatch_res):
        if not outs:
            return None
        if len(kernel._result_indices) == len(outs):
            return dispatch_res
        # Mixed InOut + Out: extract only Out slots
        out_positions = [
            pos
            for pos, slot_idx in enumerate(kernel._result_indices)
            if kernel.args[slot_idx]["direction"] == "Out"
        ]
        if len(out_positions) == 1:
            return dispatch_res[out_positions[0]]
        return tuple(dispatch_res[p] for p in out_positions)

    if not hasattr(torch.library, "custom_op"):
        schema_str = _schema_string(op_name, param_specs, mutates, len(outs))
        from ._mlu_library import register

        def mlu_impl(*inputs):
            return _extract_out_only(kernel._dispatch(decode(inputs)))

        return register(op_name, schema_str, mlu_impl, fake_fn)

    if kernel.backend == "triton":
        triton_op, is_wrap_triton_enabled = _triton_registration()

        def triton_impl(*inputs):
            inputs = decode(inputs)
            if not is_wrap_triton_enabled():
                return _extract_out_only(kernel._dispatch(inputs))
            alloc = fake_fn(*inputs)
            out_list = (
                ()
                if not outs
                else ((alloc,) if len(outs) == 1 else tuple(alloc))
            )
            values = [None] * len(kernel.args)
            for idx, val in zip(kernel._non_out_indices, inputs):
                values[idx] = val
            for idx, val in zip(kernel._out_indices, out_list):
                values[idx] = val
            device = next(v.device for v in values if isinstance(v, torch.Tensor))
            _launch_triton_step_wrapped(kernel, tuple(values), device)
            return alloc

        _attach_signature(triton_impl, param_specs, ret_ann)
        return triton_op(
            f"intentdsl::{op_name}", triton_impl, mutates_args=tuple(mutates)
        )

    from torch.library import custom_op

    def custom_impl(*inputs):
        return _extract_out_only(kernel._dispatch(decode(inputs)))

    _attach_signature(custom_impl, param_specs, ret_ann)
    op_def = custom_op(
        f"intentdsl::{op_name}", custom_impl, mutates_args=tuple(mutates)
    )
    op_def.register_fake(fake_fn)
    return op_def


def build_program_torch_op(program_kernel):
    """Register a compiled ProgramKernel with PyTorch."""
    import torch

    param_specs, mutates, alloc_returns, fake_fn = _analyze_program(program_kernel)
    defn = program_kernel.definition
    param_names = [name for name, _ in param_specs]
    param_set = set(param_names)
    ret_ann = _return_annotation_for_count(len(alloc_returns))
    backend = program_kernel.backend
    op_name = _next_op_name(f"{defn.name}_{backend}", program_kernel.compiler)

    def _extract_alloc_returns(full_res):
        if not alloc_returns:
            return None
        if not defn.multiple:
            return full_res
        ret_map = dict(zip(defn.returns, full_res))
        if len(alloc_returns) == 1:
            return ret_map[alloc_returns[0]]
        return tuple(ret_map[r] for r in alloc_returns)

    if not hasattr(torch.library, "custom_op"):
        schema_str = _schema_string(
            op_name, param_specs, mutates, len(alloc_returns)
        )
        from ._mlu_library import register

        def mlu_prog_impl(*inputs):
            return _extract_alloc_returns(program_kernel.run(*inputs))

        return register(op_name, schema_str, mlu_prog_impl, fake_fn), alloc_returns

    if backend == "triton":
        triton_op, is_wrap_triton_enabled = _triton_registration()

        torch_views = program_kernel.views.torch_views

        def triton_prog_impl(*inputs):
            if not is_wrap_triton_enabled():
                return _extract_alloc_returns(program_kernel.run(*inputs))
            env = dict(zip(param_names, inputs))
            device = next(
                env[n].device for n, ty in param_specs if ty is torch.Tensor
            )
            for step in defn.steps:
                if step[0] == "require":
                    _sym_check(step[1](env))
                elif step[0] == "allocate":
                    _, name, dtype, extents = step
                    shape = tuple(get(env) for get in extents)
                    env[name] = torch.empty(
                        shape, dtype=torch_views.torch_dtype(dtype), device=device
                    )
                elif step[0] == "fill":
                    _, dst, val_fn = step
                    env[dst].fill_(val_fn(env))
                else:
                    _, callee, operands = step
                    ker = program_kernel.kernels[callee]
                    vals = tuple(
                        env[op] if isinstance(op, str) else op(env)
                        for op in operands
                    )
                    _launch_triton_step_wrapped(ker, vals, device)
            if not alloc_returns:
                return None
            if len(alloc_returns) == 1:
                return env[alloc_returns[0]]
            return tuple(env[r] for r in alloc_returns)

        _attach_signature(triton_prog_impl, param_specs, ret_ann)
        op_def = triton_op(
            f"intentdsl::{op_name}", triton_prog_impl, mutates_args=mutates
        )
        return op_def, alloc_returns

    from torch.library import custom_op

    def custom_prog_impl(*inputs):
        return _extract_alloc_returns(program_kernel.run(*inputs))

    _attach_signature(custom_prog_impl, param_specs, ret_ann)
    op_def = custom_op(
        f"intentdsl::{op_name}", custom_prog_impl, mutates_args=mutates
    )
    op_def.register_fake(fake_fn)
    return op_def, alloc_returns


def register_autograd_on_target(target, backward, *, setup_context=None):
    """Pair an IntentDSL forward operator with an author-written backward function or kernel."""
    import torch
    from . import Definition, jit
    from .composition import Program

    op_def = target.torch_op
    if not hasattr(op_def, "register_autograd"):
        raise RuntimeError(
            "Registering this gradient requires custom_op.register_autograd; upgrade PyTorch to a version supporting it."
        )

    # Shorthand: if backward is an IntentDSL Definition/Program/Kernel/ProgramKernel
    # and setup_context is omitted, save forward tensor inputs & scalars and call
    # backward(*forward_inputs, *grads).
    is_intent_bwd = isinstance(backward, (Definition, Program)) or hasattr(
        backward, "torch_op"
    )
    if is_intent_bwd and setup_context is None:
        if isinstance(backward, (Definition, Program)):
            backend = getattr(target, "backend", None) or next(
                iter(target.kernels.values())
            ).backend
            bwd_op = jit(backward, backend=backend)
        else:
            bwd_op = backward

        def auto_setup(ctx, inputs, output):
            is_tensor = [isinstance(v, torch.Tensor) for v in inputs]
            saved_names = getattr(getattr(target,"definition",None),"saved",())
            saved = []
            ctx._intent_saved_positions = []
            if saved_names:
                outputs = output if isinstance(output,tuple) else (output,)
                for name in saved_names:
                    pos = target._alloc_returns.index(name)
                    saved.append(outputs[pos])
                    ctx._intent_saved_positions.append(pos)
                ctx.mark_non_differentiable(*saved)
            ctx.save_for_backward(*(v for v, t in zip(inputs, is_tensor) if t),*saved)
            ctx._intent_is_tensor = is_tensor
            ctx._intent_scalars = [v for v, t in zip(inputs, is_tensor) if not t]

        def auto_backward(ctx, *grads):
            saved = iter(ctx.saved_tensors)
            scalars = iter(ctx._intent_scalars)
            full_inputs = [
                next(saved) if t else next(scalars) for t in ctx._intent_is_tensor
            ]
            output_grads = [grad for i,grad in enumerate(grads) if i not in ctx._intent_saved_positions]
            raw = bwd_op(*full_inputs, *saved, *output_grads)
            grad_tensors = raw if isinstance(raw, tuple) else (raw,)
            gt_iter = iter(grad_tensors)
            result = tuple(
                next(gt_iter) if t else None for t in ctx._intent_is_tensor
            )
            return result[0] if len(result) == 1 else result

        op_def.register_autograd(auto_backward, setup_context=auto_setup)
        target._has_autograd = True
        return target

    op_def.register_autograd(backward, setup_context=setup_context)
    target._has_autograd = True
    return target
