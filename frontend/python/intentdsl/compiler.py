"""Compilation artifacts and bound launches have independent lifetimes."""

import ast
from functools import lru_cache
from enum import Enum
from dataclasses import dataclass
import json
import os
import re
from pathlib import Path
from threading import RLock
from weakref import WeakValueDictionary
from . import BUILD_ID, Definition, canonical_ir
from .source import Source, diagnose, native_error
from .signature import SignatureMismatch, bind_view, resolve_signature, signature
try:
    import torch as _torch_mod

    _TORCH_TENSOR = _torch_mod.Tensor
except ImportError:
    _torch_mod = None
    _TORCH_TENSOR = ()
from .completion import Completion


@lru_cache(maxsize=256)
def _specialized_root(definition, dimensions, constants):
    return canonical_ir(definition, dimensions=dict(dimensions), **dict(constants))


@dataclass(frozen=True)
class _FastEntry:
    call: object
    facts: list
    has_projected_views: bool
    is_torch: bool
    device: object
    out_specs: tuple
    result_indices: tuple
    single_result: bool
    batch_shapes: tuple


def _fast_arg_token(v):
    tv = type(v)
    if tv in (int, float):
        return (tv, v)
    mod = tv.__module__
    if mod == "torch" and tv.__name__ == "Tensor":
        return (
            tv,
            v.device,
            v.dtype,
            tuple(v.shape),
            tuple(v.stride()),
            (v.data_ptr() & 15) == 0,
        )
    if mod == "numpy" and tv.__name__ == "ndarray":
        return (
            tv,
            v.dtype,
            v.shape,
            v.strides,
            (v.ctypes.data & 15) == 0,
            v.flags.writeable,
        )
    return None


def _disjoint_storages(tensors, is_torch):
    if len(tensors) <= 1:
        return True
    if is_torch:
        ptrs = {
            (t.untyped_storage() if hasattr(t, "untyped_storage") else t.storage()).data_ptr()
            for t in tensors
        }
        return len(ptrs) == len(tensors)
    import numpy as np

    for i in range(len(tensors)):
        for j in range(i + 1, len(tensors)):
            if np.shares_memory(tensors[i], tensors[j], max_work=100):
                return False
    return True


# Separate JIT objects can bind the same immutable emitted package. Keep its
# target module alive only while a JIT or prepared call still owns it.
_materialized = WeakValueDictionary()
_materialize_lock = RLock()


class Kernel:
    def __init__(self, compiler, definition, backend, *, math_options=None):
        self.compiler = compiler
        self.definition = definition
        self.name = getattr(definition, "name", "kernel")
        self.source = definition.source
        self.root = None
        origin = getattr(definition, "origin", None) or Source.string(self.source.decode())
        node = origin.parse(self.source).body[0]
        self.declaration = origin.at(node, node.name)
        with diagnose(self.declaration):
            self.args = signature(node, dict(getattr(definition,"symbols",())), origin)
        self.runtime_args = [arg for arg in self.args if not arg.get("constexpr")]
        symbols = dict(getattr(definition, "symbols", ()))
        ast_roots = [node, *(
            (getattr(s, "origin", None) or Source.string(s.source.decode())).parse(s.source)
            for s in symbols.values() if isinstance(s, Definition)
        )]
        has_require = any(
            isinstance(sub, ast.Call)
            and (getattr(sub.func, "attr", None) == "require" or getattr(sub.func, "id", None) == "require")
            for tree in ast_roots for sub in ast.walk(tree)
        )
        self._scalar_slots = (
            frozenset(
                i for i, arg in enumerate(self.runtime_args)
                if arg["direction"] == "Scalar"
                and arg["dtype"] in ("index", "i32", "i64", "u32", "u64", "i16", "u16", "i8", "u8", "bool")
            )
            if has_require else frozenset()
        )
        self.enum_types = {arg["name"]: symbols[arg["dtype"]] for arg in self.args
                           if arg.get("constexpr") and isinstance(symbols.get(arg["dtype"]), type)
                           and issubclass(symbols[arg["dtype"]], Enum)}
        self._non_out_indices = tuple(
            i for i, a in enumerate(self.args) if a["direction"] != "Out"
        )
        self._input_defaults = dict(getattr(definition,"defaults",()))
        self._out_indices = tuple(
            i for i, a in enumerate(self.args) if a["direction"] == "Out"
        )
        self._result_indices = tuple(
            i for i, a in enumerate(self.args) if a["direction"] in ("Out", "InOut")
        )
        self._first_non_out_tensor_pos = next(
            (
                pos
                for pos, idx in enumerate(self._non_out_indices)
                if self.args[idx]["direction"] != "Scalar"
            ),
            None,
        )
        self._inout_positions_in_inputs = tuple(
            pos
            for pos, idx in enumerate(self._non_out_indices)
            if self.args[idx]["direction"] == "InOut"
        )
        views = compiler.runtime("kir", "binding.views")
        self.batch_axes = tuple(a["dims"][0] if a["dims"] and str(a["dims"][0]).startswith("*")
                                else None for a in self.args)
        self.generic = any(self.batch_axes) or any("dtype_var" in a for a in self.args)
        self.binding = (views.Signature(self.args, self.bound_signature)
                        if self.generic else views.Signature(self.args))
        self._batch_plans = {}
        self.domain = compiler.runtime("kir", "binding.domain")
        self.disk_cache = compiler.runtime("kir", "cache.disk")
        self.torch_views = compiler.runtime("kir", "binding.torch_views")
        self.numpy_views = compiler.runtime("kir", "binding.numpy_views")
        self.target = compiler.runtime(backend, "binding.target").Target()
        self.backend = backend
        self.math_options = dict(math_options or {})
        self.build_id = BUILD_ID
        self.artifacts = {}
        self._fast_table = {}
        self.mlir_compiles = 0
        self.disk_cache_hits = 0
        self.lock = RLock()
        self._has_autograd = False
        self._torch_op = None
        if _torch_mod is not None and hasattr(_torch_mod, "library"):
            from .torch_ops import build_kernel_torch_op

            self._torch_op = build_kernel_torch_op(self)

    @property
    def torch_op(self):
        return self._torch_op

    op = torch_op

    def register_autograd(self, backward, *, setup_context=None):
        from .torch_ops import register_autograd_on_target

        return register_autograd_on_target(
            self, backward, setup_context=setup_context
        )

    def _with_defaults(self, inputs, keywords=None):
        if len(inputs) == len(self._non_out_indices) and not keywords:
            return inputs
        if len(inputs) > len(self._non_out_indices):
            raise TypeError("input count differs from signature")
        names = [self.args[i]["name"] for i in self._non_out_indices[len(inputs):]]
        if keywords and keywords.keys() - set(names):
            raise TypeError("unexpected or duplicate kernel keyword")
        defaults = {**self._input_defaults, **(keywords or {})}
        if any(n not in defaults for n in names):
            raise TypeError("missing required kernel argument")
        return (*inputs, *(defaults[n] for n in names))

    def _profile(self, device, values):
        key = self.target.profile(device, values)
        check = getattr(self.target, "unsupported_view", None)
        if check:
            reason = check(device, values)
            if reason:
                raise SignatureMismatch(reason)
        return key

    def compilation_target(self, *inputs, outputs=None, **keywords):
        """Open the same configured compiler as prepare, for explicit development observation."""
        values, _, device = self.binding.bind(self._with_defaults(inputs, keywords), outputs)
        facts = self.domain.arguments(
            self.runtime_args, self.runtime_values(values), scalar_slots=self._scalar_slots
        )
        key = self._profile(device, values)
        shapes, _ = self._batch_plan(values, facts, key)
        if shapes:
            logical = self.runtime_values(self._logical_views(values, shapes))
            facts = self.domain.arguments(self.runtime_args, logical, scalar_slots=self._scalar_slots)
            key = self._profile(device, logical)
        return self._target_compiler(key, facts)

    def _target_compiler(self, key, facts):
        options = dict(self.target.options(key), **self.math_options, arguments=facts)
        return self.compiler.derive({"exits": {self.backend: {"options": options}}})

    def runtime_values(self, values):
        return tuple(v for arg, v in zip(self.args, values, strict=True) if not arg.get("constexpr"))

    def bound_signature(self, inputs, outputs=None, *, shapes=None):
        bindings = {}
        slots = list(zip(self._non_out_indices, inputs, strict=True))
        if outputs is not None:
            explicit = outputs if isinstance(outputs, (list, tuple)) else (outputs,)
            slots.extend(zip(self._out_indices, explicit, strict=True))
        for i, value in slots:
            arg = self.args[i]
            if arg["direction"] == "Scalar":
                continue
            adapter = self.torch_views if self.torch_views.accepts(value) else self.numpy_views
            shape = shapes[arg["name"]] if shapes is not None else tuple(value.shape)
            bind_view(arg, adapter.describe_dtype(value.dtype), shape, bindings)
        for i in self._out_indices:
            spec = self.args[i]
            for dim in spec["dims"]:
                if isinstance(dim, str) and dim not in bindings:
                    raise SignatureMismatch(f"{spec['name']}: cannot infer dimension {dim}; supply an output view")
        return bindings, resolve_signature(self.args, bindings)

    def _batch_plan(self, values, facts, key):
        """Negotiate the logical view ABI at KIR before binding backend launch facts."""
        if len(set(filter(None, self.batch_axes))) != 1:
            return (), None
        slots = [(i, v.ndim - len(a["dims"]) + 1) for i, (a, v) in
                 enumerate(zip(self.args, values)) if self.batch_axes[i]]
        if slots[0][1] == 1 or (slots[0][1] == 0 and all(values[i].ndim >= 2 for i, _ in slots)):
            return (), None
        dimensions, constants, _ = self.specialization(values, facts)
        geometry = tuple((tuple(f["shape"]), tuple(f["strides"]), f["alias_group"])
                         if f and "shape" in f else (f or {}).get("scalar") for f in facts)
        signature = key, geometry, tuple(dimensions.items()), tuple(constants.items())
        if signature not in self._batch_plans or self.disk_cache.always_compile():
            root = self.specialized_root(dimensions, constants)
            by_slot = {self.args[i]["name"]: rank for i, rank in slots}
            physical = [dict(f, batch_rank=by_slot[a["name"]]) if a["name"] in by_slot else f
                        for a, f in zip(self.runtime_args, facts, strict=True)]
            from .cache import compile_cached

            options = dict(self.target.options(key), **self.math_options, arguments=physical)
            try:
                lowered, _, _ = compile_cached(self.compiler, root, self.backend, {"options": options},
                                               {}, through="kir@canonical")
            except ValueError as exc:
                raise native_error(exc, self.definition, self.declaration) from exc
            # MLIR prints embedded quotation marks in StringAttr as hex escapes.
            # Bind exactly the view shapes published by the native boundary.
            abi_text = re.search(rb'\bkir\.abi = "((?:[^"\\]|\\.)*)"', lowered)[1]
            abi = json.loads(re.sub(rb"\\([\da-fA-F]{2})", lambda m: bytes.fromhex(m[1].decode()), abi_text))
            views = {a["name"]: tuple(a["dims"]) for a in abi}
            shapes = tuple((i, views[self.args[i]["name"]]) for i, _ in slots
                           if views[self.args[i]["name"]] != tuple(values[i].shape))
            self._batch_plans[signature] = shapes, lowered
        return self._batch_plans[signature]

    def _logical_views(self, values, shapes):
        if not shapes:
            return values
        values = list(values)
        for i, shape in shapes:
            v = values[i]
            values[i] = v.view(shape) if self.torch_views.accepts(v) else v.reshape(shape)
        return tuple(values)

    def specialization(self, values, facts):
        constants = {arg["name"]: v for arg, v in zip(self.args, values, strict=True)
                     if arg.get("constexpr")}
        if self.generic:
            shapes = {a["name"]: f["shape"] for a, f in zip(self.runtime_args, facts, strict=True)
                      if a["direction"] != "Scalar"}
            bindings, args = self.bound_signature(tuple(values[i] for i in self._non_out_indices),
                                                  tuple(values[i] for i in self._out_indices), shapes=shapes)
            return bindings, constants, [a for a in args if not a.get("constexpr")]
        dimensions = {d: n for arg, fact in zip(self.runtime_args, facts, strict=True)
                      if fact is not None and "shape" in fact
                      for d, n in zip(arg["dims"], fact["shape"], strict=True)
                      if isinstance(d, str)}
        abi = [dict(arg, dims=[dimensions.get(d, d) for d in arg["dims"]])
               for arg in self.runtime_args]
        return dimensions, constants, abi

    def prepare(self, *inputs, outputs=None, artifact_file=None, **keywords):
        physical, result, device = self.binding.bind(self._with_defaults(inputs, keywords), outputs)
        values = physical
        with self.lock:
            runtime_values = self.runtime_values(values)
            facts = self.domain.arguments(
                self.runtime_args, runtime_values, scalar_slots=self._scalar_slots
            )
            key = self._profile(device, runtime_values)
            shapes, batch_root = self._batch_plan(values, facts, key)
            if shapes:
                values = self._logical_views(values, shapes)
                runtime_values = self.runtime_values(values)
                physical_facts = facts
                facts = self.domain.arguments(self.runtime_args, runtime_values, scalar_slots=self._scalar_slots)
                for f, physical_fact in zip(facts, physical_facts):
                    if f and "shape" in f and f["shape"] != physical_fact["shape"]:
                        f["batch_view"] = physical_fact
                key = self._profile(device, runtime_values)
            dimensions, constants, abi = self.specialization(values, facts)
            # The cost model consumes exact iteration counts and per-view strides.
            geometry_key = tuple(
                None if a is None else (
                    ("scalar", a["scalar"]) if "scalar" in a
                    else (tuple(a["shape"]), tuple(a["strides"]), a.get("alias_group"))
                )
                for a in facts
            )
            cache_key = (self.build_id, key, geometry_key, batch_root, tuple(constants.items()),
                         tuple(dimensions.items()) if self.generic else ())
            group = self.artifacts.setdefault(cache_key, []) if artifact_file is None else []
            if self.disk_cache.always_compile():
                group.clear()
            artifact = next(
                (a for a in group if a.accepts(self.domain.evaluate(a.data["domain"], facts))),
                None,
            )
            if artifact is None:
                if getattr(device, "type", None) == "cuda":
                    import torch

                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "Cannot compile an IntentDSL kernel during CUDA Graph capture; "
                            "call prepare() or warmup() before capture"
                        )
                self.root = batch_root or self.specialized_root(dimensions, constants)
                if artifact_file is None:
                    emitted, receipt = self.emit_artifact(key, facts, batch_checkpoint=batch_root is not None)
                else:
                    from compilerinfra.measured import unpack

                    self.target.options(key)
                    receipt, emitted = unpack(Path(artifact_file).read_bytes())
                    if receipt["exit"] != self.backend:
                        raise ValueError("measured program exit differs from selected backend")
                    receipt["build_id"] = self.build_id
                    if hasattr(self.target, "toolchain_provenance"):
                        receipt["downstream_toolchains"] = self.target.toolchain_provenance()
                data = json.loads(emitted)
                emitted_abi = data["domain"].get("public_abi", data["abi"])
                if artifact_file is not None:
                    emitted_abi = [dict(arg, dims=[dimensions.get(d, d) for d in arg["dims"]])
                                   for arg in emitted_abi]
                if emitted_abi != abi:
                    raise ValueError(f"compiled ABI differs from author signature: expected {abi}, got {emitted_abi}")
                share = artifact_file is None and not self.disk_cache.always_compile()
                module_key = (self.compiler.library, self.backend, key, receipt["compilation_id"]) if share else None
                with _materialize_lock:
                    artifact = _materialized.get(module_key) if share else None
                    if artifact is None:
                        artifact = self.target.materialize(data)
                        artifact.emitted = emitted
                        artifact.receipt = receipt
                        if share:
                            _materialized[module_key] = artifact
                group.append(artifact)
        shape = self.domain.evaluate(artifact.data["domain"], facts)
        views = self.domain.bind_views(artifact.data["domain"], facts, runtime_values)
        call = artifact.bind(views, result, device, shape, key)
        # A prepared call may outlive its JIT object. Pin its installed module namespace.
        call.compiler_owner = self.compiler
        call.batch_shapes = tuple((i, tuple(v.shape)) for i, (p, v) in enumerate(zip(
            self.runtime_values(physical), runtime_values)) if p is not v)
        call.completion_type = Completion
        call.submit = self.target.submit
        return call

    def specialized_root(self, dimensions, constants):
        if not isinstance(self.definition, Definition):
            return canonical_ir(self.definition, dimensions=dimensions, **constants)
        return _specialized_root(self.definition, tuple(dimensions.items()), tuple(constants.items()))

    def emit_artifact(self, key, facts, *, batch_checkpoint=False):
        from .cache import compile_cached

        options = dict(self.target.options(key), **self.math_options, arguments=facts)
        provenance = getattr(self.target, "toolchain_provenance", None)
        toolchain = provenance() if provenance else {}
        try:
            emitted, receipt, hit = compile_cached(
                self.compiler, self.root, self.backend, {"options": options}, toolchain,
                after="kir@canonical" if batch_checkpoint else None,
            )
            self.disk_cache_hits += int(hit)
            self.mlir_compiles += int(not hit)
            return emitted, receipt
        except ValueError as exc:
            diagnostic = native_error(exc, self.definition, self.declaration)
            raise diagnostic from exc

    def _cpu_env_token(self):
        if self.backend in ("weft", "mojo"):
            return (tuple(sorted(os.sched_getaffinity(0))), os.environ.get("INTENT_CPU_THREADS", ""))
        return None

    def _dispatch(self, inputs, explicit_outputs=None):
        in_tokens = []
        tensors = []
        is_torch = None
        can_fast = True
        for v in inputs:
            tok = _fast_arg_token(v)
            if tok is None:
                can_fast = False
                break
            in_tokens.append(tok)
            if tok[0] not in (int, float):
                t_flag = tok[0].__module__ == "torch"
                if is_torch is not None and is_torch != t_flag:
                    can_fast = False
                    break
                is_torch = t_flag
                tensors.append(v)

        out_tokens = None
        if can_fast and explicit_outputs is not None:
            out_list = explicit_outputs if isinstance(explicit_outputs, (tuple, list)) else (explicit_outputs,)
            tmp_out = []
            for v in out_list:
                tok = _fast_arg_token(v)
                if tok is None or tok[0] in (int, float):
                    can_fast = False
                    break
                t_flag = tok[0].__module__ == "torch"
                if is_torch is not None and is_torch != t_flag:
                    can_fast = False
                    break
                is_torch = t_flag
                tmp_out.append(tok)
                tensors.append(v)
            out_tokens = tuple(tmp_out)
        else:
            out_list = None

        if can_fast and is_torch is not None and _disjoint_storages(tensors, is_torch):
            fast_key = (self._cpu_env_token(), os.environ.get("INTENT_AUTOTUNE"), tuple(in_tokens), out_tokens)
            entry = None if self.disk_cache.always_compile() else self._fast_table.get(fast_key)
            if entry is not None:
                if out_list is None:
                    if entry.is_torch:
                        import torch

                        alloc_outs = [
                            torch.empty(sh, dtype=dt, device=entry.device)
                            for sh, dt in entry.out_specs
                        ]
                    else:
                        alloc_outs = [
                            self.numpy_views.allocate(sh, dt, entry.device)
                            for sh, dt in entry.out_specs
                        ]
                else:
                    alloc_outs = out_list

                values = [None] * len(self.args)
                for idx, val in zip(self._non_out_indices, inputs):
                    values[idx] = val
                for idx, val in zip(self._out_indices, alloc_outs):
                    values[idx] = val
                values_t = self.runtime_values(values)
                values_t = self._logical_views(values_t, entry.batch_shapes)
                views = (
                    self.domain.bind_views(entry.call.artifact.data["domain"], entry.facts, values_t)
                    if entry.has_projected_views
                    else values_t
                )
                entry.call.launch_bound(views)
                if entry.single_result:
                    return values[entry.result_indices[0]]
                return tuple(values[i] for i in entry.result_indices)
        else:
            fast_key = None

        call = self.prepare(*inputs, outputs=explicit_outputs)
        call.execute()
        res = call.result()

        if fast_key is not None and hasattr(call, "launch_bound"):
            capturing = False
            if is_torch and getattr(call.device, "type", None) == "cuda":
                import torch

                capturing = torch.cuda.is_current_stream_capturing()
            if not capturing:
                values, _, device = self.binding.bind(inputs, explicit_outputs)
                logical = self._logical_views(self.runtime_values(values), call.batch_shapes)
                facts = self.domain.arguments(self.runtime_args, logical)
                out_specs = []
                for idx in self._out_indices:
                    sh = tuple(values[idx].shape)
                    dt = (
                        values[idx].dtype
                        if is_torch
                        else self.numpy_views.describe_dtype(values[idx].dtype)
                    )
                    out_specs.append((sh, dt))
                self._fast_table[fast_key] = _FastEntry(
                    call=call,
                    facts=facts,
                    has_projected_views="views" in call.artifact.data["domain"],
                    is_torch=is_torch,
                    device=device,
                    out_specs=tuple(out_specs),
                    result_indices=self._result_indices,
                    single_result=len(self._result_indices) == 1,
                    batch_shapes=call.batch_shapes,
                )
        return res

    def warmup(self, *inputs, outputs=None, **keywords):
        """Compile, select winning row, and warm device module caches without mutating caller data."""
        inputs = self._with_defaults(inputs, keywords)
        safe_inputs = list(inputs)
        for pos, slot_idx in enumerate(self._non_out_indices):
            if self.args[slot_idx]["direction"] == "InOut":
                v = safe_inputs[pos]
                safe_inputs[pos] = v.clone() if hasattr(v, "clone") else v.copy()
        safe_outputs = None
        if outputs is not None:
            out_seq = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
            cloned_outs = tuple(
                v.clone() if hasattr(v, "clone") else v.copy() for v in out_seq
            )
            safe_outputs = (
                cloned_outs[0]
                if not isinstance(outputs, (tuple, list)) and len(cloned_outs) == 1
                else cloned_outs
            )
        self._dispatch(tuple(safe_inputs), explicit_outputs=safe_outputs)
        call = self.prepare(*safe_inputs, outputs=safe_outputs)
        call.execute()
        dev_type = getattr(call.device, "type", None)
        if dev_type in ("cuda", "mlu"):
            import torch

            getattr(torch, dev_type).current_stream(call.device).synchronize()
        return call

    def run(self, *inputs, **keywords):
        inputs = self._with_defaults(inputs, keywords)
        return self._dispatch(inputs)

    def _needs_torch_dispatcher(self, args):
        if self.backend == "bangc":
            return True
        if _torch_mod.compiler.is_compiling():
            return True
        first = args[self._first_non_out_tensor_pos]
        if type(first) is not _TORCH_TENSOR or first.is_meta:
            return True
        if self._has_autograd and _torch_mod.is_grad_enabled():
            for a in args:
                if isinstance(a, _TORCH_TENSOR) and a.requires_grad:
                    return True
        if getattr(_torch_mod._C, "_is_any_torch_dispatch_mode", lambda: False)():
            return True
        return False

    def __call__(self, *args, outputs=None, **keywords):
        if self._out_indices and outputs is None and not keywords and len(args) == len(self.args):
            ins = tuple(args[i] for i in self._non_out_indices)
            outs = tuple(args[i] for i in self._out_indices)
            return self._dispatch(ins, explicit_outputs=outs)
        args = self._with_defaults(args, keywords)
        if (
            outputs is None
            and len(args) == len(self._non_out_indices)
            and self._torch_op is not None
            and self._first_non_out_tensor_pos is not None
            and isinstance(args[self._first_non_out_tensor_pos], _TORCH_TENSOR)
            and self._needs_torch_dispatcher(args)
        ):
            dispatch_args = tuple(v.name if isinstance(v, Enum) else v for v in args) if self.enum_types else args
            out_res = self._torch_op(*dispatch_args)
            if not self._out_indices:
                if len(self._inout_positions_in_inputs) == 1:
                    return args[self._inout_positions_in_inputs[0]]
                return tuple(args[p] for p in self._inout_positions_in_inputs)
            if not self._inout_positions_in_inputs:
                return out_res
            # Mixed InOut + Out: reconstruct full _result_indices order
            out_iter = iter(out_res if len(self._out_indices) > 1 else (out_res,))
            inout_map = {
                self._non_out_indices[p]: args[p]
                for p in self._inout_positions_in_inputs
            }
            full = [
                inout_map[i] if i in inout_map else next(out_iter)
                for i in self._result_indices
            ]
            return full[0] if len(full) == 1 else tuple(full)

        return self._dispatch(args, explicit_outputs=outputs)
