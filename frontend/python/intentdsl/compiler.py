"""Compilation artifacts and bound launches have independent lifetimes."""

import ast
from dataclasses import dataclass
import json
import os
from pathlib import Path
from threading import RLock
from . import BUILD_ID
from .signature import signature
try:
    import torch as _torch_mod

    _TORCH_TENSOR = _torch_mod.Tensor
except ImportError:
    _torch_mod = None
    _TORCH_TENSOR = ()
from .completion import Completion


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
            v.dtype.str,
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


class Kernel:
    def __init__(self, compiler, definition, backend, *, math_options=None):
        self.compiler = compiler
        self.definition = definition
        self.name = getattr(definition, "name", "kernel")
        self.source = definition.source
        self.root = None
        self.args = signature(ast.parse(self.source).body[0], dict(getattr(definition,"symbols",())))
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
        self.binding = compiler.runtime("kir", "binding.views").Signature(self.args)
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

    def _with_defaults(self, inputs):
        if len(inputs) == len(self._non_out_indices):
            return inputs
        if len(inputs) > len(self._non_out_indices):
            raise TypeError("input count differs from signature")
        names = [self.args[i]["name"] for i in self._non_out_indices[len(inputs):]]
        if any(n not in self._input_defaults for n in names):
            raise TypeError("missing required kernel argument")
        return (*inputs, *(self._input_defaults[n] for n in names))

    def compilation_target(self, *inputs, outputs=None):
        """Open the same configured compiler as prepare, for explicit development observation."""
        values, _, device = self.binding.bind(self._with_defaults(inputs), outputs)
        facts = self.domain.arguments(self.args, values)
        key = self.target.profile(device, values)
        return self._target_compiler(key, facts)

    def _target_compiler(self, key, facts):
        options = dict(self.target.options(key), **self.math_options, arguments=facts)
        return self.compiler.derive({"exits": {self.backend: {"options": options}}})

    def prepare(self, *inputs, outputs=None, artifact_file=None):
        values, result, device = self.binding.bind(self._with_defaults(inputs), outputs)
        with self.lock:
            facts = self.domain.arguments(self.args, values)
            key = self.target.profile(device, values)
            # The cost model consumes exact iteration counts and per-view strides.
            geometry_key = tuple(
                None if a is None else (tuple(a["shape"]), tuple(a["strides"]), a.get("alias_group"))
                for a in facts
            )
            cache_key = (self.build_id, key, geometry_key)
            group = [] if artifact_file is not None else self.artifacts.setdefault(cache_key, [])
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
                if self.root is None:
                    self.root = self.compiler.root_ir(self.source)
                tc_fn = getattr(self.target, "toolchain_provenance", None)
                toolchain = tc_fn() if callable(tc_fn) else {}
                target_opts = self.target.options(key)
                emitted = None
                receipt = None
                mgr = None
                if artifact_file is None:
                    dkey = self.disk_cache.cache_key(
                        {
                            "schema": 1,
                            "exit": self.backend,
                            "build_id": self.build_id,
                            "configuration": self.compiler.describe()["configuration"],
                            "ir": self.root,
                            "numerical_permissions": self.math_options,
                            "toolchain": toolchain,
                            "target_arch": target_opts,
                            "layout_guard": {"abi": self.args, "arguments": facts},
                        }
                    )
                    mgr = self.disk_cache.FileCacheManager(dkey, namespace="artifacts")
                    emitted_path = mgr.get_file("emitted.json")
                    if emitted_path is not None:
                        emitted = Path(emitted_path).read_bytes()
                        receipt = mgr.get_json("receipt.json")
                        self.disk_cache_hits += 1

                if emitted is None:
                    with self._target_compiler(key, facts) as target:
                        if artifact_file is None:
                            emitted, receipt = target.compile_runtime(self.root, exit=self.backend)
                            self.mlir_compiles += 1
                        else:
                            from compilerinfra.measured import unpack

                            receipt, emitted = unpack(Path(artifact_file).read_bytes())
                            if receipt["exit"] != self.backend:
                                raise ValueError("measured program exit differs from selected backend")
                    if isinstance(receipt, dict):
                        receipt = dict(receipt)
                        receipt["build_id"] = self.build_id
                        if toolchain:
                            receipt["downstream_toolchains"] = toolchain
                    if mgr is not None:
                        mgr.put(emitted, "emitted.json")
                        if isinstance(receipt, dict):
                            mgr.put_json(receipt, "receipt.json")

                data = json.loads(emitted)
                if data["domain"].get("public_abi", data["abi"]) != self.args:
                    raise ValueError("compiled ABI differs from author signature")
                artifact = self.target.materialize(data)
                artifact.emitted = emitted
                artifact.receipt = receipt
                group.append(artifact)
        shape = self.domain.evaluate(artifact.data["domain"], facts)
        views = self.domain.bind_views(artifact.data["domain"], facts, values)
        call = artifact.bind(views, result, device, shape, key)
        # A prepared call may outlive its JIT object. Pin its installed module namespace.
        call.compiler_owner = self.compiler
        call.completion_type = Completion
        call.submit = self.target.submit
        return call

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
            fast_key = (self._cpu_env_token(), tuple(in_tokens), out_tokens)
            entry = self._fast_table.get(fast_key)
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
                values_t = tuple(values)
                views = (
                    self.domain.bind_views(entry.call.artifact.data["domain"], entry.facts, values_t)
                    if entry.has_projected_views
                    else values_t
                )
                entry.call.launch_bound(views)
                if entry.single_result:
                    return values_t[entry.result_indices[0]]
                return tuple(values_t[i] for i in entry.result_indices)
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
                facts = self.domain.arguments(self.args, values)
                out_specs = []
                for idx in self._out_indices:
                    sh = tuple(values[idx].shape)
                    dt = (
                        self.torch_views.torch_dtype(self.args[idx]["dtype"])
                        if is_torch
                        else self.args[idx]["dtype"]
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
                )
        return res

    def warmup(self, *inputs, outputs=None):
        """Compile, select winning row, and warm device module caches without mutating caller data."""
        inputs = self._with_defaults(inputs)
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

    def run(self, *inputs):
        inputs = self._with_defaults(inputs)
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

    def __call__(self, *args, outputs=None):
        args = self._with_defaults(args)
        if (
            outputs is None
            and len(args) == len(self._non_out_indices)
            and self._torch_op is not None
            and self._first_non_out_tensor_pos is not None
            and isinstance(args[self._first_non_out_tensor_pos], _TORCH_TENSOR)
            and self._needs_torch_dispatcher(args)
        ):
            out_res = self._torch_op(*args)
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

        if outputs is not None:
            if len(args) != len(self._non_out_indices):
                raise TypeError("input count differs from signature")
            return self._dispatch(args, explicit_outputs=outputs)
        if len(args) == len(self._non_out_indices):
            return self._dispatch(args)
        if self._out_indices and len(args) == len(self.args):
            ins, outs = [], []
            for arg, v in zip(self.args, args):
                (outs if arg["direction"] == "Out" else ins).append(v)
            return self._dispatch(tuple(ins), explicit_outputs=tuple(outs))
        raise TypeError(
            f"expected {len(self._non_out_indices)} input arguments "
            f"(or all {len(self.args)} signature arguments), got {len(args)}"
        )
