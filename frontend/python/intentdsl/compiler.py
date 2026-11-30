"""Compilation artifacts and bound launches have independent lifetimes."""

import ast
import json
from pathlib import Path
from threading import RLock
from . import BUILD_ID
from .signature import signature
from .completion import Completion


class Kernel:
    def __init__(self, compiler, definition, backend, *, math_options=None):
        self.compiler = compiler
        self.source = definition.source
        self.root = None
        self.args = signature(ast.parse(self.source).body[0])
        self.binding = compiler.runtime("kir", "binding.views").Signature(self.args)
        self.domain = compiler.runtime("kir", "binding.domain")
        self.target = compiler.runtime(backend, "binding.target").Target()
        self.backend = backend
        self.math_options = dict(math_options or {})
        self.build_id = BUILD_ID
        self.artifacts = {}
        self.lock = RLock()

    def compilation_target(self, *inputs, outputs=None):
        """Open the same configured compiler as prepare, for explicit development observation."""
        values, _, device = self.binding.bind(inputs, outputs)
        facts = self.domain.arguments(self.args, values)
        key = self.target.profile(device, values)
        return self._target_compiler(key, facts)

    def _target_compiler(self, key, facts):
        options = dict(self.target.options(key), **self.math_options, arguments=facts)
        return self.compiler.derive({"exits": {self.backend: {"options": options}}})

    def prepare(self, *inputs, outputs=None, artifact_file=None):
        values, result, device = self.binding.bind(inputs, outputs)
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
                if self.root is None:
                    self.root = self.compiler.root_ir(self.source)
                with self._target_compiler(key, facts) as target:
                    receipt = None
                    if artifact_file is None:
                        emitted, receipt = target.compile_runtime(self.root, exit=self.backend)
                    else:
                        from compilerinfra.measured import unpack

                        receipt, emitted = unpack(Path(artifact_file).read_bytes())
                        if receipt["exit"] != self.backend:
                            raise ValueError("measured program exit differs from selected backend")
                    data = json.loads(emitted)
                if data["domain"].get("public_abi", data["abi"]) != self.args:
                    raise ValueError("compiled ABI differs from author signature")
                if isinstance(receipt, dict):
                    receipt = dict(receipt)
                    receipt["build_id"] = self.build_id
                    tc_fn = getattr(self.target, "toolchain_provenance", None)
                    if callable(tc_fn):
                        receipt["downstream_toolchains"] = tc_fn()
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

    def run(self, *inputs):
        call = self.prepare(*inputs)
        call.execute()
        return call.result()

    def __call__(self, *args):
        if len(args) != len(self.args):
            raise TypeError("expected all arguments in signature order")
        ins, outs = [], []
        for arg, v in zip(self.args, args):
            (outs if arg["direction"] == "Out" else ins).append(v)
        self.prepare(*ins, outputs=outs).execute()
