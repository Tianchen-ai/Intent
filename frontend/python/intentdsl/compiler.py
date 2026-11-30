"""Compilation artifacts and bound launches have independent lifetimes."""

import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from threading import RLock
from .signature import signature
from .completion import Completion


@lru_cache(maxsize=16)
def _cached_lib_sha256(real_path, size, mtime_ns):
    digest = hashlib.sha256()
    with open(real_path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _library_identity(path):
    resolved = Path(path).resolve(strict=True)
    st = resolved.stat()
    return {
        "path": str(resolved),
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "sha256": _cached_lib_sha256(str(resolved), int(st.st_size), int(st.st_mtime_ns)),
    }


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
            geometry_key=tuple(None if a is None else (tuple(a["shape"]),tuple(a["strides"]),a.get("alias_group")) for a in facts)
            # A measured package denotes one specific compilation. Loading it
            # checks its bytes even if the same path was used before.
            group = [] if artifact_file is not None else self.artifacts.setdefault((key,geometry_key), [])
            artifact = next((a for a in group if a.accepts(self.domain.evaluate(a.data["domain"],facts))), None)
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
                        description = target.describe()
                        if (receipt["exit"] != self.backend or
                            receipt["root_sha256"] != hashlib.sha256(self.root).hexdigest() or
                            receipt["configuration"] != description["configuration"] or
                            receipt["fingerprint"] != description["fingerprint"]):
                            raise ValueError("measured program does not match this input, target or compiler")
                    data = json.loads(emitted)
                if data["domain"].get("public_abi", data["abi"]) != self.args:
                    raise ValueError("compiled ABI differs from author signature")
                if isinstance(receipt, dict):
                    receipt = dict(receipt)
                    receipt["library"] = _library_identity(self.compiler.library.path)
                    tc_fn = getattr(self.target, "toolchain_provenance", None)
                    if callable(tc_fn):
                        receipt["downstream_toolchains"] = tc_fn()
                artifact = self.target.materialize(data)
                artifact.emitted = emitted
                artifact.receipt = receipt
                group.append(artifact)
        shape = self.domain.evaluate(artifact.data["domain"],facts)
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
