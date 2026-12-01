"""Run backend pass regressions from their explicit kir@imported input."""

import json
from pathlib import Path

import intentdsl as I
from compilerinfra import Compiler
from intentdsl.completion import Completion


def imported_ir(name):
    return (
        Path(__file__).parent / "kir" / "ir" / "imported" / (name + ".mlir")
    ).read_bytes()


class ImportedKernel:
    def __init__(self, name, *, backend, library=None, configuration=None, **options):
        self.root = imported_ir(name)
        # Read the MLIR string attribute containing the public call signature.
        attribute = (
            b'kir.public_abi = "'
            if b'kir.public_abi = "' in self.root
            else b'kir.abi = "'
        )
        encoded = self.root.split(attribute, 1)[1].split(b'"', 1)[0]
        self.args = json.loads(encoded.replace(rb"\22", b'"'))
        self.backend = backend
        self.options = options
        self.compiler = Compiler(I.library_path(library), configuration)
        self.binding = self.compiler.runtime("kir", "binding.views").Signature(
            self.args
        )
        self.domain = self.compiler.runtime("kir", "binding.domain")
        self.target = self.compiler.runtime(backend, "binding.target").Target()

    def compilation_target(self, *inputs, outputs=None):
        values, _, device = self.binding.bind(inputs, outputs)
        key = self.target.profile(device, values)
        opts = dict(
            self.target.options(key),
            **self.options,
            arguments=self.domain.arguments(self.args, values),
        )
        return self.compiler.derive({"exits": {self.backend: {"options": opts}}})

    def prepare(self, *inputs, outputs=None):
        values, result, device = self.binding.bind(inputs, outputs)
        key = self.target.profile(device, values)
        facts = self.domain.arguments(self.args, values)
        options = dict(self.target.options(key), **self.options, arguments=facts)
        with self.compiler.derive(
            {"exits": {self.backend: {"options": options}}}
        ) as cc:
            emitted = cc.compile(self.root, after="kir@imported", exit=self.backend)
        data = json.loads(emitted)
        artifact = self.target.materialize(data)
        artifact.emitted = emitted
        artifact.receipt = None
        descriptor = data["domain"]
        views = self.domain.bind_views(descriptor, facts, values)
        call = artifact.bind(
            views, result, device, self.domain.evaluate(descriptor, facts), key
        )
        call.compiler_owner = self.compiler
        call.submit = self.target.submit
        call.completion_type = Completion
        return call

    def run(self, *inputs, outputs=None):
        call = self.prepare(*inputs, outputs=outputs)
        call.execute()
        return call.result()
