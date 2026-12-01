"""Specialize each member of a static host program from its bound view metadata."""

import ast
from dataclasses import dataclass

from ..signature import signature


@dataclass(frozen=True)
class Workspace:
    shape: tuple
    dtype: str

    def __getitem__(self, key):
        dims = []
        if len(key) > len(self.shape):
            raise IndexError("too many indices for workspace")
        for size, selection in zip(self.shape, key):
            if isinstance(selection, slice):
                dims.append(len(range(*selection.indices(size))))
            elif not -size <= selection < size:
                raise IndexError("workspace index out of range")
        return Workspace((*dims, *self.shape[len(key) :]), self.dtype)


def storage_dtype(value):
    if isinstance(value, Workspace):
        return value.dtype
    name = str(value.dtype).removeprefix("torch.")
    if name.startswith("float8_"):
        return name.replace("float8_", "f8").replace("_", "")
    return (
        name.replace("bfloat", "bf")
        .replace("float", "f")
        .replace("uint", "u")
        .replace("int", "i")
    )


def member_ir(program, args, kwargs):
    from .. import canonical_ir

    bound = program.signature.bind(*args, **kwargs)
    bound.apply_defaults()
    roots = []
    for kind, callee, actual in program.walk(dict(bound.arguments), Workspace):
        if kind == "fill":
            continue
        (node,) = ast.parse(callee.source).body
        formals = signature(node, dict(callee.symbols))
        dimensions, constants = {}, {}
        for spec, arg in zip(formals, actual, strict=True):
            if spec.get("constexpr"):
                constants[spec["name"]] = arg
            elif spec["direction"] == "Scalar":
                if not isinstance(arg, (int, float)):
                    raise ValueError(
                        f"{callee.name}.{spec['name']}: expected a host scalar"
                    )
            else:
                expected_dtype = "i64" if spec["dtype"] == "index" else spec["dtype"]
                actual_dtype = storage_dtype(arg)
                if actual_dtype == "index":
                    actual_dtype = "i64"
                if actual_dtype != expected_dtype or len(arg.shape) != len(
                    spec["dims"]
                ):
                    raise ValueError(
                        f"{callee.name}.{spec['name']}: rank or dtype mismatch"
                    )
                for key, extent in zip(spec["dims"], arg.shape):
                    expected = (
                        key
                        if isinstance(key, int)
                        else dimensions.setdefault(key, extent)
                    )
                    if extent != expected:
                        raise ValueError(
                            f"{callee.name}.{spec['name']}: inconsistent extent {key}"
                        )
        roots.append(canonical_ir(callee, dimensions=dimensions, **constants))
    return tuple(roots)
