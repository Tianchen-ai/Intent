"""SSA emission and lexical regions shared by every expression and statement."""

import json
from contextlib import contextmanager
from .types import BOOL, Type, Value, aggregate


def integer(x):
    return f"{x} : i64"


def axes(xs):
    return "array<i64" + (": " + ", ".join(map(str, xs)) if xs else "") + ">"


class Builder:
    def __init__(self):
        self.lines = []
        self.env = {}
        self.counter = 0
        self.known_indices = {}
        self.members = {}

    def fresh(self, ty):
        name = f"%v{self.counter}"
        self.counter += 1
        return Value(name, ty)

    def loc(self):
        locations = [*self.callers, self.location]
        nested = locations[0].mlir()
        for location in locations[1:]:
            nested = f"callsite({location.mlir()} at {nested})"
        return f" loc({nested})"

    def block_args(self, values):
        return ", ".join(f"{v.name}: {v.ty}{self.loc()}" for v in values)

    def emit(self, name, inputs=(), result=None, attrs=None, regions=()):
        inputs = tuple(inputs)
        if (name in {"kir.view_store", "kir.scatter_unique", "kir.scatter_reduce",
                     "kir.atomic.store", "kir.atomic.rmw", "kir.atomic.compare_exchange"}
                and inputs[0] in self.readonly):
            raise ValueError(f"cannot write read-only I.In view {self.readonly[inputs[0]]}")
        lhs = self.fresh(result) if result is not None else None
        operands = ", ".join(v.name for v in inputs)
        types = ", ".join(str(v.ty) for v in inputs)
        properties = ", ".join(f"{k} = {v}" for k, v in (attrs or {}).items())
        blocks = " (" + ", ".join(regions) + ")" if regions else ""
        prefix = lhs.name + " = " if lhs else ""
        self.lines.append(
            f'{prefix}"{name}"({operands}){blocks}'
            + (" {" + properties + "}" if properties else "")
            + f" : ({types}) -> {result or '()'}" + self.loc()
        )
        return lhs

    @contextmanager
    def scope(self, env=None):
        parent = self.env, self.lines, self.constexpr
        self.constexpr = self.constexpr.copy()
        self.env = dict(self.env if env is None else env)
        self.lines = []
        try:
            yield self.lines
        finally:
            self.env, self.lines, self.constexpr = parent

    def region(self, types, body, terminator="kir.yield"):
        params = [self.fresh(t) for t in types]
        with self.scope() as lines:
            outputs = body(*params)
            self.emit(terminator, outputs)
            label = self.block_args(params)
            block = (
                "{\n"
                + (f"^bb0({label}):\n" if label else "")
                + "\n".join(lines)
                + "\n}"
            )
        return block, [v.ty for v in outputs]

    def literal(self, value, elem=None):
        if elem is None:
            elem = (
                "i1"
                if type(value) is bool
                else "f32" if isinstance(value, float) else "index"
            )
        t = Type(elem)
        if elem == "i1":
            if value not in (0, 1):
                raise ValueError("boolean literals must be true or false")
            spelling = str(bool(value)).lower()
        elif elem.startswith(("f", "bf")):
            import math

            if not math.isfinite(value):
                import struct

                if elem == "f8E5M2" and not math.isnan(value):
                    return self.emit(
                        "kir.constant",
                        result=t,
                        attrs={"value": f"{'0xFC' if value < 0 else '0x7C'} : {elem}"},
                    )
                if elem not in ("f16", "bf16", "f32", "f64"):
                    raise ValueError(f"nonfinite literal unsupported for {elem}")
                width = {"f16": 16, "bf16": 16, "f32": 32, "f64": 64}[elem]
                data = struct.pack(
                    {"f16": ">e", "bf16": ">f", "f32": ">f", "f64": ">d"}[elem], value
                )
                spelling = "0x" + data[: width // 8].hex()
            else:
                spelling = repr(float(value))
        elif type(value) not in (int, bool):
            raise ValueError("integer literal requires an integer")
        else:
            spelling = str(int(value))
        literal = self.emit(
            "kir.constant",
            result=t,
            attrs={"value": spelling if t == BOOL else f"{spelling} : {elem}"},
        )

        if elem == "index":
            self.known_indices[literal] = int(value)
        return literal

    def pack(self, items, named=False):
        items = list(items)
        ty = aggregate(items, named)
        attrs = {"names": json.dumps([k for k, _ in items])} if named else {}
        result = self.emit("kir.pack", [v for _, v in items], ty, attrs)
        self.members[result] = dict(items)
        return result

    def field(self, val, key):
        if key not in dict(val.ty.fields):
            raise ValueError(f"{val.ty} has no field or index {key!r}")
        if val in self.members:
            return self.members[val][key]
        ty = dict(val.ty.fields)[key]
        return self.emit(
            "kir.project",
            [val],
            ty,
            {"key": json.dumps(key) if isinstance(key, str) else integer(key)},
        )
