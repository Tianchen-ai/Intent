"""Logical types used while constructing MLIR. Dynamic extents are written as '?'."""

from dataclasses import dataclass
import json
import re
from pathlib import Path

DTYPES = {
    x: x for x in ("i8", "i16", "i32", "i64", "index", "f16", "bf16", "f32", "f64")
}
DTYPES.update({f"u{n}": f"ui{n}" for n in (8, 16, 32, 64)})
DTYPES.update(bool="i1", f8e4m3fn="f8E4M3FN", f8e5m2="f8E5M2")
SCALARS = {}
for line in Path(__file__).with_name("ScalarOps.def").read_text().splitlines():
    name, arity, family = re.fullmatch(
        r"KIR_SCALAR\((\w+), (\d+), (\w+)\)", line
    ).groups()
    SCALARS[name] = int(arity), family


@dataclass(frozen=True)
class Type:
    elem: str
    shape: tuple = ()
    kind: str = "value"
    fields: tuple = ()

    def __str__(self):
        if self.kind == "record":
            fields = ", ".join(f"{json.dumps(k)} = {v}" for k, v in self.fields)
            return "!kir.record<{" + fields + "}>"
        if self.kind == "tuple":
            return "tuple<" + ", ".join(str(t) for _, t in self.fields) + ">"
        dims = "".join(f"{n}x" for n in self.shape)
        if self.kind == "view":
            strides = ", ".join("?" for _ in self.shape)
            return f"memref<{dims}{self.elem}, strided<[{strides}], offset: ?>>"
        if self.kind == "buffer":
            return f"memref<{dims}{self.elem}>"
        return (
            f"tensor<{dims}{self.elem}>" if dims or self.kind == "tensor" else self.elem
        )


@dataclass(frozen=True)
class Value:
    name: str
    ty: Type


INDEX = Type("index")
BOOL = Type("i1")
DOMAIN = Type("!kir.domain")


def broadcast(types, elem):
    shape = []
    for ty in types:
        if ty.kind not in ("value", "tensor"):
            raise ValueError("elementwise operands must be scalar or tensor values")
        shape = [1] * max(0, len(ty.shape) - len(shape)) + shape
        for i, extent in enumerate(ty.shape, len(shape) - len(ty.shape)):
            old = shape[i]
            if old in (1, "?"):
                if old == 1 or extent != 1:
                    shape[i] = extent
            elif extent not in (1, "?", old):
                raise ValueError(f"incompatible broadcast extents {old} and {extent}")
    return Type(
        elem,
        tuple(shape),
        "tensor" if not shape and any(t.kind == "tensor" for t in types) else "value",
    )


def aggregate(items, named):
    fields = tuple((k, v.ty) for k, v in items)
    return Type(
        "",
        kind="record" if named else "tuple",
        fields=tuple(sorted(fields)) if named else fields,
    )
