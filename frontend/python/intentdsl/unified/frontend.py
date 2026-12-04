"""Recursive source lowering. Expressions may be used at any lexical depth."""

import ast
import inspect
import json
import math
import operator
from enum import Enum

from ..signature import DType, kernel_numeric_attributes, namespace, resolve_signature, signature
from ..source import Source, diagnose
from contextlib import contextmanager
from .algebra import Algebra
from .builder import Builder, integer
from .types import BOOL, DOMAIN, DTYPES, INDEX, SCALARS, Type, Value, broadcast

BINARY = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "fdiv",
    ast.FloorDiv: "floordiv",
    ast.Mod: "rem",
    ast.Pow: "pow",
    ast.BitAnd: "bit_and",
    ast.BitOr: "bit_or",
    ast.BitXor: "bit_xor",
    ast.LShift: "shl",
    ast.RShift: "shr",
    ast.Eq: "eq",
    ast.NotEq: "ne",
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
}
CONSTANTS = {"PI": math.pi, "LOG2E": math.log2(math.e), "inf": math.inf}


def captures(fn, source):
    closure = inspect.getclosurevars(fn)
    nodes = ast.parse(source).body[0].args.args
    annotations = {
        n.id
        for arg in nodes
        if arg.annotation
        for n in ast.walk(arg.annotation)
        if isinstance(n, ast.Name)
    }
    values = {k: fn.__globals__[k] for k in annotations if k in fn.__globals__}
    # Python evaluates annotations in the defining scope. A factory's dtype
    # may occur only in an annotation and therefore have no closure cell.
    for arg in nodes:
        ann = arg.annotation
        if isinstance(ann, ast.Subscript) and isinstance(ann.slice, ast.Tuple):
            dtype_node = ann.slice.elts[0]
            resolved = fn.__annotations__.get(arg.arg)
            if isinstance(dtype_node, ast.Name) and isinstance(resolved, tuple):
                values[dtype_node.id] = resolved[1][0]
    values.update(closure.globals)
    values.update(closure.nonlocals)
    return tuple(
        (key, value)
        for key, value in values.items()
        if isinstance(value, (Helper, DType, int, float, str, Enum))
        or isinstance(value, type)
        and issubclass(value, Enum)
        or immutable_tuple(value)
    )


def immutable_tuple(value):
    return isinstance(value, tuple) and all(
        isinstance(x, (int, float, str, Enum)) or immutable_tuple(x) for x in value
    )


BUILTIN_HINTS = {
    "min": "use I.minimum(a, b) or I.min(values, axis=...)",
    "max": "use I.maximum(a, b) or I.max(values, axis=...)",
    "abs": "use I.abs(value)",
    "float": "use I.cast(value, I.f32) or I.cast(value, I.f64)",
    "int": "use I.cast(value, I.i32) or I.cast(value, I.index)",
    "range": "use I.parallel(n) for independent iterations or I.ordered(n) for sequential state",
}


class Helper:
    def __init__(self, fn):
        self.origin, source = Source.capture(fn)
        self.node = self.origin.parse(source).body[0]
        self.signature = inspect.signature(fn)
        self.captures = dict(captures(fn, source))
        self.owner = self.node.decorator_list[0].value.id


class Lower(Algebra, Builder):
    def __init__(self, fn, symbols, constexpr, defaults, dimensions, origin):
        super().__init__()
        self.fn = fn
        self.origin = origin
        self.location = origin.at(fn, fn.name)
        self.callers = []
        self.readonly = {}
        self.symbols = dict(symbols)
        self.owner = namespace(fn)
        self.constexpr = {}
        self.view_axes = {}
        self.helpers = []
        self.params = []
        self.formals = []
        with diagnose(self.location):
            all_params = signature(fn, self.symbols, origin)
        bindings = dimensions or {}
        if dimensions:
            symbolic = {d for p in all_params for d in p["dims"] if isinstance(d, str)}
            variables = {p["dtype_var"] for p in all_params if "dtype_var" in p}
            if dimensions.keys() - (symbolic | variables) or any(
                not key.startswith("*") and (type(dimensions[key]) is not int or dimensions[key] < 0)
                for key in symbolic.intersection(dimensions)):
                raise ValueError("invalid symbolic extent specialization")
        concrete = resolve_signature(all_params, bindings)
        batch_ranks = {}
        for formal, resolved in zip(all_params, concrete, strict=True):
            dims = formal["dims"]
            if dims and isinstance(dims[0], str) and dims[0].startswith("*"):
                batch_ranks[formal["name"]] = len(resolved["dims"]) - len(dims) + 1
        self.batch_views = {}
        self.dtype_bindings = {p["dtype_var"]: c["dtype"] for p, c in zip(all_params, concrete)
                               if "dtype_var" in p}
        all_params = concrete
        marked = {p["name"] for p in all_params if p.get("constexpr")}
        if constexpr.keys() - marked:
            raise ValueError("specialization requires a constexpr formal")
        for spec in all_params:
            key = spec["name"]
            if key in marked and (key in defaults or key in constexpr):
                value = constexpr[key] if key in constexpr else defaults[key]
                enum = self.symbols.get(spec["dtype"])
                if (
                    enum
                    and isinstance(enum, type)
                    and issubclass(enum, Enum)
                    and type(value) != enum
                ):
                    raise ValueError(f"{key} requires a member of {enum.__name__}")
                self.constexpr[key] = value
                if not isinstance(value, Enum):
                    self.env[key] = self.literal(value, DTYPES[spec["dtype"]])
                continue
            if spec["dtype"] not in DTYPES:
                raise ValueError(f"{key} requires constexpr specialization")
            self.params.append(spec)
            dims = tuple(n if isinstance(n, int) else "?" for n in spec["dims"])
            kind = "view" if spec["direction"] != "Scalar" else "value"
            val = self.fresh(Type(DTYPES[spec["dtype"]], dims, kind))
            self.formals.append(val)
            if batch_ranks.get(key, 0) > 1:
                self.batch_views[val] = batch_ranks[key]
            self.env[spec["name"]] = val
            if spec["direction"] == "In":
                self.readonly[val] = spec["name"]

    @contextmanager
    def at(self, node):
        previous = self.location
        name = self.helpers[-1].node.name if self.helpers else self.fn.name
        self.location = self.origin.at(node, name)
        try:
            with diagnose(self.location, self.callers):
                yield
        finally:
            self.location = previous

    def path(self, n):
        if isinstance(n, ast.Name):
            return "" if n.id == self.owner else n.id
        if isinstance(n, ast.Attribute):
            return ".".join(filter(None, (self.path(n.value), n.attr)))
        raise ValueError(f"expected a qualified name at line {n.lineno}")

    def static(self, n):
        if isinstance(n, ast.BinOp) and type(n.op) in (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv):
            a, b = self.static(n.left), self.static(n.right)
            if type(a) is not int or type(b) is not int:
                raise ValueError("static extent arithmetic requires integers")
            return {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                    ast.FloorDiv: operator.floordiv}[type(n.op)](a, b)
        if isinstance(n, ast.Name) and self.env.get(n.id) in self.known_indices:
            return self.known_indices[self.env[n.id]]
        if (isinstance(n, ast.Subscript) and isinstance(n.value, ast.Attribute)
                and n.value.attr == "shape" and isinstance(n.value.value, ast.Name)):
            extent = self.env[n.value.value.id].ty.shape[self.static(n.slice)]
            if isinstance(extent, int):
                return extent
            raise ValueError("extent is dynamic")
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
            if n.value.id in self.env and n.attr in ("ndim", "dtype"):
                ty = self.env[n.value.id].ty
                return len(ty.shape) if n.attr == "ndim" else ty.elem
            if n.value.id == self.owner and n.attr in DTYPES:
                return DTYPES[n.attr]
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "dim" and isinstance(n.func.value, ast.Name)
                and len(n.args) == 1 and not n.keywords):
            extent = self.env[n.func.value.id].ty.shape[self.static(n.args[0])]
            if not isinstance(extent, int):
                raise ValueError("extent is dynamic")
            return extent
        if isinstance(n, ast.Name) and n.id in self.symbols:
            v = self.symbols[n.id]
            if isinstance(v, DType):
                if v.name not in self.dtype_bindings:
                    raise ValueError(f"dtype {v.name} does not occur in the kernel signature")
                return DTYPES[self.dtype_bindings[v.name]]
        elif isinstance(n, ast.Name) and n.id in self.constexpr:
            v = self.constexpr[n.id]
        elif isinstance(n, ast.Attribute):
            if n.attr in CONSTANTS and self.path(n.value) == "":
                return CONSTANTS[n.attr]
            enum = self.symbols.get(self.path(n.value))
            if isinstance(enum, type) and issubclass(enum, Enum):
                return enum[n.attr]
            raise ValueError("expected immutable constant")
        elif isinstance(n, (ast.Tuple, ast.List)):
            return tuple(self.static(x) for x in n.elts)
        elif isinstance(n, ast.Name):
            raise ValueError(f"unbound or nonconstant name {n.id}")
        else:
            v = ast.literal_eval(n)
        return v

    def expr(self, n, expected=None):
        if n is None:
            raise ValueError("missing required operand")
        with self.at(n):
            return self.expression(n, expected)

    def expression(self, n, expected):
        if isinstance(n, ast.Name) and n.id in self.env:
            value = self.env[n.id]
            return self.pack(enumerate(value)) if isinstance(value, tuple) else value
        if isinstance(n, (ast.Tuple, ast.List)):
            return self.pack(enumerate(self.expr(x) for x in n.elts))
        if isinstance(n, (ast.Constant, ast.Name)):

            def captured(value):
                if isinstance(value, tuple):
                    return self.pack(enumerate(captured(x) for x in value))
                return self.literal(value, expected)

            return captured(self.static(n))
        if isinstance(n, ast.Attribute):
            if isinstance(n.value, ast.Name) and (
                n.value.id == self.owner or n.value.id in self.symbols
            ):
                return self.literal(self.static(n), expected)
            base = self.expr(n.value)
            if n.attr == "shape":
                return self.pack(
                    enumerate(self.dim(base, i) for i in range(len(base.ty.shape)))
                )
            if n.attr == "ndim":
                return self.literal(len(base.ty.shape), expected or "index")
            if n.attr == "dtype":
                raise ValueError("use v.dtype as a cast type or in a dtype comparison")
            return self.field(base, n.attr)
        if isinstance(n, ast.Subscript):
            return self.access(n)
        if isinstance(n, (ast.BinOp, ast.Compare)):
            if isinstance(n, ast.Compare) and len(n.ops) != 1:
                return self.chain(n.left, n.ops, n.comparators)
            op = n.op if isinstance(n, ast.BinOp) else n.ops[0]
            right = n.right if isinstance(n, ast.BinOp) else n.comparators[0]
            if isinstance(n, ast.Compare):
                try:
                    lhs, rhs = self.static(n.left), self.static(right)
                except (KeyError, ValueError, TypeError):
                    pass
                else:
                    if isinstance(lhs, str) and isinstance(rhs, str) and type(op) in (ast.Eq, ast.NotEq):
                        return self.literal((lhs == rhs) == isinstance(op, ast.Eq))
                    if isinstance(lhs, Enum) or isinstance(rhs, Enum):
                        if type(lhs) != type(rhs) or type(op) not in (
                            ast.Eq,
                            ast.NotEq,
                        ):
                            raise ValueError(
                                "enum comparison requires members of the same type"
                            )
                        return self.literal((lhs == rhs) == isinstance(op, ast.Eq))
            return self.elementwise(BINARY[type(op)], [n.left, right], expected)
        if isinstance(n, ast.BoolOp):
            result = self.expr(n.values[0], "i1")
            for rhs in n.values[1:]:
                if result.ty != BOOL:
                    raise ValueError("short-circuit boolean condition must be scalar")
                yes, _ = self.region([], lambda: [self.expr(rhs, "i1")], "scf.yield")
                no, _ = self.region(
                    [], lambda: [self.literal(isinstance(n.op, ast.Or))], "scf.yield"
                )
                regions = [yes, no] if isinstance(n.op, ast.And) else [no, yes]
                result = self.emit("scf.if", [result], BOOL, regions=regions)
            return result
        if isinstance(n, ast.UnaryOp):
            if isinstance(n.op, ast.UAdd):
                val = self.expr(n.operand, expected)
                if val.ty.kind in ("view", "buffer"):
                    rank = len(val.ty.shape)
                    val = self.emit(f"kir.{val.ty.kind}_load", [val], Type(val.ty.elem, val.ty.shape),
                                    {"layout": json.dumps("a" * rank)})
                if val.ty.kind not in ("value", "tensor") or val.ty.elem == "i1":
                    raise ValueError("unary + requires a numeric scalar or tensor")
                return val
            return self.map(
                {ast.USub: "negate", ast.Invert: "invert", ast.Not: "logical_not"}[
                    type(n.op)
                ],
                [self.expr(n.operand, expected)],
            )
        if isinstance(n, ast.IfExp):
            return self.branch_value(n.test, n.body, n.orelse, expected)
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name) and n.func.id == "len" and len(n.args) == 1 and not n.keywords:
                item = n.args[0]
                if isinstance(item, ast.Attribute) and item.attr == "shape":
                    return self.literal(len(self.expr(item.value).ty.shape), expected or "index")
                value = self.expr(item)
                if value.ty.kind not in ("tuple", "record"):
                    raise ValueError("use len(v.shape) for rank or v.dim(0) for the leading extent")
                return self.literal(len(value.ty.fields), expected or "index")
            if isinstance(n.func, ast.Attribute) and n.func.attr == "dim":
                return self.dim(self.expr(n.func.value), self.static(n.args[0]))
            path = self.path(n.func)
            kw = {k.arg: k.value for k in n.keywords}
            if None in kw or len(kw) != len(n.keywords):
                raise ValueError("keyword expansions or duplicates are unsupported")
            if path in self.symbols and isinstance(self.symbols[path], Helper):
                return self.inline(
                    self.symbols[path],
                    [self.expr(x) for x in n.args],
                    {k: self.expr(v) for k, v in kw.items()},
                )
            if isinstance(n.func, ast.Name) and path in BUILTIN_HINTS:
                raise ValueError(BUILTIN_HINTS[path])
            return self.call(path, n.args, kw, expected)
        raise ValueError(f"unsupported expression: {ast.unparse(n)}")

    def dim(self, val, axis):
        axis = operator.index(axis)
        if not -len(val.ty.shape) <= axis < len(val.ty.shape):
            raise ValueError("axis out of range")
        extent = val.ty.shape[axis]
        # Keep the SSA source of a specialized batch extent visible. A use
        # as data differs from a use as a complete parallel iteration domain.
        axis %= len(val.ty.shape)
        if (axis < self.batch_views.get(val, 0) or
                self.batch_views and val.ty.kind != "view" and len(val.ty.shape) > 0):
            dim = self.emit("kir.dim", [val], INDEX, {"axis": integer(axis)})
            if isinstance(extent, int):
                self.known_indices[dim] = extent
            return dim
        if isinstance(extent, int):
            dim = self.literal(extent, "index")
            if val.ty.kind == "view":
                self.view_axes[dim] = (val, axis % len(val.ty.shape))
            return dim
        return self.emit(
            "kir.dim", [val], INDEX, {"axis": integer(axis % len(val.ty.shape))}
        )

    def inline(self, helper, args, kw):
        if helper in self.helpers:
            raise ValueError("recursive @I.fn")
        bound = helper.signature.bind(*args, **kw)
        bound.apply_defaults()
        parent = self.env, self.symbols, self.owner, self.constexpr, self.origin
        self.helpers.append(helper)
        self.callers.append(self.location)
        self.origin = helper.origin
        try:
            with self.at(helper.node):
                self.env = {
                    k: v if isinstance(v, Value) else self.literal(v)
                    for k, v in bound.arguments.items()
                }
                self.symbols, self.owner, self.constexpr = helper.captures, helper.owner, {}
                return self.statements(helper.node.body)
        finally:
            self.env, self.symbols, self.owner, self.constexpr, self.origin = parent
            self.callers.pop()
            self.helpers.pop()

    def map(self, op, args, dtype=None, **attrs):
        arity, family = SCALARS[op]
        if len(args) != arity:
            raise ValueError(f"{op} takes {arity} operands")
        if dtype is None:
            dtype = (
                "i1"
                if family in ("Compare", "Test")
                else args[int(op == "select")].ty.elem
            )
        ty = broadcast([a.ty for a in args], dtype)
        return self.emit("kir.map", args, ty, {"opcode": json.dumps(op), **attrs})

    def elementwise(self, op, nodes, expected=None, **attrs):
        return self.map(op, self.operands(op, nodes, expected), **attrs)

    def operands(self, op, nodes, expected=None):
        # Defer untyped literals until a typed operand determines their element type.
        values = []
        for n in nodes:
            if isinstance(n, Value):
                values.append(n)
            elif isinstance(n, ast.Constant) or (
                isinstance(n, ast.UnaryOp) and isinstance(n.operand, ast.Constant)
            ):
                values.append(None)
            else:
                values.append(self.expr(n))
        data = [
            v
            for i, v in enumerate(values)
            if v and not (op == "select" and i == 0 or op == "mask" and i == 1)
        ]
        elem = data[0].ty.elem if data else expected
        for i, n in enumerate(nodes):
            if values[i] is None:
                is_pred = op == "select" and i == 0 or op == "mask" and i == 1
                values[i] = self.expr(n, "i1" if is_pred else elem)
        return values

    def chain(self, left, ops, rights):
        op = BINARY[type(ops[0])]
        lhs, rhs = self.operands(op, [left, rights[0]])
        if lhs.ty.shape or rhs.ty.shape or "tensor" in (lhs.ty.kind, rhs.ty.kind):
            raise ValueError("use (0 <= t) & (t < n) for elementwise tensor comparisons")
        first = self.map(op, [lhs, rhs])
        if len(ops) == 1:
            return first
        yes, _ = self.region([], lambda: [self.chain(rhs, ops[1:], rights[1:])], "scf.yield")
        no, _ = self.region([], lambda: [self.literal(False)], "scf.yield")
        return self.emit("scf.if", [first], BOOL, regions=[yes, no])

    @staticmethod
    def shape_slice(node):
        return (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute)
                and node.value.attr == "shape" and isinstance(node.slice, ast.Slice))

    def shape_extents(self, node):
        base = self.expr(node.value.value)
        s = node.slice
        selection = slice(*(self.static(v) if v else None for v in (s.lower, s.upper, s.step)))
        return [self.dim(base, i) for i in range(len(base.ty.shape))[selection]]

    def access(self, node, store=None, update=None):
        if self.shape_slice(node) and store is None and update is None:
            return self.pack(enumerate(self.shape_extents(node)))
        if (isinstance(node.value, ast.Attribute) and node.value.attr == "shape"
                and store is None and update is None and not isinstance(node.slice, ast.Slice)):
            return self.dim(self.expr(node.value.value), self.static(node.slice))
        base = self.expr(node.value)
        if base.ty == DOMAIN and isinstance(node.slice, ast.Slice) and store is None:
            n = node.slice
            lo = self.expr(n.lower, "index") if n.lower else self.literal(0)
            hi = (
                self.expr(n.upper, "index")
                if n.upper
                else self.emit("kir.domain_size", [base], INDEX)
            )
            step = self.expr(n.step, "index") if n.step else self.literal(1)
            return self.emit("kir.subregion", [base, lo, hi, step], DOMAIN)
        if base.ty.kind == "tuple":
            key = self.static(node.slice)
            return self.field(base, len(base.ty.fields) + key if key < 0 else key)
        parts = []
        for sub in (node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]):
            binding = self.env.get(sub.id) if isinstance(sub, ast.Name) else None
            if isinstance(binding, tuple):
                parts.extend(binding)
            else:
                parts.append(sub)
        dots = [i for i, sub in enumerate(parts) if isinstance(sub, ast.Constant) and sub.value is Ellipsis]
        if dots:
            if len(dots) != 1:
                raise ValueError("a subscript accepts one ellipsis")
            consumed = sum(not (isinstance(sub, ast.Constant) and sub.value in (None, Ellipsis))
                           for sub in parts)
            count = len(base.ty.shape) - consumed
            if count < 0:
                raise ValueError("too many indices")
            parts[dots[0]:dots[0]+1] = [ast.Slice()] * count
        layout, dims, coords = [], [], []
        axis = 0
        for n in parts:
            if isinstance(n, ast.Constant) and n.value is None:
                layout.append("n")
                dims.append(1)
                continue
            if axis >= len(base.ty.shape):
                raise ValueError("too many indices")
            if isinstance(n, ast.Slice):
                if n.lower is None and n.upper is None and n.step is None:
                    layout.append("a")
                    dims.append(base.ty.shape[axis])
                else:
                    size = self.dim(base, axis)
                    domain = self.slice_domain(size, n)
                    layout.append("d")
                    coords.append(domain)
                    dims.append("?")
            else:
                index = n if isinstance(n, Value) else self.expr(n, "index")
                if index.ty == DOMAIN:
                    layout.append("d")
                    dims.append("?")
                else:
                    if index.ty != INDEX:
                        raise ValueError("scalar view coordinates require index dtype")
                    # Python scalar indexing counts negative positions from the end.
                    try:
                        constant = self.known_indices.get(n) if isinstance(n, Value) else self.static(n)
                    except (TypeError, ValueError, KeyError):
                        constant = None
                    if constant is None:
                        adjusted = self.map("add", [self.dim(base, axis), index])
                        index = self.map(
                            "select",
                            [self.map("lt", [index, self.literal(0)]), adjusted, index],
                        )
                    elif constant < 0:
                        index = self.map("add", [self.dim(base, axis), index])
                    layout.append("i")
                coords.append(index)
            axis += 1
        for extent in base.ty.shape[axis:]:
            layout.append("a")
            dims.append(extent)
        attrs = {"layout": json.dumps("".join(layout))}
        kind = base.ty.kind
        if update is not None:
            if kind not in ("buffer", "view"):
                raise ValueError("augmented subscript assignment needs a buffer or writable view")
            old = self.emit("kir." + kind + "_load", [base, *coords], Type(base.ty.elem, tuple(dims)), attrs)
            store = update(old)
        if store is not None:
            if kind not in ("buffer", "view"):
                raise ValueError("cannot store to an immutable SSA value")
            return self.emit(
                "kir." + kind + "_store", [base, store, *coords], attrs=attrs
            )
        name = kind + "_load" if kind in ("buffer", "view") else "slice"
        if kind == "value" and not base.ty.shape:
            # A scalar reduction can acquire singleton axes for broadcasting.
            if not dims:
                return base
            return self.emit("kir.full", [base, *[self.literal(1) for _ in dims]],
                             Type(base.ty.elem, tuple(dims)))
        return self.emit(
            "kir." + name, [base, *coords], Type(base.ty.elem, tuple(dims)), attrs
        )

    def slice_domain(self, size, n):
        # Use the logical view extent to normalize omitted and negative Python bounds.
        operands = [size]
        present = ""
        for key, bound in zip("lus", (n.lower, n.upper, n.step)):
            if bound is not None:
                operands.append(self.expr(bound, "index"))
                present += key
        return self.emit(
            "kir.slice_domain", operands, DOMAIN, {"bounds": json.dumps(present)}
        )

    def assign(self, target, value):
        if value is None:
            raise ValueError("this operation has no result to assign")
        if isinstance(target, ast.Name):
            self.constexpr.pop(target.id, None)
            self.env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if len(target.elts) != len(value.ty.fields):
                raise ValueError("unpack arity mismatch")
            for t, (key, _) in zip(target.elts, value.ty.fields):
                self.assign(t, self.field(value, key))
        elif isinstance(target, ast.Subscript):
            with self.at(target):
                self.access(target, value)
        else:
            raise ValueError("unsupported assignment")

    def statements(self, stmts):
        for idx, s in enumerate(stmts):
            with self.at(s):
                if isinstance(s, ast.Assign):
                    if (len(s.targets) == 1 and isinstance(s.targets[0], (ast.Tuple, ast.List))
                            and isinstance(s.value, ast.Attribute) and s.value.attr == "shape"):
                        view = self.expr(s.value.value)
                        targets = s.targets[0].elts
                        if len(targets) != len(view.ty.shape):
                            raise ValueError("shape unpack arity differs from rank")
                        for axis, target in enumerate(targets):
                            self.assign(target, self.dim(view, axis))
                        continue
                    if (isinstance(s.value, ast.Attribute) and s.value.attr == "dtype"
                            and all(isinstance(t, ast.Name) for t in s.targets)):
                        elem = self.dtype(s.value)
                        for t in s.targets:
                            self.env.pop(t.id, None)
                            self.constexpr[t.id] = elem
                        continue
                    expected = None
                    if (
                        len(s.targets) == 1
                        and isinstance(s.targets[0], ast.Subscript)
                        and isinstance(s.targets[0].value, ast.Name)
                    ):
                        expected = self.env[s.targets[0].value.id].ty.elem
                    val = self.expr(s.value, expected)
                    for t in s.targets:
                        self.assign(t, val)
                elif isinstance(s, ast.AugAssign):
                    def update(lhs):
                        return self.map(BINARY[type(s.op)], [lhs, self.expr(s.value, lhs.ty.elem)])
                    if isinstance(s.target, ast.Subscript):
                        self.access(s.target, update=update)
                    else:
                        self.assign(s.target, update(self.expr(s.target)))
                elif isinstance(s, ast.Return):
                    if idx != len(stmts) - 1 or not self.helpers:
                        raise ValueError("value return must terminate a helper")
                    return self.expr(s.value)
                elif isinstance(s, ast.Expr):
                    if not (
                        isinstance(s.value, ast.Constant) and isinstance(s.value.value, str)
                    ):
                        self.expr(s.value)
                elif isinstance(s, (ast.For, ast.If, ast.While)):
                    if any(isinstance(x, ast.Return) for x in ast.walk(s)):
                        if not self.helpers or not isinstance(s, ast.If):
                            raise ValueError("return from a loop is unsupported")
                        tail = stmts[idx + 1 :]
                        arms = []
                        for branch in (s.body, s.orelse):
                            branch = (
                                branch
                                if branch and isinstance(branch[-1], ast.Return)
                                else [*branch, *tail]
                            )
                            ir, types = self.region(
                                [], lambda: [self.statements(branch)], "scf.yield"
                            )
                            arms.append(ir)
                        return self.emit(
                            "scf.if", [self.expr(s.test, "i1")], types[0], regions=arms
                        )
                    self.control(s)
                elif not isinstance(s, ast.Pass):
                    raise ValueError(f"unsupported statement: {ast.unparse(s)}")
        return None

    def branch_value(self, cond, then, other, expected):
        pred = self.expr(cond, "i1")
        yes, types = self.region([], lambda: [self.expr(then, expected)], "scf.yield")
        no, _ = self.region([], lambda: [self.expr(other, types[0].elem)], "scf.yield")
        return self.emit("scf.if", [pred], types[0], regions=[yes, no])

    def control(self, s):
        assigned = lambda block: {
            n.id
            for st in block
            for n in ast.walk(st)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        changed = assigned(s.body)
        carries = sorted(changed & self.env.keys())
        if isinstance(s, ast.If):
            if isinstance(s.test, ast.Name) and s.test.id in self.constexpr:
                self.statements(s.body if self.constexpr[s.test.id] else s.orelse)
                return
            if (
                isinstance(s.test, ast.Compare)
                and len(s.test.ops) == 1
                and type(s.test.ops[0]) in BINARY
            ):
                try:
                    a, b = self.static(s.test.left), self.static(s.test.comparators[0])
                except (KeyError, ValueError, TypeError):
                    pass
                else:
                    if (isinstance(a, Enum) or isinstance(b, Enum)) and type(a) != type(
                        b
                    ):
                        raise ValueError(
                            "enum comparison requires members of the same type"
                        )
                    relation = {
                        ast.Eq: operator.eq,
                        ast.NotEq: operator.ne,
                        ast.Lt: operator.lt,
                        ast.LtE: operator.le,
                        ast.Gt: operator.gt,
                        ast.GtE: operator.ge,
                    }[type(s.test.ops[0])]
                    self.statements(s.body if relation(a, b) else s.orelse)
                    return
            other = assigned(s.orelse)
            carries = sorted((changed | other) & self.env.keys() | changed & other)
            pred = self.expr(s.test, "i1")

            def arm(block):
                self.statements(block)
                return [self.env[k] for k in carries]

            yes, types = self.region([], lambda: arm(s.body), "scf.yield")
            no, _ = self.region([], lambda: arm(s.orelse), "scf.yield")
            self.multi("scf.if", [pred], carries, types, [yes, no])
            return
        if s.orelse:
            raise ValueError("loop else is unsupported")
        initial = [self.env[k] for k in carries]
        types = [v.ty for v in initial]

        def body(params):
            self.env.update(zip(carries, params))
            self.statements(s.body)
            return [self.env[k] for k in carries]

        if isinstance(s, ast.While):
            with self.scope() as lines:
                params = [self.fresh(t) for t in types]
                self.env.update(zip(carries, params))
                pred = self.expr(s.test, "i1")
                self.emit("scf.condition", [pred, *params])
                signature = self.block_args(params)
                before = (
                    "{\n"
                    + (f"^bb0({signature}):\n" if signature else "")
                    + "\n".join(lines)
                    + "\n}"
                )
            after, _ = self.region(types, lambda *args: body(args), "scf.yield")
            self.multi("scf.while", initial, carries, types, [before, after])
            return
        it = s.iter
        if (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
                and (it.keywords or not isinstance(s.target, ast.Name))):
            raise ValueError(BUILTIN_HINTS["range"])
        if (
            not isinstance(it, ast.Call)
            or it.keywords
            or not isinstance(s.target, ast.Name)
        ):
            raise ValueError("expected a structured loop")
        name = self.path(it.func)
        if name == "range" and not 1 <= len(it.args) <= 3:
            raise ValueError(BUILTIN_HINTS["range"])
        if name == "static_range":
            try:
                bounds = [self.static(arg) for arg in it.args]
            except ValueError:
                bounds = None
            if bounds is not None and all(type(n) is int for n in bounds):
                for iv in range(*bounds):
                    self.env.pop(s.target.id, None)
                    self.constexpr[s.target.id] = iv
                    self.statements(s.body)
                return
        if name == "parallel" and len(it.args) == 1:
            item = it.args[0]
            shape = item.value if isinstance(item, ast.Starred) else item
            if self.shape_slice(shape):
                if carries:
                    raise ValueError("parallel loop cannot carry mutable SSA state")
                bounds = self.shape_extents(shape)

                def nested(coords):
                    if len(coords) == len(bounds):
                        self.env[s.target.id] = coords[0] if len(coords) == 1 else coords
                        self.statements(s.body)
                    else:
                        domain = self.domain([bounds[len(coords)]])
                        block, _ = self.region([INDEX], lambda iv: nested((*coords, iv)))
                        self.emit("kir.forall", [domain], regions=[block])
                    return []

                if bounds:
                    nested(())
                else:
                    # An empty Cartesian product has one owner and its coordinate
                    # is the empty tuple. Preserve the author's iteration boundary.
                    domain = self.domain([self.literal(1)])
                    block, _ = self.region([INDEX], lambda _: nested(()))
                    self.emit("kir.forall", [domain], regions=[block])
                return
        args = [self.expr(n, "index") for n in it.args]
        if name == "parallel":
            if carries:
                raise ValueError("parallel loop cannot carry mutable SSA state")
            domain = (
                args[0]
                if len(args) == 1 and args[0].ty == DOMAIN
                else self.domain(args)
            )

            def iteration(iv):
                self.env[s.target.id] = iv
                self.statements(s.body)
                return []

            block, _ = self.region([INDEX], iteration)
            self.emit("kir.forall", [domain], regions=[block])
        elif name in ("ordered", "range", "static_range", "domain"):
            source = None
            if len(args) == 1 and args[0].ty == DOMAIN:
                source = args[0]
            elif name == "domain" or len(args) == 3:
                source = self.domain(args)
            if source:
                lo, hi, step = (
                    self.literal(0),
                    self.emit("kir.domain_size", [source], INDEX),
                    self.literal(1),
                )
            else:
                lo, hi, step = self.bounds(args)

            def iteration(iv, *params):
                self.env[s.target.id] = (
                    self.emit("kir.coordinate", [source, iv], INDEX) if source else iv
                )
                return body(params)

            block, _ = self.region([INDEX, *types], iteration, "scf.yield")
            self.multi("scf.for", [lo, hi, step, *initial], carries, types, [block])
        else:
            raise ValueError(f"unknown loop {name}")

    def multi(self, name, inputs, names, types, regions):
        outputs = [self.fresh(t) for t in types]
        lhs = ", ".join(v.name for v in outputs)
        vs = ", ".join(v.name for v in inputs)
        ts = ", ".join(str(v.ty) for v in inputs)
        outs = ", ".join(map(str, types))
        self.lines.append(
            (lhs + " = " if lhs else "")
            + f'"{name}"({vs}) ('
            + ", ".join(regions)
            + f") : ({ts}) -> ({outs})" + self.loc()
        )
        self.env.update(zip(names, outputs))

    def compile(self):
        sig = ", ".join(f"{v.name}: {v.ty} loc({self.origin.at(arg, self.fn.name).mlir()})"
                        for arg, v in zip((a for a in self.fn.args.args if a.arg not in self.constexpr),
                                          self.formals, strict=True))
        self.statements(self.fn.body)
        abi = json.dumps(json.dumps(self.params, separators=(",", ":")))
        attrs = f"kir.structured, kir.abi = {abi}" + kernel_numeric_attributes(
            self.fn, structured=True
        )
        return (
            f"module {{ func.func @{self.fn.name}({sig}) attributes {{{attrs}}} {{\n"
            + "\n".join(self.lines)
            + "\nreturn" + self.loc() + "\n}" + self.loc() + " }" + self.loc()
        ).encode()


def root_ir(source: bytes, *, kernel=None, **constexpr) -> bytes:
    """CompilerInfra frontend entry for a self-contained Python source module."""
    symbols, kernels = {}, {}
    origin = Source.string(source.decode())

    def constant(n):
        if isinstance(n, ast.Name) and n.id in symbols:
            return symbols[n.id]
        if isinstance(n, ast.Attribute) and n.attr in DTYPES:
            return n.attr
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "DType":
            return DType(*(constant(arg) for arg in n.args),
                         **{kw.arg: constant(kw.value) for kw in n.keywords})
        return ast.literal_eval(n)

    def parameters(node):
        args = node.args
        if args.vararg or args.kwarg:
            raise ValueError("variadic helper parameters are unsupported")
        pos = [*args.posonlyargs, *args.args]
        defaults = [None] * (len(pos) - len(args.defaults)) + list(args.defaults)
        result = []
        for i, (arg, default) in enumerate(zip(pos, defaults)):
            kind = (
                inspect.Parameter.POSITIONAL_ONLY
                if i < len(args.posonlyargs)
                else inspect.Parameter.POSITIONAL_OR_KEYWORD
            )
            result.append(
                inspect.Parameter(
                    arg.arg,
                    kind,
                    default=constant(default) if default else inspect.Parameter.empty,
                )
            )
        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
            result.append(
                inspect.Parameter(
                    arg.arg,
                    inspect.Parameter.KEYWORD_ONLY,
                    default=constant(default) if default else inspect.Parameter.empty,
                )
            )
        return inspect.Signature(result)

    for node in origin.parse(source).body:
        with diagnose(origin.at(node, getattr(node, "name", "<module>"))):
            if isinstance(node, ast.Import) and all(
                a.name == "intentdsl" for a in node.names
            ):
                continue
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                symbols[node.targets[0].id] = constant(node.value)
                continue
            if not isinstance(node, ast.FunctionDef) or len(node.decorator_list) != 1:
                raise ValueError(f"unexpected author declaration on line {node.lineno}")
            deco = node.decorator_list[0]
            deco = deco.func if isinstance(deco, ast.Call) else deco
            if isinstance(deco, ast.Attribute) and deco.attr == "fn":
                helper = Helper.__new__(Helper)
                helper.origin = origin
                helper.node, helper.owner = node, deco.value.id
                helper.signature, helper.captures = parameters(node), dict(symbols)
                symbols[node.name] = helper
            elif isinstance(deco, ast.Attribute) and deco.attr == "kernel":
                kernels[node.name] = node
            else:
                raise ValueError(f"unknown decorator on {node.name}")
    if kernel is None and len(kernels) != 1:
        raise ValueError("select one kernel from the source module")
    if kernel is not None and kernel not in kernels:
        raise ValueError(f"unknown kernel {kernel!r}")
    fn = kernels[kernel] if kernel else next(iter(kernels.values()))
    defaults = {
        k: p.default
        for k, p in parameters(fn).parameters.items()
        if p.default is not inspect.Parameter.empty
    }
    return Lower(fn, symbols, constexpr, defaults, None, origin).compile()
