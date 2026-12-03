import ast
from contextlib import nullcontext
from dataclasses import dataclass
from .source import diagnose
from .unified.types import DTYPES


_DENORMAL_MODES = ("ieee", "preserve-sign", "positive-zero", "dynamic")


@dataclass(frozen=True)
class DType:
    """A named view element type. All occurrences bind to the same dtype.

    Use `T = I.DType("T", floating=True)` in view annotations and kernel
    casts. Declare inspection and output allocation defaults on the kernel
    with `@I.kernel(dtype_defaults={"T": I.f16})`.
    """

    name: str
    floating: bool = False

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.isidentifier() or self.name in DTYPES:
            raise ValueError("a dtype parameter requires a distinct identifier")
        if type(self.floating) is not bool:
            raise TypeError("floating must be boolean")


class SignatureMismatch(ValueError):
    """An actual view does not satisfy a declared dtype, shape or rank."""


def _check_dtype(name, floating, value):
    if value not in DTYPES:
        raise SignatureMismatch(f"{name}: expected an Intent dtype, got {value!r}")
    if floating and not (value.startswith("f") or value == "bf16"):
        raise SignatureMismatch(f"{name}: expected a floating-point dtype, got {value}")


def bind_view(spec, dtype, shape, bindings):
    """Unify one observed view's dtype, batch shape and individual extents."""
    name = spec["name"]
    def bind(symbol, value):
        prior = bindings.setdefault(symbol, value)
        if prior != value:
            raise SignatureMismatch(f"{name}: inconsistent binding for {symbol}: expected {prior}, got {value}")

    if "dtype_var" in spec:
        _check_dtype(f"{name} ({spec['dtype_var']})", spec["floating"], dtype)
        bind(spec["dtype_var"], dtype)
    elif dtype != ("i64" if spec["dtype"] == "index" else spec["dtype"]):
        raise SignatureMismatch(f"invalid view for {name}: expected dtype {spec['dtype']}, got {dtype}")
    axes = spec["dims"]
    if axes and isinstance(axes[0], str) and axes[0].startswith("*"):
        rank = len(shape) - (len(axes) - 1)
        if rank < 0:
            raise SignatureMismatch(f"invalid view for {name}: expected at least {len(axes)-1} dimensions, got {len(shape)}")
        bind(axes[0], tuple(shape[:rank]))
        axes, shape = axes[1:], shape[rank:]
    if len(axes) != len(shape):
        raise SignatureMismatch(f"invalid view for {name}: expected rank {len(axes)}, got {len(shape)}")
    for axis, extent in zip(axes, shape):
        if isinstance(axis, str):
            bind(axis, extent)
        elif axis != extent:
            raise SignatureMismatch(f"{name}: expected dimension {axis}, got {extent}")


def expand_dims(axes, bindings):
    """Expand a leading pack while preserving symbolic (including PyTorch) extents."""
    dims = []
    for axis in axes:
        if isinstance(axis, str) and axis.startswith("*"):
            batch = bindings.get(axis, (axis[1:],) if axis[1:] else ())
            if type(batch) is int:
                batch = (batch,)
            if not isinstance(batch, (tuple, list)):
                raise ValueError(f"{axis}: expected a tuple of batch extents")
            dims.extend(batch)
        else:
            dims.append(bindings.get(axis, axis))
    return dims


def resolve_signature(formals, bindings):
    """Produce the concrete KIR ABI, expanding a named leading batch pack."""
    resolved = []
    for formal in formals:
        spec = dict(formal)
        if "dtype_var" in spec:
            symbol = spec.pop("dtype_var")
            dtype = bindings.get(symbol, spec.pop("dtype_default", None))
            if dtype is None:
                raise ValueError(f"{spec['name']}: supply a specialization for dtype {symbol}")
            _check_dtype(symbol, spec.pop("floating"), dtype)
            spec["dtype"] = dtype
        dims = expand_dims(spec["dims"], bindings)
        if any(not (isinstance(n, str) or type(n) is int and n >= 0) for n in dims):
            raise ValueError("invalid symbolic extent specialization")
        spec["dims"] = dims
        resolved.append(spec)
    return resolved


def valid_denormal_mode(mode):
    if not isinstance(mode, str):
        return False
    parts = mode.split(",")
    return len(parts) <= 2 and all(part in _DENORMAL_MODES for part in parts)


def _kernel_decorator(fn):
    for decorator in fn.decorator_list:
        if (
            isinstance(decorator, ast.Attribute)
            and decorator.attr == "kernel"
            and isinstance(decorator.value, ast.Name)
        ):
            return decorator.value.id, (False, "ieee")
        if (
            isinstance(decorator, ast.Call)
            and isinstance(decorator.func, ast.Attribute)
            and decorator.func.attr == "kernel"
            and isinstance(decorator.func.value, ast.Name)
        ):
            allowed = {"fast_math", "denormal_fp_math", "dtype_defaults"}
            if decorator.args or any(k.arg not in allowed for k in decorator.keywords):
                raise ValueError(
                    "kernel decorator accepts fast_math, denormal_fp_math and dtype_defaults"
                )
            kw = {k.arg: k.value for k in decorator.keywords}
            if len(kw) != len(decorator.keywords):
                raise ValueError("duplicate kernel decorator keyword")
            fm = ast.literal_eval(kw["fast_math"]) if "fast_math" in kw else False
            if type(fm) is not bool:
                raise ValueError("fast_math must be a boolean literal")
            dm = (
                ast.literal_eval(kw["denormal_fp_math"])
                if "denormal_fp_math" in kw
                else ("preserve-sign" if fm else "ieee")
            )
            if not valid_denormal_mode(dm):
                raise ValueError(f"unsupported denormal_fp_math: {dm}")
            return decorator.func.value.id, (fm, dm)
    raise ValueError("expected a qualified kernel decorator")


def kernel_numeric_attributes(fn, *, structured=False):
    """Only write author overrides; target defaults are bound in canonical KIR."""
    for decorator in fn.decorator_list:
        if not isinstance(decorator, ast.Call) or getattr(decorator.func, "attr", None) != "kernel":
            continue
        keys = {kw.arg for kw in decorator.keywords}
        fast, mode = _kernel_decorator(fn)[1]
        attrs = []
        if "denormal_fp_math" in keys or fast:
            attrs.append(f'"denormal-fp-math"="{mode}"')
        if "fast_math" in keys:
            attrs.append(f'kir.fp_contract="{"on" if fast else "off"}"')
            attrs.append("kir.author_fastmath")
            if structured and not fast:
                attrs.append("kir.strict_numerics")
        return "".join(", " + attr for attr in attrs)
    return ""


def expression_denormal(keywords, kernel_mode):
    if "flush_to_zero" not in keywords:
        return ""
    enabled = ast.literal_eval(keywords["flush_to_zero"])
    mode = ("preserve-sign" if kernel_mode == "ieee" else kernel_mode) if enabled else "ieee"
    return f'"denormal-fp-math"="{mode}"'


def namespace(fn):
    return _kernel_decorator(fn)[0]


def kernel_math_policy(fn):
    fast_math, denormal = _kernel_decorator(fn)[1]
    flags = ()
    if fast_math:
        flags = ("fast",)
    return flags, denormal


def format_fastmath_attr(flags):
    if not flags:
        return ""
    if "fast" in flags:
        return "#arith.fastmath<fast>"
    ordered = [
        f
        for f in ("reassoc", "nnan", "ninf", "nsz", "arcp", "contract", "afn")
        if f in flags
    ]
    return f'#arith.fastmath<{",".join(ordered)}>' if ordered else ""


def format_fastmath_inline(flags):
    if not flags:
        return ""
    if "fast" in flags:
        return " fastmath<fast>"
    ordered = [
        f
        for f in ("reassoc", "nnan", "ninf", "nsz", "arcp", "contract", "afn")
        if f in flags
    ]
    return f' fastmath<{",".join(ordered)}>' if ordered else ""


def spelling(node, owner):
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == owner
    ):
        return node.attr
    raise ValueError(f"expected an Intent DSL name, got {ast.unparse(node)}")


def signature(fn, symbols=None, origin=None):
    owner = namespace(fn)
    defaults = {}
    for decorator in fn.decorator_list:
        if not isinstance(decorator, ast.Call) or getattr(decorator.func, "attr", None) != "kernel":
            continue
        for kw in decorator.keywords:
            if kw.arg != "dtype_defaults":
                continue
            if not isinstance(kw.value, ast.Dict):
                raise ValueError("dtype_defaults requires a literal mapping of parameter names to dtypes")
            for k, v in zip(kw.value.keys, kw.value.values):
                if not isinstance(k, ast.Constant) or not isinstance(k.value, str) or k.value in defaults:
                    raise ValueError("dtype_defaults requires distinct named dtype parameters")
                defaults[k.value] = spelling(v, owner)
    args = []
    for param in fn.args.args:
        where = diagnose(origin.at(param.annotation or param, fn.name)) if origin else nullcontext()
        with where:
            ann = param.annotation
            if ann is None:
                raise ValueError(f"annotate kernel parameter {param.arg} with a view or scalar type")
            constexpr = isinstance(ann, ast.Subscript) and spelling(ann.value, owner) == "Constexpr"
            if constexpr:
                dtype, dims, direction = ann.slice, [], "Scalar"
            elif isinstance(ann, ast.Subscript):
                if not isinstance(ann.slice, ast.Tuple) or len(ann.slice.elts) != 2:
                    raise ValueError("view annotations require an element dtype and a shape tuple")
                dtype, shape = ann.slice.elts
                if not isinstance(shape, ast.Tuple):
                    raise ValueError("use a tuple for the annotated view shape")
                direction = spelling(ann.value, owner)
                dims = [symbols[x.id] if symbols and isinstance(x,ast.Name) and x.id in symbols
                        else ast.literal_eval(x) for x in shape.elts]
                dims = ["*" if x is Ellipsis else x for x in dims]
                if (
                    direction not in ("In", "Out", "InOut")
                    or not dims
                    or not all(isinstance(x,str) or type(x) is int and x>=0 for x in dims)
                ):
                    raise ValueError(f"unsupported view annotation: {ast.unparse(ann)}")
                for index, dim in enumerate(dims):
                    if isinstance(dim, str) and dim.startswith("*") and (index or (dim != "*" and not dim[1:].isidentifier())):
                        raise ValueError("a named batch pack such as '*B' must be the leading dimension")
            else:
                dtype, dims, direction = ann, [], "Scalar"
            dtype = (symbols or {}).get(dtype.id,dtype.id) if isinstance(dtype, ast.Name) else spelling(dtype, owner)
            if isinstance(dtype, DType):
                if direction == "Scalar":
                    raise ValueError(f"{param.arg}: a dtype variable must be inferred from a view")
                spec = dict(name=param.arg, dtype=dtype.name, dtype_var=dtype.name,
                            floating=dtype.floating, dims=dims, direction=direction)
                if dtype.name in defaults:
                    _check_dtype(dtype.name, dtype.floating, defaults[dtype.name])
                    spec["dtype_default"] = defaults[dtype.name]
                args.append(spec)
                continue
            if constexpr and dtype in ("int","float"):
                dtype = {"int":"index","float":"f32"}[dtype]
            from enum import Enum
            enum = dtype if isinstance(dtype,type) else None
            if enum is not None:
                dtype = enum.__name__
            if constexpr and isinstance(enum,type) and issubclass(enum,Enum):
                args.append(dict(name=param.arg,dtype=dtype,dims=[],direction="Scalar",constexpr=True))
                continue
            if dtype not in DTYPES:
                raise ValueError(f"unsupported element type: {dtype}")
            args.append(dict(name=param.arg, dtype=dtype, dims=dims, direction=direction))
            if constexpr:
                args[-1]["constexpr"] = True
    unused = defaults.keys() - {a.get("dtype_var") for a in args}
    if unused:
        raise ValueError(f"dtype defaults for undeclared parameters: {sorted(unused)}")
    return args


def element_type(dtype):
    return {"u64":"ui64","u8":"i8","f8e4m3fn":"f8E4M3FN"}.get(dtype,dtype)

def argument_type(arg):
    rank = len(arg["dims"])
    element = element_type(arg["dtype"])
    if not rank:
        return element
    strides = ", ".join(["?"] * rank)
    return f'memref<{"?x"*rank}{element}, strided<[{strides}], offset: ?>>'
