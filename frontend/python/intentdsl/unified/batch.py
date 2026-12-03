"""When the leading batch dimensions may share a single physical owner axis."""
import ast
from dataclasses import dataclass

from .types import DTYPES, SCALARS
from ..signature import namespace


class _KeepRank(Exception):
    pass


def _literal(node):
    try:
        return ast.literal_eval(node)
    except (TypeError, ValueError):
        raise _KeepRank() from None


def _indices(sub):
    return sub.slice.elts if isinstance(sub.slice, ast.Tuple) else [sub.slice]


def _prefix(expr):
    """Recognize array.shape[:-k], including array.shape[:] for k=0."""
    if (isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Attribute)
            and expr.value.attr == "shape" and isinstance(expr.slice, ast.Slice)
            and expr.slice.lower is None and expr.slice.step is None):
        if expr.slice.upper is None:
            return expr.value.value, 0
        stop = _literal(expr.slice.upper)
        if type(stop) is int and stop < 0:
            return expr.value.value, -stop
    raise _KeepRank()


def _indexed_owners(body, tails, owner):
    """Each pack-bearing view and each coordinate must be used as a unit.

    Once a full coordinate selects an individual batch, its row program and
    its helpers see the same types and extents before and after coalescing.
    """
    def visit(n, coords):
        if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and isinstance(n.iter, ast.Call):
            it = n.iter
            if (isinstance(it.func, ast.Attribute) and it.func.attr == "parallel"
                    and isinstance(it.func.value, ast.Name) and it.func.value.id == owner
                    and len(it.args) == 1 and not it.keywords and not n.orelse):
                arg = it.args[0]
                try:
                    view, count = _prefix(arg.value if isinstance(arg, ast.Starred) else arg)
                except _KeepRank:
                    view, count = None, None
                if isinstance(view, ast.Name) and tails.get(view.id) == count:
                    if n.target.id in tails or n.target.id in coords:
                        raise _KeepRank()
                    for stmt in n.body:
                        visit(stmt, coords | {n.target.id})
                    return
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in tails:
            parts = _indices(n)
            if parts and isinstance(parts[0], ast.Name) and parts[0].id in coords:
                for part in parts[1:]:
                    visit(part, coords)
                return
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "dim":
            view = n.func.value
            if isinstance(view, ast.Name) and view.id in tails and len(n.args) == 1 and not n.keywords:
                axis = _literal(n.args[0])
                if type(axis) is int and -tails[view.id] <= axis < 0:
                    return
        if isinstance(n, ast.Attribute) and n.attr == "dtype" and isinstance(n.value, ast.Name):
            if n.value.id in tails:
                return
        if isinstance(n, ast.Name) and (n.id in tails or n.id in coords):
            raise _KeepRank()
        for child in ast.iter_child_nodes(n):
            visit(child, coords)

    for stmt in body:
        visit(stmt, set())


@dataclass(frozen=True)
class _Shape:
    tail: int
    packed: bool = False


_scalar = _Shape(0)


def _broadcast(shapes):
    packed = [s for s in shapes if s.packed]
    tail = max((s.tail for s in shapes), default=0)
    if any(s.tail != tail for s in packed):
        raise _KeepRank()
    return _Shape(tail, bool(packed))


def _pointwise(body, env, symbols, owner, stack=()):
    """Straight-line tensor algebra, with operations confined to trailing axes."""
    def helper(fn, args):
        if not hasattr(fn, "captures") or fn in stack:
            raise _KeepRank()
        try:
            bound = fn.signature.bind(*args)
        except TypeError:
            raise _KeepRank() from None
        result = _pointwise(fn.node.body, dict(bound.arguments), fn.captures, fn.owner, (*stack, fn))
        if result is None:
            raise _KeepRank()
        return result

    def expr(n):
        if isinstance(n, ast.Name):
            return env.get(n.id, _scalar)
        if isinstance(n, ast.Constant):
            return _scalar
        if isinstance(n, ast.Attribute) and (n.attr == "dtype" or isinstance(n.value, ast.Name) and n.value.id == owner):
            if n.attr == "dtype":
                expr(n.value)
            return _scalar
        if isinstance(n, (ast.BinOp, ast.UnaryOp, ast.Compare)):
            return _broadcast([expr(child) for child in ast.iter_child_nodes(n) if isinstance(child, ast.expr)])
        if isinstance(n, ast.Subscript):
            src, parts = expr(n.value), list(_indices(n))
            if src.packed:
                if not parts or not isinstance(parts[0], ast.Constant) or parts.pop(0).value is not Ellipsis:
                    raise _KeepRank()
            # A full slice keeps an axis; None appends a broadcast axis.
            axes = sum(isinstance(p, ast.Slice) for p in parts)
            added = sum(isinstance(p, ast.Constant) and p.value is None for p in parts)
            if (len(parts) != axes + added or axes > src.tail or
                    any(isinstance(p, ast.Slice) and (p.lower or p.upper or p.step) for p in parts)):
                raise _KeepRank()
            return _Shape(src.tail + added, src.packed)
        if not isinstance(n, ast.Call):
            raise _KeepRank()
        kw = {k.arg: k.value for k in n.keywords}
        if isinstance(n.func, ast.Name) and not kw:
            return helper(symbols.get(n.func.id), [expr(a) for a in n.args])
        if not isinstance(n.func, ast.Attribute) or not isinstance(n.func.value, ast.Name) or n.func.value.id != owner:
            raise _KeepRank()
        name = n.func.attr
        if name in {"zeros", "full"} and n.args:
            view, count = _prefix(n.args[0])
            src = expr(view)
            if src.tail < count or any(expr(a) != _scalar for a in (*n.args[1:], *kw.values())):
                raise _KeepRank()
            return _Shape(src.tail - count, src.packed)
        args = [expr(a) for a in n.args]
        if name in SCALARS or name in DTYPES or name in {"neg_inf", "pos_inf", "where"}:
            return _broadcast([*args, *(expr(a) for a in kw.values())])
        if name == "matmul" and len(args) == 2 and args[0] == args[1] and args[0].tail >= 2:
            flags = {"acc", "acc_dtype", "transpose_lhs", "transpose_rhs", "allow_subnormal_ftz"}
            if kw.keys() <= flags and all(expr(a) == _scalar for a in kw.values()):
                return args[0]
        if name in {"sum", "min", "max", "reduce", "region_fold", "indices", "cumsum"} and len(args) == 1:
            src = args[0]
            axis = _literal(kw.pop("axis", None))
            if type(axis) is not int or not -src.tail <= axis < 0:
                raise _KeepRank()
            out = src if name in {"indices", "cumsum"} else _Shape(src.tail - 1, src.packed)
            if name == "region_fold":
                summary = kw.pop("summarize", None)
                if (not isinstance(summary, ast.Name) or helper(symbols.get(summary.id), [src]) != out
                        or expr(kw.pop("identity", None)) != out):
                    raise _KeepRank()
            combine = kw.pop("combine", None)
            if combine and not (isinstance(combine, ast.Attribute) and isinstance(combine.value, ast.Name)
                                and combine.value.id == owner and combine.attr in {*SCALARS, "max_num", "min_num"}):
                raise _KeepRank()
            if all(expr(a) == _scalar for a in kw.values()):
                return out
        raise _KeepRank()

    for stmt in body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], expr(stmt.value)
            if isinstance(target, ast.Name):
                env[target.id] = value
            elif isinstance(target, ast.Subscript):
                dest = expr(target)
                if _broadcast([dest, value]) != dest:
                    raise _KeepRank()
            else:
                raise _KeepRank()
        elif isinstance(stmt, ast.Return):
            return expr(stmt.value)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        elif isinstance(stmt, ast.If) and expr(stmt.test) == _scalar:
            # For instance an opmath helper widens half inputs and preserves
            # doubles: check both arms regardless of today's dtype binding.
            left, right = env.copy(), env.copy()
            if (_pointwise(stmt.body, left, symbols, owner, stack) is not None or
                    _pointwise(stmt.orelse, right, symbols, owner, stack) is not None or left != right):
                raise _KeepRank()
            env.update(left)
        else:
            raise _KeepRank()
    return None


def coalescible(definition, node, formals):
    packs = {p["dims"][0] for p in formals if p["dims"] and str(p["dims"][0]).startswith("*")}
    if len(packs) != 1:
        return False
    tails = {p["name"]: len(p["dims"]) - 1 for p in formals if p["dims"] and p["dims"][0] in packs}
    owner = namespace(node)
    try:
        _indexed_owners(node.body, tails, owner)
    except _KeepRank:
        env = {p["name"]: _Shape(tails[p["name"]], True) if p["name"] in tails else _Shape(len(p["dims"]))
               for p in formals}
        try:
            _pointwise(node.body, env, dict(definition.symbols), owner)
        except _KeepRank:
            return False
    return True
