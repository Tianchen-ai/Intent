"""Typed builders for the structural operations. Callbacks use the same lowering as kernel bodies."""

import ast
import json
import math
from .builder import axes, integer
from .types import BOOL, DOMAIN, DTYPES, INDEX, SCALARS, Type, aggregate, broadcast

ALIASES = {
    "where": "select",
    "max_num": "maximum_num",
    "min_num": "minimum_num",
    "min_index": "minimum",
    "max_index": "maximum",
    "and_": "logical_and",
    "or_": "logical_or",
    "not_": "logical_not",
}


class Algebra:
    def dtype(self, n):
        if isinstance(n, ast.Attribute) and n.attr == "dtype":
            return self.expr(n.value).ty.elem
        if isinstance(n, ast.Name) and n.id in self.constexpr:
            return self.constexpr[n.id]
        if isinstance(n, ast.Name) and n.id in self.symbols:
            dtype = self.static(n)
            if dtype in DTYPES.values():
                return dtype
            if dtype in DTYPES:
                return DTYPES[dtype]
            raise ValueError(f"{n.id} is not a bound dtype")
        return DTYPES[self.path(n)]

    def bounds(self, args):
        if len(args) == 1:
            return self.literal(0), args[0], self.literal(1)
        if len(args) == 2:
            return (*args, self.literal(1))
        if len(args) == 3:
            return args
        raise ValueError("expected stop, start/stop or start/stop/step")

    def domain(self, args):
        bounds = self.bounds(args)
        # A specialized extent still describes its original view axis when used
        # as a domain bound. Preserve that relationship for ownership lowering.
        coordinates = []
        for bound in bounds:
            if bound in self.view_axes:
                view, axis = self.view_axes[bound]
                bound = self.emit("kir.dim", [view], INDEX, {"axis": integer(axis)})
            coordinates.append(bound)
        result = self.emit("kir.domain", coordinates, DOMAIN)
        if all(v in self.known_indices for v in bounds):
            self.known_indices[result] = len(
                range(*(self.known_indices[v] for v in bounds))
            )
        return result

    def extent_list(self, n):
        if self.shape_slice(n):
            return self.shape_extents(n)
        if isinstance(n, (ast.Tuple, ast.List)):
            return [self.expr(x, "index") for x in n.elts]
        val = self.expr(n)
        if val.ty.kind != "tuple":
            raise ValueError("shape must be a tuple")
        return [self.field(val, i) for i in range(len(val.ty.fields))]

    def call(self, name, args, kw, expected):
        name = ALIASES.get(name, name)
        if name in DTYPES:
            if len(args) != 1 or kw:
                raise ValueError("typed literal or conversion takes one argument")
            return self.map("cast", [self.expr(args[0], DTYPES[name])], DTYPES[name])
        if name in ("cast", "bitcast"):
            return self.convert(name, *args, **kw)
        if name in SCALARS:
            attrs = {}
            for key, node in kw.items():
                if key not in ("approximate", "flush_to_zero") or SCALARS[name][
                    1
                ] not in (
                    "Float",
                    "Number",
                ):
                    raise ValueError(f"{name} does not accept {key}")
                if not isinstance(node, ast.Constant) or type(node.value) is not bool:
                    raise ValueError(f"{key} requires a boolean literal")
                if key == "approximate":
                    flag = "arcp" if name == "fdiv" else "afn"
                    attrs["fastmath"] = (
                        f"#arith.fastmath<{flag if node.value else 'none'}>"
                    )
                else:
                    attrs['"denormal-fp-math"'] = json.dumps(
                        "preserve-sign" if node.value else "ieee"
                    )
            return self.elementwise(name, args, expected, **attrs)
        if name in ("neg_inf", "pos_inf") and not kw:
            return self.literal(
                -math.inf if name == "neg_inf" else math.inf, self.dtype(*args)
            )
        if name == "record" and not args:
            return self.pack(((k, self.expr(v)) for k, v in kw.items()), True)
        if name == "domain" and not kw:
            return self.domain([self.expr(n, "index") for n in args])
        if name == "subregion" and not kw:
            return self.emit(
                "kir.subregion",
                [
                    self.expr(args[0]),
                    *self.bounds([self.expr(n, "index") for n in args[1:]]),
                ],
                DOMAIN,
            )
        if name == "indices" and set(kw) == {"axis"}:
            (source,) = [self.expr(n) for n in args]
            axis = self.static(kw["axis"])
            rank = len(source.ty.shape)
            if not -rank <= axis < rank:
                raise ValueError("axis out of range for indices")
            return self.emit("kir.axis_indices", [source], Type("index", source.ty.shape),
                             {"axis": integer(axis % rank)})
        if name == "indices" and not kw:
            (domain,) = [self.expr(n) for n in args]
            return self.emit(
                "kir.indices",
                [domain],
                Type("index", (self.known_indices.get(domain, "?"),)),
            )
        if name in ("require", "assume_in_bounds") and not kw:
            return self.emit("kir." + name, [self.expr(n) for n in args])
        if name == "buffer":
            return self.buffer(*args, **kw)
        if name in ("full", "zeros", "broadcast", "reshape"):
            return self.shape_op(name, *args, **kw)
        if name == "transpose":
            return self.transpose(*args, **kw)
        if name == "join":
            return self.join(*args, **kw)
        if name == "scaled_contract":
            return self.scaled(*args, **kw)
        if name == "sparse_contract":
            return self.sparse(*args, **kw)
        if name in ("contract", "matmul"):
            return self.contract(name, *args, **kw)
        if name in ("region_fold", "region_scan"):
            return self.segmented(name, *args, **kw)
        if name in ("histogram", "reduce_by_key", "scatter_reduce"):
            return self.keyed(name, *args, **kw)
        if name == "arg_reduce":
            mode = self.static(kw.pop("op"))
            if mode not in ("max", "min"):
                raise ValueError("arg_reduce requires max or min")
            name = "arg_reduce." + mode
        if name in (
            "reduce",
            "sum",
            "max",
            "min",
            "any",
            "all",
            "scan",
            "cumsum",
            "cummax",
        ) or name.startswith(("reduce.", "arg_reduce.")):
            return self.reduction(name, *args, **kw)
        if name in ("gather", "scatter_unique"):
            return self.indirect(name, *args, **kw)
        if name.startswith("atomic."):
            return self.atomic(name, *args, **kw)
        if name in ("random_bits", "uniform", "random.bits", "random.uniform"):
            return self.random(
                "uniform" if name.endswith("uniform") else "random_bits", *args, **kw
            )
        if name in ("buffer_load", "view_load", "buffer_store", "view_store"):
            base, coordinate, *value = args
            if kw or len(value) != int(name.endswith("store")):
                raise ValueError("invalid view access")
            return self.access(
                ast.Subscript(value=base, slice=coordinate),
                self.expr(value[0]) if value else None,
            )
        raise ValueError(f"unknown canonical operation {name}")

    def convert(self, name, value, dtype, *, saturate=None):
        attrs = (
            {"saturate": str(self.static(saturate)).lower()}
            if saturate is not None
            else {}
        )
        return self.map(
            name, [self.expr(value, self.dtype(dtype))], self.dtype(dtype), **attrs
        )

    def buffer(self, shape, dtype, init=None):
        if isinstance(shape, ast.Attribute) and self.path(shape) in DTYPES:
            shape, dtype = dtype, shape
        dims = self.extent_list(shape)
        elem = self.dtype(dtype)
        ty = Type(elem, tuple(self.known_indices.get(v, "?") for v in dims), "buffer")
        buf = self.emit("kir.buffer", dims, ty)
        if init is not None:
            val = self.expr(init, elem)
            full = self.emit("kir.full", [val, *dims], Type(elem, ty.shape))
            self.emit(
                "kir.buffer_store",
                [buf, full],
                attrs={"layout": json.dumps("a" * len(dims))},
            )
        return buf

    def shape_op(
        self, name, first=None, second=None, *, shape=None, dtype=None, fill=None
    ):
        if name in ("reshape", "broadcast"):
            val = self.expr(first)
            dims = self.extent_list(shape or second)
            elem = val.ty.elem
        else:
            dims = self.extent_list(shape or first)
            elem = self.dtype(dtype)
            val = (
                self.literal(0, elem)
                if name == "zeros"
                else self.expr(fill or second, elem)
            )
            name = "full"
        return self.emit(
            "kir." + name,
            [val, *dims],
            Type(
                elem,
                tuple(self.known_indices.get(v, "?") for v in dims),
                "value" if dims else "tensor",
            ),
        )

    def transpose(self, value, axes=None):
        val = self.expr(value)
        order = (
            tuple(self.static(axes))
            if axes
            else tuple(reversed(range(len(val.ty.shape))))
        )
        return self.permute(val, order)

    def permute(self, val, order):
        order = tuple(axis + len(val.ty.shape) if axis < 0 else axis for axis in order)
        if sorted(order) != list(range(len(val.ty.shape))):
            raise ValueError("invalid transpose permutation")
        ty = Type(val.ty.elem, tuple(val.ty.shape[i] for i in order))
        return self.emit("kir.transpose", [val], ty, {"axes": axes(order)})

    def join(self, *values, axis):
        if len(values) == 1 and isinstance(values[0], ast.Tuple):
            values = values[0].elts
        vals = [self.expr(n) for n in values]
        d = self.static(axis)
        dims = list(vals[0].ty.shape)
        if d < 0:
            d += len(dims)
        if not 0 <= d < len(dims):
            raise ValueError("join axis out of range")
        sizes = [v.ty.shape[d] for v in vals]
        dims[d] = "?" if "?" in sizes else sum(sizes)
        return self.emit(
            "kir.join", vals, Type(vals[0].ty.elem, tuple(dims)), {"axis": integer(d)}
        )

    def scaled(
        self,
        lhs,
        lhs_scale,
        rhs,
        rhs_scale,
        *,
        lhs_format,
        rhs_format,
        lhs_group_size,
        rhs_group_size,
        reduce=None,
        batch=None,
        acc_dtype=None,
    ):
        if (
            reduce
            and self.static(reduce) != ((1, 0), (2, 1))
            or batch
            and self.static(batch) != ()
        ):
            raise ValueError("scaled contraction pairs group and inner axes")
        left, ls, right, rs = [self.expr(n) for n in (lhs, lhs_scale, rhs, rhs_scale)]
        group = self.static(lhs_group_size)
        if group != self.static(rhs_group_size):
            raise ValueError("scale groups differ")
        acc = self.dtype(acc_dtype) if acc_dtype else "f32"
        attrs = {
            "lhs_format": "!kir." + self.path(lhs_format),
            "rhs_format": "!kir." + self.path(rhs_format),
            "scale_format": "!kir.e8m0",
            "group_size": integer(group),
            "acc": acc,
        }
        return self.emit(
            "kir.tensor_scaled_contract",
            [left, ls, right, rs],
            Type(acc, (left.ty.shape[0], right.ty.shape[-1])),
            attrs,
        )

    def sparse(
        self,
        compressed,
        metadata,
        rhs,
        *,
        format,
        reduce=None,
        batch=None,
        acc_dtype=None,
    ):
        if (
            reduce
            and self.static(reduce) != ((1, 0),)
            or batch
            and self.static(batch) != ()
        ):
            raise ValueError("2:4 contraction compresses the left reduction axis")
        left, meta, right = [self.expr(n) for n in (compressed, metadata, rhs)]
        acc = self.dtype(acc_dtype) if acc_dtype else "f32"
        fmt = (
            self.path(format)
            if isinstance(format, ast.Attribute)
            else self.static(format)
        )
        return self.emit(
            "kir.sparse_contract",
            [left, meta, right],
            Type(acc, (left.ty.shape[0], right.ty.shape[1])),
            {"format": "!kir." + {"2:4": "sparse_2_4"}.get(fmt, fmt), "acc": acc},
        )

    def contract(
        self,
        name,
        left,
        right,
        *,
        axes=None,
        batch=None,
        acc=None,
        acc_dtype=None,
        init=None,
        transpose_lhs=None,
        transpose_rhs=None,
        allow_subnormal_ftz=None,
    ):
        from .builder import axes as axis_attr

        l, r = self.expr(left), self.expr(right)

        def transpose_last(v):
            n = len(v.ty.shape)
            return self.permute(v, [*range(n - 2), n - 1, n - 2])

        if transpose_lhs and self.static(transpose_lhs):
            l = transpose_last(l)
        if transpose_rhs and self.static(transpose_rhs):
            r = transpose_last(r)
        default_acc = "f64" if "f64" in (l.ty.elem, r.ty.elem) else "f32"
        acc = self.dtype(acc or acc_dtype) if acc or acc_dtype else default_acc
        if axes:
            a, b = self.static(axes)
        else:
            if min(len(l.ty.shape), len(r.ty.shape)) < 2:
                raise ValueError("matmul requires matrices")
            a, b = (len(l.ty.shape) - 1,), (len(r.ty.shape) - 2,)
        if batch:
            x, y = self.static(batch)
        elif name == "matmul":
            x, y = tuple(range(len(l.ty.shape) - 2)), tuple(range(len(r.ty.shape) - 2))
        else:
            x, y = (), ()
        dims = tuple(l.ty.shape[i] for i in x)
        dims += tuple(d for i, d in enumerate(l.ty.shape) if i not in (*a, *x))
        dims += tuple(d for i, d in enumerate(r.ty.shape) if i not in (*b, *y))
        attrs = {
            k: axis_attr(v)
            for k, v in zip(
                ("axes_lhs", "axes_rhs", "batch_lhs", "batch_rhs"), (a, b, x, y)
            )
        }
        attrs["acc"] = acc
        if allow_subnormal_ftz is not None:
            value = self.static(allow_subnormal_ftz)
            if type(value) is not bool:
                raise ValueError("allow_subnormal_ftz requires bool")
            attrs['"denormal-fp-math"'] = json.dumps(
                "preserve-sign" if value else "ieee"
            )
        operands = [l, r]
        if init is not None:
            operands.append(self.expr(init, acc))
        return self.emit("kir.tensor_contract", operands, Type(acc, dims), attrs)

    def callback(self, fn, args):
        helper = self.symbols.get(fn)
        if helper is not None:
            return self.inline(helper, args, {})
        return self.map(ALIASES.get(fn, fn), args)

    def segmented(
        self,
        name,
        source,
        *,
        axis,
        summarize,
        combine,
        identity,
        operands=None,
        initial=None,
        initial_state=None,
        apply=None,
        emit=None,
    ):
        if initial and initial_state:
            raise ValueError("multiple initial states")
        initial = initial or initial_state
        d = self.static(axis)
        src = [
            self.expr(x)
            for x in (source.elts if isinstance(source, ast.Tuple) else [source])
        ]
        caps = [self.expr(x) for x in operands.elts] if operands else []
        if d < 0:
            d += len(src[0].ty.shape)
        if any(not 0 <= d < len(v.ty.shape) for v in src):
            raise ValueError("region axis out of range")
        ident = self.expr(identity)
        sliced = []
        for v in src:
            dims = list(v.ty.shape)
            dims[d] = "?"
            sliced.append(Type(v.ty.elem, tuple(dims)))

        def region(func, types):
            callback = self.path(func)
            return self.region(types, lambda *vs: [self.callback(callback, list(vs))])

        summary, (summarized,) = region(summarize, [*sliced, *[v.ty for v in caps]])
        if (ident.ty.kind == "tensor" and not ident.ty.shape and
                summarized == Type(ident.ty.elem)):
            # Reducing the only axis yields a scalar. An empty batch shape
            # passed to full/zeros supplies the corresponding rank-zero tensor.
            ident = self.emit("kir.slice", [ident], summarized, {"layout": json.dumps("")})
        regions = [
            summary,
            region(combine, [ident.ty, ident.ty])[0],
        ]
        args = [*src, *caps, ident]
        out = ident.ty
        if name == "region_scan":
            state = self.expr(initial)
            args.append(state)
            regions.append(region(apply, [ident.ty, state.ty])[0])
            block, (t,) = region(emit, [*sliced, state.ty, *[v.ty for v in caps]])
            regions.append(block)
            dims = list(t.shape)
            dims[d] = src[0].ty.shape[d]
            out = Type(
                "", kind="tuple", fields=((0, Type(t.elem, tuple(dims))), (1, state.ty))
            )
        elif initial or apply or emit:
            raise ValueError("scan callbacks supplied to fold")
        return self.emit(
            "kir." + name,
            args,
            out,
            {"axis": integer(d), "sources": integer(len(src))},
            regions,
        )

    def reduction(
        self,
        name,
        value,
        *,
        axis,
        acc=None,
        acc_dtype=None,
        combine=None,
        init=None,
        identity=None,
        inclusive=None,
        reverse=None,
    ):
        source = self.expr(value)
        d = self.static(axis)
        if d < 0:
            d += len(source.ty.shape)
        prefix = name in ("scan", "cumsum", "cummax")
        opname = name.split(".")[-1]
        custom = name in ("reduce", "scan")
        if not custom and (combine or init or identity):
            raise ValueError(
                "a named reduction already defines its combine and identity"
            )
        if not prefix and (inclusive or reverse):
            raise ValueError("inclusive and reverse apply to scans")
        if acc or acc_dtype:
            source = self.map("cast", [source], self.dtype(acc or acc_dtype))
        elif opname in ("sum", "cumsum"):
            widen = {
                "i8": "i32",
                "i16": "i32",
                "ui8": "ui32",
                "ui16": "ui32",
                "f16": "f32",
                "bf16": "f32",
                "f8E4M3FN": "f32",
                "f8E5M2": "f32",
            }
            if source.ty.elem in widen:
                source = self.map("cast", [source], widen[source.ty.elem])
        elem = source.ty.elem
        if custom:
            if combine is None or not (init or identity) or init and identity:
                raise ValueError("custom reduction requires one identity and a combine")
            ident = self.expr(init or identity, elem)
            fn = self.path(combine)
        else:
            op = {
                "sum": "add",
                "cumsum": "add",
                "max": "maximum",
                "cummax": "maximum",
                "min": "minimum",
                "all": "logical_and",
                "any": "logical_or",
            }[opname]
            if elem == "f8E4M3FN":
                low, high = -448, 448
            elif elem.startswith(("f", "bf")):
                low, high = -math.inf, math.inf
            else:
                signed = not (elem.startswith("ui") or elem == "i1")
                bits = 64 if elem == "index" else int(elem.lstrip("ui"))
                low, high = -(1 << (bits - 1)) if signed else 0, (
                    1 << (bits - int(signed))
                ) - 1
            zero = {
                "add": 0,
                "maximum": low,
                "minimum": high,
                "logical_and": True,
                "logical_or": False,
            }[op]
            ident = self.literal(zero, elem)
            fn = op
        if name.startswith("arg_reduce."):
            return self.arg_reduce(source, d, ident, fn)
        args = [source, ident]
        attrs = {"axis": integer(d)}
        if prefix:
            attrs.update(
                inclusive=str(self.static(inclusive) if inclusive else True).lower(),
                reverse=str(self.static(reverse) if reverse else False).lower(),
            )
        def combine_values(a, b):
            result = self.callback(fn, [a, b])
            if name in ("max", "min") and elem.startswith(("f", "bf")):
                # A hardware maximum may synthesize a canonical NaN. Forward
                # the first NaN operand when reducing in logical order.
                result = self.map("select", [self.map("isnan", [b]), b, result])
                result = self.map("select", [self.map("isnan", [a]), a, result])
            return [result]

        block, _ = self.region([ident.ty, ident.ty], combine_values)
        out = self.reduced_type(source.ty, d, prefix)
        return self.emit(
            "kir.scan" if prefix else "kir.reduce", args, out, attrs, [block]
        )

    def reduced_type(self, ty, d, prefix=False):
        if ty.kind in ("record", "tuple"):
            return Type(
                "",
                kind=ty.kind,
                fields=tuple(
                    (k, self.reduced_type(t, d, prefix)) for k, t in ty.fields
                ),
            )
        if not 0 <= d < len(ty.shape):
            raise ValueError("reduction axis out of range")
        return ty if prefix else Type(ty.elem, ty.shape[:d] + ty.shape[d + 1 :])

    def arg_reduce(self, src, d, identity, fn):
        # Explicit value/index state. Ties choose the lowest logical position.
        indices = self.emit(
            "kir.axis_indices", [src], Type("index", src.ty.shape), {"axis": integer(d)}
        )
        pair = self.pack(enumerate((src, indices)))
        init = self.pack(enumerate((identity, self.literal((1 << 63) - 1))))

        def choose(a, b):
            av, ai = self.field(a, 0), self.field(a, 1)
            bv, bi = self.field(b, 0), self.field(b, 1)
            better = self.map("gt" if fn == "maximum" else "lt", [av, bv])
            tie = self.map(
                "bit_and", [self.map("eq", [av, bv]), self.map("le", [ai, bi])]
            )
            use_a = self.map("bit_or", [better, tie])
            if av.ty.elem.startswith(("f", "bf")):
                an, bn = self.map("isnan", [av]), self.map("isnan", [bv])
                first_nan = self.map(
                    "select", [bn, self.map("le", [ai, bi]), self.literal(True)]
                )
                use_a = self.map("select", [an, first_nan, use_a])
            return [
                self.pack(
                    enumerate(
                        self.map("select", [use_a, l, r])
                        for l, r in ((av, bv), (ai, bi))
                    )
                )
            ]

        block, _ = self.region([init.ty, init.ty], choose)
        return self.emit(
            "kir.reduce",
            [pair, init],
            self.reduced_type(pair.ty, d),
            {"axis": integer(d)},
            [block],
        )

    def keyed(
        self,
        name,
        first,
        second=None,
        third=None,
        *,
        size=None,
        bins=None,
        valid=None,
        combine=None,
        init=None,
        identity=None,
    ):
        scatter = name == "scatter_reduce"
        base = self.expr(first)
        keys = self.expr(second) if scatter else base
        vals = (
            self.expr(third if scatter else second)
            if (scatter or second is not None)
            else self.literal(1, "i32")
        )
        mask = self.expr(valid) if valid else self.literal(True)
        init = (
            self.expr(init or identity, vals.ty.elem)
            if init or identity
            else self.literal(0, vals.ty.elem)
        )
        fn = self.path(combine) if combine else "add"
        block, _ = self.region([init.ty] * 2, lambda a, b: [self.callback(fn, [a, b])])
        args = (
            [base, keys, mask, vals, init]
            if scatter
            else [keys, vals, self.expr(size or bins, "index"), mask, init]
        )
        return self.emit(
            "kir.scatter_reduce" if scatter else "kir.reduce_by_key",
            args,
            None if scatter else Type(init.ty.elem, ("?",)),
            {"axis": integer(0)},
            [block],
        )

    def indirect(self, name, view, indices, *rest, valid=None, fill=None, value=None):
        if name == "gather" and rest:
            if len(rest) != 2 or valid or fill:
                raise ValueError("gather requires indices, valid and fill")
            valid, fill = rest
        elif name == "scatter_unique" and rest:
            if value or len(rest) != 1:
                raise ValueError("scatter_unique requires indices, value and valid")
            (value,) = rest
        base, key, mask = self.expr(view), self.expr(indices), self.expr(valid)
        dims = self.index_shape(base, key)
        val = self.expr(fill if name == "gather" else value, base.ty.elem)
        return self.emit(
            "kir." + name,
            [base, key, mask, val],
            Type(base.ty.elem, dims) if name == "gather" else None,
        )

    def index_shape(self, base, key):
        coordinates = (
            [t for _, t in key.ty.fields] if key.ty.kind == "tuple" else [key.ty]
        )
        if len(coordinates) != len(base.ty.shape):
            raise ValueError("each source axis requires an index")
        return broadcast(coordinates, "index").shape

    def atomic(self, name, view, indices, *values, ordering=None, order=None, op=None):
        if ordering and order:
            raise ValueError("multiple atomic orderings")
        ordering = ordering or order
        base, key = self.expr(view), self.expr(indices)
        attrs = {
            "ordering": json.dumps(self.static(ordering) if ordering else "relaxed")
        }
        if op:
            attrs["mode"] = json.dumps(self.static(op))
        dims = self.index_shape(base, key)
        ty = Type(base.ty.elem, dims)
        if name not in (
            "atomic.load",
            "atomic.store",
            "atomic.compare_exchange",
            "atomic.rmw",
        ):
            raise ValueError(f"unknown atomic operation {name}")
        if name.endswith("compare_exchange"):
            ty = Type(
                "",
                kind="record",
                fields=(("old_value", ty), ("success", Type("i1", dims))),
            )
        return self.emit(
            "kir." + name,
            [base, key, *[self.expr(n, base.ty.elem) for n in values]],
            None if name.endswith("store") else ty,
            attrs,
        )

    def random(self, name, seed, counter, dtype=None):
        if dtype and (name != "uniform" or self.dtype(dtype) != "f32"):
            raise ValueError("uniform produces f32 samples")
        s, c = self.expr(seed, "ui64"), self.expr(counter, "ui64")
        return self.emit(
            "kir." + ("philox_uniform" if name == "uniform" else name),
            [s, c],
            Type("f32" if name == "uniform" else "ui32", c.ty.shape),
        )
