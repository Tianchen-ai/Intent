"""Composition regressions across lexical regions, scalar types and logical ranks."""

from itertools import permutations
from textwrap import indent

import pytest
import intentdsl as I
from compilerinfra import Compiler
from intentdsl.unified.types import DTYPES, SCALARS
from conftest import resolve_compiler_library


@pytest.fixture(scope="module")
def cc():
    with Compiler(resolve_compiler_library()) as compiler:
        yield compiler


def verify(cc, kernel):
    return cc.compile(
        I.canonical_ir(kernel), exit="triton", through="kir@canonical", text=True
    ).decode()


BIAS = 0.25


@I.fn
def offset(x):
    return x + BIAS


@pytest.mark.parametrize(
    "order", tuple(permutations(("parallel", "ordered", "while", "if"))), ids=lambda v: "-".join(v)
)
def test_control_nesting(cc, order):
    # The parallel IV owns the only output row. Ordered and while regions
    # may revisit that row; neither carries a value across parallel owners.
    body = "out[p,:] = offset(x[p,:])"
    for kind in reversed(order):
        if kind == "if":
            body = "if enabled:\n" + indent(body, "    ") + "\nelse:\n    marker = offset(I.f32(0))"
        elif kind == "while":
            body = "w = I.index(0)\nwhile w < steps:\n" + indent(body + "\nw = w + 1", "    ")
        else:
            header = (
                "for p in I.parallel(x.dim(0)):"
                if kind == "parallel"
                else "for j in I.ordered(steps):"
            )
            body = header + "\n" + indent(body, "    ")
    source = (
        '@I.kernel\ndef nest(x:I.In[I.f32,("B","N")],out:I.Out[I.f32,("B","N")],steps:I.index,enabled:I.bool):\n'
        + indent(body, "    ")
    )
    text = verify(cc, I.Definition("nest", source.encode(), (("offset", offset),)))
    spelling = {
        "parallel": "kir.forall",
        "ordered": "scf.for",
        "while": "scf.while",
        "if": "scf.if",
    }
    positions = [text.index(spelling[kind]) for kind in order]
    assert positions == sorted(positions)


@I.kernel
def carries(x: I.In[I.f32, ("B", "N")], out: I.Out[I.f32, ("B", "N")], steps: I.index):
    for b in I.parallel(x.dim(0)):
        row = offset(x[b, :])
        a = I.f32(0)
        tensor = row
        pair = (a, row)
        state = I.record(weight=a, items=row)
        for i in I.ordered(steps):
            j = I.index(0)
            while j < i:
                if a > 0:
                    a = a + 1
                    tensor = offset(tensor)
                    pair = (pair[0] + 1, pair[1] * 2)
                    state = I.record(weight=offset(state.weight), items=state.items + row)
                else:
                    a = offset(a)
                    tensor = tensor * 2
                    pair = (offset(pair[0]), offset(pair[1]))
                    state = I.record(weight=a, items=tensor)
                j = j + 1
        out[b, :] = tensor + pair[1] + state.items + a + pair[0] + state.weight


def test_heterogeneous_carries(cc):
    text = verify(cc, carries)
    for line in text.splitlines():
        if "scf.while" in line or "scf.for " in line:
            assert "!kir.record" in line and "tuple<" in line and "tensor<?xf32>" in line


@I.fn
def plus(a, b):
    # A captured neutral value exercises nested helper lookup without changing addition.
    return a + b + (BIAS - BIAS)


@I.fn
def summarize(part):
    return I.reduce(part, axis=0, init=I.f32(0), combine=plus)


@I.fn
def emit(part, incoming):
    return plus(I.scan(part, axis=0, init=I.f32(0), combine=plus), incoming)


@I.kernel
def callbacks(x: I.In[I.f32, ("N",)], y: I.Out[I.f32, ("N",)]):
    zero = plus(I.f32(0), I.f32(0))
    total = I.region_fold(x[:], axis=0, identity=zero, summarize=summarize, combine=plus)
    seq, final = I.region_scan(
        x[:],
        axis=0,
        identity=zero,
        initial=total,
        summarize=summarize,
        combine=plus,
        apply=plus,
        emit=emit,
    )
    y[:] = seq + final


def test_helpers_in_callbacks(cc):
    ir = verify(cc, callbacks)
    for name in ("region_fold", "region_scan", "reduce", "scan"):
        assert '"kir.' + name + '"' in ir


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rank", range(4))
def test_elementwise_broadcast_and_buffer(cc, dtype, rank):
    # Rank zero is a ranked tensor. Higher ranks take a strided slice and
    # broadcast a scalar, vector or matrix over a missing leading dimension.
    extents = ("A", "B", "C")[:rank]
    xs = repr(extents or (1,))
    ys = repr(extents[1:] or (1,))
    slice_spec = ",".join(["lo:hi:step"] + [":"] * (rank - 1))
    load = f"x[{slice_spec}]" if rank else f"I.full((),x[0],dtype=I.{dtype})"
    rhs = "y[" + ",".join([":"] * (rank - 1)) + "]" if rank > 1 else "y[0]"
    lines = [f"left = {load}", f"right = {rhs}"]
    if rank:
        lines += [
            "last = left.dim(-1)",
            "scratch = I.buffer(left.shape,dtype=I." + dtype + ")",
            "scratch[:] = left",
            "left = scratch[:]",
        ]
    else:
        lines += [
            f"scratch = I.buffer((),dtype=I.{dtype})",
            "scratch[()] = right",
            "right = scratch[()]",
        ]
    if rank:
        lines.append("tail = left[" + ":," * (rank - 1) + "-1]")
    flags = set()
    for op, (arity, family) in SCALARS.items():
        fp = dtype.startswith(("f", "bf"))
        if (
            family in ("Float", "Test")
            and not fp
            or family == "Bool"
            and dtype != "bool"
            or family == "Integer"
            and fp
            or op == "bitcast"
            and dtype == "index"
        ):
            continue
        args = ["left"] + ["right"] * (arity - 1)
        if family == "Select":
            args = ["left==right", "left", "right"]
        elif family == "Mask":
            args = ["left", "left==right", "right"]
        elif family == "Cast":
            same_width = {
                "f16": "u16",
                "bf16": "u16",
                "f32": "u32",
                "f64": "u64",
                "f8e4m3fn": "u8",
                "f8e5m2": "u8",
            }
            target = same_width.get(dtype, dtype) if op == "bitcast" else "f32"
            args.append(f"I.{target}")
        lines.append(f"v_{op} = I.{op}({','.join(args)})")
        flags.add(op)
    lines.append("out[" + slice_spec + "] = v_add" if rank else "out[0] = v_add")
    source = (
        f"@I.kernel\ndef maps(x:I.In[I.{dtype},{xs}], y:I.In[I.{dtype},{ys}],out:I.Out[I.{dtype},{xs}],lo:I.index,hi:I.index,step:I.index):\n"
        + indent("\n".join(lines), "    ")
    )
    ir = verify(cc, I.Definition("maps", source.encode()))
    assert all(f'opcode = "{name}"' in ir for name in flags)
    assert '"kir.buffer_load"' in ir
