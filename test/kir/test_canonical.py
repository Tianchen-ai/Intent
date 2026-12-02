"""Execute the normative Markdown and pass each member through the native KIR boundary."""

import importlib.metadata
import importlib.util
from pathlib import Path

import pytest
import intentdsl as I
from compilerinfra.spec import SpecVerificationError, extract_spec_blocks, verify_markdown_spec
from compilerinfra import Compiler
from conftest import resolve_compiler_library

ROOT = Path(__file__).resolve().parents[2]


def load_source(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def compiler():
    with Compiler(resolve_compiler_library()) as cc:
        yield cc


def verify(cc, kernel, **constexpr):
    return cc.compile(
        I.canonical_ir(kernel, **constexpr),
        exit="triton",
        through="kir@canonical",
        text=True,
    ).decode()


def test_checkout_version_with_foreign_distribution(tmp_path, monkeypatch):
    from types import SimpleNamespace

    package = tmp_path / "frontend" / "python" / "intentdsl"
    package.mkdir(parents=True)
    monkeypatch.setattr(I, "__file__", str(package / "__init__.py"))
    (tmp_path / "pyproject.toml").write_text(
        '[tool.scikit-build.metadata.version]\nversion = "3.2.1"\n'
    )
    dist = SimpleNamespace(version="0.1.dev186", locate_file=lambda name: tmp_path / name)
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: dist)
    assert I._package_version() == "3.2.1"
    dist.locate_file = lambda name: package
    assert I._package_version() == dist.version


def test_kir_design(tmp_path, compiler):
    path = ROOT / "doc/design/kir.md"
    options = dict(exit_name="triton", through="kir@canonical", section="五个作者程序")
    report = verify_markdown_spec(path, compiler, **options)
    blocks = extract_spec_blocks(path, section=options["section"])
    assert report["verified_count"] == len(blocks) == 6
    host, = extract_spec_blocks(path, fence="intent-program", section=options["section"])
    author = tmp_path / "spec_examples.py"
    author.write_text("\n".join(b.code for b in [*blocks, host]))
    module = load_source(author)
    seen = {name: verify(compiler, kernel) for name, kernel in vars(module).items()
            if isinstance(kernel, I.Definition)}
    import numpy as np
    members = I.canonical_ir(module.histogram, np.empty(13, dtype=np.float32), bins=5, span=4)
    assert len(members) == 2
    for member in members:
        compiler.compile(member, exit="triton", through="kir@canonical")
    assert set(seen) == {
        "softmax",
        "rms",
        "projection",
        "ordered_prefix",
        "count_parts",
        "merge_parts",
    }
    assert all(
        s in seen["projection"]
        for s in ("kir.tensor_contract", 'opcode = "maximum"', 'opcode = "add"')
    )
    assert "scf.for" in seen["ordered_prefix"]
    assert "kir.reduce_by_key" in seen["count_parts"]
    assert [s[1].name for s in module.histogram.steps if s[0] == "call"] == [
        "count_parts",
        "merge_parts",
    ]

    assert '"exp"' in seen["softmax"] and '"kir.reduce"' in seen["softmax"]
    assert '"rsqrt"' in seen["rms"] and '"kir.reduce"' in seen["rms"]
    assert '"kir.reduce"' in seen["merge_parts"]


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_manual_examples(compiler, lang):
    report = verify_markdown_spec(ROOT / f"doc/manual.{lang}.md", compiler,
                                  exit_name="triton", through="kir@canonical")
    assert report["verified_count"] > 0


def test_markdown_error_location(compiler, tmp_path):
    path = tmp_path / "invalid.md"
    path.write_text("# Example\n\n```python\n@I.kernel\ndef bad(x: I.In[I.i32, ('N',)], y: I.Out[I.i32, ('N',)]):\n    y[:] = I.sqrt(x[:])\n```\n")
    with pytest.raises(SpecVerificationError) as exc:
        verify_markdown_spec(path, compiler, exit_name="triton", through="kir@canonical")
    assert exc.value.path == path and exc.value.line == 6


@pytest.mark.parametrize(
    ("path", "name", "ops"),
    [
        (
            "attention/region_attention",
            "flash_attention",
            ("region_fold", "tensor_contract", "pack", "reduce"),
        ),
        ("recurrences/chunk_state", "chunk_state", ("forall", "tensor_contract")),
        (
            "indexing/insertion_top_k",
            "insertion_top_k",
            ("buffer", "buffer_store", "scf.for", "scf.if"),
        ),
        (
            "indexing/route_alignment",
            "align_routes",
            ("reduce_by_key", "scan", "scf.if", "scf.for"),
        ),
    ],
)
def test_orthogonal_programs(compiler, path, name, ops):
    kernel = getattr(load_source(ROOT / "examples" / (path + ".py")), name)
    ir = verify(compiler, kernel)
    assert all(op in ir for op in ops)


@I.fn
def transition(part):
    return I.sum(part, axis=0)


@I.fn
def add_states(left, right):
    return left + right


@I.fn
def emit_prefix(part, incoming):
    return I.cumsum(part, axis=0) + incoming


@I.kernel
def prefixes(
    x: I.In[I.f32, ("N",)], y: I.Out[I.f32, ("N",)], total: I.Out[I.f32, (1,)]
):
    seq, final = I.region_scan(
        x[:],
        axis=0,
        summarize=transition,
        combine=add_states,
        identity=I.f32(0),
        initial_state=I.f32(0),
        apply=add_states,
        emit=emit_prefix,
    )
    y[:] = seq
    total[0] = final


@I.kernel
def search(x: I.In[I.f32, ("N",)], y: I.Out[I.index, (1,)]):
    position = I.index(0)
    while position < x.dim(0) and x[position] < 0:
        position = position + 1
    y[0] = position


@I.kernel
def argmax(x: I.In[I.f32, ("N",)], y: I.Out[I.index, (1,)]):
    value, pos = I.arg_reduce.max(x[:], axis=0)
    y[0] = pos


def test_nested_control_and_scan(compiler):
    assert "kir.region_scan" in verify(compiler, prefixes)
    guarded = verify(compiler, search)
    assert (
        guarded.index("scf.while")
        < guarded.index("scf.if")
        < guarded.index("kir.view_load")
    )
    assert "kir.axis_indices" in verify(compiler, argmax)


def test_native_rejects_bad_result_and_effect(compiler):
    ir = I.canonical_ir(prefixes)
    # Add a registered impure op to the summarize region without changing any signatures.
    nested = ir.index(b'"kir.reduce"')
    start = ir.rindex(b"\n", 0, nested) + 1
    impure = (
        ir[:start]
        + b'%one = "kir.constant"() {value = true} : () -> i1\n"kir.require"(%one) : (i1) -> ()\n'
        + ir[start:]
    )
    with pytest.raises(ValueError, match="callback must be pure"):
        compiler.compile(impure, exit="triton", through="kir@canonical")
    bad = ir.replace(b'opcode = "add"', b'opcode = "missing"')
    with pytest.raises(ValueError, match="unknown scalar operator"):
        compiler.compile(bad, exit="triton", through="kir@canonical")


class Mode(I.Enum):
    LOG = "log"
    PASS = "pass"


GAIN = 2.0


@I.fn
def weight(x, *, scale=GAIN):
    return x * scale


@I.kernel
def chosen(
    x: I.In[I.f32, ("N",)], y: I.Out[I.f32, ("N",)], mode: I.Constexpr[Mode] = Mode.LOG
):
    if mode == Mode.LOG:
        y[:] = I.log2(weight(x[:], scale=I.f32(GAIN)))
    else:
        y[:] = x[:]


def test_constexpr_helper(compiler):
    ir = verify(compiler, chosen)
    assert 'opcode = "log2"' in ir
    with pytest.raises(ValueError, match="member"):
        verify(compiler, chosen, mode=1)


@I.kernel
def formats(
    a: I.In[I.u8, ("M", "G", 16)],
    sa: I.In[I.u8, ("M", "G")],
    b: I.In[I.f8e4m3fn, ("G", 32, "N")],
    sb: I.In[I.u8, ("N", "G")],
    out: I.Out[I.f32, ("M", "N")],
):
    out[:, :] = I.scaled_contract(
        a[:, :, :],
        sa[:, :],
        b[:, :, :],
        sb[:, :],
        lhs_format=I.e2m1,
        rhs_format=I.e4m3,
        lhs_group_size=32,
        rhs_group_size=32,
    )


@I.kernel
def sparse(
    a: I.In[I.f16, ("M", 16)],
    first: I.In[I.index, ("M", 8)],
    second: I.In[I.index, ("M", 8)],
    b: I.In[I.f16, (32, "N")],
    out: I.Out[I.f32, ("M", "N")],
):
    pos = I.record(first=first[:, :], second=second[:, :])
    out[:, :] = I.sparse_contract(
        a[:, :], pos, b[:, :], format=I.sparse_2_4, acc_dtype=I.f32
    )


@I.fn
def unpack_int4(packed):
    low = I.cast(packed & 15, I.i8) - 8
    high = I.cast(packed >> 4, I.i8) - 8
    pairs = I.join(low[:, None], high[:, None], axis=1)
    return I.reshape(pairs, (1, 2 * packed.dim(0)))


@I.kernel
def grouped_dot(
    packed: I.In[I.u8, ("G", "P")],
    scale: I.In[I.f32, ("G",)],
    x: I.In[I.f32, ("G", "K", "N")],
    out: I.Out[I.f32, ("G", "N")],
):
    I.require(x.dim(1) == 2 * packed.dim(1))
    for g in I.parallel(x.dim(0)):
        panel = x[g, :, :]
        peak = I.max(I.abs(panel), axis=0)
        step = I.select(peak > 0, peak / 127, I.f32(1))
        quantized_panel = I.cast(I.rint(panel / step), I.i8)
        dot = I.matmul(unpack_int4(packed[g, :]), quantized_panel, acc=I.i32)
        out[g, :] = I.cast(I.sum(dot, axis=0), I.f32) * step * scale[g]


def test_storage_schemas(compiler):
    assert "!kir.e8m0" in verify(compiler, formats)
    assert "!kir.sparse_2_4" in verify(compiler, sparse)
    from intentdsl.unified.frontend import root_ir

    e5 = formats.source.replace(b"f8e4m3fn", b"f8e5m2").replace(b"I.e4m3", b"I.e5m2")
    ir = compiler.compile(
        root_ir(e5), exit="triton", through="kir@canonical", text=True
    )
    assert b"!kir.e5m2" in ir
    with pytest.raises(ValueError, match="incorrect carrier"):
        compiler.compile(
            root_ir(e5.replace(b"f8e5m2", b"f8e4m3fn")),
            exit="triton",
            through="kir@canonical",
        )
    ir = verify(compiler, grouped_dot)
    for item in (
        'opcode = "bit_and"',
        'opcode = "shr"',
        "kir.reshape",
        "kir.reduce",
        "kir.tensor_contract",
    ):
        assert item in ir


@I.kernel
def copy_part(src: I.In[I.f64, ("N",)], dst: I.Out[I.f64, ("N",)]):
    dst[:] = src[:]


@I.program
def sliced_program(x):
    temp = I.workspace(I.f64, (x.dim(0),))
    I.fill(temp, 0.0)
    for p in I.static_range(2):
        copy_part(x[p::2], temp[p::2])
    return I.saved(temp)


def test_host_view_binding(compiler):
    import numpy as np
    from intentdsl.composition import ProgramKernel

    x = np.arange(9, dtype=np.float64)
    prog = ProgramKernel(compiler, sliced_program, "weft")
    steps, saved = prog.bind(x)
    assert sliced_program.saved == ("temp",)
    assert len(steps) == 3
    for part in range(2):
        member = steps[part + 1][1]
        np.testing.assert_array_equal(member.inputs[0], x[part::2])
        assert np.shares_memory(member.outputs[0], saved)
        assert member.outputs[0].strides == x[part::2].strides


@I.program
def saved_program(x: I.In[I.f32, ("N",)]):
    out = I.output(I.f32, (x.dim(0),))
    tmp = I.workspace(I.f32, (x.dim(0),))
    I.fill(out, 1.0)
    I.fill(tmp, 3.0)
    return out, I.saved(tmp)


def test_export_saved_autograd(compiler):
    torch = pytest.importorskip("torch")
    from intentdsl.composition import ProgramKernel

    prog = ProgramKernel(compiler, saved_program, "weft")

    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(output[1])
        ctx.mark_non_differentiable(output[1])

    def backward(ctx, grad, unused):
        (saved,) = ctx.saved_tensors
        assert torch.equal(saved, torch.full_like(grad, 3.0))
        return grad * 0

    prog.register_autograd(backward, setup_context=setup_context)
    x = torch.randn(5, requires_grad=True)
    out, saved = prog(x)
    out.sum().backward()
    assert not saved.requires_grad
    assert torch.equal(x.grad, torch.zeros_like(x))


def test_scalar_catalog_and_dtypes(compiler):
    from intentdsl.unified.frontend import root_ir
    from intentdsl.unified.types import DTYPES, SCALARS

    assert {
        "log2",
        "bitcast",
        "maximum_num",
        "lgamma",
        "ctz",
        "isfinite",
    } <= SCALARS.keys()
    for name, (arity, kind) in SCALARS.items():
        dtype = {"Integer": "i32", "Bool": "bool"}.get(kind, "f32")
        out = "bool" if kind in ("Compare", "Test") else dtype
        args = ["x"] * arity
        if name == "select":
            args[0] = "pred"
        elif name == "mask":
            args[1] = "pred"
        elif name in ("cast", "bitcast"):
            args.append("I.i32")
            out = "i32"
        src = f"@I.kernel\ndef f(x:I.{dtype},pred:I.bool,y:I.Out[I.{out},(1,)]):\n    y[0] = I.{name}({','.join(args)})\n"
        compiler.compile(root_ir(src.encode()), exit="triton", through="kir@canonical")
    for dtype in DTYPES:
        src = f"@I.kernel\ndef f(x:I.{dtype}, y:I.Out[I.{dtype},(1,)]):\n    y[0] = x\n"
        compiler.compile(root_ir(src.encode()), exit="triton", through="kir@canonical")


@I.kernel
def updates(
    x: I.InOut[I.i32, ("N",)],
    keys: I.In[I.index, ("K",)],
    out: I.Out[I.i32, ("K",)],
    seed: I.u64,
):
    k = keys[:]
    valid = (k >= 0) & (k < x.dim(0))
    filled = I.gather(x, k, valid, I.i32(-1))
    I.scatter_reduce(x, k, filled, valid=valid, combine=I.add, init=I.i32(0))
    for i in I.parallel(keys.dim(0)):
        address = keys[i]
        if (address >= 0) & (address < x.dim(0)):
            old = I.atomic.load(x, address, order="acquire")
            won = I.atomic.compare_exchange(x, address, old, I.i32(3), order="acq_rel")
            if won.success:
                I.atomic.rmw(x, address, I.i32(1), op="add")
            I.atomic.store(x, address, old, order="release")
    bits = I.random_bits(seed, I.cast(k, I.u64))
    out[:] = I.bitcast(bits, I.i32)


def test_effects_and_philox(compiler):
    ir = verify(compiler, updates)
    for op in (
        "atomic.load",
        "atomic.store",
        "atomic.compare_exchange",
        "atomic.rmw",
        "gather",
        "scatter_reduce",
        "random_bits",
    ):
        assert "kir." + op in ir


def test_raw_module_entry_and_legacy_separation(compiler):
    from intentdsl.unified.frontend import root_ir

    source = b"""import intentdsl as I
GAIN = 2.5
@I.fn
def gain(x, *, alpha=GAIN):
    return x * alpha
@I.kernel
def f(x:I.In[I.f32,("N",)], out:I.Out[I.f32,("N",)]):
    out[:] = gain(x[:])
"""
    text = compiler.compile(
        root_ir(source), exit="weft", through="kir@canonical", text=True
    )
    assert b'kir.normalization = "online-eligible"' in text
    assert b'kir.fp_contract = "on"' in text and b'kir.bf16_dot = "native"' in text
    assert b"kir.strict_numerics" not in text and b"ci.semantics" not in text
    strict = root_ir(source.replace(b"@I.kernel", b"@I.kernel(fast_math=False)"))
    text = compiler.compile(strict, exit="weft", through="kir@canonical", text=True)
    assert (
        b'kir.normalization = "source"' in text and b'kir.fp_contract = "off"' in text
    )
    assert b"kir.strict_numerics" in text and b'kir.bf16_dot = "fp32-product"' in text
    relaxed = root_ir(
        source.replace(b"@I.kernel", b'@I.kernel(numerics="relaxed_normalization")')
    )
    compiler.compile(relaxed, exit="weft", through="kir@canonical")
    with compiler.derive(
        {"exits": {"triton": {"options": {"fpmath_mode": "strict"}}}}
    ) as strict_compiler:
        text = strict_compiler.compile(
            root_ir(source), exit="triton", through="kir@canonical", text=True
        )
    assert b"kir.strict_numerics" in text and b'kir.normalization = "source"' in text


@I.kernel
def ssa_attention(
    q: I.In[I.f32, ("Q", "D")],
    k: I.In[I.f32, ("K", "D")],
    v: I.In[I.f32, ("K", "V")],
    output: I.Out[I.f32, ("Q", "V")],
    lse: I.Out[I.f32, ("Q",)],
    scale: I.f32,
    return_lse: I.Constexpr[bool] = False,
):
    scores = I.matmul(q[:, :], k[:, :], transpose_rhs=True, acc=I.f32) * scale
    maximum = I.max(scores, axis=1)
    weights = I.exp(scores - maximum[:, None], approximate=True, flush_to_zero=True)
    mass = I.sum(weights, axis=1)
    probs = I.fdiv(weights, mass[:, None], approximate=True, flush_to_zero=False)
    output[:, :] = I.matmul(probs, v[:, :], acc=I.f32)
    if return_lse:
        lse[:] = I.log(mass, approximate=False) + maximum


def test_ssa_attention_math_and_constexpr(compiler):
    for enabled in (False, True):
        ir = verify(compiler, ssa_attention, return_lse=enabled)
        assert ir.count('"kir.view_store"') == 1 + enabled
        assert ir.count('"kir.tensor_contract"') == 2
        exp = next(line for line in ir.splitlines() if 'opcode = "exp"' in line)
        div = next(line for line in ir.splitlines() if 'opcode = "fdiv"' in line)
        assert "fastmath<afn>" in exp and '"preserve-sign"' in exp
        assert "fastmath<arcp>" in div and '"ieee"' in div
        assert ('opcode = "log"' in ir) == enabled


def test_math_modifiers_are_typed(compiler):
    from intentdsl.unified.frontend import root_ir

    src = b"@I.kernel\ndef f(x:I.f32,out:I.Out[I.f32,(1,)]):\n    out[0]=I.log2(x,approximate=True,flush_to_zero=False)"
    for op in (b"log2", b"exp2", b"sqrt", b"rsqrt", b"tanh"):
        ir = root_ir(src.replace(b"log2", op))
        compiler.compile(ir, exit="triton", through="kir@canonical")
    with pytest.raises(ValueError, match="boolean literal"):
        root_ir(src.replace(b"approximate=True", b"approximate=1"))
    with pytest.raises(ValueError, match="floating-point arithmetic"):
        bad = root_ir(src.replace(b"f32", b"i32").replace(b"log2(x,", b"add(x,x,"))
        compiler.compile(bad, exit="triton", through="kir@canonical")
    with pytest.raises(ValueError, match="denormal-fp-math"):
        compiler.compile(
            root_ir(src).replace(b'"ieee"', b'"unknown"'),
            exit="triton",
            through="kir@canonical",
        )
