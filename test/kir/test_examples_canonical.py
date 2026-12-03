"""Compile the entire author corpus with two concrete signatures, including host launches."""

import ast
import importlib
import json
from pathlib import Path

import pytest
torch = pytest.importorskip("torch")
import intentdsl as I
import examples
from compilerinfra import Compiler
from intentdsl.composition import Program
from intentdsl.signature import signature, resolve_signature
from conftest import resolve_compiler_library


def definitions():
    # Some examples are scripts with a main entry. Import only modules declaring
    # author functions, plus the public package (including its re-exports).
    root = Path(examples.__file__).parent
    modules = [examples]
    for path in sorted(root.rglob("*.py")):
        decorators = [
            d
            for fn in ast.walk(ast.parse(path.read_text()))
            if isinstance(fn, ast.FunctionDef)
            for d in fn.decorator_list
        ]
        if any(
            getattr(d.func if isinstance(d, ast.Call) else d, "attr", None) in ("kernel", "program")
            for d in decorators
        ):
            modules.append(
                importlib.import_module(
                    "examples." + ".".join(path.relative_to(root).with_suffix("").parts)
                )
            )
    result = {}

    def collect(item, label):
        if isinstance(item, (I.Definition, Program)) and item not in result:
            result[item] = label
            if isinstance(item, Program):
                for step in item.steps:
                    if step[0] == "call":
                        collect(step[1], label + "." + step[1].name)

    for mod in modules:
        for name, item in vars(mod).items():
            collect(item, mod.__name__ + "." + name)
    return [pytest.param(item, id=name) for item, name in result.items()]


@pytest.fixture(scope="module")
def cc():
    with Compiler(resolve_compiler_library()) as compiler:
        yield compiler


def formals(kernel):
    return signature(ast.parse(kernel.source).body[0], dict(kernel.symbols))


def dimensions(kernel, n):
    # n changes batch/work extents, reduction lengths, affine strides and group
    # ratios. Coupled axes obey the author operation's storage and shape rules.
    shapes = {d: n for arg in formals(kernel) for d in arg["dims"] if isinstance(d, str)}
    logical = dict(
        Width=2 ** (n + 1),
        Carrier=2**n,
        HQ=n * n,
        HK=n,
        HV=n * n,
        Half=n,
        D=2 * n,
        KH=2 * n - 1,
        KW=2 * n - 1,
        E1=n + 1,
        B1=n + 1,
        R1=n + 1,
        O=n + 1,
        Bins1=n + 1,
        BP=n + 1,
        Cuts=n * n + 1,
        Entries=n * n,
        Slots=n * n,
    )
    if kernel.name in ("output_inner_product",):
        logical.update(H=n * n, T=n, D=n)
    if kernel.name in ("grouped_partials", "latent_partials", "paged_partials"):
        logical.update(H=n * n, KV=n)
    if kernel.name == "mamba_chunk_state":
        logical.update(L=n * n, H=n * n)
    if kernel.name in ("group_input_gradient", "group_affine_gradient"):
        logical.update(C=n * n)
    if kernel.name == "rotary_embedding_equivalent_index":
        logical.update(R=n * n, U=n)
    if kernel.name == "_expert_projection":
        logical.update(R=n * n)
    if kernel.name in ("gptq_int4_gemm", "awq_int4_gemm"):
        logical.update(N=8 * n, K=8 * n)
    if kernel.name in ("count_partitions", "count_index_parts"):
        logical.update(N=n * n - 1)
    if kernel.name == "grouped_partials":
        logical.update(T=n * n - 1)
    if kernel.name == "place_routes":
        logical.update(Capacity=n * n + n * (n - 1))
    if kernel.name == "mark_route_blocks":
        logical.update(Blocks=2 * n)
    return {k: logical.get(k, n) for k in shapes}


def program_inputs(program, n):
    tensors = {}
    for step in program.steps:
        if step[0] != "call":
            continue
        _, kernel, slots = step
        dims = dimensions(kernel, n)
        for slot, arg in zip(slots, resolve_signature(formals(kernel), dims), strict=True):
            if (
                isinstance(slot, str)
                and slot in program.signature.parameters
                and slot not in tensors
            ):
                shape = tuple(dims.get(d, d) for d in arg["dims"])
                tensors[slot] = (arg["dtype"], shape)
    # These input extents occur in multiple members under different axis names.
    if program.name == "flash_attention_backward":
        dt = tensors["q"][0]
        tensors["y"] = tensors["dy"] = (dt, (n, n * n, n, n))
    if program.name == "layer_norm_backward":
        tensors["x"] = tensors["dy"] = ("bf16", (n * n + 1, n))
        tensors["mean"] = tensors["inv"] = ("f32", (n * n + 1,))
    if program.name == "attention_training":
        assert program.saved == ("lse",)
    dtype = {
        "f32": torch.float32,
        "i32": torch.int32,
        "f16": torch.float16,
        "bf16": torch.bfloat16,
        "i64": torch.int64,
    }
    args = {}
    for key, param in program.signature.parameters.items():
        if key in tensors:
            dt, sh = tensors[key]
            args[key] = torch.empty(sh, dtype=dtype[dt], device="meta")
        elif key in (
            "span",
            "experts",
            "block",
            "bins",
            "k",
            "splits",
            "buckets",
            "bin_count",
            "divisor",
            "seed",
        ):
            args[key] = n
        else:
            args[key] = 0.5
    return args


@pytest.mark.parametrize("example", definitions())
@pytest.mark.parametrize("n", [3, 5])
def test_every_example(cc, example, n):
    if isinstance(example, Program):
        roots = I.canonical_ir(example, **program_inputs(example, n))
        assert len(roots) == sum(step[0] == "call" for step in example.steps)
    else:
        options = {
            p["name"]: (2 ** (n + 1) if p["name"] == "group_size" else n)
            for p in formals(example)
            if p.get("constexpr")
        }
        roots = [I.canonical_ir(example, dimensions=dimensions(example, n), **options)]
    for root in roots:
        encoded_abi, _ = json.JSONDecoder().raw_decode(root.decode().split("kir.abi = ", 1)[1])
        abi = json.loads(encoded_abi)
        assert all(type(d) is int for arg in abi for d in arg["dims"])
        assert b"kir.structured" in cc.compile(
            root, exit="triton", through="kir@canonical", text=True
        )


@pytest.mark.parametrize("n", [2, 3])
def test_attention_registered_gradient(cc, n):
    torch = pytest.importorskip("torch")
    from torch._subclasses.fake_tensor import FakeTensorMode

    forward = examples.training_attention("weft")
    with FakeTensorMode():

        def argument(shape):
            return torch.empty(shape, dtype=torch.bfloat16, requires_grad=True)

        q = argument((n, 2 * n, n + 2, n + 3))
        k = argument((n, n, n + 4, n + 3))
        v = argument((n, n, n + 4, n + 5))
        y, lse = forward(q, k, v, 0.5)
        assert lse.dtype == torch.float32 and lse.shape == q.shape[:-1]
        assert not lse.requires_grad
        grads = torch.autograd.grad(y.sum(), (q, k, v))
        assert [(g.shape, g.dtype) for g in grads] == [(x.shape, x.dtype) for x in (q, k, v)]


def test_default_bench_output_shapes(cc):
    torch = pytest.importorskip("torch")
    def allocations(program, *args):
        from intentdsl.unified.program import Workspace

        bound = program.signature.bind(*args)
        bound.apply_defaults()
        values = dict(bound.arguments)
        list(program.walk(values, Workspace))
        return tuple(values[k].shape for k in program.returns)

    meta = lambda *s: torch.empty(s, device="meta")
    assert allocations(examples.topk_rows, meta(5, 17)) == ((5, 8), (5, 8))
    assert allocations(examples.histogram, meta(9000)) == ((256,),)
    assert allocations(examples.moe_alignment_into, meta(4096, 2), meta(128)) == (
        (16320,),
        (128,),
        (1,),
    )
    assert allocations(
        examples.expert_projection, meta(13, 7), meta(6), meta(26), meta(5, 9, 7)
    ) == (
        (13, 2, 9),
    )
