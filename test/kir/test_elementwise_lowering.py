"""Exercise real owner formation, exit legalization, ABI binding and emission."""
import json
from itertools import chain

import pytest
from conftest import resolve_compiler_library
from intentdsl import _compiler_installation, library_path
from intentdsl.cache import compile_cached


def compiler():
    return _compiler_installation(library_path(resolve_compiler_library()))[0]


def emitted_package(root, backend, options):
    data, _, _ = compile_cached(compiler(), root, backend, {"options": options}, {})
    return json.loads(data)


def pointwise_stages(root, backend, options):
    base = compiler()
    disk = base.runtime("kir", "cache.disk")
    stages = [f"{backend}@legal", f"{backend}@callable"]
    key = disk.cache_key([base.installation_identity, base.configuration, root, backend, options, stages])
    cache = disk.FileCacheManager(key, namespace="test-pointwise-stages")
    result = cache.get_json("stages.json")
    if result is not None:
        return result
    with base.derive({"exits": {backend: {"options": options}}}) as cc:
        result = {stage: cc.compile(root, exit=backend, through=stage, text=True).decode()
                  for stage in stages}
        result["package"] = json.loads(cc.compile(root, exit=backend))
    cache.put_json(result, "stages.json")
    return result


def target_options(name):
    if name in ("triton", "cutile"):
        return dict(sm=90, calibration="sm90", sm_count=132, warp_size=32,
                    index_bits=64, max_threads=1024, registers=65536,
                    shared_per_block=49152, dynamic_shared_per_block=232448)
    if name == "bangc":
        return dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                    nram_bytes=786432, wram_bytes=1048576)
    return dict(vector_bits=256, vector_registers=16, workers=1, calibration="x86-1c")


def pointwise_ir(opcode, arity, input_type, result_type):
    # Publish predicates through select to exercise i1 use even on ABIs with
    # byte-addressed buffers only. Distinct operands keep comparisons live.
    types = [input_type] * arity + [input_type if result_type == "i1" else result_type]
    abi = [dict(name=f"a{i}", dims=["N"], dtype=t, direction="Out" if i == arity else "In")
           for i, t in enumerate(types)]
    sig = ", ".join(f"%a{i}: memref<?x{t}>" for i, t in enumerate(types))
    body = [f'%v{i} = "kir.view_load"(%a{i}) {{layout = "a"}} : (memref<?x{input_type}>) -> tensor<?x{input_type}>'
            for i in range(arity)]
    bool_op = opcode.startswith("logical_")
    if bool_op:
        for i in range(arity):
            body.append(f'%zero{i} = "kir.constant"() {{value = 0 : i32}} : () -> i32')
            body.append(f'%p{i} = "kir.map"(%v{i}, %zero{i}) {{opcode = "ne"}} : (tensor<?x{input_type}>, i32) -> tensor<?xi1>')
    operands = ", ".join(f"%{'p' if bool_op else 'v'}{i}" for i in range(arity))
    ins = ", ".join([f"tensor<?x{'i1' if bool_op else input_type}>"] * arity)
    if opcode in ("select", "mask"):
        body.append(f'%pred = "kir.map"(%v0, %v1) {{opcode = "lt"}} : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xi1>')
        arguments = ["%pred", "%v1", "%v2"] if opcode == "select" else ["%v0", "%pred", "%v2"]
        operands = ", ".join(arguments)
        ins = ", ".join("tensor<?xi1>" if arg == "%pred" else "tensor<?xf32>" for arg in arguments)
    body.append(f'%r = "kir.map"({operands}) {{opcode = "{opcode}"}} : ({ins}) -> tensor<?x{result_type}>')
    result = "%r"
    if result_type == "i1":
        body.append(f'%zero = "kir.constant"() {{value = {"0.0" if input_type=="f32" else "0"} : {input_type}}} : () -> {input_type}')
        body.append(f'%z = "kir.map"(%r, %v0, %zero) {{opcode = "select"}} : (tensor<?xi1>, tensor<?x{input_type}>, {input_type}) -> tensor<?x{input_type}>')
        result = "%z"
    body.append(f'"kir.view_store"(%a{arity}, {result}) {{layout = "a"}} : (memref<?x{types[-1]}>, tensor<?x{types[-1]}>) -> ()')
    abi_attr = json.dumps(json.dumps(abi)).replace(r'\"', r'\22')
    return (f'module {{ func.func @pointwise({sig}) attributes {{kir.structured, kir.abi = {abi_attr}}} {{\n'
            + "\n".join(body) + "\nreturn\n} }").encode()


@pytest.mark.parametrize("exit_name", ["triton", "cutile", "weft", "mojo", "bangc"])
@pytest.mark.parametrize("op,arity,src,dst", list(chain.from_iterable(
    [(op, arity, src, dst) for op in names.split()] for names, arity, src, dst in [
        ("exp exp2 log log2 log1p expm1 sin cos asin acos atan sinh cosh tanh sigmoid erf erfc sqrt rsqrt abs negate floor ceil trunc rint", 1, "f32", "f32"),
        ("atan2 pow copysign maximum minimum maximum_num minimum_num add sub mul fdiv", 2, "f32", "f32"),
        ("fma select mask", 3, "f32", "f32"),
        ("isnan isinf isfinite", 1, "f32", "i1"), ("eq ne lt le gt ge", 2, "f32", "i1"),
        ("clz ctz popcnt invert", 1, "i32", "i32"), ("bit_and bit_or bit_xor shl shr", 2, "i32", "i32"),
        ("logical_and logical_or", 2, "i32", "i1"), ("logical_not", 1, "i32", "i1"),
        ("cast bitcast", 1, "f32", "i32"),
    ]
)))
def test_map_to_callable(exit_name, op, arity, src, dst):
    options = target_options(exit_name)
    options["arguments"] = [dict(shape=[8], strides=[1])] * (arity + 1)
    root = pointwise_ir(op, arity, src, dst)
    stages = pointwise_stages(root, exit_name, options)
    assert '"kir.map"' not in stages[f"{exit_name}@legal"]
    assert '"kir.map"' not in stages[f"{exit_name}@callable"]
    package = stages["package"]
    assert package["task"] if exit_name == "weft" else package["source"]


@pytest.mark.parametrize("exit_name", ["triton", "cutile", "weft", "mojo", "bangc"])
def test_binary64_sin_target_capability(exit_name):
    options = target_options(exit_name)
    options["arguments"] = [dict(shape=[8], strides=[1])] * 2
    root = pointwise_ir("sin", 1, "f64", "f64")
    with compiler().derive(
        {"exits": {exit_name: {"options": options}}}
    ) as cc:
        if exit_name in ("triton", "cutile"):
            package = json.loads(cc.compile(root, exit=exit_name))
            assert ".sin(" in package["source"]
        else:
            with pytest.raises(ValueError, match=exit_name+"@legal"):
                cc.compile(root, exit=exit_name, through=exit_name+"@legal")
