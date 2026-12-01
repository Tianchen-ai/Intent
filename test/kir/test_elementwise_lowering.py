"""Exercise real owner formation, exit legalization, ABI binding and emission."""
import json
from pathlib import Path

import pytest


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
    operands = ", ".join(f"%v{i}" for i in range(arity))
    ins = ", ".join([f"tensor<?x{input_type}>"] * arity)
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
@pytest.mark.parametrize("op,arity,src,dst", [
    ("sigmoid", 1, "f32", "f32"), ("exp", 1, "f32", "f32"),
    ("ne", 2, "f32", "i1"), ("bit_xor", 2, "i32", "i32"),
])
def test_map_to_callable(exit_name, op, arity, src, dst):
    from compilerinfra import Compiler
    from conftest import resolve_compiler_library
    options = target_options(exit_name)
    options["arguments"] = [dict(shape=[8], strides=[1])] * (arity + 1)
    root = pointwise_ir(op, arity, src, dst)
    with Compiler(resolve_compiler_library()) as base, base.derive(
        {"exits": {exit_name: {"options": options}}}
    ) as cc:
        legal = cc.compile(root, exit=exit_name, through=f"{exit_name}@legal", text=True)
        assert b'"kir.map"' not in legal
        package = json.loads(cc.compile(root, exit=exit_name))
        assert package["task"] if exit_name == "weft" else package["source"]
