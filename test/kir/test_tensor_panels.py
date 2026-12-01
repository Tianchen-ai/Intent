"""Check the execution IR built from pure values and isolated callback regions."""
from pathlib import Path

import pytest

from test_elementwise_lowering import target_options
from conftest import resolve_compiler_library
from compilerinfra import Compiler


@pytest.mark.parametrize("exit_name,node", [("triton","block"),("mojo","cpu"),("bangc","block")])
@pytest.mark.parametrize("program", ["weighted_contract", "region_fold", "region_scan"])
def test_formed_panels(exit_name, node, program):
    shapes = {
        "weighted_contract": [(8,16),(37,16),(37,12),(37,),(8,12),None],
        "region_fold": [(8,16),(37,16),(37,12),(8,12),None],
        "region_scan": [(37,),(37,),(1,)],
    }[program]
    root = Path(__file__).with_name("ir").joinpath(program + ".mlir").read_bytes()
    options = target_options(exit_name)
    options["arguments"] = [
        dict(shape=s,strides=(s[1],1) if len(s)==2 else (1,)) if s else None for s in shapes
    ]
    with Compiler(resolve_compiler_library()) as base, base.derive(
        {"exits":{exit_name:{"options":options}}}
    ) as cc:
        ir = cc.compile(root, exit=exit_name, through=node+"@formed", text=True).decode()
    assert node+".panel_program" in ir and "scf.for" in ir and "tensor.extract_slice" in ir
    assert "kir.region_fold" not in ir and "kir.region_scan" not in ir
    if program=="region_scan":
        assert "tensor.insert_slice" in ir
    if program=="weighted_contract":
        prefix,loop = ir.split("scf.for",1)
        assert "kir.tensor_contract" not in prefix
        assert loop.count("scf.if") >= 2
        assert "kir.tensor_contract" in loop and "iter_args" in loop
