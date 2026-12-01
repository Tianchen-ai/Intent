"""Exercise the C++ pipelines from structured author IR, with real bound layouts."""
import json
import math
from pathlib import Path

import examples
import intentdsl as I
import pytest
from compilerinfra import Compiler
from conftest import resolve_compiler_library
from test_elementwise_lowering import target_options

EXITS = ("triton", "cutile", "weft", "mojo", "bangc")
SHAPES = {
    "gemm": [(16,32),(32,16),(16,16)],
    "gemm_nt": [(16,32),(16,32),(16,16)],
    "batched_gemm": [(2,16,32),(2,32,16),(2,16,16)],
    "fp8_gemm": [(16,2,32),(16,2),(2,32,16),(2,16),(16,16)],
    "mxfp4_gemm": [(16,2,16),(16,2),(2,16,16),(2,16),(16,16)],
}
def compile_package(kernel, shapes, backend, *, dimensions=None, through=None, **constants):
    root=I.canonical_ir(kernel,dimensions=dimensions,**constants)
    opts=target_options(backend)
    opts["arguments"]=[None if s is None else dict(shape=list(s), strides=[math.prod(s[i+1:]) for i in range(len(s))],alias_group=j) for j,s in enumerate(shapes)]
    with Compiler(resolve_compiler_library()) as base,base.derive({"exits":{backend:{"reuse":"vendor","options":opts}}}) as cc:
        if through:return cc.compile(root,exit=backend,through=through,text=True).decode()
        return json.loads(cc.compile(root,exit=backend))

@pytest.mark.parametrize("backend",EXITS)
@pytest.mark.parametrize("name",SHAPES)
def test_matrix_pipeline(backend,name):
    k=getattr(examples,name)
    kwargs={}
    node="cpu" if backend in ("weft","mojo") else "block"
    ir=compile_package(k,SHAPES[name],backend,through=node+"@formed",**kwargs)
    assert node+".matrix_domain" in ir
    p=compile_package(k,SHAPES[name],backend,**kwargs)
    assert p.get("source") or p.get("task")
