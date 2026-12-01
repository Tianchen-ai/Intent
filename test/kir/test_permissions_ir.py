"""Minimal KIR reproducers for numerical permissions and static BUILD_ID."""

import json
from types import SimpleNamespace


def test_build_id_is_static_and_permissions_emit_without_sha_interlock():
    from conftest import resolve_compiler_library
    from compilerinfra import Compiler
    import intentdsl

    assert isinstance(intentdsl.BUILD_ID, str) and intentdsl.BUILD_ID.startswith("2.1.0")
    lib = resolve_compiler_library()

    src = b"""@I.kernel
def scale_row(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M", "N")]):
    for i in I.parallel(x.dim(0)):
        out[i, :] = I.exp(x[i, :], approximate=True)
"""
    opts = {
        "calibration": "mlu370",
        "clusters": 4,
        "cores": 4,
        "isa": 372,
        "nram_bytes": 786432,
        "wram_bytes": 1048576,
        "arguments": [
            {"shape": [4, 64], "strides": [64, 1]},
            {"shape": [4, 64], "strides": [64, 1]},
        ],
    }
    with Compiler(lib) as base:
        root = base.root_ir(src)
        with base.derive({"exits": {"bangc": {"options": opts}}}) as comp:
            kir_ir = comp.compile(root, exit="bangc", through="kir@canonical", text=True).decode("utf-8")
            artifact_raw, report = comp.compile_runtime(root, exit="bangc")
    assert "afn" in kir_ir
    artifact = json.loads(artifact_raw)
    assert "numerical_permissions" in report
    assert "fingerprint" not in artifact
