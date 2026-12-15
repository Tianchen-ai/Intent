"""Regression tests for DSA row scan and compaction lowering."""

import json
from compilerinfra import Compiler
from conftest import resolve_compiler_library
import intentdsl as I
from examples.indexing.ops import cumsum


def _mlu370_options(shapes, **extra):
    args = []
    for shape in shapes:
        strides = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
        args.append({"shape": list(shape), "strides": strides, "alias_group": len(args)})
    return dict(
        calibration="mlu370",
        clusters=4,
        cores=4,
        isa=372,
        nram_bytes=786432,
        wram_bytes=1048576,
        sram_bytes=4194304,
        arguments=args,
        **extra,
    )


def test_fp32_cumsum_propagates_fastmath_to_inclusive_scan():
    canonical = I.canonical_ir(cumsum, dimensions={"*M": (64,), "N": 1024})
    with Compiler(resolve_compiler_library()) as base:
        fast_opts = _mlu370_options([(64, 1024), (64, 1024)], fpmath_mode="fast")
        with base.derive({"exits": {"bangc": {"options": fast_opts}}}) as fast_cc:
            dsa_ir = fast_cc.compile(
                canonical, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            pkg = json.loads(fast_cc.compile(canonical, exit="bangc"))
        assert "dsa.inclusive_scan" in dsa_ir
        assert "tile_prefix(" in pkg["source"]

        strict_opts = _mlu370_options([(64, 1024), (64, 1024)])
        with base.derive({"exits": {"bangc": {"options": strict_opts}}}) as strict_cc:
            strict_dsa = strict_cc.compile(
                canonical, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            strict_pkg = json.loads(strict_cc.compile(canonical, exit="bangc"))
        assert "dsa.inclusive_scan" not in strict_dsa
        assert "tile_prefix(" not in strict_pkg["source"]
