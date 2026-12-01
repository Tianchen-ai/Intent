"""The reduced-weight exponential flushes its subnormal outputs."""
import pytest
import examples
from compilerinfra import Compiler
from conftest import resolve_compiler_library


@pytest.mark.parametrize("denormal, reduced", [(None,False), ("ieee",False), ("preserve-sign",True)])
def test_weight_exp_requires_ftz(denormal, reduced):
    q = dict(shape=[2,32,2048,128],strides=[8388608,262144,128,1])
    kv = dict(shape=[2,8,2048,128],strides=[2097152,262144,128,1])
    options = dict(arch="x86_64", vector_bits=512, vector_registers=32, workers=8,
                   amx_bf16=True, weft_version="0.2.0", weft_brgemm_bf16=True,
                   weft_brgemm_available=True, weft_brgemm_runtime="SEQ",
                   calibration="x86", arguments=[dict(a,alias_group=i) for i,a in enumerate([q,kv,kv,q])] + [None])
    if denormal:
        options["denormal_fp_math"] = denormal
    with Compiler(resolve_compiler_library()) as base, base.derive(
        {"exits":{"weft":{"options":options}}}
    ) as cc:
        source = base.root_ir(examples.attention_unscaled_max_approximate_exp.source)
        ir = cc.compile(source, exit="weft", through="cpu@tasked", text=True)
        assert (b'fexp_u20' in ir.split(b'"cpu.owner_space"',1)[-1]) == reduced
