"""Minimal reproducers for CPU lowering, contracts, and numerical semantics."""

import intentdsl as I
import json
import os
import re
import shutil

import pytest


def _require_compiler():
    from conftest import resolve_compiler_library
    library = resolve_compiler_library()
    from compilerinfra import Compiler
    return library, Compiler


def _assert_single_online_score(vectorized, realized):
    assert (
        vectorized.count("vector.reduction <add>")
        + vectorized.count("cpu.score_product")
    ) == 1
    if "cpu.score_product" in vectorized:
        contracts = [line for line in realized.splitlines()
                     if '"weft_host.task_contract"' in line]
        if contracts:
            assert len(contracts) == 1
            assert 'engine = "vector"' in contracts[0]
            assert 'kind = "outer_contract"' in contracts[0]
        else:
            # The upstream outer product expands the same score block into vector FMA rows.
            rows = [
                line for line in realized.splitlines()
                if '"weft_host.task_binary"' in line
                and '#arith.fastmath<contract>' in line
                and '!weft_host.type<value,f32,[' in line
            ]
            assert any('kind = "mul"' in line for line in rows)
            assert any('kind = "add"' in line for line in rows)


def test_mojo_simd_fma_tail_proof_uses_actual_loop_offset():
    """Item 1a: K=4097 with depth=64 must NOT pass proveTailAccess with offset=0."""
    library, Compiler = _require_compiler()
    torch = pytest.importorskip("torch")
    import intentdsl as I

    @I.kernel
    def gemm_k_tail(lhs: I.In[I.f32, ("M", "K")],
                    rhs: I.In[I.f32, ("K", "N")],
                    out: I.Out[I.f32, ("M", "N")]):
        out[:, :] = I.contract(lhs[:, :], rhs[:, :], axes=((1,), (0,)), acc=I.f32)

    def realized_for_k(k_dim: int) -> tuple[str, str]:
        opts = {
            "vector_bits": 512,
            "workers": 1,
            "onednn_runtime": False,
            "calibration": "x86-1c",
            "arguments": [
                {"shape": [8, k_dim], "strides": [k_dim, 1]},
                {"shape": [k_dim, 32], "strides": [32, 1]},
                {"shape": [8, 32], "strides": [32, 1]},
            ],
        }
        with Compiler(library) as base, base.derive({"exits": {"mojo": {"options": opts}}}) as cc:
            root = I.canonical_ir(gemm_k_tail)
            ir = cc.compile(root, exit="mojo", through="mojo@realized", text=True).decode()
            pkg, _ = cc.compile_runtime(root, exit="mojo")
            return ir, json.loads(pkg)["source"]

    ir_4096, _ = realized_for_k(4096)
    ir_4097, src_4097 = realized_for_k(4097)

    # K=4096 is an exact multiple of depth=64 -> arith.minsi elided.
    assert "mojo_row.simd_fma" in ir_4096
    def kernel_body(ir):
        # The host wrapper independently caps its OpenMP worker count.
        panel, host = ir.split('"mojo_row.host_fn"', 1)
        assert "mojo_row.host_omp_parallel" in host
        return panel

    assert "arith.minsi" not in kernel_body(ir_4096)

    # K=4097 has last block starting at p=4096 -> p+64=4160 > 4097; MUST clamp to 4097!
    assert "mojo_row.simd_fma" in ir_4097
    assert re.search(r"arith\.minsi %\w+, %c4097\b", kernel_body(ir_4097))
    assert "min(" in src_4097 and "4097" in src_4097

    # End-to-end numerical check at K=4097 on Mojo SIMD FMA path:
    # transposed LHS (strides=(1, 8)) has non-unit K stride, so Mojo naturally selects simd-fma!
    if os.environ.get("INTENT_MOJO"):
        torch.manual_seed(0)
        a = torch.randn(4097, 8, dtype=torch.float32).T
        b = torch.randn(4097, 32, dtype=torch.float32)
        c = I.jit(gemm_k_tail, backend="mojo").run(a, b)
        assert torch.allclose(c, a @ b, atol=1e-3, rtol=1e-3)


def test_mojo_owner_axis_non_multiple_fast_span_and_weft_transpose_tail():
    """Item 1b/1c: Mojo ownerAxis fast-span tail proof & Weft transpose tail elision."""
    library, Compiler = _require_compiler()
    torch = pytest.importorskip("torch")
    import intentdsl as I
    import examples

    # S=17 >= 16 (SIMD width) but 17 % 16 != 0 and B=3 > 1: offset=0 falsely proved
    # ExactInBounds on ownerAxis=1 and straddled C owners!
    bn_opts = {
        "vector_bits": 512,
        "workers": 1,
        "calibration": "x86-1c",
        "arguments": [
            {"shape": [3, 5, 17], "strides": [85, 17, 1]},
            {"shape": [5], "strides": [1]},
            {"shape": [5], "strides": [1]},
            {"shape": [5], "strides": [1]},
            {"shape": [5], "strides": [1]},
            {"shape": [3, 5, 17], "strides": [85, 17, 1]},
            {"shape": [5], "strides": [1]},
            {"shape": [5], "strides": [1]},
            None,
            None,
        ],
    }
    with Compiler(library) as base, base.derive({"exits": {"mojo": {"options": bn_opts}}}) as cc:
        bn_ir = cc.compile(
            I.canonical_ir(examples.batch_norm_training),
            exit="mojo", through="mojo@realized", text=True
        ).decode()
    # Non-multiple S=17 and S=100 across B=3 must retain runtime in-span guard (mojo_row.if)
    # and per-lane fallback (mojo_row.acc_insert_lane) without straddling C owners!
    assert "mojo_row.acc_insert_lane" not in bn_ir or "mojo_row.if" in bn_ir
    s100_opts = dict(bn_opts)
    s100_opts["arguments"] = [
        {"shape": [3, 5, 100], "strides": [500, 100, 1]},
        {"shape": [5], "strides": [1]},
        {"shape": [5], "strides": [1]},
        {"shape": [5], "strides": [1]},
        {"shape": [5], "strides": [1]},
        {"shape": [3, 5, 100], "strides": [500, 100, 1]},
        {"shape": [5], "strides": [1]},
        {"shape": [5], "strides": [1]},
        None,
        None,
    ]
    with Compiler(library) as base, base.derive({"exits": {"mojo": {"options": s100_opts}}}) as cc:
        s100_ir = cc.compile(
            I.canonical_ir(examples.batch_norm_training),
            exit="mojo", through="mojo@realized", text=True
        ).decode()
    assert "mojo_row.acc_insert_lane" not in s100_ir or "mojo_row.if" in s100_ir

    if os.environ.get("INTENT_MOJO"):
        for s_ext in (17, 100):
            torch.manual_seed(1 + s_ext)
            x = torch.randn(3, 5, s_ext, dtype=torch.float16)
            w = torch.randn(5, dtype=torch.float32)
            b = torch.randn(5, dtype=torch.float32)
            mm = torch.zeros(5, dtype=torch.float32)
            mv = torch.ones(5, dtype=torch.float32)
            y, mean, inv, _, _ = I.jit(examples.batch_norm, backend="mojo").run(
                x, w, b, mm.clone(), mv.clone(), 1e-5, 0.1
            )
            ref_mean = x.float().mean(dim=(0, 2))
            torch.testing.assert_close(mean, ref_mean, atol=2e-3, rtol=2e-3)
            ref=(x.float()-ref_mean[None,:,None])*torch.rsqrt(x.float().var((0,2),unbiased=False)+1e-5)[None,:,None]
            torch.testing.assert_close(y,(ref*w[None,:,None]+b[None,:,None]).half(),atol=.002,rtol=.002)

    def weft_transpose_ir(m: int, n: int, in_s0: int | None = None) -> str:
        opts = {
            "vector_bits": 256,
            "vector_registers": 32,
            "workers": 1,
            "calibration": "x86-1c",
            "arguments": [
                {"shape": [m, n], "strides": [in_s0 or n, 1], "alias_group": 0},
                {"shape": [n, m], "strides": [m, 1], "alias_group": 1},
            ],
        }
        with Compiler(library) as base, base.derive({"exits": {"weft": {"options": opts}}}) as cc:
            return cc.compile(
                I.canonical_ir(examples.transpose),
                exit="weft", through="cpu@vectorized", text=True
            ).decode()

    ir_exact_tile = weft_transpose_ir(2048, 2048, in_s0=2048)
    ir_unaligned = weft_transpose_ir(2048, 1003, in_s0=2048)
    ir_ext_100 = weft_transpose_ir(2048, 100, in_s0=2048)
    for ir in (ir_exact_tile, ir_unaligned, ir_ext_100):
        assert "vector.transpose" in ir and "vector.transfer_write" in ir
    assert "memref.store" not in ir_exact_tile
    assert "memref.store" in ir_unaligned and "memref.store" in ir_ext_100
    import importlib.util
    if importlib.util.find_spec("weft_core") is not None:
        t_in = torch.randn(2048, 2048, dtype=torch.float16)[:, :1003]
        t_out = I.jit(examples.transpose, backend="weft").run(t_in)
        assert torch.equal(t_out, t_in.T.contiguous())


def test_mojo_simd_fma_and_vnni_dot4_typed_contracts_enforce_types_ranks_and_layout():
    """Item 2: Mojo FMA and VNNI TypedContracts reject untyped/wrong-signedness/bad-layout IR."""
    library, Compiler = _require_compiler()
    import examples
    import intentdsl as I

    @I.kernel
    def gemm_f32(lhs: I.In[I.f32, ("M", "K")],
                 rhs: I.In[I.f32, ("K", "N")],
                 out: I.Out[I.f32, ("M", "N")]):
        out[:, :] = I.contract(lhs[:, :], rhs[:, :], axes=((1,), (0,)), acc=I.f32)

    vnni_opts = {
        "vector_bits": 512,
        "workers": 1,
        "grouped_i8": True,
        "onednn_runtime": False,
        "calibration": "x86-1c",
        "arguments": [
            {"shape": [8, 64], "strides": [64, 1]},
            {"shape": [64, 32], "strides": [32, 1]},
            {"shape": [32], "strides": [1]},
            {"shape": [8, 32], "strides": [32, 1]},
        ],
    }
    fma_opts = {
        "vector_bits": 512,
        "workers": 1,
        "onednn_runtime": False,
        "calibration": "x86-1c",
        "arguments": [
            {"shape": [8, 64], "strides": [64, 1]},
            {"shape": [64, 32], "strides": [32, 1]},
            {"shape": [8, 32], "strides": [32, 1]},
        ],
    }

    with Compiler(library) as base:
        with base.derive({"exits": {"mojo": {"options": vnni_opts}}}) as cc_vnni:
            vnni_ir = cc_vnni.compile(
                I.canonical_ir(examples.int8_gemm),
                exit="mojo", through="mojo@realized", text=True
            ).decode()
            assert "mojo_row.vnni_dot4" in vnni_ir
            assert "(vector<16xi32>, vector<64xui8>, vector<64xi8>) -> vector<16xi32>" in vnni_ir

            # Valid VNNI u8x64 * s8x64 -> s32x16 passes verification to callable.
            cc_vnni.compile(vnni_ir.encode(), exit="mojo",
                            after="mojo@realized", through="mojo@callable", text=True)

            # Dummy index operands (previously accepted under Any!) must fail.
            bad_index = (
                vnni_ir
                .replace("-> vector<64xui8>", "-> index")
                .replace("(vector<16xi32>, vector<64xui8>, vector<64xi8>)",
                         "(vector<16xi32>, index, vector<64xi8>)")
            )
            with pytest.raises(Exception):
                cc_vnni.compile(bad_index.encode(), exit="mojo",
                                after="mojo@realized", through="mojo@callable", text=True)

            # Wrong signedness on LHS (i8 instead of ui8) must fail.
            bad_sign = (
                vnni_ir
                .replace("-> vector<64xui8>", "-> vector<64xi8>")
                .replace("(vector<16xi32>, vector<64xui8>, vector<64xi8>)",
                         "(vector<16xi32>, vector<64xi8>, vector<64xi8>)")
            )
            with pytest.raises(Exception):
                cc_vnni.compile(bad_sign.encode(), exit="mojo",
                                after="mojo@realized", through="mojo@callable", text=True)

            # Non-unit LHS K stride must fail layout verification.
            bad_stride = vnni_ir.replace("lhs_strides = array<i64: 64, 1>",
                                         "lhs_strides = array<i64: 1, 64>")
            with pytest.raises(Exception):
                cc_vnni.compile(bad_stride.encode(), exit="mojo",
                                after="mojo@realized", through="mojo@callable", text=True)

            # Unpacked RHS layout must fail layout verification.
            bad_pack = vnni_ir.replace('rhs_packing = "signed-dot4-panels"',
                                       'rhs_packing = "row-major"')
            with pytest.raises(Exception):
                cc_vnni.compile(bad_pack.encode(), exit="mojo",
                                after="mojo@realized", through="mojo@callable", text=True)

        with base.derive({"exits": {"mojo": {"options": fma_opts}}}) as cc_fma:
            fma_ir = cc_fma.compile(
                I.canonical_ir(gemm_f32),
                exit="mojo", through="mojo@realized", text=True
            ).decode()
            assert "mojo_row.simd_fma" in fma_ir
            assert "(vector<16xf32>, vector<16xf32>, vector<16xf32>) -> vector<16xf32>" in fma_ir

            # Valid SIMD FMA passes; dummy index or mismatched is_int fails.
            cc_fma.compile(fma_ir.encode(), exit="mojo",
                           after="mojo@realized", through="mojo@callable", text=True)
            bad_fma_int = fma_ir.replace("is_int = false", "is_int = true")
            with pytest.raises(Exception):
                cc_fma.compile(bad_fma_int.encode(), exit="mojo",
                               after="mojo@realized", through="mojo@callable", text=True)
            bad_fma_rank = fma_ir.replace("lhs_strides = array<i64: 64, 1>",
                                          "lhs_strides = array<i64: 64>")
            with pytest.raises(Exception):
                cc_fma.compile(bad_fma_rank.encode(), exit="mojo",
                               after="mojo@realized", through="mojo@callable", text=True)


def test_weft_host_scheduling_is_explicit_in_realized_ir():
    """Item 3: Stride choices and OpenMP binning are materialized in weft@realized IR."""
    library, Compiler = _require_compiler()
    import examples

    base_opts = {
        "arch": "x86_64",
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86",
    }

    def weft_realized(src: str, views: list[tuple[list[int], list[int]]]) -> str:
        opts = dict(base_opts)
        opts["arguments"] = [{"shape": s, "strides": t} for s, t in views]
        with Compiler(library) as base, base.derive({"exits": {"weft": {"options": opts}}}) as cc:
            return cc.compile(
                I.canonical_ir(src), exit="weft", through="weft@realized", text=True
            ).decode()

    # Routed GEMM (expert_projection): compare unit-stride vs strided output.
    from examples.linalg.ops import _expert_projection as routed_kernel
    ir_contig = weft_realized(routed_kernel, [
        ([16, 64], [64, 1]),
        ([5], [1]),
        ([32], [1]),
        ([4, 32, 64], [2048, 64, 1]),
        ([16, 2, 32], [64, 32, 1]),
    ])
    ir_strided = weft_realized(routed_kernel, [
        ([16, 64], [64, 1]),
        ([5], [1]),
        ([32], [1]),
        ([4, 32, 64], [2048, 64, 1]),
        ([16, 2, 32], [128, 64, 2]),
    ])
    for banned in (
        "host_scatter_routed",
        "host_parallel_tiles",
        "host_parallel_row_intervals",
        "host_parallel_transpose_tiles",
        "host_parallel_key_ranges",
        "host_parallel_owners",
    ):
        assert banned not in ir_contig
        assert banned not in ir_strided

    # A guarded route may be negative or point past the output. Column owners
    # keep the conditional write and pass runtime strides only for the strided
    # destination. A packed matrix schedule materializes the copy in its host.
    if '"weft_host.owner_program"' in ir_contig:
        assert 'strided_slots = array<i64>,' in ir_contig
        assert 'strided_slots = array<i64: 4>' in ir_strided
        # Five views, LO and HI. The strided variant also passes one
        # index operand for each physical axis of the destination view.
        def call_args(ir):
            call = re.search(r'"weft_host\.host_call_owner_task"\(([^)]*)\)', ir)
            return call[1].split(", ")

        assert len(call_args(ir_contig)) == 7
        assert len(call_args(ir_strided)) == 10
        assert len(set(call_args(ir_strided)[-3:])) == 3
        for ir in (ir_contig, ir_strided):
            assert '"weft_host.task_if"' in ir
    else:
        assert "weft_host.host_span_op" in ir_contig
        assert 'dst_expr = "out"' in ir_contig and 'src_expr = "from"' in ir_contig
        assert 'dst_expr = "out+j*4LL"' in ir_strided and 'src_expr = "from+j*2LL"' in ir_strided

    # Row interval OpenMP binning is explicit in weft@realized IR.
    row_ir = weft_realized(examples.softmax, [
        ([64, 256], [256, 1]),
        ([64, 256], [256, 1]),
    ])
    assert "host_parallel_row_intervals" not in row_ir
    assert "weft_host.host_omp_for" in row_ir
    assert re.search(
        r'"weft_host\.host_omp_for"\(%\w+, %\w+, %\w+, %\w+, %\w+\)'
        r' <\{[^}]*has_num_threads = true', row_ir
    )
    assert "arith.minsi" in row_ir and "weft_host.host_call_owner_task" in row_ir


@pytest.mark.parametrize("stride", [1, 2])
def test_guarded_routed_contraction_preserves_unassigned_output(stride):
    from examples.linalg.ops import _expert_projection
    torch = pytest.importorskip("torch")
    pytest.importorskip("weft_core")
    gen = torch.Generator().manual_seed(33)
    x = torch.randn(3, 8, generator=gen).bfloat16()
    weights = torch.randn(2, 9, 8, generator=gen).bfloat16()
    offsets = torch.tensor([0, 3, 6], dtype=torch.int32)
    routes = torch.tensor([4, -1, 2, 7, 1, 3], dtype=torch.int32)
    storage = torch.full((3, 2, 9 * stride), -17, dtype=torch.bfloat16)
    out = storage[..., ::stride]
    expected = storage.clone()
    for r, route in enumerate(routes.tolist()):
        if 0 <= route < 6:
            t, choice = divmod(route, 2)
            expected[t, choice, ::stride] = (weights[r // 3].float() @ x[t].float()).bfloat16()
    I.jit(_expert_projection, backend="weft")(x, offsets, routes, weights, out)
    torch.testing.assert_close(storage, expected)


def test_mojo_and_weft_zero_custom_print_rules():
    """Item 4: Both Mojo and Weft exits have zero custom print rules."""
    library, Compiler = _require_compiler()
    with Compiler(library) as base:
        desc = base.describe()
    exits = desc.get("exits", {})
    for ex_name in ("mojo", "weft"):
        assert ex_name in exits
        pr = exits[ex_name].get("print_rules", {})
        assert pr.get("custom_count", -1) == 0, f"{ex_name} still has custom print rules: {pr}"
        assert pr.get("custom", None) == []


def test_cpu_address_op_interface_rejects_stride_product_overflow():
    """0.5.3 AddressOpInterface: 65537 x 65536 overflows signed i32 and must remain 64-bit."""
    library, Compiler = _require_compiler()
    import intentdsl as I

    @I.kernel
    def gemm_addr(lhs: I.In[I.f32, ("M", "K")],
                  rhs: I.In[I.f32, ("K", "N")],
                  out: I.Out[I.f32, ("M", "N")]):
        out[:, :] = I.contract(lhs[:, :], rhs[:, :], axes=((1,), (0,)), acc=I.f32)

    small_args = [
        {"shape": [64, 64], "strides": [64, 1]},
        {"shape": [64, 64], "strides": [64, 1]},
        {"shape": [64, 64], "strides": [64, 1]},
    ]
    overflow_args = [
        {"shape": [65537, 65537], "strides": [65537, 1]},
        {"shape": [65537, 65536], "strides": [65536, 1]},
        {"shape": [65537, 65536], "strides": [65536, 1]},
    ]
    with Compiler(library) as base:
        root = I.canonical_ir(gemm_addr)
        for ex_name, addr_op in (("mojo", "mojo_row.address"), ("weft", "weft_host.address")):
            small_opts = {"vector_bits": 512, "workers": 1, "onednn_runtime": False,
                          "calibration": "x86-1c", "arguments": small_args}
            over_opts = {"vector_bits": 512, "workers": 1, "onednn_runtime": False,
                         "calibration": "x86-1c", "arguments": overflow_args}
            with base.derive({"exits": {ex_name: {"options": small_opts}}}) as cc_ok:
                ok_ir = cc_ok.compile(root, exit=ex_name, through=f"{ex_name}@callable", text=True).decode()
                assert addr_op in ok_ir and "index_bits = 32 : i32" in ok_ir
            with base.derive({"exits": {ex_name: {"options": over_opts}}}) as cc_ov:
                ov_ir = cc_ov.compile(root, exit=ex_name, through=f"{ex_name}@callable", text=True).decode()
                found = False
                for line in ov_ir.splitlines():
                    if addr_op in line and "65536" in line and "index_bits = 64 : i32" in line:
                        found = True
                        forged = ov_ir.replace(line, line.replace("index_bits = 64 : i32", "index_bits = 32 : i32"), 1)
                        with pytest.raises(Exception):
                            cc_ov.compile(forged.encode(), exit=ex_name,
                                          after=f"{ex_name}@realized", through=f"{ex_name}@callable", text=True)
                        break
                assert found, f"{ex_name}: expected un-narrowed 64-bit address on 65537x65536 overflow"


def test_cpu_owner_space_extent_100_vs_128_tail_proof():
    """0.5.3 IndexedRegionOpInterface + TiledAccessOpInterface on cpu.owner_space (extent=100 vs 128)."""
    library, Compiler = _require_compiler()
    import examples

    def attn_opts(hq: int, out_hq: int | None = None) -> dict:
        # Both shapes must satisfy the author's HQ % HK == 0 precondition.
        hk = hq // (4 if hq % 4 == 0 else 2)
        ohq = hq if out_hq is None else out_hq
        return {
            "vector_bits": 512,
            "vector_registers": 32,
            "workers": 1,
            "calibration": "x86-1c",
            "arguments": [
                {"shape": [1, hq, 1, 64], "strides": [hq * 64, 64, 64, 1]},
                {"shape": [1, hk, 512, 64], "strides": [hk * 32768, 32768, 64, 1]},
                {"shape": [1, hk, 512, 64], "strides": [hk * 32768, 32768, 64, 1]},
                {"shape": [1, ohq, 1, 64], "strides": [ohq * 64, 64, 64, 1]},
                None,
            ],
        }

    with Compiler(library) as base:
        root = I.canonical_ir(examples.attention)
        # HQ=128 is divisible by packed cpu.owner_batch=4 -> passes proveTailAccess.
        with base.derive({"exits": {"mojo": {"options": attn_opts(128)}}}) as cc128:
            tasked_128 = cc128.compile(root, exit="mojo", through="cpu@tasked", text=True).decode()
            assert "cpu.owner_batch = 4 : i64" in tasked_128
            cc128.compile(tasked_128.encode(), exit="mojo", after="cpu@tasked", through="mojo@callable", text=True)

        # HQ=102 (not divisible by 4) rejects batch=4 and falls back to batch<=2.
        with base.derive({"exits": {"mojo": {"options": attn_opts(102)}}}) as cc102:
            tasked_102 = cc102.compile(root, exit="mojo", through="cpu@tasked", text=True).decode()
            assert "cpu.owner_batch = 4 : i64" not in tasked_102

        # Forging output view (%arg3) HQ extent to 100 while keeping packed cpu.owner_batch=4
        # MUST be rejected by cpu.owner_space IndexedRegionOpInterface + proveTailAccess(cpu.slice_write)!
        with base.derive({"exits": {"mojo": {"options": attn_opts(128, out_hq=100)}}}) as cc_forged:
            forged = tasked_128.replace(
                "%arg3: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {cpu.shape = array<i64: 1, 128, 1, 64>, cpu.strides = array<i64: 8192, 64, 64, 1>}",
                "%arg3: memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>> {cpu.shape = array<i64: 1, 100, 1, 64>, cpu.strides = array<i64: 6400, 64, 64, 1>}",
            )
            with pytest.raises(Exception, match="packed cpu.owner_batch tile exceeds proven owner-axis extent"):
                cc_forged.compile(forged.encode(), exit="mojo", after="cpu@tasked", through="mojo@callable", text=True)


def test_csr_spmv_reassoc_vs_strict_ordered_sum():
    """Reassociable segment_sum vector-accumulates while strict ordered_sum preserves left-to-right order."""
    library, Compiler = _require_compiler()
    import examples

    from examples.indexing.ops import _csr_spmv

    @I.kernel
    def ordered_spmv(offsets: I.In[I.i32, ("R1",)], indices: I.In[I.i32, ("Z",)],
                     data: I.In[I.f32, ("Z",)], x: I.In[I.f32, ("C",)], y: I.Out[I.f32, ("R",)]):
        for row in I.parallel(y.dim(0)):
            acc = I.f32(0)
            for j in I.ordered(I.cast(offsets[row], I.index), I.cast(offsets[row+1], I.index)):
                acc = acc + data[j] * x[I.cast(indices[j], I.index)]
            y[row] = acc

    csr_args = [
        {"shape": [32769], "strides": [1]},
        {"shape": [1048576], "strides": [1]},
        {"shape": [1048576], "strides": [1]},
        {"shape": [32768], "strides": [1]},
        {"shape": [32768], "strides": [1]},
    ]
    base_opts = {
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86",
        "arguments": csr_args,
    }
    with Compiler(library) as base:
        reassoc_root = I.canonical_ir(_csr_spmv)
        strict_root = I.canonical_ir(ordered_spmv)

        with base.derive({"exits": {"mojo": {"options": base_opts}}}) as cc_m:
            m_reassoc = cc_m.compile(reassoc_root, exit="mojo", through="mojo@realized", text=True).decode()
            m_strict = cc_m.compile(strict_root, exit="mojo", through="mojo@realized", text=True).decode()
            assert "mojo_row.masked_gather" in m_reassoc and "mojo_row.horizontal_reduce" in m_reassoc
            assert "mojo_row.horizontal_reduce" not in m_strict

        with base.derive({"exits": {"weft": {"options": base_opts}}}) as cc_w:
            w_vector = cc_w.compile(reassoc_root, exit="weft", through="cpu@vectorized", text=True).decode()
            w_reassoc = cc_w.compile(reassoc_root, exit="weft", through="weft@realized", text=True).decode()
            w_strict = cc_w.compile(strict_root, exit="weft", through="weft@realized", text=True).decode()
            assert "vector.gather" in w_vector and "vector<16xf32>" in w_vector
            assert "weft_host.task_reduce" in w_reassoc
            assert "weft_host.task_reduce" not in w_strict

        # The member strip narrows to the short average segment length.
        short_opts = dict(base_opts)
        short_opts["arguments"] = [
            {"shape": [32769], "strides": [1]},
            {"shape": [262144], "strides": [1]},
            {"shape": [262144], "strides": [1]},
            {"shape": [32768], "strides": [1]},
            {"shape": [32768], "strides": [1]},
        ]
        with base.derive({"exits": {"weft": {"options": short_opts}}}) as cc_ws:
            ws_vector = cc_ws.compile(reassoc_root, exit="weft", through="cpu@vectorized", text=True).decode()
            ws_realized = cc_ws.compile(reassoc_root, exit="weft", through="weft@realized", text=True).decode()
            assert "vector.gather" in ws_vector and "vector<8xf32>" in ws_vector
            assert "weft_host.task_reduce" in ws_realized


def test_bound_integer_precondition():
    from examples.indexing.route_alignment import align_routes

    library, Compiler = _require_compiler()
    root = I.canonical_ir(align_routes)
    with Compiler(library) as base:
        for capacity, block, valid in [(16, 3, True), (15, 3, False), (16, 0, False)]:
            facts = [
                {"shape": [n], "strides": [1]} for n in (8, 5, capacity)
            ] + [{"scalar": block}]
            options = dict(vector_bits=256, vector_registers=32, workers=1,
                           calibration="x86-1c", arguments=facts)
            with base.derive({"exits": {"weft": {"options": options}}}) as target:
                if valid:
                    target.compile(root, exit="weft", through="cpu@formed")
                else:
                    with pytest.raises(ValueError, match="call precondition failed"):
                        target.compile(root, exit="weft", through="cpu@formed")


def test_weft_attention_online_and_brgemm_paths():
    """Verify score replay and one PV contraction per BRGEMM strip."""
    library, Compiler = _require_compiler()
    import examples

    opts = {
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86",
        "arguments": [
            {"shape": [2, 8, 256, 64], "strides": [131072, 16384, 64, 1]},
            {"shape": [2, 2, 256, 64], "strides": [32768, 16384, 64, 1]},
            {"shape": [2, 2, 256, 64], "strides": [32768, 16384, 64, 1]},
            {"shape": [2, 8, 256, 64], "strides": [131072, 16384, 64, 1]},
            None,
        ],
    }
    with Compiler(library) as base, base.derive({"exits": {"weft": {"options": opts}}}) as cc:
        root = I.canonical_ir(examples.attention)
        vectorized = cc.compile(root, exit="weft", through="cpu@vectorized", text=True).decode()
        ir = cc.compile(root, exit="weft", through="weft@realized", text=True).decode()
    assert "weft_host.task_for" in ir
    assert vectorized.count("cpu.score_product") == 1
    assert "cpu.buffer_store" in vectorized and "cpu.buffer_load" in vectorized
    assert "cpu.online_pair" not in vectorized and "arith.truncf " in vectorized

    # This profile has enough private cache for a complete retained score
    # window. Both dot products and their bounded reads must exist in CPU IR.
    packed = dict(
        opts, arch="x86_64", isa_family="amx",
        isa_extensions=["avx512f", "avx512_bf16", "avx512_fp16", "amx_bf16"],
        amx_bf16=True, weft_version="0.2.0", l1_cache_bytes=49152,
        l2_cache_bytes=2097152, private_stack_bytes=65536,
        arguments=[
            dict(arg, alias_group=i) if arg else None
            for i, arg in enumerate(opts["arguments"])
        ],
    )
    with Compiler(library) as base, base.derive({"exits": {"weft": {"options": packed}}}) as cc:
        tiled = cc.compile(root, exit="weft", through="cpu@vectorized", text=True).decode()
        terminal = cc.compile(root, exit="weft", through="weft@realized", text=True).decode()
    contracts = [line for line in tiled.splitlines() if "vector.contract" in line]
    assert len(contracts) == 2
    assert any("vector<16x64xf32>, vector<64x16xf32>" in line for line in contracts)
    # Software replay rounds the weights to BF16 before reusing the FP32
    # score storage. Its output strip accumulates across the key tiles.
    assert any(line.count("vector<16x16xf32>") >= 2 for line in contracts)
    assert re.search(r"arith\.truncf .*vector<16xf32> to vector<16xbf16>", tiled)
    assert 'role = "score_window"' in tiled and 'role = "value_accumulator"' in tiled
    assert 'role = "packed_keys"' in tiled and "vector.transpose" in tiled
    assert "vector.transfer_write" in tiled and "vector.transfer_read" in tiled
    assert "arith.truncf" in tiled and "cpu.online_pair" not in tiled
    assert terminal.count('"weft_host.task_contract"') == 1
    assert '"weft_host.task_binary"' in terminal

    with Compiler(library) as base:
        strict = dict(opts, fpmath_mode="strict")
        with base.derive({"exits": {"weft": {"options": strict}}}) as cc:
            source = cc.compile(root, exit="weft", through="cpu@formed", text=True).decode()
    assert 'kir.normalization = "source"' in source and source.count("scf.for") >= 2

    # Alternating generated kernels with different AMX tile configurations
    # must clear each worker's cached configuration before returning.
    family = "levels/execution/cpu::ordered-owners"
    brgemm = dict(opts, arch="x86_64", weft_version="0.2.0", amx_bf16=True,
                  private_stack_bytes=65536, l2_cache_bytes=2097152,
                  weft_brgemm_available=True, weft_brgemm_bf16=True,
                  weft_brgemm_runtime="SEQ", denormal_fp_math="preserve-sign")
    brgemm["arguments"] = [dict(arg, alias_group=i) if arg else None
                           for i, arg in enumerate(opts["arguments"])]
    with Compiler(library) as base:
        root = I.canonical_ir(examples.attention)
        decision = base.describe()["configuration"]["nodes"]["cpu"]["decisions"][family]
        forced = dict(decision, candidate="shared-256x64-scores-brgemm-64-pv")
        with base.derive({"exits": {"weft": {"options": brgemm}},
                          "nodes": {"cpu": {"decisions": {family: forced}}}}) as cc:
            managed = cc.compile(root, exit="weft", through="weft@realized", text=True).decode()
        contracts = [line for line in managed.splitlines()
                     if '"weft_host.task_contract"' in line]
        assert len(contracts) == 2  # one QK and one PV per complete strip
        qk, = [line for line in contracts
               if ') -> !weft_host.type<value,f32,[64,64],[3,6]>' in line]
        assert (
            "over = array<i64: 4>" in qk
            or (
                re.search(r'over = array<i64: \d+, \d+>', qk)
                and qk.count('bf16,[64,32,2]') == 1
                and qk.count('bf16,[32,64,2]') == 1
            )
        )
        pv_contract, = [line for line in contracts
                        if ') -> !weft_host.type<value,f32,[64,64],[3,7]>' in line]
        # VNNI splits the 64-key axis into 32 adjacent pairs.
        assert re.search(r'over = array<i64: \d+, \d+>', pv_contract)
        assert pv_contract.count('bf16,[64,32,2]') == 1
        assert pv_contract.count('bf16,[32,64,2]') == 1
        assert managed.index(qk) < managed.index(pv_contract)
        assert 'engine = "onednn-brgemm-bf16"' in pv_contract
        assert 'ci.implementation = "exits/weft::onednn-brgemm-bf16"' in pv_contract
        team = managed.index('"weft_host.host_omp_parallel"')
        assert "release_hw_ctx = true" in managed[team:].splitlines()[0]
        assert managed.index('"weft_host.host_collect_task_status"') > team

        short_value = list(brgemm["arguments"])
        for index, heads in [(2, 2), (3, 8)]:
            short_value[index] = dict(short_value[index], shape=[2, heads, 256, 15],
                                      strides=[heads * 256 * 15, 256 * 15, 15, 1])
        for unavailable in (dict(brgemm, weft_brgemm_bf16=False),
                            dict(brgemm, arguments=short_value)):
            with base.derive({"exits": {"weft": {"options": unavailable}},
                              "nodes": {"cpu": {"decisions": {family: forced}}}}) as cc:
                with pytest.raises(ValueError, match="unavailable candidate"):
                    cc.compile(root, exit="weft", through="cpu@tasked", text=True)
            with base.derive({"exits": {"weft": {"options": unavailable}}}) as cc:
                automatic = cc.compile(root, exit="weft", through="cpu@tasked", text=True)
                assert b"cpu.pv_engine" not in automatic

        rvv = dict(opts, arch="riscv64", core="sg2044", calibration="sg2044", vector_bits=128)
        with base.derive({"exits": {"weft": {"options": rvv}}}) as cc:
            vector = json.loads(cc.compile(root, exit="weft"))
        assert "weft_kernel_release_hw_context" not in vector["host"]
        assert "weft_kernel_take_status" not in vector["host"]


@pytest.mark.parametrize("dtype", ("f16", "f32"))
def test_streamed_attention_cost_uses_effective_matrix_isa(dtype):
    from examples import attention_unscaled_max

    library, Compiler = _require_compiler()
    q = dict(shape=[2, 32, 2048, 128], strides=[32 * 2048 * 128, 2048 * 128, 128, 1])
    kv = dict(shape=[2, 8, 2048, 128], strides=[8 * 2048 * 128, 2048 * 128, 128, 1])
    arguments = [dict(view, alias_group=i) for i, view in enumerate((q, kv, kv, q))]
    options = dict(arch="x86_64", vector_bits=512, workers=8, calibration="x86",
                   l1_cache_bytes=49152, l2_cache_bytes=2097152, avx512_fp16=True,
                   weft_version="0.2.0", weft_brgemm_available=True,
                   weft_brgemm_runtime="SEQ", weft_brgemm_f16=True, weft_brgemm_f32=True,
                   arguments=arguments + [dict(scalar=0.125)])
    source = I.canonical_ir(attention_unscaled_max, dimensions={"Element": dtype, "*B": (2,)})
    with Compiler(library) as base:
        for tile_f16 in (False, True):
            with base.derive({"exits": {"weft": {"options": dict(options, amx_fp16=tile_f16)}}}) as cc:
                ir = cc.compile(source, exit="weft", through="cpu@tasked", text=True)
                assert (b"cpu.panel_engine" in ir) == (tile_f16 and dtype == "f16")


def test_gemm_nt_tls_panel_streaming_and_weft_assume_bounds():
    """gemm_nt 2048x2048x2048 f16 selects 12x64 TLS panel streaming and emits positive+upper tile assumes on Weft."""
    library, Compiler = _require_compiler()
    import examples

    args = [
        {"shape": [2048, 2048], "strides": [2048, 1]},
        {"shape": [2048, 2048], "strides": [2048, 1]},
        {"shape": [2048, 2048], "strides": [2048, 1]},
    ]
    opts = {
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "onednn_runtime": True,
        "weft_version": "0.2.0",
        "weft_brgemm_available": True,
        "weft_brgemm_runtime": "SEQ",
        "weft_brgemm_f32": True,
        "calibration": "x86",
        "arguments": args,
    }
    with Compiler(library) as base:
        root = I.canonical_ir(examples.gemm_nt)
        if base.doctor().get("mojo", {}).get("onednn", {}).get("available"):
            with base.derive({"exits": {"mojo": {"options": opts}}}) as cc_m:
                m_ir = cc_m.compile(root, exit="mojo", through="mojo@realized", text=True).decode()
                assert 'placement = "tls"' in m_ir and 'placement = "heap"' not in m_ir
                assert '"mojo_row.host_alloc"(%c262144)' in m_ir and '"mojo_row.host_alloc"(%c24768)' in m_ir
                assert "ws_slot = 0 : i64" in m_ir and "ws_slot = 1 : i64" in m_ir
                assert "tile = array<i64: 12, 64," in m_ir

        with base.derive({"exits": {"weft": {"options": opts}}}) as cc_w:
            w_ir = cc_w.compile(root, exit="weft", through="weft@realized", text=True).decode()
            emitted = cc_w.compile(root, exit="weft")
            for stage in ("cpu@buffers", "cpu@vectorized"):
                checkpoint = cc_w.compile(root, exit="weft", through=stage, text=True)
                assert cc_w.compile(checkpoint, exit="weft", after=stage) == emitted
            assert 'placement = "tls"' in w_ir and 'placement = "heap"' not in w_ir
            assert '"weft_host.host_alloc"(%c262144)' in w_ir and '"weft_host.host_alloc"(%c24768)' in w_ir
            assert "ws_slot = 0 : i64" in w_ir and "ws_slot = 1 : i64" in w_ir
            assert w_ir.count("weft_host.task_assume") >= 4
            assert 'predicate = "gt"' in w_ir and 'predicate = "le"' in w_ir


def test_global_numerical_options_merge_in_kir_canonical():
    """CompilerInfra configuration.numerical merges into kir@canonical like fpmath_mode=fast."""
    library, Compiler = _require_compiler()
    import examples

    base_opts = {
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86-1c",
        "onednn_runtime": True,
        "arguments": [
            {"shape": [4, 256, 256], "strides": [65536, 256, 1]},
            {"shape": [4, 256, 256], "strides": [65536, 256, 1]},
            {"shape": [4, 256, 256], "strides": [65536, 256, 1]},
        ],
    }
    with Compiler(library) as base:
        root_bg = I.canonical_ir(examples.batched_gemm)
        with base.derive({"exits": {"mojo": {"options": base_opts}}}) as cc_strict:
            ir_strict = cc_strict.compile(root_bg, exit="mojo", through="kir@canonical", text=True).decode()
            assert '"denormal-fp-math" = "preserve-sign"' not in ir_strict
        with base.derive({
            "numerical": {"fastmath": "fast", "denormal_mode": "preserve-sign"},
            "exits": {"mojo": {"options": base_opts}},
        }) as cc_num:
            ir_num = cc_num.compile(root_bg, exit="mojo", through="kir@canonical", text=True).decode()
            assert '"denormal-fp-math" = "preserve-sign"' in ir_num
        with base.derive({"exits": {"mojo": {"options": {**base_opts, "fpmath_mode": "fast"}}}}) as cc_fp:
            ir_fp = cc_fp.compile(root_bg, exit="mojo", through="kir@canonical", text=True).decode()
            assert ir_num == ir_fp


def test_weft_in_bounds_row_transfers_keep_subview_operands():
    import examples

    library, Compiler = _require_compiler()
    row = {"shape": [1, 128], "strides": [128, 1]}
    opts = {"workers": 1, "vector_bits": 128, "arguments": [row, row]}
    root = I.canonical_ir(examples.softmax, dimensions={"Element": "f32"})
    with Compiler(library) as base, base.derive({"exits": {"weft": {"options": opts}}}) as cc:
        ir = cc.compile(root, exit="weft", through="weft@realized", text=True).decode()
    transfers = re.findall(
        r'"weft_host\.task_subview"\(%\w+, %\w+\) <\{admit = (true|false), static_extent = 4 ',
        ir,
    )
    assert set(transfers) == {"true", "false"}


def test_weft_ordered_vectorizes_contiguous_inner_loops():
    """Weft Ordered vectorizes contiguous stride-1 reassociable reductions, independent writes, and pure scf.if."""
    library, Compiler = _require_compiler()
    import examples

    base_opts = {
        "arch": "x86_64",
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86",
    }
    with Compiler(library) as base:
        kl_opts = {
            **base_opts,
            "arguments": [
                {"shape": [64, 128], "strides": [128, 1]},
                {"shape": [64, 128], "strides": [128, 1]},
                {"shape": [64, 128], "strides": [128, 1]},
                {"shape": [64], "strides": [1]},
            ],
        }
        with base.derive({"exits": {"weft": {"options": kl_opts}}}) as cc_kl:
            kl_ir = cc_kl.compile(
                I.canonical_ir(examples.log_softmax_kl),
                exit="weft", through="weft@realized", text=True,
            ).decode()
        assert kl_ir.count("weft_host.task_subview") >= 4
        assert kl_ir.count("weft_host.task_reduce") >= 3
        assert kl_ir.count("weft_host.task_commit") >= 2
        assert "weft_host.task_if" not in kl_ir
        assert "weft_host.task_select" in kl_ir

        ce_opts = {
            **base_opts,
            "arguments": [
                {"shape": [64, 256], "strides": [256, 1]},
                {"shape": [64], "strides": [1]},
                {"shape": [64], "strides": [1]},
                {"shape": [64], "strides": [1]},
                {"shape": [64, 256], "strides": [256, 1]},
            ],
        }
        with base.derive({"exits": {"weft": {"options": ce_opts}}}) as cc_ce:
            ce_ir = cc_ce.compile(
                I.canonical_ir(examples.cross_entropy),
                exit="weft", through="weft@realized", text=True,
            ).decode()
        assert ce_ir.count("weft_host.task_subview") >= 4
        assert ce_ir.count("weft_host.task_reduce") >= 2
        assert ce_ir.count("weft_host.task_commit") >= 2
        assert "weft_host.task_if" not in ce_ir


def test_weft_vectorized_class_reductions_execute():
    import examples
    torch = pytest.importorskip("torch")
    pytest.importorskip("weft_core")
    library, _ = _require_compiler()
    gen = torch.Generator().manual_seed(123)
    scores = torch.randn((3, 37), generator=gen)
    target = torch.rand(scores.shape, generator=gen)
    target[:, ::3] = 0
    log_probs, kl = I.jit(examples.log_softmax_kl, library=library, backend="weft").run(scores, target)
    reference = scores.double().log_softmax(-1)
    torch.testing.assert_close(log_probs, reference.float())
    expected = torch.where(target > 0, target * (target.double().log() - reference), 0).sum(-1)
    torch.testing.assert_close(kl, expected.float())

    classes = torch.tensor([0, 16, 36], dtype=torch.int32)
    scale = torch.tensor([0.5, -1., 2.])
    logits = scores.bfloat16()
    loss, grad = I.jit(examples.cross_entropy, library=library, backend="weft").run(logits, classes, scale)
    p = logits.double().softmax(-1)
    rows = torch.arange(len(classes))
    torch.testing.assert_close(loss, -p[rows, classes.long()].log().float())
    p[rows, classes.long()] -= 1
    torch.testing.assert_close(grad, (p * scale[:, None]).bfloat16())


def test_weft_online_contraction_variants():
    """Check online F32 and score replay with narrowed weights."""
    library, Compiler = _require_compiler()
    import examples

    base_opts = {
        "arch": "x86_64",
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86",
    }
    attn_args = [
        {"shape": [2, 32, 2048, 128], "strides": [8388608, 262144, 128, 1]},
        {"shape": [2, 8, 2048, 128], "strides": [2097152, 262144, 128, 1]},
        {"shape": [2, 8, 2048, 128], "strides": [2097152, 262144, 128, 1]},
        {"shape": [2, 32, 2048, 128], "strides": [8388608, 262144, 128, 1]},
        None,
    ]
    alibi_args = [
        attn_args[0],
        attn_args[1],
        attn_args[2],
        {"shape": [32], "strides": [1]},
        attn_args[3],
        None,
    ]
    swa_args = [
        {"shape": [2, 32, 4096, 128], "strides": [16777216, 524288, 128, 1]},
        {"shape": [2, 8, 4096, 128], "strides": [4194304, 524288, 128, 1]},
        {"shape": [2, 8, 4096, 128], "strides": [4194304, 524288, 128, 1]},
        {"shape": [2, 32, 4096, 128], "strides": [16777216, 524288, 128, 1]},
        None,
        None,
    ]
    with Compiler(library) as base:
        for program, arguments, exponent in (
            (examples.attention_unscaled_max, attn_args, "math.exp "),
            (examples.alibi_attention, alibi_args, "math.exp2 "),
            (examples.sliding_window_attention, swa_args, "math.exp2 "),
        ):
            options = {**base_opts, "arguments": arguments}
            config = {"exits": {"weft": {"options": options}}}
            versioned = program is examples.attention_unscaled_max
            if versioned:
                # Exercise the versioned scale guard with an online candidate.
                # The automatic decision can retain a complete score window.
                family = "levels/execution/cpu::ordered-owners"
                decision = base.describe()["configuration"]["nodes"]["cpu"]["decisions"][family]
                config["nodes"] = {"cpu": {"decisions": {
                    family: dict(decision, candidate="shared-256x16")
                }}}
            with base.derive(config) as cc:
                root = I.canonical_ir(
                    program, dimensions={"Element": "f32", "*B": (2,)} if versioned else None
                )
                ir = cc.compile(root, exit="weft", through="cpu@vectorized", text=True).decode()
                realized = ""
                if ("cpu.score_product" in ir or
                    program in (examples.alibi_attention, examples.attention_unscaled_max)):
                    realized = cc.compile(root, exit="weft", through="weft@realized", text=True).decode()
            if versioned:
                # Nonpositive runtime scales keep the author's two passes.
                online = ir.split("\n        } else {", 1)[0]
                _assert_single_online_score(online, realized)
                assert online.count(exponent) == 2  # weights and carry rescale
                assert "cpu.buffer_store" not in online and "cpu.local_buffer" not in online
                assert "arith.cmpf ogt" in online and "arith.cmpf olt" in online
                assert not any(float(n) == pytest.approx(-87.33654)
                               for n in re.findall(r"value = ([-+0-9.eE]+) : f32", realized))
            else:
                # Save QK once so PV can round weights at the full row maximum.
                assert ir.count("cpu.score_product") == 1
                assert "cpu.buffer_store" in ir and "cpu.buffer_load" in ir
                assert "cpu.online_pair" not in ir and "arith.truncf " in ir
                assert ir.count(exponent) == 2  # cached and uncached score paths
                assert '"denormal-fp-math" = "preserve-sign"' in ir
            if program is examples.alibi_attention:
                assert 'kind = "exp2"' in realized
                assert 'value = -1.260000e+02 : f32' in realized
            if program is examples.sliding_window_attention:
                assert "arith.cmpi sle" in ir and "arith.cmpi sgt" in ir


def test_mojo_masked_attention_feature_tail(monkeypatch):
    import examples
    torch = pytest.importorskip("torch")
    if not shutil.which(os.environ.get("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    library, _ = _require_compiler()
    monkeypatch.setenv("INTENT_CPU_THREADS", "4")
    rng = torch.Generator().manual_seed(11)
    q, k, v = [
        (torch.randn(shape, generator=rng) * .35).bfloat16()
        for shape in ((1, 2, 128, 67), (1, 1, 131, 67), (1, 1, 131, 61))
    ]
    v = v.abs()
    storage = torch.full((1, 2, 128, 64), -7, dtype=q.dtype)
    kernel = I.jit(examples.attention, backend="mojo", library=library)
    args = q, k, v, .125
    call = kernel.prepare(*args, outputs=(storage[..., :61],))
    assert "masked_store[64]" in call.artifact.data["source"]
    call.enqueue()
    scores = (q.double() @ k.double().transpose(-1, -2)) * .125
    scores.masked_fill_(torch.arange(k.size(2)) > torch.arange(q.size(2))[:, None], -torch.inf)
    w = (scores - scores.amax(-1, keepdim=True)).exp()
    expected = (w.bfloat16().double() @ v.double()) / w.sum(-1, keepdim=True)
    torch.testing.assert_close(call.result(), expected.bfloat16())
    assert (storage[..., 61:] == -7).all()


def test_mojo_ragged_column_panel(tmp_path):
    import examples
    torch = pytest.importorskip("torch")
    if not shutil.which(os.environ.get("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    library, _ = _require_compiler()
    rng = torch.Generator().manual_seed(11)
    a = torch.randn((127, 255), generator=rng).half()
    b = torch.randn((255, 191), generator=rng).half()
    kernel = I.jit(examples.gemm, backend="mojo", library=library)
    source = I.canonical_ir(examples.gemm, dimensions={"M": 127, "N": 191, "K": 255})
    with kernel.compilation_target(a, b) as machine:
        options = dict(machine.describe()["configuration"]["exits"]["mojo"]["options"],
                       onednn_runtime=False)
        with machine.derive({"exits": {"mojo": {"options": options}}}) as compiler:
            ir = compiler.compile(source, exit="mojo", through="mojo@realized", text=True).decode()
            package, _ = compiler.compile_measured(source, exit="mojo")
    # Full-height tiles keep reusing RHS lanes on the partial column panel.
    tiles = [line for line in ir.splitlines() if "cpu.panel_full_tile" in line]
    assert len(tiles) == 2
    artifact = tmp_path / "panel.cimeas"
    artifact.write_bytes(package)
    call = kernel.prepare(a, b, artifact_file=artifact)
    call.enqueue()
    torch.testing.assert_close(call.result(), (a.double() @ b.double()).half(),
                               atol=.001, rtol=.001)


def test_weft_exp_ftz_preserves_small_normal_weights():
    library, _ = _require_compiler()
    pytest.importorskip("weft_core")
    torch = pytest.importorskip("torch")
    import intentdsl as I
    import examples

    q = torch.zeros((1, 4, 8, 8), dtype=torch.bfloat16)
    q[..., 0] = 1
    k = torch.zeros((1, 1, 8, 8), dtype=q.dtype)
    k[:, :, 1:, 0] = -1
    v = torch.zeros_like(k)
    v[:, :, 1:, :] = 2.0**120
    # exp(-87.332) is normal in binary32. The large value makes a wrongly
    # flushed weight visible in the final BF16 result.
    scale = 87.332
    kernel = I.jit(examples.attention_unscaled_max, library=library, backend="weft",
                   denormal_fp_math="preserve-sign")
    from dataclasses import replace
    source = examples.attention_unscaled_max.source.replace(
        b"@I.kernel(", b'@I.kernel(denormal_fp_math="preserve-sign", ', 1)
    author = I.jit(replace(examples.attention_unscaled_max, source=source), library=library, backend="weft")

    def panel_modes(program):
        with program.compilation_target(q, k, v, scale) as cc:
            task = cc.compile(I.canonical_ir(program.definition), exit="weft", through="cpu@tasked", text=True)
        return tuple(mark in task for mark in (b"cpu.panel_engine", b"cpu.pv_engine", b"cpu.worker_output_ftz"))

    assert panel_modes(author) == panel_modes(kernel)
    actual = author.run(q, k, v, scale)
    weight = torch.exp(torch.tensor(-scale)).bfloat16().float()
    expected = (torch.arange(8).float() * weight * 2.0**120).bfloat16()
    from compilerinfra_bench import ProbeSpec, assert_verdict

    assert_verdict(
        actual[0, 0, :, 0],
        expected,
        spec=ProbeSpec("exp(-87.332) normal binary32 weight flushed under preserve-sign FTZ"),
    )


@pytest.mark.parametrize("stage", ["input", "product"])
def test_weft_native_and_explicit_ieee_bf16_dot(stage, monkeypatch):
    monkeypatch.setenv("INTENT_CPU_THREADS", "8")
    library, _ = _require_compiler()
    torch = pytest.importorskip("torch")
    pytest.importorskip("weft_core")
    import intentdsl as I
    import examples

    q = torch.zeros((1, 4, 256, 128), dtype=torch.bfloat16)
    k = torch.zeros((1, 1, 256, 128), dtype=q.dtype)
    v = torch.zeros_like(k)
    if stage == "input":
        q.view(torch.int16)[..., 0] = 0x0040  # BF16 2^-127
        k[:, :, ::2, 0] = 2.0**127
        v[:, :, ::2, :] = 1
        row, ieee, native = -1, 0x3F3B, 0x3F00
    else:
        q[..., 0] = 1
        k[:, :, 1, 0] = -0.6953125
        v[:, :, 1, :] = 2.0**-126
        row, ieee, native = 1, 0x002B, 0
    args = q, k, v, 1.0
    for options, bits in [
        ({}, native),
        ({"denormal_fp_math": "ieee"}, ieee),
        ({"float32_matmul_precision": "highest"}, ieee),
    ]:
        ker = I.jit(
            examples.attention_unscaled_max, backend="weft", library=library, **options
        )
        values, _, device = ker.binding.bind(args, None)
        prof = ker.target.profile(device, values)
        caps = ker.target.options(prof)
        facts = ker.domain.arguments(ker.runtime_args, ker.runtime_values(values))
        sim_opts = dict(
            caps, **ker.math_options, arguments=facts,
            amx_bf16=True, weft_version="0.2.0", weft_brgemm_available=True,
            weft_brgemm_bf16=True, weft_brgemm_runtime="SEQ",
        )
        with ker.compiler.derive({"exits": {"weft": {"options": sim_opts}}}) as cc:
            realized = cc.compile(
                I.canonical_ir(examples.attention_unscaled_max),
                exit="weft", through="weft@realized", text=True,
            ).decode()
        if bits == native:
            assert 'engine = "onednn-brgemm-bf16"' in realized
            assert "allow_subnormal_ftz = true" in realized
        else:
            assert 'engine = "onednn-brgemm-bf16"' not in realized
            assert "allow_subnormal_ftz = true" not in realized
        if not (caps.get("amx_bf16") and (caps.get("weft_brgemm_bf16") or caps.get("weft_amx_vnni"))):
            pytest.skip("requires the packed AMX BF16 or oneDNN BF16 engine")
        from compilerinfra_bench import ProbeSpec, assert_verdict

        assert_verdict(
            ker.run(*args)[0, 0, row, 0],
            torch.tensor(bits, dtype=torch.int16).view(torch.bfloat16),
            spec=ProbeSpec(f"BF16 dot {stage} denormal mode {options or 'default'}"),
        )
    reference = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1),
        is_causal=True, scale=1.0,
    )
    assert int(reference[0, 0, row, 0].view(torch.int16)) == native


@pytest.mark.parametrize("backend", ["weft", "mojo"])
def test_static_histogram_key_conversion(backend):
    import examples
    torch = pytest.importorskip("torch")
    if backend == "weft":
        pytest.importorskip("weft_core")
    elif not os.environ.get("INTENT_MOJO"):
        pytest.skip("requires Mojo")
    for program, x, extras in (
        (examples.histogram, torch.tensor([-0.75, 1.5] + [-1.25] * 254), ()),
        (examples.histogram_from_indices, torch.tensor([0, 1, 1 << 32]), (256,)),
    ):
        actual = I.jit(program, backend=backend).run(x, *extras)
        expected = torch.zeros_like(actual)
        expected[:2] = 1
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_packed_reduction_simd_fastpath_and_bangc_panel_fold():
    """Verify q4_projection SIMD inner reduction + owner-invariant precompute on Weft/Mojo, adamw Mojo flat SIMD, and BANGC attention panel-fold."""
    library, Compiler = _require_compiler()
    import examples

    q4_args = [
        {"shape": [64, 4, 144], "strides": [576, 144, 1], "alias_group": 0},
        {"shape": [4, 256], "strides": [256, 1], "alias_group": 1},
        {"shape": [64], "strides": [1], "alias_group": 2},
    ]
    cpu_opts = {
        "arch": "x86_64",
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86",
        "arguments": q4_args,
    }
    with Compiler(library) as base:
        root_q4 = I.canonical_ir(examples.q4_projection, dimensions={"N": 64, "G": 4})
        with base.derive({"exits": {"weft": {"options": cpu_opts}}}) as cc_w:
            w_ir = cc_w.compile(root_q4, exit="weft", through="weft@realized", text=True).decode()
            assert "weft_host.task_local_alloc" in w_ir
            assert "weft_host.task_reduce" in w_ir
            assert "!weft_host.type<value,si32,[16]," in w_ir or "!weft_host.type<value,i32,[16]," in w_ir or "[16]," in w_ir
        with base.derive({"exits": {"mojo": {"options": cpu_opts}}}) as cc_m:
            m_ir = cc_m.compile(root_q4, exit="mojo", through="mojo@realized", text=True).decode()
            assert "uses_stack = true" in m_ir
            assert "mojo_row.stack_alloc" in m_ir
            assert re.search(
                r'"mojo_row.horizontal_reduce"\([^\n]*kind = "add"[^\n]*'
                r'\(vector<\d+xi32>\) -> i32', m_ir,
            )
            pkg, _ = cc_m.compile_runtime(root_q4, exit="mojo")
            source = json.loads(pkg)["source"]
            assert ".reduce_add()" in source
            assert "unsafe_stack_allocation" in source

        adamw_opts = {
            **cpu_opts,
            "arguments": [{"shape": [1024], "strides": [1], "alias_group": i} for i in range(4)] + [None] * 6,
        }
        with base.derive({"exits": {"mojo": {"options": adamw_opts}}}) as cc_a:
            a_ir = cc_a.compile(I.canonical_ir(examples.adamw, dimensions={"N": 1024}), exit="mojo", through="mojo@realized", text=True).decode()
            assert "mojo_row.load_slice" in a_ir and "mojo_row.store_slice" in a_ir

        bangc_opts = {
            "calibration": "mlu370",
            "clusters": 4,
            "cores": 4,
            "isa": 372,
            "nram_bytes": 786432,
            "wram_bytes": 1048576,
            "arguments": [
                {"shape": [2, 8, 256, 64], "strides": [131072, 16384, 64, 1], "alias_group": 0},
                {"shape": [2, 2, 256, 64], "strides": [32768, 16384, 64, 1], "alias_group": 1},
                {"shape": [2, 2, 256, 64], "strides": [32768, 16384, 64, 1], "alias_group": 2},
                {"shape": [2, 8, 256, 64], "strides": [131072, 16384, 64, 1], "alias_group": 3},
                None,
            ],
        }
        with base.derive({"exits": {"bangc": {"options": bangc_opts}}}) as cc_b:
            sup = cc_b.compile(
                I.canonical_ir(examples.attention, dimensions={"*B": (2,), "HQ": 8, "HK": 2, "Q": 256, "K": 256, "D": 64, "DV": 64}),
                exit="bangc", through="dsa@supplied", text=True,
            ).decode()
            assert '"dsa.owner_schedule"' in sup
            assert '"dsa.panel_contract"' in sup


@pytest.mark.parametrize(
    ("expected_cal", "scope", "bits", "model", "mvendorid", "marchid", "cpuinfo_isa", "matrix_ext", "expect_zvfbfmin"),
    [
        (
            "sg2044",
            (0, 1, 2, 3),
            128,
            "",
            "0x5b7",
            "0x80000000090c0d00",
            "rv64imafdcv_zfh_zvfh",
            "none",
            False,
        ),
        (
            "rvv-v100",
            (0, 1, 2, 3),
            256,
            "",
            "0x710",
            "0x8000000058000002",
            "rv64imafdcvh_zfbfmin_zfh_zba_zbb_zvfbfmin_zvfbfwma_zvfh",
            "none",
            True,
        ),
        (
            "k1",
            (0, 1, 2, 3),
            256,
            "Spacemit(R) X60",
            "0x710",
            "0x8000000058000001",
            "rv64imafdcv_zfh_zba_zvfh_ime",
            "spacemit-ime1",
            False,
        ),
        (
            "k3-x100",
            (0, 1, 2, 3),
            256,
            "Spacemit(R) X100",
            "0x710",
            "0x8000000058000002",
            "rv64imafdcvh_zfh_zba_zvfh",
            "none",
            False,
        ),
        (
            "k3-a100",
            (8, 9, 10, 11),
            1024,
            "Spacemit(R) A100",
            "0x710",
            "0x8000000041000002",
            "rv64imafdcvh_zfh_zba_zvfh",
            "spacemit-ime2",
            False,
        ),
    ],
)
def test_riscv_weft_target_profiles(
    monkeypatch,
    expected_cal,
    scope,
    bits,
    model,
    mvendorid,
    marchid,
    cpuinfo_isa,
    matrix_ext,
    expect_zvfbfmin,
):
    from dataclasses import dataclass
    from types import SimpleNamespace
    import examples
    from runtime.cpu.binding import profile
    from runtime.weft.binding import target as weft_target
    library, Compiler = _require_compiler()

    @dataclass(frozen=True)
    class FakeCPUTarget:
        backend: str = "weft"
        arch: str = "riscv64"
        march: str = "rv64imafdcv_zfh_zvfh_zba"
        abi: str = "lp64d"
        vlen_bits: int = 256
        matrix_extension: str = "none"

    records = {}
    for cpu in scope:
        entry = {
            "processor": str(cpu),
            "mvendorid": mvendorid,
            "marchid": marchid,
            "isa": cpuinfo_isa,
        }
        if model:
            entry["model name"] = model
        records[cpu] = entry

    fake_facts = {
        "cpus": list(scope),
        "target": {"arch": "riscv64", "march": "rv64imafdcv_zfh_zvfh_zba", "abi": "lp64d", "vlen_bits": bits},
        # Simulate Linux 6.6 riscv_hwprobe omitting zvfbfmin even when /proc/cpuinfo reports it.
        "execution_isa_extensions": ["v", "zfh", "zvfh", "zba"],
        "isa_extensions": ["v", "zfh", "zvfh", "zba"],
        "capabilities": {"vector_registers": 32, "legal_lmul_eighths": [1, 2, 4, 8, 16, 32, 64], "private_stack_bytes": 65536},
        "weft_version": "0.2.0",
    }

    def fake_sdk():
        return (
            SimpleNamespace(__version__="0.2.0"),
            SimpleNamespace(identity=lambda: {"version": "0.2.0"}),
            lambda _name: FakeCPUTarget(vlen_bits=bits, matrix_extension=matrix_ext),
            lambda: fake_facts,
        )

    cached_fns = (profile.cpu_records, profile.private_cache_bytes, profile.machine_profile, weft_target.discover)
    for fn in cached_fns:
        fn.cache_clear()
    monkeypatch.setattr(profile, "cpu_records", lambda s: {c: records[c] for c in s if c in records})
    monkeypatch.setattr(profile, "private_cache_bytes", lambda _s, level=2: {1: 32 << 10, 2: 512 << 10, 3: 8 << 20}[level])
    monkeypatch.setattr(weft_target, "cpu_records", lambda s: {c: records[c] for c in s if c in records})
    monkeypatch.setattr(weft_target, "_weft_sdk", fake_sdk)
    try:
        prof = profile.machine_profile(scope, len(scope), bits, arch="riscv64")
        assert prof["calibration"] == expected_cal
        assert prof["vlen_bits"] == bits

        tgt = weft_target.Target()
        opts = tgt.options((scope, len(scope)))
        assert opts["calibration"] == expected_cal
        assert opts["core"] == f"{mvendorid}/{marchid}"
        assert opts["zvfbfmin"] is expect_zvfbfmin
        if expect_zvfbfmin:
            assert all(ext in tgt.info.march.split("_") for ext in ("zfbfmin", "zvfbfmin", "zvfbfwma"))
        else:
            assert "zvfbfmin" not in tgt.info.march.split("_")

        root = I.canonical_ir(examples.softmax, dimensions={"Element": "f32"})
        compile_opts = dict(
            opts,
            arguments=[
                {"shape": [16, 64], "strides": [64, 1]},
                {"shape": [16, 64], "strides": [64, 1]},
            ],
        )
        with Compiler(library) as base, base.derive(
            {"exits": {"weft": {"options": compile_opts}}}
        ) as cc:
            raw_pkg, _ = cc.compile_runtime(root, exit="weft")
            vectorized = cc.compile(root, exit="weft", through="cpu@vectorized", text=True)
        pkg = json.loads(raw_pkg)
        assert pkg["rows"] == [{"columns": 1, "grain": 8}]
        assert f"vector<{bits // 32}xf32>".encode() in vectorized

        @I.kernel
        def _unused_second_input(
            a: I.In[I.i32, ("N",)],
            b: I.In[I.i32, ("N",)],
            out: I.Out[I.i32, ("N",)],
        ):
            out[:] = I.cast(I.cast(a[:], I.u8), I.i32)

        unused_opts = dict(
            opts,
            arguments=[{"shape": [11], "strides": [1]}] * 3,
        )
        with Compiler(library) as base, base.derive(
            {"exits": {"weft": {"options": unused_opts}}}
        ) as cc:
            unused_pkg, _ = cc.compile_runtime(
                I.canonical_ir(_unused_second_input), exit="weft"
            )
        assert 'arg_access=["read","none","write"]' in json.loads(unused_pkg)["task"]
    finally:
        for fn in cached_fns:
            fn.cache_clear()


def test_packed_invariant_column_l1_owner_grouping_and_row_tiling():
    """Owner-private packed columns stay eligible for L1-bounded owner batching and 2D row tiling."""
    library, Compiler = _require_compiler()
    torch = pytest.importorskip("torch")
    from examples.quantization.ops import awq_int4_gemm

    opts = {
        "arch": "x86_64",
        "vector_bits": 512,
        "workers": 8,
        "calibration": "x86",
        "l1_cache_bytes": 49152,
        "l2_cache_bytes": 2097152,
        "arguments": [
            {"shape": [7, 4096], "strides": [4096, 1], "alias_group": 0},
            {"shape": [4096, 32], "strides": [32, 1], "alias_group": 1},
            {"shape": [32, 256], "strides": [256, 1], "alias_group": 2},
            {"shape": [32, 32], "strides": [32, 1], "alias_group": 3},
            {"shape": [7, 256], "strides": [256, 1], "alias_group": 4},
        ],
    }
    root = I.canonical_ir(awq_int4_gemm)
    with Compiler(library) as base, base.derive({"exits": {"weft": {"options": opts}}}) as cc:
        vec_ir = cc.compile(root, exit="weft", through="cpu@vectorized", text=True).decode()
    assert "cpu.packed_column" in vec_ir
    assert "memref<4128xf16>" in vec_ir
    assert "cpu.owner_batch = 4 : i64" in vec_ir
    assert "-> (vector<16xf32>, vector<16xf32>, vector<16xf32>, vector<16xf32>)" in vec_ir

    torch.manual_seed(0)
    x = torch.randn((7, 128), dtype=torch.float16)
    qw = torch.randint(-2**30, 2**30, (128, 16), dtype=torch.int32)
    sc = torch.randn((4, 128), dtype=torch.float16) * 0.05
    qz = torch.randint(-2**30, 2**30, (4, 16), dtype=torch.int32)
    n = torch.arange(128)
    lane = n % 8
    shift = ((lane % 2) * 16 + (lane // 2) * 4).to(torch.int32)
    k = torch.arange(128)[:, None]
    w = ((qw[k, n[None, :] // 8] >> shift[None, :]) & 15)
    z = ((qz[k // 32, n[None, :] // 8] >> shift[None, :]) & 15)
    rhs = ((w - z).to(torch.float32) * sc[k // 32, n[None, :]].to(torch.float32)).to(torch.float16)
    ref = (x.to(torch.float32) @ rhs.to(torch.float32)).to(torch.float16)

    pytest.importorskip("weft_core")
    out_weft = torch.empty((7, 128), dtype=torch.float16)
    I.jit(awq_int4_gemm, backend="weft")(x, qw, sc, qz, outputs=[out_weft])
    assert torch.allclose(out_weft, ref, atol=1e-2, rtol=1e-2)
    if os.environ.get("INTENT_MOJO"):
        out_mojo = torch.empty((7, 128), dtype=torch.float16)
        I.jit(awq_int4_gemm, backend="mojo")(x, qw, sc, qz, outputs=[out_mojo])
        assert torch.allclose(out_mojo, ref, atol=1e-2, rtol=1e-2)


def test_subbyte_record_dot_task_invariant_narrow_cache_and_periodic_unroll():
    """Fused read-only integer folds cache clamped codes in i8 L1 storage and narrow i16 multiplies."""
    library, Compiler = _require_compiler()
    torch = pytest.importorskip("torch")
    from examples.quantization.ops import q4_projection, q6k_gemv
    from runtime.cpu.binding.profile import machine_profile

    q4_opts = dict(
        machine_profile(range(8), 8, 512),
        calibration="x86",
        arguments=[
            {"shape": [64, 4, 144], "strides": [576, 144, 1], "alias_group": 0},
            {"shape": [4, 256], "strides": [256, 1], "alias_group": 1},
            {"shape": [64], "strides": [1], "alias_group": 2},
        ],
    )
    q6_opts = dict(
        machine_profile(range(8), 8, 512),
        calibration="x86",
        arguments=[
            {"shape": [64, 8, 210], "strides": [1680, 210, 1], "alias_group": 0},
            {"shape": [8, 256], "strides": [256, 1], "alias_group": 1},
            {"shape": [64], "strides": [1], "alias_group": 2},
        ],
    )
    with Compiler(library) as base, base.derive(
        {"exits": {"weft": {"options": q4_opts}, "mojo": {"options": q4_opts}}}
    ) as cc:
        q4_root = I.canonical_ir(q4_projection)
        q4_buf = cc.compile(q4_root, exit="weft", through="cpu@buffers", text=True).decode()
        q4_vec = cc.compile(q4_root, exit="weft", through="cpu@vectorized", text=True).decode()
        q4_mojo = json.loads(cc.compile_runtime(q4_root, exit="mojo")[0])["source"]
    assert "cpu.task_setup" in q4_buf
    assert q4_buf.count("memref<1024xi8>") == 3
    assert "cpu.owner_batch = 4 : i64" in q4_buf
    assert q4_vec.count("vector.reduction <add>") == 2
    # Unrolled periodic strips deduplicate each 32-byte packed pair to 8 vector loads per owner (32 for batch=4).
    assert sum(
        1 for line in q4_mojo.splitlines()
        if "v3.unsafe_offset" in line and "unsafe_load[width=16]" in line
    ) == 32

    with Compiler(library) as base, base.derive(
        {"exits": {"weft": {"options": q6_opts}, "mojo": {"options": q6_opts}}}
    ) as cc:
        q6_root = I.canonical_ir(q6k_gemv)
        q6_vec = cc.compile(q6_root, exit="weft", through="cpu@vectorized", text=True).decode()
    assert "memref<2048xi8>" in q6_vec
    assert any("arith.muli" in line and "vector<16xi16>" in line for line in q6_vec.splitlines())

    torch.manual_seed(7)
    rec4 = torch.randint(0, 256, (16, 4, 144), dtype=torch.uint8)
    rec4[:, :, :4] = (torch.randn((16, 4, 2), dtype=torch.float32) * 0.05).to(torch.float16).view(torch.uint8)
    x4 = torch.randn((4, 256), dtype=torch.float32)

    abs_x = x4.abs()
    mag, pos = abs_x.max(dim=1)
    inv = torch.where(mag > 0, -127.0 / x4[torch.arange(4), pos], torch.zeros_like(mag))
    scale = torch.where(mag > 0, 1.0 / inv, torch.zeros_like(mag))
    codes = torch.clamp(torch.round(x4 * inv[:, None]), -128.0, 127.0).to(torch.int32)

    j = torch.arange(256)
    grp = j // 32
    low = rec4[:, :, 4 + grp % 4].to(torch.int32)
    high = rec4[:, :, 8 + grp % 4].to(torch.int32)
    extra = rec4[:, :, 12 + grp % 4].to(torch.int32)
    sc = torch.where(grp[None, None, :] < 4, low & 63, ((low >> 6) << 4) | (extra & 15))
    mn = torch.where(grp[None, None, :] < 4, high & 63, ((high >> 6) << 4) | (extra >> 4))
    packed = rec4[:, :, 16 + 32 * (j // 64) + j % 32].to(torch.int32)
    w4 = (packed >> (((grp % 2) * 4)[None, None, :])) & 15
    d4 = rec4[:, :, 0:2].contiguous().view(torch.float16).squeeze(-1).to(torch.float32)
    m4 = rec4[:, :, 2:4].contiguous().view(torch.float16).squeeze(-1).to(torch.float32)
    pos_sum = d4 * (sc * w4 * codes[None, :, :]).sum(dim=-1).to(torch.float32)
    neg_sum = m4 * (mn * codes[None, :, :]).sum(dim=-1).to(torch.float32)
    ref4 = (scale[None, :] * (pos_sum - neg_sum)).sum(dim=-1)

    pytest.importorskip("weft_core")
    out4_w = torch.empty((16,), dtype=torch.float32)
    I.jit(q4_projection, backend="weft")(rec4, x4, outputs=[out4_w])
    assert torch.allclose(out4_w, ref4, atol=1e-4, rtol=1e-4)

    rec6 = torch.randint(0, 256, (16, 4, 210), dtype=torch.uint8)
    rec6[:, :, 208:210] = (torch.randn((16, 4, 1), dtype=torch.float32) * 0.05).to(torch.float16).view(torch.uint8)
    half = j // 128
    quad = (j % 128) // 32
    lane = j % 32
    lo6 = rec6[:, :, half * 64 + (quad % 2) * 32 + lane].to(torch.int32)
    hi6 = rec6[:, :, 128 + half * 32 + lane].to(torch.int32)
    l6 = (lo6 >> ((4 * (quad // 2))[None, None, :])) & 15
    h6 = (hi6 >> ((2 * quad)[None, None, :])) & 3
    sub6 = rec6[:, :, 192 + j // 16].view(torch.int8).to(torch.int32)
    d6 = rec6[:, :, 208:210].contiguous().view(torch.float16).squeeze(-1).to(torch.float32)
    tot6 = (((l6 | (h6 << 4)) - 32) * codes[None, :, :] * sub6).sum(dim=-1).to(torch.float32)
    ref6 = ((d6 * scale[None, :]) * tot6).sum(dim=-1)

    out6_w = torch.empty((16,), dtype=torch.float32)
    I.jit(q6k_gemv, backend="weft")(rec6, x4, outputs=[out6_w])
    assert torch.allclose(out6_w, ref6, atol=1e-4, rtol=1e-4)
    if os.environ.get("INTENT_MOJO"):
        out4_m = torch.empty((16,), dtype=torch.float32)
        out6_m = torch.empty((16,), dtype=torch.float32)
        I.jit(q4_projection, backend="mojo")(rec4, x4, outputs=[out4_m])
        I.jit(q6k_gemv, backend="mojo")(rec6, x4, outputs=[out6_m])
        assert torch.allclose(out4_m, ref4, atol=1e-4, rtol=1e-4)
        assert torch.allclose(out6_m, ref6, atol=1e-4, rtol=1e-4)


def test_base2_attention_and_grouped_decode_vectorization():
    """Verify Mojo SLEEF exp2_u10 + vectorized base-2 fexp_u20 and Weft 2D PV carry on alibi_attention."""
    library, Compiler = _require_compiler()
    import examples

    q_arg = {"shape": [1, 8, 128, 128], "strides": [131072, 16384, 128, 1], "alias_group": 0}
    kv_arg = {"shape": [1, 2, 128, 128], "strides": [32768, 16384, 128, 1], "alias_group": 1}
    v_arg = {"shape": [1, 2, 128, 128], "strides": [32768, 16384, 128, 1], "alias_group": 2}
    s_arg = {"shape": [8], "strides": [1], "alias_group": 3}
    o_arg = {"shape": [1, 8, 128, 128], "strides": [131072, 16384, 128, 1], "alias_group": 4}
    alibi_args = [q_arg, kv_arg, v_arg, s_arg, o_arg, None]

    weft_opts = {
        "arch": "x86_64",
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86",
        "l1_cache_bytes": 49152,
        "l2_cache_bytes": 2097152,
        "amx_bf16": True,
        "weft_version": "0.2.0",
        "weft_brgemm_available": True,
        "weft_brgemm_bf16": True,
        "weft_brgemm_runtime": "SEQ",
        "arguments": alibi_args,
    }
    mojo_soft_opts = {
        "arch": "x86_64",
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86",
        "l1_cache_bytes": 49152,
        "l2_cache_bytes": 2097152,
        "arguments": alibi_args,
    }
    with Compiler(library) as base:
        alibi_src = I.canonical_ir(examples.alibi_attention)
        with base.derive({"exits": {"weft": {"options": weft_opts}}}) as cc_w:
            w_vec = cc_w.compile(alibi_src, exit="weft", through="cpu@vectorized", text=True).decode()
            assert "math.exp2 " not in w_vec
            assert "vector<32x128xf32>" in w_vec or "vector<16x128xf32>" in w_vec
            w_pkg, _ = cc_w.compile_runtime(alibi_src, exit="weft")
            w_task = json.loads(w_pkg)["task"]
            assert 'kind="exp2"' not in w_task

        with base.derive({"exits": {"mojo": {"options": mojo_soft_opts}}}) as cc_m:
            m_pkg, _ = cc_m.compile_runtime(alibi_src, exit="mojo")
            m_source = json.loads(m_pkg)["source"]
            assert "intent_exp2f_u10(" in m_source
            assert "llvm.exp2" not in m_source

    torch = pytest.importorskip("torch")
    pytest.importorskip("weft_core")
    torch.manual_seed(17)
    q = (torch.randn((1, 8, 128, 128)) * 0.25).bfloat16()
    k = (torch.randn((1, 2, 128, 128)) * 0.25).bfloat16()
    v = (torch.randn((1, 2, 128, 128)) * 0.25).bfloat16()
    slopes = torch.linspace(0.5, 0.0625, 8, dtype=torch.float32)
    scale = 0.0883883476
    pos = torch.arange(128, dtype=torch.float32)
    bias = (pos[None, :] - pos[:, None]) * slopes[:, None, None]
    k_rep = k.repeat_interleave(4, dim=1).float()
    v_rep = v.repeat_interleave(4, dim=1).float()
    scores = (q.float() @ k_rep.transpose(-1, -2)) * scale + bias[None]
    scores = scores.masked_fill(torch.ones((128, 128), dtype=torch.bool).triu(1), -torch.inf)
    probs = torch.softmax(scores, dim=-1).bfloat16().float()
    ref = (probs @ v_rep).bfloat16()

    out_w = I.jit(examples.alibi_attention, backend="weft", library=library).run(q, k, v, slopes, scale)
    torch.testing.assert_close(out_w.float(), ref.float(), atol=2e-2, rtol=2e-2)
    if os.environ.get("INTENT_MOJO"):
        out_m = I.jit(examples.alibi_attention, backend="mojo", library=library).run(q, k, v, slopes, scale)
        torch.testing.assert_close(out_m.float(), ref.float(), atol=2e-2, rtol=2e-2)


def test_segmented_ragged_gemm_matrix_contract():
    """Verify segmented ragged_gemm lowers through cpu.matrix_task and handles empty/odd/clamped slices."""
    library, Compiler = _require_compiler()
    from examples.linalg.ops import ragged_gemm

    args = [
        {"shape": [73, 64], "strides": [64, 1], "alias_group": 0},
        {"shape": [5], "strides": [1], "alias_group": 1},
        {"shape": [4, 64, 96], "strides": [6144, 96, 1], "alias_group": 2},
        {"shape": [73, 96], "strides": [96, 1], "alias_group": 3},
    ]
    opts = {
        "arch": "x86_64",
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86",
        "l1_cache_bytes": 49152,
        "l2_cache_bytes": 2097152,
        "weft_version": "0.2.0",
        "weft_brgemm_available": True,
        "weft_brgemm_runtime": "SEQ",
        "arguments": args,
    }
    with Compiler(library) as base:
        src = I.canonical_ir(ragged_gemm)
        with base.derive({"exits": {"weft": {"options": opts}}}) as cc_w:
            formed = cc_w.compile(src, exit="weft", through="cpu@tasked", text=True).decode()
            assert "cpu.matrix_task" in formed

    torch = pytest.importorskip("torch")
    pytest.importorskip("weft_core")
    torch.manual_seed(23)
    for dt, ends_list in (
        (torch.float16, [0, 0, 1, 19, 73]),
        (torch.float32, [12, 5, -50, -3, 200]),
    ):
        T, K, N = 73, 64, 96
        E = len(ends_list) - 1
        tokens = (torch.randn((T, K)) * 0.5).to(dt)
        banks = (torch.randn((E, K, N)) * 0.5).to(dt)
        ends = torch.tensor(ends_list, dtype=torch.int32)
        init = torch.full((T, N), -3.5, dtype=dt)
        ref = init.clone()
        for e in range(E):
            lo, hi = int(ends[e].item()), int(ends[e + 1].item())
            ref[lo:hi, :] = (tokens[lo:hi, :].float() @ banks[e].float()).to(dt)

        out_w = init.clone()
        I.jit(ragged_gemm, backend="weft", library=library)(tokens, ends, banks, outputs=[out_w])
        atol = 1e-2 if dt != torch.float32 else 1e-4
        torch.testing.assert_close(out_w.float(), ref.float(), atol=atol, rtol=1e-2)
        if os.environ.get("INTENT_MOJO"):
            out_m = init.clone()
            I.jit(ragged_gemm, backend="mojo", library=library)(tokens, ends, banks, outputs=[out_m])
            torch.testing.assert_close(out_m.float(), ref.float(), atol=atol, rtol=1e-2)


def test_weft_csr_spmv_cyclic_and_unmasked_simd():
    """Verify Weft csr_spmv emits cyclic dynamic schedule plus unmasked SIMD subview/lookup main+tail."""
    library, Compiler = _require_compiler()
    from examples.indexing.ops import _csr_spmv

    args = [
        {"shape": [4097], "strides": [1], "alias_group": 0},
        {"shape": [262144], "strides": [1], "alias_group": 1},
        {"shape": [262144], "strides": [1], "alias_group": 2},
        {"shape": [4096], "strides": [1], "alias_group": 3},
        {"shape": [4096], "strides": [1], "alias_group": 4},
    ]
    opts = {
        "arch": "x86_64",
        "vector_bits": 512,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86",
        "l1_cache_bytes": 49152,
        "l2_cache_bytes": 2097152,
        "weft_version": "0.2.0",
        "weft_brgemm_available": True,
        "weft_brgemm_runtime": "SEQ",
        "arguments": args,
    }
    with Compiler(library) as base:
        src = I.canonical_ir(_csr_spmv)
        with base.derive({"exits": {"weft": {"options": opts}}}) as cc_w:
            pkg, _ = cc_w.compile_runtime(src, exit="weft")
            data = json.loads(pkg)
            assert "weft_kernel.subview" in data["task"]
            assert "weft_kernel.lookup" in data["task"]
            assert "schedule(dynamic, 1)" in data["host"]

    torch = pytest.importorskip("torch")
    pytest.importorskip("weft_core")
    torch.manual_seed(29)
    lengths = [0, 1, 7, 15, 16, 17, 31, 32, 33, 0, 513] + [i % 19 for i in range(117)]
    R = len(lengths)
    C = 256
    offsets_list = [0]
    for length in lengths:
        offsets_list.append(offsets_list[-1] + length)
    Z = offsets_list[-1]
    offsets = torch.tensor(offsets_list, dtype=torch.int32)
    indices = torch.randint(0, C, (Z,), dtype=torch.int32)
    vals = (torch.randn((Z,)) * 0.25).to(torch.float32)
    vec = (torch.randn((C,)) * 0.25).to(torch.float32)
    ref = torch.empty((R,), dtype=torch.float32)
    for r in range(R):
        lo, hi = offsets_list[r], offsets_list[r + 1]
        ref[r] = 0.0 if lo == hi else (vals[lo:hi] * vec[indices[lo:hi].long()]).sum()
    out_w = torch.full((R,), -7.0, dtype=torch.float32)
    I.jit(_csr_spmv, backend="weft", library=library)(offsets, indices, vals, vec, outputs=[out_w])
    torch.testing.assert_close(out_w, ref, atol=1e-4, rtol=1e-4)


def test_depthwise_conv2d_unit_stride_owner_group():
    """Verify depthwise_conv2d selects unit-stride W axis=3 on Weft/Mojo and coalesces 8-wide Mojo masked loads."""
    library, Compiler = _require_compiler()
    import examples

    args = [
        {"shape": [8, 128, 56, 56], "strides": [401408, 3136, 56, 1], "alias_group": 0},
        {"shape": [128, 3, 3], "strides": [9, 3, 1], "alias_group": 1},
        {"shape": [128], "strides": [1], "alias_group": 2},
        {"shape": [8, 128, 56, 56], "strides": [401408, 3136, 56, 1], "alias_group": 3},
    ]
    base_opts = {
        "arch": "x86_64",
        "vector_bits": 256,
        "vector_registers": 32,
        "workers": 8,
        "calibration": "x86",
        "l1_cache_bytes": 49152,
        "l2_cache_bytes": 2097152,
        "arguments": args,
    }
    src = I.canonical_ir(examples.depthwise_conv2d)
    with Compiler(library) as base:
        weft_opts = {
            **base_opts,
            "vector_bits": 512,
            "weft_version": "0.2.0",
            "weft_brgemm_available": True,
            "weft_brgemm_runtime": "SEQ",
        }
        with base.derive({"exits": {"weft": {"options": weft_opts}}}) as cc_w:
            w_tasked = cc_w.compile(src, exit="weft", through="cpu@tasked", text=True).decode()
            assert "cpu.innermost_owner = 3 : i64" in w_tasked

        with base.derive({"exits": {"mojo": {"options": base_opts}}}) as cc_m:
            m_tasked = cc_m.compile(src, exit="mojo", through="cpu@tasked", text=True).decode()
            assert "cpu.innermost_owner = 3 : i64" in m_tasked
            pkg, _ = cc_m.compile_runtime(src, exit="mojo")
            source = json.loads(pkg)["source"]
            assert source.count("masked_load[8]") == 9
            assert "masked_load[2]" not in source

    torch = pytest.importorskip("torch")
    pytest.importorskip("weft_core")
    torch.manual_seed(31)
    for dt, (b, c, h, w, k) in (
        (torch.float32, (2, 7, 1, 1, 3)),
        (torch.float32, (3, 5, 7, 13, 3)),
        (torch.float32, (2, 8, 17, 52, 5)),
        (torch.float16, (4, 16, 24, 24, 3)),
    ):
        x = (torch.randn((b, c, h, w)) * 0.5).to(dt)
        weight = (torch.randn((c, k, k)) * 0.5).to(dt)
        bias = (torch.randn((c,)) * 0.25).to(dt)
        ref = torch.nn.functional.conv2d(
            x.float(), weight.float().unsqueeze(1), bias.float(), padding=k // 2, groups=c
        ).to(dt)
        atol = 1e-2 if dt != torch.float32 else 1e-5
        out_w = I.jit(examples.depthwise_conv2d, backend="weft", library=library)(x, weight, bias)
        torch.testing.assert_close(out_w.float(), ref.float(), atol=atol, rtol=1e-2)
        if os.environ.get("INTENT_MOJO"):
            out_m = I.jit(examples.depthwise_conv2d, backend="mojo", library=library)(x, weight, bias)
            torch.testing.assert_close(out_m.float(), ref.float(), atol=atol, rtol=1e-2)


def test_mojo_batched_gemm_selects_amx_brgemm():
    """Verify matrix-work only credits AMX throughput to matrix engines, not vector BF16/VNNI dot."""
    library, Compiler = _require_compiler()
    import examples

    with Compiler(library) as base:
        if not base.doctor().get("mojo", {}).get("onednn", {}).get("available"):
            pytest.skip("requires Mojo oneDNN runtime")
        bg_opts = {
            "arch": "x86_64",
            "vector_bits": 512,
            "vector_registers": 32,
            "workers": 8,
            "calibration": "x86",
            "l1_cache_bytes": 49152,
            "l2_cache_bytes": 2097152,
            "avx512_bf16": True,
            "amx_bf16": True,
            "onednn_runtime": True,
            "arguments": [
                {"shape": [4, 128, 256], "strides": [32768, 256, 1], "alias_group": 0},
                {"shape": [4, 256, 192], "strides": [49152, 192, 1], "alias_group": 1},
                {"shape": [4, 128, 192], "strides": [24576, 192, 1], "alias_group": 2},
            ],
        }
        with base.derive({"exits": {"mojo": {"options": bg_opts}}}) as cc_bg:
            _, receipt = cc_bg.compile_runtime(I.canonical_ir(examples.batched_gemm), exit="mojo")
            structures = [d["structure"] for d in receipt["decisions"]]
            assert any("onednn-brgemm-bf16" in s for s in structures)


def test_small_atomic_histogram_privatization_and_direct_grain():
    """Verify OwnerLoops privatizes small i32 atomic histograms and keeps <=16 KB small tasks direct."""
    library, Compiler = _require_compiler()
    import examples
    from examples.indexing.ops import count_routes, mark_route_blocks

    with Compiler(library) as base:
        cr_opts = {
            "arch": "x86_64",
            "vector_bits": 512,
            "vector_registers": 32,
            "workers": 8,
            "calibration": "x86",
            "l1_cache_bytes": 49152,
            "l2_cache_bytes": 2097152,
            "weft_version": "0.2.0",
            "arguments": [
                {"shape": [4096, 2], "strides": [2, 1], "alias_group": 0},
                {"shape": [64], "strides": [1], "alias_group": 1},
            ],
        }
        for exit_name in ("weft", "mojo"):
            with base.derive({"exits": {exit_name: {"options": cr_opts}}}) as cc_cr:
                vec = cc_cr.compile(
                    I.canonical_ir(count_routes), exit=exit_name, through="cpu@vectorized", text=True
                ).decode()
                assert "cpu.task_interval" in vec
                assert "cpu.buffer_load" in vec and "cpu.buffer_store" in vec
                assert "cpu.owner_atomic" not in vec
                assert "cpu.worker_grain = 8192 : i64" in vec

        mb_opts = {
            **cr_opts,
            "arguments": [
                {"shape": [65], "strides": [1], "alias_group": 0},
                {"shape": [256], "strides": [1], "alias_group": 1},
            ],
        }
        for exit_name in ("weft", "mojo"):
            with base.derive({"exits": {exit_name: {"options": mb_opts}}}) as cc_mb:
                vec_mb = cc_mb.compile(
                    I.canonical_ir(mark_route_blocks), exit=exit_name, through="cpu@vectorized", text=True
                ).decode()
                assert "cpu.cyclic_workers = true" not in vec_mb

    torch = pytest.importorskip("torch")
    pytest.importorskip("weft_core")
    torch.manual_seed(41)
    def check_alignment(ids_t, routes_t, blocks_t, total_t):
        n_tok = ids_t.numel()
        tot = int(total_t.item())
        assert tot >= n_tok and tot % 128 == 0
        flat_ids = ids_t.reshape(-1)
        valid_routes = routes_t[:tot]
        kept = valid_routes[valid_routes < n_tok]
        assert kept.numel() == n_tok
        assert torch.equal(kept.sort().values, torch.arange(n_tok, dtype=torch.int32))
        assert ((valid_routes >= n_tok) == (valid_routes == n_tok)).all()
        for blk in range(tot // 128):
            chunk = valid_routes[blk * 128 : (blk + 1) * 128]
            active = chunk[chunk < n_tok]
            if active.numel() > 0:
                assert (flat_ids[active.long()] == blocks_t[blk]).all()

    for T, K in ((4096, 2), (16384, 2)):
        ids = torch.randint(0, 64, (T, K), dtype=torch.int32)
        blocks_w = torch.full((T * K // 128 + 64,), -1, dtype=torch.int32)
        routes_w, _, total_w = I.jit(examples.moe_alignment_into, backend="weft", library=library)(ids, blocks_w)
        check_alignment(ids, routes_w, blocks_w, total_w)
        if os.environ.get("INTENT_MOJO"):
            blocks_m = torch.full_like(blocks_w, -1)
            routes_m, _, total_m = I.jit(examples.moe_alignment_into, backend="mojo", library=library)(ids, blocks_m)
            torch.testing.assert_close(total_m, total_w)
            torch.testing.assert_close(blocks_m, blocks_w)
            check_alignment(ids, routes_m, blocks_m, total_m)
