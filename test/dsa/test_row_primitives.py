"""Regression tests for DSA row scan and compaction lowering."""

import json
from compilerinfra import Compiler
from conftest import resolve_compiler_library
import intentdsl as I
from examples.attention.forward import sliding_window_attention
from examples.elementwise.ops import dropout, transpose
from examples.indexing.ops import cumsum, embedding, embedding_bag_rows, nonzero
from examples.recurrences.ops import causal_convolution
from examples.reductions.ops import (
    batch_norm_training,
    group_affine_gradient,
    group_input_gradient,
    layer_norm_welford,
    qk_norm_rope,
    rms_norm_input_grad,
    rms_norm_weight_grad,
)


@I.kernel
def _nonzero_i32(
    values: I.In[I.i32, ("M", "N")],
    indices: I.Out[I.i32, ("M", "N")],
    counts: I.Out[I.i32, ("M",)],
):
    for r in I.parallel(values.dim(0)):
        keep = values[r, :] != I.i32(0)
        ones = I.cast(keep, I.i32)
        ranks = I.cumsum(ones, axis=0, inclusive=False)
        cols = I.indices(I.domain(0, values.dim(1)))
        indices[r, :] = I.i32(-1)
        I.scatter_unique(indices, (r, ranks), I.cast(cols, I.i32), valid=keep)
        counts[r] = I.sum(ones, axis=0)


def _mlu370_options(shapes, **extra):
    args = []
    for shape in shapes:
        if shape is None:
            args.append(None)
            continue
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


def test_row_compaction_promotes_to_stable_filter_with_scalar_fallback():
    with Compiler(resolve_compiler_library()) as base:
        wide_ir = I.canonical_ir(nonzero, dimensions={"M": 64, "N": 4096})
        wide_opts = _mlu370_options([(64, 4096), (64, 4096), (64,)])
        with base.derive({"exits": {"bangc": {"options": wide_opts}}}) as wide_cc:
            dsa_ir = wide_cc.compile(
                wide_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            pkg = json.loads(wide_cc.compile(wide_ir, exit="bangc"))
        assert "dsa.member_ramp" in dsa_ir
        assert "dsa.stable_filter" in dsa_ir
        assert "i32_ramp(" in pkg["source"]
        assert "int " in pkg["source"] and "=filter_i32(" in pkg["source"]
        assert pkg["source"].count("GDRAM2NRAM") == 1

        i32_ir = I.canonical_ir(_nonzero_i32, dimensions={"M": 4, "N": 64})
        i32_opts = _mlu370_options([(4, 64), (4, 64), (4,)])
        with base.derive({"exits": {"bangc": {"options": i32_opts}}}) as i32_cc:
            i32_dsa = i32_cc.compile(
                i32_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            i32_pkg = json.loads(i32_cc.compile(i32_ir, exit="bangc"))
        assert "dsa.stable_filter" in i32_dsa
        assert "=filter_i32(" in i32_pkg["source"]

        tiny_ir = I.canonical_ir(nonzero, dimensions={"M": 3, "N": 5})
        tiny_opts = _mlu370_options([(3, 5), (3, 5), (3,)])
        with base.derive({"exits": {"bangc": {"options": tiny_opts}}}) as tiny_cc:
            tiny_dsa = tiny_cc.compile(
                tiny_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            tiny_pkg = json.loads(tiny_cc.compile(tiny_ir, exit="bangc"))
        assert "dsa.stable_filter" not in tiny_dsa
        assert "=filter_i32(" not in tiny_pkg["source"]


def test_tiled_transpose_and_batched_indexed_gather():
    with Compiler(resolve_compiler_library()) as base:
        t_ir = I.canonical_ir(transpose, dimensions={"M": 127, "N": 257})
        t_opts = _mlu370_options([(127, 257), (257, 127)])
        with base.derive({"exits": {"bangc": {"options": t_opts}}}) as t_cc:
            t_dsa = t_cc.compile(
                t_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            t_pkg = json.loads(t_cc.compile(t_ir, exit="bangc"))
        assert "dsa.transpose_panel" in t_dsa
        assert t_dsa.count("dsa.strided_transfer") == 2
        assert "transpose_tile_b16(" in t_pkg["source"]
        assert t_pkg["grid"] == [10, 1, 1]

        e_ir = I.canonical_ir(
            embedding, dimensions={"V": 1024, "D": 128, "T": 4096}
        )
        e_opts = _mlu370_options([(1024, 128), (4096,), (4096, 128)])
        with base.derive({"exits": {"bangc": {"options": e_opts}}}) as e_cc:
            e_dsa = e_cc.compile(
                e_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            e_pkg = json.loads(e_cc.compile(e_ir, exit="bangc"))
        assert "gather_ids" in e_dsa and "gather_rows" in e_dsa
        assert "__memcpy_async(" in e_pkg["source"]
        assert e_pkg["source"].count("NRAM2GDRAM") == 1
        assert e_pkg["grid"] == [16, 1, 1]

        small_ir = I.canonical_ir(embedding, dimensions={"V": 9, "D": 3, "T": 7})
        small_opts = _mlu370_options([(9, 3), (7,), (7, 3)])
        with base.derive({"exits": {"bangc": {"options": small_opts}}}) as s_cc:
            s_dsa = s_cc.compile(
                small_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            s_pkg = json.loads(s_cc.compile(small_ir, exit="bangc"))
        assert "gather_ids" not in s_dsa
        assert s_pkg["grid"] == [7, 1, 1]


def test_tiled_moments_and_async_bag_accumulation():
    with Compiler(resolve_compiler_library()) as base:
        for b_dim, c_dim, s_dim, dt in [
            (4, 16, 128, I.f16),
            (3, 19, 65, I.bf16),
            (5, 7, 64, I.f32),
        ]:
            bn_ir = I.canonical_ir(
                batch_norm_training,
                dimensions={"B": b_dim, "C": c_dim, "S": s_dim, "Element": dt},
            )
            bn_opts = _mlu370_options(
                [
                    (b_dim, c_dim, s_dim),
                    (c_dim,),
                    (c_dim,),
                    (c_dim,),
                    (c_dim,),
                    (b_dim, c_dim, s_dim),
                    (c_dim,),
                    (c_dim,),
                    None,
                    None,
                ]
            )
            with base.derive({"exits": {"bangc": {"options": bn_opts}}}) as bn_cc:
                bn_dsa = bn_cc.compile(
                    bn_ir, exit="bangc", through="dsa@supplied", text=True
                ).decode()
                bn_pkg = json.loads(bn_cc.compile(bn_ir, exit="bangc"))
            assert "dsa.strided_transfer" in bn_dsa
            assert "dsa.moment_strip" in bn_dsa
            assert "welford_row(" in bn_pkg["source"]

        eb_ir = I.canonical_ir(
            embedding_bag_rows,
            dimensions={"V": 32768, "D": 256, "T": 65536, "O": 4097, "B": 4096},
        )
        eb_shapes = [(32768, 256), (65536,), (4097,), (4096, 256)]
        fast_opts = _mlu370_options(eb_shapes, fpmath_mode="fast")
        with base.derive({"exits": {"bangc": {"options": fast_opts}}}) as fast_cc:
            fast_dsa = fast_cc.compile(
                eb_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            fast_pkg = json.loads(fast_cc.compile(eb_ir, exit="bangc"))
        assert "dynamic_read_0" in fast_dsa
        assert "accum_stage" in fast_dsa
        assert "dsa.column_sum" in fast_dsa
        assert "__memcpy_async(" in fast_pkg["source"]
        assert "reciprocal_product(" in fast_pkg["source"]

        strict_opts = _mlu370_options(eb_shapes)
        with base.derive({"exits": {"bangc": {"options": strict_opts}}}) as strict_cc:
            strict_dsa = strict_cc.compile(
                eb_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            strict_pkg = json.loads(strict_cc.compile(eb_ir, exit="bangc"))
        assert "dynamic_read_0" in strict_dsa
        assert "accum_stage" in strict_dsa
        assert "dsa.column_sum" in strict_dsa
        assert "certified_div_rn(" in strict_pkg["source"]


def test_batched_column_schedule_prefetch():
    with Compiler(resolve_compiler_library()) as base:
        for m_dim, n_dim in [(4096, 4096), (103, 257)]:
            wg_ir = I.canonical_ir(
                rms_norm_weight_grad,
                dimensions={"*M": (m_dim,), "N": n_dim, "Element": I.bf16},
            )
            wg_opts = _mlu370_options(
                [(m_dim, n_dim), (m_dim, n_dim), (m_dim,), (n_dim,)]
            )
            with base.derive({"exits": {"bangc": {"options": wg_opts}}}) as wg_cc:
                wg_dsa = wg_cc.compile(
                    wg_ir, exit="bangc", through="dsa@supplied", text=True
                ).decode()
                wg_pkg = json.loads(wg_cc.compile(wg_ir, exit="bangc"))
            assert wg_dsa.count("dsa.strided_transfer") == 2
            assert "column_row_0" in wg_dsa
            assert "dsa.column_sum" in wg_dsa
            assert "__bang_sumpool(" in wg_pkg["source"]


def test_fastmath_centered_moments_vs_strict_welford():
    canonical = I.canonical_ir(
        layer_norm_welford, dimensions={"*R": (64,), "C": 1024}
    )
    shapes = [(64, 1024), (1024,), (1024,), (64, 1024), None]
    with Compiler(resolve_compiler_library()) as base:
        fast_opts = _mlu370_options(shapes, fpmath_mode="fast")
        with base.derive({"exits": {"bangc": {"options": fast_opts}}}) as fast_cc:
            fast_pkg = json.loads(fast_cc.compile(canonical, exit="bangc"))
        assert "= welford_row_fast(" in fast_pkg["source"]
        assert "= welford_row(" not in fast_pkg["source"]

        strict_opts = _mlu370_options(shapes)
        with base.derive({"exits": {"bangc": {"options": strict_opts}}}) as strict_cc:
            strict_pkg = json.loads(strict_cc.compile(canonical, exit="bangc"))
        assert "= welford_row_fast(" not in strict_pkg["source"]
        assert "= welford_row(" in strict_pkg["source"]


def test_sliding_window_interval_strip_trimming():
    canonical = I.canonical_ir(
        sliding_window_attention,
        dimensions={"*B": (2,), "HQ": 32, "HK": 8, "Q": 4096, "K": 4096, "D": 128, "DV": 128},
    )
    shapes = [
        (2, 32, 4096, 128),
        (2, 8, 4096, 128),
        (2, 8, 4096, 128),
        (2, 32, 4096, 128),
        None,
        None,
    ]
    with Compiler(resolve_compiler_library()) as base:
        opts = _mlu370_options(shapes, fpmath_mode="fast")
        with base.derive({"exits": {"bangc": {"options": opts}}}) as cc:
            dsa_ir = cc.compile(
                canonical, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            pkg = json.loads(cc.compile(canonical, exit="bangc"))
    assert dsa_ir.count("dsa.trim_interval") == 2
    assert "scf.for %arg8 = %c0 to %c4096 step %c64" not in dsa_ir
    assert "__bang_conv(" in pkg["source"]


def test_causal_window_fold_and_pointwise_silu():
    canonical = I.canonical_ir(
        causal_convolution, dimensions={"B": 2, "C": 16, "S": 256, "W": 4}
    )
    shapes = [(2, 16, 256), (16, 4), (16,), (2, 16, 256)]
    with Compiler(resolve_compiler_library()) as base:
        opts = _mlu370_options(shapes)
        with base.derive({"exits": {"bangc": {"options": opts}}}) as cc:
            dsa_ir = cc.compile(
                canonical, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            pkg = json.loads(cc.compile(canonical, exit="bangc"))
    assert "folded = memref<1x256xf32" in dsa_ir
    assert "samples = memref<1x259xf16" in dsa_ir
    assert "vec_cmpf_mask_vs(" in pkg["source"]
    assert "vec_bitselect_sv(" in pkg["source"]
    assert "__bang_band_scalar(" in pkg["source"]
    assert "__bang_bxor_scalar(" in pkg["source"]


def test_stream_i32_hash_and_half_select_vectorization():
    canonical = I.canonical_ir(dropout, dimensions={"M": 64, "N": 1024})
    shapes = [(64, 1024), (64, 1024), None, None, None]
    with Compiler(resolve_compiler_library()) as base:
        opts = _mlu370_options(shapes)
        with base.derive({"exits": {"bangc": {"options": opts}}}) as cc:
            dsa_ir = cc.compile(
                canonical, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            pkg = json.loads(cc.compile(canonical, exit="bangc"))
    assert "dsa.member_ramp" in dsa_ir
    assert "owner_batch_0" in dsa_ir
    assert "i32_ramp(" in pkg["source"]
    assert "__bang_bxor(" in pkg["source"]
    assert "__bang_mul_scalar(" in pkg["source"]
    assert "vec_bitselect_vs(" in pkg["source"]


def test_stream_single_trip_inlining_and_1d_read_caching():
    with Compiler(resolve_compiler_library()) as base:
        for m_dim, n_dim in [(4096, 4096), (129, 4100), (4, 129)]:
            ig_ir = I.canonical_ir(
                rms_norm_input_grad,
                dimensions={"*M": (m_dim,), "N": n_dim, "Element": I.bf16},
            )
            ig_opts = _mlu370_options(
                [(m_dim, n_dim), (m_dim, n_dim), (n_dim,), (m_dim, n_dim), (m_dim,), None, None]
            )
            with base.derive({"exits": {"bangc": {"options": ig_opts}}}) as ig_cc:
                ig_dsa = ig_cc.compile(
                    ig_ir, exit="bangc", through="dsa@supplied", text=True
                ).decode()
                ig_pkg = json.loads(ig_cc.compile(ig_ir, exit="bangc"))
            assert "widen_bf16_tile(" in ig_pkg["source"]
            assert "narrow_bf16_tile_fast(" in ig_pkg["source"]
            if (m_dim, n_dim) == (4096, 4096):
                assert ig_dsa.count("scf.for") == 1
                assert "cached_f32_strip_0" in ig_dsa
                assert "cached_f32_strip_1" in ig_dsa
                assert "cached_map_0" in ig_dsa
                assert "__memcpy_async(" in ig_pkg["source"]


def test_enclosing_and_swept_2d_slabs_and_scalar_table_prefetch():
    with Compiler(resolve_compiler_library()) as base:
        qk_ir = I.canonical_ir(
            qk_norm_rope,
            dimensions={
                "B": 4,
                "HQ": 32,
                "HK": 8,
                "S": 2048,
                "D": 128,
                "Half": 64,
                "Element": I.bf16,
            },
        )
        qk_opts = _mlu370_options(
            [
                (4, 32, 2048, 128),
                (4, 8, 2048, 128),
                (128,),
                (128,),
                (2048, 64),
                (2048, 64),
                (4, 32, 2048, 128),
                (4, 8, 2048, 128),
                None,
                None,
            ],
            fpmath_mode="fast",
        )
        with base.derive({"exits": {"bangc": {"options": qk_opts}}}) as qk_cc:
            qk_dsa = qk_cc.compile(
                qk_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            qk_pkg = json.loads(qk_cc.compile(qk_ir, exit="bangc"))
        assert qk_dsa.count('"dsa.strided_transfer"') == 4
        assert qk_dsa.count('"dsa.transfer"') == 6
        assert "swept_out_0" in qk_dsa
        assert "swept_out_1" in qk_dsa
        assert "narrow_bf16_tile_fast(" in qk_pkg["source"]

        gi_ir = I.canonical_ir(
            group_input_gradient,
            dimensions={"B": 32, "C": 256, "G": 32, "S": 1024, "Element": I.f16},
        )
        gi_opts = _mlu370_options(
            [(32, 256, 1024), (32, 256, 1024), (256,), (32, 32), (32, 32), (32, 256, 1024), None]
        )
        with base.derive({"exits": {"bangc": {"options": gi_opts}}}) as gi_cc:
            gi_dsa = gi_cc.compile(
                gi_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            gi_pkg = json.loads(gi_cc.compile(gi_ir, exit="bangc"))
        assert "memref.load" not in gi_dsa
        assert "scalar_table_0" in gi_dsa
        assert "swept_f32_in_0" in gi_dsa
        assert "swept_out_0" in gi_dsa
        assert "narrow_half_rn(" in gi_pkg["source"]

        ga_ir = I.canonical_ir(
            group_affine_gradient,
            dimensions={"B": 32, "C": 256, "G": 32, "S": 1024, "Element": I.f16},
        )
        ga_opts = _mlu370_options(
            [(32, 256, 1024), (32, 256, 1024), (32, 32), (32, 32), (256,), (256,)]
        )
        with base.derive({"exits": {"bangc": {"options": ga_opts}}}) as ga_cc:
            ga_dsa = ga_cc.compile(
                ga_ir, exit="bangc", through="dsa@supplied", text=True
            ).decode()
            ga_pkg = json.loads(ga_cc.compile(ga_ir, exit="bangc"))
        assert "memref.load" not in ga_dsa
        assert "scalar_table_0" in ga_dsa
        assert ga_dsa.count('"dsa.strided_transfer"') == 2
        assert "swept_f32_in_0" in ga_dsa
        assert "__bang_half2float(" in ga_pkg["source"]





