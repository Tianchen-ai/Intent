#!/usr/bin/env python3
"""IntentDSL V2 live demo: one RMSNorm kernel compiled to GPU (Triton) and CPU (Mojo/Weft)."""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
import tempfile
import time
import unicodedata
from typing import Callable, Iterator

import torch
import torch.nn.functional as F
import intentdsl as I


# ---------------------------------------------------------------------------
# 1. 作者编写的算法内核（类型、并行域与归约语义均在签名与主体中可见）
# ---------------------------------------------------------------------------
@I.kernel
def rms_norm(
    x: I.In[I.f32, ("M", "N")],
    gain: I.In[I.f32, ("N",)],
    out: I.Out[I.f32, ("M", "N")],
    inv_n: I.f32,
    eps: I.f32,
):
    for row in I.parallel(x.dim(0)):
        v = x[row, :]
        sq_sum = I.sum(v * v, axis=0, acc=I.f32)
        out[row, :] = (v * I.rsqrt(sq_sum * inv_n + eps)) * gain[:]


# PyTorch 对照实现
def torch_rms_norm_eager(x: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * gain


def torch_rms_norm_fp64(x: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    x64 = x.to(torch.float64)
    g64 = gain.to(torch.float64)
    return x64 * torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + eps) * g64


# Bench 两步浮点数值判据：硬检查 -> RMS 缩放 assert_close -> Dynamo same() k 倍规则
_DTYPE_TOL = {
    torch.float64: (1e-7, 1e-7, 2.0),
    torch.float32: (1.3e-6, 1e-5, 2.0),
    torch.float16: (1e-3, 1e-5, 3.0),
    torch.bfloat16: (1.6e-2, 1e-5, 3.0),
}


def verify_numerics(
    compiled: torch.Tensor,
    reference: torch.Tensor,
    fp64_ref: torch.Tensor,
) -> dict:
    assert compiled.shape == reference.shape, f"shape mismatch: {compiled.shape} vs {reference.shape}"
    assert compiled.dtype == reference.dtype, f"dtype mismatch: {compiled.dtype} vs {reference.dtype}"

    c64 = compiled.detach().to(device="cpu", dtype=torch.float64)
    r64 = reference.detach().to(device="cpu", dtype=torch.float64)
    f64 = fp64_ref.detach().to(device="cpu", dtype=torch.float64)
    f_cast = f64.to(compiled.dtype)

    # 硬检查：NaN / Inf 位置与符号必须一致
    nan_ok = torch.equal(torch.isnan(c64), torch.isnan(f_cast)) or torch.equal(
        torch.isnan(c64), torch.isnan(r64)
    )
    inf_ok = (
        torch.equal(torch.isposinf(c64), torch.isposinf(f_cast))
        and torch.equal(torch.isneginf(c64), torch.isneginf(f_cast))
    ) or (
        torch.equal(torch.isposinf(c64), torch.isposinf(r64))
        and torch.equal(torch.isneginf(c64), torch.isneginf(r64))
    )
    if not (nan_ok and inf_ok):
        raise AssertionError("hard_nan_inf check failed: NaN/Inf positions differ")

    finite = torch.isfinite(f64) & torch.isfinite(r64) & torch.isfinite(c64)
    c_err = (c64[finite] - f64[finite]).abs()
    r_err = (r64[finite] - f64[finite]).abs()
    c_max = float(c_err.max().item()) if c_err.numel() else 0.0
    r_max = float(r_err.max().item()) if r_err.numel() else 0.0
    c_rmse = math.sqrt(float((c_err * c_err).mean().item())) if c_err.numel() else 0.0
    r_rmse = math.sqrt(float((r_err * r_err).mean().item())) if r_err.numel() else 0.0
    rms_scale = math.sqrt(float((f64[finite] * f64[finite]).mean().item())) if c_err.numel() else 1.0

    rtol, base_atol, k = _DTYPE_TOL[compiled.dtype]
    atol = base_atol * rms_scale
    diff_ref = (c64[finite] - r64[finite]).abs()
    close_ok = bool(torch.all(diff_ref <= atol + rtol * r64[finite].abs()).item())
    if close_ok:
        # 同时确认满足 PyTorch 默认 assert_close
        torch.testing.assert_close(compiled.detach().cpu(), reference.detach().cpu())
        criterion = "dtype_assert_close"
    else:
        slack = 1e-5 * rms_scale
        if c_rmse <= k * r_rmse + slack and c_max <= 10.0 * r_max + slack:
            criterion = f"dynamo_same(k={int(k)})"
        else:
            raise AssertionError(
                f"numerical check failed: compiled_rmse={c_rmse:.3e} vs ref_rmse={r_rmse:.3e}, "
                f"compiled_max={c_max:.3e} vs ref_max={r_max:.3e}"
            )

    return {
        "criterion": criterion,
        "compiled_max_abs": c_max,
        "ref_max_abs": r_max,
        "compiled_rmse": c_rmse,
        "ref_rmse": r_rmse,
    }


def bench_cuda_us(fn: Callable[[], object], warmup: int, iters: int, flush_buf: torch.Tensor) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples_us: list[float] = []
    for _ in range(iters):
        flush_buf.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples_us.append(start.elapsed_time(end) * 1000.0)
    samples_us.sort()
    return samples_us[len(samples_us) // 2]


def bench_cpu_ms(fn: Callable[[], object], warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    samples_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    samples_ms.sort()
    return samples_ms[len(samples_ms) // 2]


def _disp_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _ljust(text: str, width: int) -> str:
    return text + " " * max(0, width - _disp_width(text))


def _rjust(text: str, width: int) -> str:
    return " " * max(0, width - _disp_width(text)) + text


def print_table(headers: list[str], rows: list[list[str]], aligns: str) -> None:
    widths = [_disp_width(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], _disp_width(cell))

    def fmt(cells: list[str]) -> str:
        parts = [
            (_ljust(c, w) if a == "<" else _rjust(c, w))
            for c, w, a in zip(cells, widths, aligns)
        ]
        return "  ".join(parts)

    print(fmt(headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(fmt(row))


def print_section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


def print_kv(label: str, value: str, width: int = 24) -> None:
    print(f"{_ljust(label, width)}: {value}")


@contextlib.contextmanager
def capture_subprocess_stderr_on_success() -> Iterator[None]:
    """Suppress downstream compiler warnings on success, but replay them on error."""
    sys.stderr.flush()
    saved_fd = os.dup(2)
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        os.dup2(tmp.fileno(), 2)
        try:
            yield
        except Exception:
            sys.stderr.flush()
            os.dup2(saved_fd, 2)
            os.close(saved_fd)
            tmp.seek(0)
            captured = tmp.read().decode("utf-8", errors="replace").strip()
            if captured:
                print(captured, file=sys.stderr)
            raise
        else:
            sys.stderr.flush()
            os.dup2(saved_fd, 2)
            os.close(saved_fd)


def print_excerpt(title: str, text: str, max_lines: int) -> None:
    lines = text.strip().splitlines()
    shown = lines[:max_lines]
    print(f"\n--- {title} (展示前 {len(shown)}/{len(lines)} 行) ---")
    for idx, line in enumerate(shown, 1):
        print(f"{idx:3d} | {line}")
    if len(lines) > max_lines:
        print(f"    | ... (共 {len(lines)} 行，可用 --lines 调整显示行数)")


def select_cpu_backend(choice: str) -> tuple[str | None, list[str]]:
    if choice == "none":
        return None, ["已通过 --cpu-backend none 跳过"]
    candidates = ("mojo", "weft") if choice == "auto" else (choice,)
    reasons: list[str] = []
    for backend in candidates:
        try:
            info = I.doctor(backend=backend)["backends"][backend]
        except Exception as exc:
            reasons.append(f"{backend}: {exc}")
            continue
        if info.get("ready"):
            return backend, []
        missing = ", ".join(info.get("missing") or ["环境未就绪"])
        reasons.append(f"{backend}: 缺少 {missing}")
    return None, reasons


def main() -> None:
    parser = argparse.ArgumentParser(description="IntentDSL V2 RMSNorm 现场演示脚本")
    parser.add_argument("--rows", type=int, default=8192, help="输入行数 M (默认 8192)")
    parser.add_argument("--cols", type=int, default=4096, help="隐藏维宽度 N (默认 4096)")
    parser.add_argument("--cpu-rows", type=int, default=2048, help="CPU 演示行数 (默认 2048)")
    parser.add_argument("--cpu-threads", type=int, default=0, help="CPU 线程数 (默认取 INTENT_CPU_THREADS 或 min(8, cores))")
    parser.add_argument("--cpu-backend", choices=("auto", "mojo", "weft", "none"), default="auto", help="CPU 出口选择")
    parser.add_argument("--warmup", type=int, default=5, help="计时预热次数 (默认 5)")
    parser.add_argument("--iters", type=int, default=25, help="GPU 计时采样次数 (默认 25)")
    parser.add_argument("--no-compile", action="store_true", help="跳过 torch.compile 对照")
    parser.add_argument("--show-triton", action="store_true", help="打印生成的 Triton 源码前若干行")
    parser.add_argument("--show-ir", action="store_true", help="打印前端捕获的 KIR IR 前若干行")
    parser.add_argument("--lines", type=int, default=25, help="--show-triton/--show-ir 打印行数 (默认 25)")
    args = parser.parse_args()

    total_t0 = time.perf_counter()
    M, N, eps = args.rows, args.cols, 1e-6
    inv_n = 1.0 / N
    torch.manual_seed(0)

    # -----------------------------------------------------------------------
    # 第 1 步：展示作者源码
    # -----------------------------------------------------------------------
    print_section("1. 作者编写的 IntentDSL Kernel (RMSNorm)")
    for idx, line in enumerate(rms_norm.source.decode("utf-8").strip().splitlines(), 1):
        print(f"{idx:2d} | {line}")

    # -----------------------------------------------------------------------
    # 第 2 步：编译到 Triton 出口并做数值验证
    # -----------------------------------------------------------------------
    print_section(f"2. 编译到 GPU Triton 出口并验证数值正确性  (shape={M}x{N}, fp32)")
    triton_ready = False
    triton_missing: list[str] = []
    try:
        tri_info = I.doctor(backend="triton")["backends"]["triton"]
        triton_ready = bool(tri_info.get("ready"))
        triton_missing = list(tri_info.get("missing") or [])
    except Exception as exc:
        triton_missing = [str(exc)]

    if not triton_ready:
        print(f"提示：Triton GPU 出口当前不可用（{', '.join(triton_missing)}），跳过 GPU 演示。")
    else:
        gpu_name = torch.cuda.get_device_name(0)
        print(f"设备: {gpu_name} | 提示: 首次编译含 KIR->Triton 降级与 PTX 编译开销...")

        x_gpu = torch.randn(M, N, dtype=torch.float32, device="cuda")
        g_gpu = torch.randn(N, dtype=torch.float32, device="cuda")
        y_gpu = torch.empty_like(x_gpu)

        t0 = time.perf_counter()
        k_triton = I.jit(rms_norm, backend="triton")
        call_triton = k_triton.prepare(x_gpu, g_gpu, inv_n, eps, outputs=y_gpu)
        call_triton.execute()
        torch.cuda.synchronize()
        compile_s = time.perf_counter() - t0

        ref_gpu = F.rms_norm(x_gpu, (N,), g_gpu, eps)
        fp64_ref_gpu = torch_rms_norm_fp64(x_gpu, g_gpu, eps)
        verdict = verify_numerics(y_gpu, ref_gpu, fp64_ref_gpu)

        print_kv("首次编译 + 首次执行", f"{compile_s:.2f} s")
        print_kv("数值判定 (PyTorch/FP64)", f"PASS  [{verdict['criterion']}]")
        print_kv(
            "相对 FP64 误差",
            f"max_abs={verdict['compiled_max_abs']:.2e} (PyTorch {verdict['ref_max_abs']:.2e}) | "
            f"RMSE={verdict['compiled_rmse']:.2e} (PyTorch {verdict['ref_rmse']:.2e})",
        )

        if args.show_ir and k_triton.root is not None:
            print_excerpt("KIR IR", k_triton.root.decode("utf-8", errors="replace"), args.lines)
        if args.show_triton:
            print_excerpt("生成的 Triton 源码", call_triton.artifact.data["source"], args.lines)

        # -------------------------------------------------------------------
        # 第 3 步：GPU 完整热调用计时与加速比
        # -------------------------------------------------------------------
        print_section(f"3. GPU 完整调用计时对比  (shape={M}x{N}, fp32, L2 flush, median/{args.iters})")
        # 128 MB 缓冲用于每次采样前冲刷 L2，反映真实显存带宽
        flush_buf = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
        bytes_moved = (2 * M * N + N) * 4  # 读 x、gain，写 out

        rows: list[tuple[str, float]] = []
        t_v2 = bench_cuda_us(call_triton.execute, args.warmup, args.iters, flush_buf)
        rows.append(("IntentDSL (triton)", t_v2))

        t_eager = bench_cuda_us(
            lambda: torch_rms_norm_eager(x_gpu, g_gpu, eps), args.warmup, args.iters, flush_buf
        )
        rows.append(("PyTorch eager", t_eager))

        t_builtin = bench_cuda_us(
            lambda: F.rms_norm(x_gpu, (N,), g_gpu, eps), args.warmup, args.iters, flush_buf
        )
        rows.append(("PyTorch F.rms_norm", t_builtin))

        if not args.no_compile:
            try:
                print("提示: 正在首次编译 torch.compile (Inductor) 对照组...")
                t_c0 = time.perf_counter()
                compiled_fn = torch.compile(torch_rms_norm_eager)
                compiled_fn(x_gpu, g_gpu, eps)
                torch.cuda.synchronize()
                print(f"torch.compile 首次编译完成 ({time.perf_counter() - t_c0:.2f} s)\n")
                t_inductor = bench_cuda_us(
                    lambda: compiled_fn(x_gpu, g_gpu, eps), args.warmup, args.iters, flush_buf
                )
                rows.append(("torch.compile (Inductor)", t_inductor))
            except Exception as exc:
                print(f"提示: torch.compile 对照不可用，已跳过 ({type(exc).__name__}: {exc})\n")

        gpu_table: list[list[str]] = []
        for label, us in rows:
            bw_gbs = (bytes_moved / (us * 1e-6)) / 1e9
            speedup = us / t_v2
            ratio_str = "1.00x (基准)" if label == "IntentDSL (triton)" else f"{speedup:.2f}x"
            gpu_table.append([label, f"{us:.1f}", f"{bw_gbs:.1f}", ratio_str])
        print_table(
            ["实现", "中位耗时 (us)", "有效带宽 (GB/s)", "IntentDSL 加速比"],
            gpu_table,
            "<>>>",
        )

    # -----------------------------------------------------------------------
    # 第 4 步：同一 kernel 编译到 CPU 出口（Mojo / Weft）
    # -----------------------------------------------------------------------
    print_section("4. 一份算法、多个出口：同一 rms_norm 编译到 CPU 出口")
    cpu_backend, skip_reasons = select_cpu_backend(args.cpu_backend)
    if cpu_backend is None:
        print("提示: 未检测到可用的 CPU 出口，跳过 CPU 演示。")
        for reason in skip_reasons:
            print(f"  - {reason}")
        print("  (如需启用 Mojo 出口，请安装 mojo 并设置 INTENT_MOJO；Weft 出口需独立 triton-weft 环境)")
    else:
        if args.cpu_threads > 0:
            threads = args.cpu_threads
        elif os.environ.get("INTENT_CPU_THREADS"):
            threads = int(os.environ["INTENT_CPU_THREADS"])
        else:
            threads = min(8, os.cpu_count() or 1)
        os.environ["INTENT_CPU_THREADS"] = str(threads)
        torch.set_num_threads(threads)

        CM = args.cpu_rows
        print(
            f"选中 CPU 出口: {cpu_backend} (shape={CM}x{N}, fp32, {threads} 线程) | "
            f"提示: 首次编译同一 kernel 到原生 CPU 代码..."
        )
        try:
            x_cpu = torch.randn(CM, N, dtype=torch.float32)
            g_cpu = torch.randn(N, dtype=torch.float32)
            y_cpu = torch.empty_like(x_cpu)

            t0 = time.perf_counter()
            with capture_subprocess_stderr_on_success():
                k_cpu = I.jit(rms_norm, backend=cpu_backend)
                call_cpu = k_cpu.prepare(x_cpu, g_cpu, inv_n, eps, outputs=y_cpu)
                call_cpu.execute()
            cpu_compile_s = time.perf_counter() - t0

            ref_cpu = F.rms_norm(x_cpu, (N,), g_cpu, eps)
            fp64_ref_cpu = torch_rms_norm_fp64(x_cpu, g_cpu, eps)
            cpu_verdict = verify_numerics(y_cpu, ref_cpu, fp64_ref_cpu)

            print_kv("首次编译 + 首次执行", f"{cpu_compile_s:.2f} s")
            print_kv("数值判定 (PyTorch/FP64)", f"PASS  [{cpu_verdict['criterion']}]")
            print_kv(
                "相对 FP64 误差",
                f"max_abs={cpu_verdict['compiled_max_abs']:.2e} (PyTorch {cpu_verdict['ref_max_abs']:.2e}) | "
                f"RMSE={cpu_verdict['compiled_rmse']:.2e} (PyTorch {cpu_verdict['ref_rmse']:.2e})",
            )
            print()

            cpu_iters = 11
            t_cpu_exec = bench_cpu_ms(call_cpu.execute, warmup=3, iters=cpu_iters)
            t_cpu_run = bench_cpu_ms(lambda: k_cpu.run(x_cpu, g_cpu, inv_n, eps), warmup=3, iters=cpu_iters)
            t_cpu_f = bench_cpu_ms(lambda: F.rms_norm(x_cpu, (N,), g_cpu, eps), warmup=3, iters=cpu_iters)
            t_cpu_eager = bench_cpu_ms(
                lambda: torch_rms_norm_eager(x_cpu, g_cpu, eps), warmup=3, iters=cpu_iters
            )

            cpu_table = [
                [f"IntentDSL ({cpu_backend}, 复用缓冲)", f"{t_cpu_exec:.2f}", f"{t_cpu_f / t_cpu_exec:.2f}x"],
                [f"IntentDSL ({cpu_backend}, 含分配)", f"{t_cpu_run:.2f}", f"{t_cpu_f / t_cpu_run:.2f}x"],
                ["PyTorch F.rms_norm", f"{t_cpu_f:.2f}", "1.00x (基准)"],
                ["PyTorch eager", f"{t_cpu_eager:.2f}", f"{t_cpu_f / t_cpu_eager:.2f}x"],
            ]
            print_table(
                [f"CPU 实现 ({threads} 线程)", "中位耗时 (ms)", "加速比 (vs F.rms_norm)"],
                cpu_table,
                "<>>",
            )
        except Exception as exc:
            print(f"提示: CPU 出口 {cpu_backend} 运行未成功，已跳过 ({type(exc).__name__}: {exc})")

    print(f"\n演示完成，总耗时 {time.perf_counter() - total_t0:.2f} s。")


if __name__ == "__main__":
    main()
