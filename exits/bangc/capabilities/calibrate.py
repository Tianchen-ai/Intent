"""BANG C MLU exit calibration microkernels; timed via compilerinfra_bench MLU adapter and linear transfer fit."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess

from compilerinfra_bench import fit_linear_transfer, get_device_adapter, write_calibration_profile


def run() -> None:
    import torch
    import torch_mlu  # noqa: F401

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="mlu:0")
    p.add_argument("--profile", required=True)
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)

    adapter = get_device_adapter("mlu")
    src = Path(__file__).with_name("calibrate_mlu.mlu")
    cc = os.path.join(os.environ["NEUWARE_HOME"], "bin", "cncc")
    lib = root / "traffic.so"
    library = os.environ.get("INTENTDSL_LIBRARY")
    assets = Path(library).parent / "intentdsl.assets/runtime/bangc/kernels" if library else None
    certified = assets is not None and (assets / "certified_div.mlu").is_file()
    flags = ["-DPROFILE_CERTIFIED_DIV", "-I", str(assets)] if certified else []
    guarded = certified and (assets / "guarded_reciprocal.mlu").is_file()
    if guarded:
        flags.append("-DPROFILE_GUARDED_DIV")
    subprocess.run(
        [cc, *flags, "--bang-mlu-arch=mtp_372", "-O2", "-shared", "-fPIC", str(src), "-o", str(lib), "-lcnrt"],
        check=True,
    )
    mod = ctypes.CDLL(str(lib))
    call_tasks = mod.enqueue_tasks
    call_tasks.argtypes = [ctypes.c_void_p, ctypes.c_void_p, *([ctypes.c_int] * 5), ctypes.c_void_p]
    x = torch.ones(1 << 26, device=args.device)
    sink = torch.empty_like(x)
    stream = torch.mlu.current_stream(args.device)
    size = ctypes.c_int()
    cnrt = ctypes.CDLL(os.path.join(os.environ["NEUWARE_HOME"], "lib64", "libcnrt.so"))
    status = cnrt.cnrtDeviceGetAttribute(ctypes.byref(size), 0x301, torch.mlu.current_device())
    (root / "cache.json").write_text(
        json.dumps({"bytes": size.value if status == 0 else None, "source": "cnrtAttrMaxL2CacheSize", "status": status}),
        encoding="utf-8",
    )

    def elapsed(words: int, step: int, mode: int, trips: int, tasks: int = 16) -> list[float]:
        def launch() -> None:
            code = call_tasks(x.data_ptr(), sink.data_ptr(), words, step, mode, trips, tasks, stream.mlu_stream)
            if code:
                raise RuntimeError(f"CNRT {code}")

        return adapter.time_microbenchmark(launch, device=args.device, warmup=3, samples=9)

    data: dict[str, list[float]] = {"launch": elapsed(0, 1, 0, 0)}
    for tier, words_total in (("private", 16384), ("mid", 1 << 18), ("shared", 1 << 21), ("dram", x.numel())):
        for stride in (1, 16):
            words = min(2048, words_total // (16 * stride))
            trips = words_total // (16 * words * stride)
            for mode, label in ((1, "read_"), (2, "write_")):
                ns = elapsed(words, stride, mode, trips)
                data[f"{label}{stride}_{tier}_bw"] = [16 * words * 4 * trips / t for t in ns]
    for op in ("read", "write"):
        for step in (1, 16):
            key = f"{op}_{step}"
            data[key] = data[f"{key}_dram_bw"]

    for mode, label in ((1, "in"), (2, "out")):
        sizes = (64, 128, 256, 512, 1024, 2048)
        samples = [elapsed(sz, 1, mode, 256) for sz in sizes]
        xs = [4 * sz for sz in sizes]
        (root / f"dma-{label}.json").write_text(
            json.dumps({"bytes_per_transfer": xs, "transfers": 256, "launch_ns": data["launch"], "elapsed_ns": samples}, indent=2),
            encoding="utf-8",
        )
        rates, latencies, errors = fit_linear_transfer(xs, samples, launch_ns=data["launch"], transfers_per_call=256.0)
        data[f"dma_{label}_bw"] = rates
        data[f"dma_{label}_latency"] = latencies
        data[f"dma_{label}_rmse"] = errors

    data["compute"] = [2048 * 512 / v for v in elapsed(2048, 1, 4, 512)]
    probes = [(6, "max"), (7, "sum"), (8, "exp"), (9, "div_rn_vv"), (13, "div_rn_vs"), (14, "div_rn_sv")]
    if certified:
        probes.extend([(15, "certified_div_vv"), (16, "certified_div_vs"), (17, "certified_div_sv")])
    if guarded:
        probes.extend([(18, "guarded_div_vv"), (19, "guarded_div_vs"), (20, "guarded_div_sv")])
    for mode, name in probes:
        for width in (64, 512, 2048):
            short = elapsed(width, 1, mode, 16)
            long = elapsed(width, 1, mode, 128)
            data[f"compute_{name}_{width}"] = [(b - a) / 112 for a, b in zip(short, long)]
            if min(data[f"compute_{name}_{width}"]) <= 0:
                raise ValueError(f"unresolved {name} timing at width {width}")
    data["sync"] = [max(0.0, v - start) / 256 for v, start in zip(elapsed(0, 1, 3, 256), data["launch"])]
    first = elapsed(128, 1, 5, 1)
    data["first_io"] = [
        max(0.0, time_ns - launch - sync - in_lat - out_lat - 512 / in_bw - 512 / out_bw)
        for time_ns, launch, sync, in_lat, out_lat, in_bw, out_bw in zip(
            first,
            data["launch"],
            data["sync"],
            data["dma_in_latency"],
            data["dma_out_latency"],
            data["dma_in_bw"],
            data["dma_out_bw"],
        )
    ]

    rt_sizes = (64, 256, 1024, 2048)
    rt_xs = [4 * s for s in rt_sizes]

    def diff_step(words: int, mode: int, tasks: int) -> list[float]:
        short = elapsed(words, 1, mode, 16, tasks)
        long = elapsed(words, 1, mode, 128, tasks)
        return [(b - a) / 112 for a, b in zip(short, long)]

    for tasks, want_lat, want_bw in ((16, True, False), (1, False, True)):
        base_c = [diff_step(s, 12, tasks) for s in rt_sizes]
        for mode, label in ((10, "in"), (11, "out")):
            raw = [diff_step(s, mode, tasks) for s in rt_sizes]
            net = [[max(0.0, v - c) for v, c in zip(rs, cs)] for rs, cs in zip(raw, base_c)]
            rates, latencies, _ = fit_linear_transfer(rt_xs, net, transfers_per_call=1.0)
            if want_lat:
                data[f"dma_{label}_sync_latency"] = latencies
            if want_bw:
                data[f"dma_{label}_single_bw"] = rates

    write_calibration_profile(
        root,
        args.profile,
        data,
        device=torch.mlu.get_device_name(0),
        isa="mtp_372",
        toolchain=subprocess.check_output([cc, "--version"], text=True).strip().splitlines()[0],
        conditions="16 block tasks; CNRT notifier; 64 KiB, 1 MiB, 8 MiB and 256 MiB footprints; six-size DMA fit at 256..8192 bytes, 256 copies; sync_io barrier; differential 128-16 sync DMA-compute round-trip fit at 256..8192 bytes (16 tasks and 1 task); unmanaged clocks",
        benchmark_prefix="exits.bangc.capabilities.calibrate",
    )


if __name__ == "__main__":
    run()
