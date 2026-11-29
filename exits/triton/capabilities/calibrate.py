"""Triton CUDA exit calibration microkernels; timed via compilerinfra_bench CUDA adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from compilerinfra_bench import get_device_adapter, write_calibration_profile
import triton
import triton.language as tl


@triton.jit
def traffic(x, sinks, S: tl.constexpr, WRITE: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    idx = (pid * B + tl.arange(0, B)) * S
    if WRITE:
        tl.store(x + idx, 1.0)
    else:
        v = tl.load(x + idx, volatile=True)
        tl.inline_asm_elementwise(
            "",
            constraints="=f,f",
            args=[v],
            dtype=tl.float32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def empty(sink):
    tl.store(sink, 0.0)


def run() -> None:
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--profile", required=True)
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)

    adapter = get_device_adapter("cuda")
    dev = torch.device(args.device)
    props = torch.cuda.get_device_properties(dev)
    (root / "cache.json").write_text(
        json.dumps({"bytes": props.L2_cache_size, "source": "CUDA L2 device property"}),
        encoding="utf-8",
    )
    x = torch.ones(1 << 28, device=dev)
    sinks = torch.empty(1 << 16, device=dev)

    def elapsed(fn):
        return adapter.time_microbenchmark(fn, device=args.device, warmup=1, samples=9)

    data: dict[str, list[float]] = {}
    for tier, words in (("private", 16384), ("mid", 1 << 18), ("shared", 1 << 21), ("dram", x.numel())):
        for stride in (1, 16):
            n = words // stride
            for write in (False, True):
                ns = elapsed(lambda n=n, stride=stride, write=write: traffic[(n // 1024,)](x, sinks, stride, write, 1024))
                data[("write_" if write else "read_") + str(stride) + "_" + tier + "_bw"] = [
                    n * 4 / t for t in ns
                ]
    for op in ("read", "write"):
        for step in (1, 16):
            key = f"{op}_{step}"
            data[key] = data[f"{key}_dram_bw"]
    data["launch"] = elapsed(lambda: empty[(1,)](sinks))
    torch.cuda.synchronize(dev)
    data["sync"] = []
    for _ in range(9):
        t0 = time.perf_counter_ns()
        torch.cuda.synchronize(dev)
        data["sync"].append(float(time.perf_counter_ns() - t0))

    write_calibration_profile(
        root,
        args.profile,
        data,
        device=props.name,
        isa=f"sm{props.major}{props.minor}",
        toolchain=f"triton {triton.__version__} CUDA {torch.version.cuda}",
        conditions="one CUDA stream, 64 KiB, 1 MiB, 8 MiB, 1 GiB footprints, FP32 strides 1/16, graph events, idle stream for host sync; unmanaged clocks",
        benchmark_prefix="exits.triton.capabilities.calibrate",
    )


if __name__ == "__main__":
    run()
