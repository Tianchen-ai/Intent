"""CPU exit calibration microbenchmark driver; uses compilerinfra_bench profile harness."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import platform
import subprocess

from compilerinfra_bench import write_calibration_profile


def _probe_cpu_caches(root: Path) -> None:
    caches = []
    for core in sorted(os.sched_getaffinity(0)):
        entries = []
        for directory in Path(f"/sys/devices/system/cpu/cpu{core}/cache").glob("index*"):
            if (directory / "type").read_text().strip() not in ("Unified", "Data"):
                continue
            size = (directory / "size").read_text().strip()
            unit = size[-1]
            capacity = (
                int(size[:-1]) * {"K": 1024, "M": 1 << 20}[unit]
                if unit in ("K", "M")
                else int(size)
            )
            entries.append(
                (
                    int((directory / "level").read_text()),
                    capacity,
                    (directory / "shared_cpu_list").read_text().strip(),
                )
            )
        if entries:
            level, size, shared = max(entries)
            cache = dict(level=level, bytes=size, shared_cpu_list=shared)
            if cache not in caches:
                caches.append(cache)
    (root / "cache.json").write_text(
        json.dumps({"source": "Linux cpu cacheinfo", "last_level": caches}),
        encoding="utf-8",
    )


def run() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cc", default="cc")
    p.add_argument("--cflag", action="append", default=[])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--cpus")
    p.add_argument("--profile", required=True)
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.cpus:
        os.sched_setaffinity(0, {int(i) for i in args.cpus.split(",")})
    _probe_cpu_caches(root)
    src = Path(__file__).with_name("calibrate_cpu.c")
    binary = root / "calibrate_cpu"
    subprocess.run([args.cc, "-O3", "-fopenmp", *args.cflag, str(src), "-o", str(binary)], check=True)
    raw = subprocess.check_output([binary, str(args.threads)], text=True)
    data: dict[str, list[float]] = defaultdict(list)
    for line in raw.splitlines():
        name, value = line.split()
        data[name].append(float(value))
    for op in ("read", "write"):
        for step in (1, 16):
            key = f"{op}_{step}"
            data[key] = data[f"{key}_dram_bw"]
    tool = subprocess.check_output([args.cc, "--version"], text=True).splitlines()[0]
    flags = " ".join(v for v in args.cflag if v.startswith(("-march=", "-mabi=")))
    info = dict(
        line.split(":", 1)
        for line in Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines()
        if ":" in line
    )
    info = {k.strip(): v.strip() for k, v in info.items()}
    device = info.get("model name") or (info.get("mvendorid", "") + "/" + info.get("marchid", ""))
    isa = (platform.machine() + " " + flags).strip()
    dram_mib = 1024 if platform.machine() == "x86_64" else 256
    conditions = (
        f"affinity={sorted(os.sched_getaffinity(0))}, threads={args.threads}, FP32; "
        f"private {16 * args.threads} KiB, mid {512 * args.threads} KiB, shared 16 MiB, DRAM {dram_mib} MiB; "
        "paired copy uses binary16 32 MiB sparse footprint; unmanaged clocks"
    )
    write_calibration_profile(
        root,
        args.profile,
        data,
        device=device,
        isa=isa,
        toolchain=tool,
        conditions=conditions,
        benchmark_prefix="exits.weft.capabilities.calibrate",
    )


if __name__ == "__main__":
    run()
