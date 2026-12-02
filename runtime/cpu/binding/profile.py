"""Linux affinity-local cache and ISA facts, plus a reference cost calibration."""

from functools import lru_cache
from pathlib import Path
import platform

SYS_CPU = Path("/sys/devices/system/cpu")
CPUINFO = Path("/proc/cpuinfo")


@lru_cache(maxsize=32)
def private_cache_bytes(scope, level=2):
    """Minimum data or unified cache capacity at this level across the affinity mask."""
    sizes = []
    units = {"K": 1 << 10, "M": 1 << 20}
    for cpu in scope:
        root = SYS_CPU / f"cpu{cpu}" / "cache"
        for entry in root.glob("index*"):
            try:
                if (entry / "level").read_text().strip() != str(level):
                    continue
                if (entry / "type").read_text().strip() not in ("Unified", "Data"):
                    continue
                size = (entry / "size").read_text().strip()
                if size and size[-1] in units:
                    capacity = int(size[:-1]) * units[size[-1]]
                else:
                    capacity = int(size)
            except (OSError, ValueError):
                continue
            sizes.append(capacity)
            break
        else:
            return 0
    return min(sizes, default=0)


@lru_cache(maxsize=32)
def cpu_records(scope):
    selected = {}
    for record in CPUINFO.read_text().split("\n\n"):
        fields = dict(line.split(":", 1) for line in record.splitlines() if ":" in line)
        fields = {k.strip(): v.strip() for k, v in fields.items()}
        cpu = fields.get("processor", "")
        if cpu.isdigit() and int(cpu) in scope:
            selected[int(cpu)] = fields
    return selected


@lru_cache(maxsize=32)
def machine_profile(scope, workers, bits, arch=None, isa=frozenset()):
    """Use the native vector width and features common to the requested affinity.

    Calibration names refer to installed measurements. They provide cost
    coefficients; they never confer an instruction or override the worker budget.
    """
    if not 1 <= workers <= len(set(scope)) or bits <= 0:
        raise ValueError(
            "expected positive vector width and workers within the CPU affinity"
        )
    arch = (arch or platform.machine()).lower()
    if arch == "amd64":
        arch = "x86_64"
    records = cpu_records(scope)
    key = "isa" if arch == "riscv64" else "flags"
    local_isa = (records.get(cpu, {}).get(key, "").lower() for cpu in scope)
    common = set.intersection(
        *(
            set(flags.replace("_", " ").split() if key == "isa" else flags.split())
            for flags in local_isa
        )
    )
    features = set(isa) | common
    if arch == "x86_64":
        if "amx_tile" in features or "amx-tile" in features:
            family = "amx"
        elif bits >= 512 and "avx512f" in features:
            family = "avx512"
        elif bits >= 256 and "avx2" in features:
            family = "avx2"
        else:
            family = "x86"
        reference = "x86-1c" if workers == 1 else "x86"
    elif arch == "riscv64":
        family = "rvv"
        # Shipped RVV measurements span VLEN 128, 256 and 1024. K1 (X60),
        # K3 X100 and RVV V100 share VLEN 256 with distinct microarchitectures.
        models = {r.get("model name") for r in records.values() if r.get("model name")}
        ids = {(r.get("mvendorid"), r.get("marchid")) for r in records.values()}
        if bits <= 128:
            reference = "sg2044"
        elif bits >= 1024 or models == {"Spacemit(R) A100"}:
            reference = "k3-a100"
        elif models in ({"Spacemit(R) X60"}, {"SpacemiT X60"}) or ids == {
            ("0x710", "0x8000000058000001")
        }:
            reference = "k1"
        elif models == {"Spacemit(R) X100"}:
            reference = "k3-x100"
        elif ids == {("0x710", "0x8000000058000002")}:
            reference = "rvv-v100"
        else:
            reference = "k3-x100"
    else:
        raise ValueError(f"CPU runtime requires x86_64 or riscv64, detected {arch}")
    return dict(
        arch=arch,
        workers=workers,
        vector_bits=bits,
        isa_family=family,
        isa_extensions=tuple(sorted(features)),
        vlen_bits=bits if family == "rvv" else 0,
        calibration=reference,
        l1_cache_bytes=private_cache_bytes(scope, 1),
        l2_cache_bytes=private_cache_bytes(scope, 2),
        l3_cache_bytes=private_cache_bytes(scope, 3),
    )


def calibration(scope, workers, bits):
    """Name of the cost reference selected for this affinity and budget."""
    return machine_profile(scope, workers, bits)["calibration"]
