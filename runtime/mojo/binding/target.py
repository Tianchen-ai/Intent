from runtime.cpu.launch.completion import submit
from runtime.cpu.binding.profile import calibration, private_cache_bytes
from runtime.kir.binding.provenance import command_info
import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
from runtime.mojo.launch.native import Artifact


def _discover_onednn():
    override = os.environ.get("INTENT_ONEDNN_LIB", "").strip()
    candidates = [override] if override else []
    if not override:
        roots = []
        for var in ("ONEDNN_ROOT", "DNNL_ROOT", "CMAKE_PREFIX_PATH", "LD_LIBRARY_PATH"):
            raw = os.environ.get(var, "")
            for sep in (os.pathsep, ";"):
                if sep in raw:
                    roots.extend(p.strip() for p in raw.split(sep) if p.strip())
                    break
            else:
                if raw.strip():
                    roots.append(raw.strip())
        for r in roots:
            rp = Path(r)
            dirs = [rp] if rp.name in ("lib", "lib64") else [rp / "lib", rp / "lib64"]
            for d in dirs:
                candidates.extend((str(d / "libdnnl.so"), str(d / "libdnnl.so.3")))
        for sys_dir in ("/usr/local/lib", "/usr/local/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib"):
            candidates.extend((f"{sys_dir}/libdnnl.so", f"{sys_dir}/libdnnl.so.3"))
    seen = set()
    for cand in candidates:
        if not cand or not os.path.isfile(cand):
            continue
        real = os.path.realpath(cand)
        if real in seen:
            continue
        seen.add(real)
        prefix = Path(real).parents[1]
        inc = prefix / "include"
        ukernel_hdr = inc / "oneapi" / "dnnl" / "dnnl_ukernel.h"
        cfg_hdr = inc / "oneapi" / "dnnl" / "dnnl_config.h"
        if not ukernel_hdr.is_file() or not cfg_hdr.is_file():
            continue
        if "#define DNNL_EXPERIMENTAL_UKERNEL" not in cfg_hdr.read_text(errors="ignore"):
            continue
        try:
            if not hasattr(ct.CDLL(real), "dnnl_brgemm_create"):
                continue
        except OSError:
            continue
        return real, str(inc), os.stat(real).st_mtime_ns
    return "", "", 0


@lru_cache(maxsize=16)
def discover(scope):
    binary = shutil.which(os.environ.get("INTENT_MOJO", "mojo"))
    if binary is None:
        raise FileNotFoundError("set INTENT_MOJO to the local Mojo compiler")
    report = subprocess.check_output(
        [binary, "build", "--print-effective-target"], text=True
    )
    fields = dict(
        line.strip().split(None, 1)
        for line in report.splitlines()
        if line.strip().startswith("--target-")
    )
    isa = set(fields["--target-features"].split(","))
    bits = 512 if "+avx512f" in isa else 256 if "+avx2" in isa else 0
    if not bits or not fields["--target-triple"].startswith("x86_64"):
        raise ValueError("unsupported Mojo CPU target")
    cpu_flags = {}
    for record in open("/proc/cpuinfo").read().split("\n\n"):
        info = dict(
            (k.strip(), v.strip())
            for k, v in (
                line.split(":", 1) for line in record.splitlines() if ":" in line
            )
        )
        if "processor" in info:
            cpu_flags[int(info["processor"])] = set(info.get("flags", "").split())
    if not all(("avx512f" if bits == 512 else "avx2") in cpu_flags[c] for c in scope):
        raise ValueError("effective Mojo ISA exceeds CPU set")
    cc = shutil.which("gcc")
    if not cc:
        raise FileNotFoundError("Mojo row host requires a C compiler with GNU OpenMP")
    gomp = subprocess.check_output(
        [cc, "-print-file-name=libgomp.so"], text=True
    ).strip()
    if not os.path.isabs(gomp) or not os.path.isfile(gomp):
        raise FileNotFoundError("GNU OpenMP runtime for Mojo host")

    def has_all(*flags):
        return all(all(f in cpu_flags[c] for f in flags) for c in scope)

    feats = dict(
        grouped_i8=("+avx512vnni" in isa and has_all("avx512_vnni")),
        avx512_bf16=has_all("avx512_bf16"),
        avx512_fp16=has_all("avx512_fp16"),
        amx_int8=has_all("amx_tile", "amx_int8"),
        amx_bf16=has_all("amx_tile", "amx_bf16"),
    )
    onednn_lib, onednn_inc, onednn_mtime = _discover_onednn()
    feats["onednn_runtime"] = bool(onednn_lib and onednn_inc)
    c_isa = []
    if bits == 512:
        for cpu_flag, cc_flag in (
            ("avx512bw", "-mavx512bw"),
            ("avx512vl", "-mavx512vl"),
            ("avx512dq", "-mavx512dq"),
            ("avx512_bf16", "-mavx512bf16"),
        ):
            if has_all(cpu_flag):
                c_isa.append(cc_flag)
    return (
        binary,
        fields["--target-cpu"],
        os.stat(binary).st_mtime_ns,
        cc,
        gomp,
        os.stat(cc).st_mtime_ns,
        os.stat(gomp).st_mtime_ns,
        bits,
        onednn_lib,
        onednn_inc,
        onednn_mtime,
        tuple(c_isa),
    ), bits, feats


class Target:
    from runtime.cpu.binding.shared_tiles import finish_team, realize
    realize_sharing = staticmethod(realize)
    finish_team = staticmethod(finish_team)
    submit = staticmethod(submit)

    def profile(self, device, buffers):
        if str(device) != "cpu":
            raise ValueError("CPU backend requires CPU views")
        scope = tuple(sorted(os.sched_getaffinity(0)))
        workers = min(
            len(scope), int(os.environ.get("INTENT_CPU_THREADS", len(scope)))
        )
        if workers < 1:
            raise ValueError("worker budget must be positive")
        return scope, workers

    def options(self, key):
        scope, self.workers = key
        self.info, bits, feats = discover(scope)
        return dict(
            vector_bits=bits,
            workers=self.workers,
            calibration=calibration(scope, self.workers, bits),
            l1_cache_bytes=private_cache_bytes(scope, 1),
            l2_cache_bytes=private_cache_bytes(scope),
            **feats,
        )

    @staticmethod
    def toolchain_provenance():
        mojo_bin = os.environ.get("INTENT_MOJO", "mojo")
        out = {
            "mojo": command_info(mojo_bin),
            "gcc": command_info("gcc", ("-dumpfullversion",)),
        }
        onednn_lib, _, onednn_mtime = _discover_onednn()
        if onednn_lib:
            out["onednn"] = {"available": True, "path": onednn_lib, "mtime_ns": int(onednn_mtime)}
        return out

    def materialize(self, data):
        return Artifact(data, self.info, self.workers)
