"""Compile and persist immutable, per-row CNCC products on disk."""

import ctypes as C
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter
from runtime.kir.binding.provenance import command_info
from runtime.kir.cache.disk import (
    always_compile,
    cache_root,
    enforce_cache_limit,
    publish_cache_dir,
    touch_cache_entry,
)


def _cnnl_bridge_source():
    local = Path(__file__).resolve().parents[1] / "kernels" / "cnnl_bridge.cpp"
    if local.is_file():
        return local
    raise FileNotFoundError(f"missing BANG C CNNL bridge source {local}")


def _compile_cnnl_bridge_object(base: Path, sdk: Path) -> Path:
    src = _cnnl_bridge_source()
    digest = hashlib.sha256(
        src.read_bytes() + b"\0" + str(sdk).encode("utf-8")
    ).hexdigest()[:16]
    obj = base / f"cnnl_bridge-{digest}.o"
    if not always_compile() and obj.is_file():
        return obj
    override = os.environ.get("CXX")
    cxx = shutil.which(override) if override else shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        raise RuntimeError("The BANG C CNNL bridge requires a C++ compiler; install g++ or set CXX to its executable.")
    fd, tmp_name = tempfile.mkstemp(
        prefix=f"cnnl_bridge.pid_{os.getpid()}_", suffix=".o", dir=base
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        proc = subprocess.run(
            [
                cxx,
                "-std=c++14",
                "-O2",
                "-fPIC",
                "-c",
                f"-I{sdk}/include",
                str(src),
                "-o",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"CNNL host bridge compile failed: {proc.stderr or proc.stdout}"
            )
        os.replace(tmp_path, obj)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return obj


class Native:
    def __init__(self, source, row, abi, *, cnnl=False, fp_contract="off"):
        base = cache_root() / "bangc"
        base.mkdir(parents=True, exist_ok=True)
        sdk = Path(os.environ.get("NEUWARE_HOME", "/usr/local/neuware"))
        cncc_bin = os.environ.get("INTENT_BANGC_CNCC") or str(sdk / "bin" / "cncc")
        ingredients = {
            "schema": 1,
            "source": source,
            "row": row,
            "abi": abi,
            "cnnl": bool(cnnl),
            "fp_contract": fp_contract,
            "cncc": command_info(cncc_bin),
        }
        if cnnl:
            ingredients["bridge_sha256"] = hashlib.sha256(
                _cnnl_bridge_source().read_bytes()
            ).hexdigest()
        key = hashlib.sha256(
            json.dumps(ingredients, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        path = base / key
        lib = path / "kernel.so"
        with (base / (key + ".lock")).open("a") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            if not always_compile() and lib.is_file():
                self.seconds = 0.0
                self.cache_hit = True
                touch_cache_entry(path)
            else:
                cncc_bin = shutil.which(cncc_bin)
                if cncc_bin is None:
                    raise RuntimeError("BANG C compilation needs cncc; set NEUWARE_HOME to the SDK root or INTENT_BANGC_CNCC to the executable.")
                stage = Path(
                    tempfile.mkdtemp(dir=base, prefix=f"tmp.pid_{os.getpid()}_")
                )
                try:
                    src = stage / "kernel.mlu"
                    src.write_text(source, encoding="utf-8")
                    staged_lib = stage / "kernel.so"
                    extra_objs = (
                        [str(_compile_cnnl_bridge_object(base, sdk))] if cnnl else []
                    )
                    extra_libs = ["-lcnnl", f"-Wl,-rpath,{sdk}/lib64"] if cnnl else []
                    cmd = [
                        cncc_bin,
                        f"--neuware-path={sdk}",
                        "--bang-mlu-arch=mtp_372",
                        "-std=c++14",
                        "-O2",
                        "-ffp-contract=" + fp_contract,
                        "-shared",
                        "-fPIC",
                        *(
                            f"-DINTENT_TILE_{k}={row[v]}"
                            for k, v in (
                                ("R", "rows"),
                                ("W", "width"),
                                ("P", "pitch"),
                                ("BYTES", "bytes"),
                            )
                        ),
                        str(src),
                        *extra_objs,
                        "-o",
                        str(staged_lib),
                        f"-L{sdk}/lib64",
                        "-lcnrt",
                        *extra_libs,
                    ]
                    start = perf_counter()
                    proc = subprocess.run(cmd, capture_output=True, text=True)
                    if proc.returncode:
                        raise RuntimeError(
                            f"CNCC row {row['id']}: {proc.stderr or proc.stdout}"
                        )
                    self.seconds = perf_counter() - start
                    self.cache_hit = False
                    publish_cache_dir(stage, path)
                finally:
                    if stage.exists():
                        shutil.rmtree(stage)

        if not self.cache_hit:
            enforce_cache_limit(exclude=(path,))

        self.module = C.CDLL(str(lib))
        self._cleanup = getattr(self.module, "intent_cnnl_cleanup", None)
        if self._cleanup is not None:
            self._cleanup.argtypes = []
            self._cleanup.restype = None
        self.launch = self.module.intent_enqueue
        types = []
        for arg in abi:
            if arg["dims"]:
                types += [C.c_void_p, *([C.c_int64] * (2 * len(arg["dims"])))]
            else:
                types.append(
                    {"i32": C.c_int32, "f32": C.c_float, "u64": C.c_uint64}[
                        arg["dtype"]
                    ]
                )
        self.launch.argtypes = [
            *types,
            C.c_int64,
            C.c_int64,
            C.c_int64,
            C.c_int,
            C.c_void_p,
        ]
        self.launch.restype = C.c_int

    def close(self):
        if getattr(self, "_cleanup", None) is not None:
            self._cleanup()
            self._cleanup = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
