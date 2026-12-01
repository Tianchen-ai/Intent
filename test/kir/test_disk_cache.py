"""Minimal cross-process disk cache test: Process 2 neither recompiles nor re-autotunes."""

import json
import os
from pathlib import Path
import subprocess
import sys
import torch


_WORKER = """
import json, sys, time, torch
import intentdsl as I

@I.kernel
def row_softmax(x: I.In[I.f32, ("M", "N")], out: I.Out[I.f32, ("M", "N")]):
    for r in I.parallel(x.dim(0)):
        v = x[r, :]
        peak = I.reduce(v, axis=0, combine=I.max_num, init=I.neg_inf(I.f32))
        w = I.exp(v - peak)
        out[r, :] = w / I.sum(w, axis=0, acc=I.f32)

backend = sys.argv[1]
dev = "cuda" if backend in ("triton", "cutile") else "cpu"
x = torch.randn(256, 1024, device=dev)
if dev == "cuda":
    torch.cuda.synchronize()

k = I.jit(row_softmax, backend=backend)
t0 = time.perf_counter()
y = k(x)
if dev == "cuda":
    torch.cuda.synchronize()
elapsed_ms = (time.perf_counter() - t0) * 1000.0
torch.testing.assert_close(y, torch.softmax(x, dim=-1), atol=1e-5, rtol=1e-5)

entry = next(iter(k._fast_table.values()))
call = entry.call
native_compiles = 0
if backend == "cutile":
    native_compiles = sum(
        d.compiles for _, d in call.candidates.values() if d is not None
    )
elif backend == "weft":
    native_compiles = sum(0 if b["cache_hit"] else 1 for b in call.artifact.compilations)

print(json.dumps({
    "backend": backend,
    "elapsed_ms": elapsed_ms,
    "mlir_compiles": k.mlir_compiles,
    "disk_cache_hits": k.disk_cache_hits,
    "native_compiles": native_compiles,
}))
"""


def _run_two_processes(tmp_path: Path, backend: str):
    cache_dir = tmp_path / f"cache_{backend}"
    script = tmp_path / "worker_softmax.py"
    script.write_text(_WORKER, encoding="utf-8")
    env = dict(
        os.environ,
        INTENT_CACHE_DIR=str(cache_dir),
        TRITON_CACHE_DIR=str(cache_dir / "triton_cache"),
    )

    r1 = json.loads(
        subprocess.check_output([sys.executable, str(script), backend], env=env, text=True)
    )
    autotune_files = list((cache_dir / "autotune").rglob("winner.json"))
    assert autotune_files, f"expected persisted autotune winner for {backend}"
    mtimes_before = {p: p.stat().st_mtime_ns for p in autotune_files}

    r2 = json.loads(
        subprocess.check_output([sys.executable, str(script), backend], env=env, text=True)
    )
    mtimes_after = {p: p.stat().st_mtime_ns for p in autotune_files}

    assert r1["mlir_compiles"] == 1 and r1["disk_cache_hits"] == 0
    assert r2["mlir_compiles"] == 0 and r2["disk_cache_hits"] == 1
    assert r2["native_compiles"] == 0
    assert mtimes_before == mtimes_after, "Process 2 overwrote autotune winner!"
    return r1, r2


def _available_backends():
    import importlib.util

    backends = []
    if importlib.util.find_spec("weft_core") is not None:
        backends.append("weft")
    if torch.cuda.is_available():
        if importlib.util.find_spec("triton") is not None:
            backends.append("triton")
        if importlib.util.find_spec("cuda.tile") is not None:
            backends.append("cutile")
    return backends


def test_disk_cache_no_recompile_or_reautotune(tmp_path):
    import pytest

    backends = _available_backends()
    if not backends:
        pytest.skip("no supported IntentDSL backend installed in current environment")
    for b in backends:
        r1, r2 = _run_two_processes(tmp_path, b)
        assert r2["elapsed_ms"] < r1["elapsed_ms"]


def test_disk_cache_lru_eviction_and_lock_safety(tmp_path, monkeypatch):
    import fcntl
    import time
    from runtime.kir.cache.disk import FileCacheManager, enforce_cache_limit

    cache_dir = tmp_path / "bounded_cache"
    monkeypatch.setenv("INTENT_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("INTENT_CACHE_MAX_SIZE", "2500B")

    a = FileCacheManager("entry_a", namespace="artifacts")
    a.put(b"a" * 1024, "payload.bin")
    time.sleep(0.02)

    b = FileCacheManager("entry_b", namespace="weft")
    b.put(b"b" * 1024, "payload.bin")
    time.sleep(0.02)

    # Touch entry_a via cache read so entry_b becomes least-recently-used.
    assert a.get_file("payload.bin") is not None
    time.sleep(0.02)

    c = FileCacheManager("entry_c", namespace="autotune")
    c.put(b"c" * 1024, "payload.bin")

    assert Path(a.cache_dir).is_dir(), "recently accessed entry_a must survive"
    assert not Path(b.cache_dir).exists(), "least-recently-used entry_b must be evicted"
    assert Path(c.cache_dir).is_dir(), "newly written entry_c must survive"

    # Active flock-held entry must never be evicted even if oldest.
    locked = FileCacheManager("entry_locked", namespace="weft")
    monkeypatch.setenv("INTENT_CACHE_MAX_SIZE", "unlimited")
    locked.put(b"l" * 1024, "payload.bin")
    os.utime(locked.cache_dir, (1_000_000, 1_000_000))
    lock_file = (cache_dir / "weft" / "entry_locked.lock").open("a+")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        enforce_cache_limit(cache_dir, max_bytes=1500)
        assert Path(locked.cache_dir).is_dir(), "flock-held entry must not be evicted"
    finally:
        lock_file.close()


def test_always_compile_skips_read_and_overwrites_in_place(tmp_path, monkeypatch):
    import pytest
    from runtime.cpu.cache.files import build_directory
    from runtime.kir.cache.disk import (
        FileCacheManager,
        always_compile,
        get_autotune,
        put_autotune,
    )

    cache_dir = tmp_path / "always_compile_cache"
    monkeypatch.setenv("INTENT_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("INTENT_ALWAYS_COMPILE", raising=False)
    assert always_compile() is False

    mgr = FileCacheManager("entry_same_key", namespace="artifacts")
    mgr.put("v1", "emitted.json")
    put_autotune({"op": "softmax"}, 0, {0: [4.1]})
    assert mgr.has_file("emitted.json") is True
    assert Path(mgr.get_file("emitted.json")).read_text(encoding="utf-8") == "v1"
    assert get_autotune({"op": "softmax"}) == (0, {0: [4.1]})

    builds = 0

    def _build_v1(stage: Path):
        nonlocal builds
        builds += 1
        (stage / "lib.txt").write_text(f"build-{builds}", encoding="utf-8")

    dir1, hit1 = build_directory("weft", {"kernel": "k1"}, _build_v1)
    assert hit1 is False and builds == 1
    assert (dir1 / "lib.txt").read_text(encoding="utf-8") == "build-1"

    dir2, hit2 = build_directory("weft", {"kernel": "k1"}, _build_v1)
    assert hit2 is True and builds == 1 and dir2 == dir1

    # Enable INTENT_ALWAYS_COMPILE=1: skip cache reads and overwrite in the same directory.
    monkeypatch.setenv("INTENT_ALWAYS_COMPILE", "1")
    assert always_compile() is True
    assert mgr.has_file("emitted.json") is False
    assert mgr.get_file("emitted.json") is None
    assert get_autotune({"op": "softmax"}) is None

    mgr.put("v2", "emitted.json")
    put_autotune({"op": "softmax"}, 2, {2: [3.5]})
    dir3, hit3 = build_directory("weft", {"kernel": "k1"}, _build_v1)
    assert hit3 is False and builds == 2
    assert dir3 == dir1, "forced recompile must overwrite the original cache directory"
    assert (dir3 / "lib.txt").read_text(encoding="utf-8") == "build-2"

    # Disable INTENT_ALWAYS_COMPILE: subsequent reads hit the overwritten entries.
    monkeypatch.setenv("INTENT_ALWAYS_COMPILE", "0")
    assert always_compile() is False
    assert Path(mgr.get_file("emitted.json")).read_text(encoding="utf-8") == "v2"
    assert get_autotune({"op": "softmax"}) == (2, {2: [3.5]})
    dir4, hit4 = build_directory("weft", {"kernel": "k1"}, _build_v1)
    assert hit4 is True and builds == 2
    assert (dir4 / "lib.txt").read_text(encoding="utf-8") == "build-2"

    monkeypatch.setenv("INTENT_ALWAYS_COMPILE", "invalid_flag")
    with pytest.raises(ValueError, match="INTENT_ALWAYS_COMPILE"):
        always_compile()


def test_always_compile_forces_jit_recompile_in_place(tmp_path):
    import pytest

    backends = _available_backends()
    if not backends:
        pytest.skip("no supported IntentDSL backend installed in current environment")
    backend = "weft" if "weft" in backends else ("cutile" if "cutile" in backends else backends[0])
    native_ns = "weft" if backend == "weft" else ("cutile-cubin" if backend == "cutile" else "triton-source")

    cache_dir = tmp_path / "jit_always_compile"
    script = tmp_path / "worker_softmax.py"
    script.write_text(_WORKER, encoding="utf-8")
    base_env = dict(
        os.environ,
        INTENT_CACHE_DIR=str(cache_dir),
        TRITON_CACHE_DIR=str(cache_dir / "triton_cache"),
    )

    r1 = json.loads(
        subprocess.check_output([sys.executable, str(script), backend], env=base_env, text=True)
    )
    assert r1["mlir_compiles"] == 1 and r1["disk_cache_hits"] == 0
    if backend in ("weft", "cutile"):
        assert r1["native_compiles"] >= 1
    artifact_dirs_before = sorted(p.name for p in (cache_dir / "artifacts").iterdir() if p.is_dir())
    native_dirs_before = sorted(p.name for p in (cache_dir / native_ns).iterdir() if p.is_dir())

    force_env = dict(base_env, INTENT_ALWAYS_COMPILE="1")
    r2 = json.loads(
        subprocess.check_output([sys.executable, str(script), backend], env=force_env, text=True)
    )
    assert r2["mlir_compiles"] == 1 and r2["disk_cache_hits"] == 0
    if backend in ("weft", "cutile"):
        assert r2["native_compiles"] >= 1
    assert sorted(p.name for p in (cache_dir / "artifacts").iterdir() if p.is_dir()) == artifact_dirs_before
    assert sorted(p.name for p in (cache_dir / native_ns).iterdir() if p.is_dir()) == native_dirs_before

    r3 = json.loads(
        subprocess.check_output([sys.executable, str(script), backend], env=base_env, text=True)
    )
    assert r3["mlir_compiles"] == 0 and r3["disk_cache_hits"] == 1 and r3["native_compiles"] == 0


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        backends = ["weft"]
        if torch.cuda.is_available():
            backends = ["triton", "cutile", "weft"]
        for b in backends:
            r1, r2 = _run_two_processes(root, b)
            print(f"{b}: cold={r1['elapsed_ms']:.2f}ms -> warm_disk={r2['elapsed_ms']:.2f}ms")
