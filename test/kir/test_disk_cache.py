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


def test_disk_cache_no_recompile_or_reautotune(tmp_path):
    backends = ["weft"]
    if torch.cuda.is_available():
        backends.extend(["triton", "cutile"])
    for b in backends:
        r1, r2 = _run_two_processes(tmp_path, b)
        assert r2["elapsed_ms"] < r1["elapsed_ms"]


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
