"""Cached stdlib-only toolchain and shared-library provenance helpers for exit runtimes."""

from functools import lru_cache
import hashlib
from importlib.metadata import PackageNotFoundError, distribution
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


@lru_cache(maxsize=64)
def _sha256_file(real_path, size, mtime_ns):
    digest = hashlib.sha256()
    with open(real_path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_info(path, *, sha256=True):
    resolved = Path(path).resolve(strict=True)
    st = resolved.stat()
    out = {"path": str(resolved), "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    if sha256 and resolved.is_file():
        out["sha256"] = _sha256_file(str(resolved), int(st.st_size), int(st.st_mtime_ns))
    return out


@lru_cache(maxsize=32)
def py_tree_info(directory):
    root = Path(directory).resolve(strict=True)
    digest = hashlib.sha256()
    max_mtime = 0
    for item in sorted(root.rglob("*.py")):
        if "__pycache__" in item.parts or not item.is_file():
            continue
        st = item.stat()
        max_mtime = max(max_mtime, int(st.st_mtime_ns))
        digest.update(item.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(item.read_bytes() + b"\0")
    return digest.hexdigest(), max_mtime


@lru_cache(maxsize=64)
def dist_info(name):
    try:
        dist = distribution(name)
    except PackageNotFoundError:
        return {}
    out = {"version": dist.version}
    m_rev = re.search(r"(?:\+|\.)\d+\.g([0-9a-f]{7,40})(?:\.|$)", dist.version or "")
    if m_rev and ".d" not in (dist.version or "").partition("+")[2]:
        out["revision"] = m_rev.group(1)
    raw = dist.read_text("direct_url.json")
    if raw:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}
        if data.get("url"):
            out["origin_url"] = str(data["url"])
        vcs = data.get("vcs_info") or {}
        if vcs.get("commit_id"):
            out["revision"] = str(vcs["commit_id"])
        hashes = (data.get("archive_info") or {}).get("hashes") or {}
        if hashes.get("sha256"):
            out["archive_sha256"] = str(hashes["sha256"])
    return out


@lru_cache(maxsize=64)
def _run_version(real_path, mtime_ns, args):
    try:
        out = subprocess.check_output([real_path, *args], stderr=subprocess.STDOUT, text=True, timeout=5)
        for line in out.splitlines():
            if line.strip():
                return line.strip()
    except Exception as exc:
        return f"error: {exc}"
    return "unknown"


def command_info(binary, args=("--version",)):
    found = binary if (binary and os.path.isabs(binary) and os.path.isfile(binary)) else shutil.which(binary or "")
    if not found:
        return {"available": False, "binary": str(binary or "")}
    resolved = str(Path(found).resolve())
    mtime_ns = int(os.stat(resolved).st_mtime_ns)
    return {
        "available": True,
        "path": resolved,
        "mtime_ns": mtime_ns,
        "version": _run_version(resolved, mtime_ns, tuple(args)),
    }


def git_info(root, *, subpath=None):
    path = Path(root).resolve()
    if not path.exists():
        return {}
    try:
        top = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        rev = subprocess.check_output(
            ["git", "-C", top, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        cmd = ["git", "-C", top, "log", "-1", "--format=%ct", "HEAD"]
        if subpath:
            cmd.extend(("--", subpath))
        ts = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
        out = {"path": top, "revision": rev}
        if ts.isdigit():
            out["mtime_ns"] = int(ts) * 1_000_000_000
        return out
    except Exception:
        return {}
