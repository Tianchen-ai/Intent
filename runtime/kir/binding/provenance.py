"""Lightweight version helpers for exit runtimes."""

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, distribution
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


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
    return out


@lru_cache(maxsize=64)
def _run_version(real_path, args):
    try:
        out = subprocess.check_output(
            [real_path, *args], stderr=subprocess.STDOUT, text=True, timeout=5
        )
        for line in out.splitlines():
            if line.strip():
                return line.strip()
    except Exception as exc:
        return f"error: {exc}"
    return "unknown"


def command_info(binary, args=("--version",)):
    found = (
        binary
        if (binary and os.path.isabs(binary) and os.path.isfile(binary))
        else shutil.which(binary or "")
    )
    if not found:
        return {"available": False, "binary": str(binary or "")}
    resolved = str(Path(found).resolve())
    return {
        "available": True,
        "path": resolved,
        "version": _run_version(resolved, tuple(args)),
    }
