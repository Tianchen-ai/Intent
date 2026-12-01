"""PEP 440 release / +git<sha> version provider for intentdsl."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping

__all__ = ["dynamic_metadata"]


def dynamic_metadata(
    field: str,
    settings: Mapping[str, Any] | None = None,
    _project: Mapping[str, Any] | None = None,
) -> str:
    if field != "version":
        raise ValueError(f"Unsupported dynamic metadata field: {field!r}")
    root = Path(__file__).resolve().parents[1]
    base = str((settings or {}).get("version") or "").strip()
    if not base and (root / "product.json").is_file():
        base = str(json.loads((root / "product.json").read_text(encoding="utf-8"))["version"])
    base = base or "2.1.0"
    for key in ("CI_RELEASE_BUILD", "RELEASE_BUILD", "INTENTDSL_RELEASE_BUILD"):
        if os.environ.get(key, "").strip() in ("1", "true", "TRUE", "yes", "ON"):
            return base
    pkg_info = root / "PKG-INFO"
    if not (root / ".git").exists() and pkg_info.is_file():
        m = re.search(r"(?m)^Version:\s*(\S+)\s*$", pkg_info.read_text(encoding="utf-8", errors="replace"))
        if m:
            return m.group(1)
        return base
    try:
        branch = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if branch.startswith("release"):
            return base
        sha = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--short=8", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if sha:
            return f"{base}+git{sha}"
    except Exception:
        pass
    return base
