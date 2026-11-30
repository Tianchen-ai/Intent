"""Shared pytest configuration for Intent compiler tests."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def resolve_compiler_library() -> str:
    env_lib = os.environ.get("INTENTDSL_LIBRARY")
    if env_lib:
        return env_lib
    try:
        import intentdsl

        return str(intentdsl.library_path())
    except Exception:
        pytest.skip("requires an installed IntentDSL compiler or INTENTDSL_LIBRARY")
