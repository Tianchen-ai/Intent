"""Shared pytest configuration for Intent compiler tests."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# These existing integration tests check measured winners and their persistence.
_TUNING_TESTS = {
    "test_triton_tuner",
    "test_disk_cache_no_recompile_or_reautotune",
    "test_autotune_trials_flush_l2_outside_events",
}


@pytest.fixture(autouse=True)
def tuning_mode(request, monkeypatch):
    measured = (getattr(request.node, "originalname", None) in _TUNING_TESTS
                or request.node.get_closest_marker("autotune"))
    if measured:
        monkeypatch.setenv("INTENT_AUTOTUNE", "1")
    elif "INTENT_AUTOTUNE" not in os.environ:
        monkeypatch.setenv("INTENT_AUTOTUNE", "0")


def resolve_compiler_library() -> str:
    env_lib = os.environ.get("INTENTDSL_LIBRARY")
    if env_lib:
        return env_lib
    try:
        import intentdsl

        return str(intentdsl.library_path())
    except Exception:
        pytest.skip("requires an installed IntentDSL compiler or INTENTDSL_LIBRARY")
