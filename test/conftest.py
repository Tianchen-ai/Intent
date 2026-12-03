"""Shared pytest configuration for Intent compiler tests."""

from __future__ import annotations

import importlib.util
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


@pytest.fixture
def cuda_device_lock():
    if importlib.util.find_spec("torch") is None:
        yield
        return
    import torch

    if not torch.cuda.is_available():
        yield
        return
    from compilerinfra_bench import acquire_device_lock

    with acquire_device_lock(f"cuda:{torch.cuda.current_device()}"):
        yield


@pytest.fixture(autouse=True)
def reserve_test_device(request):
    # Release between cases, including in mixed CPU / CUDA corpus runs.
    params = getattr(getattr(request.node, "callspec", None), "params", {})
    if (request.path.parent == REPO_ROOT / "test/gpu"
            or any(params.get(key) in ("triton", "cutile") for key in ("backend", "target", "exit_name"))):
        request.getfixturevalue("cuda_device_lock")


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
