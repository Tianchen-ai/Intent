"""Publish an immutable native artifact directory only after a successful build."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from runtime.kir.cache.disk import cache_root


def build_directory(exit, ingredients, build):
    root = cache_root() / exit
    root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(
        json.dumps(ingredients, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    path = root / key
    with (root / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_dir():
            return path, True
        stage = Path(tempfile.mkdtemp(dir=root, prefix=f"tmp.pid_{os.getpid()}_"))
        try:
            build(stage)
            os.replace(stage, path)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return path, False
