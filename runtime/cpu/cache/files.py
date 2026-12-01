"""Publish an immutable native artifact directory only after a successful build."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from runtime.kir.cache.disk import (
    always_compile,
    cache_root,
    enforce_cache_limit,
    publish_cache_dir,
    touch_cache_entry,
)


def build_directory(exit, ingredients, build):
    root = cache_root() / exit
    root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(
        json.dumps(ingredients, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    path = root / key
    with (root / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not always_compile() and path.is_dir():
            touch_cache_entry(path)
            return path, True
        stage = Path(tempfile.mkdtemp(dir=root, prefix=f"tmp.pid_{os.getpid()}_"))
        try:
            build(stage)
            publish_cache_dir(stage, path)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    enforce_cache_limit(exclude=(path,))
    return path, False
