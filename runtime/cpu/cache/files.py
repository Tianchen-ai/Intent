"""Publish an immutable native artifact directory only after a successful build."""

import fcntl
from functools import lru_cache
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


@lru_cache(maxsize=8)
def _builder_identity(exit):
    # The emitted Mojo/Weft program and toolchain are supplied by the caller.
    # Include the installed host builder and its C bridge sources as well.
    backend = Path(__file__).resolve().parents[2] / exit
    digest = hashlib.sha256()
    for path in (backend / "launch/native.py", *sorted((backend / "kernels").glob("*.c"))):
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _native_inputs(ingredients):
    # Both host compilers supply [toolchain inputs ..., emitted package].
    # The wrapper passes row parameters, sizes and strides at launch. Keep
    # all build options, both sources, and the typed ABI checked by Weft.
    if not isinstance(ingredients, list) or not ingredients:
        return ingredients
    package = ingredients[-1]
    if not isinstance(package, dict) or "host" not in package:
        return ingredients
    build = {k: v for k, v in package.items() if k not in ("rows", "guard", "domain")}
    for field in ("abi", "task_slots"):
        if field in build:
            build[field] = [
                {**slot, "dims": len(slot["dims"])} if "dims" in slot else slot
                for slot in build[field]
            ]
    return [*ingredients[:-1], build]


def build_directory(exit, ingredients, build):
    root = cache_root() / exit
    root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(
        json.dumps([_builder_identity(exit), _native_inputs(ingredients)], sort_keys=True, default=str).encode("utf-8")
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
