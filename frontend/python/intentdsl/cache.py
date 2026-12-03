"""The cache boundary between typed author IR and a target's launch package."""

import fcntl
import hashlib
import json
from pathlib import Path

from . import BUILD_ID, _library_identity


def _read_package(cache):
    path = cache.get_file("runtime.pkg")
    if path:
        try:
            encoded = Path(path).read_bytes()
        except FileNotFoundError:  # Concurrent LRU eviction
            return None
        header, emitted = encoded.split(b"\n", 1)
        return emitted, json.loads(header), True


def compile_cached(compiler, root, backend, overrides, toolchain, *, through=None, after=None):
    disk = compiler.runtime("kir", "cache.disk")
    identity = getattr(compiler, "installation_identity", None)
    if identity is None:
        identity = _library_identity(compiler.library.path)
    configuration = getattr(compiler, "configuration", None)
    if configuration is None:
        configuration = compiler.describe()["configuration"]
    identity = {
        "schema": 2, "build": BUILD_ID, "library": identity,
        "root": hashlib.sha256(root).hexdigest(), "backend": backend,
        "configuration": configuration, "exit_options": overrides, "toolchain": toolchain,
    }
    if through or after:
        identity.update(through=through, after=after)
    key = disk.cache_key(identity)
    cache = disk.FileCacheManager(key, namespace="artifacts")
    cached = _read_package(cache)
    if cached is not None:
        return cached
    # Use the same per-entry lock as the native caches and LRU eviction.
    with Path(cache.cache_dir).with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cached = _read_package(cache)
        if cached is not None:
            return cached
        with compiler.derive({"exits": {backend: overrides}}) as target:
            if through:
                emitted = target.compile(root, exit=backend, through=through, text=True)
                receipt = {}
            elif after:
                from compilerinfra.measured import unpack

                package, _ = target.compile_replay(root, exit=backend, after=after)
                receipt, emitted = unpack(package)
            else:
                emitted, receipt = target.compile_runtime(root, exit=backend)
        receipt["build_id"] = BUILD_ID
        if toolchain:
            receipt["downstream_toolchains"] = toolchain
        # Publish the receipt and the exact bytes it describes in one atomic rename.
        cache.put(json.dumps(receipt).encode() + b"\n" + emitted, "runtime.pkg")
        return emitted, receipt, False
