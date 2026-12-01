"""Persistent disk cache for compiled artifacts and autotuned row winners."""

import hashlib
import json
import os
from pathlib import Path
import uuid


def cache_root() -> Path:
    env_dir = os.environ.get("INTENT_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg) / "intentdsl"
    return Path.home() / ".cache" / "intentdsl"


def cache_key(payload) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class FileCacheManager:
    """Atomic file cache manager modeled after triton.runtime.cache.FileCacheManager."""

    def __init__(self, key: str, namespace: str = "artifacts"):
        self.key = key
        self.namespace = namespace
        self.cache_dir = os.path.join(str(cache_root()), namespace, key)
        os.makedirs(self.cache_dir, exist_ok=True)

    def _make_path(self, filename: str) -> str:
        return os.path.join(self.cache_dir, filename)

    def has_file(self, filename: str) -> bool:
        return os.path.exists(self._make_path(filename))

    def get_file(self, filename: str) -> str | None:
        path = self._make_path(filename)
        return path if os.path.exists(path) else None

    def put(self, data: bytes | str, filename: str) -> str:
        binary = isinstance(data, bytes)
        if not binary:
            data = str(data)
        filepath = self._make_path(filename)
        rnd_id = str(uuid.uuid4())
        pid = os.getpid()
        temp_dir = os.path.join(self.cache_dir, f"tmp.pid_{pid}_{rnd_id}")
        os.makedirs(temp_dir, exist_ok=True)
        temp_path = os.path.join(temp_dir, filename)
        mode = "wb" if binary else "w"
        kw = {} if binary else {"encoding": "utf-8"}
        with open(temp_path, mode, **kw) as f:
            f.write(data)
        os.replace(temp_path, filepath)
        os.removedirs(temp_dir)
        return filepath

    def get_json(self, filename: str):
        path = self.get_file(filename)
        if path is None:
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def put_json(self, obj, filename: str) -> str:
        text = json.dumps(obj, sort_keys=True)
        return self.put(text, filename)


def get_autotune(payload):
    key = cache_key(payload)
    mgr = FileCacheManager(key, namespace="autotune")
    record = mgr.get_json("winner.json")
    if not isinstance(record, dict) or "winner" not in record:
        return None
    raw_timings = record.get("timings") or {}
    timings = {}
    for k, v in raw_timings.items():
        try:
            ik = int(k)
        except (TypeError, ValueError):
            ik = k
        timings[ik] = list(v)
    return record["winner"], timings


def put_autotune(payload, winner, timings) -> str:
    key = cache_key(payload)
    mgr = FileCacheManager(key, namespace="autotune")
    serial_timings = {str(k): list(v) for k, v in (timings or {}).items()}
    return mgr.put_json({"winner": winner, "timings": serial_timings}, "winner.json")
