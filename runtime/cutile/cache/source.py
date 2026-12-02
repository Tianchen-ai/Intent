"""Load inspectable Python source from the product's immutable native cache."""

import hashlib
import importlib.util
from functools import lru_cache
from runtime.kir.cache.disk import FileCacheManager, always_compile


def load(source, entry):
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    name = "ct_" + digest
    filename = name + ".py"
    mgr = FileCacheManager(digest, namespace="cutile")
    path = mgr.get_file(filename)
    if path is None:
        path = mgr.put(source, filename)
    module = _load_module.__wrapped__(name, path) if always_compile() else _load_module(name, path)
    return getattr(module, entry)


@lru_cache(maxsize=128)
def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
