"""Load inspectable Python source from the product's immutable native cache."""

import hashlib
import importlib.util
from runtime.kir.cache.disk import FileCacheManager


def load(source, entry):
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    name = "ct_" + digest
    filename = name + ".py"
    mgr = FileCacheManager(digest, namespace="cutile")
    path = mgr.get_file(filename)
    if path is None:
        path = mgr.put(source, filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, entry)
