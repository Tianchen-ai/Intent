import hashlib
import importlib.util
from runtime.kir.cache.disk import FileCacheManager


def load_with_path(source, entry):
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    name = "intent_kernel_" + digest
    filename = name + ".py"
    mgr = FileCacheManager(digest, namespace="triton-source")
    path = mgr.get_file(filename)
    if path is None:
        path = mgr.put(source, filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, entry), path


def load(source, entry):
    fn, _ = load_with_path(source, entry)
    return fn
