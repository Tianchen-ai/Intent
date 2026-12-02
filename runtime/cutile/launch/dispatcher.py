"""cuTile 1.6 dispatcher adapter. Only prepare_native may invoke the compiler."""

import hashlib
from importlib.metadata import version as _pkg_version
import inspect
import os
from threading import RLock
from time import perf_counter
import cuda.tile as ct
from cuda.tile._cext import default_tile_context
from cuda.tile._compile import EXPERIMENTAL_CUDA_TILE_DEBUG_BUILD, _find_compiler_bin
from cuda.tile.compilation import (
    ArrayConstraint,
    CallingConvention,
    KernelSignature,
    mangle_kernel_name,
)
from runtime.kir.cache.disk import FileCacheManager, cache_key


# Retain TileDispatcher instances until module teardown so CUDA Graphs created in
# user scripts are destroyed before cuModuleUnload runs.
_LIVE_DISPATCHERS = []


class BoundKernel(ct.kernel):
    def __init__(self, fn, hints, arch, *, source_hash=None):
        super().__init__(fn, **hints)
        self.arch = arch
        self.hints = dict(hints or {})
        if source_hash is None:
            try:
                src = inspect.getsource(fn)
            except OSError:
                src = fn.__qualname__
            source_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()
        self.source_hash = source_hash
        self.entry_name = fn.__name__
        self.sdk_version = _pkg_version("cuda-tile")
        self.native = {}
        self.lock = RLock()
        self.compiles = 0
        self.reuses = 0
        _LIVE_DISPATCHERS.append(self)

    def replace_hints(self, **options):
        # SDK exhaustive_search asks for a variant even when no hints change.
        if any(getattr(self._compiler_options, k) != v for k, v in options.items()):
            raise ValueError("tuner requested an undeclared hint change")
        return self

    def prepare_native(self, args):
        # The launcher uses the v2 convention when it specializes a unit extent.
        # Ask the SDK for the actual constraints, including strides and alignment.
        sig = KernelSignature.from_kernel_args(
            self, args, CallingConvention.cutile_python_v2()
        )
        if not any(
            isinstance(p, ArrayConstraint)
            and any(n is not None for n in p.shape_constant)
            for p in sig.parameters
        ):
            sig = KernelSignature.from_kernel_args(
                self, args, CallingConvention.cutile_python_v1()
            )
        mangled = mangle_kernel_name("kernel", sig)
        key = (default_tile_context, mangled)
        with self.lock:
            hit = key in self.native
            start = perf_counter()
            if not hit:
                compiler_path = _find_compiler_bin().path
                compiler_stat = os.stat(compiler_path)
                ckey = cache_key(
                    {
                        "schema": 1,
                        "sdk": self.sdk_version,
                        "compiler": (compiler_path, compiler_stat.st_size, compiler_stat.st_mtime_ns),
                        "device_debug": EXPERIMENTAL_CUDA_TILE_DEBUG_BUILD,
                        "source_hash": self.source_hash,
                        "entry": self.entry_name,
                        "arch": list(self.arch),
                        "hints": self.hints,
                        "mangled": mangled,
                    }
                )
                mgr = FileCacheManager(ckey, namespace="cutile-cubin")
                cubin_path = mgr.get_file("kernel.cubin")
                meta = mgr.get_json("meta.json")
                if cubin_path is not None and isinstance(meta, dict) and "symbol" in meta:
                    with open(cubin_path, "rb") as f:
                        cubin = f.read()
                    self.native[key] = (cubin, meta["symbol"], None, [])
                    hit = True
                else:
                    self.compiles += 1
                    compiled = super()._compile(
                        sig, default_tile_context, self.arch
                    )
                    cubin, symbol, _, _ = compiled
                    if isinstance(cubin, bytes):
                        mgr.put(cubin, "kernel.cubin")
                        mgr.put_json({"symbol": symbol}, "meta.json")
                    self.native[key] = compiled
            return {
                "compiler_ms": 1000 * (perf_counter() - start),
                "dispatcher_hit": hit,
            }

    def _compile(self, signature, context, compute_capability=None):
        if compute_capability is not None and tuple(compute_capability) != self.arch:
            raise RuntimeError("cuTile dispatcher architecture changed")
        with self.lock:
            key = (context, mangle_kernel_name("kernel", signature))
            if key not in self.native:
                raise RuntimeError("cuTile requested an unprepared native signature")
            self.reuses += 1
            return self.native[key]
