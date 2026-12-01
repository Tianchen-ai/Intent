from runtime.kir.binding.completion import submit_device as submit
from runtime.kir.binding.provenance import command_info, dist_info
from functools import lru_cache
from math import prod
import os
from pathlib import Path
import shutil
import torch
from runtime.cutile.launch.call import Artifact
from runtime.cutile.launch.histogram import compose_histogram, cub_toolkit


@lru_cache(maxsize=4)
def _cutile_provenance(nvcc_hint):
    import cuda.tile as ct_mod

    pkg = Path(ct_mod.__file__).resolve()
    tile_info = {
        "path": str(pkg),
        "mtime_ns": int(pkg.stat().st_mtime_ns),
        **dist_info("cuda-tile"),
    }
    if "version" not in tile_info and getattr(ct_mod, "__version__", None):
        tile_info["version"] = str(ct_mod.__version__)
    nvcc_bin = nvcc_hint or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    out = {
        "cuda.tile": tile_info,
        "nvcc": command_info(nvcc_bin),
    }
    cub = cub_toolkit()
    if cub is not None:
        out["cub"] = {"available": True, "version": "cuda_toolkit", "path": str(cub)}
    return out


class Target:
    submit = staticmethod(submit)
    compose = staticmethod(compose_histogram)

    def profile(self, device, buffers):
        if getattr(device, "type", None) != "cuda":
            raise ValueError("cuTile requires local CUDA arrays")
        limit = (1 << 31) - 1
        narrow = True
        tensor_map = True
        seen_ptrs = set()
        for view in buffers:
            if not isinstance(view, torch.Tensor):
                continue
            ptr = view.data_ptr()
            if ptr in seen_ptrs:
                tensor_map = False
            seen_ptrs.add(ptr)
            shape, strides = view.shape, view.stride()
            if not shape:
                continue
            tensor_map &= view.data_ptr() % 16 == 0 and strides[-1] == 1 and all(
                stride * view.element_size() % 16 == 0 for stride in strides[:-1])
            narrow &= (prod(shape[:-1])+1<=limit and shape[-1]+4095<=limit
                       and all(0 <= s * view.element_size() <= limit for s in strides)
                       and (1 + sum(max(0, n-1)*s for n, s in zip(shape, strides)))
                       * view.element_size() - 1 <= limit)
        return device, 32 if narrow else 64, tensor_map

    def options(self, key):
        device, bits, tensor_map = key
        arch = torch.cuda.get_device_capability(device)
        p = torch.cuda.get_device_properties(device)
        return dict(
            shared_per_block=p.shared_memory_per_block,
            dynamic_shared_per_block=getattr(p,"shared_memory_per_block_optin",p.shared_memory_per_block),
            registers=p.regs_per_multiprocessor,
            l2_cache_bytes=getattr(p, "L2_cache_size", 0),
            warp_size=p.warp_size,
            calibration={"NVIDIA H100 80GB HBM3":"sm90","NVIDIA GeForce RTX 5090 D":"sm120"}.get(torch.cuda.get_device_name(device),""), sm_count=torch.cuda.get_device_properties(device).multi_processor_count,
            device_histogram=cub_toolkit() is not None,
            sm=10 * arch[0] + arch[1],
            index_bits=bits,
            allow_tma=tensor_map,
        )

    @staticmethod
    def toolchain_provenance():
        return _cutile_provenance(os.environ.get("CUDACXX", ""))

    def materialize(self, data):
        return Artifact(data)
