from runtime.kir.binding.completion import submit_device as submit
from runtime.kir.binding.provenance import command_info, dist_info
from functools import lru_cache
import os
from pathlib import Path
import torch


@lru_cache(maxsize=4)
def _triton_provenance(ptxas_override):
    try:
        import triton
    except ModuleNotFoundError as exc:
        if exc.name != "triton":
            raise
        raise RuntimeError(
            "Triton backend requires triton; install the Triton package matching your CUDA PyTorch environment."
        ) from exc
    pkg = Path(triton.__file__).resolve()
    triton_info = {
        "version": str(triton.__version__),
        "path": str(pkg),
        "mtime_ns": int(pkg.stat().st_mtime_ns),
        **dist_info("triton"),
    }
    ptxas_bin = ptxas_override or str(
        pkg.parent / "backends" / "nvidia" / "bin" / "ptxas"
    )
    return {
        "triton": triton_info,
        "ptxas": command_info(ptxas_bin if os.path.isfile(ptxas_bin) else "ptxas"),
    }


class Target:
    submit = staticmethod(submit)

    def __init__(self):
        self.devices = {}

    def profile(self, device, buffers):
        if getattr(device, "type", None) != "cuda":
            raise ValueError("Triton requires local CUDA buffers")
        tensor_map = True
        seen_ptrs = set()
        for view in buffers:
            if not isinstance(view, torch.Tensor):
                continue
            ptr = view.data_ptr()
            if ptr in seen_ptrs:
                tensor_map = False
            seen_ptrs.add(ptr)
            tensor_map &= ptr % 16 == 0
        return device, tensor_map

    def options(self, key):
        if isinstance(key, tuple):
            device, tensor_map = key
        else:
            device, tensor_map = key, False
        if device not in self.devices:
            self.devices[device] = torch.cuda.get_device_properties(device)
        p = self.devices[device]
        sm = p.major * 10 + p.minor
        # The installed cost references are Hopper and Blackwell. Keep the
        # actual SM separate from the reference used for throughput estimates.
        reference = "sm120" if sm >= 100 else "sm90"
        return dict(
            registers=p.regs_per_multiprocessor,
            shared_per_sm=p.shared_memory_per_multiprocessor,
            shared_per_block=p.shared_memory_per_block,
            dynamic_shared_per_block=getattr(
                p, "shared_memory_per_block_optin", p.shared_memory_per_block
            ),
            l2_cache_bytes=p.L2_cache_size,
            calibration=reference,
            sm_count=p.multi_processor_count,
            sm=sm,
            tensor_cores=sm >= 70,
            fp8_tensor_cores=sm >= 89,
            warp_size=p.warp_size,
            max_threads=p.max_threads_per_block,
            allow_tma=tensor_map and sm >= 90,
        )

    @staticmethod
    def toolchain_provenance():
        override = (
            os.environ.get("TRITON_PTXAS_BLACKWELL_PATH")
            or os.environ.get("TRITON_PTXAS_PATH")
            or ""
        )
        return _triton_provenance(override)

    @staticmethod
    def materialize(data):
        from runtime.triton.launch.call import Artifact

        return Artifact(data)
