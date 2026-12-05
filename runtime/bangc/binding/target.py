"""Local CNRT device facts for the BANG C exit."""

from runtime.kir.binding.completion import submit_device as submit
from runtime.kir.binding.provenance import command_info
from math import prod
import ctypes as C
from functools import lru_cache
import os
import torch
from runtime.bangc.launch.call import Artifact


@lru_cache(maxsize=None)
def facts(index):
    try:
        lib = C.CDLL("libcnrt.so")
    except OSError as exc:
        raise RuntimeError("BANG C backend requires libcnrt.so; install Cambricon Neuware and add its lib64 directory to LD_LIBRARY_PATH.") from exc
    get = lib.cnrtDeviceGetAttribute
    get.argtypes = [C.POINTER(C.c_int), C.c_int, C.c_int]
    values = {}
    # Stable cnrtDeviceAttr_t identifiers; sizes are bytes per physical owner.
    for name, field in (
        ("isa", 0x20A),
        ("clusters", 0x205),
        ("cores", 0x206),
        ("nram_bytes", 0x302),
        ("wram_bytes", 0x303),
        ("sram_bytes", 0x306),
    ):
        value = C.c_int()
        status = get(C.byref(value), field, index)
        if status:
            raise RuntimeError(f"CNRT query {name} on device {index} returned {status}")
        values[name] = value.value
    return values



def external_dependencies():
    """Probe external Cambricon Neuware toolchain, runtime, reference library, and driver."""
    import glob
    import shutil
    import subprocess

    report = {}
    cncc = shutil.which("cncc")
    if cncc:
        try:
            ver = subprocess.check_output([cncc, "--version"], text=True, stderr=subprocess.STDOUT).splitlines()[0].strip()
        except Exception as exc:
            ver = f"error: {exc}"
        report["cncc"] = {"available": True, "path": cncc, "version": ver, "external": True}
    else:
        report["cncc"] = {"available": False, "reason": "cncc not found on PATH", "external": True}

    try:
        cnrt = C.CDLL("libcnrt.so")
        count = C.c_uint(0)
        rc = cnrt.cnrtGetDeviceCount(C.byref(count))
        devs = [facts(i) for i in range(count.value)] if rc == 0 and count.value > 0 else []
        report["cnrt"] = {
            "available": rc == 0,
            "device_count": int(count.value) if rc == 0 else 0,
            "devices": devs,
            "external": True,
        }
    except OSError as exc:
        report["cnrt"] = {"available": False, "reason": str(exc), "external": True}

    try:
        cnnl = C.CDLL("libcnnl.so")
        maj, min_, pat = C.c_int(0), C.c_int(0), C.c_int(0)
        if hasattr(cnnl, "cnnlGetLibVersion"):
            cnnl.cnnlGetLibVersion(C.byref(maj), C.byref(min_), C.byref(pat))
            ver = f"{maj.value}.{min_.value}.{pat.value}"
        else:
            ver = "loaded"
        report["cnnl"] = {"available": True, "version": ver, "role": "reference_library", "external": True}
    except OSError as exc:
        report["cnnl"] = {"available": False, "reason": str(exc), "role": "reference_library", "external": True}

    nodes = sorted(glob.glob("/dev/cambricon_dev*"))
    report["driver"] = {
        "available": bool(nodes) or bool(shutil.which("cnmon")),
        "devices": nodes,
        "cnmon": shutil.which("cnmon") or "",
        "external": True,
    }
    return report


class Target:
    submit = staticmethod(submit)

    def profile(self, device, buffers):
        if not hasattr(torch, "mlu"):
            try:
                import torch_mlu
            except ImportError as exc:
                raise RuntimeError("BANG C backend requires torch_mlu; install the Cambricon torch_mlu package matching your PyTorch and Neuware versions.") from exc
            if not hasattr(torch, "mlu"):
                raise RuntimeError("torch_mlu did not register torch.mlu; check the PyTorch/Neuware package versions.")
        if device.type != "mlu":
            raise ValueError("BANG C requires inputs on a local MLU")
        return device

    def unsupported_view(self, device, buffers):
        if any(isinstance(value, torch.Tensor) and value.dtype == torch.float64
               for value in buffers):
            index = device.index if device.index is not None else torch.mlu.current_device()
            if facts(index)["isa"] == 372:
                return ("BANG C cannot bind a binary64 view on MLU370: torch_mlu "
                        "converts its values to binary32 precision")
        return None

    def options(self, device):
        return dict(facts(device.index),calibration="mlu370")

    @staticmethod
    @lru_cache(maxsize=4)
    def toolchain_provenance():
        deps = external_dependencies()
        cncc_bin = os.environ.get("INTENT_BANGC_CNCC") or deps.get("cncc", {}).get("path") or "cncc"
        out = {"cncc": command_info(cncc_bin)}
        if "cnnl" in deps:
            out["cnnl"] = dict(deps["cnnl"])
        return out

    def materialize(self, data):
        return Artifact(data)
