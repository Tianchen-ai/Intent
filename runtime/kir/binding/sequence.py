"""Bound author sequence. Members retain their allocations for the entire launch."""

import json
from dataclasses import dataclass
from math import prod
from . import views
from .completion import PreparedLaunch


def _merge_numerical_permissions(receipts):
    perms_list = [
        r["numerical_permissions"]
        for r in receipts
        if isinstance(r, dict) and isinstance(r.get("numerical_permissions"), dict)
    ]
    if not perms_list:
        return None
    exit_name = perms_list[0].get("exit", "")
    fastmath = next((p["fastmath"] for p in perms_list if p.get("fastmath", "none") != "none"), "none")
    denormal_mode = next(
        (p["denormal_mode"] for p in perms_list if p.get("denormal_mode", "ieee,ieee") not in ("ieee", "ieee,ieee")),
        perms_list[0].get("denormal_mode", "ieee,ieee"),
    )
    merged = {
        "exit": exit_name,
        "fastmath": fastmath,
        "denormal_mode": denormal_mode,
        "bindings": [],
        "deviations": [],
        "operation_fastmath": [],
        "ir_permissions": [],
    }
    for key in ("bindings", "deviations", "operation_fastmath", "ir_permissions"):
        seen = set()
        for p in perms_list:
            for item in p.get(key) or ():
                sig = json.dumps(item, sort_keys=True)
                if sig not in seen:
                    seen.add(sig)
                    merged[key].append(item)
    return merged


@dataclass(frozen=True)
class NativeFill:
    address: int
    count: int
    value: bytes
    owner: object

    def validate(self):
        pass

    def complete(self):
        pass


class Fill:
    def __init__(self, destination, value):
        desc = views.inspect(destination)
        views.Signature.require_writable(desc)
        if desc.dtype == "i32" and (type(value) is not int or not -(1<<31) <= value < 1<<31):
            raise ValueError("i32 fill requires a representable integer")
        self.destination = destination
        self.value = value
        self.desc = desc

    def compile(self):
        pass

    def enqueue(self):
        views.adapter(self.destination).fill(self.destination, self.value)

    launch = enqueue

    def native_calls(self):
        import numpy as np

        if str(self.desc.device) != "cpu":
            raise ValueError("native host fills require a CPU allocation")
        # A dense view may permute axes; writing one scalar remains contiguous.
        span = 1
        for stride, n in sorted(zip(self.desc.strides, self.desc.shape)):
            if n > 1 and stride != span:
                raise ValueError("strided fill cannot be exported as a contiguous native fill")
            span *= n
        dtype = self.desc.dtype
        if dtype == "bf16":
            import ml_dtypes
            dtype = ml_dtypes.bfloat16
        else:
            dtype = {"f16": "float16", "f32":"float32", "i32":"int32"}[dtype]
        return (NativeFill(self.desc.address, prod(self.desc.shape),
                           np.asarray(self.value, dtype=dtype).tobytes(), self.destination),)


class PreparedSequence(PreparedLaunch):
    def __init__(self, steps, labels, outputs, device, submit, completion_type, member_receipts=(), sharing=()):
        self.sharing = tuple(sharing)
        self.steps = tuple(steps)
        self.labels = tuple(labels)
        self.outputs = outputs
        self.device = device
        self.submit = submit
        self.completion_type = completion_type
        receipts = tuple(
            r for r in (
                member_receipts
                or tuple(getattr(s, "receipt", None) for s in self.steps if not isinstance(s, Fill))
            )
            if isinstance(r, dict)
        )
        merged_perms = _merge_numerical_permissions(receipts)
        self._receipt = (
            {"steps": list(receipts), "numerical_permissions": merged_perms}
            if merged_perms is not None
            else ({"steps": list(receipts)} if receipts else None)
        )

    @property
    def receipt(self):
        return self._receipt

    def compile(self):
        for step in self.steps:
            step.compile()

    def enqueue(self):
        for step in self.steps:
            step.enqueue()

    def result(self):
        self.wait_previous()
        return self.outputs

    def native_calls(self):
        self.wait_previous()
        return tuple(binding for step in self.steps for binding in
                     (step.native_calls() if isinstance(step, Fill) else (step.native_call(),)))

    def tuning_report(self):
        self.wait_previous()
        return {"sharing": list(self.sharing), "steps": [
            {"op": "fill", "slot": name, "value": step.value, "dtype": step.desc.dtype,
             "shape": tuple(step.desc.shape), "strides": tuple(step.desc.strides)}
            if isinstance(step, Fill) else {"op": "call", "kernel": name, **step.tuning_report()}
            for name, step in zip(self.labels, self.steps, strict=True)]}

    def compilation_report(self):
        return {"steps": [{"op":"fill"} if isinstance(step, Fill) else
                          {"op":"call", **step.compilation_report()} for step in self.steps]}
