"""Trial bindings preserve all views of each writable allocation."""

from .views import adapter


def storage_groups(items):
    """Connected components of overlapping storage intervals on one device."""
    groups = []
    for start, end, i in sorted(items):
        if groups and start < groups[-1][1]:
            base, limit, indices = groups[-1]
            indices.append(i)
            groups[-1] = (base, max(limit, end), indices)
        else:
            groups.append((start, end, [i]))
    return groups


class TrialBindings:
    def __init__(self, values, abi):
        groups = {}
        host = []
        self.values = list(values)
        self.restores = []
        for i, (value, slot) in enumerate(zip(values, abi)):
            if slot["direction"] == "Scalar":
                continue
            impl = adapter(value)
            device = impl.describe(value)[3]
            start, size = impl.storage_bounds(value)
            if str(device) == "cpu":
                host.append((start, start + size, i))
                continue
            groups.setdefault((impl, device), []).append((start, start + size, i))
        for start, end, indices in storage_groups(host):
            if all(abi[i]["direction"] == "In" for i in indices):
                continue
            import ctypes
            import numpy as np

            raw = np.ctypeslib.as_array(
                (ctypes.c_uint8 * (end - start)).from_address(start)
            )
            backing = np.empty(end - start + 256, dtype=np.uint8)
            off = (start - backing.ctypes.data) % 256
            shadow = backing[off : off + end - start]
            for i in indices:
                self.values[i] = adapter(values[i]).host_shadow(
                    values[i], shadow, start
                )
            if any(abi[i]["direction"] != "Out" for i in indices):
                self.restores.append(lambda dst=shadow, src=raw: np.copyto(dst, src))
        for (impl, device), items in groups.items():
            for start, end, indices in storage_groups(items):
                if all(abi[i]["direction"] == "In" for i in indices):
                    continue
                shadow, restore = impl.shadow_group([values[i] for i in indices], start, end)
                for i, view in zip(indices, shadow):
                    self.values[i] = view
                if any(abi[i]["direction"] != "Out" for i in indices):
                    self.restores.append(restore)
        self.values = tuple(self.values)

    def reset(self):
        for restore in self.restores:
            restore()


_FLUSH_BUFFERS = {}


def flush_l2(stream):
    """Evict device L2 before each timed autotune sample (outside the event interval).

    Adapted from RSH-a's L2-flush trial design (Tianchen-ai/Intent#6) and aligned with
    `triton.testing.do_bench` / `compilerinfra_bench`: allocates at least `max(256 MiB, 2 * L2)`
    per device and zeroes it on `stream` immediately ahead of the start event.
    """
    import torch

    device = torch.device(stream.device)
    dev_type = getattr(device, "type", "cuda")
    if dev_type == "mlu":
        if device.index is None and hasattr(torch.mlu, "current_device"):
            device = torch.device("mlu", torch.mlu.current_device())
        props = torch.mlu.get_device_properties(device)
        stream_ctx = torch.mlu.stream
    else:
        if device.index is None and hasattr(torch.cuda, "current_device"):
            device = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(device)
        stream_ctx = torch.cuda.stream
    l2_bytes = int(
        getattr(props, "L2_cache_size", 0)
        or getattr(props, "l2_cache_size", 0)
        or 0
    )
    words = (max(256 << 20, 2 * l2_bytes) + 3) // 4
    buffer = _FLUSH_BUFFERS.get(device)
    if buffer is None or buffer.numel() < words:
        buffer = torch.empty(words, dtype=torch.int32, device=device)
        _FLUSH_BUFFERS[device] = buffer
    with stream_ctx(stream):
        buffer.zero_()


def cuda_trials(trials, stream, submit):
    """Time each stateful invocation after restoring its complete allocation groups."""
    import torch

    times = []
    for _ in range(7):
        trials.reset()
        flush_l2(stream)
        before = torch.cuda.Event(enable_timing=True)
        after = torch.cuda.Event(enable_timing=True)
        before.record(stream)
        submit()
        after.record(stream)
        after.synchronize()
        times.append(1000.0 * before.elapsed_time(after))
    return times[2:]


def cuda_event_trials(stream, submit, warmup=3, samples=9):
    """Time stateless GPU invocations with batched CUDA events after warmup."""
    import torch

    for _ in range(warmup):
        submit()
    stream.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(samples)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(samples)]
    for start, end in zip(starts, ends):
        flush_l2(stream)
        start.record(stream)
        submit()
        end.record(stream)
    stream.synchronize()
    return [1000.0 * start.elapsed_time(end) for start, end in zip(starts, ends)]
