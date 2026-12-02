"""Read-only logical views over framework-owned device byte allocations."""

from math import prod


WIDTHS = {"f16": 2, "bf16": 2, "f32": 4, "i32": 4, "i64": 8,
          "i8": 1, "u8": 1, "f8e4m3fn": 1}


class ByteView:
    def __init__(self, backing, shape, dtype, strides=None, offset=0):
        import torch

        self.shape, self.dtype = tuple(shape), dtype
        width = WIDTHS[dtype]
        if backing.dtype != torch.uint8 or not backing.is_contiguous():
            raise ValueError("byte views require contiguous uint8 storage")
        if any(type(n) is not int or n < 0 for n in self.shape):
            raise ValueError("invalid byte view shape")
        if strides is None:
            strides = tuple(prod(self.shape[i + 1:]) for i in range(len(self.shape)))
        self.strides, self.offset = tuple(strides), offset
        if len(self.strides) != len(self.shape):
            raise ValueError("byte view rank differs from strides")
        deltas = [(n - 1) * s for n, s in zip(self.shape, self.strides)]
        lo = offset + sum(min(d, 0) for d in deltas)
        hi = offset + sum(max(d, 0) for d in deltas) + 1
        if offset < 0 or (prod(self.shape) and (lo < 0 or hi * width > backing.numel())):
            raise ValueError("byte view exceeds its allocation")
        self.backing, self.device = backing, backing.device

    def data_ptr(self):
        return self.backing.data_ptr() + self.offset * WIDTHS[self.dtype]

    def stride(self):
        return self.strides

    def record_stream(self, stream):
        self.backing.record_stream(stream)


def from_buffer(data, *, shape, dtype, device):
    """Copy exact host bytes, without asking the framework to convert dtype."""
    import torch

    shape = tuple(shape)
    raw = memoryview(data).cast("B")
    if len(raw) != prod(shape) * WIDTHS[dtype]:
        raise ValueError("host byte count differs from logical shape and dtype")
    if not str(device).startswith("mlu:"):
        raise ValueError("byte views require an MLU device")
    if len(raw):
        # Own the host snapshot too: callers may supply immutable or reused bytes.
        backing = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device)
    else:
        backing = torch.empty(0, dtype=torch.uint8, device=device)
    return ByteView(backing, shape, dtype)
