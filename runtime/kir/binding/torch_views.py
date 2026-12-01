_TORCH_DTYPES = None
_STR_DTYPES = None


def _dtype_tables():
    global _TORCH_DTYPES, _STR_DTYPES
    if _STR_DTYPES is not None:
        return _TORCH_DTYPES, _STR_DTYPES
    import torch

    str_to_torch = {
        "bool": torch.bool,
        "i1": torch.bool,
        "i8": torch.int8,
        "u8": torch.uint8,
        "i16": torch.int16,
        "i32": torch.int32,
        "i64": torch.int64,
        "f16": torch.float16,
        "bf16": torch.bfloat16,
        "f32": torch.float32,
        "f64": torch.float64,
    }
    for name, attr in (
        ("u16", "uint16"),
        ("u32", "uint32"),
        ("u64", "uint64"),
        ("f8e4m3fn", "float8_e4m3fn"),
        ("f8e5m2", "float8_e5m2"),
        ("f8e4m3fnuz", "float8_e4m3fnuz"),
        ("f8e5m2fnuz", "float8_e5m2fnuz"),
    ):
        dt = getattr(torch, attr, None)
        if dt is not None:
            str_to_torch[name] = dt
    torch_to_str = {
        dt: name for name, dt in str_to_torch.items() if name != "i1"
    }
    _TORCH_DTYPES = torch_to_str
    str_to_torch["index"] = torch.int64
    _STR_DTYPES = str_to_torch
    return _TORCH_DTYPES, _STR_DTYPES


def torch_dtype(dtype):
    _, str_to_torch = _dtype_tables()
    if dtype not in str_to_torch:
        raise ValueError(f"This PyTorch build cannot allocate IntentDSL {dtype}; install a PyTorch build supporting this dtype.")
    return str_to_torch[dtype]


def describe_dtype(dtype):
    torch_to_str, _ = _dtype_tables()
    return torch_to_str.get(dtype)


def accepts(value):
    return any(
        cls.__module__.split(".")[0] == "torch" and cls.__name__ == "Tensor"
        for cls in type(value).__mro__
    )


def _untyped_storage(t):
    return t.untyped_storage() if hasattr(t, "untyped_storage") else t.storage().untyped()


def describe(a):
    torch_to_str, _ = _dtype_tables()
    return (
        torch_to_str.get(a.dtype),
        tuple(a.shape),
        tuple(a.stride()),
        a.device,
        _untyped_storage(a),
        a.data_ptr(),
        True,
    )


def allocate(shape, dtype, device):
    import torch

    return torch.empty(shape, dtype=torch_dtype(dtype), device=device)


def fill(value, scalar):
    value.fill_(scalar)
    if value.device.type != "cpu":
        import torch
        value.record_stream(getattr(torch, value.device.type).current_stream(value.device))


def shadow_group(views, start, end):
    import torch

    device = views[0].device
    backing = torch.empty(end - start + 256, dtype=torch.uint8, device=device)
    pad = (start - backing.data_ptr()) % 256
    clones, slices = [], []
    cursor = start
    for a in views:  # sorted by storage start by storage_groups
        base, size = storage_bounds(a)
        if base + size > cursor:
            count = base + size - cursor
            raw = torch.empty(0, dtype=torch.uint8, device=device).set_(
                _untyped_storage(a), cursor - base, (count,), (1,))
            slices.append((backing.narrow(0, pad + cursor - start, count), raw))
            cursor += count
        offset = pad + a.data_ptr() - start if a.numel() else pad
        if offset % a.element_size():
            raise ValueError("unaligned alias cannot participate in tuning")
        clones.append(torch.empty(0, dtype=a.dtype, device=device).set_(
            _untyped_storage(backing), offset // a.element_size(), a.shape, a.stride()))

    def restore():
        for destination, source in slices:
            destination.copy_(source)
    return clones, restore


def storage_bounds(v):
    root = _untyped_storage(v)
    return root.data_ptr(), root.nbytes()


def host_shadow(v, backing, start):
    import torch

    if not backing.size:
        return torch.empty_strided(v.shape, v.stride(), dtype=v.dtype)
    offset = v.data_ptr() - start
    byte_tensor = torch.from_numpy(backing)
    if offset % v.element_size():
        raise ValueError("misaligned typed alias in trial group")
    return torch.empty(0, dtype=v.dtype).set_(
        _untyped_storage(byte_tensor), offset // v.element_size(), v.shape, v.stride()
    )

def project(value,shape,strides,offset):
    return value.as_strided(shape,strides,value.storage_offset()+offset)
