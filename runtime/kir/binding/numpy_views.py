def accepts(value):
    return any(
        cls.__module__.split(".")[0] == "numpy" and cls.__name__ == "ndarray"
        for cls in type(value).__mro__
    )


def describe_dtype(dt):
    dtype = {"bool": "bool", "bfloat16":"bf16", "float8_e4m3fn":"f8e4m3fn",
             "float8_e5m2":"f8e5m2"}.get(dt.name)
    if dtype is None and dt.kind in ("i","u","f") and dt.isnative:
        dtype = dt.kind + str(8*dt.itemsize)
    return dtype


def describe(a):
    dtype = describe_dtype(a.dtype)
    if any(s % a.itemsize for s in a.strides):
        raise ValueError("nonintegral element stride")
    owner = a
    while getattr(owner, "base", None) is not None:
        owner = owner.base
    return (
        dtype,
        a.shape,
        tuple(s // a.itemsize for s in a.strides),
        "cpu",
        owner,
        a.ctypes.data,
        a.flags.writeable,
    )


def overlaps(a, b):
    import numpy as np

    if accepts(b):
        return np.may_share_memory(a, b)
    return (
        True  # Cross-container writable aliases require a common allocation contract.
    )


def numpy_dtype(dtype):
    if dtype in ("bf16", "f8e4m3fn", "f8e5m2"):
        try:
            import ml_dtypes
        except ModuleNotFoundError as exc:
            if exc.name != "ml_dtypes":
                raise
            raise RuntimeError(f"Allocating NumPy {dtype} requires ml-dtypes; install it with python -m pip install ml-dtypes.") from exc

        return {
            "bf16": ml_dtypes.bfloat16,
            "f8e4m3fn": ml_dtypes.float8_e4m3fn,
            "f8e5m2": ml_dtypes.float8_e5m2,
        }[dtype]
    return {
        "bool": "bool",
        "i1": "bool",
        "i8": "int8",
        "u8": "uint8",
        "i16": "int16",
        "u16": "uint16",
        "f16": "float16",
        "i32": "int32",
        "u32": "uint32",
        "f32": "float32",
        "i64": "int64",
        "index": "int64",
        "u64": "uint64",
        "f64": "float64",
    }[dtype]


def allocate(shape, dtype, device):
    import numpy as np
    return np.empty(shape, dtype=numpy_dtype(dtype))


def fill(value, scalar):
    value.fill(scalar)


def storage_bounds(a):
    import numpy as np
    from . import torch_views

    owner = describe(a)[4]
    if torch_views.accepts(owner):
        return torch_views.storage_bounds(owner)
    raw = (
        np.ndarray((owner.nbytes,), dtype=np.uint8, buffer=owner)
        if isinstance(owner, np.ndarray)
        else np.frombuffer(owner, dtype=np.uint8)
    )
    return raw.ctypes.data, raw.size


def host_shadow(v, backing, start):
    import numpy as np

    return np.ndarray(
        v.shape,
        dtype=v.dtype,
        buffer=backing,
        offset=v.ctypes.data - start,
        strides=v.strides,
    )

def project(value,shape,strides,offset):
    # Slicing once retains the source owner, including for non-contiguous inputs.
    # Construct against its original allocation with the source's byte offset.
    base=value
    while isinstance(getattr(base,"base",None),type(value)):base=base.base
    import numpy as np
    return np.ndarray(shape,dtype=value.dtype,buffer=base,offset=value.ctypes.data-base.ctypes.data+offset*value.itemsize,
                      strides=tuple(x*value.itemsize for x in strides))
