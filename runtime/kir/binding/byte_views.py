"""Bind public read-only byte views to the native logical tensor ABI."""

from . import torch_views


def accepts(value):
    # The public container lives outside the compiler's private module namespace,
    # just like numpy.ndarray and torch.Tensor in the other binding adapters.
    return any(cls.__module__ == "intentdsl.buffers" and cls.__name__ == "ByteView"
               for cls in type(value).__mro__)


def describe(value):
    return (value.dtype, value.shape, value.strides, value.device,
            torch_views._untyped_storage(value.backing), value.data_ptr(), False)


allocate = torch_views.allocate


def storage_bounds(value):
    return torch_views.storage_bounds(value.backing)


def project(value, shape, strides, offset):
    return type(value)(value.backing, shape, value.dtype, strides, value.offset + offset)
