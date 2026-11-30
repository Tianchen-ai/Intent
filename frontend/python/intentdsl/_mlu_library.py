"""Process-lifetime dispatcher registrations for the torch_mlu 1.13 API."""

import torch

# This dispatcher allows one DEF block per namespace. Keep it alive as long
# as compiled operators can be called, including across public module reloads.
_library = torch.library.Library("intentdsl", "DEF")
# Cambricon's 1.13 build has a dedicated MLU dispatch key. Other vendor
# builds use PrivateUse1; both keys exist on the dedicated-key build.
_device_key = "MLU" if hasattr(torch._C.DispatchKey, "MLU") else "PrivateUse1"


def register(name, schema, eager, meta):
    _library.define(schema)
    _library.impl(name, eager, _device_key)
    _library.impl(name, meta, "Meta")
    _library.impl(name, meta, "AutogradMeta")
    return getattr(torch.ops.intentdsl, name)
