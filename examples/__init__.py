"""Domain-organized IntentDSL operator examples (auto-discovered across subpackages)."""

import importlib
import pkgutil

__all__: list[str] = []

for _mod in sorted(pkgutil.iter_modules(__path__), key=lambda item: item.name):
    if not _mod.ispkg or _mod.name.startswith("_"):
        continue
    _domain = importlib.import_module(f".{_mod.name}", __name__)
    _names = getattr(
        _domain,
        "__all__",
        [name for name in vars(_domain) if not name.startswith("_")],
    )
    for _name in _names:
        globals()[_name] = getattr(_domain, _name)
        if _name not in __all__:
            __all__.append(_name)
