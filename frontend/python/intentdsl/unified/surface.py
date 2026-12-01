"""Names available to source-captured kernels (and to Python tooling)."""

import math
from .types import DTYPES, SCALARS


class Intrinsic:
    def __init__(self, name):
        self.__name__ = name

    def __call__(self, *args, **kwargs):
        raise TypeError(f"{self.__name__} can be used inside an IntentDSL definition")


NAMES = {"LOG2E": math.log2(math.e), "PI": math.pi, "inf": math.inf}
NAMES.update({k: k for k in DTYPES})
for alias in ("and_", "or_", "not_"):
    NAMES[alias] = Intrinsic(alias)
NAMES["random"] = Intrinsic("random")
NAMES["random"].bits = Intrinsic("random.bits")
NAMES["random"].uniform = Intrinsic("random.uniform")
for name in (
    *SCALARS,
    "parallel",
    "ordered",
    "static_range",
    "domain",
    "subregion",
    "indices",
    "sum",
    "max",
    "min",
    "any",
    "all",
    "max_num",
    "min_num",
    "neg_inf",
    "pos_inf",
    "min_index",
    "max_index",
    "record",
    "where",
    "buffer",
    "full",
    "zeros",
    "reduce",
    "arg_reduce",
    "scan",
    "cumsum",
    "cummax",
    "reduce_by_key",
    "histogram",
    "region_fold",
    "region_scan",
    "matmul",
    "contract",
    "scaled_contract",
    "sparse_contract",
    "view_load",
    "view_store",
    "reshape",
    "transpose",
    "broadcast",
    "join",
    "gather",
    "scatter_unique",
    "scatter_reduce",
    "buffer_load",
    "buffer_store",
    "atomic",
    "random_bits",
    "uniform",
    "assume_in_bounds",
    "require",
    "workspace",
    "output",
    "fill",
    "saved",
):
    NAMES[name] = Intrinsic(name)
for ns, names in (
    ("reduce", ("sum", "max", "min", "any", "all")),
    ("arg_reduce", ("max", "min")),
    ("atomic", ("load", "store", "rmw", "compare_exchange")),
):
    for name in names:
        setattr(NAMES[ns], name, Intrinsic(f"{ns}.{name}"))
for fmt in ("e2m1", "e4m3", "e5m2", "e8m0", "sparse_2_4"):
    NAMES[fmt] = fmt
