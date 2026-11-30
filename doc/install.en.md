# Installation

On **Linux x86_64** (`glibc >= 2.28`, **Python ≥ 3.10**), install the prebuilt **`manylinux_2_28_x86_64`** wheel directly from PyPI. A single `intentdsl` wheel bundles all five exits' compilation units (**Triton**, **cuTile**, **Mojo**, **Weft**, and **BANG C**) and `libintentdsl.so` statically linked against MLIR 20.1.8 (exporting only the `ci_*` C ABI entry points), requiring no LLVM/MLIR SDK at runtime.

## Quick Install (GPU + x86 CPU)

```sh
python -m pip install "intentdsl[cuda,cpu]"
intentdsl setup --backend triton
intentdsl doctor
```

- `[cuda]` installs PyTorch and upstream GPU `triton`;
- `[cpu]` installs `weft-core` (bundling Clang 23 and `libomp.so`, with prebuilt wheels for CPython 3.10–3.13) and `triton-weft` in its standalone `triton_weft` namespace, coexisting cleanly with upstream GPU `triton` in the same virtual environment and process;
- `[cutile]` (optional): `python -m pip install "intentdsl[cutile]"` installs the NVIDIA `cuda-tile` backend;
- **Mojo exit**: once the Modular Mojo toolchain is installed, run `intentdsl doctor --backend mojo` to verify readiness.

## Cambricon MLU370 Hosts

MLU370 hosts (`x86_64`, `glibc >= 2.28`) install the exact same `intentdsl` wheel alongside host Cambricon NeuWare (`/usr/local/neuware` by default) and `torch_mlu` to compile and execute BANG C kernels in-place:

```sh
python -m pip install intentdsl
export NEUWARE_HOME="${NEUWARE_HOME:-/usr/local/neuware}"
intentdsl doctor --backend bangc
```

## RISC-V (`riscv64` / SG2044) Hosts

`weft-core` publishes native `auditwheel`-verified **`manylinux_2_38_riscv64`** wheels on PyPI (`glibc >= 2.38`, CPython 3.10 and 3.11). Upgrade `pip` to **24.2+** first so `pip` recognizes PEP 600 `manylinux_*_riscv64` platform tags:

```sh
python -m pip install -U "pip>=24.2"
python -m pip install triton-weft
```

To build the full `IntentDSL` compiler from source on `riscv64` against host `LLVM/MLIR 20.1.8`, follow [First Route](first-route.md).

## Verify Installation

Run the minimal row-wise Softmax kernel to verify end-to-end compilation and numerical accuracy:

```python
import torch
import intentdsl as I


@I.kernel
def softmax(x: I.In[I.f16, ("M", "N")], out: I.Out[I.f16, ("M", "N")]):
    for row in I.parallel(x.dim(0)):
        v = I.cast(x[row, :], I.f32)
        peak = I.reduce(v, axis=0, combine=I.max_num, init=I.neg_inf(I.f32))
        w = I.exp(v - peak)
        out[row, :] = I.cast(w / I.sum(w, axis=0, acc=I.f32), I.f16)


if __name__ == "__main__":
    x = torch.randn(64, 1024, dtype=torch.float16, device="cuda")
    y = I.jit(softmax, backend="triton").run(x)
    torch.testing.assert_close(y, torch.softmax(x.float(), dim=-1).half())
    print("softmax passed")
```

To run in-place correctness checks and benchmarks on the target machine, install `intentdsl-bench`:

```sh
python -m pip install intentdsl-bench
intent-bench list
```

## Building from Source (Compiler Development)

When developing MLIR dialects, passes, or exit printers, build out-of-source with **LLVM/MLIR 20.1.8**, CMake ≥ 3.22, and Ninja; see [First Route](first-route.md) and the [Handbook](manual.md).
