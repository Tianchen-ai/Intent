# 安装指南

在 **Linux x86_64**（`glibc >= 2.28`、**Python ≥ 3.10**）上，可直接从 PyPI 安装预编译的 **`manylinux_2_28_x86_64`** wheel。单个 `intentdsl` wheel 已内置 **Triton**、**cuTile**、**Mojo**、**Weft** 与 **BANG C** 五个出口的编译单元及静态链接 MLIR 20.1.8 的 `libintentdsl.so`（仅导出 `ci_*` C ABI 符号），运行环境无需安装 LLVM/MLIR SDK。

## 快速安装（GPU + x86 CPU）

```sh
python -m pip install "intentdsl[cuda,cpu]"
intentdsl setup --backend triton
intentdsl doctor
```

- `[cuda]` 安装 PyTorch 与上游 GPU `triton`；
- `[cpu]` 安装 `weft-core`（内置 Clang 23 与配套 `libomp.so`，提供 CPython 3.10–3.13 预编译 wheel）与独立命名空间的 `triton-weft`，可与上游 GPU `triton` 在同一虚拟环境和同一进程内共存；
- `[cutile]`（可选）：`python -m pip install "intentdsl[cutile]"`，安装 NVIDIA `cuda-tile` 后端；
- **Mojo 出口**：安装 Modular Mojo 工具链后执行 `intentdsl doctor --backend mojo` 探测就绪状态。

## 寒武纪 MLU370 目标机

MLU370 宿主机（`x86_64`、`glibc >= 2.28`）直接复用同一个 `intentdsl` wheel，配合宿主机已安装的 Cambricon NeuWare（默认 `/usr/local/neuware`）与 `torch_mlu` 就地编译与执行 BANG C：

```sh
python -m pip install intentdsl
export NEUWARE_HOME="${NEUWARE_HOME:-/usr/local/neuware}"
intentdsl doctor --backend bangc
```

## RISC-V（SG2044 / `riscv64`）目标机

`weft-core` 在 PyPI 上提供原生编译并通过 `auditwheel` 校验的 **`manylinux_2_38_riscv64`** 预编译包（`glibc >= 2.38`，支持 CPython 3.10 与 3.11）。安装前请先将 `pip` 升级至 **24.2+** 以识别 PEP 600 `manylinux_*_riscv64` 平台标签：

```sh
python -m pip install -U "pip>=24.2"
python -m pip install triton-weft
```

若需在 `riscv64` 上运行完整 `IntentDSL` 前端与编译器，请参考[从源码到第一次测量](first-route.md)基于本机 `LLVM/MLIR 20.1.8` 构建安装 `intentdsl`。

## 验证安装与运行示例

安装完成后，可直接克隆示例或运行最小 Softmax 内核验证端到端编译与数值精度：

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

如需在目标机就地复现基准评测与同语义计分板，可一并安装 `intentdsl-bench`：

```sh
python -m pip install intentdsl-bench
intent-bench list
```

## 从源码构建（编译器开发）

修改 MLIR 方言、Pass 或出口打印器时，需使用 **LLVM/MLIR 20.1.8**、CMake ≥ 3.22 与 Ninja 进行树外源码构建，完整步骤见[从源码到第一次测量](first-route.md)与[工具书](manual.md)。
