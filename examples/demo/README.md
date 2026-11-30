# IntentDSL V2 演示：RMSNorm 多出口编译与对比

本示例用一个 4 行主体的 `rms_norm` 内核展示 IntentDSL V2 的完整闭环：

1. 直接在 Python 中用 `@I.kernel` 写出算法（并行域 + 归约语义）；
2. 编译到 GPU **Triton** 出口，使用 FP64 双参照 + PyTorch 默认容差判定数值正确；
3. 与 PyTorch eager、`F.rms_norm` 和 `torch.compile` 做完整调用计时对比；
4. 若本机已安装 **Mojo** 或 **Weft** CPU 出口，则将同一份内核再编译到 CPU 运行并校验（不可用时自动跳过）。

## 环境准备

先按仓库根目录 [`README.md`](../../README.md) 从源码构建 CompilerInfra SDK 并安装 `intentdsl`，再安装 GPU 运行时依赖：

```sh
python -m pip install torch triton
intentdsl setup --backend triton
intentdsl doctor --backend triton
```

如需同时演示 CPU 出口（可选）：

- **Mojo 出口**（可与 GPU Triton 共用虚拟环境）：安装 `mojo`（x86-64，需 `gcc` 与 `libgomp`），并将其加入 `PATH` 或设置 `export INTENT_MOJO=/path/to/mojo`；
- **Weft 出口**：需在独立虚拟环境中安装 `triton-weft` 与 `weft_core`（与 GPU `triton` 分开环境）。

## 运行命令

```sh
python examples/demo/rmsnorm_demo.py
```

常用参数：

```sh
# 打印生成的 Triton 源码和前端捕获的 KIR IR 前 25 行
python examples/demo/rmsnorm_demo.py --show-triton --show-ir

# 自定义形状或跳过 torch.compile
python examples/demo/rmsnorm_demo.py --rows 8192 --cols 4096 --no-compile
```
