# IntentDSL

**写一次算子算法，编译到不同执行模型。**

[English](README.md) · [简体中文](README.zh-CN.md)

[在线文档站](https://tianchen-ai.github.io/Intent/) · [安装指南](https://tianchen-ai.github.io/Intent/install/) · [第一次测量](https://tianchen-ai.github.io/Intent/first-route/) · [工具书](https://tianchen-ai.github.io/Intent/manual/) · [产品架构](https://tianchen-ai.github.io/Intent/architecture/) · [性能计分板](https://tianchen-ai.github.io/Intent/scoreboard/) · [V1 归档](https://tianchen-ai.github.io/Intent/v1/)

IntentDSL 是基于 [CompilerInfra](https://github.com/Tianchen-ai/compilerinfra) 构建的面向 GPU、CPU 和加速器的 Python kernel 语言与 MLIR 编译器。作者通过 `@I.kernel` 和 `@I.program` 描述张量计算、逻辑域、访问、状态与显式多 kernel 编排；编译器通过 passes 构造物理程序，发射到 **Triton**、**cuTile**、**Mojo**、**Weft** 和 **BANG C** 五个原生出口。

IntentDSL 是东山社区[天辰 AI 软件栈](https://gitee.com/dongshan-community/TianChen_Software_Stack)的组成部分。本仓库提供语言前端、MLIR 编译器、运行时绑定、示例与中英文工具书（[在线站点](https://tianchen-ai.github.io/Intent/)及仓库 [`doc/`](doc/index.md)）。开发主源位于 [GitHub](https://github.com/Tianchen-ai/Intent)，同步镜像位于 [Gitee](https://gitee.com/dongshan-community/Intent)。

![IntentDSL 论文原图：算法复用与编译器工作流](doc/images/paper-fig1-overview.png)

*论文原总览图（[PDF](doc/images/paper-fig1-overview.pdf)）。图中标签描述论文原型实现路径；当前原生出口为 Triton、cuTile、Mojo、Weft 与 BANG C。*

- **算法可编程**：在 `@I.kernel` 与 `@I.program` 中组合归约、收缩、索引访问、有序递推与多阶段编排，kernel 无需判断后端。
- **优化可沉淀**：`KIR` 中的共享语义分析与 `Block`、`CPU`、`DSA` 执行家族的 passes 组织所有权、复用和存储；下游编译器完成最终布局与指令 lowering。
- **普通 Python 调用**：通过 `I.jit` 编译为可复用 callable，传入 PyTorch tensor 或原生 buffer，在守卫范围内热复用原生产物，并查看 IR、回执与编译决策。

## 快速开始与展示示例

在 **Linux**（**Python ≥3.10**）上可直接从 PyPI 安装预编译 **`manylinux_2_28_x86_64`** wheel，单包内置五个出口的编译端与静态链接 MLIR 的 `libintentdsl.so`，运行环境无需安装 LLVM/MLIR SDK（`[cuda]` 拉取 `torch` 与 `triton`，`[cutile]` 拉取 `cuda-tile`，`[cpu]` 拉取 `weft-core` 与 `triton-weft`；MLU 共用同一 wheel 并配合宿主机 Neuware / `torch_mlu`，SG2044 `riscv64` 升级 `pip>=24.2` 后通过 `pip install triton-weft` 安装原生 `manylinux_2_38_riscv64` `weft-core`，Mojo 由 `intentdsl doctor` 探测）。详见[安装指南](https://tianchen-ai.github.io/Intent/install/)、[从源码到第一次测量](https://tianchen-ai.github.io/Intent/first-route/)（源码构建需 **LLVM/MLIR 20.1.8**、CMake ≥3.22、Ninja）与[在线工具书](https://tianchen-ai.github.io/Intent/manual/)。

```sh
python -m pip install "intentdsl[cuda,cpu]"
intentdsl setup --backend triton
intentdsl doctor --backend triton
python examples/demo/rmsnorm_demo.py
python examples/first_kernel.py
python examples/formulas.py
```

- **[`examples/demo/rmsnorm_demo.py`](examples/demo/rmsnorm_demo.py)**：用同一份 RMSNorm 内核演示多出口编译（Triton、Mojo、Weft）、FP64 数值校验及与 PyTorch eager、`F.rms_norm`、`torch.compile` 的完整调用耗时对比（可加 `--show-triton --show-ir` 查看生成代码与 `KIR` IR）。
- **[`examples/first_kernel.py`](examples/first_kernel.py)**：单核入门示例，将按行 Softmax 编译到 Triton 并用 PyTorch 核对输出：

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

- **[`examples/formulas.py`](examples/formulas.py) 与 [`examples/inspect_candidate.py`](examples/inspect_candidate.py)**：逐项验证九个基础公式（ReLU、Softmax、RMSNorm、LayerNorm、Transpose、Prefix Sum、Embedding、GEMM、Q6_K GEMV），并演示通过 `compilerinfra-dev` 派生候选与查看编译 trace。30+ 个完整 `@I.kernel` 与 `@I.program` 算子覆盖 attention、FlashAttention 反向、分页解码 / MLA、ALiBi、状态空间扫描、归一化、量化收缩、稀疏访问与可变更新。

## 编译器如何组织

Pass 根据类型化语义、def-use、坐标关系、副作用与目标能力做决策；所有执行决定都在 MLIR IR 中形成并经 verifier 校验，再交由各出口的打印器拼写目标代码。GPU、CPU 与 DSA 由此共享算法语义，同时保留各自的执行与存储模型。

![论文原图：同一逻辑计算形成 GPU program、CPU task 层次和 DSA 局部存储程序](doc/images/paper-fig5-execution-models.png)

*论文原执行构造图（[PDF](doc/images/paper-fig5-execution-models.pdf)）：各执行模型分配所有权并在源 region 之间携带状态；CPU 局部块由实现要求塑形，DSA 依赖关系决定输入缓冲复用。*

![IntentDSL 编译树：Python kernel 经 KIR、Block、CPU tasks 与 DSA 降级至五个原生出口](doc/images/v2-compilation-tree.png)

*编译树结构（[PDF](doc/images/v2-compilation-tree.pdf)）：`KIR` 分别降级至 `Block`（接出 `Triton`、`cuTile` 与 `DSA` → `BANG C`）和 `CPU tasks`（接出 `Mojo` 与 `Weft`）。*

各节点边界、出口合同与数值许可详见[在线产品架构](https://tianchen-ai.github.io/Intent/architecture/)（[本地](doc/architecture.md)）与 [KIR 数值合同](https://tianchen-ai.github.io/Intent/design/kir/)（[本地](doc/design/kir.md)）。

## 跨执行模型的整体性能

### 论文评测：GPU、CPU 与 MLU

以下论文原图比较完整算子与相应目标上的手写或库实现。加速比为 **reference 耗时 / generated 耗时**，越高越好。计时采用完整算子耗时的中位数，包含准备与必要的布局转换，排除编译、JIT 与调优。测量口径详见[论文结果说明](doc/paper-results.md)。

![论文 GPU 整体性能：RTX 5090D 和 H100 上生成的 Triton/cuTile 与 Triton reference 对比](doc/images/paper-eval-gpu-triton-reference.png)

*GPU（[PDF](doc/images/paper-eval-gpu-triton-reference.pdf)）：RTX 5090D 与 H100 上 8 个代表性 workload 及全部 44 个共同 workload 的几何平均（RTX 5090D 上 Triton 1.18×、cuTile 1.20×；H100 上 Triton 1.27×、cuTile 1.24×，灰色柱为论文 Triton reference）。*

| x86 CPU · 7 个原生实现对比 | MLU370 · 6 个库实现对比 |
|---|---|
| <img src="doc/images/paper-eval-cpu-native.png" alt="论文 x86 Mojo 整体性能：与 5 个 MAX 和 2 个独立 Mojo 实现对比" width="360"> | <img src="doc/images/paper-eval-mlu-libraries.png" alt="论文 MLU BANG C 整体性能：与 CNNL、CNNL Extra 及 TMO 实现对比" width="360"> |
| [原 PDF](doc/images/paper-eval-cpu-native.pdf) | [原 PDF](doc/images/paper-eval-mlu-libraries.pdf) |

*CPU：同一 NUMA 节点内 8 个物理 x86 核上，7 个生成的 Mojo 程序对比 5 个 Modular/MAX 与 2 个独立 Mojo reference。MLU：MLU370 上 6 个生成的 BANG C 程序通过 CNCC/CNRT 对比 CNNL、CNNL Extra 与 TMO。*

### 当前五出口同语义计分板

<!-- SCOREBOARD-SUMMARY:START -->
在 RTX 5090 D、Xeon 8470Q 与 MLU370 上，[同语义计分板](doc/scoreboard.md)（[逐行 CSV](https://github.com/Tianchen-ai/Intent-Bench/blob/main/results/v0.6/v0.6-semantics.csv)）覆盖 **367 项完整调用**，其中 **348 项**具有同设备、同数值口径参照：**200 快、126 平、22 慢**（按三轮交错测量的四分位离散度判定；另有 **19 项**位于 MLU370，因 CNNL / `torch_mlu` 缺少 BF16、FP8、INT32 输出或设备端线性代数原语而无同语义设备对照）。主对照统一取同设备上最快的成熟实现（包括 Inductor、库 kernel 与 eager），且候选与编译输出均须通过数值判据；逐项对比与回退说明见[计分板详情](doc/scoreboard.md)。

| 出口 | 设备 | 快 | 平 | 慢 | 无有效对照 |
|---|---|---:|---:|---:|---:|
| Triton | RTX 5090 D | 26 | 39 | 7 | 0 |
| cuTile | RTX 5090 D | 29 | 37 | 6 | 0 |
| BANG C | MLU370 | 39 | 15 | 6 | 19 |
| Mojo | Xeon 8470Q | 55 | 16 | 1 | 0 |
| Weft | Xeon 8470Q | 51 | 19 | 2 | 0 |
<!-- SCOREBOARD-SUMMARY:END -->

计分板中的代表性完整调用耗时：

- **反向 attention（FlashAttention backward）**：Xeon 8470Q（0–7 核，融合 SDPA 正式主行）上，Mojo 为 **111.14 ms**（同轮融合 SDPA **134.00 ms**），Weft 为 **107.70 ms**（同轮融合 SDPA **133.73 ms**）；RTX 5090 D 上，Triton（**612.35 µs**）与 cuTile（**660.99 µs**）均快于 Triton 参照（**765.54 / 765.31 µs**）；MLU370 上，BANG C 为 **64.45 ms**（同轮 ATen **72.78 ms**）。
- **CPU ALiBi attention**（Xeon 8470Q，0–7 核，SDPA 口径）：Mojo **31.88 ms** 对 ATen **60.21 ms**；Weft **32.70 ms** 对 ATen **60.58 ms**。
- **`rms_norm_backward`**（4096×4096 BF16）：RTX 5090 D 上 Triton **102.40 µs**、cuTile **103.97 µs** 与 Inductor（**102.37 µs**）持平；Xeon（0–7 核）上 Weft **3.73 ms**、Mojo **4.37 ms** 均快于 Inductor（**8.47 ms**）。

独立对照实现、数值判据与原始 CSV 归档由 [Intent-Bench](https://github.com/Tianchen-ai/Intent-Bench) 维护。

## 在线文档、Agent 协作与参与贡献

- **在线双语站点（`https://tianchen-ai.github.io/Intent/`）**：[中文工具书](https://tianchen-ai.github.io/Intent/manual/) · [English Handbook](https://tianchen-ai.github.io/Intent/en/manual/) · [第一次测量](https://tianchen-ai.github.io/Intent/first-route/) · [同语义计分板](https://tianchen-ai.github.io/Intent/scoreboard/)
- **Agent 与开发者入口**：树外构建安装（`cmake -S . -B build/intent`）后，直接执行 `compilerinfra-dev --workspace . layout`、`components`、`doctor`、`bench-describe <workload>` 定位编译单元、可用设备与评测复现命令（亦可调用 `intentdsl layout`、`intentdsl doctor`、`intentdsl manual --lang zh`，详见 [`AGENTS.md`](AGENTS.md) 与 [`agent/skills/`](agent/skills/intentdsl-development.md)）。
- **新增算子与目标机就地评测**：新增 `@I.kernel` / `@I.program` 算子放入 `examples/<领域>/`，最小 IR 测试放入 `test/<领域>/`；在 [Intent-Bench](https://github.com/Tianchen-ai/Intent-Bench) 中分别将 workload、参照库与带许可证上游基线放入 `src/intent_bench/workloads/<领域>.py`、`providers/<库>.py` 与 `references/<上游>/`，并在目标机就地执行 `INTENT_ROOT="$PWD" intent-bench run <workload> ...`。
- **参与贡献与反馈**：开发前请先查阅 [`doc/architecture.md`](doc/architecture.md) 与 [`doc/manual.zh.md`](doc/manual.zh.md)，启用本地钩子 `git config core.hooksPath .githooks`；问题与可复现缺陷请提交至 [GitHub Issues](https://github.com/Tianchen-ai/Intent/issues)。

IntentDSL 采用 [Apache-2.0](LICENSE) 许可协议。第三方组件保留各自的声明与许可。
