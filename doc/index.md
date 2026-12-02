# IntentDSL

**写一次算子算法，编译到不同执行模型。**

IntentDSL 是基于 [CompilerInfra](https://github.com/Tianchen-ai/compilerinfra) 构建的面向 GPU、CPU 和加速器的 Python kernel 语言与 MLIR 编译器。作者使用 `import intentdsl as I` 编写 `@I.kernel` 和 `@I.program`，描述逻辑域、张量访问、归约与多阶段编排；编译器通过 `KIR`、`Block`、`CPU` 与 `DSA` 构造物理程序，发射到 **Triton**、**cuTile**、**Mojo**、**Weft** 与 **BANG C** 五个原生出口。

![IntentDSL 总览：算法复用与编译器工作流](images/paper-fig1-overview.png)

*论文总览图（[PDF](images/paper-fig1-overview.pdf)）。图中目标标签对应原论文原型；当前 V2 五个原生出口为 Triton、cuTile、Mojo、Weft 与 BANG C。*

## 快速安装

在 **Linux x86_64**（`glibc >= 2.28`、**Python ≥ 3.10**）上可直接从 PyPI 安装预编译 `manylinux_2_28_x86_64` wheel（无需安装 LLVM/MLIR SDK；MLU370 共用同一 wheel，SG2044 `riscv64` 升级 `pip>=24.2` 后可直接安装 `manylinux_2_38_riscv64` 的 `"intentdsl[cpu]"`，详见[安装指南](install.md)）：

```sh
python -m pip install "intentdsl[cuda,cpu]"
intentdsl setup --backend triton
intentdsl doctor
```

## 快速导航

- **[安装指南](install.md)**：PyPI 预编译包安装（GPU `triton`/`cutile`、x86 CPU `weft`、MLU370 `bangc`、SG2044 `riscv64`）与安装校验。
- **[从源码到第一次测量](first-route.md)**：并排检出三仓，完成安装、`setup`/`doctor` 检查、首次 GPU kernel 编译运行与 `Intent-Bench` 数值/计时闭环。
- **[工具书（手册）](manual.md)**：安装与后端依赖、作者语言与数值合同、运行期 `I.jit` / `@I.program` 调用、组件开发查询及九个基础公式对照（同内容可通过离线 CLI `intentdsl manual --lang zh` 读取）。
- **[产品架构](architecture.md)**：`KIR` → `Block` / `CPU` / `DSA` 编译树、命名边界保证、五出口合同与运行期生命周期（含 [KIR 数值合同](design/kir.md) 与 [CPU Attention 设计](design/cpu-attention.md)）。
- **[五出口同语义计分板](scoreboard.md)**：同机最强成熟对照判定规则、双档语义对照、19 项 MLU370 无对照核查及原始 CSV 归档。
- **[论文历史结果](paper-results.md)** 与 **[V1 历史手册归档](v1/index.md)**：原论文评测图表及旧版 `/v1/` 工具书归档。

## 编译树与执行模型

![IntentDSL V2 编译树](images/v2-compilation-tree.png)

*编译树（[PDF](images/v2-compilation-tree.pdf)）：`KIR` 统一承接作者语义，向下分流至 `Block`（接出 `Triton`、`cuTile` 与 `DSA` → `BANG C`）和 `CPU tasks`（接出 `Mojo` 与 `Weft`）。*

## 当前五出口同语义计分板

<!-- SCOREBOARD-SUMMARY:START -->
在 RTX 5090 D、Xeon 8470Q 与 MLU370 上，[同语义计分板](scoreboard.md)（[逐行 CSV](https://github.com/Tianchen-ai/Intent-Bench/blob/main/results/v0.6/v0.6-semantics.csv)）覆盖 **367 项完整调用**，其中 **348 项**具有同设备、同数值口径参照：**200 快、126 平、22 慢**（按三轮交错测量的四分位离散度判定；另有 **19 项**位于 MLU370，因 CNNL / `torch_mlu` 缺少 BF16、FP8、INT32 输出或设备端线性代数原语而无同语义设备对照）。主对照统一取同设备上最快的成熟实现（包括 Inductor、库 kernel 与 eager），且候选与编译输出均须通过数值判据；逐项对比与回退说明见[计分板详情](scoreboard.md)。

| 出口 | 设备 | 快 | 平 | 慢 | 无有效对照 |
|---|---|---:|---:|---:|---:|
| Triton | RTX 5090 D | 26 | 39 | 7 | 0 |
| cuTile | RTX 5090 D | 29 | 37 | 6 | 0 |
| BANG C | MLU370 | 39 | 15 | 6 | 19 |
| Mojo | Xeon 8470Q | 55 | 16 | 1 | 0 |
| Weft | Xeon 8470Q | 51 | 19 | 2 | 0 |
<!-- SCOREBOARD-SUMMARY:END -->

## 展示示例与源码入口

在 [GitHub 源码仓](https://github.com/Tianchen-ai/Intent) 中可直接运行以下完整示例：

- [`examples/demo/rmsnorm_demo.py`](https://github.com/Tianchen-ai/Intent/blob/main/examples/demo/rmsnorm_demo.py)：单份 RMSNorm 内核跨出口编译、FP64 数值核对及与 PyTorch eager / `F.rms_norm` / `torch.compile` 同轮耗时对比；
- [`examples/first_kernel.py`](https://github.com/Tianchen-ai/Intent/blob/main/examples/first_kernel.py) 与 [`examples/formulas.py`](https://github.com/Tianchen-ai/Intent/blob/main/examples/formulas.py)：单核 Softmax 入门与九个核心算子公式校验；
- [`examples/inspect_candidate.py`](https://github.com/Tianchen-ai/Intent/blob/main/examples/inspect_candidate.py)：通过 `compilerinfra-dev` 派生候选、编译到命名边界并读取编译 trace。
