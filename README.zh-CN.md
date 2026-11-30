# IntentDSL

**写一次算子算法，编译到不同执行模型。**

[English](README.md) · [简体中文](README.zh-CN.md)

[文档站](https://tianchen-ai.github.io/Intent/) · [安装](https://tianchen-ai.github.io/Intent/getting-started/installation/) · [编译与运行](https://tianchen-ai.github.io/Intent/getting-started/usage/) · [工具书](doc/index.md) · [架构](doc/architecture.md) · [性能计分板](doc/plan/v0.6-semantics.md)

IntentDSL 是基于 [CompilerInfra](https://github.com/Tianchen-ai/compilerinfra) 构建的面向 GPU、CPU 和加速器的 Python kernel 语言与 MLIR 编译器。作者通过 `@I.kernel` 和 `@I.program` 描述张量计算、逻辑域、访问、状态与显式多 kernel 编排；编译器通过 passes 构造物理程序，发射到 **Triton**、**cuTile**、**Mojo**、**Weft** 和 **BANG C** 五个原生出口。

IntentDSL 是东山社区[天辰 AI 软件栈](https://gitee.com/dongshan-community/TianChen_Software_Stack)的组成部分。本仓库提供语言前端、MLIR 编译器、运行时绑定、示例与中英文工具书。开发主源位于 [GitHub](https://github.com/Tianchen-ai/Intent)，同步镜像位于 [Gitee](https://gitee.com/dongshan-community/Intent)。

![IntentDSL 论文原图：算法复用与编译器工作流](doc/images/paper-fig1-overview.png)

*论文原总览图（[PDF](doc/images/paper-fig1-overview.pdf)）。图中标签描述论文原型实现路径；当前原生出口为 Triton、cuTile、Mojo、Weft 与 BANG C。*

- **算法可编程**：在 `@I.kernel` 与 `@I.program` 中组合归约、收缩、索引访问、有序递推与多阶段编排，kernel 无需判断后端。
- **优化可沉淀**：`KIR` 中的共享语义分析与 `Block`、`CPU`、`DSA` 执行家族的 passes 组织所有权、复用和存储；下游编译器完成最终布局与指令 lowering。
- **普通 Python 调用**：通过 `I.jit` 编译为可复用 callable，传入 PyTorch tensor 或原生 buffer，在守卫范围内热复用原生产物，并查看 IR、回执与编译决策。

## 开始使用

IntentDSL 2.1.0 在 **Linux** 上从源码构建，需要 **Python ≥3.10**、Git、CMake ≥3.22、Ninja、C++17 编译器以及 **LLVM/MLIR 20.1.8** 开发包（含 TableGen 工具与 PIC 静态库）。通过 pip 构建的 wheel 内置了 `libintentdsl.so` 与配套资产，部署运行环境无需安装 LLVM/MLIR SDK。详细说明见[在线安装文档](https://tianchen-ai.github.io/Intent/getting-started/installation/)与[从源码到第一次测量](doc/first-route.md)。

### 从源码构建与安装

在空目录中构建 CompilerInfra 0.6.0 静态 SDK，并安装 `compilerinfra`、`compilerinfra-agent`、`intentdsl` 以及可选的独立评测套件 `Intent-Bench`：

```sh
git clone https://github.com/Tianchen-ai/compilerinfra.git
git clone https://github.com/Tianchen-ai/Intent.git
git clone https://github.com/Tianchen-ai/Intent-Bench.git
python3 -m venv .venv
source .venv/bin/activate
LLVM_PREFIX=$(llvm-config-20 --prefix)
cmake -S compilerinfra -B build/sdk -G Ninja \
  -DMLIR_DIR="$LLVM_PREFIX/lib/cmake/mlir" -DCMAKE_BUILD_TYPE=Release \
  -DCOMPILERINFRA_LINK_MLIR_DYLIB=OFF -DCMAKE_INSTALL_PREFIX="$PWD/sdk"
cmake --build build/sdk --parallel 8
cmake --install build/sdk
export CMAKE_PREFIX_PATH="$PWD/sdk:$LLVM_PREFIX"
python -m pip install ./compilerinfra/python ./compilerinfra/agent
python -m pip install ./Intent
python -m pip install -e ./Intent-Bench
```

### 检查后端并运行展示示例

以 GPU Triton 路线为例（需配备 NVIDIA GPU 及与 CUDA 版 PyTorch 兼容的驱动），验证安装并运行 [examples/demo/](examples/demo/) 中的多出口 RMSNorm 展示示例：

```sh
python -m pip install torch triton
intentdsl setup --backend triton
intentdsl doctor --backend triton
cd Intent
python examples/demo/rmsnorm_demo.py
```

`intentdsl setup` 检查打包的原生库、资产与前端绑定；`intentdsl doctor` 探测所选后端的外部工具链与设备状态。[examples/demo/](examples/demo/) 用同一份 RMSNorm 内核演示 Triton（以及可用的 CPU Mojo/Weft）多出口编译、FP64 数值校验及与 PyTorch eager、`F.rms_norm`、`torch.compile` 的完整调用耗时对比（可加 `--show-triton --show-ir` 打印生成代码与 KIR IR）。

| 后端（`backend`） | 目标设备 | 外部工具链与运行时依赖 |
|---|---|---|
| `triton` | NVIDIA GPU | CUDA 版 PyTorch、GPU `triton`、CUDA 驱动 |
| `cutile` | NVIDIA GPU（`SM90`/`SM120`） | CUDA 版 PyTorch、`cuda-tile`（`cuda.tile`）、`nvcc`、CUDA 驱动 |
| `mojo` | x86-64 CPU（`AVX2`/`AVX-512`/`AMX`） | `mojo` 编译器、`gcc` 与 `libgomp`；可选 `oneDNN >=3.13,<4` |
| `weft` | x86-64 或 RISC-V（RVV）CPU | `triton-weft`、`weft_core`、C/C++ 工具链；需与 GPU `triton` 分置独立虚拟环境 |
| `bangc` | 寒武纪 MLU（`MLU370`） | `torch_mlu`、`cncc`（`mtp_372`）、`libcnrt.so`；library 档使用 `libcnnl.so` |

## 编写并调用 kernel

下面代码对应仓库中的 [examples/first_kernel.py](examples/first_kernel.py)。请将 kernel 保存在 Python 文件中，以便前端解析 AST 生成类型化 `KIR` IR（内核体不会由 Python 解释执行）：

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

Kernel 描述逻辑行、归约与类型转换边界；编译器选择物理 ownership、分块、遍历与存储。Target 在宿主侧显式指定（`backend="triton"`、`"cutile"`、`"mojo"`、`"weft"` 或 `"bangc"`）。

- `kernel = I.jit(softmax, backend="triton")` 创建可复用的本机调用对象，实际输入 buffer 决定执行设备。
- `kernel.run(x)` 分配声明的 `Out` 张量，首次调用完成编译并执行；`kernel(x, out)` 直接写入调用方提供的输出。
- `call = kernel.prepare(x, outputs=out)` 分离准备与热执行（`call.execute()` 或异步 `call.launch()`）；更换张量且形状落在产物守卫范围内时直接复用原生二进制。
- `@I.program` 静态捕获 `I.workspace`、`I.output`、`I.fill` 与多 kernel 调用序列，重放时无宿主 Python 调度开销。

## 完整示例

在 `Intent` 仓根目录运行单核入门示例与工具书中的九个公式校验：

```sh
python examples/first_kernel.py
python examples/formulas.py
```

[examples/formulas.py](examples/formulas.py) 逐项编译并用 PyTorch 验证 ReLU、Softmax、RMSNorm、LayerNorm、Transpose、Prefix Sum、Embedding、GEMM 和 Q6_K 量化 GEMV 九个算子。安装包中的 `intentdsl.examples` 模块提供 30+ 个完整 kernel 与 `@I.program` 程序，覆盖 attention、FlashAttention 反向、分页解码 / MLA、ALiBi、状态空间扫描、归一化、量化收缩、稀疏访问与可变更新。输入输出类型与 DSL 原语速查见[工具书公式表](doc/manual.zh.md)。

### 独立算子评测（可选）

完整调用的对照、baseline 与数值裁决由独立仓库 [Intent-Bench](https://github.com/Tianchen-ai/Intent-Bench) 维护，编译器本身不依赖评测包。在已激活环境中进入 `Intent-Bench` 仓库：

```sh
cd ../Intent-Bench
intent-bench run softmax --env examples/environments/gpu.json --output-root "$PWD/output" \
  --case 64x1024-float16 --impl intent-v2:triton,triton --baseline triton --check-only
intent-bench run softmax --env examples/environments/gpu.json --output-root "$PWD/output" \
  --case 64x1024-float16 --impl intent-v2:triton,triton --baseline triton
```

也可通过 Python API 提交同一评测并检查结果：

```sh
export INTENT_BENCH_OUTPUT_ROOT="$PWD/output"
python - <<'PY'
from intent_bench import RunRequest, run, load_environment
outcome = run(RunRequest(
    "softmax", ("intent-v2:triton", "triton"),
    environment=load_environment("examples/environments/gpu.json"),
    cases=("64x1024-float16",), baseline="triton",
))
assert len(outcome.results) == 2 and outcome.exit_code == 0
print(outcome.directory)
PY
```

## 编译器如何组织

Pass 根据类型化语义、def-use、坐标关系、副作用与目标能力做决策；所有执行决定都在 MLIR IR 中形成并经 verifier 校验，再交由各出口的打印器拼写目标代码。GPU、CPU 与 DSA 由此共享算法语义，同时保留各自的执行与存储模型。

![论文原图：同一逻辑计算形成 GPU program、CPU task 层次和 DSA 局部存储程序](doc/images/paper-fig5-execution-models.png)

*论文原执行构造图（[PDF](doc/images/paper-fig5-execution-models.pdf)）：各执行模型分配所有权并在源 region 之间携带状态；CPU 局部块由实现要求塑形，DSA 依赖关系决定输入缓冲复用。*

![IntentDSL 编译树：Python kernel 经 KIR、Block、CPU tasks 与 DSA 降级至五个原生出口](doc/images/v2-compilation-tree.png)

*编译树结构（[PDF](doc/images/v2-compilation-tree.pdf)）：`KIR` 分别降级至 `Block`（接出 `Triton`、`cuTile` 与 `DSA` → `BANG C`）和 `CPU tasks`（接出 `Mojo` 与 `Weft`）。*

各节点边界与出口合同详见[产品架构文档](doc/architecture.md)、[在线编译器文档](https://tianchen-ai.github.io/Intent/compiler/)与[中文工具书](doc/index.md)。

## 跨执行模型的整体性能

### 论文评测：GPU、CPU 与 MLU

以下论文原图比较完整算子与相应目标上的手写或库实现。加速比为 **reference 耗时 / generated 耗时**，越高越好。计时采用完整算子耗时的中位数，包含准备与必要的布局转换，排除编译、JIT 与调优。这些是论文历史评测结果，测量口径详见[论文结果说明](doc/paper-results.md)。

![论文 GPU 整体性能：RTX 5090D 和 H100 上生成的 Triton/cuTile 与 Triton reference 对比](doc/images/paper-eval-gpu-triton-reference.png)

*GPU（[PDF](doc/images/paper-eval-gpu-triton-reference.pdf)）：RTX 5090D 与 H100 上 8 个代表性 workload 及全部 44 个共同 workload 的几何平均（RTX 5090D 上 Triton 1.18×、cuTile 1.20×；H100 上 Triton 1.27×、cuTile 1.24×，灰色柱为论文 Triton reference）。*

| x86 CPU · 7 个原生实现对比 | MLU370 · 6 个库实现对比 |
|---|---|
| <img src="doc/images/paper-eval-cpu-native.png" alt="论文 x86 Mojo 整体性能：与 5 个 MAX 和 2 个独立 Mojo 实现对比" width="360"> | <img src="doc/images/paper-eval-mlu-libraries.png" alt="论文 MLU BANG C 整体性能：与 CNNL、CNNL Extra 及 TMO 实现对比" width="360"> |
| [原 PDF](doc/images/paper-eval-cpu-native.pdf) | [原 PDF](doc/images/paper-eval-mlu-libraries.pdf) |

*CPU：同一 NUMA 节点内 8 个物理 x86 核上，7 个生成的 Mojo 程序对比 5 个 Modular/MAX 与 2 个独立 Mojo reference（逐 workload 比值）。MLU：MLU370 上 6 个生成的 BANG C 程序通过 CNCC/CNRT 对比 CNNL、CNNL Extra 与 TMO（逐 workload 比值）。*

### 当前五出口同语义计分板

<!-- SCOREBOARD-SUMMARY:START -->
在 RTX 5090 D、Xeon 8470Q 与 MLU370 上，[同语义计分板](doc/plan/v0.6-semantics.md)（[逐行 CSV](doc/plan/v0.6-semantics.csv)）覆盖 **360 项完整调用**，其中 **341 项**具有同设备、同数值口径参照：**189 快、131 平、21 慢**（按三轮交错测量的四分位离散度判定；另有 **19 项**位于 MLU370，因 CNNL / `torch_mlu` 缺少 BF16、FP8、INT32 输出或设备端线性代数原语而无同语义设备对照）。主对照统一取同设备上最快的成熟实现（包括 Inductor、库 kernel 与 eager），且候选与编译输出均须通过数值判据；逐项对比与回退说明见 [v0.6-semantics.md](doc/plan/v0.6-semantics.md)。

| 出口 | 设备 | 快 | 平 | 慢 | 无有效对照 |
|---|---|---:|---:|---:|---:|
| Triton | RTX 5090 D | 25 | 41 | 6 | 0 |
| cuTile | RTX 5090 D | 26 | 40 | 6 | 0 |
| BANG C | MLU370 | 32 | 13 | 8 | 19 |
| Mojo | Xeon 8470Q | 55 | 17 | 0 | 0 |
| Weft | Xeon 8470Q | 51 | 20 | 1 | 0 |
<!-- SCOREBOARD-SUMMARY:END -->

计分板中的代表性完整调用耗时：

- **反向 attention（FlashAttention backward）**：Xeon 8470Q（0–7 核，融合 SDPA 正式主行）上，Mojo 为 **111.14 ms**（同轮融合 SDPA **134.00 ms**），Weft 为 **107.70 ms**（同轮融合 SDPA **133.73 ms**）；RTX 5090 D 上，Triton（**612.35 µs**）与 cuTile（**660.99 µs**）均快于 Triton 参照（**765.54 / 765.31 µs**）；MLU370 上，BANG C 为 **64.45 ms**（同轮 ATen **72.78 ms**）。
- **CPU ALiBi attention**（Xeon 8470Q，0–7 核，SDPA 口径）：Mojo **31.88 ms** 对 ATen **60.21 ms**；Weft **32.70 ms** 对 ATen **60.58 ms**。
- **`rms_norm_backward`**（4096×4096 BF16，最新加入计分板的 workload）：计分板记录中，Xeon 8470Q 上 Mojo（**6.65 ms**）与 Weft（**13.05 ms**）显著快于 ATen（**103.07 / 98.28 ms**）。之后，共用代价模型加入了两阶段列归约和连续列 SIMD，同轮复测结果：
  - RTX 5090 D：Triton **102.40 µs**、cuTile **103.97 µs**，与 Inductor（**102.37 µs**）持平，原先是 272 / 166 µs；
  - Xeon（0–7 核）：Weft **3.73 ms**、Mojo **4.37 ms**，均快于 Inductor（**8.47 ms**）。

## 配合 agent 使用

随 `intentdsl` 一同安装的 `compilerinfra-agent` 通过 MCP 与 CLI 暴露编译器的查询、候选编译、对比与解释能力：

| 命令 | 职责 |
|---|---|
| `compilerinfra-agent` | Stdio MCP 服务，围绕已安装产品库暴露 `inspect`、`compile`、`derive`、`compare`、`explain` 与 `measure` |
| `compilerinfra-dev` | 单次 CLI 与持久 JSON-lines 会话，与 MCP 共享同一动作目录（可用 `compilerinfra-dev actions` 查看） |
| `intentdsl manual` / `intentdsl skills` | 离线中英文工具书（`--lang zh` / `--lang en`）及随包校验的产品 skills（[agent/skills/](agent/skills/intentdsl-development.md)） |

在 `Intent` 仓库中，可查询已注册编译单元或运行 [examples/inspect_candidate.py](examples/inspect_candidate.py) 中的派生与 trace 示例：

```sh
LIB=$(python -c 'import intentdsl; print(intentdsl.library_path())')
compilerinfra-dev --library "$LIB" --workspace . --output-dir ../candidate-output inspect
python examples/inspect_candidate.py
```

宿主配置与组件开发闭环见[中文工具书](doc/manual.zh.md)与[在线 MCP 指南](https://tianchen-ai.github.io/Intent/getting-started/mcp/)。

## 检查编译与数值合同

无需启动目标设备，即可检查产品编译树、生效配置、离线手册，或在任意命名边界查看 kernel 的 IR：

```sh
intentdsl layout
intentdsl-compile --layout
intentdsl manual --lang zh
LIB=$(python -c 'import intentdsl; print(intentdsl.library_path())')
compilerinfra-dev --library "$LIB" --workspace . --output-dir ../candidate-output \
  compile '{"input": "doc/softmax.py", "exit": "triton", "through": "kir@canonical", "author_input": true}'
```

### 数值默认与结果判定

作者留白时，默认行为对齐 PyTorch 与 Inductor。窄精度矩阵点积采用各目标登记的输入、累加与次正规数合同（例如原生 x86 BF16 点积指令可能冲零次正规数，而普通 FP32 运算保留次正规数）。可通过 `I.jit` 显式覆盖：

- `I.jit(kernel, backend="weft", denormal_fp_math="ieee")`：要求保留次正规数；
- `float32_matmul_precision="highest"`：要求 FP32 乘积；
- `fpmath_mode="strict"`：要求普通乘加分别舍入并按源码顺序归一化。

普通浮点正确性指结果满足作者合同，而非与某个参照逐位一致（完整判据见 [Bench 数值文档](https://github.com/Tianchen-ai/Intent-Bench/blob/main/docs/numerics.md)）。当编译结果与参照存在差异时：

1. 查看生效的数值许可与出处：运行 `compilerinfra-dev --library "$LIB" --workspace . --output-dir ../candidate-output inspect-readiness '{"exit": "triton"}'`，或读取 `call.receipt["numerical_permissions"]`；
2. 执行 Bench 数值裁决：`intent-bench run <workload> --env <env.json> --output-root "$PWD/output" --impl intent-v2:<backend> --check-only`；
3. 落在 Bench 判据内的差异属于合同允许范围，超出判据的结果才是 bug 候选。

完整工程细节见[中文工具书](doc/manual.zh.md)、[从源码到第一次测量](doc/first-route.md)与 [KIR 数值合同](doc/design/kir.md)。

## 参与贡献

开发新策略、微核或出口扩展前，请先查阅[产品架构文档](doc/architecture.md)、[中文工具书的组件开发章节](doc/manual.zh.md)与 [agent/skills/intentdsl-development.md](agent/skills/intentdsl-development.md)。问题反馈与可复现缺陷请提交至 [GitHub Issues](https://github.com/Tianchen-ai/Intent/issues)。

IntentDSL 采用 [Apache-2.0](LICENSE) 许可协议。第三方组件保留各自的声明与许可。
