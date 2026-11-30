# 五出口同语义计分板

<!-- SCOREBOARD-SUMMARY:START -->
在 RTX 5090 D、Xeon 8470Q 与 MLU370 上，本计分板（[逐行 CSV](https://github.com/Tianchen-ai/Intent-Bench/blob/main/results/v0.6/v0.6-semantics.csv) · [无对照核查明细](https://github.com/Tianchen-ai/Intent-Bench/blob/main/results/v0.6/v0.6-unpaired.csv)）覆盖 **367 项完整调用**，其中 **348 项**具有同设备、同数值口径参照：**197 快、131 平、20 慢**（按三轮交错测量的四分位离散度判定；另有 **19 项**位于 MLU370，因 CNNL / `torch_mlu` 缺少 BF16、FP8、INT32 输出或设备端线性代数原语而无同语义设备对照）。主对照统一取同设备上最快的成熟实现（包括 Inductor、库 kernel 与 eager），且候选与编译输出均须通过数值判据。

| 出口 | 设备 | 快 | 平 | 慢 | 无有效对照 |
|---|---|---:|---:|---:|---:|
| Triton | RTX 5090 D | 25 | 41 | 6 | 0 |
| cuTile | RTX 5090 D | 26 | 40 | 6 | 0 |
| BANG C | MLU370 | 40 | 13 | 7 | 19 |
| Mojo | Xeon 8470Q | 55 | 17 | 0 | 0 |
| Weft | Xeon 8470Q | 51 | 20 | 1 | 0 |
<!-- SCOREBOARD-SUMMARY:END -->

## 评测与判定口径

1. **同设备最强成熟实现为主对照**：每一行从同设备已声明且通过数值判据的成熟候选（`Inductor` 原生编译产物、厂商/社区库 kernel 与 `eager`）中，由 `select_strongest_reference` 自动取三轮中位数最快者作为主对照；`eager` 同时保留在 CSV 的 `eager_reference` / `eager_us` 辅助列，Inductor 编译或数值失败均在 `inductor_status` / `inductor_note` 记录原生原因并回退次强同设备参照。
2. **数值正确先行**：浮点输出以同输入 FP64 oracle 为基准，先按 dtype 默认容差核对，再支持 PyTorch Dynamo `same()` 的同量级参照误差界；整数、布尔、索引、NaN/Inf 位置及未写区哨兵逐项硬核对。完整规则见 [Intent-Bench 数值判据](https://github.com/Tianchen-ai/Intent-Bench/blob/main/docs/numerics.md)。
3. **抗干扰与四分位离散度**：计时窗口通过设备独占锁与离散度门禁，快/平/慢分类基于三轮交错测量的四分位区间比值（`ratio_low` / `ratio_high`）判定。

## 同语义双档对照

当成熟库采用不同于作者默认的近似运算时，计分板同时保留作者默认严格档与显式授权同语义档，不在后台悄悄放宽默认语义：

### Xeon 8470Q · CPU attention（ms，0–7 核）

| 程序 | 数值口径与参照 | Mojo / 同轮参照 | Weft / 同轮参照 |
|---|---|---:|---:|
| `attention_unscaled_max` | 作者默认（SLEEF u10 `exp`），ATen 逐式组合 | 32.94 / 519.16 | 35.76 / 579.83 |
| `attention_unscaled_max` | 对齐 SDPA 口径（权重 `exp` 显式授予 `afn`） | 23.87 / 31.65 | 28.94 / 32.36 |
| `alibi_attention` | 作者默认，ATen 逐式组合 | 36.24 / 713.70 | 33.14 / 681.28 |
| `alibi_attention` | 对齐 SDPA 口径，含完整 SDPA 调用 | 31.88 / 60.21 | 32.70 / 60.58 |
| `flash_attention_backward` | 作者默认，ATen 按作者舍入点组合 | 172.99 / 444.57 | 274.73 / 328.20 |
| `flash_attention_backward` | 权重 `exp2` 显式授予 `afn`，融合 SDPA 正式主行 | 111.14 / 134.00 | 107.70 / 133.73 |

普通 FP32 自然指数默认对齐 Inductor `CppVecOverrides.exp`（SLEEF u10）。仅在对应权重指数显式授予 `afn` 时，CPU 出口才启用 ATen SDPA 的 `fexp_u20`。分段数据与数值核对见 [CPU attention 设计与实测](design/cpu-attention.md) 与 [两档四分位数 CSV](https://github.com/Tianchen-ai/Intent-Bench/blob/main/results/v0.6/cpu-attention-exp-modes.csv)。

### MLU370 · BANG C Softmax（µs）

- **作者默认档**（严格 IEEE RN 归一化除法 + u10 `exp`）：对比同口径 `aten:source`（CNNL `cnnlSoftmaxForward_v2` 使用近似倒数乘法，不满足严格 RN 商）。
- **`approximate_div` 显式授权档**（归一化商授予 `fastmath<arcp,afn>`）：直接与原生 `cnnl` 配对计分，7 个形状/类型组合均收录于主表 CSV。

## MLU370 无同语义设备对照的 19 项说明

全部 19 项均经设备探针与头文件核实，不以改变计算精度的 FP32 组合冒充同语义参照（逐行原因见 [`v0.6-unpaired.csv`](https://github.com/Tianchen-ai/Intent-Bench/blob/main/results/v0.6/v0.6-unpaired.csv)）：

- **15 项 BF16 用例**：MLU370（`mtp_372`）的 CNNL 仅在 MLU500 系列提供 BF16 逐元素、归一化与 attention 原语；
- **`program/fp8_gemm`（1 项）**：MLU370 ISA、`cnnlDataType_t` 与 `torch_mlu` 均不支持 `float8_e4m3fn`；
- **`program/int8_gemm`（1 项）**：`torch._int_mm` 回退 CPU，且 `cnnlMatMul_v2` / `cnnlQuantizeMatMul` 不支持片外 `INT32` 输出；
- **`group7/triangular_solve` 与 `program/cholesky`（2 项）**：`torch_mlu` 回退 CPU，`libcnnl` / `libcnnl_extra` / `libmluops` 无设备端 `trsm` / `potrf`。

## 原始数据归档

测量结果与逐行四分位数统一归档于独立评测仓 [Intent-Bench `results/v0.6/`](https://github.com/Tianchen-ai/Intent-Bench/tree/main/results/v0.6)：

- [`v0.6-semantics.csv`](https://github.com/Tianchen-ai/Intent-Bench/blob/main/results/v0.6/v0.6-semantics.csv)：当前五出口 367 项同语义计分板主表；
- [`v0.6-unpaired.csv`](https://github.com/Tianchen-ai/Intent-Bench/blob/main/results/v0.6/v0.6-unpaired.csv)：19 项无同语义设备对照的逐项核查明细；
- [`cpu-attention-exp-modes.csv`](https://github.com/Tianchen-ai/Intent-Bench/blob/main/results/v0.6/cpu-attention-exp-modes.csv)：Xeon CPU attention 默认档与 SDPA 档逐轮四分位数；
- [`v0.6-milestone.csv`](https://github.com/Tianchen-ai/Intent-Bench/blob/main/results/v0.6/v0.6-milestone.csv)：首轮五出口全量基线归档。
