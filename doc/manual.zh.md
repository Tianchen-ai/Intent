# IntentDSL 工具书

## 1. 安装与诊断（install）

按源码仓 README，从同一工作目录构建 CompilerInfra 0.6.0 静态 SDK，安装同版本 Python 绑定，然后安装 IntentDSL 2.1.0。源码构建需要 Python ≥3.10、CMake、Ninja、C++17 和 LLVM/MLIR 20.1.8 的 PIC 静态库。安装生成的 wheel 后，运行机使用包内的编译库。

```sh
intentdsl setup --backend triton
intentdsl doctor --backend triton
```

setup 检查资产和前端；doctor 报告所选出口的依赖与设备状态。上游 GPU `triton` 与 CPU `triton-weft`（`weft-core`）采用独立命名空间，可在同一虚拟环境中共同安装（`python -m pip install "intentdsl[cuda,cpu]"`）。

| 后端 (`backend`) | 执行设备 | 外部工具链与运行时依赖 |
|---|---|---|
| `triton` | NVIDIA GPU | PyTorch (CUDA)、GPU `triton`、CUDA 驱动 |
| `cutile` | NVIDIA GPU (`SM90`/`SM120`) | PyTorch (CUDA)、`cuda-tile` (`cuda.tile`)、`nvcc` 与 CUDA 驱动 |
| `mojo` | x86_64 CPU (`AVX2`/`AVX-512`/`AMX`) | `mojo` 编译器（或设 `INTENT_MOJO`）、`gcc` + `libgomp.so`；可选 `oneDNN >=3.13,<4`（设 `ONEDNN_ROOT` 或 `INTENT_ONEDNN_LIB`） |
| `weft` | x86_64 / riscv64 CPU | `triton-weft` + `weft_core`、C/C++ 工具链、同构 CPU 亲和集（`taskset`） |
| `bangc` | Cambricon MLU (`MLU370`) | `cncc`（`mtp_372`）、`libcnrt.so`、`torch_mlu`、寒武纪驱动（`/dev/cambricon_dev*`）；library 档使用 `libcnnl.so` |

## 2. 作者语言与数值合同 (`language`)

IntentDSL 只解析 Python AST 生成类型化 `kir` IR，不把内核体当作 Python 解释执行。

- **方向与标量/视图注解**：`I.In[dtype, shape]`、`I.Out[dtype, shape]`、`I.InOut[dtype, shape]`；支持符号维度（如 `("M", "N")`）与标量参数（`I.f32`、`I.i32`、`I.u64`）。
- **结构化域与集合原语**：`I.parallel(...)` 声明并行实例域；`I.domain(0, extent)` 声明归约/流式成员轴；`I.static_range(K)` 声明编译期展开条带；内置 `I.reduce`、`I.sum`、`I.welford`、`I.cumsum`、`I.reduce_by_key`、`I.ordered_sum` 及矩阵/递推原语。
- `I.sin(x)`、`I.cos(x)` 接受弧度，`I.log2(x)` 计算以 2 为底的对数。三者逐元素作用于 FP32 标量或整行切片，保持输入的形状和类型，可在 Triton、cuTile 与 Mojo 出口使用。FP16 和 BF16 输入可先通过 `I.cast(x, I.f32)` 转换。
- **数值合同**：每个归约声明其组合操作与累加类型。`I.max_num` 与 `I.maximum` 的 NaN 行为不同。可用 `denormal_fp_math="preserve-sign"` 显式授权相应次正规数冲零，出口还需检查类型与目标能力。

在 CPU 与 MLU370 BANG C 上，普通 FP32 `I.exp(x)` 分别对齐 Inductor 的 `CppVecOverrides.exp` 与 `torch.softmax`（`cnnlSoftmaxForward_v2`），向量实现均使用 SLEEF u10 精度。`I.exp(x, approximate=True)` 对该调用授予 `afn`，允许在 CPU 上为收窄的点积权重选择 ATen SDPA 的近似指数，或在 BANG C 上选择 SFU `__bang_active_exphp`。`kir@canonical` 中的 `kir.exp_accuracy` 给出普通指数合同。[源码及实测](design/cpu-attention.md)

作者留白时，对齐同层 PyTorch 或 Inductor 操作的默认行为。普通 FP32 运算默认保留次正规数。窄精度矩阵点积另行登记输入类型、累加类型和目标原生行为。x86 的 AMX/VDPBF16PS 可将 BF16 次正规输入视零，次正规结果冲零。MLU370 以 `torch.bmm` 调用 CNNL 为参照：BF16 的次正规输入和正规输入乘出次正规结果两组实测均为零，FP16 的对应探针均保留 IEEE 次正规输入与 FP32 乘积累加。CUDA 按具体 MMA 指令登记。SG2044 的 BF16 路径提升到 FP32。

要求保留次正规数时可写 `I.jit(kernel, backend="weft", denormal_fp_math="ieee")`。要求 FP32 乘积可传 `float32_matmul_precision="highest"`。要求普通乘加分别舍入、归一化按源码执行可传 `fpmath_mode="strict"`。显式 `I.ordered` 保留作者的迭代顺序。在 `kir@canonical` 查看 `ci.semantics` 可追踪每项选择及出处。[各出口合同及反例](design/kir.md)

### 结果和参照不同时怎么判断

普通浮点运算不要求与某个参照逐位相同。遇到编译结果与参照不同时，按以下三步执行判定（完整判据见 [Intent-Bench 数值文档](https://github.com/Tianchen-ai/Intent-Bench/blob/main/docs/numerics.md)）：

1. **先看 `inspect` 里生效的许可**：检查已解析 IR 的生效数值许可、偏离及出处（运行 `compilerinfra-dev --library "$(python -c 'import intentdsl; print(intentdsl.library_path())')" --workspace . --output-dir ../.work/inspect inspect-readiness --exit <backend>`，或读取 `call.receipt["numerical_permissions"]`）。
2. **再跑 Bench 的数值判据**：执行 `intent-bench run <workload> --env <env.json> --output-root "$PWD/output" --impl intent-v2:<backend> --check-only`，查看 `results.json` 中的 `metadata.numerical_verdict`。
3. **按判据定性**：在判据内的，就是合同允许的差异；不在判据内的（硬检查失败、离群点或超出容差与 `same()` k 倍界），才是 bug 候选。

```python
import intentdsl as I

@I.kernel
def rms_norm(
    x: I.In[I.f32, ("M", "N")],
    gain: I.In[I.f32, ("N",)],
    out: I.Out[I.f32, ("M", "N")],
    inv_c: I.f32,
    eps: I.f32,
):
    for r in I.parallel(x.dim(0)):
        u = x[r, :]
        s = I.sum(u * u, axis=0, acc=I.f32)
        out[r, :] = (u * I.rsqrt(s * inv_c + eps)) * gain[:]
```

---

## 3. 模型接入与运行期调用 (`model`)

- **单内核 JIT、热调用与换 Buffer**：
  `kernel = I.jit(rms_norm, backend="bangc")`（或 `"triton"` / `"cutile"` / `"mojo"` / `"weft"`）。
  - `y = kernel.run(x, gain, 1.0 / N, 1e-6)`：一步完成分配、准备与执行。
  - `call = kernel.prepare(x, gain, 1.0 / N, 1e-6, outputs=y)`：分离准备与热执行（`call.execute()` 或返回异步句柄的 `call.launch()`）。更换输入/输出张量时再次调用 `kernel.prepare(x2, gain, 1.0 / N, 1e-6, outputs=y2)`，只要形状落在已编译产物的 `guard` 区间内即直接复用原生二进制，无需重编。
- **多阶段 `@I.program`**：静态捕获 `I.workspace`、`I.output`、`I.fill` 与子内核调用序列，在设备流或原生 CPU 任务区间内按序提交（完整示例见仓库 `examples/`）。
- **编译缓存与强制重编**：编译产物与调优结果默认缓存在 `${XDG_CACHE_HOME:-~/.cache}/intentdsl`（或 `INTENT_CACHE_DIR`），默认按 4 GiB 上限执行 LRU 淘汰（可通过 `INTENT_CACHE_MAX_SIZE` 调整）；设 `INTENT_ALWAYS_COMPILE=1` 可跳过缓存读取并在原缓存目录就地重编覆写对应键。

---

## 4. 组件开发（components）

组件登记和代价模型位于负责的节点或出口。先用 inspect 查实际注册位置，再从对应目录的 legalize、cost 或 runtime 源码追到发射点。

在源码仓中运行下列命令。脚本读取单内核作者输入 `doc/softmax.py`，在同一个开发会话中派生候选、编译到 KIR 边界，并用返回的编译句柄读取 trace。安装依赖是 README 中的可选 agent 包。

```sh
LIB=$(python -c 'import intentdsl; print(intentdsl.library_path())')
compilerinfra-dev --library "$LIB" --workspace . --output-dir ../candidate-output inspect
python examples/inspect_candidate.py
```

## 5. 公式、类型与示例（formulas）

在源码仓运行 `python examples/formulas.py`，逐项编译并用 Torch 验证下表九个公式。领域算子按目录组织在 `examples/<领域>/` 下。M、N、K 等是符号维，沿最后一轴归约。

九个示例逐项检查公式输出。<!-- SCOREBOARD-INLINE:START -->当前五出口同语义计分板覆盖 **367** 个完整调用（**348** 项同机同语义配对：**200 快、126 平、22 慢**，另有 **19** 项无同语义设备参照，主对照取同设备最快成熟实现）。[逐项计时与设备](scoreboard.md)<!-- SCOREBOARD-INLINE:END -->

| 算子 | 公式 | 函数与 DSL 原语 | 输入 → 输出 |
|---|---|---|---|
| ReLU | max(x, 0) | `relu` · `I.maximum` | `f16[M,N] → f16[M,N]` |
| Softmax | exp(x−max(x)) / Σ exp(x−max(x)) | `softmax` · `I.reduce, I.exp, I.sum` | `f16[M,N] → f16[M,N]` |
| RMSNorm | x · rsqrt(Σx²/N + ε) · g | `rms_norm` · `I.sum, I.rsqrt` | `f32[M,N], g[N], 1/N, ε → f32[M,N]` |
| LayerNorm | (x−μ) · rsqrt(E[x²]−μ²+ε) · g + b | `layer_norm` · `I.sum, I.rsqrt` | `f32[R,C], g[C], b[C], 1/C, ε → f32[R,C]` |
| Transpose | Y[j,i] = X[i,j] | `transpose` · `I.parallel` | `f16[M,N] → f16[N,M]` |
| Prefix sum | Y[i,j] = Σₖ≤ⱼ X[i,k] | `cumsum` · `I.cumsum` | `f32[M,N] → f32[M,N]` |
| Embedding | Y[t,:] = W[ids[t],:] | `embedding` · `I.gather_row` | `bf16[V,D], i64[T] → bf16[T,D]` |
| GEMM | C[i,j] = Σₖ A[i,k]B[k,j] | `gemm` · `I.contract` | `f16[M,K], f16[K,N] → f16[M,N]` |
| Q6_K GEMV | y[i] = Σⱼ dequant(W[i,j]) · quant(x)[j] | `q6k_gemv` · `I.quantize_q8k, I.quant_contract` | `u8[N,G,210], f32[G,256] → f32[N]` |

量化记录每 256 个值占 210 字节。前 192 字节为低、高位平面，后 16 字节为有符号子块尺度，末两字节为 FP16 尺度。激活按 256 元素分组量化为 Q8_K；乘积按子块尺度累加到 FP32。
