# IntentDSL

**Write an operator algorithm once. Compile it for different execution models.**

[English](README.md) · [简体中文](README.zh-CN.md)

[Documentation](https://tianchen-ai.github.io/Intent/en/) · [Installation](https://tianchen-ai.github.io/Intent/en/getting-started/installation/) · [Usage](https://tianchen-ai.github.io/Intent/en/getting-started/usage/) · [Handbook](doc/index.en.md) · [Architecture](doc/architecture.md) · [Scoreboard](doc/plan/v0.6-semantics.md)

IntentDSL is a Python kernel language and an MLIR compiler built on [CompilerInfra](https://github.com/Tianchen-ai/compilerinfra) for GPU, CPU, and accelerator programs. Authors describe tensor computations, logical domains, accesses, state, and explicit multi-kernel composition with `@I.kernel` and `@I.program`. Compiler passes form the physical program and lower it through five native exits: **Triton**, **cuTile**, **Mojo**, **Weft**, and **BANG C**.

IntentDSL is a component of the Dongshan Community's [TianChen AI Software Stack](https://gitee.com/dongshan-community/TianChen_Software_Stack). This repository provides the language frontend, MLIR compiler, runtime bindings, examples, and bilingual handbook. Development is maintained on [GitHub](https://github.com/Tianchen-ai/Intent), with a [Gitee mirror](https://gitee.com/dongshan-community/Intent).

![IntentDSL paper overview: algorithm reuse and compiler workflow](doc/images/paper-fig1-overview.png)

*Original paper overview ([PDF](doc/images/paper-fig1-overview.pdf)). Target labels reflect the paper prototype; current native exits are Triton, cuTile, Mojo, Weft, and BANG C.*

- **Programmable algorithms:** compose reductions, contractions, indexed access, ordered recurrences, and multi-stage `@I.program` workflows without branching on hardware backends.
- **Reusable optimization:** shared semantic analyses in `KIR` and execution-family passes in `Block`, `CPU`, and `DSA` organize ownership, reuse, and storage; downstream compilers perform final layout and instruction lowering.
- **Ordinary Python calls:** compile once with `I.jit`, pass PyTorch tensors or native buffers, reuse warm calls across shapes within artifact guards, and inspect IR, receipts, and decisions.

## Get started

IntentDSL 2.1.0 builds from source on **Linux** with **Python ≥3.10**, Git, CMake ≥3.22, Ninja, a C++17 compiler, and **LLVM/MLIR 20.1.8** development packages (including TableGen tools and position-independent static archives). Installing the built wheel bundles `libintentdsl.so` and packaged assets, so deployment environments do not need an LLVM/MLIR SDK. See the [installation docs](https://tianchen-ai.github.io/Intent/en/getting-started/installation/) and [first-route guide](doc/first-route.md) for details.

### Build and install from source

Start in an empty directory to build the CompilerInfra 0.6.0 static SDK and install `compilerinfra`, `compilerinfra-agent`, `intentdsl`, and the optional independent benchmark suite `Intent-Bench`:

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

### Verify the backend and run the demo

For the GPU Triton route (NVIDIA GPU with a driver compatible with CUDA-enabled PyTorch), verify the installation and run the multi-exit RMSNorm showcase under [examples/demo/](examples/demo/):

```sh
python -m pip install torch triton
intentdsl setup --backend triton
intentdsl doctor --backend triton
cd Intent
python examples/demo/rmsnorm_demo.py
```

`intentdsl setup` verifies the bundled native library, assets, and frontend bindings; `intentdsl doctor` probes the selected backend's external toolchain and devices. The [examples/demo/](examples/demo/) showcase compiles one RMSNorm kernel to Triton (and CPU Mojo/Weft when available), checks FP64 numerical accuracy, and benchmarks against PyTorch eager, `F.rms_norm`, and `torch.compile` (pass `--show-triton --show-ir` to inspect generated code and KIR IR).

| Backend | Target | External requirements |
|---|---|---|
| `triton` | NVIDIA GPU | CUDA-enabled PyTorch, GPU `triton`, CUDA driver |
| `cutile` | NVIDIA GPU (`SM90`/`SM120`) | CUDA-enabled PyTorch, `cuda-tile` (`cuda.tile`), `nvcc`, CUDA driver |
| `mojo` | x86-64 CPU (`AVX2`/`AVX-512`/`AMX`) | `mojo` compiler, `gcc` and `libgomp`; optional `oneDNN >=3.13,<4` |
| `weft` | x86-64 or RISC-V (RVV) CPU | `triton-weft`, `weft_core`, C/C++ toolchain; use a separate venv from GPU `triton` |
| `bangc` | Cambricon MLU (`MLU370`) | `torch_mlu`, `cncc` (`mtp_372`), `libcnrt.so`; `libcnnl.so` for library implementations |

## Write and call a kernel

The script below is included at [examples/first_kernel.py](examples/first_kernel.py). Save kernels in a Python file so the frontend can parse their AST into typed `KIR` IR without executing the kernel body as Python:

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

The kernel declares logical rows, reductions, and cast boundaries; compiler passes select physical ownership, tiling, traversal, and storage. Target selection stays on the host (`backend="triton"`, `"cutile"`, `"mojo"`, `"weft"`, or `"bangc"`).

- `kernel = I.jit(softmax, backend="triton")` builds a reusable local callable; actual input buffers determine the execution device.
- `kernel.run(x)` allocates declared `Out` tensors, compiles on first use, and executes; `kernel(x, out)` writes into caller-supplied outputs.
- `call = kernel.prepare(x, outputs=out)` separates preparation from warm execution (`call.execute()` or asynchronous `call.launch()`), reusing the compiled native binary when new buffers satisfy the artifact guard.
- `@I.program` statically captures `I.workspace`, `I.output`, `I.fill`, and multi-kernel execution order without host Python overhead during replay.

## Complete examples

Run the single-kernel starter and the nine handbook formula checks from the `Intent` checkout:

```sh
python examples/first_kernel.py
python examples/formulas.py
```

[examples/formulas.py](examples/formulas.py) compiles and verifies nine operators against PyTorch: ReLU, Softmax, RMSNorm, LayerNorm, Transpose, Prefix Sum, Embedding, GEMM, and Q6_K quantized GEMV. The installed `intentdsl.examples` module provides 30+ complete kernels and `@I.program` workloads covering attention, FlashAttention backward, paged decode / MLA, ALiBi, state-space scans, normalizations, quantized contractions, sparse access, and mutable updates. See the [formula reference](doc/manual.en.md) for inputs, types, and DSL primitives.

### Measure complete calls with Intent-Bench (optional)

Comparisons, baselines, and numerical verdicts live in the independent [Intent-Bench](https://github.com/Tianchen-ai/Intent-Bench) repository; the compiler has no runtime dependency on it. From the `Intent-Bench` checkout in the activated environment:

```sh
cd ../Intent-Bench
intent-bench run softmax --env examples/environments/gpu.json --output-root "$PWD/output" \
  --case 64x1024-float16 --impl intent-v2:triton,triton --baseline triton --check-only
intent-bench run softmax --env examples/environments/gpu.json --output-root "$PWD/output" \
  --case 64x1024-float16 --impl intent-v2:triton,triton --baseline triton
```

The same workload can also be driven from Python:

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

## How the compiler is organized

Compiler passes consume typed semantics, def-use, coordinate relations, side effects, and target capabilities. Execution decisions are formed and verified in MLIR IR before each exit printer emits target code, allowing GPU, CPU, and DSA targets to share algorithm semantics while keeping distinct execution and storage models.

![Paper figure: one logical computation realized as a GPU program, CPU task hierarchy, and DSA local-storage program](doc/images/paper-fig5-execution-models.png)

*Original execution-model figure ([PDF](doc/images/paper-fig5-execution-models.pdf)): each execution model assigns ownership and carries state across source regions; CPU implementation requirements shape local blocks, while DSA dependencies govern input-buffer reuse.*

![IntentDSL compilation tree from Python kernel through KIR, Block, CPU tasks, and DSA to five native exits](doc/images/v2-compilation-tree.png)

*Compilation tree ([PDF](doc/images/v2-compilation-tree.pdf)): `KIR` lowers to `Block` (feeding `Triton`, `cuTile`, and `DSA` → `BANG C`) and `CPU tasks` (feeding `Mojo` and `Weft`).*

See the [architecture specification](doc/architecture.md), the [compiler documentation](https://tianchen-ai.github.io/Intent/en/compiler/), or the [English handbook](doc/index.en.md) for node boundaries and exit contracts.

## Performance across execution models

### Paper evaluation across GPU, CPU, and MLU

The following original paper figures compare complete operators against target-written implementations. Speedup is **reference latency / generated latency** (higher is better). Median operator latency includes preparation and required layout conversion, and excludes compilation, JIT, and tuning. These are historical paper results; see [paper evaluation notes](doc/paper-results.md) for full measurement scope.

![Paper GPU performance: generated Triton and cuTile against Triton references on RTX 5090D and H100](doc/images/paper-eval-gpu-triton-reference.png)

*GPU ([PDF](doc/images/paper-eval-gpu-triton-reference.pdf)): eight representative workloads and the geometric mean across all 44 common workloads on RTX 5090D (1.18× Triton, 1.20× cuTile) and H100 (1.27× Triton, 1.24× cuTile) against the paper's Triton references.*

| x86 CPU · 7 native comparisons | MLU370 · 6 library comparisons |
|---|---|
| <img src="doc/images/paper-eval-cpu-native.png" alt="Paper x86 Mojo performance against five MAX-based and two independent Mojo implementations" width="360"> | <img src="doc/images/paper-eval-mlu-libraries.png" alt="Paper MLU BANG C performance against CNNL, CNNL Extra, and TMO implementations" width="360"> |
| [Original PDF](doc/images/paper-eval-cpu-native.pdf) | [Original PDF](doc/images/paper-eval-mlu-libraries.pdf) |

*CPU: seven generated x86 Mojo programs on eight physical cores within one NUMA node compared against five Modular/MAX and two independent Mojo references (per-workload ratios). MLU: six generated BANG C programs on MLU370 compared against CNNL, CNNL Extra, and TMO using CNCC/CNRT (per-workload ratios).*

### Current five-exit same-semantics scoreboard

<!-- SCOREBOARD-SUMMARY:START -->
Across RTX 5090 D, Xeon 8470Q, and MLU370, the [same-semantics scoreboard](doc/plan/v0.6-semantics.md) ([per-row CSV](doc/plan/v0.6-semantics.csv)) evaluates **360 complete calls**, of which **341** have a same-device reference under matching numerical semantics: **189 faster, 131 tied, and 21 slower** (classified from the interquartile spread across three interleaved rounds; the remaining **19** rows on MLU370 have no same-semantics device reference because CNNL/`torch_mlu` lacks BF16, FP8, INT32-output, or device linear-algebra primitives). Each row's primary baseline is the fastest mature implementation available on the same device—including Inductor (`torch.compile`), library kernels, and eager execution—with every candidate required to pass the numerical criteria; see [v0.6-semantics.md](doc/plan/v0.6-semantics.md) for details.

| Exit | Device | Faster | Tied | Slower | Unpaired |
|---|---|---:|---:|---:|---:|
| Triton | RTX 5090 D | 25 | 41 | 6 | 0 |
| cuTile | RTX 5090 D | 26 | 40 | 6 | 0 |
| BANG C | MLU370 | 32 | 13 | 8 | 19 |
| Mojo | Xeon 8470Q | 55 | 17 | 0 | 0 |
| Weft | Xeon 8470Q | 51 | 20 | 1 | 0 |
<!-- SCOREBOARD-SUMMARY:END -->

Representative complete-call timings from the scoreboard:

- **FlashAttention backward:** on Xeon 8470Q (0–7 cores, fused SDPA contract), Mojo runs in **111.14 ms** vs same-round fused SDPA **134.00 ms**, and Weft runs in **107.70 ms** vs **133.73 ms**; on RTX 5090 D, Triton (**612.35 µs**) and cuTile (**660.99 µs**) both beat the Triton reference (**765.54 / 765.31 µs**); on MLU370, BANG C runs in **64.45 ms** vs ATen **72.78 ms**.
- **CPU ALiBi attention** (Xeon 8470Q, 0–7 cores, SDPA contract): Mojo **31.88 ms** vs ATen **60.21 ms**; Weft **32.70 ms** vs ATen **60.58 ms**.
- **`rms_norm_backward`** (4096×4096 BF16, the newest scoreboard workload): in the recorded scoreboard, Mojo (**6.65 ms**) and Weft (**13.05 ms**) are well ahead of ATen (**103.07 / 98.28 ms**) on Xeon 8470Q. Since then the shared cost model has gained two-stage column reductions and contiguous-column SIMD. Same-round re-measurements:
  - RTX 5090 D: Triton **102.40 µs** and cuTile **103.97 µs** tie Inductor (**102.37 µs**), down from 272 / 166 µs;
  - Xeon (cores 0–7): Weft **3.73 ms** and Mojo **4.37 ms**, both ahead of Inductor (**8.47 ms**).

## Use with an agent

Installing `compilerinfra-agent` alongside `intentdsl` exposes the compiler's inspection, candidate compilation, comparison, and explanation catalog to coding agents over MCP and CLI:

| Command | Responsibility |
|---|---|
| `compilerinfra-agent` | Stdio MCP server exposing `inspect`, `compile`, `derive`, `compare`, `explain`, and `measure` on the installed product library |
| `compilerinfra-dev` | One-shot CLI and persistent JSON-lines session sharing the same action catalog (`compilerinfra-dev actions`) |
| `intentdsl manual` / `intentdsl skills` | Offline bilingual manual (`--lang en` / `--lang zh`) and manifest-verified product skills ([agent/skills/](agent/skills/intentdsl-development.md)) |

From the `Intent` checkout, inspect the registered compilation units or run the scripted candidate session in [examples/inspect_candidate.py](examples/inspect_candidate.py):

```sh
LIB=$(python -c 'import intentdsl; print(intentdsl.library_path())')
compilerinfra-dev --library "$LIB" --workspace . --output-dir ../candidate-output inspect
python examples/inspect_candidate.py
```

See the [component guide](doc/manual.en.md) and the [MCP guide](https://tianchen-ai.github.io/Intent/en/getting-started/mcp/) for host integration.

## Inspect compilation and numerical contracts

Inspect the linked product tree, active configuration, offline manual, or a kernel's IR at any named boundary without launching the target kernel:

```sh
intentdsl layout
intentdsl-compile --layout
intentdsl manual --lang en
LIB=$(python -c 'import intentdsl; print(intentdsl.library_path())')
compilerinfra-dev --library "$LIB" --workspace . --output-dir ../candidate-output \
  compile '{"input": "doc/softmax.py", "exit": "triton", "through": "kir@canonical", "author_input": true}'
```

### Numerical defaults and verification

Author defaults follow PyTorch and Inductor. Narrow matrix products use each target's registered operand, accumulator, and subnormal contract (for example, native x86 BF16 dot instructions may flush subnormals while ordinary FP32 arithmetic preserves them). Request explicit overrides on `I.jit`:

- `I.jit(kernel, backend="weft", denormal_fp_math="ieee")` to preserve subnormals;
- `float32_matmul_precision="highest"` to require FP32 products;
- `fpmath_mode="strict"` for separate ordinary multiply/add rounding and source-order normalization.

Numerical correctness means satisfying the author contract rather than matching a reference bit-for-bit ([Bench numerical criteria](https://github.com/Tianchen-ai/Intent-Bench/blob/main/docs/numerics.md)). When an output differs from a reference:

1. Check active numerical permissions and provenance via `compilerinfra-dev --library "$LIB" --workspace . --output-dir ../candidate-output inspect-readiness '{"exit": "triton"}'` or `call.receipt["numerical_permissions"]`.
2. Run the Bench numerical verdict (`intent-bench run <workload> --env <env.json> --output-root "$PWD/output" --impl intent-v2:<backend> --check-only`).
3. Differences within the Bench criteria are permitted by the contract; failures outside the criteria are bug candidates.

For full details, see the [English handbook](doc/manual.en.md), [first-route guide](doc/first-route.md), and [KIR numerical contracts](doc/design/kir.md).

## Contribute

Start with [doc/architecture.md](doc/architecture.md), the component guide in [doc/manual.en.md](doc/manual.en.md), and [agent/skills/intentdsl-development.md](agent/skills/intentdsl-development.md) to locate owning nodes, exits, and verification flows. Questions and reproducible issues belong in [GitHub Issues](https://github.com/Tianchen-ai/Intent/issues).

IntentDSL is licensed under [Apache-2.0](LICENSE). Third-party components retain their own notices and licenses.
