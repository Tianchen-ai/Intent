# IntentDSL

**Write an operator algorithm once. Compile it for different execution models.**

IntentDSL is a Python kernel language (`import intentdsl as I`) and MLIR compiler built on [CompilerInfra](https://github.com/Tianchen-ai/compilerinfra) for GPUs, CPUs, and domain-specific accelerators. Authors describe tensor computations, logical domains, reductions, state, and multi-kernel `@I.program` workflows once; compiler passes form verified physical programs across `KIR`, `Block`, `CPU`, and `DSA`, emitting native code through five exits: **Triton**, **cuTile**, **Mojo**, **Weft**, and **BANG C**.

![IntentDSL paper overview: algorithm reuse and compiler workflow](images/paper-fig1-overview.png)

*Original paper overview ([PDF](images/paper-fig1-overview.pdf)). Target labels reflect the paper prototype; current V2 native exits are Triton, cuTile, Mojo, Weft, and BANG C.*

## Quick Install

On **Linux x86_64** (`glibc >= 2.28`, **Python ≥ 3.10**), install the prebuilt `manylinux_2_28_x86_64` wheel directly from PyPI (no LLVM/MLIR SDK required; MLU370 uses the same wheel, and SG2044 `riscv64` installs native `manylinux_2_38_riscv64` `"intentdsl[cpu]"` wheels with `pip>=24.2`—see [Installation](install.md)):

```sh
python -m pip install "intentdsl[cuda,cpu]"
intentdsl setup --backend triton
intentdsl doctor
```

## Start Here

- **[Installation](install.md)**: Prebuilt PyPI installation across GPU (`triton`, `cutile`), x86 CPU (`weft`), MLU370 (`bangc`), and SG2044 (`riscv64`), plus smoke verification.
- **[First Route](first-route.md)**: Clone the three repositories side by side, run `setup`/`doctor`, execute your first GPU kernel, and verify complete calls with `Intent-Bench`.
- **[Handbook (Manual)](manual.md)**: Backend setup, author language & numerical contracts, `I.jit` / `@I.program` runtime integration, component inspection, and the nine reference formulas (identical to the offline `intentdsl manual --lang en` CLI).
- **[Product Architecture](architecture.md)**: Compilation tree (`KIR` → `Block` / `CPU` / `DSA`), verified IR boundaries, exit contracts, and runtime lifecycle (with [KIR Numerical Contracts](design/kir.md) and [CPU Attention](design/cpu-attention.md)).
- **[Same-Semantics Scoreboard](scoreboard.md)**: Strongest same-device baseline rules, explicit dual-tier semantic comparisons, MLU370 unpaired audit, and raw CSV archives.
- **[Paper Evaluation](paper-results.md)** & **[V1 Archive](v1/index.md)**: Historical paper evaluation plots and the preserved `/v1/` handbook.

## Compilation Tree Across Execution Models

![IntentDSL V2 compilation tree](images/v2-compilation-tree.png)

*Compilation tree ([PDF](images/v2-compilation-tree.pdf)): `KIR` captures target-independent semantics before lowering to `Block` (`Triton`, `cuTile`, and `DSA` → `BANG C`) and `CPU tasks` (`Mojo` and `Weft`).*

## Current Five-Exit Same-Semantics Scoreboard

<!-- SCOREBOARD-SUMMARY:START -->
Across RTX 5090 D, Xeon 8470Q, and MLU370, the [same-semantics scoreboard](scoreboard.md) ([per-row CSV](https://github.com/Tianchen-ai/Intent-Bench/blob/main/results/v0.6/v0.6-semantics.csv)) evaluates **367 complete calls**, of which **348** have a same-device reference under matching numerical semantics: **200 faster, 126 tied, and 22 slower** (classified from the interquartile spread across three interleaved rounds; the remaining **19** rows on MLU370 have no same-semantics device reference because CNNL/`torch_mlu` lacks BF16, FP8, INT32-output, or device linear-algebra primitives). Each row's primary baseline is the fastest mature implementation available on the same device—including Inductor (`torch.compile`), library kernels, and eager execution—with every candidate required to pass the numerical criteria; see the [scoreboard details](scoreboard.md).

| Exit | Device | Faster | Tied | Slower | Unpaired |
|---|---|---:|---:|---:|---:|
| Triton | RTX 5090 D | 26 | 39 | 7 | 0 |
| cuTile | RTX 5090 D | 29 | 37 | 6 | 0 |
| BANG C | MLU370 | 39 | 15 | 6 | 19 |
| Mojo | Xeon 8470Q | 55 | 16 | 1 | 0 |
| Weft | Xeon 8470Q | 51 | 19 | 2 | 0 |
<!-- SCOREBOARD-SUMMARY:END -->

## Showcase Examples

Run complete end-to-end scripts directly from the [Intent repository](https://github.com/Tianchen-ai/Intent):

- [`examples/demo/rmsnorm_demo.py`](https://github.com/Tianchen-ai/Intent/blob/main/examples/demo/rmsnorm_demo.py): Compiles one RMSNorm kernel across available exits, verifies FP64 accuracy, and benchmarks against PyTorch eager, `F.rms_norm`, and `torch.compile`;
- [`examples/first_kernel.py`](https://github.com/Tianchen-ai/Intent/blob/main/examples/first_kernel.py) & [`examples/formulas.py`](https://github.com/Tianchen-ai/Intent/blob/main/examples/formulas.py): Single-kernel Softmax starter and nine verified operator formulas;
- [`examples/inspect_candidate.py`](https://github.com/Tianchen-ai/Intent/blob/main/examples/inspect_candidate.py): Candidate derivation, boundary IR compilation, and trace inspection via `compilerinfra-dev`.
