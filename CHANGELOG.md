# Changelog

## 2.1.0

### Architecture Consolidation
- Finalize the V2 compilation tree on CompilerInfra `0.6.0`: `@I.kernel` and `@I.program` lower through `KIR` into `Block` (`triton`, `cutile`, and `DSA` → `bangc`) and `CPU tasks` (`mojo`, `weft`), with execution decisions formed and verified in MLIR IR before target emission.
- Relocate all domain operators and showcase scripts under `examples/<domain>/` and minimal IR reproducers under `test/<domain>/`, keeping the importable `intentdsl` core focused on language capture, compiler bindings, diagnostics (`setup`, `doctor`, `manual`), and runtime execution.
- Unify bilingual MkDocs documentation and homepage scoreboard summaries from a single source with automated drift checks.

### Direct `pip install` (`manylinux_2_28_x86_64` & `manylinux_2_38_riscv64`)
- Switch packaging to `scikit-build-core` + `cibuildwheel` and ship self-contained `intentdsl-2.1.0-py3-none-manylinux_2_28_x86_64.whl` and `intentdsl-2.1.0-py3-none-manylinux_2_38_riscv64.whl` wheels bundling all five exits' compilation units (`triton`, `cutile`, `mojo`, `weft`, `bangc`) with statically linked MLIR 20.1.8 and hidden internal symbols (exporting only the 12 `ci_*` C ABI entry points).
- Provide backend extras—`[cuda]` (`torch`, `triton`), `[cutile]` (`cuda-tile`), and `[cpu]` (`weft-core`, `triton-weft`, coexisting with GPU `triton` in the same virtual environment); MLU370 hosts install the `manylinux_2_28_x86_64` wheel alongside host NeuWare and `torch_mlu`, SG2044 `riscv64` hosts install `"intentdsl[cpu]"` natively (with `pip >= 24.2`), and Mojo is probed via `intentdsl doctor`.

### Native PyTorch Integration
- Integrate compiled `@I.kernel` and `@I.program` callables natively with PyTorch:
  - **Triton exit**: `torch.library.triton_op` and `wrap_triton` for full-graph `torch.compile(fullgraph=True)` capture and Inductor fusion.
  - **cuTile, Mojo, and Weft exits**: `torch.library.custom_op` with symbolic `register_fake` shape/stride inference derived from `KIR` contracts and `register_autograd` backward support, passing `torch.library.opcheck`.
  - **BANG C (MLU)**: `torch.library.Library` registration for `MLU` eager dispatch and `Meta` shape inference.

### In-Place Runtime & Persistent Disk Cache
- Separate compilation artifacts and autotune winners in a persistent XDG disk cache keyed by IR, numerical permissions, target architecture, toolchain identity, and build ID.
- Expose zero-overhead warm `prepare` / `warmup` execution paths with stream, allocator, dtype, and multi-device guards, and eliminate background completion thread pools.

### Numerical Contracts & Evaluation
- Record effective per-operation numerical permissions (`fpmath_mode`, `fast_math`, `denormal_fp_math`, native matrix dot contracts) at compiled boundaries and verify all five exits against same-input FP64 oracles and strongest same-device baselines via [Intent-Bench](https://github.com/Tianchen-ai/Intent-Bench) ([scoreboard](doc/scoreboard.md)).
