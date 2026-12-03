# KIR Semantics and Numerical Contracts

`KIR` (`algorithm/kir`) is IntentDSL V2's target-independent algorithm IR. Authors express logical domains, accesses, reductions, contractions, and explicit state; `KIR` canonicalizes types, broadcasts, casts, alias groups, and numerical permissions (`ci.semantics`) before lowering to `Block` or `CPU`.

## Default Numerical Semantics

When the author omits explicit overrides, IntentDSL aligns defaults with PyTorch and Inductor:

- **Ordinary FP32 arithmetic**: Preserves IEEE subnormals (`denormal_fp_math="ieee"`).
- **Ordinary FP32 `I.exp(x)`**: Matches Inductor's `CppVecOverrides.exp` and `cnnlSoftmaxForward_v2` exponential accuracy (SLEEF u10 / 1 ULP target). Passing `I.exp(x, approximate=True)` attaches `afn` to that operation, licensing ATen SDPA's `fexp_u20` on narrowed CPU attention weights or SFU `__bang_active_exphp` on BANG C.
- **Ordinary FP32 division**: Preserves IEEE round-to-nearest (`RN`) unless `I.fdiv(a, b, approximate=True)` or `fast_math=True` licenses reciprocal approximations (`arcp`).
- **Narrow matrix contractions (`BF16` / `FP16` / `FP8` / `INT8`)**:

### Target Semantics of Narrow Dot Products { #窄精度点积的目标语义 }

Each exit registers its native matrix instruction's input, accumulator, and subnormal contract:
  - **x86 (`mojo`, `weft`)**: Native AMX / `VDPBF16PS` (`onednn-brgemm-bf16`) may flush BF16 subnormal inputs/outputs when permitted; passing `denormal_fp_math="ieee"` or `float32_matmul_precision="highest"` selects widened IEEE FP32 products.
  - **MLU370 (`bangc`)**: Matches `torch.bmm` (`cnnlStrideBatchMatMul_v3`): BF16 dot products flush subnormals to zero while FP16 preserves IEEE subnormals with FP32 accumulation ([Scoreboard](../scoreboard.md)).
  - **NVIDIA GPU (`triton`, `cutile`)**: Follows Tensor Core MMA operand/accumulator contracts; `float32_matmul_precision="highest"` requires exact FP32 products.
  - **RISC-V RVV (`weft` on SG2044)**: Widens BF16 contractions to IEEE FP32.

## Explicit Author Overrides on `I.jit`

- `denormal_fp_math="ieee"` or `"preserve-sign"`: Require IEEE subnormal preservation or license subnormal flushing.
- `float32_matmul_precision="highest"`: Disable TF32 / reduced-precision FP32 matrix products.
- `fpmath_mode="strict"`: Require separate multiply/add rounding (no FMA fusion) and source-order normalization.
- `I.ordered`: Preserves declared sequential reduction or recurrence order.

## Private Storage in Ordered Loops { #有序循环中的私有存储 }

Under `I.ordered`, `Block` may promote a bounded set of addresses that one owner accesses repeatedly into SSA values. For the given shape and strides, every access must decompose into the same owner coordinates plus a constant offset; a read after a write takes the most recent written value, and the original evaluation order and type conversions are preserved. When the address relation cannot be proven or the working set exceeds device capacity, the loop is left unchanged. This analysis is independent of reduction reassociation; its upstream counterpart is [MLIR affine-scalrep](https://mlir.llvm.org/docs/Passes/#-affine-scalrep).

The GPU ordered-owner path keeps binary64 array element types. Triton scalar double parameters are annotated explicitly, and exact double division and square root use the double overloads in libdevice. cuTile array descriptors support double, but the current Python launch ABI passes floating-point scalars as f32, so an f64 scalar parameter is diagnosed at compile time. [Triton libdevice](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/language/cuda/libdevice.py) · [CUDA Tile Python types](https://docs.nvidia.com/cuda/cutile-python/)

## Inter-Member Shared Computation { #成员间共享 }

During `@I.program` composition, `KIR` aligns argument views and proves equivalence across pure/read-only contractions, reductions, and causal bounds, allowing downstream `Block` and `CPU` planners to compute shared intermediates (such as `QK` and `dO·Vᵀ` tiles in backward attention) once across dependent members without violating numerical permissions or side-effect ordering.

Full implementation references and hardware counterexamples are documented in the Chinese specification (`doc/design/kir.md` on [GitHub](https://github.com/Tianchen-ai/Intent/blob/main/doc/design/kir.md)), [`Numerics.cpp`](https://github.com/Tianchen-ai/Intent/blob/main/levels/algorithm/kir/lowering/Numerics.cpp), and [Intent-Bench numerical criteria](https://github.com/Tianchen-ai/Intent-Bench/blob/main/docs/numerics.md).
