# Developing IntentDSL Components

IntentDSL compiles typed Python author kernels (`@intentdsl.kernel`) and static host sequences (`@intentdsl.program`) across five native JIT exits from one compilation tree (`product.json`):

- `levels/algorithm/kir` (`imported -> canonical`): author semantics, view projections, side effects, and explicit numerical permissions (`arith.fastmath` and function `denormal-fp-math`).
- `levels/execution/block` (`formed -> decided -> realized -> normalized`): instance grids, resident/streaming row traversals, tile contractions, and ordered owner tiles. Feeds `exits/triton` and `exits/cutile` at `block@normalized`, and `levels/storage/dsa` at `block@realized`.
- `levels/storage/dsa` (`formed -> supplied`): explicit NRAM/WRAM staging, double-buffered slot lifetimes, async DMA issue/wait/drain schedules, and owner streams. Feeds `exits/bangc` at `dsa@supplied`.
- `levels/execution/cpu` (`formed -> tasked -> buffers`): isolated OpenMP/Weft row tasks, packed right-hand panels, and thread-local scratch. Feeds `exits/weft` at `cpu@tasked` and `exits/mojo` at `cpu@buffers`.

## Entry Flow & Adding a Component

1. **Query live registration and benchmarks first** (`compilerinfra-dev` auto-discovers the installed `libintentdsl.so`):
   ```sh
   compilerinfra-dev --workspace . layout
   compilerinfra-dev --workspace . components '{"exit": "triton"}'
   compilerinfra-dev --workspace . doctor
   compilerinfra-dev --workspace . bench-describe <workload>
   ```
2. **Keep representation and layout boundaries clean**:
   - Place author `@I.kernel` / `@I.program` operators in `examples/<domain>/` (loaded by `Intent-Bench` via `INTENT_ROOT`), and minimal IR reproducers in `test/<domain>/`.
   - Structural choices, loop schedules, buffer capacities, and numerical guards must be formed in node/exit IR before terminal printing (`TerminalPrinter` only spells operations already in its terminal dialect).
3. **Derive, compare, explain, and measure in-place on the target machine**:
   - Derive a configuration or source patch candidate with `derive`, compare IR at the affected boundary with `compare`, verify strategy selection with `explain` and `impact`, and run full-call numerical and latency verification in-place on the target machine via `measure` or `INTENT_ROOT=$PWD intent-bench run ...` (which automatically acquires `/tmp/compilerinfra-<device>.lock` and writes to XDG `runs/<id>/` + `latest`).
   - Adopt (`adopt`) only when numerical contracts hold and complete-call latency improves; otherwise `discard`.
