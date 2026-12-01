# Paper Evaluation (Historical Results)

These are the original IntentDSL paper figures. Speedup is **reference latency / generated latency** for a complete operator (higher is better), including required layout conversion and excluding compilation, JIT, and tuning. Current V2 measurements across five native exits use independent inputs and strongest same-device baselines in the [five-exit same-semantics scoreboard](scoreboard.md).

### GPU · Triton Reference

![Eight representative operators and the geometric mean across 44 common workloads on RTX 5090D and H100](images/paper-eval-gpu-triton-reference.png)

Both generated GPU providers use the same input precision and shape. GPU measurements use CUDA Graphs or the workload's CUDA-event protocol. [Original PDF](images/paper-eval-gpu-triton-reference.pdf)

### CPU · Native Programs

![Seven complete Mojo programs on eight physical x86 cores in one NUMA node](images/paper-eval-cpu-native.png)

Five references come from Modular/MAX and two from independent Mojo implementations. The seven bars are individual per-workload ratios. [Original PDF](images/paper-eval-cpu-native.pdf)

### MLU · Vendor Libraries

![Six BANG C programs on MLU370 compared with CNNL, CNNL Extra and TMO](images/paper-eval-mlu-libraries.png)

CNRT notifiers time the device work. Paged GQA includes the reference's Torch-MLU gather. [Original PDF](images/paper-eval-mlu-libraries.pdf)

The three plots and the execution-model illustration are reproduced from [paper assets and provenance](https://github.com/Tianchen-ai/Intent/tree/v1/images).
