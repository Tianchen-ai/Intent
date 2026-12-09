# IntentDSL Agent 入口

提交先在临时 `staging` 与受影响下游一起通过 CI，再快进发布到 main。硬件测试使用候选依赖的确切 SHA；失败时保留 staging 供排查。

首次进入本仓时，先用已安装工具查询真实编译树、组件源码位置、本机可用后端与独立评测复现命令，不要凭文件名猜测：

```sh
compilerinfra-dev --workspace . layout
compilerinfra-dev --workspace . components '{"exit": "triton"}'
compilerinfra-dev --workspace . doctor
compilerinfra-dev --workspace . bench-describe softmax
```

也可直接调用产品 CLI：`intentdsl layout`、`intentdsl doctor`、`intentdsl manual --lang zh`。

## 仓库结构与扩展位置

- **四仓主线**：只维护 `compilerinfra`、`Intent`、`Intent-Bench`、`triton-weft` 四个公开仓，公开 `main` 即开发主线；提交与推送前由 `.githooks/pre-push`（`core.hooksPath`）执行 `gitleaks` 与私有词表检查。
- **添加 DSL 算子与示例**：所有 `@I.kernel` / `@I.program` 算子与入门示例统一放在 `examples/<领域>/`（`attention`、`elementwise`、`indexing`、`linalg`、`quantization`、`recurrences`、`reductions`、`demo`），不放进 `frontend/python/intentdsl/` 核心包。
- **添加编译器变换、策略或出口**：按 `layout` 定位所属单元（`levels/algorithm/kir`、`levels/execution/block`、`levels/execution/cpu`、`levels/storage/dsa` 或 `exits/<exit>`），在对应单元登记。最小 IR 回归测试按领域放入 `test/<领域>/`，文件名不带批次或版本号。
- **运行时与 PyTorch 集成**：编译产物与调优结果分目录缓存在 `${XDG_CACHE_HOME:-~/.cache}/intentdsl`；PyTorch 集成继承目标产物生态（Triton 用 `triton_op`/`wrap_triton`，其余出口用 `custom_op` + `register_fake`/`register_autograd` 或 `torch.library`）。
- **设计判断标准**：“成熟编译器里有没有这个东西？没有就回到根因去修。”

## 在目标机就地验证与评测

涉及 BANG C 的改动须在 MLU 上运行 `test/reductions/`，以及 `rg -l bangc test/` 找出的全部测试文件。

一律在目标机上树外构建（`cmake -S . -B build/intent`）、安装并就地运行 `intent-bench`（远端机器经外部 SSH 登录后在目标机本地执行，见 [Intent-Bench](https://github.com/Tianchen-ai/Intent-Bench)）：

```sh
INTENT_ROOT="$PWD" intent-bench run softmax --device cuda:0 --case 64x1024-float16 \
  --impl intent-v2:triton,inductor --baseline inductor
```

- `Intent-Bench` 中，workload 与数学 oracle 放在 `src/intent_bench/workloads/<领域>.py`，参照库绑定放在 `src/intent_bench/providers/<库>.py`，带许可证的上游参照放在 `src/intent_bench/references/<上游>/`。
- 运行输出默认写入 `${XDG_STATE_HOME:-~/.local/state}/intent-bench/runs/<id>/` 并原子更新 `latest` 软链接。

## 缺省语义与数值正确

未明示的语义先查同层上游默认实现（PyTorch Inductor、Triton、LLVM/MLIR、oneDNN、CNCC/CNNL），在所属单元登记出处并写入 IR（详见 [doc/design/kir.md](doc/design/kir.md)）。

正确指结果落在作者合同允许的范围内，不要求和某个参照逐位相同。浮点输出以同输入的 FP64 结果为准计误差：先按 dtype 默认容差比较；不通过时，编译结果的误差不超过参照实现自身误差的 k 倍也算正确（PyTorch Dynamo `same()`）。整数、索引、布尔和特殊值核对精确值。只有严格档下正确舍入的单步运算、作者声明的求值顺序和检测禁用变换的语义探针才逐位核对。NaN 或 Inf 位置不同、写了不该写的元素，即使误差在容差内也是错误。完整判据见 [Intent-Bench 数值文档](https://github.com/Tianchen-ai/Intent-Bench/blob/main/docs/numerics.md)。
