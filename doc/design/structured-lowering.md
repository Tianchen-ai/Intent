# 统一 KIR 的执行层接入与旧入口迁移

行号以开发基线 `89172e2d` 为准，可用 `git show 89172e2d:<path>` 复核。结构化方言依赖 astra-1 的 `0cff2306`。五个出口共用逐元素降级和张量面板的坐标推导。

## 已接通的逐元素路径

对完整矩形输出，Block 和 CPU 从 `kir.view_store` 的结果视图推导独立坐标。读按右对齐轴映射到这些坐标，已知单元素轴使用零。每个坐标保留原先读、计算、写的次序。中间的 `kir.map` 只有标量 operand，继续由 KIR 的 opcode/arity verifier 检查。当前实现复用既有 `block.owner_space`、`cpu.owner_task` 和 DSA direct owner supply。函数签名无需为投影视图追加参数。

`include/intentdsl/levels/algorithm/kir/ir/Elementwise.def` 将作者 opcode 关联到标准 arith/math 和各目标原语。前端仍拥有 `frontend/python/intentdsl/unified/ScalarOps.def` 的作者签名。出口在 legal 边界将 map 改写为选定原语、比较谓词、转换，或者一串带类型的 SSA 指令。Weft 消费 typed task IR，Mojo 的标量数学可调用 f32 libm，Triton 使用 tl/libdevice，cuTile 使用 ct，BANG C 使用标量设备函数。本次通过的输入/输出缓冲 ABI 为 f32、i32，中间谓词可为 i1。不同类型的 FMA、比较和 reinterpretation 各自保留其运算语义。已有的矩阵和行内特殊拼写仍由原有路径处理。

测试入口为 `test/kir/test_elementwise_lowering.py`。五个出口均从结构化 KIR 编到各自 callable 并生成真实包。每个出口覆盖 62 个用例，另外有一个 f64 组合的 legal 负例。Weft x86 的三角、反三角、双曲、误差函数、log1p、expm1、copysign、FMA、pow 和 rint 共 17 个内核另经下游编译并执行，每项抽查 2,048 组，包含 NaN、无穷、零和大幅值。未采集性能数据。 Triton 的 62 个产物离线编至 SM90，cuTile 的 62 个产物导出 TileIR 字节码，Mojo 的 62 个产物编成目标文件，Weft 的 62 个产物编成 x86 原生库；BANG C 验证到源码发射。

## 张量面板与执行

`levels/algorithm/kir/lowering/TensorPanels.cpp` 沿真实 SSA 边投影分块轴。矩阵乘的自由轴映射回相应输入，transpose 通过置换映回源轴，map 按操作数的秩和运行时广播 extent 拉取切片。直接写出的单轴二维 contraction 也可沿共同归约轴切开，并让左、右输入上的逐元素解码进入面板内。源码中的读保持原有支配位置，切片消费已读的张量值。

归一化加权收缩按最大值和加法的 combine region、identity、归约轴及指数输入的 def-use 识别。`batch_lhs`、`batch_rhs` 逐对投影，保留批次和头坐标。f16、bf16 的乘数扩展后按 `acc = f32` 累加。每个输出行在 `scf.for` 中保存 peak、mass 和加权累积值，各块用 `exp(old_peak-new_origin)` 重缩放旧累积。末态 peak、mass 同时供应输出与可选 LSE，原表达式决定 log、log2 及比例。全负无穷块使用有限 origin，非空且全负无穷的行保持原表达式的 NaN，空收缩返回加法单位元。`kir.strict_numerics` 和 `kir.normalization = "source"` 保留源图中先求峰值再求质量的顺序。

对于比较两个坐标的 `q >= k`，从切片边界和广播 extent 推出每一侧的闭区间。若 `q_max < k_min`，分支只生成屏蔽值，省去该块 score 的计算。若 `q_min >= k_max`，只生成 score。两者都不成立时才生成逐元素 mask。是否可以连 V 的读取和零权重乘法一起删除，还取决于 V 中 NaN/Inf 的可观察性。

`region_fold` 依次切同一源轴，多个源共享 offset 与尾块长度，captures 保持支配值。每块内联 summarize，再按 `combine(left,right)` 的参数次序更新累积。空域保留 identity。`region_scan` 先向 emit 提供 incoming，再通过 apply 计算 outgoing，用 `tensor.insert_slice` 发布本段。scan 输出的动态非分段轴目前需要额外的形状推导。三份实际的结构化 KIR 固件覆盖带 bias 和因果比较的加权收缩、record 状态 fold、发射前缀并返回终态的 scan。详见 `test/kir/test_tensor_panels.py`。

在 `block@panels` 与 `cpu@panels` 可检查张量形状、面板边界和状态循环。`PanelOwners.cpp` 在 `@formed` 从各输出的共有维度建立独立 owner，把切片、广播、转置、单轴收缩和带状态循环投影为有类型的标量访问。record 按字段分解，scan 使用传入状态和段内前缀，同一 owner 可发布最终状态。只有当索引和输入值不变且循环确定执行时，才能将只读子归约移出循环。CPU 继续沿 task 路径生成 Weft 或 Mojo，Block 将独立 owner 分给 Triton、cuTile 的线程块或 DSA direct owner supply。当前面板沿值通道可重复计算分数；专门的 MMA、AMX 和片上复用策略仍待实现及测量。

五出口的实际数值回归覆盖 batch/head、非整块 K 尾部、f16 或 bf16 输入、f32 输出、自然对数及以 2 为底的 LSE。Triton 和 cuTile 在 SM120 运行，Weft 和 Mojo 在 x86 运行，BANG C 在 MLU370-X8 运行。五个出口还执行 record fold、带终态的 prefix scan 和因果加权收缩。30 组算术回归按 MLIR 谓词及整数商余语义逐项核对，包括 i8 的高位比较与逻辑右移。大跨度测试分别在 CUDA 的稀疏映射页和 MLU 的两行矩阵上读取字节间隔 2 GiB 的元素。

## 后续目标指令优化与旧入口迁移

| 节点 | 现有耦合 | 要产生的 IR 与删除条件 |
|---|---|---|
| KIR → Block | `kir@canonical` 曾按函数首 op 切换矩阵、owner、row verifier | 独立 output tile 的坐标和迭代域来自 view/store、batch、free、contract 轴以及写依赖。将行列维度分给 CTA，归约轴分给同一 CTA 的循环。由类型选 MMA 或普通内积，由图中的 cast 固定舍入位置。新路径能覆盖形状尾块后，撤掉对应 matrix/owner 输入探测。 |
| KIR → CPU | `cpu.matrix_task`、`cpu.owner_task` 的外壳决定后续 lowering | 工作队列切 free axes，SIMD/RVV 切连续轴，累积状态和尾部谓词保存在任务内。按 layout、dtype、对齐选择本地 FMA、AMX 或库调用。顺序 scan 可直接实现，跨 worker 时先做有序 summary prefix，再并行 emit。 |
| Block → DSA | `dsa@formed` 的 verifier 依首 op 调用 verifyMatrix 或 verifyOwners | 从面板内 extract_slice 追到基址、stride 和坐标，按已识别的 full/partial/empty 区间形成 DMA、await、计算、回写。SRAM/NRAM/WRAM 容量和 live interval 决定切块与单双缓冲。record 的每个活跃分量独立分配，跨块状态在覆写输入槽前完成读取。这里仍需实现面板的存储选择和 BANG C 指令选择。 |
| Block → Triton / cuTile | 各自的 Panels、Rows 和 callable binder 重新识别特定 owner 或矩阵入口 | 在 execution 中已形成的坐标、mask、循环、矩阵指令分别映射到 tl、ct 的块访问与 dot/mma。两出口继续负责 layout/descriptor 指令的合法性。 |
| CPU → Weft / Mojo | 各自的 Ordered 与 Matrix lowering 二次识别 score、window 和折叠 | 以已划分的任务、向量区间和显式状态为输入。Weft 接收 typed KernelIR，Mojo 接收向量循环或 BRGEMM 调用。旧 `matchTiledTwoPassContraction` 和 replay 匹配由统一面板生成及复用分析取代。 |
| 投影 / 区间写 / 按键归约 | 合成参数、`write_offsets`、`fill_ranges`、`window_contract`、`count_keys`、`column_sum` 同时影响候选、cost、访问与发射 | 导出真实 view 的 affine 坐标和 stride；区间写使用有界 store；按键归约使用 domain、key、valid 与 combine 推导私有 bins 或原子合并；列和通过 reduce 的 axis 表达；window 由与域相交的坐标约束产生。各旧入口最后一处调用经新路径验证后，删除定义及其 verifier。 |

## 历史匹配器及现存耦合索引

`Normalized.cpp` 已于 `2c1e32f4` 删除。其父提交中的 `levels/algorithm/kir/ir/Normalized.cpp:38–48` 识别特定乘法常数和分支，`:51–63` 固定四个 BF16 视图，`:65–74` 固定五个参数和两个循环，`:93–122` 匹配权重、窄化及存储。`ScorePanel.h`、`ScorePanel.td` 和 `analysis/ScorePanel.cpp` 已于 `6f6ef3b8` 删除。仍需迁移的源头包括 `levels/algorithm/kir/ir/Matrix.cpp:9`、`ir/Ordered.cpp:55` 及 `include/intentdsl/levels/algorithm/kir/ir/ProjectedLayout.h:11`。旧 typed tile、native dot 和传输 primitive 可继续服务新的形成过程。

下表记录基线实现与声明中的逐文件命中。同一格的数字均为该行文件的行号。“矩阵/所有者”包含首 op 探测、后继 task 及对应 verifier/展开入口。“投影”包含 indexing、source、public_abi、iteration 和投影布局特化。“计数/列归约”包含 key_counts、sum_columns 等改名后的消费者。“旧分数分析”包含 repeatedScore、matchTiledTwoPassContraction、onlinePanelFusion、panelFoldSupply 和 causal owner 分析，须按它们实际提供的职责迁移；命中并不意味着应删除所有底层实现。

| 文件 | 关联职责与行号 |
|---|---|
| `exits/bangc/capabilities/Histogram.h` | 计数 102 |
| `exits/bangc/capabilities/Rows.cpp` | 窗口 71,115–116 |
| `exits/bangc/capabilities/SegmentGather.h` | 投影 71 |
| `exits/bangc/cost/Matrix.cpp` | 窗口 68,92,95 |
| `exits/bangc/legalize/Bind.cpp` | 矩阵 293,452；所有者 302,453–454；区间写 45；计数 50；列归约 51 |
| `exits/bangc/legalize/Broadcast.h` | 投影 3,18,57,64–65 |
| `exits/bangc/legalize/Matrix.cpp` | 窗口 2324,2518,2808 |
| `exits/bangc/legalize/Rows.cpp` | 投影 972–974,1016,1033；计数 256；列归约 2185 |
| `exits/bangc/legalize/Slab.h` | 投影 3,19–20,52–53 |
| `exits/cutile/capabilities/Index.h` | 投影 45 |
| `exits/cutile/capabilities/Rows.cpp` | 窗口 108,130,165 |
| `exits/cutile/emit/Kernel.cpp` | 所有者 16；计数 94；列归约 94 |
| `exits/cutile/emit/Tiles.cpp` | 所有者 181 |
| `exits/cutile/ir/Dialect.cpp` | 所有者 178,180–181,239,444 |
| `exits/cutile/ir/Tile.td` | 所有者 119；区间写 115；计数 92；列归约 95 |
| `exits/cutile/legalize/ArrayPanels.cpp` | 投影 90；窗口 315 |
| `exits/cutile/legalize/Views.cpp` | 矩阵 927,953,1789；所有者 363,628,922,924,1742,1757；投影 9,456,459,559,626,1755,1814；区间写 1058；窗口 37,955；计数 8,734,1057,1059；列归约 687,1059,2171 |
| `exits/mojo/cost/Matrix.cpp` | 矩阵 1；区间写 249–250 |
| `exits/mojo/emit/Exit.cpp` | 矩阵 4 |
| `exits/mojo/emit/MatrixPrinter.cpp` | 所有者 1567–1568,1747 |
| `exits/mojo/ir/Loop.td` | 计数 29；列归约 32 |
| `exits/mojo/ir/MatrixContracts.cpp` | 矩阵 5 |
| `exits/mojo/legalize/ABI.cpp` | 投影 3,98 |
| `exits/mojo/legalize/Loops.cpp` | 矩阵 8,522；所有者 508；投影 4,548；计数 3,77–78,232,473,536；列归约 6,77–78,232,536 |
| `exits/mojo/legalize/Matrix.cpp` | 矩阵 6,201；窗口 307,368,427,1357,1478 |
| `exits/mojo/legalize/Ordered.cpp` | 矩阵 6；所有者 2798,2801；列归约 4 |
| `exits/mojo/legalize/Rows.cpp` | 投影 3836；区间写 758,886；计数 3279,3940；列归约 1451,3280,3940 |
| `exits/triton/capabilities/Rows.cpp` | 窗口 72 |
| `exits/triton/emit/Columns.cpp` | 所有者 59 |
| `exits/triton/emit/Exit.cpp` | 矩阵 50,322,669–670；所有者 316,318,332,491,634,642；窗口 31,324；计数 721；列归约 721,728,737 |
| `exits/triton/ir/Dialect.cpp` | 所有者 239,241–242,300,543 |
| `exits/triton/ir/Ops.td` | 所有者 208；区间写 204；计数 180；列归约 194 |
| `exits/triton/legalize/Legalize.cpp` | 矩阵 18,175；所有者 73,77；计数 102,104,107,156；列归约 102 |
| `exits/triton/legalize/Panels.cpp` | 投影 50；窗口 426 |
| `exits/triton/legalize/Rows.cpp` | 投影 25 |
| `exits/weft/cost/Matrix.cpp` | 矩阵 2；窗口 79 |
| `exits/weft/emit/Exit.cpp` | 矩阵 5 |
| `exits/weft/emit/MatrixPrinter.cpp` | 所有者 1485 |
| `exits/weft/ir/Host.cpp` | 矩阵 8,319；所有者 308,322,396 |
| `exits/weft/ir/Host.td` | 所有者 280 |
| `exits/weft/ir/MatrixContracts.cpp` | 矩阵 5 |
| `exits/weft/legalize/Matrix.cpp` | 矩阵 6,522；窗口 759,867,2321,3198 |
| `exits/weft/legalize/Ordered.cpp` | 矩阵 9；所有者 4505,4831–4832,4896；列归约 7；旧分数分析 676,4545 |
| `exits/weft/legalize/OrderedPacking.cpp` | 所有者 246 |
| `exits/weft/legalize/Rows.cpp` | 投影 6,1999,2097,2108,2115–2117；区间写 2011–2012,2958,3033,3098；计数 2043,2066,2175,2329,2485,3227,3990；列归约 2043,2329,2485,3227,3992 |
| `include/intentdsl/levels/algorithm/kir/ir/ColumnFold.h` | 列归约 5,22 |
| `include/intentdsl/levels/algorithm/kir/ir/ContractionShape.h` | 窗口 39 |
| `include/intentdsl/levels/algorithm/kir/ir/Domain.h` | 投影 53–54,76–77,109–110,163,171,174,186,195 |
| `include/intentdsl/levels/algorithm/kir/ir/FastMath.h` | 窗口 126 |
| `include/intentdsl/levels/algorithm/kir/ir/Matrix.h` | 矩阵 5,10,13 |
| `include/intentdsl/levels/algorithm/kir/ir/Matrix.td` | 矩阵 3；窗口 14 |
| `include/intentdsl/levels/algorithm/kir/ir/Ordered.h` | 所有者 5–7 |
| `include/intentdsl/levels/algorithm/kir/ir/Ordered.td` | 所有者 5–6 |
| `include/intentdsl/levels/algorithm/kir/ir/PanelMap.h` | 窗口 7 |
| `include/intentdsl/levels/algorithm/kir/ir/Performance.h` | 投影 27–28,63 |
| `include/intentdsl/levels/algorithm/kir/ir/Permutation.h` | 投影 8 |
| `include/intentdsl/levels/algorithm/kir/ir/ProjectedLayout.h` | 投影 8,11–13,48,52 |
| `include/intentdsl/levels/algorithm/kir/ir/SiblingFold.h` | 列归约 10 |
| `include/intentdsl/levels/algorithm/kir/ir/Traffic.h` | 计数 27；列归约 27 |
| `include/intentdsl/levels/execution/block/decisions/KeyPanels.h` | 计数 20,24 |
| `include/intentdsl/levels/execution/block/decisions/PrivateBins.h` | 投影 31；计数 23 |
| `include/intentdsl/levels/execution/block/decisions/RowCapacity.h` | 投影 18,70 |
| `include/intentdsl/levels/execution/block/ir/ColumnFold.h` | 列归约 2,6–8,17 |
| `include/intentdsl/levels/execution/block/ir/Contraction.h` | 矩阵 45,48 |
| `include/intentdsl/levels/execution/block/ir/FoldIssue.h` | 旧分数分析 25–26 |
| `include/intentdsl/levels/execution/block/ir/MatrixIssue.h` | 窗口 25 |
| `include/intentdsl/levels/execution/block/ir/MatrixProgram.h` | 矩阵 14 |
| `include/intentdsl/levels/execution/block/ir/OwnerProgram.h` | 所有者 41 |
| `include/intentdsl/levels/execution/block/ir/Owners.h` | 所有者 32 |
| `include/intentdsl/levels/execution/block/ir/ScaleDispatch.h` | 矩阵 21–22 |
| `include/intentdsl/levels/execution/block/ir/Traffic.h` | 计数 9；列归约 9 |
| `include/intentdsl/levels/execution/cpu/ir/ColumnFold.h` | 列归约 2,6 |
| `include/intentdsl/levels/execution/cpu/ir/IndexedEffects.h` | 区间写 77 |
| `include/intentdsl/levels/execution/cpu/ir/MatrixTask.h` | 矩阵 21–23,26,32 |
| `include/intentdsl/levels/execution/cpu/ir/OrderedValue.h` | 旧分数分析 43,159 |
| `include/intentdsl/levels/execution/cpu/ir/Owners.h` | 所有者 5–6 |
| `include/intentdsl/levels/execution/cpu/ir/PrefixContraction.h` | 旧分数分析 51 |
| `include/intentdsl/levels/execution/cpu/ir/RepeatedScore.h` | 投影 32,34,44；旧分数分析 20 |
| `include/intentdsl/levels/execution/cpu/ir/ScoreCache.h` | 旧分数分析 87 |
| `include/intentdsl/levels/storage/dsa/ir/Matrix.h` | 矩阵 40 |
| `include/intentdsl/levels/storage/dsa/ir/Owners.h` | 所有者 9；旧分数分析 63,80 |
| `levels/algorithm/kir/ir/ColumnFold.cpp` | 列归约 1,10,72,114 |
| `levels/algorithm/kir/ir/Matrix.cpp` | 矩阵 9,11,14,19,22,25,31；窗口 170 |
| `levels/algorithm/kir/ir/Ops.td` | 所有者 162；区间写 157–158；计数 145；列归约 148 |
| `levels/algorithm/kir/ir/Ordered.cpp` | 所有者 55,57,98,103,105,107 |
| `levels/algorithm/kir/ir/SiblingFold.cpp` | 所有者 96；列归约 90 |
| `levels/algorithm/kir/ir/WeightedSibling.cpp` | 所有者 155；投影 159；列归约 162 |
| `levels/algorithm/kir/lowering/Boundaries.cpp` | 矩阵 370,459；所有者 371–372；投影 62,381；区间写 172,187；计数 118–119；列归约 118 |
| `levels/execution/block/analysis/Contraction.cpp` | 矩阵 255,265,342,345 |
| `levels/execution/block/analysis/FoldIssue.cpp` | 所有者 244,263；旧分数分析 456,470,546 |
| `levels/execution/block/analysis/Verify.cpp` | 计数 3,135,144；列归约 135,138 |
| `levels/execution/block/cost/Ordered.cpp` | 列归约 2,52；旧分数分析 195,198 |
| `levels/execution/block/cost/Tiles.cpp` | 投影 48,101；计数 209 |
| `levels/execution/block/decisions/Resident.cpp` | 列归约 19 |
| `levels/execution/block/decisions/strategies/Atomics.cpp` | 区间写 5 |
| `levels/execution/block/decisions/strategies/Contraction.cpp` | 矩阵 13 |
| `levels/execution/block/decisions/strategies/KeyReduction.cpp` | 计数 6,13,19,43,50；列归约 35,45,52 |
| `levels/execution/block/decisions/strategies/Ordered.cpp` | 所有者 22,64,77,190,319,357,480；列归约 2,17,19,238,241,457,461,556 |
| `levels/execution/block/decisions/strategies/Pointwise.cpp` | 投影 88；区间写 20–21；计数 22；列归约 22 |
| `levels/execution/block/ir/Dialect.cpp` | 所有者 42,44,101,220 |
| `levels/execution/block/ir/Ops.td` | 所有者 249；区间写 242,244–245；计数 219,225；列归约 222,228 |
| `levels/execution/block/lowering/Boundaries.cpp` | 矩阵 246,249,255；所有者 243–244；投影 160；区间写 133,167–168；计数 95,133,146,155,165,176,179；列归约 154,158,176,179 |
| `levels/execution/block/transforms/ColumnFold.cpp` | 列归约 1,48 |
| `levels/execution/block/transforms/EncodedPanels.cpp` | 窗口 1184 |
| `levels/execution/block/transforms/FoldStripes.cpp` | 投影 57,59–60,87,95,104,238,745–747；计数 227 |
| `levels/execution/block/transforms/FoldTiles.cpp` | 旧分数分析 13 |
| `levels/execution/block/transforms/MatrixProgram.cpp` | 矩阵 629,637 |
| `levels/execution/block/transforms/Normalize.cpp` | 矩阵 303；所有者 297,302；投影 61 |
| `levels/execution/block/transforms/OwnerProgram.cpp` | 所有者 5,9；列归约 3,12 |
| `levels/execution/block/transforms/OwnerTiles.cpp` | 旧分数分析 2146,2428–2429,2672–2673 |
| `levels/execution/block/transforms/OwnerTiles.h` | 旧分数分析 30,66,71 |
| `levels/execution/block/transforms/Realize.cpp` | 投影 23–24,28–29,66,68–69,336,402；区间写 79–80,90–91,93；计数 2,59,74,287–288,290,452；列归约 59,287–288,452 |
| `levels/execution/block/transforms/RowProgram.cpp` | 区间写 472；计数 474–475；列归约 474 |
| `levels/execution/cpu/cost/Contraction.cpp` | 矩阵 1；窗口 65,215 |
| `levels/execution/cpu/cost/Ordered.cpp` | 列归约 2,112–113 |
| `levels/execution/cpu/cost/Vector.cpp` | 区间写 27–28 |
| `levels/execution/cpu/decisions/Atomics.cpp` | 区间写 12 |
| `levels/execution/cpu/decisions/KeyReduction.cpp` | 计数 6,10；列归约 10 |
| `levels/execution/cpu/decisions/Matrix.cpp` | 矩阵 2,210,214,218,226,229,237,239,241,250,393,397；窗口 70,107,316,416,479 |
| `levels/execution/cpu/decisions/MatrixBuffers.cpp` | 矩阵 2,24,26,29,251,275,277,279,284–286,317,344,348,373 |
| `levels/execution/cpu/decisions/Ordered.cpp` | 矩阵 4；所有者 81,83,90,664,666,760,905,927,931；列归约 2,41,45,944,947,1108,1111,1228；旧分数分析 157,1026,1244 |
| `levels/execution/cpu/decisions/OwnerTraversal.cpp` | 旧分数分析 348 |
| `levels/execution/cpu/decisions/Pointwise.cpp` | 区间写 21,23；计数 35；列归约 35 |
| `levels/execution/cpu/decisions/RowTasks.cpp` | 区间写 101–102,195,197；计数 88,100,192,282；列归约 100,193 |
| `levels/execution/cpu/ir/Dialect.cpp` | 所有者 43,59,61,188 |
| `levels/execution/cpu/ir/Ops.td` | 矩阵 146；所有者 142–143；区间写 134–135；计数 120；列归约 123 |
| `levels/execution/cpu/lowering/Boundaries.cpp` | 矩阵 6,25–27,143,203–204,255,261,301,346–348；所有者 22–23,146,202,204,256,262,299,343 |
| `levels/execution/cpu/lowering/ColumnFold.cpp` | 列归约 1 |
| `levels/storage/dsa/analysis/OwnerStreams.cpp` | 旧分数分析 378,1442,1456–1457 |
| `levels/storage/dsa/analysis/SegmentedRowGather.cpp` | 所有者 50 |
| `levels/storage/dsa/analysis/Verify.cpp` | 矩阵 169；所有者 170–171；区间写 371；计数 392；列归约 392,397 |
| `levels/storage/dsa/cost/Ordered.cpp` | 旧分数分析 122 |
| `levels/storage/dsa/cost/Supply.cpp` | 计数 65 |
| `levels/storage/dsa/decisions/Matrix.cpp` | 矩阵 265,268,318,328；窗口 205 |
| `levels/storage/dsa/decisions/Ordered.cpp` | 所有者 239,241,355；旧分数分析 24,229,259,298,388,450,478 |
| `levels/storage/dsa/decisions/Supply.cpp` | 矩阵 872；所有者 871；投影 189,342–343；区间写 167,299；计数 45,302；列归约 45 |
| `levels/storage/dsa/ir/Ops.td` | 区间写 71 |
| `levels/storage/dsa/lowering/Stages.cpp` | 区间写 180–181 |
| `levels/storage/dsa/transforms/ReuseFragments.cpp` | 投影 65 |
