# 论文历史评测结果

以下图表来自 IntentDSL 原论文评测。加速比定义为 **reference 耗时 / generated 耗时**（越高越好），比较完整算子调用的中位数耗时（包含必要的布局转换，不含编译、JIT 与首次调优）。当前 V2 五出口同语义评测使用独立的输入与同机最强成熟对照，详见[五出口同语义计分板](scoreboard.md)。

### GPU · 对比 Triton 参考实现

![RTX 5090D 与 H100 上 8 个代表性算子及 44 个公共算子的几何平均加速比](images/paper-eval-gpu-triton-reference.png)

两个生成的 GPU 出口使用相同的输入精度与形状，采用 CUDA Graph 或对应 workload 的 CUDA Event 计时协议。[原图 PDF](images/paper-eval-gpu-triton-reference.pdf)

### CPU · 对比原生程序

![单 NUMA 节点 8 个物理 x86 核上 7 个完整 Mojo 程序对比](images/paper-eval-cpu-native.png)

其中 5 个参照来自 Modular/MAX，2 个来自独立 Mojo 实现，柱状图为逐算子比值。[原图 PDF](images/paper-eval-cpu-native.pdf)

### MLU · 对比厂商算子库

![MLU370 上 6 个 BANG C 程序对比 CNNL、CNNL Extra 与 TMO](images/paper-eval-mlu-libraries.png)

使用 CNRT notifier 测量设备端耗时；Paged GQA 包含参照实现的 Torch-MLU gather 开销。[原图 PDF](images/paper-eval-mlu-libraries.pdf)

以上三张评测图及执行模型插图均取自[原论文公开资产归档](https://github.com/Tianchen-ai/Intent/tree/v1/images)。
