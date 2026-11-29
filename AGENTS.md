Read product.json and the installed compiler layout. Register changes in their owning unit. Use the development skill for derivation and measurement.

For an unspecified semantic choice, start with a same-layer upstream default. Record evidence for tightening or relaxing it. Check installed sources first: PyTorch Inductor lowering/config, the Triton CUDA backend, LLVM/MLIR headers, oneDNN primitives and ukernels, and the CNCC/CNNL SDK. Register the reference at its owning unit and bind it in IR. Read the selected operation’s flags, denormal environment, memory effects and actual address when choosing an implementation. The user-facing specification is in doc/design/kir.md.

## 数值正确

正确指结果落在作者合同允许的范围内，不要求和某个参照逐位相同。浮点输出以同输入的 FP64 结果为准计误差：先按 dtype 默认容差比较；不通过时，编译结果的误差不超过参照实现自身误差的 k 倍也算正确（PyTorch Dynamo `same()`）。整数、索引、布尔和特殊值核对精确值。只有严格档下正确舍入的单步运算、作者声明的求值顺序和检测禁用变换的语义探针才逐位核对。NaN 或 Inf 位置不同、写了不该写的元素，即使误差在容差内也是错误。判据和用法见 Bench 的数值文档。要求更严或更松，同样要给出处或在此判据下失败的用例。

完整判据见 [Intent-Bench 数值文档](https://github.com/Tianchen-ai/Intent-Bench/blob/main/docs/numerics.md)。
