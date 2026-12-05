#pragma once
#include "intentdsl/levels/execution/cpu/ir/HostBuilder.h"

namespace intentdsl::wefthost {
// The combined directive carries Weft's optional thread count and launch
// predicate after the shared worksharing iteration bounds.
inline mlir::Block *
combinedWorkshare(intentdsl::cpu::HostBuilder &host, mlir::OpBuilder &b,
                  mlir::Value lb, mlir::Value ub, mlir::Value step,
                  bool parallel, bool simd, bool x86Simd, mlir::Value ifCond,
                  llvm::StringRef schedule = "static",
                  mlir::Value numThreads = {}, bool nowait = false) {
  using namespace mlir;
  SmallVector<Value, 5> ops{lb, ub, step};
  bool hasNt = parallel && bool(numThreads);
  bool hasIc = bool(ifCond);
  if (hasNt)
    ops.push_back(numThreads);
  if (hasIc)
    ops.push_back(ifCond);
  SmallVector<NamedAttribute, 10> attrs{
      b.getNamedAttr("parallel", b.getBoolAttr(parallel)),
      b.getNamedAttr("x86_simd", b.getBoolAttr(x86Simd)),
      b.getNamedAttr("has_num_threads", b.getBoolAttr(hasNt)),
      b.getNamedAttr("has_if_cond", b.getBoolAttr(hasIc)),
      b.getNamedAttr("has_or_reduction", b.getBoolAttr(false))};
  return host.workshare(ops, simd, nowait && !parallel && !simd, schedule,
                        attrs);
}
} // namespace intentdsl::wefthost
