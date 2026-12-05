#pragma once
#include "compilerinfra/Assembly.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace intentdsl::dsa {
// Each entry is memref<instances x elements x scalar, address space>.
// Instances have independent aligned bases (e.g. ping/pong and filter banks).
struct LocalMemory : mlir::Builder {
  explicit LocalMemory(mlir::func::FuncOp fn) : Builder(fn.getContext()) {}
  mlir::NamedAttrList buffers, layout;
  void add(llvm::StringRef name, llvm::StringRef space, mlir::Type element,
           int64_t elements, int64_t instances = 1);
  void privateBuffer(llvm::StringRef name, mlir::Type element, int64_t elements,
                     int64_t instances = 1) {
    add(name, "private", element, elements, instances);
  }
  void extent(llvm::StringRef name, int64_t value) {
    layout.set(name, getI64IntegerAttr(value));
  }
  mlir::LogicalResult bind(mlir::func::FuncOp fn, bool install);
};
mlir::LogicalResult bindLocalMemory(mlir::func::FuncOp,
                                    const compilerinfra::TargetProfile &,
                                    bool install);
mlir::LogicalResult verifyLocalCapacity(mlir::func::FuncOp,
                                        const compilerinfra::TargetProfile &);
} // namespace intentdsl::dsa
