#pragma once
#include "mlir/IR/Builders.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace intentdsl::cpu {
bool hasPanelLoop(llvm::StringRef kind);
void buildPanelLoop(mlir::Operation *prep, int64_t m, int64_t n, int64_t k,
                    int64_t panelColumns, int64_t columnPanels);

// SCF iteration bounds and all addresses are formed in the CPU region. The
// host converter supplies only its loop, guard and memory primitive spellings.
struct PanelPrimitives {
  llvm::function_ref<mlir::Block *(mlir::Value, mlir::Value, mlir::Value, bool)>
      loop;
  llvm::function_ref<mlir::Block *(mlir::Value)> guard;
  llvm::function_ref<mlir::Value(mlir::Type, bool, mlir::Value, mlir::Value)>
      address;
  llvm::function_ref<void(bool, mlir::ValueRange,
                          llvm::ArrayRef<mlir::NamedAttribute>)>
      transfer;
};
mlir::LogicalResult lowerPanelLoop(mlir::OpBuilder &, mlir::Operation &prep,
                                   mlir::Value source, mlir::Value dest,
                                   mlir::ValueRange indices, PanelPrimitives);
} // namespace intentdsl::cpu
