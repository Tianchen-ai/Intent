#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace compilerinfra {
struct TargetProfile;
struct Unit;
}
namespace mlir {
class ModuleOp;
class OpPassManager;
}
namespace intentdsl::block {
void registerMappedProduct(compilerinfra::Unit &);
mlir::LogicalResult verifyCompanionStage(mlir::func::FuncOp stage,
                                         mlir::func::FuncOp main,
                                         llvm::StringRef entryAttr,
                                         llvm::StringRef tileOp);
mlir::LogicalResult
verifyTileProgram(mlir::func::FuncOp, const compilerinfra::TargetProfile &,
                  llvm::function_ref<bool(mlir::Operation &)> provesNarrow);
struct Tiles;
struct OwnerMachine;
struct UniformBranchCost {
  unsigned control = 0;
  unsigned unpackOperand = 0;
  unsigned repackResult = 0;
};
struct OwnerAccess {
  // Return false when elementwise coordinates must be retained.
  bool (*rectangle)(Tiles &, mlir::Operation &, llvm::ArrayRef<mlir::Value>,
                    int64_t rows, mlir::Value stored,
                    mlir::Value &result) = nullptr;
  mlir::Value (*panel)(Tiles &, mlir::Operation &, llvm::ArrayRef<mlir::Value>,
                       mlir::Value start, int64_t span,
                       int64_t width) = nullptr;
  bool scalarBroadcastRead = false;
  bool nativeTileGather = false;
  bool nativeTileHistogram = false;
  int64_t minMmaRows = 0;
  bool (*groupedPanel)(Tiles &, mlir::Value view,
                       llvm::ArrayRef<mlir::Value> coords, int64_t panelAxis,
                       mlir::Value panelBase, int64_t panelSpan,
                       int64_t sliceAxis, int64_t sliceWidth, int64_t rows,
                       llvm::SmallVectorImpl<mlir::Value> &slices) = nullptr;
  int64_t scatterPanelWidth = 0;
  mlir::Value (*sortKeys)(Tiles &, mlir::Value) = nullptr;
  mlir::Value (*extractColumn)(Tiles &, mlir::Value tile,
                               mlir::Value uniformIndex) = nullptr;
  UniformBranchCost uniformBranch;
};
void expandOwnerPrograms(mlir::OpPassManager &, llvm::StringRef unit,
                         OwnerAccess access, const compilerinfra::TargetProfile &);
mlir::LogicalResult verifyOwnerFragments(mlir::ModuleOp,
                                         const compilerinfra::TargetProfile &);
} // namespace intentdsl::block
