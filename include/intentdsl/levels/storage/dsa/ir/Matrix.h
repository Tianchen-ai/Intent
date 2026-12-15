#pragma once
#include "intentdsl/levels/execution/block/ir/MatrixAccess.h"
#include "intentdsl/levels/storage/dsa/ir/Supply.h"
#include <optional>
#include <string>
namespace intentdsl::block {
struct MatrixTarget;
}
namespace intentdsl::dsa {
struct MatrixStorage {
  struct CoreLayout {
    int64_t rows, columns, filterColumns, leftStages;
  };
  int64_t wramBytes = 0;
  int64_t sramBytes = 0;
  int64_t clusters = 0;
  int64_t coresPerCluster = 0;
  std::string libraryF16Impl;
  std::string libraryFtzImpl;
  std::string libraryEstimator;
  // Native cooperative tile and launch geometry supported by the target.
  struct CooperativeTile {
    int64_t rows, columns, clusters, coresPerCluster, minimumSharedBytes;
  } cooperative;
  bool isCooperative(int64_t m, int64_t n) const;
  llvm::StringRef placement(int64_t m, int64_t n, int64_t participants) const;
  int64_t privateBytes(int64_t m, int64_t n, int64_t k,
                       llvm::StringRef computation) const;
  void restrictTiles(block::MatrixTarget &, int64_t budget) const;
  CoreLayout coreGrid{};
  int64_t filterDepth = 0;
};
struct PanelPlan {
  int64_t participants;
  llvm::StringRef placement;
  std::string id() const;
  mlir::DictionaryAttr attribute(mlir::Builder &) const;
  static std::optional<PanelPlan> read(mlir::Attribute, block::MatrixAccess &,
                                       const MatrixStorage &);
};
mlir::LogicalResult scheduleMatrixPanels(block::MatrixAccess &,
                                         mlir::Operation &,
                                         const MatrixStorage &,
                                         int64_t privateBudget, bool install);
struct LibraryMatrixPlan {
  std::string impl;
  unsigned lhsSlot = 0, rhsSlot = 0, dstSlot = 0;
  int64_t batch = 1, m = 0, n = 0, k = 0;
  int32_t transA = 0, transB = 0;
  int64_t lhsBatchStride = 0, rhsBatchStride = 0, dstBatchStride = 0;
  int32_t inDtype = 0, outDtype = 0;
};
std::optional<LibraryMatrixPlan>
matchLibraryMatrix(block::MatrixAccess &, const compilerinfra::TargetProfile &);
mlir::LogicalResult verifyMatrix(mlir::func::FuncOp,
                                 const compilerinfra::TargetProfile &,
                                 bool supplied);
bool hasMatrixLaunch(mlir::func::FuncOp);
mlir::LogicalResult materializeMatrixSchedule(block::MatrixAccess &,
    const MatrixStorage &, mlir::RewriterBase &);
}
