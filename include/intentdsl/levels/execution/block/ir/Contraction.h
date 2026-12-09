#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Elementwise.h"
#include "intentdsl/levels/algorithm/kir/ir/ContractionShape.h"
#include "intentdsl/levels/algorithm/kir/ir/Matrix.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"

namespace intentdsl::block {
// Complete microarchitecture-specific rows are contributed by the exit.
struct MatrixTile {
  int64_t m, n, k;
  std::string native;
  mlir::DictionaryAttr parameters(mlir::MLIRContext *) const;
  std::string operation = {};
  int64_t maxOperandBytes = 0;
  bool (*accepts)(mlir::Operation *domain, int64_t depth,
                  const CallFacts &facts) = nullptr;
  // Explicit residency requested from a native asynchronous tile scheduler.
  unsigned pipelineResidentCTAs = 0;
};
bool simtF32Contract(mlir::Operation *domain, int64_t depth, const CallFacts &facts);
struct MatrixTarget {
  // A target may consume packed groups directly, or require two complete
  // rectangular arrays. Native MX units can require matching operand formats.
  enum class ScaledAccess { None, MaskedTiles, CompleteArrays };
  ScaledAccess scaledAccess = ScaledAccess::None;
  bool nativeScaledDot = false, mixedScaledDot = false;
  int64_t simtTileFmas = 0;
  int64_t simtFoldFmas = 0;
  std::vector<MatrixTile> tiles;
  std::string estimate;
  std::map<std::string, std::vector<std::string>> implementations;
  bool flatRecordBitPlanes = false;
  bool supportsSplitGroupedRhs = false;
  kir::MatrixFeatures structured;
  int64_t sparseFilterChannels = 0;
  bool flatSplitDequant = false;
  double splitDequantWriteScale = 1.0;
  int64_t l2CacheBytes = 0;
  double smMmaOpsPerNs = 0.0;
  std::string libraryGemmImpl;
  double librarySmMmaOpsPerNs = 0.0;
  enum class GlobalTransfer { None, Descriptor, Rectangular };
  GlobalTransfer globalTransfer = GlobalTransfer::None;
  bool allowTensorMemory = false;
};
bool canSplitGroupedRhs(mlir::Operation *,
                        const compilerinfra::TargetProfile &);
const MatrixTile *findMatrixTile(mlir::Operation *, llvm::ArrayRef<int64_t>,
                                 const compilerinfra::TargetProfile &,
                                 mlir::DictionaryAttr native = {},
                                 bool split = false);
bool supportsMatrixTile(mlir::Operation *, mlir::Attribute,
                        const compilerinfra::TargetProfile &);

llvm::Expected<kir::ContractionShape> matrixShape(mlir::Operation *domain,
                                                  const CallFacts &);
using VerifyPanelSetup =
    llvm::function_ref<mlir::LogicalResult(mlir::Operation &)>;
mlir::LogicalResult verifyTiledMatrix(mlir::func::FuncOp,
                                      const compilerinfra::TargetProfile &,
                                      llvm::StringRef dialect);
mlir::LogicalResult verifyTiledMatrix(mlir::func::FuncOp,
                                      const compilerinfra::TargetProfile &,
                                      llvm::StringRef dialect,
                                      VerifyPanelSetup);
llvm::Error emitMatrixPackage(mlir::func::FuncOp, llvm::StringRef source,
                              llvm::raw_pwrite_stream &, unsigned version,
                              llvm::json::Object nativeViews = {});
} // namespace intentdsl::block
