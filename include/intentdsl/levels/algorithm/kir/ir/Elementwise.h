#pragma once
#include "compilerinfra/Terminal.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassManager.h"

namespace intentdsl::kir {
mlir::Value contractionInitializer(mlir::Operation *dot);
// Derive a rectangular owner domain from the publication of pure tensor values.
mlir::LogicalResult formElementwiseOwners(mlir::func::FuncOp fn,
                                          llvm::StringRef dialect);
// Returns false for programs without a segment or normalized weighted
// reduction.
mlir::FailureOr<bool> formPanelProgram(mlir::func::FuncOp,
                                       llvm::StringRef dialect,
                                       int64_t segmentWidth);
mlir::LogicalResult verifyPanelProgram(mlir::func::FuncOp,
                                       llvm::StringRef dialect);
void useCarryStorage(mlir::OpPassManager &, const CallFacts &);
void lowerPanelOwners(mlir::OpPassManager &, llvm::StringRef, const CallFacts *,
                      bool integerNarrowCarry = false, int64_t residentMembers = 0,
                      int64_t foldMembers = 0, bool selectIndexed = true);
struct MatrixFeatures {
  bool scaledE5M2 = false;
  bool sparsePanels = false;
  bool sparseRows = false;
  bool segmentedSlices = false;
  bool routedSlices = false;
  bool (*routedElementSupported)(mlir::Type) = nullptr;
};
bool selectMatrix(mlir::func::FuncOp, llvm::StringRef dialect, MatrixFeatures, const CallFacts *);
bool selectIndexedRows(mlir::func::FuncOp, mlir::Operation *, llvm::StringRef dialect,
                       const CallFacts *);
void buildPanels(mlir::OpPassManager &, llvm::StringRef dialect, int64_t width, MatrixFeatures, const CallFacts *, int64_t residentWidth = 0, bool binary64Rows = false);
enum class MathTarget { Triton, CuTile, Weft, Mojo, BangC };
void legalizeElementwise(mlir::OpPassManager &, MathTarget, bool nativeBinary64 = false);
void exposePanelArithmetic(mlir::func::FuncOp);
void legalizeArithmetic(mlir::OpPassManager &, MathTarget);
void legalizeArithmetic(mlir::ModuleOp, MathTarget);
void registerElementwisePrinter(compilerinfra::TerminalPrinter &, MathTarget);
llvm::StringRef weftMathKind(llvm::StringRef standardOp);
} // namespace intentdsl::kir
