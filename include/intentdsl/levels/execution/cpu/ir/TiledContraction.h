#pragma once
#include "compilerinfra/Assembly.h"
#include "intentdsl/levels/execution/cpu/ir/FoldProducts.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>

namespace intentdsl::cpu {

struct FoldProductScoreTerm {
  mlir::Operation *productOp = nullptr;
  mlir::Operation *ownerRead = nullptr;
  mlir::Operation *stepRead = nullptr;
  bool ownerIsFirst = true;
};

struct FoldProductAccumTerm {
  mlir::arith::AddFOp addOp;
  mlir::Value weightHalf;
  mlir::Operation *valueRead = nullptr;
};

struct FoldProductsPanelPlan {
  kir::FoldProducts base;
  llvm::SmallVector<FoldProductScoreTerm, 2> scores;
  llvm::SmallVector<FoldProductAccumTerm, 2> accumulators;
};

std::optional<FoldProductsPanelPlan>
analyzeFoldProductsPanel(mlir::Operation &space, mlir::func::FuncOp fn,
                         const CallFacts &facts);

struct SharedTiledTwoPassPlan {
  int64_t tokenTile = 0;
  int64_t valueWidth = 0;
  int64_t innerAx = 0;
  int64_t D = 0, DV = 0, KExt = 0;
  int64_t axOwn = 0, axTok = 0, axD = 0, axDV = 0;
  mlir::scf::ForOp loop1;
  mlir::Operation *stage2Op = nullptr;
  mlir::scf::IfOp windowBranch;
  mlir::scf::ForOp replayLoop, recomputeLoop;

  mlir::Operation *qReadOp = nullptr;
  mlir::Operation *qExtOp = nullptr;
  mlir::Value qMem, kMem, vMem, yMem;
  int64_t qOwnMemAx = 0, qVecMemAx = 0;
  int64_t kTokMemAx = 0, kVecMemAx = 0;
  int64_t vTokMemAx = 0, vVecMemAx = 0;
  int64_t yOwnMemAx = 0, yVecMemAx = 0;
  llvm::SmallVector<mlir::Value, 4> kCoords, vCoords;
  int64_t kTokCoordPos = -1, vTokCoordPos = -1;

  mlir::Value scaleVal;
  mlir::Value outerScaleVal;
  mlir::Value postScaleVal;
  mlir::Value biasSlopeVal;
  bool biasNegate = false;
  bool useExp2 = false;
  bool flushExpOutput = false;
  bool reducedWeightExp = false;
  bool hasCausal = false;
  mlir::Value causalBoundVal;
  bool causalInclusive = true;
  bool hasLowerBound = false;
  mlir::Value lowerBaseVal;
  mlir::Value lowerOffsetVal;
  bool lowerOffsetIsSub = true;
  bool lowerInclusive = false;
  mlir::Operation *lowerBoundDefOp = nullptr;
  bool hasScoreBuffer = false;
  bool windowGuarded = false;
  bool online = false;
  bool fusedScore = false;
  int64_t prefixShape = 0;
  mlir::Value minimumValueTokens;
  int64_t scoreSlots = 0;
  mlir::StringAttr scoreEngine;
  mlir::StringAttr valueEngine;
  mlir::arith::FastMathFlagsAttr accumulatorFlags;
  std::optional<mlir::Type> weightRoundType;
  mlir::Value zeroAccInitVal;

  mlir::Value stage2MassRes, stage2AccRes;
  mlir::Operation *invIfOrSelOp = nullptr;
  mlir::Operation *invMassCmpOp = nullptr;
  mlir::Operation *invRecipOp = nullptr;
  mlir::Value invCondVal;
  bool invZeroWhenTrue = true;
  bool invMassZeroGuard = false;
  bool hasDirectRecip = false;
  mlir::Operation *ySplatOp = nullptr;
  mlir::Operation *yMulOp = nullptr;
  mlir::Operation *yTruncOp = nullptr;
  mlir::Operation *yWriteOp = nullptr;
};

bool matchTiledTwoPassContraction(
    mlir::func::FuncOp fn, mlir::Operation &space, int64_t batch, bool isRvv,
    mlir::Operation *localBufOp, SharedTiledTwoPassPlan &plan,
    const compilerinfra::NumericalOptions &numerical = {},
    const llvm::DenseMap<mlir::Value, llvm::SmallVector<int64_t>> *axesMap =
        nullptr,
    llvm::StringRef disallowWriteAttr = "");

void addTiledOnlineContractionPass(mlir::OpPassManager &pm,
                                   const compilerinfra::TargetProfile &profile);

} // namespace intentdsl::cpu
