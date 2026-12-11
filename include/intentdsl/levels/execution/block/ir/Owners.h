#pragma once
#include "intentdsl/levels/algorithm/kir/ir/Ordered.h"
#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::block {
bool readOnlyInRegion(mlir::Value view, mlir::Region &region);
inline std::optional<int64_t>
orderedArgDim(mlir::func::FuncOp fn, const CallFacts *facts, mlir::Value view,
              int64_t axis) {
  auto arg = mlir::dyn_cast<mlir::BlockArgument>(view);
  if (!arg || arg.getOwner() != &fn.front() || axis < 0)
    return std::nullopt;
  if (auto sh = fn.getArgAttrOfType<mlir::DenseI64ArrayAttr>(
          arg.getArgNumber(), "block.shape")) {
    if (axis < int64_t(sh.size()))
      return sh[axis];
  }
  if (facts)
    if (const auto *sh = facts->shapeOf(view);
        sh && size_t(axis) < sh->size())
      return (*sh)[axis].getAsInteger();
  return std::nullopt;
}

inline std::optional<int64_t>
orderedStaticLoopExtent(mlir::scf::ForOp loop, mlir::func::FuncOp fn,
                        const CallFacts *facts) {
  mlir::Value ub = loop.getUpperBound();
  if (auto ci = ub.getDefiningOp<mlir::arith::ConstantIndexOp>())
    return ci.value();
  if (auto co = ub.getDefiningOp<mlir::arith::ConstantOp>())
    if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(co.getValue()))
      return ia.getInt();
  if (auto d = ub.getDefiningOp<mlir::memref::DimOp>();
      d && d.getConstantIndex())
    return orderedArgDim(fn, facts, d.getSource(), *d.getConstantIndex());
  return std::nullopt;
}

inline bool orderedViewsDisjoint(mlir::func::FuncOp fn, const CallFacts *facts,
                                 mlir::Value a, mlir::Value b) {
  auto argA = mlir::dyn_cast<mlir::BlockArgument>(a);
  auto argB = mlir::dyn_cast<mlir::BlockArgument>(b);
  if (!argA || !argB || argA == argB || argA.getOwner() != &fn.front() ||
      argB.getOwner() != &fn.front())
    return false;
  auto agA = fn.getArgAttrOfType<mlir::IntegerAttr>(argA.getArgNumber(),
                                                    "block.alias_group");
  auto agB = fn.getArgAttrOfType<mlir::IntegerAttr>(argB.getArgNumber(),
                                                    "block.alias_group");
  if (agA && agB)
    return agA.getInt() != agB.getInt();
  if (facts && argA.getArgNumber() < facts->arguments.size() &&
      argB.getArgNumber() < facts->arguments.size()) {
    auto *objA = facts->arguments[argA.getArgNumber()].getAsObject();
    auto *objB = facts->arguments[argB.getArgNumber()].getAsObject();
    auto gA = objA ? objA->getInteger("alias_group") : std::nullopt;
    auto gB = objB ? objB->getInteger("alias_group") : std::nullopt;
    if (gA && gB)
      return *gA != *gB;
  }
  return false;
}

struct OwnerMachine {
  int parallelMembers;
  int residentElements;
  int64_t panelBytes = 0;
  int64_t contributionLimit = 0;
  int64_t exchangeWidth = 0;
  int64_t residentRegisters = 0;
  int64_t operandGroupRows = 0;
  int maxWarpgroups = 1;
  int maxGroupReads = 16;
  bool nativeTileGather = false;
  int64_t warpSize = 32;
  int64_t scatterPanelWidth = 0;
  int64_t histogramPanelWidth = 0;
  int64_t minHistogramPanelWidth = 0;
  int64_t sortPanelWidth = 0;
  int64_t minimumMatrixRows = 0;
  bool mappedPanelProducts = false;
  bool scalarizeMaskedCAS = false;
  bool atomicOwnerFolds = false;
  bool blockAtomicMemoryBins = false;
  bool nativeTileHistogram = false;
  // Same-view reads and writes within one owner are ordered across strips.
  bool orderedTileMemory = false;
  unsigned groupedPanelReads = 0;
  bool nativeUniformColumnExtract = false;
  // Preserve the previous owner unroll limits as target code-size budgets.
  unsigned fullUnrollTrips = 16;
  unsigned fullUnrollBodyOps = 48;
};
bool canForwardOwners(mlir::Operation *, const compilerinfra::TargetProfile &,
                      double *accessReduction = nullptr);
mlir::LogicalResult forwardOwners(mlir::func::FuncOp);
bool canGroupReads(mlir::Operation *, const compilerinfra::TargetProfile &,
                   unsigned);
mlir::LogicalResult groupReads(mlir::func::FuncOp, unsigned,
                               const CallFacts &);
int64_t ownerCount(mlir::Operation *, const CallFacts &);
mlir::LogicalResult verifyOwnerMap(mlir::func::FuncOp,
                                   const compilerinfra::TargetProfile &,
                                   llvm::StringRef, llvm::StringRef);
llvm::Error emitOwnerArtifact(mlir::func::FuncOp, llvm::StringRef,
                              llvm::ArrayRef<llvm::json::Object>, unsigned,
                              llvm::raw_pwrite_stream &);
llvm::Error emitOwnerArtifact(mlir::func::FuncOp, llvm::StringRef,
                              llvm::json::Object, unsigned,
                              llvm::raw_pwrite_stream &);
} // namespace intentdsl::block
