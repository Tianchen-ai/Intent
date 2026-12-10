#pragma once
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
namespace intentdsl::block {
// Each issued tile contains owners times reduction members. The same bound
// is used by the selector and the tiled gather/map/reduce builder.
inline int64_t integerPanelWidth(int64_t extent, int64_t owners) {
  return std::min(llvm::PowerOf2Ceil(extent),
                  llvm::bit_floor<uint64_t>(std::max<int64_t>(1, 2048 / owners)));
}
inline bool rectangularTokenLoad(mlir::Operation &op, mlir::scf::ForOp loop) {
  if (op.getName().stripDialect() != "slice_read")
    return false;
  auto coords = op.getOperands().drop_front();
  auto axis = op.getAttrOfType<mlir::IntegerAttr>("axis");
  if (coords.empty() || !axis || axis.getInt() != int64_t(coords.size()) ||
      coords.back() != loop.getInductionVar())
    return false;
  return llvm::all_of(coords.drop_back(), [&](mlir::Value v) {
    return loop.isDefinedOutsideOfLoop(v);
  });
}
inline int64_t foldBodyLanes(mlir::Operation *o, const CallFacts &facts) {
  int64_t lanes = 1;
  for (auto loop : o->getRegion(0).front().getOps<mlir::scf::ForOp>()) {
    if (!loop->hasAttr("kir.reassociate"))
      continue;
    loop.walk([&](mlir::Operation *inst) {
      for (auto v : inst->getResults())
        if (auto axis = intentdsl::kir::memberAxis(v))
          if (auto *sh = facts.shapeOf(axis->first))
            lanes = std::max<int64_t>(
                lanes,
                llvm::PowerOf2Ceil(std::max<int64_t>(
                    1, (*sh)[axis->second].getAsInteger().value_or(1))));
    });
  }
  return lanes;
}
inline int64_t maxFoldExtent(mlir::Operation *o, const CallFacts &facts) {
  int64_t maxExt = 0;
  for (auto loop : o->getRegion(0).front().getOps<mlir::scf::ForOp>()) {
    if (!loop->hasAttr("kir.reassociate"))
      continue;
    mlir::Value ub = loop.getUpperBound();
    if (auto c = ub.getDefiningOp<mlir::arith::ConstantOp>())
      if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(c.getValue()))
        maxExt = std::max<int64_t>(maxExt, ia.getInt());
    if (auto d = ub.getDefiningOp<mlir::memref::DimOp>();
        d && d.getConstantIndex())
      if (auto *sh = facts.shapeOf(d.getSource()))
        maxExt = std::max<int64_t>(
            maxExt, (*sh)[*d.getConstantIndex()].getAsInteger().value_or(0));
  }
  return maxExt;
}
inline bool hasReassociativeNormalization(mlir::Operation &space) {
  if (space.getNumRegions() == 0 || space.getRegion(0).empty())
    return false;
  using FMF = mlir::arith::FastMathFlags;
  unsigned reassocLoops = 0;
  bool hasReassocExpShift = false;
  for (auto loop : space.getRegion(0).front().getOps<mlir::scf::ForOp>()) {
    if (!loop->hasAttr("kir.reassociate") || loop.getNumRegionIterArgs() == 0)
      continue;
    bool combinersReassoc = llvm::all_of(
        loop.getBody()->getTerminator()->getOperands(), [](mlir::Value y) {
          auto *comb = y.getDefiningOp();
          return comb && intentdsl::kir::hasFastMath(comb, FMF::reassoc);
        });
    if (!combinersReassoc)
      continue;
    ++reassocLoops;
    loop.walk([&](mlir::Operation *op) {
      if (!mlir::isa<mlir::math::ExpOp, mlir::math::Exp2Op>(op) ||
          !intentdsl::kir::hasFastMath(op, FMF::reassoc))
        return;
      mlir::Value arg = op->getOperand(0);
      if (auto mul = arg.getDefiningOp<mlir::arith::MulFOp>();
          mul && intentdsl::kir::hasFastMath(mul, FMF::reassoc)) {
        if (mul.getLhs().getDefiningOp<mlir::arith::SubFOp>())
          arg = mul.getLhs();
        else if (mul.getRhs().getDefiningOp<mlir::arith::SubFOp>())
          arg = mul.getRhs();
      }
      if (auto sub = arg.getDefiningOp<mlir::arith::SubFOp>();
          sub && intentdsl::kir::hasFastMath(sub, FMF::reassoc))
        hasReassocExpShift = true;
    });
  }
  return reassocLoops >= 2 && hasReassocExpShift;
}

} // namespace intentdsl::block
