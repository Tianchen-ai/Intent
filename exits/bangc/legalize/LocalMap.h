#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Transforms/DialectConversion.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/storage/dsa/Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
using intentdsl::dsa::LocalMapOp;
using intentdsl::dsa::LocalYieldOp;

// The result op selects the implementation. A compare followed by sign
// extension also produces a strip result through the target's mask format.
inline LocalMapOp resultMap(mlir::Operation *site) {
  auto map = mlir::dyn_cast_or_null<LocalMapOp>(site->getParentOp());
  if (mlir::isa<LocalYieldOp>(site))
    return map;
  if (!map || site->getNumResults() != 1)
    return {};
  auto yield = mlir::cast<LocalYieldOp>(map.getBody().front().getTerminator());
  if (yield.getValue() == site->getResult(0))
    return map;
  if (auto extend = yield.getValue().getDefiningOp<mlir::arith::ExtSIOp>();
      extend && mlir::isa<mlir::arith::CmpFOp>(site) &&
      extend.getIn() == site->getResult(0))
    return map;
  return {};
}

inline LocalMapOp singleOpMap(mlir::Operation *site) {
  auto map = resultMap(site);
  if (!map)
    return {};
  auto &block = map.getBody().front();
  if (!llvm::hasSingleElement(block.without_terminator()) ||
      !llvm::equal(site->getOperands(), block.getArguments()))
    return {};
  return map;
}

template <typename Root, LocalMapOp (*findMap)(mlir::Operation *) = singleOpMap>
struct LocalMapConversion : mlir::OpConversionPattern<Root> {
  using mlir::OpConversionPattern<Root>::OpConversionPattern;

  mlir::LogicalResult
  matchAndRewrite(Root root, typename Root::Adaptor,
                  mlir::ConversionPatternRewriter &rewriter) const final {
    auto map = findMap(root);
    if (!map)
      return mlir::failure();
    llvm::SmallVector<mlir::Value> operands;
    if (mlir::failed(rewriter.getRemappedValues(map->getOperands(), operands)))
      return mlir::failure();
    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(map);
    return lowerMap(root, map, LocalMapOp::Adaptor(operands, map), rewriter);
  }

  virtual mlir::LogicalResult
  lowerMap(Root root, LocalMapOp map, LocalMapOp::Adaptor,
           mlir::ConversionPatternRewriter &) const = 0;
};
} // namespace CI_UNIT_NAMESPACE
