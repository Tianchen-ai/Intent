#pragma once

#include "OwnerTiles.h"
#include "GroupReads.h"
#include "intentdsl/levels/structured/shared/analysis/OwnerUniformity.h"
#include "mlir/Transforms/DialectConversion.h"

namespace intentdsl::block {

shared::OwnerUniformity::ResultVariation classifyOwnerVariation(Operation *op);

struct OwnerReadGroup {
  PanelRead first;
  Value induction;
  SmallVector<Operation *> reads;
};

struct OwnerConversion {
  OwnerConversion(OwnerTiles &tiles, const shared::OwnerUniformity &uniformity)
      : tiles(tiles), uniformity(uniformity) {}
  OwnerTiles &tiles;
  const shared::OwnerUniformity &uniformity;
  DenseMap<Operation *, SelectionOrder> selections;
  DenseMap<Operation *, OwnerReadGroup> readGroups;
  DenseMap<Value, int64_t> memberExtents;
  DenseMap<Operation *, std::optional<ExtremeCarry>> extremes;
  DenseMap<Operation *, OwnerGuardRange> panelRanges;
  DenseMap<Operation *, FoldLoop> panelFolds;
  llvm::DenseSet<Value> sharedCoordinates;

  Type typeFor(Value source) const;
  Value materialize(ConversionPatternRewriter &, Location, Value, Type) const;
};

void populateOwnerSCFConversions(RewritePatternSet &, OwnerConversion &);
void populateOwnerValueConversions(RewritePatternSet &, OwnerConversion &);
void populateOwnerStripConversions(RewritePatternSet &, OwnerConversion &);
void populateOwnerSelectionConversion(RewritePatternSet &, OwnerConversion &);
scf::ForOp convertOwnerForRegion(OwnerConversion &, scf::ForOp,
                                 scf::ForOpAdaptor, TypeRange,
                                 ConversionPatternRewriter &);
LogicalResult convertOwnerRegion(OwnerTiles &, ValueRange coordinates);
Value buildTileElementwise(OwnerTiles &, Operation &, ValueRange, Type);

} // namespace intentdsl::block
