#pragma once

#include "OwnerTiles.h"
#include "GroupReads.h"
#include "mlir/Transforms/DialectConversion.h"

namespace intentdsl::block {

class OwnerUniformity;

struct OwnerSelectionPlan {
  OrderedSelectionInfo chain;
  SelectionOrder order;
};
struct OwnerReadGroup {
  PanelRead first;
  Value induction;
  SmallVector<Operation *> reads;
};

struct OwnerConversion {
  OwnerConversion(OwnerTiles &tiles, const OwnerUniformity &uniformity)
      : tiles(tiles), uniformity(uniformity) {}
  OwnerTiles &tiles;
  const OwnerUniformity &uniformity;
  DenseMap<Operation *, OwnerSelectionPlan> selections;
  DenseMap<Operation *, OwnerReadGroup> readGroups;
  DenseMap<Value, int64_t> memberExtents;
  DenseMap<Operation *, std::optional<ExtremeCarry>> extremes;
  DenseMap<Operation *, OwnerGuardRange> panelRanges;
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
