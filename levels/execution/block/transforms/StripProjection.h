#pragma once

#include "OwnerTiles.h"

namespace intentdsl::block {
enum class Axis { Scalar, Owner, Member, Both };
struct Fragment {
  Value value;
  Axis axis;
};

// A fragment's placement describes variation across the strip. An owner's
// logical vector can additionally have a payload dimension.
struct StripProjection {
  OwnerTiles &t;
  llvm::function_ref<Value(Value)> capture;
  int64_t width;
  Value active, inside;
  bool reduction;
  DenseMap<Value, Fragment> placements{};

  Operation *destination = nullptr;
  Value base, pairedLive;
  bool singleOwner = false;
  bool full = false;
  bool repairMaskedNaN = false;
  const llvm::DenseSet<Value> *shared = nullptr;
  const DenseMap<Value, int64_t> *payloads = nullptr;
  const llvm::SmallPtrSetImpl<Operation *> *deferred = nullptr;
  DenseMap<Value, Value> uniformCoordinates{};
  Value panelLower, panelUpper;
  int64_t memberPayload = 0;
  IndexedPrefix indexedPrefix = IndexedPrefix::OneHot;
  Value prefixKeys, prefixDeltas, prefixNext;
  Operation *memoryPrefix = nullptr;
  Value prefixAddress, prefixTicket, prefixFinal, prefixLeader;
  Value sortedTickets;
  Operation *memberAnchor = nullptr;

  Fragment get(Value source);
  Fragment uniform(Fragment fragment);
  Type type(Axis axis, Type element, int64_t payload = 0);
  static Axis join(Axis a, Axis b);
  Value expand(Fragment fragment, Axis axis, int64_t payload = 0);
  Value address(Value base, ValueRange indices, Axis axis, bool &flat);
  Value mask(Axis axis);
  Value mask(Axis axis, Value condition);
  Value panelLaneMask(Value lane);
  Value panelDomain(Value first, Value end, Value lower, Value upper,
                    bool uniformTokens);
  void replace(Operation *op, Value value, Axis axis, PatternRewriter &rw);
  Axis lift(Value result, SmallVectorImpl<Fragment> &inputs);
  int64_t payload(Value result) const;
  void setInsertionPoint(Operation *op);
  bool handles(Operation *op) const;
  OwnerStrip createRange(scf::ForOp, Value lower, Value upper,
                         bool counted = false);
};

void populateStripProjection(RewritePatternSet &, StripProjection &);
void populateStripAtomics(RewritePatternSet &, StripProjection &);
LogicalResult projectStripAtomic(StripProjection &, memref::AtomicRMWOp,
                                 Value condition);
void populateShiftDivision(RewritePatternSet &, StripProjection &);
LogicalResult formAtomicFolds(func::FuncOp, const compilerinfra::TargetProfile &,
                              bool early);
} // namespace intentdsl::block
