#include "intentdsl/levels/execution/block/ir/OwnerProgram.h"
#pragma once
#include "intentdsl/levels/execution/block/ir/OwnerStrip.h"
#include "intentdsl/levels/execution/block/ir/FoldIssue.h"
#include "intentdsl/levels/execution/block/ir/FoldPanel.h"
#include "intentdsl/levels/execution/block/ir/TileBuilder.h"

namespace intentdsl::block {
bool isOwnerStrip(Operation &);
struct StripProjection;
struct PackedOwnerSelection {
  SmallVector<Value> values;
  Value unordered;
};
// An owner is one parallel execution of the author's ordered region. Outside
// panel folds scalars become [owner] and member vectors become [owner,member].
struct OwnerTiles : Tiles {
  Operation &space;
  int64_t rows, logical;
  bool exactOwners = false;
  Value active, singleOwnerScalar;
  BlockArgument pairOwner;
  OwnerAccess access;
  unsigned groupedPanelReads = 0;
  using Values = llvm::DenseMap<Value, Value>;
  Values outer;
  SmallVector<scf::ForOp> memberStrips;
  bool projectionFailed = false;
  LogicalResult projectMap(ArrayRef<Operation *>, bool transfer, Values &, Value mask);
  LogicalResult projectScalarMap(ArrayRef<Operation *>, bool transfer, Values &, Value mask);
  LogicalResult projectStrip(scf::ForOp, Values &, Value mask);
  LogicalResult projectSelection(scf::ForOp, Values &, Value mask, int64_t width);
  PackedOwnerSelection
  packSelection(scf::ForOp, const OrderedSelectionInfo &, const SelectionOrder &,
                llvm::function_ref<Value(Value)> capture, Value mask,
                int64_t width);
  FailureOr<SmallVector<Value>> projectMemberPoints(
      StripProjection &, scf::ForOp, std::optional<ExtremeCarry>);
  FailureOr<SmallVector<Value>> projectPanelPoints(StripProjection &, scf::ForOp,
                                                    OwnerGuardRange);
  bool uniformRowPublication(scf::ForOp loop, const Values &parent, Value mask);
  void forwardTileReads();
  OwnerTiles(func::FuncOp fn, Operation &scope, StringRef unit,
             OwnerAccess access);
  Type lifted(Value source);
  Value widen(Value v);
  Value castElement(Value v, Type element);
  Value broadcast(Value v, Type result, int axis = 0);
  Value apply(Operation &old, ValueRange args, Type result);
  Value constant(arith::ConstantOp c);
  Value select(Value condition, Value yes, Value no);
  Value slice(Operation &old, ArrayRef<Value> coords, Value mask,
              Value stored = {});
  Value at(Value old, const Values &env);
  SmallVector<Value> lowerBody(Block &body, Values env, Value mask);
  SmallVector<Value> serialLoop(scf::ForOp loop, const Values &env, Value mask);
  LogicalResult build();
};
} // namespace intentdsl::block
