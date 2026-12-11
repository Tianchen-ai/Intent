#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
namespace intentdsl::dsa {
using namespace mlir;
// Values at different lexical depths stay in their defining regions. Mark the
// consuming operand (including block arguments), rather than numbering SSA.
LogicalResult scheduleOwners(func::FuncOp fn,
                             const compilerinfra::TargetProfile &profile,
                             bool install) {
  auto &space = fn.front().front();
  int64_t tile = space.getAttrOfType<IntegerAttr>("block.owner_tile").getInt();
  int64_t owners = space.getAttrOfType<IntegerAttr>("block.owners").getInt();
  auto transfers =
      space.getAttrOfType<OwnerSupplyModeAttr>("dsa.owner_supply").getValue();
  int64_t panelM =
      transfers == OwnerSupplyMode::PanelFold
          ? space.getAttrOfType<IntegerAttr>("dsa.panel_rows").getInt()
          : 1;
  auto privatePlan = transfers == OwnerSupplyMode::PrivateRows
                         ? intentdsl::dsa::privateRows(fn, profile)
                         : std::nullopt;
  if (transfers == OwnerSupplyMode::PrivateRows && !privatePlan)
    return space.emitError("invalid bound owner program");
  if (failed(bindOwnerAccesses(fn, privatePlan, install)))
    return failure();
  int64_t launchTile = transfers == OwnerSupplyMode::PanelFold ? std::max(tile, panelM) : 1;

  if (privatePlan && privatePlan->lanes > 1)
    launchTile = privatePlan->lanes;
  if (auto plan = readOwnerBatch(space))
    launchTile = plan->batch;
  if (transfers == OwnerSupplyMode::PanelFold) {
    auto axis = space.getAttrOfType<IntegerAttr>("dsa.panel_axis").getInt();
    auto dim = space.getAttrOfType<DenseI64ArrayAttr>("axes")[axis];
    auto view = cast<BlockArgument>(space.getOperand(axis));
    auto n = fn.getArgAttrOfType<DenseI64ArrayAttr>(view.getArgNumber(), "block.shape")[dim];
    if (n % launchTile)
      launchTile = panelM;
    owners = owners / n * (llvm::divideCeil(n, launchTile) * launchTile);
  }
  if (transfers == OwnerSupplyMode::Tickets) {
    auto plan = ownerTicketBatch(fn, profile);
    if (!plan)
      return space.emitError("cannot reserve the selected owner tickets");
    launchTile = plan->rows;
  }
  if (failed(bindKeyedIterations(fn, profile, launchTile, install)))
    return failure();
  if (failed(bindProductTile(fn, profile, install))) return failure();
  auto pt = space.getAttrOfType<DenseI64ArrayAttr>("dsa.product_tile");
  if (pt) {
    owners = llvm::divideCeil(pt[2],pt[5]) * llvm::divideCeil(pt[3],pt[6]);
    launchTile = 1;
  }

  Builder b(fn.getContext());
  auto field = [&](Operation &o, StringRef k, Attribute v) {
    if (install && v)
      o.setAttr(k, v);
    return o.getAttr(k) == v;
  };
  if (!field(space, "dsa.owner_launch",
             b.getDenseI64ArrayAttr({owners, launchTile})))
    return space.emitError("owner launch does not cover the selected tile");
  if (transfers == OwnerSupplyMode::PanelFold &&
      !field(space, "dsa.value_bounds_cost",
             panelBoundsCost(fn, profile, owners, launchTile)))
    return space.emitError(
        "value bound placement disagrees with panel geometry");
  IntegerAttr span;
  auto machine = profile.services.get<LocalSupply>();
  if (transfers == OwnerSupplyMode::Direct && !pt && !space.hasAttr("dsa.key_group") &&
      machine->iterationsPerDispatch > 0) {
    int64_t longest = 1;
    space.walk([&](scf::ForOp loop) {
      APInt lo, hi, step;
      if (matchPattern(loop.getLowerBound(), m_ConstantInt(&lo)) &&
          matchPattern(loop.getUpperBound(), m_ConstantInt(&hi)) &&
          matchPattern(loop.getStep(), m_ConstantInt(&step)) && !lo.isNegative() &&
          hi.sgt(lo) && step.isStrictlyPositive())
        longest = std::max<int64_t>(longest, llvm::divideCeil(
            (hi - lo).getZExtValue(), step.getZExtValue()));
    });
    int64_t perWorker = std::max<int64_t>(1, machine->iterationsPerDispatch / longest);
    int64_t limit;
    if (!llvm::MulOverflow(perWorker, machine->consumers, limit) &&
        llvm::divideCeil(owners, launchTile) > uint64_t(limit))
      span = b.getI64IntegerAttr(limit);
  }
  if (!field(space, "dsa.dispatch_span", span))
    return space.emitError("dispatch span does not match the participant budget");
  if (transfers == OwnerSupplyMode::PanelFold)
    return success();
  return scheduleStreams(fn, profile, privatePlan ? privatePlan->bytes : 0,
                         install);
}
} // namespace intentdsl::dsa
