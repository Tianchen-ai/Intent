#include "intentdsl/levels/algorithm/kir/ir/Performance.h"
#include "intentdsl/levels/execution/block/ir/Owners.h"
#include "intentdsl/levels/storage/dsa/ir/OwnerSchedule.h"
#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include <numeric>

namespace intentdsl::dsa {
using namespace mlir;

DictionaryAttr panelBoundsCost(func::FuncOp fn,
                               const compilerinfra::TargetProfile &profile,
                               int64_t owners, int64_t packet) {
  auto &space = fn.front().front();
  auto row = space.getAttrOfType<IntegerAttr>("dsa.panel_axis").getInt();
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  auto extent = [&](unsigned axis) {
    auto slot = cast<BlockArgument>(space.getOperand(axis)).getArgNumber();
    return fn.getArgAttrOfType<DenseI64ArrayAttr>(slot,
                                                  "block.shape")[axes[axis]];
  };
  if (owners <= 0)
    return {};
  int64_t packets = llvm::divideCeil(extent(row), packet);
  int64_t planes = owners / packet / packets;
  int64_t span = space.getAttrOfType<IntegerAttr>("dsa.panel_span").getInt();
  int64_t workers = profile.services.get<LocalSupply>()->consumers;
  // Consecutive query packets share a plane. An outer quotient can extend
  // that run across consecutive owners, e.g. grouped query heads.
  int adjacent = int(axes.size()) - 1;
  if (adjacent == row)
    --adjacent;
  int64_t group = adjacent >= 0 ? extent(adjacent) : 1;
  double values = 0, scans = 0, entries = 0, probes = 0, excluded = 0;
  bool canCache = true;
  DenseMap<Value, SmallVector<Value>> views;
  space.walk([&](Operation *read) {
    if (!read->hasAttr("dsa.weight_partner"))
      return;
    Value view = read->getOperand(0);
    auto slot = cast<BlockArgument>(view).getArgNumber();
    auto dims = fn.getArgAttrOfType<DenseI64ArrayAttr>(slot, "block.shape");
    auto keys = dims[dims.size() - 2], width = dims[dims.size() - 1];
    double plane = double(keys) * width;
    scans += plane;
    if (read->hasAttr("dsa.prefix_requires_finite"))
      excluded += 0.5 * std::max<int64_t>(0, keys - span) * width;
    auto blocks = llvm::divideCeil(keys, span);
    probes += blocks;
    auto prefix = read->getOperands().drop_front().drop_back();
    auto [it, inserted] = views.try_emplace(view, prefix.begin(), prefix.end());
    if (inserted) {
      values += plane;
      entries += blocks;
    } else if (!llvm::equal(prefix, it->second))
      canCache = false;
    canCache &=
        blocks <= 1024 && block::readOnlyInRegion(view, space.getRegion(0));
    if (adjacent < 0 || group == 1)
      return;
    Value owner = space.getRegion(0).front().getArgument(adjacent);
    for (Value index : prefix) {
      if (!ownerValueDependsOn(index, owner))
        continue;
      auto div = index.getDefiningOp<arith::FloorDivSIOp>();
      auto scale = div && div.getLhs() == owner
                       ? getConstantIntValue(div.getRhs())
                       : std::nullopt;
      group = scale && *scale > 0 ? std::gcd(group, *scale) : 1;
    }
  });
  if (!values)
    return {};
  // A scalar which varies across heads can send their exponential panels
  // down different target math paths. Distribute such a head's row packets
  // across workers before pinning workers to value planes.
  int64_t lanes = std::gcd(planes / group, workers);
  if (adjacent >= 0) {
    auto owner = space.getRegion(0).front().getArgument(adjacent);
    for (auto read : space.getRegion(0).front().getOps<memref::LoadOp>()) {
      if (!llvm::any_of(read.getIndices(),
                        [&](Value v) { return ownerValueDependsOn(v, owner); }))
        continue;
      auto varies = space.walk([&](Operation *op) {
        if (isa<math::ExpOp, math::Exp2Op>(op) &&
            ownerValueDependsOn(op->getOperand(0), read.getResult()))
          return WalkResult::interrupt();
        return WalkResult::advance();
      });
      if (varies.wasInterrupted()) {
        lanes = std::gcd(lanes, std::max<int64_t>(1, workers / packets));
        break;
      }
    }
  }
  int64_t rowPackets = packets;
  planes /= group;
  packets *= group;
  // Predict how many distinct workers visit each plane. Transpose the
  // packet/plane grid to limit the number of private copies.
  auto copies = std::min(packets, workers / lanes);
  Builder b(fn.getContext());
  NamedAttrList costs;
  compilerinfra::CostContext ctx(profile, {});
  auto bw = quantity(ctx, "dma_in_bw", "B/ns");
  auto vec = quantity(ctx, "compute", "lane/ns");
  auto launch = quantity(ctx, "launch", "ns");
  if (!bw || !vec || !launch)
    return {};
  double best = std::numeric_limits<double>::infinity();
  StringRef mode;
  auto candidate = [&](StringRef name, double elements, double flops,
                       double operations, bool eligible) {
    // All three schedules fit within the existing panel dispatch. Peak
    // extraction masks, converts, and reduces one unsigned narrow magnitude.
    double ns = *launch + (elements * 2 / *bw + operations / *vec) /
                              std::min(workers, planes * packets);
    costs.set(name,
              b.getDictionaryAttr(
                  {b.getNamedAttr("bytes", b.getF64FloatAttr(2 * elements)),
                   b.getNamedAttr("flop", b.getF64FloatAttr(flops)),
                   b.getNamedAttr("launches", b.getI64IntegerAttr(1)),
                   b.getNamedAttr("eligible", b.getBoolAttr(eligible)),
                   b.getNamedAttr("ns", b.getF64FloatAttr(ns))}));
    if (eligible && ns < best) {
      best = ns;
      mode = name;
    }
  };
  double denseProducts = owners * scans;
  auto panels =
      owners / space.getAttrOfType<IntegerAttr>("dsa.panel_rows").getInt();
  candidate("dense", panels * excluded, 2 * denseProducts, 2 * denseProducts,
            true);
  double inlineValues = panels * scans;
  candidate("inline", inlineValues, 0, 3 * inlineValues, true);
  double headValues = planes * copies * values;
  // Include private metadata reads and writes when staging the table.
  double tableElements = 2 * (planes * copies * entries + panels * probes);
  candidate("plane", headValues + tableElements, 0, 3 * headValues, canCache);
  costs.set("selected", b.getStringAttr(mode));
  if (mode == "plane") {
    costs.set("interleaved_planes", b.getI64IntegerAttr(lanes));
    costs.set("packets_per_plane", b.getI64IntegerAttr(packets));
    if (lanes > 1 && rowPackets > 1 && group > 1 &&
        lanes < std::gcd(planes, workers))
      costs.set("alternate_row_packets", b.getI64IntegerAttr(rowPackets));
  }
  return costs.getDictionary(fn.getContext());
}
} // namespace intentdsl::dsa
