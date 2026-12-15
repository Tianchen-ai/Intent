#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::dsa {
mlir::LogicalResult ownerVectors(mlir::func::FuncOp fn, bool assign,
                                 int64_t budget) {
  using namespace mlir;
  auto &space = fn.front().front();
  auto supply = space.getAttrOfType<OwnerSupplyModeAttr>("dsa.owner_supply").getValue();
  if (supply == OwnerSupplyMode::PanelFold) {
    auto zero = IntegerAttr::get(IntegerType::get(fn.getContext(), 64), 0);
    if (assign)
      space.setAttr("dsa.deferred_bytes", zero);
    return success(space.getAttr("dsa.deferred_bytes") == zero);
  }
  auto streamBytes = space.getAttrOfType<IntegerAttr>("dsa.stream_bytes");
  auto memberBytes = space.getAttrOfType<IntegerAttr>("dsa.member_bytes");
  auto memberScratch = space.getAttrOfType<IntegerAttr>("dsa.member_scratch");
  auto asyncAccum = space.getAttrOfType<IntegerAttr>("dsa.async_accum_lanes");
  int64_t available = budget - (streamBytes ? streamBytes.getInt() : 0) -
                      (memberBytes ? memberBytes.getInt() : 0) -
                      (memberScratch ? memberScratch.getInt() * 4 : 0) -
                      (asyncAccum ? asyncAccum.getInt() * 17 * 4 : 0);
  llvm::SmallDenseSet<Operation *> deferred;
  int64_t scratch = 0;
  for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>()) {
    for (auto st : loop.getBody()->getOps<memref::StoreOp>()) {
      auto transfer = st->getAttrOfType<StreamAccessAttr>("dsa.stream");
      auto *sum = st.getValue().getDefiningOp();
      if (!transfer || !sum || sum->getName().stripDialect() != "lane_sum" ||
          !sum->hasOneUse())
        continue;
      auto *product = sum->getOperand(0).getDefiningOp();
      if (!product || product->getName().getStringRef() != "arith.mulf" ||
          !product->hasOneUse())
        continue;
      auto k =
          intentdsl::kir::memberExtent(fn, sum->getOperand(0), "block.shape");
      int64_t totalRows = transfer.getSteps();
      int64_t defBytes = 0, workBytes = 0, size = 0;
      if (k != 32 || totalRows % 32 || totalRows > 2048 ||
          __builtin_mul_overflow(totalRows, 4 * k, &defBytes) ||
          __builtin_mul_overflow(totalRows, 4 * k, &workBytes) ||
          __builtin_add_overflow(defBytes, workBytes, &size) ||
          size > available)
        continue;
      deferred.insert(st);
      deferred.insert(sum);
      deferred.insert(product);
      scratch = std::max(scratch, size);
      break;
    }
  }
  auto needed =
      IntegerAttr::get(IntegerType::get(fn.getContext(), 64), scratch);
  if (assign)
    space.setAttr("dsa.deferred_bytes", needed);
  else if (space.getAttr("dsa.deferred_bytes") != needed)
    return space.emitError("deferred projection exceeds local footprint");
  // A lane-local instruction may consume any initialized suffix. Only a
  // proven zero suffix may participate in a horizontal sum.
  llvm::DenseMap<Value, int64_t> padded;
  llvm::DenseSet<Value> zeroSuffix;
  auto capacity = [&](Value v) -> int64_t {
    auto type = dyn_cast<RankedTensorType>(v.getType());
    if (!type || supply != OwnerSupplyMode::Direct)
      return 0;
    Type elem = type.getElementType();
    if (!elem.isF32() && !elem.isF16() && !elem.isBF16())
      return 0;
    auto k = kir::memberExtent(fn, v, "block.shape");
    if (k < 32 || k % 32 == 0)
      return 0;
    int64_t lanes = llvm::alignTo(k, 32);
    auto bytes = type.getElementTypeBitWidth() / 8;
    // memberStorage rounds each private interval to at least 64 bytes.
    return lanes * bytes <= int64_t(llvm::alignTo(k * bytes, 64)) ? lanes : 0;
  };
  auto walk = fn.walk<WalkOrder::PreOrder>([&](Operation *op) {
    auto name = op->getName().stripDialect();
    std::optional<MemberMode> mode;
    int64_t width = 0;
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      SmallVector<int64_t> seeds;
      for (auto [init, arg, result] :
           llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs(), loop.getResults())) {
        auto n = capacity(result);
        if (n && op->hasAttr("dsa.member_offsets") && padded.lookup(init) == n) {
          padded[result] = n;
          padded[arg] = n;
          // The seed copy initializes the whole slot. Iterations overwrite
          // only the logical prefix, leaving the seed suffix intact.
          if (zeroSuffix.contains(init)) {
            zeroSuffix.insert(arg);
            zeroSuffix.insert(result);
          }
        } else {
          n = 0;
        }
        seeds.push_back(n);
      }
      auto expected = llvm::any_of(seeds, [](int64_t n) { return n != 0; })
                          ? Builder(fn.getContext()).getDenseI64ArrayAttr(seeds)
                          : DenseI64ArrayAttr{};
      if (assign && expected)
        op->setAttr("dsa.carry_seed_lanes", expected);
      if (op->getAttr("dsa.carry_seed_lanes") != expected) {
        op->emitError("invalid private carry seed width");
        return WalkResult::interrupt();
      }
    } else if (op->getNumResults() == 1) {
      Value value = op->getResult(0);
      auto n = capacity(value);
      if (n && op->hasAttr("dsa.member_offsets")) {
        bool local = name == "extf" || name == "truncf" || name == "addf" ||
                     name == "subf" || name == "mulf";
        if (name == "slice_read" || name == "lane_splat" ||
            (local && llvm::all_of(op->getOperands(),
                                  [&](Value v) { return padded.lookup(v) == n; }))) {
          width = padded[value] = n;
          if (name == "slice_read" ||
              (local && llvm::all_of(op->getOperands(),
                                     [&](Value v) { return zeroSuffix.contains(v); })))
            zeroSuffix.insert(value);
        }
      } else if (name == "lane_sum" && zeroSuffix.contains(op->getOperand(0)))
        width = padded.lookup(op->getOperand(0));
    }
    auto extent = width ? IntegerAttr::get(IndexType::get(fn.getContext()), width)
                        : IntegerAttr{};
    if (assign && extent)
      op->setAttr("dsa.padded_lanes", extent);
    if (op->getAttr("dsa.padded_lanes") != extent) {
      op->emitError("invalid zero-padded member extent");
      return WalkResult::interrupt();
    }
    if (name == "lane_sum" &&
        intentdsl::kir::memberExtent(fn, op->getOperand(0), "block.shape") >
            32 &&
        available - scratch >= 128)
      mode = MemberMode::PoolMembers;
    if (name == "lane_sum" && op->getOperand(0).hasOneUse() &&
        op->getOperand(0).getDefiningOp() &&
        op->getOperand(0).getDefiningOp()->getName().getStringRef() ==
            "arith.mulf" &&
        intentdsl::kir::memberExtent(fn, op->getOperand(0), "block.shape") ==
            32)
      mode = MemberMode::ReduceProduct;
    if (name == "slice_read" && op->hasAttr("dsa.stream"))
      mode = MemberMode::StreamView;
    if (name == "lane_splat" && op->getResult(0).hasOneUse() &&
        isa<arith::MulFOp, arith::DivFOp>(*op->getResult(0).getUsers().begin()) &&
        intentdsl::kir::memberExtent(fn, op->getResult(0), "block.shape") %
                32 ==
            0)
      mode = MemberMode::BroadcastMultiplier;
    if (name == "extf" && isa<RankedTensorType>(op->getOperand(0).getType()) &&
        cast<RankedTensorType>(op->getOperand(0).getType())
            .getElementType()
            .isBF16() &&
        intentdsl::kir::memberExtent(fn, op->getOperand(0), "block.shape") %
                32 ==
            0)
      mode = MemberMode::WidenBits;
    if ((name == "extf" || name == "truncf") &&
        isa<RankedTensorType>(op->getOperand(0).getType()) &&
        (width || kir::memberExtent(fn, op->getOperand(0), "block.shape") % 32 == 0)) {
      auto from =
          cast<RankedTensorType>(op->getOperand(0).getType()).getElementType();
      auto to =
          cast<RankedTensorType>(op->getResult(0).getType()).getElementType();
      if (from.isF16() && to.isF32())
        mode = MemberMode::WidenHalf;
      if (from.isF32() && to.isF16())
        mode = MemberMode::NarrowHalf;
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (loop.getNumResults() == 1 &&
          isa<RankedTensorType>(loop.getResult(0).getType()))
        mode = MemberMode::SingleCarry;
    }
    if (deferred.contains(op))
      mode = MemberMode::DeferredReduction;
    if (!mode) {
      if (!op->hasAttr("dsa.vector_mode"))
        return WalkResult::advance();
    } else {
      auto attr = MemberModeAttr::get(fn.getContext(), *mode);
      if (assign)
        op->setAttr("dsa.vector_mode", attr);
      if (op->getAttr("dsa.vector_mode") == attr)
        return WalkResult::advance();
    }
    op->emitError("invalid native implementation for this member extent, "
                  "source or lifetime");
    return WalkResult::interrupt();
  });
  return success(!walk.wasInterrupted());
}
} // namespace intentdsl::dsa
