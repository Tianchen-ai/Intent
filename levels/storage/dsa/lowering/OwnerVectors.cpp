#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace intentdsl::dsa {
mlir::LogicalResult ownerVectors(mlir::func::FuncOp fn, bool assign,
                                 int64_t budget) {
  using namespace mlir;
  auto &space = fn.front().front();
  auto trAttr = space.getAttrOfType<StringAttr>("dsa.transfers");
  if (trAttr && (trAttr.getValue() == "panel-fold" ||
                 trAttr.getValue() == "segmented-row-gather")) {
    auto zero = IntegerAttr::get(IntegerType::get(fn.getContext(), 64), 0);
    if (assign)
      space.setAttr("dsa.deferred_bytes", zero);
    return success(space.getAttr("dsa.deferred_bytes") == zero);
  }
  auto streamBytes = space.getAttrOfType<IntegerAttr>("dsa.stream_bytes");
  auto memberBytes = space.getAttrOfType<IntegerAttr>("dsa.member_bytes");
  auto packAttr = space.getAttrOfType<IntegerAttr>("dsa.owner_pack");
  int64_t pack = packAttr ? packAttr.getInt() : 1;
  int64_t available = budget - (streamBytes ? streamBytes.getInt() : 0) -
                      (memberBytes ? memberBytes.getInt() : 0);
  llvm::SmallDenseSet<Operation *> deferred;
  int64_t scratch = 0;
  for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>()) {
    for (auto st : loop.getBody()->getOps<memref::StoreOp>()) {
      auto transfer = st->getAttrOfType<DenseI64ArrayAttr>("dsa.stream");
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
      int64_t totalRows = transfer[2] * pack;
      int64_t chunkRows =
          pack > 1 ? std::min<int64_t>(transfer[2], 128) * pack : totalRows;
      int64_t defBytes = 0, workBytes = 0, size = 0;
      if (k != 32 || totalRows % 32 || totalRows > 2048 ||
          __builtin_mul_overflow(totalRows, 4 * k, &defBytes) ||
          __builtin_mul_overflow(chunkRows, 4 * k, &workBytes) ||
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
  if (pack > 1) {
    int64_t k = 0, steps = 0;
    space.walk([&](Operation *op) {
      for (Value v : op->getResults())
        if (isa<RankedTensorType>(v.getType()))
          k = kir::memberExtent(fn, v, "block.shape");
      if (auto stream = op->getAttrOfType<DenseI64ArrayAttr>("dsa.stream"))
        steps = stream[2];
    });
    if (k <= 0 || steps <= 0)
      return space.emitError(
          "packed streams require a member extent and step count");
    auto chunk = std::min<int64_t>(steps, 128);
    auto panel = Builder(fn.getContext())
                     .getDenseI64ArrayAttr(
                         {k, steps, chunk,
                          scratch ? chunk * pack * k
                                  : std::max<int64_t>(128, 2 * pack * k)});
    if (assign)
      space.setAttr("dsa.packed_panel", panel);
    if (space.getAttr("dsa.packed_panel") != panel)
      return space.emitError("invalid packed stream layout");
    for (auto loop : space.getRegion(0).front().getOps<scf::ForOp>()) {
      Operation *candidate = nullptr;
      if (scratch && chunk * pack % 32 == 0 &&
          (steps % chunk) * pack % 32 == 0) {
        for (auto &op : *loop.getBody()) {
          if (op.getName().stripDialect() != "lane_splat")
            continue;
          auto ld = op.getOperand(0).getDefiningOp<memref::LoadOp>();
          auto source = ld ? ld->getAttrOfType<DenseI64ArrayAttr>("dsa.stream")
                           : DenseI64ArrayAttr{};
          if (!source || source[4] != pack)
            continue;
          if (candidate) {
            candidate = nullptr;
            break;
          }
          candidate = &op;
        }
      }
      for (auto &op : *loop.getBody()) {
        if (assign && &op == candidate)
          op.setAttr("dsa.prebroadcast", UnitAttr::get(fn.getContext()));
        if (op.hasAttr("dsa.prebroadcast") != (&op == candidate))
          return op.emitError("invalid packed broadcast");
      }
    }
  }
  // A lane-local instruction may consume any initialized suffix. Only a
  // proven zero suffix may participate in a horizontal sum.
  llvm::DenseMap<Value, int64_t> padded;
  llvm::DenseSet<Value> zeroSuffix;
  auto capacity = [&](Value v) -> int64_t {
    auto type = dyn_cast<RankedTensorType>(v.getType());
    if (!type || trAttr != "direct" || pack != 1)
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
    StringRef mode;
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
      mode = "pool-members";
    if (name == "lane_sum" && pack == 1 && op->getOperand(0).hasOneUse() &&
        op->getOperand(0).getDefiningOp() &&
        op->getOperand(0).getDefiningOp()->getName().getStringRef() ==
            "arith.mulf" &&
        intentdsl::kir::memberExtent(fn, op->getOperand(0), "block.shape") ==
            32)
      mode = "reduce32-reuse-product";
    if (name == "slice_read" && op->hasAttr("dsa.stream"))
      mode = "stream-view";
    if (name == "lane_splat" && op->getResult(0).hasOneUse() &&
        (*op->getResult(0).getUsers().begin())->getName().getStringRef() ==
            "arith.mulf" &&
        intentdsl::kir::memberExtent(fn, op->getResult(0), "block.shape") %
                32 ==
            0 &&
        (pack == 1 || !intentdsl::dsa::ownerValueDependsOn(
                          op->getOperand(0),
                          space.getRegion(0).front().getArguments().back())))
      mode = "broadcast-multiplier";
    if (name == "extf" && isa<RankedTensorType>(op->getOperand(0).getType()) &&
        cast<RankedTensorType>(op->getOperand(0).getType())
            .getElementType()
            .isBF16() &&
        intentdsl::kir::memberExtent(fn, op->getOperand(0), "block.shape") %
                32 ==
            0)
      mode = "widen-bits";
    if ((name == "extf" || name == "truncf") &&
        isa<RankedTensorType>(op->getOperand(0).getType()) &&
        (width || kir::memberExtent(fn, op->getOperand(0), "block.shape") % 32 == 0)) {
      auto from =
          cast<RankedTensorType>(op->getOperand(0).getType()).getElementType();
      auto to =
          cast<RankedTensorType>(op->getResult(0).getType()).getElementType();
      if (from.isF16() && to.isF32())
        mode = "widen-half";
      if (from.isF32() && to.isF16())
        mode = "narrow-half";
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (loop.getNumResults() == 1 &&
          isa<RankedTensorType>(loop.getResult(0).getType()))
        mode = "single-carry";
    }
    if (deferred.contains(op))
      mode = "deferred-row-reduction";
    if (mode.empty()) {
      if (!op->hasAttr("dsa.vector_mode"))
        return WalkResult::advance();
    } else {
      auto attr = StringAttr::get(fn.getContext(), mode);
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
