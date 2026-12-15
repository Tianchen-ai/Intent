#include "intentdsl/levels/execution/cpu/ir/FoldProducts.h"
#include "intentdsl/levels/algorithm/kir/ir/FastMath.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include <cmath>

namespace intentdsl::cpu {
namespace {
struct MaskAnnihilation {
  mlir::func::FuncOp fn;
  int64_t depth;
  llvm::SmallVector<mlir::Operation *, 8> reads;
  llvm::SmallVector<mlir::Value, 4> scalars;

  bool bounded(mlir::Value x, int &exp2Bound) {
    using namespace mlir;
    if (auto cst = x.getDefiningOp<arith::ConstantOp>()) {
      auto fa = dyn_cast<FloatAttr>(cst.getValue());
      if (!fa || !fa.getValue().isFinite())
        return false;
      double mag = std::abs(fa.getValue().convertToDouble());
      exp2Bound = mag <= 1.0 ? 0 : int(std::ceil(std::log2(mag)));
      return exp2Bound <= 120;
    }
    if (auto ba = dyn_cast<BlockArgument>(x)) {
      if (ba.getOwner() != &fn.front() || !x.getType().isF32())
        return false;
      if (!llvm::is_contained(scalars, x))
        scalars.push_back(x);
      exp2Bound = 63;
      return true;
    }
    Operation *def = x.getDefiningOp();
    if (!def)
      return false;
    if (auto ext = dyn_cast<arith::ExtFOp>(def)) {
      if (Operation *sr = ext.getIn().getDefiningOp();
          sr && sr->getName().stripDialect() == "slice_read") {
        auto mt = cast<MemRefType>(sr->getOperand(0).getType());
        if (!mt.getElementType().isF16() && !mt.getElementType().isBF16())
          return false;
        if (!llvm::is_contained(reads, sr))
          reads.push_back(sr);
        exp2Bound = mt.getElementType().isF16() ? 16 : 31;
        return true;
      }
      return bounded(ext.getIn(), exp2Bound);
    }
    if (auto tr = dyn_cast<arith::TruncFOp>(def))
      return bounded(tr.getIn(), exp2Bound);
    if (def->getName().stripDialect() == "lane_splat")
      return bounded(def->getOperand(0), exp2Bound);
    if (auto ld = dyn_cast<memref::LoadOp>(def)) {
      if (!x.getType().isF32())
        return false;
      if (!llvm::is_contained(reads, def))
        reads.push_back(def);
      exp2Bound = 63;
      return true;
    }
    if (def->getName().stripDialect() == "lane_sum") {
      auto mul = def->getOperand(0).getDefiningOp<arith::MulFOp>();
      int e0 = 0, e1 = 0;
      if (!mul || !bounded(mul.getLhs(), e0) || !bounded(mul.getRhs(), e1))
        return false;
      int dBits = depth <= 1 ? 0 : int(std::ceil(std::log2(double(depth))));
      exp2Bound = e0 + e1 + dBits;
      return exp2Bound <= 126;
    }
    if (isa<arith::AddFOp, arith::SubFOp>(def)) {
      int e0 = 0, e1 = 0;
      if (!bounded(def->getOperand(0), e0) || !bounded(def->getOperand(1), e1))
        return false;
      exp2Bound = std::max(e0, e1) + 1;
      return exp2Bound <= 126;
    }
    if (auto mul = dyn_cast<arith::MulFOp>(def)) {
      int e0 = 0, e1 = 0;
      if (!bounded(mul.getLhs(), e0) || !bounded(mul.getRhs(), e1))
        return false;
      exp2Bound = e0 + e1;
      return exp2Bound <= 126;
    }
    if (auto sel = dyn_cast<arith::SelectOp>(def)) {
      int e0 = 0, e1 = 0;
      if (!bounded(sel.getTrueValue(), e0) || !bounded(sel.getFalseValue(), e1))
        return false;
      exp2Bound = std::max(e0, e1);
      return exp2Bound <= 126;
    }
    return false;
  }

  bool zeroWhenFalse(mlir::Value v, mlir::Value cond) {
    using namespace mlir;
    if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
      if (auto fa = dyn_cast<FloatAttr>(cst.getValue()))
        return fa.getValue().isZero();
      return false;
    }
    if (auto sel = v.getDefiningOp<arith::SelectOp>()) {
      if (sel.getCondition() == cond)
        return zeroWhenFalse(sel.getFalseValue(), cond);
      return zeroWhenFalse(sel.getTrueValue(), cond) &&
             zeroWhenFalse(sel.getFalseValue(), cond);
    }
    if (auto ext = v.getDefiningOp<arith::ExtFOp>())
      return zeroWhenFalse(ext.getIn(), cond);
    if (auto tr = v.getDefiningOp<arith::TruncFOp>())
      return zeroWhenFalse(tr.getIn(), cond);
    if (Operation *def = v.getDefiningOp()) {
      if (def->getName().stripDialect() == "lane_splat")
        return zeroWhenFalse(def->getOperand(0), cond);
      if (auto mul = dyn_cast<arith::MulFOp>(def)) {
        using F = arith::FastMathFlags;
        if (kir::hasFastMath(mul, F::nnan | F::ninf))
          return zeroWhenFalse(mul.getLhs(), cond) ||
                 zeroWhenFalse(mul.getRhs(), cond);
        size_t rSnap = reads.size(), sSnap = scalars.size();
        int expB = 0;
        if (zeroWhenFalse(mul.getLhs(), cond) && bounded(mul.getRhs(), expB))
          return true;
        reads.truncate(rSnap);
        scalars.truncate(sSnap);
        if (zeroWhenFalse(mul.getRhs(), cond) && bounded(mul.getLhs(), expB))
          return true;
        reads.truncate(rSnap);
        scalars.truncate(sSnap);
      }
    }
    return false;
  }
};

CpuFoldProducts finalizeFoldProducts(kir::FoldProducts base,
                                     mlir::func::FuncOp fn) {
  using namespace mlir;
  CpuFoldProducts out{std::move(base), false, {}, {}};
  if (!out.prefix || !out.rectangular)
    return out;
  Value iv = out.loop.getInductionVar();
  Value owner = out.owner;
  auto yieldOp = cast<scf::YieldOp>(out.loop.getBody()->getTerminator());
  for (auto cmp : out.loop.getBody()->getOps<arith::CmpIOp>()) {
    std::optional<bool> triPrefix;
    auto pred = cmp.getPredicate();
    if ((cmp.getLhs() == iv && cmp.getRhs() == owner &&
         pred == arith::CmpIPredicate::sle) ||
        (cmp.getLhs() == owner && cmp.getRhs() == iv &&
         pred == arith::CmpIPredicate::sge))
      triPrefix = true;
    else if ((cmp.getLhs() == iv && cmp.getRhs() == owner &&
              pred == arith::CmpIPredicate::sge) ||
             (cmp.getLhs() == owner && cmp.getRhs() == iv &&
              pred == arith::CmpIPredicate::sle))
      triPrefix = false;
    if (!triPrefix)
      continue;
    MaskAnnihilation tracker{fn, out.depth, {}, {}};
    bool annihilated = true;
    for (auto [yielded, iterArg] :
         llvm::zip(yieldOp.getOperands(), out.loop.getRegionIterArgs())) {
      auto add = yielded.getDefiningOp<arith::AddFOp>();
      // All FoldProducts accumulators start at +0.0f. Under IEEE-754 RNE,
      // acc_t is never -0.0f, so acc_t + (+0.0f) and acc_t + (-0.0f) are both
      // bit-identically acc_t whenever the masked product is finite zero.
      if (!add || !kir::hasFastMath(add, arith::FastMathFlags::reassoc) ||
          (add.getLhs() != iterArg && add.getRhs() != iterArg)) {
        annihilated = false;
        break;
      }
      Value term = add.getLhs() == iterArg ? add.getRhs() : add.getLhs();
      if (!tracker.zeroWhenFalse(term, cmp.getResult())) {
        annihilated = false;
        break;
      }
    }
    if (annihilated) {
      out.maskedTiles = true;
      out.prefix = *triPrefix;
      out.rectangular = false;
      out.monotoneBound = true;
      out.boundOps.clear();
      out.finiteReads.assign(tracker.reads.begin(), tracker.reads.end());
      out.finiteScalars.assign(tracker.scalars.begin(), tracker.scalars.end());
      break;
    }
  }
  return out;
}
} // namespace

std::optional<CpuFoldProducts> foldProducts(mlir::Operation &space,
                                            mlir::func::FuncOp fn,
                                            const CallFacts &facts) {
  if (auto direct = kir::foldProducts(space, fn, facts))
    return finalizeFoldProducts(std::move(*direct), fn);
  return std::nullopt;
}

bool fitsProductPanel(const kir::FoldProducts &p, int64_t rows, int64_t keys,
                      int64_t extent, const RowMachine &m) {
  if (rows < 1 || rows > 128 || keys < 16 || keys > 256 || keys % 16 ||
      extent < rows || extent % rows || p.steps % keys || p.steps < 2 * keys ||
      p.depth <= 0 || p.depth % 16 ||
      (m.powerOfTwoFoldAccumulator && !llvm::isPowerOf2_64(p.depth)))
    return false;
  double workingBytes =
      4. * rows *
          (keys * p.scores.size() + p.depth * p.loop->getNumResults()) +
      2. * keys * (p.depth + rows * p.loop->getNumResults());
  return workingBytes <= m.l2CacheBytes / 2.;
}
} // namespace intentdsl::cpu
