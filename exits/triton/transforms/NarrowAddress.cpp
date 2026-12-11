#include "compilerinfra/Assembly.h"
#include "compilerinfra/Proofs.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/MathExtras.h"
#include <limits>

namespace CI_UNIT_NAMESPACE {
using namespace mlir;
std::optional<int64_t> shortIntegerReductionTrips(scf::ForOp);
namespace {
struct Interval {
  int64_t lo, hi;
};
using Range = std::optional<Interval>;

Range fitI32(__int128 lo, __int128 hi) {
  if (lo < INT32_MIN || hi > INT32_MAX || lo > hi)
    return {};
  return Interval{int64_t(lo), int64_t(hi)};
}

// Evaluates shaped tile lane expressions whose scalar roots are proven by
// compilerinfra::proveNarrowAddress + IntegerRangeContext.
Range evaluateTileRange(Value v, Operation *scopeRoot,
                        const compilerinfra::IntegerRangeContext &ranges,
                        llvm::DenseMap<Value, Range> &memo) {
  if (auto it = memo.find(v); it != memo.end())
    return it->second;
  memo[v] = std::nullopt;
  Range res;

  if (!isa<ShapedType>(v.getType())) {
    compilerinfra::AddressProofOptions opts;
    opts.targetBitwidth = 32;
    opts.isSigned = true;
    auto proof = compilerinfra::proveNarrowAddress(v, opts, &ranges);
    if (proof.proven) {
      if (auto cr = ranges.query(v)) {
        res = fitI32(cr->smin().getSExtValue(), cr->smax().getSExtValue());
      }
    }
    if (res) {
      memo[v] = res;
      return res;
    }
  }

  auto *op = v.getDefiningOp();
  if (!op)
    return {};
  if (auto c = dyn_cast<arith::ConstantOp>(op)) {
    if (auto ia = dyn_cast<IntegerAttr>(c.getValue());
        ia && (ia.getType().isIndex() ||
               (ia.getType().isIntOrFloat() &&
                ia.getType().getIntOrFloatBitWidth() <= 64))) {
      auto val = ia.getInt();
      res = fitI32(val, val);
    } else if (auto dense = dyn_cast<DenseIntElementsAttr>(c.getValue());
               dense && dense.isSplat() &&
               dense.getElementType().getIntOrFloatBitWidth() <= 64) {
      auto val = dense.getSplatValue<APInt>().getSExtValue();
      res = fitI32(val, val);
    }
    memo[v] = res;
    return res;
  }
  auto floorDiv = [](__int128 a, __int128 d) -> __int128 {
    __int128 q = a / d, r = a % d;
    return (r != 0 && ((r < 0) != (d < 0))) ? q - 1 : q;
  };
  auto n = op->getName().getStringRef();
  if (n == "triton_src.tile_axis") {
    res = fitI32(0, cast<RankedTensorType>(v.getType()).getDimSize(0) - 1);
  } else if (n == "triton_src.tile_broadcast" ||
             n == "triton_src.tile_prefix" ||
             n == "triton_src.drop_unit_owner" ||
             n == "triton_src.reshape" ||
             isa<arith::IndexCastOp, arith::ExtSIOp>(op)) {
    res = evaluateTileRange(op->getOperand(0), scopeRoot, ranges, memo);
  } else if (n == "triton_src.tile_reduce") {
    auto alg = op->getAttrOfType<StringAttr>("algebra");
    if (alg && (alg.getValue() == "min" || alg.getValue() == "max"))
      res = evaluateTileRange(op->getOperand(0), scopeRoot, ranges, memo);
  } else if (auto eu = dyn_cast<arith::ExtUIOp>(op)) {
    if (auto it =
            dyn_cast<IntegerType>(getElementTypeOrSelf(eu.getIn().getType()));
        it && it.getWidth() > 0 && it.getWidth() < 32) {
      res = fitI32(0, (int64_t(1) << it.getWidth()) - 1);
    } else if (auto rem = eu.getIn().getDefiningOp<arith::RemUIOp>()) {
      auto bR = evaluateTileRange(rem.getRhs(), scopeRoot, ranges, memo);
      if (bR && bR->lo > 0 && bR->hi <= INT32_MAX)
        res = fitI32(0, bR->hi - 1);
    }
  } else if (auto sel = dyn_cast<arith::SelectOp>(op)) {
    auto a = evaluateTileRange(sel.getTrueValue(), scopeRoot, ranges, memo);
    auto b = evaluateTileRange(sel.getFalseValue(), scopeRoot, ranges, memo);
    if (a && b)
      res = fitI32(std::min(a->lo, b->lo), std::max(a->hi, b->hi));
  } else if (isa<arith::DivUIOp>(op)) {
    auto a = evaluateTileRange(op->getOperand(0), scopeRoot, ranges, memo);
    auto b = evaluateTileRange(op->getOperand(1), scopeRoot, ranges, memo);
    if (a && b && a->lo >= 0 && b->lo > 0)
      res = fitI32(a->lo / b->hi, a->hi / b->lo);
  } else if (isa<arith::RemUIOp>(op)) {
    auto a = evaluateTileRange(op->getOperand(0), scopeRoot, ranges, memo);
    auto b = evaluateTileRange(op->getOperand(1), scopeRoot, ranges, memo);
    if (a && b && a->lo >= 0 && b->lo > 0)
      res = fitI32(0, std::min(a->hi, b->hi - 1));
  } else if (isa<arith::FloorDivSIOp>(op)) {
    auto a = evaluateTileRange(op->getOperand(0), scopeRoot, ranges, memo);
    auto b = evaluateTileRange(op->getOperand(1), scopeRoot, ranges, memo);
    if (a && b && b->lo > 0 && b->lo == b->hi)
      res = fitI32(floorDiv(a->lo, b->lo), floorDiv(a->hi, b->lo));
  } else if (isa<arith::RemSIOp>(op)) {
    auto a = evaluateTileRange(op->getOperand(0), scopeRoot, ranges, memo);
    auto b = evaluateTileRange(op->getOperand(1), scopeRoot, ranges, memo);
    if (a && b && b->lo > 0 && b->lo == b->hi)
      res = a->lo >= 0 ? fitI32(0, std::min(a->hi, b->lo - 1))
                       : fitI32(-(b->lo - 1), b->lo - 1);
  } else if (isa<arith::MulIOp, arith::AddIOp, arith::SubIOp, arith::MinSIOp>(
                 op)) {
    auto a = evaluateTileRange(op->getOperand(0), scopeRoot, ranges, memo);
    auto b = evaluateTileRange(op->getOperand(1), scopeRoot, ranges, memo);
    if (a && b) {
      __int128 al = a->lo, ah = a->hi, bl = b->lo, bh = b->hi;
      if (isa<arith::MinSIOp>(op))
        res = fitI32(std::min(al, bl), std::min(ah, bh));
      else if (isa<arith::AddIOp>(op))
        res = fitI32(al + bl, ah + bh);
      else if (isa<arith::SubIOp>(op))
        res = fitI32(al - bh, ah - bl);
      else {
        auto ex = std::minmax({al * bl, al * bh, ah * bl, ah * bh});
        res = fitI32(ex.first, ex.second);
      }
    }
  }
  if (!res) {
    Type elemTy = getElementTypeOrSelf(v.getType());
    if (auto it = dyn_cast<IntegerType>(elemTy);
        it && it.isSignless() && it.getWidth() > 0 && it.getWidth() <= 32) {
      unsigned w = it.getWidth();
      res = w == 32 ? Interval{INT32_MIN, INT32_MAX}
                    : Interval{-(int64_t(1) << (w - 1)),
                               (int64_t(1) << (w - 1)) - 1};
    }
  }
  memo[v] = res;
  return res;
}

bool canNarrowAddressWithContext(
    Operation &op, Operation *scopeRoot,
    const compilerinfra::IntegerRangeContext &ranges) {
  auto strides = op.getAttrOfType<DenseI64ArrayAttr>("strides");
  auto indices = op.getOperands().drop_front();
  if (!strides || strides.size() != indices.size())
    return false;
  if (llvm::none_of(indices, [](Value v) { return isa<ShapedType>(v.getType()); })) {
    compilerinfra::AddressProofOptions opts;
    opts.targetBitwidth = 32;
    opts.isSigned = true;
    return compilerinfra::proveNarrowAddress(&op, opts, &ranges).proven;
  }
  llvm::DenseMap<Value, Range> memo;
  Interval sum{0, 0};
  for (auto [v, stride] : llvm::zip(indices, strides.asArrayRef())) {
    if (stride < INT32_MIN || stride > INT32_MAX)
      return false;
    auto r = evaluateTileRange(v, scopeRoot, ranges, memo);
    if (!r)
      return false;
    __int128 l = static_cast<__int128>(r->lo) * stride,
             h = static_cast<__int128>(r->hi) * stride;
    if (l > h)
      std::swap(l, h);
    auto term = fitI32(l, h),
         next = fitI32(static_cast<__int128>(sum.lo) + l,
                       static_cast<__int128>(sum.hi) + h);
    if (!term || !next)
      return false;
    sum = *next;
  }
  return true;
}
} // namespace

bool canNarrowAddress(Operation &op) {
  Operation *scope = op.getParentOfType<func::FuncOp>();
  if (!scope)
    scope = op.getParentOp();
  compilerinfra::IntegerRangeContext ranges(scope);
  return ranges.valid() && canNarrowAddressWithContext(op, scope, ranges);
}

namespace {
struct SimplifyStripDivisions
    : PassWrapper<SimplifyStripDivisions, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SimplifyStripDivisions)

  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      SmallVector<Operation *> divisions;
      fn.walk([&](scf::ForOp loop) {
        if (!shortIntegerReductionTrips(loop))
          return;
        for (Operation &op : loop.getBody()->without_terminator()) {
          if (!isa<arith::FloorDivSIOp, arith::RemSIOp>(op))
            continue;
          auto tile = dyn_cast<RankedTensorType>(op.getResult(0).getType());
          if (tile && tile.hasStaticShape())
            divisions.push_back(&op);
        }
      });
      if (divisions.empty())
        continue;
      compilerinfra::IntegerRangeContext ranges(fn);
      if (!ranges.valid())
        continue;
      llvm::DenseMap<Value, Range> memo;
      SmallVector<std::pair<Operation *, int64_t>> nonnegative;
      for (Operation *op : divisions) {
        auto dividend = evaluateTileRange(op->getOperand(0), fn, ranges, memo);
        auto divisor = evaluateTileRange(op->getOperand(1), fn, ranges, memo);
        if (!dividend || dividend->lo < 0 || !divisor || divisor->lo <= 0)
          continue;
        int64_t powerOfTwo = divisor->lo == divisor->hi &&
                                     llvm::isPowerOf2_64(divisor->lo)
                                 ? divisor->lo
                                 : 0;
        if (powerOfTwo || isa<arith::FloorDivSIOp>(op))
          nonnegative.emplace_back(op, powerOfTwo);
      }
      // Remove the signed floor correction before static_range duplicates
      // the lane expression and Triton's coalescer analyzes each address.
      for (auto [op, powerOfTwo] : llvm::reverse(nonnegative)) {
        OpBuilder b(op);
        Location loc = op->getLoc();
        auto type = cast<RankedTensorType>(op->getResult(0).getType());
        auto splat = [&](int64_t value) {
          auto literal = b.getIntegerAttr(type.getElementType(), value);
          return b.create<arith::ConstantOp>(loc, DenseElementsAttr::get(type, literal));
        };
        Value lhs = op->getOperand(0), rhs = op->getOperand(1), result;
        if (isa<arith::RemSIOp>(op)) {
          result = b.create<arith::AndIOp>(loc, lhs, splat(powerOfTwo - 1));
        } else if (powerOfTwo) {
          result = b.create<arith::ShRSIOp>(loc, lhs, splat(llvm::Log2_64(powerOfTwo)));
        } else {
          result = b.create<arith::DivSIOp>(loc, lhs, rhs);
        }
        op->getResult(0).replaceAllUsesWith(result);
        op->erase();
      }
    }
  }
};

struct Narrow : PassWrapper<Narrow, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Narrow)
  void runOnOperation() final {
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      compilerinfra::IntegerRangeContext ranges(fn);
      if (!ranges.valid())
        continue;
      fn.walk([&](Operation *op) {
        if (op->getName().getStringRef() == "triton_src.tile_address" &&
            canNarrowAddressWithContext(*op, fn, ranges))
          op->setAttr("index_bits",
                      Builder(&getContext()).getI32IntegerAttr(32));
      });
    }
  }
};
} // namespace

void simplifyStripDivisions(mlir::OpPassManager &pm) {
  pm.addPass(std::make_unique<SimplifyStripDivisions>());
}

void addressOptimization(compilerinfra::Unit &u) {
  u.contributions.push_back(
      {{"narrow-proven-addresses",
        "triton@callable",
        [](OpPassManager &pm, const compilerinfra::TargetProfile &) {
          pm.addPass(std::make_unique<Narrow>());
          return llvm::Error::success();
        },
        {},
        {},
        true},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
