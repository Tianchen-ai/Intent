#include "intentdsl/levels/execution/block/ir/ColumnFold.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"

namespace intentdsl::block {
using namespace mlir;
std::optional<ColumnFold> columnFold(Operation &sp, const CallFacts &facts) {
  auto &body = sp.getRegion(0).front();
  auto loops = body.getOps<scf::ForOp>();
  auto stores = body.getOps<memref::StoreOp>();
  if (body.getNumArguments() != 1 || !llvm::hasSingleElement(loops) ||
      !llvm::hasSingleElement(stores))
    return {};
  auto loop = *loops.begin();
  auto store = *stores.begin();
  auto owner = body.getArgument(0);
  if (!loop->hasAttr("kir.reassociate") || loop.getNumResults() != 1 ||
      !loop.getResult(0).getType().isF32() ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()) ||
      !matchPattern(loop.getInitArgs()[0], m_PosZeroFloat()) ||
      store.getValue() != loop.getResult(0) || store.getIndices().size() != 1 ||
      store.getIndices()[0] != owner)
    return {};
  auto fn = sp.getParentOfType<func::FuncOp>();
  int64_t n = kir::ownerCount(&sp, facts);
  auto extent = getConstantIntValue(loop.getUpperBound());
  if (auto dim = loop.getUpperBound().getDefiningOp<memref::DimOp>()) {
    auto ds = facts.shapeOf(dim.getSource());
    if (auto ax = dim.getConstantIndex();
        ds && ax && *ax >= 0 && size_t(*ax) < ds->size())
      extent = (*ds)[*ax].getAsInteger();
  }
  if (!extent || *extent < 1 || n < 1)
    return {};
  auto output = dyn_cast<BlockArgument>(store.getMemRef());
  if (!output || output.getOwner() != &fn.front())
    return {};
  auto layout = [&](BlockArgument arg) {
    return arg.getArgNumber() < facts.arguments.size()
               ? facts.arguments[arg.getArgNumber()].getAsObject()
               : nullptr;
  };
  auto conform = [&](BlockArgument v, ArrayRef<int64_t> dims) {
    auto obj = layout(v);
    auto shape = obj ? obj->getArray("shape") : nullptr;
    auto strides = obj ? obj->getArray("strides") : nullptr;
    return shape && strides && shape->size() == dims.size() &&
           strides->size() == dims.size() &&
           strides->back().getAsInteger() == 1 &&
           llvm::all_of(llvm::zip(*shape, dims), [](auto pair) {
             return std::get<0>(pair).getAsInteger() == std::get<1>(pair);
           });
  };
  if (!conform(output, {n}) || !layout(output)->getInteger("alias_group"))
    return {};
  auto result = loop.getBody()
                    ->getTerminator()
                    ->getOperand(0)
                    .getDefiningOp<arith::AddFOp>();
  if (!result || !loop.getRegionIterArgs()[0].hasOneUse() ||
      result.getLhs() != loop.getRegionIterArgs()[0] ||
      !kir::hasFastMath(result, arith::FastMathFlags::reassoc))
    return {};
  for (auto &op : body.without_terminator())
    if (&op != loop.getOperation() && &op != store.getOperation() &&
        !isa<arith::ConstantOp, memref::DimOp>(op))
      return {};
  ColumnFold plan{*extent, n};
  auto iv = loop.getInductionVar();
  for (auto &op : loop.getBody()->without_terminator()) {
    if (&op == result.getOperation())
      continue;
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      auto v = dyn_cast<BlockArgument>(load.getMemRef());
      if (!v || v.getOwner() != &fn.front() || !layout(v) ||
          !layout(v)->getInteger("alias_group") ||
          layout(v)->getInteger("alias_group") ==
              layout(output)->getInteger("alias_group"))
        return {};
      auto ix = load.getIndices();
      if (!isa<FloatType>(load.getType()))
        return {};
      int64_t bytes =
          llvm::divideCeil(load.getType().getIntOrFloatBitWidth(), 8);
      if (ix.size() == 2 && ix[0] == iv && ix[1] == owner &&
          conform(v, {*extent, n})) {
        plan.matrixBytes += bytes;
        ++plan.matrixReads;
        plan.narrowestMatrixElement =
            std::min(plan.narrowestMatrixElement, bytes);
      } else if (ix.size() == 1 && ix[0] == iv && conform(v, {*extent}))
        plan.rowBytes += bytes;
      else if (ix.size() == 1 && ix[0] == owner && conform(v, {n}))
        plan.columnBytes += bytes;
      else
        return {};
    } else if (!isa<arith::ExtFOp, arith::TruncFOp, arith::MulFOp,
                    arith::AddFOp, arith::SubFOp, arith::ConstantOp>(op))
      return {};
  }
  // Every external value in the term must be a scalar argument or constant.
  for (auto &op : loop.getBody()->without_terminator())
    for (Value v : op.getOperands()) {
      if (v.getParentBlock() == loop.getBody() || v == owner ||
          (isa<BlockArgument>(v) && v.getParentBlock() == &fn.front()) ||
          v.getDefiningOp<arith::ConstantOp>())
        continue;
      return {};
    }
  return plan.matrixBytes ? std::optional<ColumnFold>(plan) : std::nullopt;
}

bool fitsColumnFold(const ColumnFold &p, const OwnerMachine &m, int64_t w,
                    int64_t h) {
  if (w <= 0 || h <= 0 || !llvm::isPowerOf2_64(w) || !llvm::isPowerOf2_64(h) ||
      w > 128 || h > 512 || p.columns % w || p.rows % h || p.rows / h < 2 ||
      p.rows / h > 65535 || p.columns / w > INT32_MAX ||
      !llvm::isPowerOf2_64(p.rows / h))
    return false;
  return w * std::max(h, p.rows / h) <= m.residentRegisters / 2;
}
} // namespace intentdsl::block
