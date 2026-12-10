#include "intentdsl/levels/execution/cpu/ir/StaticIndex.h"
#include "intentdsl/levels/execution/cpu/ir/Task.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include <algorithm>

namespace intentdsl::cpu {
using namespace mlir;

int64_t dimOfCpuView(func::FuncOp fn, Value view, StringRef attrName,
                     int64_t dimIdx) {
  if (auto alloc = view.getDefiningOp<memref::AllocaOp>()) {
    auto type = alloc.getType();
    if (type.hasStaticShape() && type.getLayout().isIdentity() &&
        dimIdx >= 0 && dimIdx < type.getRank()) {
      if (attrName == "cpu.shape")
        return type.getDimSize(dimIdx);
      if (attrName == "cpu.strides" && dimIdx + 1 == type.getRank())
        return 1;
    }
  }
  if (isTaskPrivateBuffer(view) && dimIdx == 0) {
    auto type = cast<MemRefType>(view.getType());
    return attrName == "cpu.strides" ? 1 : type.getDimSize(0);
  }
  auto ba = dyn_cast<BlockArgument>(view);
  if (!ba || !fn || ba.getOwner() != &fn.front())
    return 0;
  auto arr = fn.getArgAttrOfType<DenseI64ArrayAttr>(ba.getArgNumber(), attrName);
  if (!arr || dimIdx < 0 || size_t(dimIdx) >= arr.size())
    return 0;
  return arr[dimIdx];
}

std::optional<int64_t> staticCpuIndexVal(func::FuncOp fn, Value v,
                                         unsigned depth) {
  if (!v || !depth)
    return std::nullopt;
  if (auto cst = getConstantIntValue(v))
    return *cst;
  if (auto d = v.getDefiningOp<memref::DimOp>()) {
    if (auto ax = d.getConstantIndex())
      return dimOfCpuView(fn, d.getSource(), "cpu.shape", int64_t(*ax));
  }
  if (auto ic = v.getDefiningOp<arith::IndexCastOp>())
    return staticCpuIndexVal(fn, ic.getIn(), depth - 1);
  if (auto add = v.getDefiningOp<arith::AddIOp>()) {
    auto a = staticCpuIndexVal(fn, add.getLhs(), depth - 1);
    auto b = staticCpuIndexVal(fn, add.getRhs(), depth - 1);
    int64_t res = 0;
    if (a && b && !__builtin_add_overflow(*a, *b, &res))
      return res;
  }
  if (auto sub = v.getDefiningOp<arith::SubIOp>()) {
    auto a = staticCpuIndexVal(fn, sub.getLhs(), depth - 1);
    auto b = staticCpuIndexVal(fn, sub.getRhs(), depth - 1);
    int64_t res = 0;
    if (a && b && !__builtin_sub_overflow(*a, *b, &res))
      return res;
  }
  if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
    auto a = staticCpuIndexVal(fn, mul.getLhs(), depth - 1);
    auto b = staticCpuIndexVal(fn, mul.getRhs(), depth - 1);
    int64_t res = 0;
    if (a && b && !__builtin_mul_overflow(*a, *b, &res))
      return res;
  }
  return std::nullopt;
}

std::optional<int64_t> maxStaticCpuIndexVal(func::FuncOp fn, Value v,
                                            unsigned depth) {
  if (!v || !depth)
    return std::nullopt;
  if (auto exact = staticCpuIndexVal(fn, v, depth))
    return *exact;
  if (auto mn = v.getDefiningOp<arith::MinSIOp>()) {
    auto a = maxStaticCpuIndexVal(fn, mn.getLhs(), depth - 1);
    auto b = maxStaticCpuIndexVal(fn, mn.getRhs(), depth - 1);
    if (a && b)
      return std::min(*a, *b);
    return a ? a : b;
  }
  if (auto mx = v.getDefiningOp<arith::MaxSIOp>()) {
    auto a = maxStaticCpuIndexVal(fn, mx.getLhs(), depth - 1);
    auto b = maxStaticCpuIndexVal(fn, mx.getRhs(), depth - 1);
    if (a && b)
      return std::max(*a, *b);
  }
  if (auto sel = v.getDefiningOp<arith::SelectOp>()) {
    if (auto cmp = sel.getCondition().getDefiningOp<arith::CmpIOp>()) {
      auto p = cmp.getPredicate();
      if ((p == arith::CmpIPredicate::slt || p == arith::CmpIPredicate::sle) &&
          cmp.getLhs() == sel.getTrueValue() &&
          cmp.getRhs() == sel.getFalseValue()) {
        auto a = maxStaticCpuIndexVal(fn, sel.getTrueValue(), depth - 1);
        auto b = maxStaticCpuIndexVal(fn, sel.getFalseValue(), depth - 1);
        if (a && b)
          return std::min(*a, *b);
        return a ? a : b;
      }
      if ((p == arith::CmpIPredicate::sgt || p == arith::CmpIPredicate::sge) &&
          cmp.getLhs() == sel.getTrueValue() &&
          cmp.getRhs() == sel.getFalseValue()) {
        auto a = maxStaticCpuIndexVal(fn, sel.getTrueValue(), depth - 1);
        auto b = maxStaticCpuIndexVal(fn, sel.getFalseValue(), depth - 1);
        if (a && b)
          return std::max(*a, *b);
      }
    }
    auto a = maxStaticCpuIndexVal(fn, sel.getTrueValue(), depth - 1);
    auto b = maxStaticCpuIndexVal(fn, sel.getFalseValue(), depth - 1);
    if (a && b)
      return std::max(*a, *b);
  }
  return std::nullopt;
}

bool isStaticCpuMultipleOf(func::FuncOp fn, Value v, int64_t mod,
                           unsigned depth) {
  if (!v || !depth || mod <= 0)
    return false;
  if (auto exact = staticCpuIndexVal(fn, v, depth))
    return (*exact % mod) == 0;
  if (auto add = v.getDefiningOp<arith::AddIOp>())
    return isStaticCpuMultipleOf(fn, add.getLhs(), mod, depth - 1) &&
           isStaticCpuMultipleOf(fn, add.getRhs(), mod, depth - 1);
  if (auto sub = v.getDefiningOp<arith::SubIOp>())
    return isStaticCpuMultipleOf(fn, sub.getLhs(), mod, depth - 1) &&
           isStaticCpuMultipleOf(fn, sub.getRhs(), mod, depth - 1);
  if (auto mul = v.getDefiningOp<arith::MulIOp>())
    return isStaticCpuMultipleOf(fn, mul.getLhs(), mod, depth - 1) ||
           isStaticCpuMultipleOf(fn, mul.getRhs(), mod, depth - 1);
  if (auto sel = v.getDefiningOp<arith::SelectOp>())
    return isStaticCpuMultipleOf(fn, sel.getTrueValue(), mod, depth - 1) &&
           isStaticCpuMultipleOf(fn, sel.getFalseValue(), mod, depth - 1);
  if (auto mn = v.getDefiningOp<arith::MinSIOp>())
    return isStaticCpuMultipleOf(fn, mn.getLhs(), mod, depth - 1) &&
           isStaticCpuMultipleOf(fn, mn.getRhs(), mod, depth - 1);
  if (auto mx = v.getDefiningOp<arith::MaxSIOp>())
    return isStaticCpuMultipleOf(fn, mx.getLhs(), mod, depth - 1) &&
           isStaticCpuMultipleOf(fn, mx.getRhs(), mod, depth - 1);
  if (auto region = v.getDefiningOp<scf::ExecuteRegionOp>();
      region && llvm::hasSingleElement(region.getRegion())) {
    auto result = cast<OpResult>(v).getResultNumber();
    auto yield = dyn_cast<scf::YieldOp>(region.getRegion().front().getTerminator());
    return yield && isStaticCpuMultipleOf(fn, yield.getOperand(result), mod, depth - 1);
  }
  return false;
}

} // namespace intentdsl::cpu
