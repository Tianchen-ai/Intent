#pragma once
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/PatternMatch.h"

namespace CI_UNIT_NAMESPACE {
inline constexpr llvm::StringLiteral expU10 = "exits/mojo::exp-u10";

inline bool isNaturalExp(mlir::Operation *op) {
  using namespace mlir;
  if (op->getNumResults() != 1)
    return false;
  Type elem = getElementTypeOrSelf(op->getResult(0).getType());
  return (elem.isF32() || elem.isF16() || elem.isBF16()) &&
         (isa<math::ExpOp>(op) || (op->getName().getStringRef() == "mojo_row.pack_apply" &&
                                  op->getAttrOfType<StringAttr>("kind") == "exp"));
}

// Select the same runtime implementation after the target has formed its
// scalar, SIMD, or packed-owner arithmetic. The other program region is C.
inline void bindNaturalExp(mlir::Operation &program, mlir::RewriterBase &b) {
  using namespace mlir;
  auto &region = program.getRegion(0);
  SmallVector<Operation *> exps;
  region.walk([&](Operation *op) {
    if (isNaturalExp(op))
      exps.push_back(op);
  });
  if (exps.empty())
    return;
  OpBuilder::InsertionGuard guard(b);
  auto impl = b.getStringAttr(expU10);
  b.setInsertionPointToStart(&region.front());
  OperationState decl(program.getLoc(), "mojo_row.runtime_source");
  decl.addAttribute("implementation",
                    FlatSymbolRefAttr::get(program.getContext(), expU10));
  b.create(decl);
  for (auto *op : exps) {
    auto ty = op->getResult(0).getType();
    auto elem = getElementTypeOrSelf(ty);
    Value x = op->getOperand(0);
    b.setInsertionPoint(op);
    if (!isa<math::ExpOp>(op)) {
      auto *pack = b.clone(*op);
      pack->setAttr("kind", b.getStringAttr("id"));
      x = pack->getResult(0);
    }
    auto loc = op->getLoc();
    if (!elem.isF32()) {
      Type wide = b.getF32Type();
      if (auto st = dyn_cast<ShapedType>(ty))
        wide = st.clone(b.getF32Type());
      x = b.create<arith::ExtFOp>(loc, wide, x);
    }
    OperationState call(loc, "mojo_row.exp_u10");
    call.addOperands(x);
    call.addTypes(x.getType());
    call.addAttribute("ci.implementation", impl);
    Value out = b.create(call)->getResult(0);
    if (!elem.isF32())
      out = b.create<arith::TruncFOp>(loc, ty, out);
    b.replaceOp(op, out);
  }
  // x86 VCVTNEPS2BF16 flushes subnormal lanes even with MXCSR.FTZ clear.
  // Reuse the preserving RNE conversion used for BF16 matrix epilogues.
  region.walk([&](arith::TruncFOp trunc) {
    auto *src = trunc.getIn().getDefiningOp();
    Type dst = trunc.getType();
    if (!src || src->getName().getStringRef() != "mojo_row.exp_u10" ||
        !getElementTypeOrSelf(dst).isBF16())
      return;
    auto *function = trunc->getParentOp();
    while (function->getParentRegion() != &region)
      function = function->getParentOp();
    b.modifyOpInPlace(function,
                      [&] { function->setAttr("uses_round_bf16", b.getBoolAttr(true)); });
    auto shape = dyn_cast<ShapedType>(dst);
    b.setInsertionPoint(trunc);
    OperationState round(trunc.getLoc(), "mojo_row.epilogue_round_bf16");
    round.addOperands(trunc.getIn());
    round.addTypes(dst);
    round.addAttribute("width", b.getI64IntegerAttr(shape ? shape.getNumElements() : 1));
    b.replaceOp(trunc, b.create(round)->getResult(0));
  });
}

inline mlir::LogicalResult verifyNaturalExp(mlir::Region &kernel) {
  using namespace mlir;
  bool declared = llvm::any_of(kernel.front(), [](Operation &op) {
    auto sym = op.getAttrOfType<FlatSymbolRefAttr>("implementation");
    return op.getName().getStringRef() == "mojo_row.runtime_source" && sym &&
           sym.getValue() == expU10;
  });
  return success(!kernel.walk([&](Operation *op) {
    if (isNaturalExp(op)) {
      op->emitError("natural exponential requires its accuracy implementation");
      return WalkResult::interrupt();
    }
    if (op->getName().getStringRef() == "mojo_row.exp_u10") {
      auto impl = op->getAttrOfType<StringAttr>("ci.implementation");
      if (!declared || !impl || impl.getValue() != expU10) {
        op->emitError("exp_u10 requires its bound runtime source");
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  }).wasInterrupted());
}
} // namespace CI_UNIT_NAMESPACE
