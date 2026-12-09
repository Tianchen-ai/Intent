#include "intentdsl/levels/algorithm/kir/ir/NativeDot.h"
#include "intentdsl/levels/execution/block/ir/ScaleDispatch.h"
#include "intentdsl/levels/execution/block/ir/Dialect.h"
#include "intentdsl/levels/execution/block/Enums.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/Storage.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"
namespace intentdsl::block {
using namespace mlir;
namespace {
bool packedFp4(Operation &dot) {
  auto *spec = kir::quantFormatSpec(dot);
  return spec && spec->roleLayout == kir::QuantRoleLayout::BlockScaledPair &&
         spec->valueCode == kir::QuantValueCode::Fp4E2M1 &&
         spec->scaleCode == kir::QuantScaleCode::E8M0 &&
         spec->packFactor == 2 && spec->blockElements == 32;
}
DenseI64ArrayAttr adjacentScaleGroups(MatrixAccess &p, int64_t span) {
  SmallVector<int64_t> slots;
  for (unsigned pos : {0u, 2u}) {
    Value view = p.dot.getOperand(pos);
    int axis = pos == 0 ? 1 : 0;
    if (p.rank(view) == 3 && (__int128)p.stride(view, axis) ==
                                 (__int128)span * p.stride(view, axis + 1))
      slots.push_back(p.slot(view));
  }
  return Builder(p.fn.getContext()).getDenseI64ArrayAttr(slots);
}
iblock::MatrixScaleMode scaleMode(Operation &dot, const MatrixTarget &caps) {
  auto lhs = getElementTypeOrSelf(dot.getOperand(0));
  if (kir::requiresSourceDot(&dot, lhs))
    return iblock::MatrixScaleMode::IEEE;
  return caps.nativeScaledDot &&
                 (caps.mixedScaledDot ||
                  lhs == getElementTypeOrSelf(dot.getOperand(2)))
             ? iblock::MatrixScaleMode::Native
             : iblock::MatrixScaleMode::Bf16;
}
LogicalResult panelLayout(MatrixAccess &p, const MatrixTarget &caps,
                          bool install) {
  auto kind = p.dot.getName().stripDialect();
  if (kind == "contract") {
    for (bool left : {true, false}) {
      auto view = p.dot.getOperand(left ? 0 : 1);
      auto rank = p.rank(view),
           batch = p.axis(left ? "lhs_batch" : "rhs_batch"),
           inner = p.axis(left ? "lhs_k" : "rhs_k");
      DenseI64ArrayAttr axes;
      if (!(left && p.offsets()) && (rank == 2 || rank == 3) &&
          (batch == -1 || batch == 0))
        axes = Builder(p.fn.getContext())
                   .getDenseI64ArrayAttr(
                       {batch, inner, p.freeAxis(view, inner, batch)});
      auto key = left ? "block.left_panel_axes" : "block.right_panel_axes";
      if (install && axes)
        p.dot.setAttr(key, axes);
      if (p.dot.getAttr(key) != axes)
        return p.dot.emitError("invalid dense panel projection");
    }
  }
  bool packed = kind == "quant_contract" && packedFp4(p.dot);
  if (!packed && kind != "scaled_contract")
    return success();
  Builder b(p.fn.getContext());
  auto bind = [&](StringRef key, Attribute val) {
    if (install && val)
      p.dot.setAttr(key, val);
    return p.dot.getAttr(key) == val;
  };
  auto flat =
      adjacentScaleGroups(p, packed ? kir::quantFormatSpec(p.dot)->recordBytes
                                    : kir::MX8Block{}.group);
  if (!bind("block.flat_groups", flat))
    return p.dot.emitError("inconsistent scale group strides");
  if (!packed)
    return success();
  auto group = kir::quantFormatSpec(p.dot)->blockElements;
  auto k = p.shape[2], groups = k / group;
  bool tiled = p.tile[2] >= group && p.tile[2] % group == 0 && k > 0 &&
               k % p.tile[2] == 0 && groups <= 256 &&
               llvm::isPowerOf2_64(groups);
  if (caps.scaledAccess == MatrixTarget::ScaledAccess::CompleteArrays)
    tiled &= flat.size() == 2 && p.shape[0] > 0 && p.shape[1] > 0 &&
             p.shape[0] % p.tile[0] == 0 && p.shape[1] % p.tile[1] == 0;
  if (!bind("block.packed_scale_interval",
            tiled ? b.getDenseI64ArrayAttr({2, 252}) : DenseI64ArrayAttr{}) ||
      !bind("block.packed_native_dot",
            tiled && caps.nativeScaledDot ? b.getUnitAttr() : UnitAttr{}))
    return p.dot.emitError("invalid packed matrix tile dispatch");
  return success();
}
} // namespace
LogicalResult planMatrixPanels(func::FuncOp fn, const MatrixTarget &caps) {
  if (caps.scaledAccess == MatrixTarget::ScaledAccess::None)
    return success();
  MatrixAccess p(fn);
  if (failed(panelLayout(p, caps, true)))
    return failure();
  if (p.dot.getName().stripDialect() != "scaled_contract")
    return success();
  OpBuilder b(&p.dot);
  b.create<iblock::ScaleSelect>(
      p.dot.getLoc(), p.dot.getOperand(1), kir::RightScale(p.dot).view,
      b.getDenseI64ArrayAttr({87, 163}),
      b.getI32IntegerAttr(static_cast<int32_t>(scaleMode(p.dot, caps))));
  return success();
}
LogicalResult verifyScaleDispatch(func::FuncOp fn,
                                  const compilerinfra::TargetProfile &p,
                                  StringRef ns) {
  auto *caps = p.services.get<MatrixTarget>();
  bool enabled = caps && caps->scaledAccess != MatrixTarget::ScaledAccess::None;
  bool scaled =
      enabled && fn.walk([](Operation *o) {
                     return o->getName().stripDialect() == "scaled_contract"
                                ? WalkResult::interrupt()
                                : WalkResult::advance();
                   }).wasInterrupted();
  auto check = [&](Operation &s) -> LogicalResult {
    auto *dot = s.getNextNode();
    Builder b(fn.getContext());
    auto dispatch = dyn_cast<iblock::ScaleSelect>(s);
    if (!dispatch || !dot ||
        dot->getName().stripDialect() != "scaled_contract" ||
        s.getOperand(0) != dot->getOperand(1) ||
        s.getOperand(1) != kir::RightScale(*dot).view ||
        s.getAttr("interval") != b.getDenseI64ArrayAttr({87, 163}) ||
        dispatch.getOnMatch() != static_cast<uint32_t>(scaleMode(*dot, *caps)))
      return s.emitError("invalid E8M0 dispatch");
    return success();
  };
  if (failed(scaled ? verifyTiledMatrix(fn, p, ns, check)
                    : verifyTiledMatrix(fn, p, ns)))
    return failure();
  if (!enabled)
    return success();
  MatrixAccess a(fn);
  return panelLayout(a, *caps, false);
}
} // namespace intentdsl::block
