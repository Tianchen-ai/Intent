#include "intentdsl/levels/execution/block/ir/TileContracts.h"
#include "intentdsl/levels/algorithm/kir/ir/StorageLayout.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
namespace intentdsl::block {
using namespace mlir;
using namespace compilerinfra;
bool validMomentTuple(Type t, ArrayRef<int64_t> expectedRow) {
  auto tuple = dyn_cast<TupleType>(t);
  if (!tuple || tuple.size() != 3)
    return false;
  auto c = dyn_cast<RankedTensorType>(tuple.getType(0));
  auto m1 = dyn_cast<RankedTensorType>(tuple.getType(1));
  auto m2 = dyn_cast<RankedTensorType>(tuple.getType(2));
  if (!c || !m1 || !m2 || c.getRank() != 1 || m1.getRank() != 1 ||
      m2.getRank() != 1 || !c.getElementType().isInteger(32) ||
      !m1.getElementType().isF32() || !m2.getElementType().isF32() ||
      c.getShape() != m1.getShape() || m1 != m2)
    return false;
  return expectedRow.empty() || c.getShape() == expectedRow;
}

bool validReducedShape(RankedTensorType input, int64_t axis, Type resultType) {
  if (getElementTypeOrSelf(resultType) != input.getElementType())
    return false;
  if (axis == -1)
    return !isa<ShapedType>(resultType);
  if (axis < 0 || axis >= input.getRank())
    return false;
  SmallVector<int64_t> dims(input.getShape());
  dims.erase(dims.begin() + axis);
  if (dims.empty())
    return !isa<ShapedType>(resultType);
  auto out = dyn_cast<RankedTensorType>(resultType);
  return out && out.getShape() == ArrayRef<int64_t>(dims);
}

bool validCollectiveElement(Type elem) {
  return elem.isInteger(1) || elem.isInteger(32) || elem.isInteger(64) ||
         elem.isF16() || elem.isBF16() || elem.isF32();
}

LogicalResult MatrixOperands::verify(Operation *o) const {
  if (!isMemoryEffectFree(o) || o->getNumResults() != 1)
    return failure();
  bool scaled = o->getName().stripDialect() == "scaled_mma";
  if (scaled ? (o->getNumOperands() != 5)
             : (o->getNumOperands() != 2 && o->getNumOperands() != 3))
    return failure();
  auto trAttr =
      scaled ? BoolAttr() : o->getAttrOfType<BoolAttr>("transpose_rhs");
  if (!scaled && !trAttr)
    return failure();
  auto aTy = dyn_cast<RankedTensorType>(o->getOperand(0).getType());
  auto bTy =
      dyn_cast<RankedTensorType>(o->getOperand(scaled ? 2 : 1).getType());
  auto resTy = dyn_cast<RankedTensorType>(o->getResult(0).getType());
  if (!aTy || !bTy || !resTy)
    return failure();
  auto x = aTy.getShape(), y = bTy.getShape(), z = resTy.getShape();
  bool transpose = !scaled && trAttr.getValue();
  if (x.size() != 2 || y.size() != 2 || z.size() != 2 ||
      ShapedType::isDynamic(x[0]) || ShapedType::isDynamic(x[1]) ||
      ShapedType::isDynamic(z[1]) || x[1] != y[transpose ? 1 : 0] ||
      x[0] != z[0] || y[transpose ? 0 : 1] != z[1])
    return failure();
  auto e = aTy.getElementType(), accum = resTy.getElementType();
  if ((!scaled || !mixedMX) && e != bTy.getElementType())
    return failure();
  if (!(scaled ? accum.isF32()
               : (e.isInteger(8) ? accum.isInteger(32) : accum.isF32())))
    return failure();
  if (!scaled)
    return success(
        x[0] >= minDotExtent && x[1] >= minDotExtent && z[1] >= minDotExtent &&
        (e.isInteger(8) || e.isF16() || e.isBF16() || e.isF32() ||
         isa<Float8E4M3FNType, Float8E5M2Type>(e)) &&
        (o->getNumOperands() == 2 || o->getOperand(2).getType() == resTy));
  auto lsTy = dyn_cast<RankedTensorType>(o->getOperand(1).getType());
  auto rsTy = dyn_cast<RankedTensorType>(o->getOperand(3).getType());
  if (!lsTy || !rsTy)
    return failure();
  auto fmtAttr = o->getAttrOfType<StringAttr>("format");
  bool isFp4 = fmtAttr && fmtAttr.getValue() == "e2m1";
  auto g = intentdsl::kir::MX8Block::group;
  if (x[1] <= 0 || (isFp4 && x[1] > INT64_MAX / 2))
    return failure();
  int64_t kElems = isFp4 ? x[1] * 2 : x[1];
  auto validInput = [&](Type elem) {
    return isFp4 ? elem.isInteger(8)
                 : isa<Float8E4M3FNType, Float8E5M2Type>(elem);
  };
  SmallVector<int64_t, 2> rightScale{kElems / g, z[1]};
  if (transposedRightScale)
    std::swap(rightScale[0], rightScale[1]);
  return success(validInput(e) && validInput(bTy.getElementType()) &&
                 (!fmtAttr || isFp4 || fmtAttr.getValue() == "e4m3") &&
                 kElems > 0 && kElems % g == 0 &&
                 o->getOperand(4).getType() == resTy &&
                 lsTy.getElementType().isInteger(8) &&
                 rsTy.getElementType().isInteger(8) &&
                 lsTy.getShape() == ArrayRef<int64_t>{x[0], kElems / g} &&
                 rsTy.getShape() == ArrayRef<int64_t>(rightScale));
}
TypedContract matrixTileContract(bool scaled) {
  TypedContract tc;
  tc.effects = EffectMask::None;
  tc.shape.minResults = tc.shape.maxResults = 1;
  if (!scaled) {
    tc.shape.minOperands = 2;
    tc.shape.maxOperands = 3;
    tc.shape.operandRanks = {2, 2};
    tc.shape.resultRanks = {2};
    tc.operandTypes = {ScalarTypeKind::I8,       ScalarTypeKind::I32,
                       ScalarTypeKind::F8E4M3FN, ScalarTypeKind::F8E5M2,
                       ScalarTypeKind::F16,      ScalarTypeKind::BF16,
                       ScalarTypeKind::F32};
    tc.resultTypes = {ScalarTypeKind::I32, ScalarTypeKind::F32};
    tc.accumulatorTypes = {ScalarTypeKind::I32, ScalarTypeKind::F32};
  } else {
    tc.shape.minOperands = 5;
    tc.shape.maxOperands = 5;
    tc.shape.operandRanks = {2, 2, 2, 2, 2};
    tc.shape.resultRanks = {2};
    tc.operandTypes = {ScalarTypeKind::F8E4M3FN, ScalarTypeKind::F8E5M2,
                       ScalarTypeKind::I8, ScalarTypeKind::F32};
    tc.resultTypes = {ScalarTypeKind::F32};
    tc.accumulatorTypes = {ScalarTypeKind::F32};
  }
  return tc;
}
} // namespace intentdsl::block
