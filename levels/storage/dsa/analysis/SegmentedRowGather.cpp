#include "intentdsl/levels/storage/dsa/ir/Owners.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"

using namespace mlir;

namespace intentdsl::dsa {
namespace {
bool isSupportedPureScalarOp(Operation &op) {
  if (llvm::any_of(op.getResultTypes(),
                   [](Type t) { return isa<ShapedType>(t); }))
    return false;
  if (auto iff = dyn_cast<scf::IfOp>(op)) {
    for (Region &reg : iff->getRegions())
      for (Block &blk : reg)
        for (Operation &sub : blk.without_terminator())
          if (!isSupportedPureScalarOp(sub))
            return false;
    return true;
  }
  StringRef n = op.getName().getStringRef();
  return n == "arith.constant" || n == "memref.dim" ||
         n == "arith.index_cast" || n == "arith.index_castui" ||
         n == "arith.extsi" || n == "arith.extui" || n == "arith.trunci" ||
         n == "arith.sitofp" || n == "arith.uitofp" || n == "arith.fptosi" ||
         n == "arith.fptoui" || n == "arith.extf" || n == "arith.truncf" ||
         n == "arith.maxnumf" || n == "arith.minnumf" || n == "math.sqrt" ||
         n == "math.exp" || n == "math.exp2" || n == "math.log" ||
         n == "math.absf" || n == "math.floor" || n == "arith.addi" ||
         n == "arith.subi" || n == "arith.muli" || n == "arith.divsi" ||
         n == "arith.divui" || n == "arith.floordivsi" || n == "arith.remsi" ||
         n == "arith.remui" || n == "arith.minsi" || n == "arith.maxsi" ||
         n == "arith.minui" || n == "arith.maxui" || n == "arith.andi" ||
         n == "arith.ori" || n == "arith.xori" || n == "arith.shli" ||
         n == "arith.shrsi" || n == "arith.shrui" || n == "arith.addf" ||
         n == "arith.subf" || n == "arith.mulf" || n == "arith.divf" ||
         n == "arith.negf" || n == "arith.cmpi" || n == "arith.cmpf" ||
         n == "arith.select";
}
} // namespace

std::optional<SegmentedRowGather>
segmentedRowGather(func::FuncOp fn, const compilerinfra::TargetProfile &p) {
  auto caps = p.services.get<LocalSupply>();
  if (!caps || !caps->asynchronous || caps->alignment <= 0)
    return {};
  auto &space = fn.front().front();
  if (space.getName().getStringRef() != "block.owner_space" ||
      space.getNumOperands() != 1)
    return {};
  auto axes = space.getAttrOfType<DenseI64ArrayAttr>("axes");
  if (!axes || axes.asArrayRef() != ArrayRef<int64_t>{0})
    return {};
  auto &body = space.getRegion(0).front();
  if (body.getNumArguments() != 1)
    return {};
  Value owner = body.getArgument(0);
  Value dst = space.getOperand(0);
  auto dstTy = dyn_cast<MemRefType>(dst.getType());
  if (!dstTy || dstTy.getRank() != 2 || !dstTy.getElementType().isF32())
    return {};

  scf::ForOp fold;
  Operation *writeOp = nullptr;
  for (Operation &op : body.without_terminator()) {
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (fold)
        return {};
      fold = loop;
    } else if (op.getName().getStringRef() == "block.slice_write") {
      if (writeOp)
        return {};
      writeOp = &op;
    }
  }
  if (!fold || !writeOp || fold.getNumResults() != 1 ||
      !matchPattern(fold.getStep(), m_One()))
    return {};
  auto foldTy = dyn_cast<RankedTensorType>(fold.getResult(0).getType());
  if (!foldTy || foldTy.getRank() != 1 || !foldTy.getElementType().isF32())
    return {};

  Operation *zeroSplat = fold.getInitArgs()[0].getDefiningOp();
  if (!zeroSplat || zeroSplat->getName().getStringRef() != "block.lane_splat" ||
      zeroSplat->getNumOperands() != 2 || zeroSplat->getOperand(1) != dst ||
      zeroSplat->getAttrOfType<IntegerAttr>("axis") !=
          IntegerAttr::get(IntegerType::get(fn.getContext(), 64), 1))
    return {};
  llvm::APFloat initVal(0.0f);
  if (!matchPattern(zeroSplat->getOperand(0), m_ConstantFloat(&initVal)) ||
      !initVal.isZero() || initVal.isNegative())
    return {};

  auto loCast = fold.getLowerBound().getDefiningOp<arith::IndexCastOp>();
  auto hiCast = fold.getUpperBound().getDefiningOp<arith::IndexCastOp>();
  auto loLoad = loCast ? loCast.getIn().getDefiningOp<memref::LoadOp>()
                       : memref::LoadOp{};
  auto hiLoad = hiCast ? hiCast.getIn().getDefiningOp<memref::LoadOp>()
                       : memref::LoadOp{};
  if (!loLoad || !hiLoad || !loLoad.getType().isInteger(32) ||
      !hiLoad.getType().isInteger(32) || loLoad.getIndices().size() != 1 ||
      hiLoad.getIndices().size() != 1 || loLoad.getIndices()[0] != owner ||
      loLoad.getMemref() != hiLoad.getMemref())
    return {};
  auto plusOne = hiLoad.getIndices()[0].getDefiningOp<arith::AddIOp>();
  if (!plusOne || !((plusOne.getLhs() == owner &&
                     matchPattern(plusOne.getRhs(), m_One())) ||
                    (plusOne.getRhs() == owner &&
                     matchPattern(plusOne.getLhs(), m_One()))))
    return {};

  memref::LoadOp idxLoad;
  Operation *sliceRead = nullptr;
  arith::AddFOp addOp;
  for (Operation &op : fold.getBody()->without_terminator()) {
    if (auto ld = dyn_cast<memref::LoadOp>(op)) {
      if (idxLoad)
        return {};
      idxLoad = ld;
    } else if (op.getName().getStringRef() == "block.slice_read") {
      if (sliceRead)
        return {};
      sliceRead = &op;
    } else if (auto af = dyn_cast<arith::AddFOp>(op)) {
      if (addOp)
        return {};
      addOp = af;
    } else if (!isa<arith::IndexCastOp>(op)) {
      return {};
    }
  }
  if (!idxLoad || !sliceRead || !addOp || !idxLoad.getType().isInteger(32) ||
      idxLoad.getIndices().size() != 1 ||
      idxLoad.getIndices()[0] != fold.getInductionVar() ||
      sliceRead->getNumOperands() != 2 ||
      sliceRead->getAttrOfType<IntegerAttr>("axis") !=
          IntegerAttr::get(IntegerType::get(fn.getContext(), 64), 1))
    return {};
  auto idxCast = sliceRead->getOperand(1).getDefiningOp<arith::IndexCastOp>();
  if (!idxCast || idxCast.getIn() != idxLoad.getResult())
    return {};
  Value carry = fold.getRegionIterArgs()[0];
  Value rowVec = sliceRead->getResult(0);
  if (!((addOp.getLhs() == carry && addOp.getRhs() == rowVec) ||
        (addOp.getRhs() == carry && addOp.getLhs() == rowVec)))
    return {};
  auto yieldOp = dyn_cast<scf::YieldOp>(fold.getBody()->getTerminator());
  if (!yieldOp || yieldOp.getNumOperands() != 1 ||
      yieldOp.getOperand(0) != addOp.getResult())
    return {};

  if (writeOp->getNumOperands() != 3 || writeOp->getOperand(1) != dst ||
      writeOp->getOperand(2) != owner ||
      writeOp->getAttrOfType<IntegerAttr>("axis") !=
          IntegerAttr::get(IntegerType::get(fn.getContext(), 64), 1))
    return {};
  Value written = writeOp->getOperand(0);
  Operation *scaleMul = nullptr;
  Operation *scaleSplat = nullptr;
  Value rowScale;
  if (written != fold.getResult(0)) {
    auto mulf = written.getDefiningOp<arith::MulFOp>();
    if (!mulf || !fold.getResult(0).hasOneUse())
      return {};
    Value other = mulf.getLhs() == fold.getResult(0)
                      ? mulf.getRhs()
                      : (mulf.getRhs() == fold.getResult(0) ? mulf.getLhs()
                                                            : Value{});
    if (!other)
      return {};
    scaleSplat = other.getDefiningOp();
    if (!scaleSplat ||
        scaleSplat->getName().getStringRef() != "block.lane_splat" ||
        scaleSplat->getNumOperands() != 2 ||
        scaleSplat->getOperand(1) != dst ||
        scaleSplat->getAttrOfType<IntegerAttr>("axis") !=
            IntegerAttr::get(IntegerType::get(fn.getContext(), 64), 1) ||
        !scaleSplat->getOperand(0).getType().isF32())
      return {};
    scaleMul = mulf.getOperation();
    rowScale = scaleSplat->getOperand(0);
  } else if (!fold.getResult(0).hasOneUse()) {
    return {};
  }

  for (Operation &op : body.without_terminator()) {
    if (&op == loLoad.getOperation() || &op == hiLoad.getOperation() ||
        &op == zeroSplat || &op == fold.getOperation() || &op == scaleSplat ||
        &op == scaleMul || &op == writeOp)
      continue;
    if (!isSupportedPureScalarOp(op))
      return {};
  }

  Value source = sliceRead->getOperand(0);
  Value indices = idxLoad.getMemref();
  Value offsets = loLoad.getMemref();
  auto srcTy = dyn_cast<MemRefType>(source.getType());
  auto idxTy = dyn_cast<MemRefType>(indices.getType());
  auto offTy = dyn_cast<MemRefType>(offsets.getType());
  if (!srcTy || srcTy.getRank() != 2 || !srcTy.getElementType().isF32() ||
      !idxTy || idxTy.getRank() != 1 || !idxTy.getElementType().isInteger(32) ||
      !offTy || offTy.getRank() != 1 || !offTy.getElementType().isInteger(32))
    return {};
  if (!llvm::all_of(ArrayRef<Value>{source, indices, offsets, dst},
                    [&](Value v) {
                      auto arg = dyn_cast<BlockArgument>(v);
                      return arg && arg.getOwner() == &fn.front();
                    }))
    return {};

  auto attr = [&](Value v, StringRef name) {
    return fn.getArgAttr(mlir::cast<BlockArgument>(v).getArgNumber(), name);
  };
  auto shape = [&](Value v) {
    return mlir::cast<DenseI64ArrayAttr>(attr(v, "block.shape")).asArrayRef();
  };
  auto strides = [&](Value v) {
    return mlir::cast<DenseI64ArrayAttr>(attr(v, "block.strides")).asArrayRef();
  };
  auto knownGroup = [&](Value v) {
    auto g = dyn_cast_or_null<IntegerAttr>(attr(v, "block.alias_group"));
    return g && g.getInt() >= 0;
  };
  if (!knownGroup(dst) || !knownGroup(source) || !knownGroup(indices) ||
      !knownGroup(offsets))
    return {};
  Attribute dstGroup = attr(dst, "block.alias_group");
  if (dstGroup == attr(source, "block.alias_group") ||
      dstGroup == attr(indices, "block.alias_group") ||
      dstGroup == attr(offsets, "block.alias_group"))
    return {};

  int64_t rows = shape(dst)[0], width = shape(dst)[1];
  int64_t vocabRows = shape(source)[0], totalIndices = shape(indices)[0];
  if (rows < 0 || width <= 0 || vocabRows <= 0 || totalIndices < 0 ||
      shape(source)[1] != width || shape(offsets)[0] < rows + 1 ||
      strides(indices) != ArrayRef<int64_t>{1} ||
      strides(offsets) != ArrayRef<int64_t>{1} ||
      strides(source)[1] != 1 || strides(source)[0] < width ||
      strides(dst)[1] != 1 || strides(dst)[0] < width)
    return {};

  int64_t avail = std::min(caps->capacity, caps->budget);
  int64_t align = std::max<int64_t>(128, caps->alignment);
  int64_t pitch = llvm::alignTo(width, 64);
  int64_t offChunk = 256;
  bool contiguousOut = (strides(dst)[0] == width) && (width % 64 == 0);

  for (int64_t gb : {int64_t(64), int64_t(32), int64_t(16), int64_t(8),
                     int64_t(4)}) {
    int64_t ob = contiguousOut ? gb : 1;
    int64_t outRowStride = ob > 1 ? width : pitch;
    for (int64_t ic : {int64_t(8192), int64_t(2048), int64_t(512)}) {
      int64_t nramBytes =
          llvm::alignTo((offChunk + 1) * 4, align) +
          llvm::alignTo(ic * 4, align) + llvm::alignTo(gb * 4, align) +
          llvm::alignTo(pitch * 4, align) +
          llvm::alignTo(2 * gb * pitch * 4, align) +
          llvm::alignTo(ob * outRowStride * 4, align);
      if (nramBytes <= avail) {
        SegmentedRowGather res;
        res.source = source;
        res.indices = indices;
        res.offsets = offsets;
        res.destination = dst;
        res.fold = fold;
        res.loLoad = loLoad.getOperation();
        res.hiLoad = hiLoad.getOperation();
        res.writeOp = writeOp;
        res.zeroSplat = zeroSplat;
        res.scaleSplat = scaleSplat;
        res.scaleMul = scaleMul;
        res.rowScale = rowScale;
        res.rows = rows;
        res.width = width;
        res.pitch = pitch;
        res.totalIndices = totalIndices;
        res.offChunk = offChunk;
        res.idxCap = ic;
        res.gatherBatch = gb;
        res.outBatch = ob;
        return res;
      }
    }
  }
  return {};
}
} // namespace intentdsl::dsa
