#include "intentdsl/exits/triton/ir/Dialect.h"
#include "TileShape.h"
#include "compilerinfra/Assembly.h"
#include "compilerinfra/Contract.h"
#include "compilerinfra/Proofs.h"
#include "Dialect.cpp.inc"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/MathExtras.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "Ops.cpp.inc"
#include "intentdsl/levels/execution/block/ir/ConvertRegisterTile.h"
#define GET_OP_CLASSES
#include "intentdsl/levels/execution/block/Ops.h.inc"

namespace {
using namespace mlir;

struct TritonDotContractModel
    : public compilerinfra::ContractOpInterface::ExternalModel<
          TritonDotContractModel, intentdsl::itsrc::TileDot> {
  Type getAccumulatorType(Operation *op) const {
    return getElementTypeOrSelf(op->getResult(0).getType());
  }
  LogicalResult verifyShapeAndTypes(Operation *op) const {
    if (op->getNumResults() != 1 ||
        (op->getNumOperands() != 2 && op->getNumOperands() != 3))
      return failure();
    auto trAttr = op->getAttrOfType<BoolAttr>("transpose_rhs");
    if (!trAttr)
      return failure();
    auto l = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    auto r = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
    auto m = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!l || !r || !m || l.getRank() != 2 || r.getRank() != 2 ||
        m.getRank() != 2 || !l.hasStaticShape() || !r.hasStaticShape() ||
        !m.hasStaticShape())
      return failure();
    bool tr = trAttr.getValue();
    return success(l.getDimSize(1) == r.getDimSize(tr ? 1 : 0) &&
                   m.getDimSize(0) == l.getDimSize(0) &&
                   m.getDimSize(1) == r.getDimSize(tr ? 0 : 1));
  }
};

struct TritonScaledMMAContractModel
    : public compilerinfra::ContractOpInterface::ExternalModel<
          TritonScaledMMAContractModel, intentdsl::itsrc::ScaledMMA> {
  Type getAccumulatorType(Operation *op) const {
    return getElementTypeOrSelf(op->getResult(0).getType());
  }
  LogicalResult verifyShapeAndTypes(Operation *op) const {
    if (op->getNumResults() != 1 || op->getNumOperands() != 5)
      return failure();
    auto l = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    auto ls = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
    auto r = dyn_cast<RankedTensorType>(op->getOperand(2).getType());
    auto rs = dyn_cast<RankedTensorType>(op->getOperand(3).getType());
    auto m = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!l || !ls || !r || !rs || !m || l.getRank() != 2 || ls.getRank() != 2 ||
        r.getRank() != 2 || rs.getRank() != 2 || m.getRank() != 2 ||
        !l.hasStaticShape() || !ls.hasStaticShape() || !r.hasStaticShape() ||
        !rs.hasStaticShape() || !m.hasStaticShape() ||
        op->getOperand(4).getType() != m)
      return failure();
    auto fmtAttr = op->getAttrOfType<StringAttr>("format");
    int64_t kElems = (fmtAttr && fmtAttr.getValue() == "e2m1")
                         ? l.getDimSize(1) * 2
                         : l.getDimSize(1);
    return success(kElems > 0 && kElems % 32 == 0 &&
                   l.getDimSize(1) == r.getDimSize(0) &&
                   m.getDimSize(0) == l.getDimSize(0) &&
                   m.getDimSize(1) == r.getDimSize(1) &&
                   ls.getDimSize(0) == l.getDimSize(0) &&
                   ls.getDimSize(1) == kElems / 32 &&
                   rs.getDimSize(0) == r.getDimSize(1) &&
                   rs.getDimSize(1) == kElems / 32);
  }
};

template <typename ConcreteOp>
struct TritonPureContractModel
    : public compilerinfra::ContractOpInterface::ExternalModel<
          TritonPureContractModel<ConcreteOp>, ConcreteOp> {};

template <typename ConcreteOp, bool RequireReassoc>
struct TritonAtomicContractModel
    : public compilerinfra::ContractOpInterface::ExternalModel<
          TritonAtomicContractModel<ConcreteOp, RequireReassoc>, ConcreteOp> {
  Type getAccumulatorType(Operation *op) const {
    return op->getNumOperands() >= 3
               ? getElementTypeOrSelf(op->getOperand(2).getType())
               : Type{};
  }
  arith::FastMathFlags getRequiredFastMath(Operation *op) const {
    if constexpr (!RequireReassoc)
      return arith::FastMathFlags::none;
    Type acc = getAccumulatorType(op);
    return (acc && isa<FloatType>(acc)) ? arith::FastMathFlags::reassoc
                                        : arith::FastMathFlags::none;
  }
};

struct TritonLibraryGemmContractModel
    : public compilerinfra::ContractOpInterface::ExternalModel<
          TritonLibraryGemmContractModel, intentdsl::itsrc::LibraryGemm> {
  Type getAccumulatorType(Operation *op) const {
    return Float32Type::get(op->getContext());
  }
  LogicalResult verifyShapeAndTypes(Operation *op) const {
    if (op->getNumResults() != 0 || op->getNumOperands() != 3)
      return failure();
    auto a = dyn_cast<MemRefType>(op->getOperand(0).getType());
    auto b = dyn_cast<MemRefType>(op->getOperand(1).getType());
    auto c = dyn_cast<MemRefType>(op->getOperand(2).getType());
    if (!a || !b || !c || a.getRank() != 2 || b.getRank() != 2 ||
        c.getRank() != 2)
      return failure();
    Type el = a.getElementType();
    return success((el.isF16() || el.isBF16() || el.isF32()) &&
                   b.getElementType() == el && c.getElementType() == el);
  }
};

struct TritonTilePidRangeModel
    : public InferIntRangeInterface::ExternalModel<TritonTilePidRangeModel,
                                                   intentdsl::itsrc::TilePid> {
  void inferResultRanges(Operation *op, ArrayRef<ConstantIntRanges> argRanges,
                         SetIntRangeFn setResultRanges) const {
    intrange::detail::defaultInferResultRangesFromOptional(
        cast<InferIntRangeInterface>(op), argRanges, setResultRanges);
  }
  void inferResultRangesFromOptional(Operation *op,
                                     ArrayRef<IntegerValueRange>,
                                     SetIntLatticeFn setResultRanges) const {
    int64_t hi = INT32_MAX;
    auto axisAttr = op->getAttrOfType<IntegerAttr>("axis");
    if (auto *prog = op->getParentOp();
        prog && axisAttr &&
        prog->getName().getStringRef() == "triton_src.tile_program") {
      int64_t ax = axisAttr.getInt();
      auto mode = prog->getAttrOfType<StringAttr>("calling_convention");
      if (mode && mode.getValue() == "matrix") {
        auto dims = prog->getAttrOfType<DenseI64ArrayAttr>("block.extents");
        auto tile = prog->getAttrOfType<DenseI64ArrayAttr>("block.output_tile");
        if (dims && dims.size() == 4 && tile && tile.size() == 3) {
          if (ax == 0 && tile[0] > 0)
            hi = std::max<int64_t>(0, llvm::divideCeil(dims[0], tile[0]) - 1);
          else if (ax == 1 && tile[1] > 0)
            hi = std::max<int64_t>(0, llvm::divideCeil(dims[1], tile[1]) - 1);
          else if (ax == 2)
            hi = std::max<int64_t>(0, dims[3] - 1);
        }
      } else if (mode && mode.getValue() == "split_dequant") {
        auto ext = prog->getAttrOfType<DenseI64ArrayAttr>("block.dequant_extents");
        auto tile = prog->getAttrOfType<DenseI64ArrayAttr>("block.dequant_tile");
        if (ext && ext.size() == 2 && tile && tile.size() == 2 &&
            tile[0] > 0 && tile[1] > 0) {
          if (tile[1] == 1) {
            if (ax == 0)
              hi = std::max<int64_t>(0, llvm::divideCeil(ext[0] * ext[1], tile[0]) - 1);
          } else if (ax == 0 || ax == 1) {
            hi = std::max<int64_t>(0, llvm::divideCeil(ext[ax], tile[ax]) - 1);
          }
        }
      } else if (mode && mode.getValue() == "column_partials") {
        auto tile = prog->getAttrOfType<DenseI64ArrayAttr>("block.column_fold");
        if (tile && tile.size() == 4 && tile[2] > 0 && tile[3] > 0) {
          if (ax == 0)
            hi = tile[1] / tile[3] - 1;
          else if (ax == 1)
            hi = tile[0] / tile[2] - 1;
        }
      } else if (mode && mode.getValue() == "owners" && ax == 0) {
        auto owners = prog->getAttrOfType<IntegerAttr>("block.owners");
        auto tile = prog->getAttrOfType<IntegerAttr>("block.owner_tile");
        if (owners && tile && tile.getInt() > 0)
          hi = std::max<int64_t>(
              0, llvm::divideCeil(owners.getInt(), tile.getInt()) - 1);
      } else if (mode && mode.getValue() == "owners" && ax == 1) {
        if (auto fs = prog->getAttrOfType<IntegerAttr>("block.fold_split");
            fs && fs.getInt() > 0)
          hi = std::max<int64_t>(0, fs.getInt() - 1);
      }
    }
    hi = std::min<int64_t>(hi, INT32_MAX);
    setResultRanges(op->getResult(0),
                    ConstantIntRanges::fromSigned(APInt(64, 0), APInt(64, hi)));
  }
};

struct TritonTileReadRangeModel
    : public InferIntRangeInterface::ExternalModel<
          TritonTileReadRangeModel, intentdsl::itsrc::TileRead> {
  void inferResultRanges(Operation *op, ArrayRef<ConstantIntRanges> argRanges,
                         SetIntRangeFn setResultRanges) const {
    intrange::detail::defaultInferResultRangesFromOptional(
        cast<InferIntRangeInterface>(op), argRanges, setResultRanges);
  }
  void inferResultRangesFromOptional(Operation *op,
                                     ArrayRef<IntegerValueRange>,
                                     SetIntLatticeFn setResultRanges) const {
    Value res = op->getResult(0);
    if (!isa<ShapedType>(res.getType())) {
      if (auto it = dyn_cast<IntegerType>(res.getType());
          it && it.getWidth() > 0)
        setResultRanges(res, ConstantIntRanges::maxRange(it.getWidth()));
    }
  }
};

std::optional<int64_t> resolveTritonViewExtent(Operation *ctxOp, Value view,
                                               int64_t dim) {
  if (!view || dim < 0)
    return std::nullopt;
  if (auto st = dyn_cast<ShapedType>(view.getType());
      st && dim < st.getRank() && !st.isDynamicDim(dim))
    return st.getDimSize(dim);
  if (auto barg = dyn_cast<BlockArgument>(view)) {
    if (auto fn = ctxOp->getParentOfType<func::FuncOp>();
        fn && barg.getOwner() == &fn.front()) {
      for (StringRef attrName : {"block.shape", "kir.shape"}) {
        if (auto sh =
                fn.getArgAttrOfType<DenseI64ArrayAttr>(barg.getArgNumber(),
                                                       attrName);
            sh && static_cast<size_t>(dim) < sh.size() && sh[dim] >= 0)
          return sh[dim];
      }
    }
  }
  return std::nullopt;
}

struct TritonOwnerSpaceIndexedRegionModel
    : public compilerinfra::IndexedRegionOpInterface::ExternalModel<
          TritonOwnerSpaceIndexedRegionModel,
          intentdsl::itsrc::OrderedOwnerSpace> {
  LogicalResult getRegionArgBounds(Operation *op, BlockArgument arg,
                                   compilerinfra::RegionIndexBounds &out) const {
    if (op->getNumRegions() != 1 || !op->getRegion(0).hasOneBlock() ||
        arg.getOwner() != &op->getRegion(0).front())
      return failure();
    unsigned idx = arg.getArgNumber();
    auto axes = op->getAttrOfType<DenseI64ArrayAttr>("axes");
    if (!axes || idx >= axes.size() || idx >= op->getNumOperands())
      return failure();
    auto ext = resolveTritonViewExtent(op, op->getOperand(idx), axes[idx]);
    if (!ext || *ext <= 0)
      return failure();
    int64_t step = 1;
    if (auto pair = op->getAttrOfType<IntegerAttr>("block.pair_axis")) {
      if (auto tile = op->getAttrOfType<IntegerAttr>("block.owner_tile");
          tile && pair.getInt() == static_cast<int64_t>(idx) &&
          tile.getInt() > 1) {
        auto owners = op->getAttrOfType<IntegerAttr>("block.owners");
        if (*ext < tile.getInt() || (*ext % tile.getInt()) != 0 || !owners ||
            owners.getInt() <= 0 || (owners.getInt() % tile.getInt()) != 0)
          return failure();
        step = tile.getInt();
      }
    }
    out = compilerinfra::RegionIndexBounds{};
    out.staticLower = 0;
    out.staticUpperExclusive = *ext;
    out.staticStep = step;
    return success();
  }
};

template <typename ConcreteOp, bool IsWrite>
struct TritonSliceTiledAccessModel
    : public compilerinfra::TiledAccessOpInterface::ExternalModel<
          TritonSliceTiledAccessModel<ConcreteOp, IsWrite>, ConcreteOp> {
  LogicalResult
  getAccessedAxes(Operation *op,
                  SmallVectorImpl<compilerinfra::AccessAxis> &axes) const {
    if (op->getNumOperands() < (IsWrite ? 2u : 1u))
      return failure();
    Value view = op->getOperand(IsWrite ? 1 : 0);
    Value vecVal = IsWrite ? op->getOperand(0) : op->getResult(0);
    auto mt = dyn_cast<MemRefType>(view.getType());
    auto vt = dyn_cast<RankedTensorType>(vecVal.getType());
    auto axisAttr = op->getAttrOfType<IntegerAttr>("axis");
    auto coords = op->getOperands().drop_front(IsWrite ? 2 : 1);
    if (!mt || !vt || vt.getRank() != 1 || !axisAttr)
      return failure();
    int64_t sliceAxis = axisAttr.getInt();
    if (sliceAxis < 0 || sliceAxis >= mt.getRank() ||
        coords.size() + 1 != static_cast<size_t>(mt.getRank()))
      return failure();

    Value pairArg;
    int64_t ownerTile = 1;
    if (auto space =
            dyn_cast_or_null<intentdsl::itsrc::OrderedOwnerSpace>(
                op->getParentOp())) {
      if (auto pair = space->getAttrOfType<IntegerAttr>("block.pair_axis")) {
        if (auto tile = space->getAttrOfType<IntegerAttr>("block.owner_tile");
            tile && tile.getInt() > 1 && space.getRegion().hasOneBlock()) {
          Block &bb = space.getRegion().front();
          if (pair.getInt() >= 0 &&
              static_cast<unsigned>(pair.getInt()) < bb.getNumArguments()) {
            pairArg = bb.getArgument(pair.getInt());
            ownerTile = tile.getInt();
          }
        }
      }
    }

    size_t coordPos = 0;
    for (int64_t d = 0; d < mt.getRank(); ++d) {
      compilerinfra::AccessAxis ax;
      ax.container = view;
      ax.containerDim = static_cast<unsigned>(d);
      ax.staticExtent = resolveTritonViewExtent(op, view, d);
      if (d == sliceAxis) {
        ax.entireAxisFromZero = true;
        int64_t width = !vt.isDynamicDim(0) ? vt.getDimSize(0)
                                            : ax.staticExtent.value_or(0);
        if (width <= 0)
          return failure();
        ax.tileSize = width;
        ax.step = 1;
      } else {
        Value c = coords[coordPos++];
        ax.coord = c;
        ax.tileSize = (pairArg && c == pairArg) ? ownerTile : 1;
        ax.step = 1;
      }
      axes.push_back(ax);
    }
    return success();
  }
};

template <typename ConcreteOp, bool IsWrite>
struct TritonDescTiledAccessModel
    : public compilerinfra::TiledAccessOpInterface::ExternalModel<
          TritonDescTiledAccessModel<ConcreteOp, IsWrite>, ConcreteOp> {
  LogicalResult
  getAccessedAxes(Operation *op,
                  SmallVectorImpl<compilerinfra::AccessAxis> &axes) const {
    auto vShape = op->getAttrOfType<DenseI64ArrayAttr>("view_shape");
    auto bShape = op->getAttrOfType<DenseI64ArrayAttr>("block_shape");
    unsigned head = IsWrite ? 2u : 1u;
    if (!vShape || !bShape || vShape.empty() ||
        vShape.size() != bShape.size() ||
        op->getNumOperands() != head + vShape.size())
      return failure();
    Value base = op->getOperand(0);
    if (auto md = base.getDefiningOp<intentdsl::itsrc::MakeDesc>())
      base = md.getBase();
    auto offsets = op->getOperands().drop_front(head);
    for (size_t d = 0; d < vShape.size(); ++d) {
      if (vShape[d] <= 0 || bShape[d] <= 0)
        return failure();
      compilerinfra::AccessAxis ax;
      ax.container = base;
      ax.containerDim = static_cast<unsigned>(d);
      ax.staticExtent = vShape[d];
      ax.coord = offsets[d];
      ax.tileSize = bShape[d];
      ax.step = 1;
      axes.push_back(ax);
    }
    return success();
  }
};

struct TritonTileAxisRangeModel
    : public InferIntRangeInterface::ExternalModel<TritonTileAxisRangeModel,
                                                   intentdsl::itsrc::TileAxis> {
  void inferResultRanges(Operation *op, ArrayRef<ConstantIntRanges> argRanges,
                         SetIntRangeFn setResultRanges) const {
    intrange::detail::defaultInferResultRangesFromOptional(
        cast<InferIntRangeInterface>(op), argRanges, setResultRanges);
  }
  void inferResultRangesFromOptional(Operation *op,
                                     ArrayRef<IntegerValueRange>,
                                     SetIntLatticeFn setResultRanges) const {
    auto rt = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    auto it = rt ? dyn_cast<IntegerType>(rt.getElementType()) : IntegerType{};
    if (!rt || rt.getRank() != 1 || rt.getDimSize(0) <= 0 || !it ||
        it.getWidth() == 0 || it.getWidth() > 64)
      return;
    unsigned bw = it.getWidth();
    APInt lo(bw, 0), hi(bw, static_cast<uint64_t>(rt.getDimSize(0) - 1));
    setResultRanges(op->getResult(0),
                    ConstantIntRanges::fromSigned(lo, hi).intersection(
                        ConstantIntRanges::fromUnsigned(lo, hi)));
  }
};

struct TritonTileAddressModel
    : public compilerinfra::AddressOpInterface::ExternalModel<
          TritonTileAddressModel, intentdsl::itsrc::TileAddr> {
  LogicalResult
  getLinearAddress(Operation *op,
                   compilerinfra::LinearAddressDescriptor &out) const {
    auto strides = op->getAttrOfType<DenseI64ArrayAttr>("strides");
    auto coords = op->getOperands().drop_front();
    if (op->getNumOperands() < 1 || !strides ||
        strides.size() != coords.size())
      return failure();
    out = compilerinfra::LinearAddressDescriptor{};
    out.baseContainer = op->getOperand(0);
    out.coordinates.assign(coords.begin(), coords.end());
    out.staticStrides.assign(strides.asArrayRef().begin(),
                             strides.asArrayRef().end());
    out.constantOffset = 0;
    return success();
  }
};

struct TritonPanelFoldIndexedRegionModel
    : public compilerinfra::IndexedRegionOpInterface::ExternalModel<
          TritonPanelFoldIndexedRegionModel,
          intentdsl::itsrc::NativePanelsFold> {
  LogicalResult getRegionArgBounds(Operation *op, BlockArgument arg,
                                   compilerinfra::RegionIndexBounds &out) const {
    if (op->getNumRegions() != 1 || !op->getRegion(0).hasOneBlock() ||
        arg.getOwner() != &op->getRegion(0).front() ||
        arg.getArgNumber() != 0 ||
        !isa<IndexType, IntegerType>(arg.getType()))
      return failure();
    auto bound = op->getAttrOfType<IntegerAttr>("bound");
    auto step = op->getAttrOfType<IntegerAttr>("step");
    if (!bound || !step || bound.getInt() <= 0 || step.getInt() <= 0)
      return failure();
    out = compilerinfra::RegionIndexBounds{};
    out.staticLower = 0;
    out.staticUpperExclusive = bound.getInt();
    out.staticStep = step.getInt();
    return success();
  }
};

} // namespace

void intentdsl::itsrc::ItsrcDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >();
  MLIRContext *ctx = getContext();
  TileDot::attachInterface<TritonDotContractModel>(*ctx);
  ScaledMMA::attachInterface<TritonScaledMMAContractModel>(*ctx);
  LibraryGemm::attachInterface<TritonLibraryGemmContractModel>(*ctx);
  TileAtomicAdd::attachInterface<
      TritonAtomicContractModel<TileAtomicAdd, true>>(*ctx);
  TileAtomicFetchAdd::attachInterface<
      TritonAtomicContractModel<TileAtomicFetchAdd, true>>(*ctx);
  TileAtomicXchg::attachInterface<
      TritonAtomicContractModel<TileAtomicXchg, false>>(*ctx);
  TileGather::attachInterface<TritonPureContractModel<TileGather>>(*ctx);
  TileCat::attachInterface<TritonPureContractModel<TileCat>>(*ctx);
  TileHalf::attachInterface<TritonPureContractModel<TileHalf>>(*ctx);
  TileRunSum::attachInterface<TritonPureContractModel<TileRunSum>>(*ctx);
  TileHistogram::attachInterface<TritonPureContractModel<TileHistogram>>(*ctx);
  TileReduce::attachInterface<TritonPureContractModel<TileReduce>>(*ctx);
  Dialect_ScanSum::attachInterface<TritonPureContractModel<Dialect_ScanSum>>(
      *ctx);
  Dialect_summary_reduceOp::attachInterface<
      TritonPureContractModel<Dialect_summary_reduceOp>>(*ctx);
  TilePid::attachInterface<TritonTilePidRangeModel>(*ctx);
  TileAxis::attachInterface<TritonTileAxisRangeModel>(*ctx);
  TileRead::attachInterface<TritonTileReadRangeModel>(*ctx);
  TileAddr::attachInterface<TritonTileAddressModel>(*ctx);
  OrderedOwnerSpace::attachInterface<TritonOwnerSpaceIndexedRegionModel>(*ctx);
  NativePanelsFold::attachInterface<TritonPanelFoldIndexedRegionModel>(*ctx);
  OrderedSliceRead::attachInterface<
      TritonSliceTiledAccessModel<OrderedSliceRead, false>>(*ctx);
  OrderedSliceWrite::attachInterface<
      TritonSliceTiledAccessModel<OrderedSliceWrite, true>>(*ctx);
  DescRead::attachInterface<TritonDescTiledAccessModel<DescRead, false>>(*ctx);
  DescWrite::attachInterface<TritonDescTiledAccessModel<DescWrite, true>>(*ctx);
}

namespace CI_UNIT_NAMESPACE {
void registerOwnerFragments(compilerinfra::Unit &unit,
                             compilerinfra::DialectGate &gate) {
  namespace src = intentdsl::iblock;
  namespace dst = intentdsl::itsrc;
  using intentdsl::block::ConvertRegisterTile;
  auto matrixOps = std::vector<std::string>{
      src::TileProgram::getOperationName().str(),
      src::TilePid::getOperationName().str(),
      src::end::getOperationName().str(),
      src::MatrixScaledMMA::getOperationName().str(),
      src::MatrixE8M0::getOperationName().str(),
      src::MatrixFromLEHalf::getOperationName().str(),
      src::MatrixLibraryGemm::getOperationName().str(),
      src::MatrixReshape::getOperationName().str(),
      src::MatrixTranspose::getOperationName().str(),
      src::MatrixExpand::getOperationName().str(),
      src::MatrixDescriptor::getOperationName().str(),
      src::MatrixDescRead::getOperationName().str(),
      src::MatrixDescWrite::getOperationName().str(),
  };
  gate.illegalOps.insert(matrixOps.begin(), matrixOps.end());
  compilerinfra::PatternContribution matrixFragmentsPattern;
  matrixFragmentsPattern.name = "matrix-fragments";
  matrixFragmentsPattern.at = "triton@fragments";
  matrixFragmentsPattern.kind = compilerinfra::PatternKind::Conversion;
  matrixFragmentsPattern.populate =
      [](mlir::RewritePatternSet &patterns, mlir::TypeConverter *converter,
         const compilerinfra::TargetProfile &) {
        auto *ctx = patterns.getContext();
        patterns.add<intentdsl::block::ConvertTileProgram<src::TileProgram,
                                                          dst::TileProgram>>(
            *converter, ctx);
        patterns.add<ConvertRegisterTile<src::TilePid, dst::TilePid>,
                     ConvertRegisterTile<src::end, dst::MatrixEnd>,
                     ConvertRegisterTile<src::MatrixE8M0, dst::E8M0>,
                     ConvertRegisterTile<src::MatrixFromLEHalf, dst::FromLEHalf>,
                     ConvertRegisterTile<src::MatrixLibraryGemm, dst::LibraryGemm>,
                     ConvertRegisterTile<src::MatrixReshape, dst::Reshape>,
                     ConvertRegisterTile<src::MatrixTranspose, dst::Transpose>,
                     ConvertRegisterTile<src::MatrixExpand, dst::ExpandScale>,
                     ConvertRegisterTile<src::MatrixDescriptor, dst::MakeDesc>,
                     ConvertRegisterTile<src::MatrixDescRead, dst::DescRead>,
                     ConvertRegisterTile<src::MatrixDescWrite, dst::DescWrite>>(*converter, ctx);
        patterns.add<intentdsl::block::ConvertScaledMMA<src::MatrixScaledMMA,
                                                        dst::ScaledMMA>>(
            *converter, ctx, "exits/triton::scaled-mma");
      };
  matrixFragmentsPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<dst::ItsrcDialect>();
      };
  unit.patterns.push_back({std::move(matrixFragmentsPattern), COMPILERINFRA_SOURCE});
  std::vector<std::string> operations{
      src::TileAddr::getOperationName().str(),
      src::TileRead::getOperationName().str(),
      src::TileWrite::getOperationName().str(),
      src::TileAxis::getOperationName().str(),
      src::TileBroadcast::getOperationName().str(),
      src::TileDot::getOperationName().str(),
      src::TileReduce::getOperationName().str(),
      src::TileAtomicAdd::getOperationName().str(),
      src::TileHistogram::getOperationName().str(),
      src::TileCat::getOperationName().str(),
      src::TileHalf::getOperationName().str(),
      src::TileRunSum::getOperationName().str(),
      src::PhiloxUniform::getOperationName().str(),
      src::Dialect_summary_reduceOp::getOperationName().str(),
      src::Dialect_summary_fieldOp::getOperationName().str(),
      src::Dialect_ScanSum::getOperationName().str()};
  gate.illegalOps.insert(operations.begin(), operations.end());
  compilerinfra::PatternContribution ownerFragmentsPattern;
  ownerFragmentsPattern.name = "owner-fragments";
  ownerFragmentsPattern.at = "triton@fragments";
  ownerFragmentsPattern.kind = compilerinfra::PatternKind::Conversion;
  ownerFragmentsPattern.populate =
      [](mlir::RewritePatternSet &patterns, mlir::TypeConverter *converter,
         const compilerinfra::TargetProfile &) {
        auto *ctx = patterns.getContext();
        patterns.add<ConvertRegisterTile<src::TileAddr, dst::TileAddr>>(
            *converter, ctx);
        patterns.add<ConvertRegisterTile<src::TileRead, dst::TileRead>>(
            *converter, ctx);
        patterns.add<ConvertRegisterTile<src::TileWrite, dst::TileWrite>>(
            *converter, ctx);
        patterns.add<ConvertRegisterTile<src::TileAxis, dst::TileAxis>>(
            *converter, ctx);
        patterns.add<ConvertRegisterTile<src::TileBroadcast, dst::TileBroadcast>>(
            *converter, ctx);
        patterns.add<ConvertRegisterTile<src::TileDot, dst::TileDot>>(
            *converter, ctx, "exits/triton::native-dot");
        patterns.add<ConvertRegisterTile<src::TileReduce, dst::TileReduce>>(
            *converter, ctx, "exits/triton::row-collective");
        patterns.add<ConvertRegisterTile<src::Dialect_ScanSum, dst::Dialect_ScanSum>>(
            *converter, ctx, "exits/triton::inclusive-scan");
        patterns.add<ConvertRegisterTile<src::TileAtomicAdd, dst::TileAtomicAdd>>(
            *converter, ctx, "exits/triton::tile-atomic-add");
        patterns.add<ConvertRegisterTile<src::TileHistogram, dst::TileHistogram>>(
            *converter, ctx, "exits/triton::tile-histogram");
        patterns.add<ConvertRegisterTile<src::TileCat, dst::TileCat>,
                     ConvertRegisterTile<src::TileHalf, dst::TileHalf>>(*converter, ctx);
        patterns.add<ConvertRegisterTile<src::TileRunSum, dst::TileRunSum>>(
            *converter, ctx, "exits/triton::sorted-run-scan");
        patterns.add<ConvertRegisterTile<src::PhiloxUniform, dst::uniform>>(
            *converter, ctx);
        patterns.add<ConvertRegisterTile<src::Dialect_summary_reduceOp,
                                         dst::Dialect_summary_reduceOp>>(
            *converter, ctx, "exits/triton::moments-reduction");
        patterns.add<ConvertRegisterTile<src::Dialect_summary_fieldOp,
                                         dst::Dialect_summary_fieldOp>>(
            *converter, ctx);
      };
  ownerFragmentsPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<dst::ItsrcDialect>();
      };
  unit.patterns.push_back({std::move(ownerFragmentsPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
