#include "compilerinfra/Assembly.h"
#include "compilerinfra/Contract.h"
#include "compilerinfra/Proofs.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/MathExtras.h"

#include "Dialect.h.inc"
#include "Dialect.cpp.inc"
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

template <typename ConcreteOp>
struct CutileMatrixContractModel
    : public compilerinfra::ContractOpInterface::ExternalModel<
          CutileMatrixContractModel<ConcreteOp>, ConcreteOp> {
  Type getAccumulatorType(Operation *op) const {
    return getElementTypeOrSelf(op->getResult(0).getType());
  }
};

template <typename ConcreteOp>
struct CutilePureContractModel
    : public compilerinfra::ContractOpInterface::ExternalModel<
          CutilePureContractModel<ConcreteOp>, ConcreteOp> {};

namespace blockOps = intentdsl::iblock;
namespace tileOps = intentdsl::cutile;

Value projectedAxis(Value value, int64_t axis) {
  if (auto projection = value.getDefiningOp<blockOps::TileBroadcast>();
      projection && projection.getAxis() == axis)
    return projection.getValue();
  if (auto projection = value.getDefiningOp<tileOps::TileBroadcast>();
      projection && projection.getAxis() == axis)
    return projection.getValue();
  return {};
}

bool quadAligned(Value value) {
  if (auto number = getConstantIntValue(value))
    return *number % 4 == 0;
  if (Value scalar = projectedAxis(value, -1))
    return quadAligned(scalar);
  if (auto add = value.getDefiningOp<arith::AddIOp>())
    return quadAligned(add.getLhs()) && quadAligned(add.getRhs());
  if (auto mul = value.getDefiningOp<arith::MulIOp>())
    return quadAligned(mul.getLhs()) || quadAligned(mul.getRhs());
  return false;
}

bool consecutiveQuadLanes(Value value) {
  if (value.getDefiningOp<blockOps::TileAxis>() ||
      value.getDefiningOp<tileOps::TileAxis>())
    return true;
  if (auto add = value.getDefiningOp<arith::AddIOp>())
    return (quadAligned(add.getLhs()) && consecutiveQuadLanes(add.getRhs())) ||
           (quadAligned(add.getRhs()) && consecutiveQuadLanes(add.getLhs()));
  return false;
}

struct QuadPhilox : OpConversionPattern<blockOps::PhiloxUniform> {
  QuadPhilox(TypeConverter &converter, MLIRContext *ctx)
      : OpConversionPattern(converter, ctx, 2) {}

  LogicalResult matchAndRewrite(blockOps::PhiloxUniform op, OpAdaptor args,
                                ConversionPatternRewriter &rw) const override {
    auto tile = dyn_cast<RankedTensorType>(op.getValue().getType());
    auto offset = op.getPosition().getDefiningOp<arith::AddIOp>();
    if (!tile || tile.getRank() != 2 || !tile.hasStaticShape() ||
        tile.getDimSize(1) < 4 || tile.getDimSize(1) % 4 || !offset)
      return rw.notifyMatchFailure(op, "requires a rectangular counter strip");
    Value row = projectedAxis(offset.getLhs(), 0);
    Value lanes = projectedAxis(offset.getRhs(), 1);
    if (!row || !lanes) {
      row = projectedAxis(offset.getRhs(), 0);
      lanes = projectedAxis(offset.getLhs(), 1);
    }
    if (!row || !lanes || !quadAligned(row) || !consecutiveQuadLanes(lanes))
      return rw.notifyMatchFailure(op, "each group must have four consecutive, aligned counters");
    auto quad = rw.replaceOpWithNewOp<tileOps::UniformQuad>(
        op, tile, args.getKey(), args.getPosition());
    quad->setAttr("ci.implementation", rw.getStringAttr("exits/cutile::random-quad"));
    return success();
  }
};

template <typename ConcreteOp, bool RequireReassoc>
struct CutileAtomicContractModel
    : public compilerinfra::ContractOpInterface::ExternalModel<
          CutileAtomicContractModel<ConcreteOp, RequireReassoc>, ConcreteOp> {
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

struct CutileLibraryGemmContractModel
    : public compilerinfra::ContractOpInterface::ExternalModel<
          CutileLibraryGemmContractModel, intentdsl::cutile::LibraryGemm> {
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

struct CutileTilePidRangeModel
    : public InferIntRangeInterface::ExternalModel<CutileTilePidRangeModel,
                                                   intentdsl::cutile::TilePid> {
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
        prog->getName().getStringRef() == "ct_src.tile_program") {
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

struct CutileTileReadRangeModel
    : public InferIntRangeInterface::ExternalModel<
          CutileTileReadRangeModel, intentdsl::cutile::TileRead> {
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

std::optional<int64_t> resolveCutileViewExtent(Operation *ctxOp, Value view,
                                               int64_t dim) {
  if (!view || dim < 0)
    return std::nullopt;
  if (auto st = dyn_cast<ShapedType>(view.getType());
      st && dim < st.getRank() && !st.isDynamicDim(dim))
    return st.getDimSize(dim);
  if (auto barg = dyn_cast<BlockArgument>(view)) {
    if (auto fn = ctxOp->getParentOfType<func::FuncOp>();
        fn && barg.getOwner() == &fn.front()) {
      for (StringRef attrName : {"ct_src.shape", "block.shape", "kir.shape"}) {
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

struct CutileOwnerSpaceIndexedRegionModel
    : public compilerinfra::IndexedRegionOpInterface::ExternalModel<
          CutileOwnerSpaceIndexedRegionModel,
          intentdsl::cutile::OrderedOwnerSpace> {
  LogicalResult getRegionArgBounds(Operation *op, BlockArgument arg,
                                   compilerinfra::RegionIndexBounds &out) const {
    if (op->getNumRegions() != 1 || !op->getRegion(0).hasOneBlock() ||
        arg.getOwner() != &op->getRegion(0).front())
      return failure();
    unsigned idx = arg.getArgNumber();
    auto axes = op->getAttrOfType<DenseI64ArrayAttr>("axes");
    if (!axes || idx >= axes.size() || idx >= op->getNumOperands())
      return failure();
    auto ext = resolveCutileViewExtent(op, op->getOperand(idx), axes[idx]);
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
struct CutileSliceTiledAccessModel
    : public compilerinfra::TiledAccessOpInterface::ExternalModel<
          CutileSliceTiledAccessModel<ConcreteOp, IsWrite>, ConcreteOp> {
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
            dyn_cast_or_null<intentdsl::cutile::OrderedOwnerSpace>(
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
      ax.staticExtent = resolveCutileViewExtent(op, view, d);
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

struct CutileTileAxisRangeModel
    : public InferIntRangeInterface::ExternalModel<CutileTileAxisRangeModel,
                                                   intentdsl::cutile::TileAxis> {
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

struct CutileTileAddressModel
    : public compilerinfra::AddressOpInterface::ExternalModel<
          CutileTileAddressModel, intentdsl::cutile::TileAddr> {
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

struct CutilePanelFoldIndexedRegionModel
    : public compilerinfra::IndexedRegionOpInterface::ExternalModel<
          CutilePanelFoldIndexedRegionModel,
          intentdsl::cutile::NativePanelsFold> {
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

void intentdsl::cutile::TileSource::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >();
  MLIRContext *ctx = getContext();
  TileDot::attachInterface<CutileMatrixContractModel<TileDot>>(*ctx);
  NativeScaleMMA::attachInterface<CutileMatrixContractModel<NativeScaleMMA>>(
      *ctx);
  LibraryGemm::attachInterface<CutileLibraryGemmContractModel>(*ctx);
  TileAtomicAdd::attachInterface<
      CutileAtomicContractModel<TileAtomicAdd, true>>(*ctx);
  TileAtomicFetchAdd::attachInterface<
      CutileAtomicContractModel<TileAtomicFetchAdd, true>>(*ctx);
  TileAtomicXchg::attachInterface<
      CutileAtomicContractModel<TileAtomicXchg, false>>(*ctx);
  TileReduce::attachInterface<CutilePureContractModel<TileReduce>>(*ctx);
  TileCat::attachInterface<CutilePureContractModel<TileCat>>(*ctx);
  TileHalf::attachInterface<CutilePureContractModel<TileHalf>>(*ctx);
  ScanSum::attachInterface<CutilePureContractModel<ScanSum>>(*ctx);
  summary_reduceOp::attachInterface<CutilePureContractModel<summary_reduceOp>>(
      *ctx);
  Uniform::attachInterface<CutilePureContractModel<Uniform>>(*ctx);
  UniformQuad::attachInterface<CutilePureContractModel<UniformQuad>>(*ctx);
  TilePid::attachInterface<CutileTilePidRangeModel>(*ctx);
  TileAxis::attachInterface<CutileTileAxisRangeModel>(*ctx);
  TileRead::attachInterface<CutileTileReadRangeModel>(*ctx);
  TileAddr::attachInterface<CutileTileAddressModel>(*ctx);
  OrderedOwnerSpace::attachInterface<CutileOwnerSpaceIndexedRegionModel>(*ctx);
  NativePanelsFold::attachInterface<CutilePanelFoldIndexedRegionModel>(*ctx);
  OrderedSliceRead::attachInterface<
      CutileSliceTiledAccessModel<OrderedSliceRead, false>>(*ctx);
  OrderedSliceWrite::attachInterface<
      CutileSliceTiledAccessModel<OrderedSliceWrite, true>>(*ctx);
}

namespace CI_UNIT_NAMESPACE {
void registerIR(mlir::DialectRegistry &r) {
  r.insert<intentdsl::cutile::TileSource>();
}
} // namespace CI_UNIT_NAMESPACE

namespace CI_UNIT_NAMESPACE {
void registerOwnerFragments(compilerinfra::Unit &unit,
                             compilerinfra::DialectGate &gate) {
  namespace src = intentdsl::iblock;
  namespace dst = intentdsl::cutile;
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
      src::MatrixRectRead::getOperationName().str(),
      src::MatrixRectWrite::getOperationName().str(),
  };
  gate.illegalOps.insert(matrixOps.begin(), matrixOps.end());
  compilerinfra::PatternContribution matrixFragmentsPattern;
  matrixFragmentsPattern.name = "matrix-fragments";
  matrixFragmentsPattern.at = "cutile@fragments";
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
                     ConvertRegisterTile<src::MatrixReshape, dst::ArrayReshape>,
                     ConvertRegisterTile<src::MatrixTranspose, dst::ArrayTranspose>,
                     ConvertRegisterTile<src::MatrixExpand, dst::ExpandScale>,
                     ConvertRegisterTile<src::MatrixRectRead, dst::NativeRectRead>,
                     ConvertRegisterTile<src::MatrixRectWrite, dst::RectWrite>>(*converter, ctx);
        patterns.add<intentdsl::block::ConvertScaledMMA<src::MatrixScaledMMA,
                                                        dst::NativeScaleMMA>>(
            *converter, ctx, "exits/cutile::scaled-mma");
      };
  matrixFragmentsPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<dst::TileSource>();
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
      src::TileCat::getOperationName().str(),
      src::TileHalf::getOperationName().str(),
      src::TileRunSum::getOperationName().str(),
      src::PhiloxUniform::getOperationName().str(),
      src::Dialect_summary_reduceOp::getOperationName().str(),
      src::Dialect_summary_fieldOp::getOperationName().str(),
      src::Dialect_ScanSum::getOperationName().str()};
  gate.illegalOps.insert(operations.begin(), operations.end());
  compilerinfra::PatternContribution philoxQuadPattern;
  philoxQuadPattern.name = "aligned-philox-quads";
  philoxQuadPattern.at = "cutile@fragments";
  philoxQuadPattern.kind = compilerinfra::PatternKind::Conversion;
  philoxQuadPattern.populate =
      [](RewritePatternSet &patterns, TypeConverter *converter,
         const compilerinfra::TargetProfile &) {
        patterns.add<QuadPhilox>(*converter, patterns.getContext());
      };
  unit.patterns.push_back({std::move(philoxQuadPattern), COMPILERINFRA_SOURCE});
  compilerinfra::PatternContribution ownerFragmentsPattern;
  ownerFragmentsPattern.name = "owner-fragments";
  ownerFragmentsPattern.at = "cutile@fragments";
  ownerFragmentsPattern.kind = compilerinfra::PatternKind::Conversion;
  ownerFragmentsPattern.populate =
      [](mlir::RewritePatternSet &patterns, mlir::TypeConverter *converter,
         const compilerinfra::TargetProfile &) {
        auto *ctx = patterns.getContext();
        patterns.add<ConvertRegisterTile<src::Dialect_summary_reduceOp,
                                         dst::summary_reduceOp>>(
            *converter, ctx, "exits/cutile::moments-reduction");
        patterns.add<ConvertRegisterTile<src::Dialect_summary_fieldOp,
                                         dst::summary_fieldOp>>(
            *converter, ctx);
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
            *converter, ctx, "exits/cutile::native-dot");
        patterns.add<ConvertRegisterTile<src::Dialect_ScanSum, dst::ScanSum>>(
            *converter, ctx, "exits/cutile::inclusive-scan");
        patterns.add<ConvertRegisterTile<src::TileAtomicAdd, dst::TileAtomicAdd>>(
            *converter, ctx, "exits/cutile::tile-atomic-add");
        patterns.add<ConvertRegisterTile<src::TileCat, dst::TileCat>,
                     ConvertRegisterTile<src::TileHalf, dst::TileHalf>>(*converter, ctx);
        patterns.add<ConvertRegisterTile<src::TileRunSum, dst::RunLengthScan>>(
            *converter, ctx, "exits/cutile::sorted-run-scan");
        patterns.add<ConvertRegisterTile<src::PhiloxUniform, dst::Uniform>>(
            *converter, ctx, "exits/cutile::random");
        patterns.add<ConvertRegisterTile<src::TileReduce, dst::TileReduce>>(
            *converter, ctx, "exits/cutile::row-collective");
      };
  ownerFragmentsPattern.dependentDialects =
      [](mlir::DialectRegistry &registry) {
        registry.insert<dst::TileSource>();
      };
  unit.patterns.push_back({std::move(ownerFragmentsPattern), COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
