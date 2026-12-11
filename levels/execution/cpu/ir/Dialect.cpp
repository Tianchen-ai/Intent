#include "intentdsl/levels/execution/cpu/ir/Dialect.h"
#include "intentdsl/levels/execution/cpu/ir/OwnerChoice.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"
#include "Enums.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "Attrs.cpp.inc"
#include "Dialect.cpp.inc"
#include "compilerinfra/Proofs.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixHost.h"
#include "intentdsl/levels/execution/cpu/ir/MatrixTask.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "intentdsl/levels/algorithm/kir/ir/OwnerInterfaces.h"
#include "intentdsl/levels/algorithm/kir/MatrixInterfaces.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"
#define GET_OP_CLASSES
#include "Ops.cpp.inc"

mlir::LogicalResult intentdsl::cpu::PanelView::verify() {
  auto rank = static_cast<size_t>(getView().getType().getRank());
  if (getExtents().size() != rank || getAxes().size() != rank ||
      getStrides().size() != rank || getElementType() != getView().getType().getElementType())
    return emitOpError("expects one extent, axis and stride per panel dimension");
  if (getStorage() > static_cast<unsigned>(PanelStorage::PrivateOutput))
    return emitOpError("unknown panel storage kind");
  auto origin = getOrigin();
  if (origin.size() % 2)
    return emitOpError("expects coordinate/stride pairs at the panel origin");
  for (size_t i = 0; i < origin.size(); i += 2)
    if (origin[i] < 0 || origin[i] > static_cast<int64_t>(PanelCoord::Head))
      return emitOpError("unknown panel coordinate");
  return mlir::success();
}

mlir::LogicalResult intentdsl::cpu::BindPanel::verify() {
  auto layout = static_cast<PanelAddressMode>(getLayout());
  size_t count = getCoordinates().size();
  if (count != getStrides().size())
    return emitOpError("expects a stride per logical coordinate");
  switch (layout) {
  case PanelAddressMode::WholeRows:
  case PanelAddressMode::ColumnPanels:
    if (count != (getGroupExtent() ? 2 : 1))
      return emitOpError("expects a panel coordinate and an optional group coordinate");
    break;
  case PanelAddressMode::Members:
  case PanelAddressMode::StreamRight:
    if (count != 1)
      return emitOpError("expects one coordinate in the packed buffer");
    break;
  case PanelAddressMode::StreamLeft:
  case PanelAddressMode::PrivateOutput:
    if (count != 0)
      return emitOpError("expects the origin of its backing buffer");
    break;
  case PanelAddressMode::SourceBytes:
  case PanelAddressMode::FloatElements:
  case PanelAddressMode::WordElements:
    break;
  default:
    return emitOpError("unknown panel storage layout");
  }
  return mlir::success();
}

mlir::LogicalResult intentdsl::cpu::MatrixExecutable::verify() {
  auto fn = (*this)->getParentOfType<mlir::func::FuncOp>();
  if (!fn || getExtents().size() != 4 || getTile().size() != 4 ||
      getEngine() > static_cast<uint32_t>(MatrixEngine::Bf16Dot))
    return emitOpError("expects a function and a bound matrix engine and geometry");
  if (!getSlots().hasOneBlock() || !getPanel().hasOneBlock() ||
      !getHost().hasOneBlock() ||
      !llvm::hasSingleElement(llvm::make_filter_range(
          getSlots().front().getOps<PanelView>(), [](PanelView view) {
            return view.getWrites();
          })))
    return emitOpError("expects slot, panel and host blocks with one writable slot");
  if (getHost().front().getNumArguments() != fn.getNumArguments() + 1)
    return emitOpError("expects one host binding per function argument and worker count");
  return mlir::success();
}

namespace {
using namespace mlir;
using namespace intentdsl::cpu;

struct PanelBindingAddress
    : compilerinfra::AddressOpInterface::ExternalModel<PanelBindingAddress,
                                                         BindPanel> {
  LogicalResult getLinearAddress(Operation *op,
                                 compilerinfra::LinearAddressDescriptor &out) const {
    auto offset = cast<BindPanel>(op);
    if (offset.getCoordinates().size() != offset.getStrides().size())
      return failure();
    out = {};
    llvm::append_range(out.coordinates, offset.getCoordinates());
    llvm::append_range(out.staticStrides, offset.getStrides());
    return success();
  }
};

struct HostIndexVarRange
    : InferIntRangeInterface::ExternalModel<HostIndexVarRange, HostIndexVar> {
  void inferResultRanges(Operation *op, ArrayRef<ConstantIntRanges> ranges,
                         SetIntRangeFn setRange) const {
    intrange::detail::defaultInferResultRangesFromOptional(
        cast<InferIntRangeInterface>(op), ranges, setRange);
  }
  void inferResultRangesFromOptional(Operation *op, ArrayRef<IntegerValueRange>,
                                     SetIntLatticeFn setRange) const {
    auto binding = cast<HostIndexVar>(op);
    auto upper = binding.getMaxBound();
    if (!upper) {
      setRange(binding.getValue(), ConstantIntRanges::maxRange(64));
      return;
    }
    APInt lo(64, 0), hi(64, *upper);
    setRange(binding.getValue(), ConstantIntRanges(lo, hi, lo, hi));
  }
};

std::optional<int64_t> resolveCpuViewExtent(Operation *ctxOp, Value view,
                                            int64_t dim) {
  if (!view || dim < 0)
    return std::nullopt;
  if (auto st = dyn_cast<ShapedType>(view.getType());
      st && dim < st.getRank() && !st.isDynamicDim(dim))
    return st.getDimSize(dim);
  if (auto barg = dyn_cast<BlockArgument>(view)) {
    if (auto fn = ctxOp->getParentOfType<func::FuncOp>();
        fn && barg.getOwner() == &fn.front()) {
      for (StringRef attrName : {"cpu.shape", "kir.shape"}) {
        if (auto sh = fn.getArgAttrOfType<DenseI64ArrayAttr>(
                barg.getArgNumber(), attrName);
            sh && static_cast<size_t>(dim) < sh.size() && sh[dim] >= 0)
          return sh[dim];
      }
    }
  }
  return std::nullopt;
}

std::pair<Value, int64_t> findEnclosingInnerOwnerBatch(Operation *op) {
  for (Operation *p = op->getParentOp(); p; p = p->getParentOp()) {
    if (auto space = dyn_cast<OrderedOwnerSpace>(p)) {
      auto inner = space->getAttrOfType<IntegerAttr>("cpu.innermost_owner");
      auto batch = space->getAttrOfType<IntegerAttr>("cpu.owner_batch");
      if (inner && batch && batch.getInt() > 1 &&
          space.getRegion().hasOneBlock()) {
        Block &bb = space.getRegion().front();
        if (inner.getInt() >= 0 &&
            static_cast<unsigned>(inner.getInt()) < bb.getNumArguments())
          return {bb.getArgument(inner.getInt()), batch.getInt()};
      }
      break;
    }
  }
  return {{}, 1};
}

struct CpuOwnerSpaceIndexedRegionModel
    : public compilerinfra::IndexedRegionOpInterface::ExternalModel<
          CpuOwnerSpaceIndexedRegionModel, OrderedOwnerSpace> {
  LogicalResult getRegionArgBounds(Operation *op, BlockArgument arg,
                                   compilerinfra::RegionIndexBounds &out) const {
    if (op->getNumRegions() != 1 || !op->getRegion(0).hasOneBlock() ||
        arg.getOwner() != &op->getRegion(0).front())
      return failure();
    unsigned idx = arg.getArgNumber();
    auto axes = op->getAttrOfType<DenseI64ArrayAttr>("axes");
    if (!axes || idx >= axes.size() || idx >= op->getNumOperands())
      return failure();
    auto ext = resolveCpuViewExtent(op, op->getOperand(idx), axes[idx]);
    if (!ext || *ext <= 0)
      return failure();
    int64_t step = 1;
    int64_t upperExcl = *ext;
    if (auto inner = op->getAttrOfType<IntegerAttr>("cpu.innermost_owner")) {
      if (auto batch = op->getAttrOfType<IntegerAttr>("cpu.owner_batch");
          batch && inner.getInt() == static_cast<int64_t>(idx) &&
          batch.getInt() > 1) {
        int64_t t = batch.getInt();
        int64_t groups = (*ext + t - 1) / t;
        upperExcl = groups * t;
        step = t;
        if (op->hasAttr("cpu.owner_pitch")) {
          // The last vector starts at extent - width, between regular starts.
          if (*ext < t)
            return failure();
          upperExcl = *ext - t + 1;
          step = 1;
        }
      }
    }
    out = compilerinfra::RegionIndexBounds{};
    out.staticLower = 0;
    out.staticUpperExclusive = upperExcl;
    out.staticStep = step;
    return success();
  }
};

template <typename ConcreteOp, bool IsWrite>
struct CpuSliceTiledAccessModel
    : public compilerinfra::TiledAccessOpInterface::ExternalModel<
          CpuSliceTiledAccessModel<ConcreteOp, IsWrite>, ConcreteOp> {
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

    auto [innerArg, ownerBatch] = findEnclosingInnerOwnerBatch(op);
    size_t coordPos = 0;
    for (int64_t d = 0; d < mt.getRank(); ++d) {
      compilerinfra::AccessAxis ax;
      ax.container = view;
      ax.containerDim = static_cast<unsigned>(d);
      ax.staticExtent = resolveCpuViewExtent(op, view, d);
      if (d == sliceAxis) {
        ax.entireAxisFromZero = true;
        int64_t width =
            !vt.isDynamicDim(0) ? vt.getDimSize(0) : ax.staticExtent.value_or(0);
        if (width <= 0)
          return failure();
        ax.tileSize = width;
        ax.step = 1;
      } else {
        Value c = coords[coordPos++];
        ax.coord = c;
        ax.tileSize = (innerArg && c == innerArg) ? ownerBatch : 1;
        ax.step = 1;
      }
      axes.push_back(ax);
    }
    return success();
  }
};

template <typename ConcreteOp, unsigned ViewOperand, unsigned CoordStart,
          unsigned TrailingOperands = 0>
struct CpuScalarElementAccessModel
    : public compilerinfra::TiledAccessOpInterface::ExternalModel<
          CpuScalarElementAccessModel<ConcreteOp, ViewOperand, CoordStart,
                                      TrailingOperands>,
          ConcreteOp> {
  LogicalResult
  getAccessedAxes(Operation *op,
                  SmallVectorImpl<compilerinfra::AccessAxis> &axes) const {
    if (op->getNumOperands() < CoordStart + TrailingOperands ||
        ViewOperand >= op->getNumOperands())
      return failure();
    Value view = op->getOperand(ViewOperand);
    auto mt = dyn_cast<MemRefType>(view.getType());
    auto coords = op->getOperands()
                      .drop_front(CoordStart)
                      .drop_back(TrailingOperands);
    if (!mt || coords.size() != static_cast<size_t>(mt.getRank()))
      return failure();
    auto [innerArg, ownerBatch] = findEnclosingInnerOwnerBatch(op);
    for (auto [d, c] : llvm::enumerate(coords)) {
      if (!isa<IndexType, IntegerType>(c.getType()))
        return failure();
      compilerinfra::AccessAxis ax;
      ax.container = view;
      ax.containerDim = static_cast<unsigned>(d);
      ax.staticExtent =
          resolveCpuViewExtent(op, view, static_cast<int64_t>(d));
      ax.coord = c;
      ax.tileSize = (innerArg && c == innerArg) ? ownerBatch : 1;
      ax.step = 1;
      axes.push_back(ax);
    }
    return success();
  }
};
} // namespace

mlir::LogicalResult intentdsl::cpu::TaskIntervalOp::verify() {
  auto *parent = getOperation()->getParentOp();
  if (!mlir::isa<OrderedOwnerSpace>(parent) ||
      &getOperation()->getBlock()->front() != getOperation())
    return emitOpError("must open a CPU owner space");
  return mlir::success();
}

mlir::LogicalResult intentdsl::cpu::LaneVectorOp::verify() {
  auto input = getInput().getType();
  auto result = getValues().getType();
  auto view = getShapeView().getType();
  if (input.getRank() != 1 || result.getRank() != 1 ||
      getAxis() >= uint64_t(view.getRank()) ||
      result.getElementType() != input.getElementType())
    return emitOpError("requires a vector and a member with the same element type");
  for (int64_t size : {result.getDimSize(0), view.getDimSize(getAxis())})
    if (!mlir::ShapedType::isDynamic(size) && size != input.getDimSize(0))
      return emitOpError("requires vector width to match the member extent");
  return mlir::success();
}

mlir::LogicalResult intentdsl::cpu::OwnerChoiceAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emitError, OwnerMode mode,
    mlir::IntegerAttr grain, mlir::IntegerAttr columnPartitions,
    mlir::DenseI64ArrayAttr foldTile, mlir::IntegerAttr scores,
    mlir::IntegerAttr inner, mlir::IntegerAttr batch, mlir::IntegerAttr window,
    mlir::StringAttr engine, mlir::IntegerAttr scoreTile,
    mlir::IntegerAttr valueWidth) {
  if (!symbolizeOwnerMode(static_cast<uint32_t>(mode)))
    return emitError() << "invalid CPU owner mode";
  bool shared = mode == OwnerMode::Shared;
  if (!grain || bool(columnPartitions) != (mode == OwnerMode::Column) ||
      bool(foldTile) != (mode == OwnerMode::Product) ||
      bool(scores) != (mode == OwnerMode::Retained) ||
      bool(inner) != shared || bool(batch) != shared ||
      (!shared && window) || bool(engine) != bool(scoreTile) ||
      (engine && !window) || (valueWidth && !engine))
    return emitError() << "owner choice fields do not match its mode";
  for (auto field : {grain, columnPartitions, scores, inner, batch, window,
                     scoreTile, valueWidth})
    if (field && !field.getType().isSignlessInteger(64))
      return emitError() << "owner choice dimensions must be i64";
  return mlir::success();
}

void intentdsl::cpu::CpuDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "Attrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >();
  auto *ctx = getContext();
  BindPanel::attachInterface<PanelBindingAddress>(*ctx);
  HostIndexVar::attachInterface<HostIndexVarRange>(*ctx);
  OrderedOwnerSpace::attachInterface<CpuOwnerSpaceIndexedRegionModel>(*ctx);
  OrderedSliceRead::attachInterface<
      CpuSliceTiledAccessModel<OrderedSliceRead, false>>(*ctx);
  OrderedSliceWrite::attachInterface<
      CpuSliceTiledAccessModel<OrderedSliceWrite, true>>(*ctx);
  BufferLoad::attachInterface<CpuScalarElementAccessModel<BufferLoad, 0, 1>>(
      *ctx);
  BufferStore::attachInterface<CpuScalarElementAccessModel<BufferStore, 1, 2>>(
      *ctx);
}
